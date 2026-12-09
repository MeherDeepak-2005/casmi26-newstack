"""HybridV2 losses: L = 1.0 L_list_res + 0.5 L_fp + 0.5 L_peak + 0.25 L_global + 0.03 L_KoLeo, plus V2 calibration.

L_list_res logit  s_c = sg(s_fp)/tau_fp + sg(<z1, e1>)/tau_1 + <z2, e2>/tau_2   (positive at list index 0)
s_fp              continuous Tanimoto(sigmoid(fp_logits), candidate bits), dropped per list with p_drop
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = dict(list_res=1.0, fp=0.5, peak=0.5, global_=0.25, koleo=0.03)
TAU_MIN, TAU_MAX, TAU_INIT = 0.02, 0.20, 0.07


class LossParams(nn.Module):
    """Learnable list temperatures (clamped to [0.02, 0.20], init 0.07) and SigLIP scale/bias (bias init -10)."""

    def __init__(self):
        super().__init__()
        self.tau_fp = nn.Parameter(torch.tensor(TAU_INIT))
        self.tau_1 = nn.Parameter(torch.tensor(TAU_INIT))
        self.tau_2 = nn.Parameter(torch.tensor(TAU_INIT))
        self.siglip_t = nn.Parameter(torch.tensor(math.log(10.0)))
        self.siglip_b = nn.Parameter(torch.tensor(-10.0))

    def taus(self):
        return tuple(t.clamp(TAU_MIN, TAU_MAX) for t in (self.tau_fp, self.tau_1, self.tau_2))

    @torch.no_grad()
    def project(self):
        for t in (self.tau_fp, self.tau_1, self.tau_2):
            t.clamp_(TAU_MIN, TAU_MAX)


def cont_tanimoto(p, y, eps=1e-6):
    """Continuous Tanimoto between probabilities p [..., NB] and bits y [..., NB] (broadcasting)."""
    py = (p * y).sum(-1)
    return py / (p.sum(-1) + y.sum(-1) - py + eps)


def list_logits(s_fp, s1, s2, lp, fp_keep=None):
    """Decoupled residual logit. s_* are [B, K]; fp_keep [B] (1 keep, 0 modality-dropped) or None."""
    tau_fp, tau_1, tau_2 = lp.taus()
    fp_term = s_fp.detach() / tau_fp
    if fp_keep is not None:
        fp_term = fp_term * fp_keep[:, None].to(fp_term.dtype)
    return fp_term + s1.detach() / tau_1 + s2 / tau_2


def loss_list_res(logits, valid):
    """Cross-entropy with the positive at index 0; invalid (duplicate/padding) candidates masked out."""
    logits = logits.float().masked_fill(~valid, float('-inf'))
    return F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))


def loss_fp(fp_logits, y):
    """Unweighted BCE (pos_weight 1) + 0.5 * (1 - continuous Tanimoto)."""
    fp_logits, y = fp_logits.float(), y.float()
    bce = F.binary_cross_entropy_with_logits(fp_logits, y)
    return bce + 0.5 * (1 - cont_tanimoto(torch.sigmoid(fp_logits), y)).mean()


def loss_peak(pred, target, valid, delta=1.0):
    """Huber on log(1 + intensity%) over valid queries (observed peaks + hard negative m/z with target 0)."""
    h = F.huber_loss(pred.float(), target.float(), reduction='none', delta=delta)
    v = valid.to(h.dtype)
    return (h * v).sum() / v.sum().clamp_min(1)


def loss_global(z1, e1_pairs, row_key, col_key, lp):
    """Multi-positive SigLIP. z1 [B, d]; e1_pairs [B, B', d] (column j embedded under row i's condition);
    y_ij = +1 whenever the tautomer ik14 ids match, else -1."""
    logits = (z1[:, None, :] * e1_pairs).sum(-1).float() * lp.siglip_t.exp() + lp.siglip_b
    y = torch.where(row_key[:, None] == col_key[None, :], 1.0, -1.0).to(logits.device)
    return -F.logsigmoid(y * logits).sum() / len(z1)


def loss_koleo(e, key, eps=1e-8):
    """Nearest-neighbour log-distance repulsion; pairs sharing an ik14 id (incl. self) never count as neighbours."""
    e = e.float()
    d = torch.cdist(e, e)
    same = key[:, None] == key[None, :]
    d = d.masked_fill(same, float('inf'))
    nn_d = d.min(1).values
    ok = torch.isfinite(nn_d)
    if not ok.any():
        return e.sum() * 0
    return -torch.log(nn_d[ok] + eps).mean()


def total_loss(parts, weights=WEIGHTS, enabled=None):
    enabled = enabled or set(parts)
    return sum(weights[k] * v for k, v in parts.items() if k in enabled)


# ------------------------------------------------------------------------------------------ calibration
def floored_z(s, valid, floor):
    """Within-list z-score with std floored at `floor`; s, valid [B, K]."""
    v = valid.to(s.dtype)
    n = v.sum(1, keepdim=True).clamp_min(1)
    mu = (s * v).sum(1, keepdim=True) / n
    var = (((s - mu) * v) ** 2).sum(1, keepdim=True) / n
    return (s - mu) / var.sqrt().clamp_min(floor) * v


FEATURES = ('s1', 's2', 's_fp', 's_peak')


def calibrate(feats, valid, truth, floors, steps=200):
    """Fit (a1, a2, b, c) over floored-z features by listwise CE. feats: dict name -> [B, K]; truth [B] index."""
    z = torch.stack([floored_z(feats[k].double(), valid, floors[k]) for k in FEATURES], -1)
    w = torch.zeros(len(FEATURES), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w += 1.0
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        lg = (z * w).sum(-1).masked_fill(~valid, float('-inf'))
        loss = F.cross_entropy(lg, truth) + 1e-3 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return {k: float(v) for k, v in zip(FEATURES, w.detach())}


def calibrated_score(feats, valid, weights, floors):
    return sum(weights[k] * floored_z(feats[k].double(), valid, floors[k]) for k in FEATURES).masked_fill(
        ~valid, float('-inf'))


def default_floors(feats, valid, q=0.1):
    """sigma_floor per feature = 10th percentile of the within-list std over lists (min 1e-4)."""
    out = {}
    for k in FEATURES:
        s, v = feats[k].double(), valid.double()
        n = v.sum(1).clamp_min(1)
        mu = (s * v).sum(1) / n
        sd = ((((s - mu[:, None]) * v) ** 2).sum(1) / n).sqrt()
        out[k] = max(float(torch.quantile(sd, q)), 1e-4)
    return out
