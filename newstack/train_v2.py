#!/usr/bin/env python3
"""HybridV2 trainer (Phase 4). Smoke mode logs per-term losses, per-term gradient norms at the shared spectrum
encoder, peak memory and sec/step, then evaluates V2 (and V3 if present), fits the (a1, a2, b, c) calibration.

  python newstack/train_v2.py --prepared /root/w/v2/prepared_v2.pt --siblings /root/w/v2/siblings_v2.pt \
      --out /root/w/v2/smoke --steps 200 --smoke
Ablations: --terms base | base,peak | base,peak,koleo   (base = list_res, fp, global)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as V  # noqa: E402
import spec2mol_r_losses_v2 as LS  # noqa: E402
from hybrid_v2 import HybridV2, batch_from_store, graph_store, n_params  # noqa: E402
from muon import build_optimizer, QKClip  # noqa: E402

SEED = 20261209
TRUNK = ('peak.', 'pair_bias.', 'meta.', 'adduct.', 'adduct_peak.', 'blocks.', 'norm.')
TRUNK_EXACT = ('unk_ce', 'cls')
MOL_TRUNK = ('atom_in.', 'bond_in.', 'rw_in.', 'gnn.', 'gps.', 'jk.', 'jk_norm.', 'att_gate.')


class Trainable(torch.nn.Module):
    def __init__(self, net, lp):
        super().__init__()
        self.net, self.lp = net, lp


class Data:
    """Resident stores (device) + CPU index structures for sampling."""

    def __init__(self, prepared, siblings, device):
        d = torch.load(prepared, weights_only=False)
        c = d['contract']
        if c['fp_sha'] != V.FP_KEEP_SHA256 or c['nb'] != V.NB or c['graph'] != V.GRAPH_CONTRACT:
            raise ValueError(f'prepared contract mismatch {c}')
        V.load_fp_keep()
        self.report = d['report']
        m, s = d['mols'], d['spec']
        self.n_real = len(m['keys'])
        sib = torch.load(siblings, weights_only=False) if siblings and Path(siblings).exists() else None
        if sib is not None:
            if sib['contract'] != c:
                raise ValueError('siblings contract mismatch')
            ext = sib['mols']
            for k in ('atoms', 'bonds'):
                m[k] = np.concatenate([m[k], ext[k]])
            m['edges'] = np.concatenate([m['edges'], ext['edges']], 1)
            for k in ('atom_cnt', 'edge_cnt', 'mass'):
                m[k] = np.concatenate([m[k], ext[k]])
            m['fp'] = np.concatenate([m['fp'], ext['fp']])
            m['keys'] = list(m['keys']) + list(ext['keys'])
            m['spec_cnt'] = np.r_[m['spec_cnt'], np.zeros(len(ext['keys']), m['spec_cnt'].dtype)]
            m['spec_off'] = np.r_[m['spec_off'], np.zeros(len(ext['keys']), m['spec_off'].dtype)]
        self.sib_bank = sib['train_bank'] if sib else {}
        self.v3 = sib['v3_pools'] if sib else {}
        self.mols, self.spec = m, s
        self.keys = m['keys']
        key_id = {}
        self.key_id = np.array([key_id.setdefault(k, len(key_id)) for k in self.keys], np.int64)
        self.device = device
        self.g = graph_store(m, device)
        self.fp = torch.as_tensor(np.unpackbits(m['fp'], axis=1)[:, :V.NB]).to(device)
        self.x = torch.as_tensor(s['x']).to(device)
        self.l = torch.as_tensor(s['l'].astype(np.int64)).to(device)
        self.prec = torch.as_tensor(s['prec']).to(device)
        self.add = torch.as_tensor(s['add'].astype(np.int64)).to(device)
        ce = s['ce']
        self.ce = torch.as_tensor(np.nan_to_num(ce, nan=0.0)).to(device)
        self.ce_known = torch.as_tensor(np.isfinite(ce).astype(np.float32)).to(device)
        self.pol = torch.as_tensor(s['pol'].astype(np.float32)).to(device)
        self.inst = torch.as_tensor(s['inst'].astype(np.int64)).to(device)
        self.spec_w = s['w']
        self.spec_off, self.spec_cnt = m['spec_off'], m['spec_cnt']
        self.train_ids = d['train_ids']
        self.v1_ids, self.v2_ids, self.v2_lists = d['v1_ids'], d['v2_ids'], d['v2_lists']
        self.by_form = d['by_form']
        self.formula = m['formula']
        tier = m['tier'][self.train_ids]
        self.tiers = [self.train_ids[tier == t] for t in range(3)]
        tm = m['mass'][self.train_ids]
        o = np.argsort(tm, kind='stable')
        self.mass_sorted_ids, self.mass_sorted = self.train_ids[o], tm[o]

    def spectrum_batch(self, sidx, meta_drop=0.0, gen=None):
        si = torch.as_tensor(sidx, device=self.device)
        add, ce_known = self.add[si].clone(), self.ce_known[si].clone()
        if meta_drop > 0:
            add = torch.where(torch.rand(len(si), device=self.device, generator=gen) < meta_drop,
                              torch.zeros_like(add), add)
            ce_known = torch.where(torch.rand(len(si), device=self.device, generator=gen) < meta_drop,
                                   torch.zeros_like(ce_known), ce_known)
        ce = self.ce[si] * ce_known
        meta = HybridV2.make_meta(self.prec[si], ce, ce_known, self.pol[si], self.inst[si], self.l[si])
        return dict(x=self.x[si], l=self.l[si], meta=meta, add=add, ce=ce, ce_known=ce_known, prec=self.prec[si])


def sample_step(D, rng, B, K, p_sib, mix=(0.40, 0.35, 0.25)):
    n0 = int(round(mix[0] * B)); n1 = int(round(mix[1] * B)); n2 = B - n0 - n1
    pos = np.concatenate([rng.choice(t, min(n, len(t)), replace=False) for t, n in zip(D.tiers, (n0, n1, n2))])
    if len(pos) < B:
        extra = rng.choice(D.train_ids, B - len(pos), replace=False)
        pos = np.unique(np.r_[pos, extra])[:B]
    use_sib = rng.random() < p_sib
    lists = np.zeros((len(pos), K), np.int64)
    for r, i in enumerate(pos):
        cand = []
        if use_sib and int(i) in D.sib_bank:
            sb = D.sib_bank[int(i)]
            cand += rng.choice(sb, min(len(sb), (K - 1) // 2), replace=False).tolist()
        same = D.by_form.get(D.formula[i])
        if same is not None:
            same = same[same != i]
            need = K - 1 - len(cand)
            if len(same):
                cand += rng.choice(same, min(need, len(same)), replace=False).tolist()
        if len(cand) < K - 1:
            p = int(np.searchsorted(D.mass_sorted, D.mols['mass'][i]))
            near = D.mass_sorted_ids[max(0, p - K):p + K]
            near = near[np.argsort(np.abs(D.mols['mass'][near] - D.mols['mass'][i]), kind='stable')]
            have = set(cand) | {int(i)}
            cand += [int(j) for j in near if int(j) not in have][:K - 1 - len(cand)]
        cand = (cand + [int(i)] * K)[:K - 1]
        lists[r] = [int(i)] + cand
    kid = D.key_id[lists]
    valid = np.ones_like(lists, bool)
    for r in range(len(lists)):
        _, first = np.unique(kid[r], return_index=True)
        v = np.zeros(K, bool); v[first] = True
        valid[r] = v & ((kid[r] != kid[r, 0]) | (np.arange(K) == 0))
    sidx = []
    for i in pos:
        o, c = D.spec_off[i], D.spec_cnt[i]
        w = D.spec_w[o:o + c]
        sidx.append(int(o + rng.choice(c, p=w / w.sum())))
    partner = np.full(len(pos), -1, np.int64)
    for r in range(len(pos)):
        for j in lists[r, 1:]:
            if valid[r, list(lists[r]).index(j)] and D.spec_cnt[j] > 0 and D.formula[j] == D.formula[pos[r]]:
                partner[r] = int(D.spec_off[j] + rng.integers(D.spec_cnt[j]))
                break
    return pos, lists, valid, np.asarray(sidx), partner, use_sib


def peak_queries(D, sb, partner, gen, n_part=24, n_off=24, n_uni=8, tol=0.01):
    """Observed peaks (target log1p(100*rel)) + hard negatives: other same-formula spectra peaks, +-1..30 Da offsets
    of real peaks, and a few uniform m/z; negatives within `tol` of an observed peak are invalid."""
    dev = D.device
    x, l, prec = sb['x'], sb['l'], sb['prec']
    B, P = x.shape[:2]
    obs_mz, obs_it = x[..., 0], x[..., 1]
    obs_valid = torch.arange(P, device=dev)[None] < l[:, None]
    pt = torch.as_tensor(np.maximum(partner, 0), device=dev)
    pm = D.x[pt, :n_part, 0] if n_part <= P else D.x[pt][..., 0]
    pv = (pm > 0) & torch.as_tensor(partner >= 0, device=dev)[:, None]
    ridx = (torch.rand(B, n_off, device=dev, generator=gen) * l[:, None].float()).long().clamp_max(P - 1)
    base = torch.gather(obs_mz, 1, ridx)
    sign = torch.where(torch.rand(B, n_off, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    off = base + sign * (1 + 29 * torch.rand(B, n_off, device=dev, generator=gen))
    uni = 50 + (prec[:, None] - 50).clamp_min(1) * torch.rand(B, n_uni, device=dev, generator=gen)
    neg = torch.cat([pm, off, uni], 1)
    nv = torch.cat([pv, torch.ones_like(off, dtype=torch.bool), torch.ones_like(uni, dtype=torch.bool)], 1)
    dist = (neg[:, :, None] - obs_mz[:, None, :]).abs().masked_fill(~obs_valid[:, None, :], 1e9).min(-1).values
    nv = nv & (dist > tol) & (neg > 0) & (neg < prec[:, None] + 1)
    mz = torch.cat([obs_mz, neg], 1)
    tgt = torch.cat([torch.log1p(100 * obs_it), torch.zeros_like(neg)], 1)
    valid = torch.cat([obs_valid, nv], 1)
    observed = torch.cat([obs_valid, torch.zeros_like(nv)], 1)
    return mz, tgt, observed, valid


def forward_terms(net, lp, D, batch, gen, cfg):
    pos, lists, valid_np, sidx, partner, _ = batch
    dev = D.device
    sb = D.spectrum_batch(sidx, cfg['meta_drop'], gen)
    z1, z2, fp_logits = net.encode_spectra(sb['x'], sb['l'], sb['meta'], sb['add'])
    uniq, inv = np.unique(lists, return_inverse=True)
    inv = inv.reshape(lists.shape)
    u_t = torch.as_tensor(uniq, device=dev)
    hg = net.mol_backbone(batch_from_store(D.g, u_t))
    hf = net.fp_features(D.fp[u_t])
    inv_t = torch.as_tensor(inv, device=dev)
    cond = net.condition(sb['add'], sb['ce'], sb['ce_known'])
    e1, e2, e3 = net.mol_heads(hg[inv_t], hf[inv_t], cond[:, None])
    y_list = D.fp[torch.as_tensor(lists, device=dev)].float()
    p = torch.sigmoid(fp_logits.float())
    s_fp = LS.cont_tanimoto(p[:, None], y_list)
    s1 = (z1[:, None] * e1).sum(-1).float()
    s2 = (z2[:, None] * e2).sum(-1).float()
    valid = torch.as_tensor(valid_np, device=dev)
    fp_keep = (torch.rand(len(pos), device=dev, generator=gen) >= cfg['fp_mod_drop']).float()
    parts = {}
    parts['list_res'] = LS.loss_list_res(LS.list_logits(s_fp, s1, s2, lp, fp_keep), valid)
    parts['fp'] = LS.loss_fp(fp_logits, y_list[:, 0], cfg['fp_bce_w'], cfg['fp_tan_w'])
    pi = torch.as_tensor(inv[:, 0], device=dev)
    e1_pairs, _, _ = net.mol_heads(hg[pi][None], hf[pi][None], cond[:, None])
    kid = torch.as_tensor(D.key_id[pos], device=dev)
    parts['global_'] = LS.loss_global(z1, e1_pairs, kid, kid, lp)
    if 'peak' in cfg['terms']:
        mz, tgt, obs, qv = peak_queries(D, sb, partner, cfg.get('gen_peak', gen))  # own RNG: data order term-independent
        pres, inten = net.peak_decode(e3[:, 0], mz, sb['prec'], sb['ce'], sb['ce_known'], sb['add'])
        parts['peak'] = LS.loss_peak(pres, inten, tgt, obs, qv)
    if 'koleo' in cfg['terms']:
        flat_key = torch.as_tensor(D.key_id[lists], device=dev).reshape(-1)
        parts['koleo'] = LS.loss_koleo(e2.reshape(-1, e2.shape[-1]), flat_key)
    return parts, dict(s_fp=s_fp, s1=s1, s2=s2, valid=valid)


@torch.no_grad()
def bn_warm(net, D, n_batches=64, bs=512, seed=0):
    """Fill pool_bn running stats from random training molecules (cumulative average) before step 1."""
    was = net.training
    bn = net.pool_bn
    bn.reset_running_stats()
    mom, bn.momentum = bn.momentum, None
    net.train()
    g = torch.Generator().manual_seed(seed)
    ids = torch.as_tensor(D.train_ids)
    for _ in range(n_batches):
        b = ids[torch.randint(len(ids), (bs,), generator=g)].to(D.fp.device)
        net.mol_backbone(batch_from_store(D.g, b))
    bn.momentum = mom
    net.train(was)


def trunk_params(net):
    return [p for n, p in net.named_parameters() if n.startswith(TRUNK) or n in TRUNK_EXACT]


def mol_trunk_params(net):
    return [p for n, p in net.named_parameters() if n.startswith(MOL_TRUNK)]


def grad_norms(parts, params, weights):
    out = {}
    for k, v in parts.items():
        g = torch.autograd.grad(weights[k] * v, params, retain_graph=True, allow_unused=True)
        out[k] = math.sqrt(float(sum(float((x.float() ** 2).sum()) for x in g if x is not None)))
    return out


@torch.inference_mode()
def residual_basis(net, D, ids, n_drop=20, chunk=512):
    """Orthonormal basis of PCs n_drop+1..256 of the concatenated [e1|e2|e3] (UNKNOWN condition) over `ids`."""
    dev = D.device
    es = []
    for i in range(0, len(ids), chunk):
        ct = torch.as_tensor(ids[i:i + chunk], device=dev)
        hg = net.mol_backbone(batch_from_store(D.g, ct))
        hf = net.fp_features(D.fp[ct])
        cond = net.condition(torch.zeros(1, dtype=torch.long, device=dev), torch.zeros(1, device=dev),
                             torch.zeros(1, device=dev))
        e1, e2, e3 = net.mol_heads(hg, hf, cond)
        es.append(torch.cat([e1, e2, e3], -1).float())
    e = torch.cat(es)
    e = e - e.mean(0, keepdim=True)
    _, _, vt = torch.linalg.svd(e.cpu().double(), full_matrices=True)   # small [n, 256]: CPU avoids cusolver handle OOM
    return vt[n_drop:].T.contiguous().float().to(e.device)


@torch.inference_mode()
def score_lists(net, D, queries, lists_of, max_spec=8, resid=None):
    """Per-candidate features (s1, s2, s_fp, s_peak), averaged over up to `max_spec` spectra of each query."""
    net.eval()
    dev = D.device
    names = LS.FEATURES + (('s_resid',) if resid is not None else ())
    feats, valids, truths, used = {k: [] for k in names}, [], [], []
    Kmax = max(len(lists_of[q]) for q in queries)
    for q in queries:
        cand = np.asarray(lists_of[q])
        o, c = D.spec_off[q], D.spec_cnt[q]
        if c == 0:
            continue
        sidx = np.arange(o, o + min(c, max_spec))
        sb = D.spectrum_batch(sidx)
        z1, z2, fl = net.encode_spectra(sb['x'], sb['l'], sb['meta'], sb['add'])
        ct = torch.as_tensor(cand, device=dev)
        hg = net.mol_backbone(batch_from_store(D.g, ct))
        hf = net.fp_features(D.fp[ct])
        cond = net.condition(sb['add'], sb['ce'], sb['ce_known'])
        e1, e2, e3 = net.mol_heads(hg[None], hf[None], cond[:, None])
        s1 = (z1[:, None] * e1).sum(-1).mean(0)
        s2 = (z2[:, None] * e2).sum(-1).mean(0)
        sfp = LS.cont_tanimoto(torch.sigmoid(fl.float())[:, None], D.fp[ct].float()[None]).mean(0)
        speak = net.peak_score(e3, sb['x'], sb['l'], sb['prec'], sb['ce'], sb['ce_known'], sb['add']).mean(0)
        vals = [s1, s2, sfp, speak]
        if resid is not None:
            zc = torch.cat([z1, z2, torch.zeros_like(e3[:, 0])], -1).float() @ resid
            ec = torch.cat([e1, e2, e3], -1).float() @ resid
            vals.append((zc[:, None] * ec).sum(-1).mean(0))
        pad = Kmax - len(cand)
        for k, v in zip(names, vals):
            feats[k].append(torch.nn.functional.pad(v.float().cpu(), (0, pad)))
        kid = D.key_id[cand]
        _, first = np.unique(kid, return_index=True)
        vv = np.zeros(Kmax, bool); vv[first] = True
        valids.append(torch.as_tensor(vv))
        truths.append(int(np.where(cand == q)[0][0]) if (cand == q).any() else -1)
        used.append(q)
    net.train()
    return {k: torch.stack(v) for k, v in feats.items()}, torch.stack(valids), torch.as_tensor(truths), used


def mrr_at25(score, valid, truth):
    s = score.masked_fill(~valid, float('-inf'))
    t = s[torch.arange(len(s)), truth]
    rank = (s > t[:, None]).sum(1) + 1
    rr = torch.where(rank <= 25, 1.0 / rank.double(), torch.zeros_like(rank, dtype=torch.float64))
    return float(rr.mean()), float((rank == 1).double().mean())


def evaluate(net, D, ids, lists_of, calib=None):
    was = net.training
    net.eval()
    with torch.inference_mode():
        allc = np.unique(np.concatenate([np.asarray(lists_of[q]) for q in ids]))
        resid = residual_basis(net, D, allc)
    feats, valid, truth, used = score_lists(net, D, ids, lists_of, resid=resid)
    net.train(was)
    ok = truth >= 0
    feats = {k: v[ok].clone() for k, v in feats.items()}
    valid, truth = valid[ok].clone(), truth[ok].clone()
    res = {'n': int(ok.sum())}
    for k in feats:
        res[f'mrr_{k}'], res[f'top1_{k}'] = mrr_at25(feats[k].double(), valid, truth)
    res['mrr_s_resid_note'] = 'PC 21..256 of [e1|e2|e3] vs [z1|z2|0]; PCs over this eval set candidates'
    floors = calib['floors'] if calib else LS.default_floors(feats, valid)
    w = calib['weights'] if calib else LS.calibrate(feats, valid, truth, floors)
    res['mrr_calibrated'], res['top1_calibrated'] = mrr_at25(LS.calibrated_score(feats, valid, w, floors), valid, truth)
    res['random_mrr'] = float(np.mean([sum(1 / r for r in range(1, min(int(n), 25) + 1)) / int(n)
                                       for n in valid.sum(1)]))
    return res, dict(weights=w, floors=floors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', required=True)
    ap.add_argument('--siblings', default='')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--size', default='M')
    ap.add_argument('--no-pool-max', action='store_true')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--list', type=int, default=32)
    ap.add_argument('--p-sib', type=float, default=0.35)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--terms', default='base,peak,koleo')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--grad-step', type=int, default=100)
    ap.add_argument('--eval-n', type=int, default=400)
    ap.add_argument('--w-fp', type=float, default=LS.WEIGHTS['fp'])
    ap.add_argument('--fp-bce-w', type=float, default=LS.FP_BCE_W)
    ap.add_argument('--fp-tan-w', type=float, default=LS.FP_TAN_W)
    ap.add_argument('--w-peak', type=float, default=LS.WEIGHTS['peak'])
    ap.add_argument('--tau-freeze', type=int, default=500)
    ap.add_argument('--no-fp-bias-init', action='store_true')
    ap.add_argument('--sched', default='const', choices=['const', 'cosine'])
    ap.add_argument('--eval-every', type=int, default=0)
    ap.add_argument('--fail-step', type=int, default=0)
    ap.add_argument('--fail-sec', type=float, default=0.25)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = torch.device(a.device)
    gen = torch.Generator(device=dev); gen.manual_seed(SEED)
    gen_peak = torch.Generator(device=dev); gen_peak.manual_seed(SEED + 1)
    t0 = time.time()
    D = Data(a.prepared, a.siblings, dev)
    terms = set(a.terms.replace('base', 'list_res,fp,global_').split(','))
    cfg = dict(meta_drop=0.10, fp_mod_drop=0.175, terms=terms, fp_bce_w=a.fp_bce_w, fp_tan_w=a.fp_tan_w,
               gen_peak=gen_peak)
    weights = dict(LS.WEIGHTS, fp=a.w_fp, peak=a.w_peak)
    net = HybridV2(a.size, pool_max=not a.no_pool_max).to(dev)
    np_ids = torch.as_tensor(D.tiers[0], device=dev)
    fp_bias = LS.np_logodds_bias(D.fp[np_ids])
    if not a.no_fp_bias_init:
        with torch.no_grad():
            net.fp_head.bias.copy_(fp_bias)
    bn_warm(net, D)
    init_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    lp = LS.LossParams().to(dev)
    wrap = Trainable(net, lp)
    opt = build_optimizer(wrap, lr=a.lr, fused=dev.type == 'cuda')
    qk = QKClip(net)
    amp = dev.type == 'cuda'
    print(f'data {time.time() - t0:.0f}s params {n_params(net) / 1e6:.2f}M train {len(D.train_ids)} '
          f'sib_bank {len(D.sib_bank)} v3 {len(D.v3)} terms {sorted(terms)}', flush=True)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    hist, gnorms, times = [], {}, []
    params, mparams = trunk_params(net), mol_trunk_params(net)
    meta_ck = dict(cfg=net.cfg, contract=dict(nb=V.NB, fp_sha=V.FP_KEEP_SHA256, graph=V.GRAPH_CONTRACT, maxp=V.MAXP),
                   terms=sorted(terms), weights=weights, fp_loss=dict(bce_w=a.fp_bce_w, tan_w=a.fp_tan_w),
                   tau_freeze=a.tau_freeze, fp_bias_init=not a.no_fp_bias_init, sched=a.sched, lr=a.lr,
                   warmup=a.warmup, steps=a.steps, seed=SEED)
    rng_e = np.random.default_rng(0)
    v2q = [int(q) for q in rng_e.permutation(list(D.v2_lists))[:a.eval_n]]
    v3q = [int(q) for q in list(D.v3)[:a.eval_n]] if D.v3 else []
    evals, best = [], dict(v2=-1.0, step=0)

    def periodic_eval(step):
        te = time.time()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        r2, cal = evaluate(net, D, v2q, D.v2_lists)
        r3 = evaluate(net, D, v3q, D.v3, cal)[0] if v3q else None
        rec = dict(step=step, v2=r2, v3=r3, calibration=cal, sec=time.time() - te)
        evals.append(rec)
        if r2['mrr_calibrated'] > best['v2']:
            best.update(v2=r2['mrr_calibrated'], step=step)
            torch.save(dict(meta_ck, model=net.state_dict(), loss_params=lp.state_dict(), step=step, calibration=cal,
                            init_model=init_state, v2=r2, v3=r3), a.out / 'hybrid_v2_best.pt')
        (a.out / 'evals.json').write_text(json.dumps(dict(evals=evals, best=best), default=float))
        print(json.dumps(dict(eval_step=step, v2_cal=round(r2['mrr_calibrated'], 4),
                              v2={k[4:]: round(v, 4) for k, v in r2.items() if k.startswith('mrr_s') and isinstance(v, float)},
                              v3_cal=round(r3['mrr_calibrated'], 4) if r3 else None, best=best,
                              sec=round(rec['sec'], 1))), flush=True)
    for step in range(1, a.steps + 1):
        ts = time.time()
        lr = a.lr * min(1.0, step / a.warmup)
        if a.sched == 'cosine' and step > a.warmup:
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))
        for gr in opt.param_groups:
            gr['lr'] = lr
        batch = sample_step(D, rng, a.batch, a.list, a.p_sib)
        tsamp = time.time() - ts
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            parts, _ = forward_terms(net, lp, D, batch, gen, cfg)
        loss = LS.total_loss(parts, weights, enabled=terms)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at step {step}: {parts}')
        if step == a.grad_step or (a.smoke and step in (1, a.steps)):
            gnorms[step] = dict(spectrum_encoder=grad_norms(parts, params, weights),
                                mol_gnn=grad_norms(parts, mparams, weights))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrap.parameters(), 1.0)
        opt.step()
        lp.project()
        if step <= a.tau_freeze:
            with torch.no_grad():
                for t in (lp.tau_fp, lp.tau_1, lp.tau_2):
                    t.fill_(LS.TAU_INIT)
        if step % 25 == 0:
            sb = D.spectrum_batch(batch[3][:32])
            qk.clip(qk.probe(sb['x'], sb['l'], sb['meta'], sb['add']))
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - ts
        times.append(dt)
        rec = dict(step=step, loss=float(loss), sec=dt, sample_sec=tsamp, sib=bool(batch[5]),
                   **{k: float(v) for k, v in parts.items()},
                   **{n: float(t) for n, t in zip(('tau_fp', 'tau_1', 'tau_2'), lp.taus())})
        hist.append(rec)
        if step % 10 == 0 or step == 1:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if a.fail_step and step == a.fail_step:
            sps = float(np.median(times[10:]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else float('nan')
            ff = dict(step=step, sec_per_step_median=sps, peak_mem_GiB=mem, threshold=a.fail_sec,
                      gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu', ok=sps <= a.fail_sec)
            (a.out / 'failfast.json').write_text(json.dumps(ff))
            print('FAILFAST', json.dumps(ff), flush=True)
            if not ff['ok']:
                sys.exit(3)
        if a.eval_every and (step % a.eval_every == 0 or step == a.steps):
            periodic_eval(step)
    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else float('nan')
    ck = dict(model=net.state_dict(), loss_params=lp.state_dict(), cfg=net.cfg, step=a.steps,
              contract=dict(nb=V.NB, fp_sha=V.FP_KEEP_SHA256, graph=V.GRAPH_CONTRACT, maxp=V.MAXP),
              terms=sorted(terms), weights=weights, fp_loss=dict(bce_w=a.fp_bce_w, tan_w=a.fp_tan_w),
              tau_freeze=a.tau_freeze, fp_bias_init=not a.no_fp_bias_init)
    t_e = time.time()
    if evals and evals[-1]['step'] == a.steps:      # final periodic eval already covers the last step
        v2_res, v3_res, calib = evals[-1]['v2'], evals[-1]['v3'], evals[-1]['calibration']
    else:
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        v2_res, calib = evaluate(net, D, v2q, D.v2_lists)
        v3_res = evaluate(net, D, v3q, D.v3, calib)[0] if D.v3 else None
    ck['calibration'] = calib
    ck['init_model'] = init_state
    torch.save(ck, a.out / 'hybrid_v2_smoke.pt')
    st = np.asarray(times[10:] or times)
    summary = dict(params_M=round(n_params(net) / 1e6, 3), size=a.size, batch=a.batch, list=a.list,
                   steps=a.steps, terms=sorted(terms), device=str(dev), weights=weights,
                   fp_loss=dict(bce_w=a.fp_bce_w, tan_w=a.fp_tan_w), tau_freeze=a.tau_freeze,
                   fp_bias_init=not a.no_fp_bias_init,
                   gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
                   peak_mem_GiB=round(peak_mem, 3), sec_per_step_median=float(np.median(st)),
                   sec_per_step_mean=float(st.mean()), sample_sec_median=float(np.median([h['sample_sec'] for h in hist])),
                   grad_norms=gnorms, first=hist[0], last=hist[-1],
                   loss_first10_mean={k: float(np.mean([h[k] for h in hist[:10]])) for k in parts},
                   loss_last10_mean={k: float(np.mean([h[k] for h in hist[-10:]])) for k in parts},
                   v2=v2_res, v3=v3_res, eval_sec=time.time() - t_e, calibration=calib,
                   prep_report=D.report, wall_sec=time.time() - t0, sched=a.sched, best=best,
                   evals=[dict(step=e['step'], v2_cal=e['v2']['mrr_calibrated'],
                               v3_cal=e['v3']['mrr_calibrated'] if e['v3'] else None) for e in evals])
    (a.out / 'history.json').write_text(json.dumps(hist))
    (a.out / 'smoke_summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != 'prep_report'}, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
