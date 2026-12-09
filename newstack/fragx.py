"""FragX: peak <-> fragment cross-encoder for same-formula isomer discrimination.

A candidate molecule becomes a set of fragment tokens: every connected heavy-atom fragment left after breaking 1 or
2 bonds (3 for small molecules), deduplicated by elemental formula. Each spectrum peak attends to the candidate's
fragments with an attention bias computed from the mass match |m/z - (fragment mass + ion offset + k H)|,
k in -2..2, plus a learned "unexplained" null token. Shared fragments give identical evidence to every isomer, so the
listwise loss over same-formula candidates can only be lowered by the fragments that differ.
"""
import math
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROTON = 1.007276466621
H = 1.00782503207
MONO = {'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'P': 30.97376163,
        'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'Si': 27.9769265325,
        'B': 11.0093054, 'Se': 79.9165213}
EL = ('C', 'N', 'O', 'S', 'P')            # explicit count channels; halogens and the rest are pooled
NFEAT = 14
FMAX = 192
PMAX = 40
KSHIFT = (-2, -1, 0, 1, 2)


def enumerate_fragments(smiles, max3=30, fmax=FMAX):
    """(masses float64 [F], feats float32 [F, NFEAT]) for one molecule, or None. Fragment 0 is the whole molecule."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    n = mol.GetNumAtoms()
    if n > 120:
        return None
    sym, hs, arom, ring = [], [], [], []
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s not in MONO:
            return None
        sym.append(s); hs.append(a.GetTotalNumHs()); arom.append(a.GetIsAromatic()); ring.append(a.IsInRing())
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = len(bonds)
    adj = [[] for _ in range(n)]
    for bi, (u, v) in enumerate(bonds):
        adj[u].append((v, bi)); adj[v].append((u, bi))
    seen = {(1 << n) - 1: 0}

    def comps(removed):
        left, out = (1 << n) - 1, []
        while left:
            s = (left & -left).bit_length() - 1
            mask, stack = 1 << s, [s]
            while stack:
                x = stack.pop()
                for y, bi in adj[x]:
                    if bi not in removed and not mask >> y & 1:
                        mask |= 1 << y; stack.append(y)
            out.append(mask); left &= ~mask
        return out

    for k in ((1, 2, 3) if nb <= max3 else (1, 2)):
        for sub in combinations(range(nb), k):
            for mask in comps(set(sub)):
                if mask not in seen:
                    seen[mask] = k
    by_formula = {}
    for mask, k in seen.items():
        idx = [i for i in range(n) if mask >> i & 1]
        cnt = [sum(sym[i] == e for i in idx) for e in EL]
        other = len(idx) - sum(cnt)
        nh = sum(hs[i] for i in idx)
        key = tuple(cnt) + (other, nh, tuple(sorted(sym[i] for i in idx if sym[i] not in EL)))
        m = sum(MONO[sym[i]] for i in idx) + nh * H
        rec = by_formula.get(key)
        if rec is None or k < rec[1]:
            by_formula[key] = [m, k, len(idx), sum(arom[i] for i in idx), sum(ring[i] for i in idx), cnt, other, nh,
                               (rec[8] if rec else 0) + 1]
        else:
            rec[8] += 1
    recs = sorted((r for r in by_formula.values() if r[0] >= 39.0 or r[1] == 0),
                  key=lambda r: (r[1], -r[2]))[:fmax]   # no peaks below 40 Da
    masses = np.array([r[0] for r in recs], np.float64)
    feats = np.zeros((len(recs), NFEAT), np.float32)
    for i, (m, k, nh_, ar, rg, cnt, other, nh, mult) in enumerate(recs):
        feats[i] = [m / 500.0, k / 3.0, nh_ / n, ar / max(nh_, 1), rg / max(nh_, 1), *(c / 20.0 for c in cnt),
                    other / 5.0, nh / 40.0, math.log1p(mult) / 3.0, nh_ / 60.0]
    return masses, feats


def prep_peaks(mz, it, neutral_mass=None, pmax=PMAX):
    """Top-`pmax` peaks by intensity, relative intensity; drops peaks above neutral mass + 2.5."""
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 40) & (it > 0)
    if neutral_mass is not None and np.isfinite(neutral_mass):
        ok &= mz < neutral_mass + 2.5
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    sel = np.argsort(-it)[:pmax]
    return mz[sel], it[sel] / it[sel].max()


def fourier(x, n, lo, hi):
    f = torch.exp(torch.linspace(math.log(lo), math.log(hi), n, device=x.device))
    a = x[..., None] * f * 2 * math.pi
    return torch.cat([a.sin(), a.cos()], -1)


class CrossBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, bias):
        """x [N, P, d] peaks; mem [N, F, d] fragments; bias [N, H, P, F] (-inf on padding)."""
        N, P, d = x.shape
        q = self.q(self.nq(x)).view(N, P, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.nk(mem)).view(N, mem.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(N, P, d)))
        return x + self.drop(self.ff(x))


class SelfBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.att = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)

    def forward(self, x, pad):
        return self.att(x, src_key_padding_mask=pad)


class FragX(nn.Module):
    def __init__(self, d=128, heads=4, n_cross=3, n_self_peak=2, n_self_frag=1, dropout=0.1, nrbf=16):
        super().__init__()
        self.cfg = dict(d=d, heads=heads, n_cross=n_cross, n_self_peak=n_self_peak, n_self_frag=n_self_frag,
                        dropout=dropout, nrbf=nrbf)
        self.h, self.nrbf = heads, nrbf
        self.peak_in = nn.Sequential(nn.Linear(2 * 24 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.mode = nn.Embedding(2, d)
        self.frag_in = nn.Sequential(nn.Linear(NFEAT + 2 * 16, d), nn.GELU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.peak_self = nn.ModuleList([SelfBlock(d, heads, dropout) for _ in range(n_self_peak)])
        self.frag_self = nn.ModuleList([SelfBlock(d, heads, dropout) for _ in range(n_self_frag)])
        self.cross = nn.ModuleList([CrossBlock(d, heads, dropout) for _ in range(n_cross)])
        # mass-match bias: RBF over |delta| in ppm (0..30) + which H shift, per layer and head
        self.bias_mlp = nn.Sequential(nn.Linear(nrbf + len(KSHIFT) + 1, 64), nn.GELU(),
                                      nn.Linear(64, heads * n_cross))
        self.null_bias = nn.Parameter(torch.zeros(n_cross, heads))
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def match_features(self, mz, mode, fm):
        """mz [B, P], mode [B], fm [B, K, F] -> [B, K, P, F, nrbf + 6] mass-match features (fp32)."""
        off = torch.where(mode == 0, PROTON, -PROTON).to(fm.dtype)[:, None, None, None, None]
        sh = torch.tensor(KSHIFT, dtype=fm.dtype, device=fm.device) * H
        ion = fm[:, :, None, :, None] + off + sh                       # [B, K, 1, F, 5]
        dlt = (mz[:, None, :, None, None] - ion).abs()                  # [B, K, P, F, 5]
        dmin, kbest = dlt.min(-1)
        ppm = dmin / mz[:, None, :, None].clamp_min(1.0) * 1e6
        cen = torch.linspace(0, 30, self.nrbf, device=fm.device)
        rbf = torch.exp(-((ppm[..., None] - cen) / 2.0) ** 2)
        hit = (ppm < 15).to(fm.dtype)[..., None]
        return torch.cat([rbf, F.one_hot(kbest, len(KSHIFT)).to(fm.dtype), hit], -1)

    def forward(self, mz, it, pmask, mode, fm, ff, fmask):
        """mz, it, pmask [B, P]; mode [B]; fm [B, K, F] masses; ff [B, K, F, NFEAT]; fmask [B, K, F] -> [B, K]."""
        B, P = mz.shape
        K, Fn = fm.shape[1], fm.shape[2]
        it = it.float()
        x = self.peak_in(torch.cat([fourier(mz.float() / 1000.0, 24, 1.0, 2000.0), torch.log(it.clamp_min(1e-4))[..., None]
                                    / 4.0], -1)) + self.mode(mode)[:, None]
        for blk in self.peak_self:
            x = blk(x, ~pmask)
        fx = self.frag_in(torch.cat([ff.float(), fourier(fm.float() / 1000.0, 16, 1.0, 2000.0)], -1))
        fx = fx.view(B * K, Fn, -1)
        fpad = ~fmask.view(B * K, Fn)
        for blk in self.frag_self:
            fx = blk(fx, fpad)
        mem = torch.cat([self.null.expand(B * K, 1, -1), fx], 1)        # [BK, 1+F, d]
        mf = self.match_features(mz.to(torch.float64), mode, fm.to(torch.float64))
        bias_all = self.bias_mlp(mf.float()).view(B, K, P, Fn, len(self.cross), self.h)
        neg = torch.zeros(B * K, 1, 1, 1 + Fn, device=mz.device)
        neg[..., 1:] = torch.where(fpad[:, None, None, :], float('-inf'), 0.0)
        xk = x[:, None].expand(B, K, P, -1).reshape(B * K, P, -1)
        for li, blk in enumerate(self.cross):
            b = bias_all[..., li, :].permute(0, 1, 4, 2, 3).reshape(B * K, self.h, P, Fn)
            nb = self.null_bias[li].view(1, self.h, 1, 1).expand(B * K, self.h, P, 1)
            xk = blk(xk, mem, torch.cat([nb, b], -1) + neg)
        w = (it * pmask).sqrt()
        w = (w / w.sum(1, keepdim=True).clamp_min(1e-6)).repeat_interleave(K, 0)[..., None]
        pooled = (xk * w).sum(1)
        mx = xk.masked_fill(~pmask.repeat_interleave(K, 0)[..., None], -1e4).max(1).values
        return self.out(torch.cat([pooled, mx], -1)).view(B, K)
