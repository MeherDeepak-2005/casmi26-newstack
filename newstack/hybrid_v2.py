"""HybridV2: peak-set transformer spectrum tower <-> 4-layer residual/JK GNN molecule tower with (adduct, CE) FiLM.

Subspaces (each slice L2-normalized independently):
  molecule  e1 (64, GNN + FP MLP), e2 (128, GNN only), e3 (64, GNN only)
  spectrum  z1 (64), z2 (128), fp_logits (3,176)
No descriptor inputs. Peak-query decoder f(e3, phi(m/z, neutral loss, CE, adduct)) -> log(1 + intensity).
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

import v2_common as V

SIZES = {
    'S': dict(width=192, heads=6, layers=4, ffn_dim=480, graph_width=128, fp_width=128),
    'M': dict(width=256, heads=8, layers=4, ffn_dim=512, graph_width=192, fp_width=128),
    'L': dict(width=384, heads=8, layers=6, ffn_dim=960, graph_width=256, fp_width=256),
}
NMETA = 10
E1, E2, E3 = 64, 128, 64


@dataclass
class GraphBatch:
    atoms: torch.Tensor
    edges: torch.Tensor
    bonds: torch.Tensor
    graph_index: torch.Tensor
    sizes: torch.Tensor
    num_graphs: int


def batch_from_store(store, ids):
    """Gather graphs `ids` (LongTensor) from a flat store into one disconnected GraphBatch (all on store device)."""
    dev = ids.device
    sizes = store['atom_cnt'][ids]
    a_start = store['atom_off'][ids]
    cum_a = sizes.cumsum(0) - sizes
    n_atoms = int(sizes.sum())
    gi = torch.repeat_interleave(torch.arange(len(ids), device=dev), sizes)
    a_idx = torch.arange(n_atoms, device=dev) + torch.repeat_interleave(a_start - cum_a, sizes)
    es = store['edge_cnt'][ids]
    e_start = store['edge_off'][ids]
    cum_e = es.cumsum(0) - es
    n_e = int(es.sum())
    if n_e:
        e_idx = torch.arange(n_e, device=dev) + torch.repeat_interleave(e_start - cum_e, es)
        edges = store['edges'][:, e_idx].long() + torch.repeat_interleave(cum_a, es)[None]
        bonds = store['bonds'][e_idx].float()
    else:
        edges = torch.zeros((2, 0), dtype=torch.long, device=dev)
        bonds = torch.zeros((0, V.BOND_DIM), device=dev)
    return GraphBatch(store['atoms'][a_idx].float(), edges, bonds, gi, sizes, len(ids))


def graph_store(mols, device):
    ac, ec = torch.as_tensor(mols['atom_cnt']), torch.as_tensor(mols['edge_cnt'])
    return dict(atoms=torch.as_tensor(mols['atoms']).to(device), edges=torch.as_tensor(mols['edges']).to(device),
                bonds=torch.as_tensor(mols['bonds']).to(device), atom_cnt=ac.long().to(device),
                edge_cnt=ec.long().to(device), atom_off=(ac.cumsum(0) - ac).long().to(device),
                edge_off=(ec.cumsum(0) - ec).long().to(device))


class EncoderBlock(nn.Module):
    """Pre-LN Transformer block with SDPA pairwise attention bias and SwiGLU FFN (as spec2mol_r_model)."""

    def __init__(self, width, heads, ffn_dim, dropout):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, width // heads, dropout
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.w12 = nn.Linear(width, 2 * ffn_dim)
        self.w3 = nn.Linear(ffn_dim, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        h = self.norm1(x)
        b, s, d = h.shape
        q, k, v = self.qkv(h).view(b, s, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, s, d)))
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(self.drop(F.silu(g) * u)))


class BondMessageBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.message = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_h, edges):
        src, dst = edges
        x = self.norm(h)
        msg = self.message(torch.cat([x[src], edge_h], -1))
        agg = h.new_zeros(h.shape).index_add(0, dst, msg.to(h.dtype))
        deg = h.new_zeros(len(h)).index_add(0, dst, h.new_ones(len(dst)))
        agg = agg / deg.clamp_min(1).sqrt()[:, None]
        return h + self.drop(self.update(torch.cat([x, agg], -1)))


RW_STEPS, SPD_MAX = 16, 16          # RWSE walk lengths 1..16; SPD buckets 0..16 + 17 = unreachable / > 16 / pad


@torch.no_grad()
def chunk_structure(g, gids, slot, rwse_out=None):
    """Dense structure for the graphs `gids` of GraphBatch g, padded to their own max size:
    returns dict(nidx = flat node ids of the chunk, lg/sl = (chunk-local graph, slot) per node, dist [b, n, n] SPD
    buckets 0..17, valid [b, n]) and the chunk's RWSE [len(nidx), 16] (fp32)."""
    dev = g.atoms.device
    b = len(gids)
    sizes = g.sizes[gids]
    n = int(sizes.max())
    lg_of = torch.full((g.num_graphs,), -1, dtype=torch.long, device=dev)
    lg_of[gids] = torch.arange(b, device=dev)
    node_lg = lg_of[g.graph_index]
    nidx = (node_lg >= 0).nonzero().squeeze(1)
    lg, sl = node_lg[nidx], slot[nidx]
    with torch.autocast(device_type=dev.type, enabled=False):
        A = torch.zeros(b, n, n, device=dev)
        if g.edges.shape[1]:
            src, dst = g.edges
            el = node_lg[src]
            m = el >= 0
            src, dst, el = src[m], dst[m], el[m]
            A[el, slot[src], slot[dst]] = 1.0
            A[el, slot[dst], slot[src]] = 1.0
        P = A / A.sum(-1, keepdim=True).clamp_min(1)
        rw, Pk = [], P
        for _ in range(RW_STEPS):
            rw.append(torch.diagonal(Pk, dim1=-2, dim2=-1))
            Pk = Pk @ P
        rwse = torch.stack(rw, -1)[lg, sl]
        eye = torch.eye(n, device=dev, dtype=torch.bool).expand(b, n, n)
        dist = torch.full((b, n, n), SPD_MAX + 1, device=dev, dtype=torch.long)
        dist[eye] = 0
        reach = eye.float()
        for k in range(1, SPD_MAX + 1):
            new = (reach @ A + reach) > 0
            dist[new & (reach == 0)] = k
            reach = new.float()
    valid = torch.arange(n, device=dev)[None] < sizes[:, None]
    return dict(nidx=nidx, lg=lg, sl=sl, dist=dist, valid=valid), rwse


@torch.no_grad()
def plan_chunks(sizes, budget, max_graphs):
    """Sort graphs by atom count and cut greedy chunks with len(chunk) * max_atoms(chunk)^2 <= budget
    (a single over-budget graph gets its own chunk). Returns a list of graph-index tensors."""
    order = torch.argsort(sizes, stable=True)
    s = sizes[order].tolist()
    chunks, start = [], 0
    for i, m in enumerate(s):
        if i > start and ((i - start + 1) * m * m > budget or i - start + 1 > max_graphs):
            chunks.append(order[start:i])
            start = i
    chunks.append(order[start:])
    return chunks


def graph_slots(g):
    start = g.sizes.cumsum(0) - g.sizes
    return torch.arange(len(g.graph_index), device=g.atoms.device) - start[g.graph_index]


@torch.no_grad()
def dense_structure(g):
    """Whole batch as one chunk: (slot, RWSE [n_atoms, 16], SPD buckets [G, N, N], valid [G, N])."""
    slot = graph_slots(g)
    st, rwse = chunk_structure(g, torch.arange(g.num_graphs, device=g.atoms.device), slot)
    out = torch.empty_like(rwse)
    out[st['nidx']] = rwse
    return slot, out, st['dist'], st['valid']


class GlobalAttnBlock(nn.Module):
    """GraphGPS global branch: pre-LN multi-head self-attention over all atoms of each molecule with a learnable
    shortest-path-distance bias, then a SwiGLU FFN. Runs per size-sorted chunk (each padded to its own max)."""

    def __init__(self, width, heads, dropout, spd_emb):
        super().__init__()
        self.heads, self.hd, self.dropout = heads, width // heads, dropout
        self.spd_emb = spd_emb                     # nn.Embedding(SPD_MAX + 2, heads)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.w12 = nn.Linear(width, 2 * width)
        self.w3 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def attend(self, h, structs, inv):
        """h [n_atoms, w] in batch order; structs from chunk_structure; inv = inverse of cat(nidx)."""
        outs = []
        for st in structs:
            xn = self.norm1(h[st['nidx']])            # autocast may return fp32 here while h is bf16
            b, n = st['valid'].shape
            x = xn.new_zeros(b, n, xn.shape[-1])
            x[st['lg'], st['sl']] = xn
            q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.hd).unbind(2)
            bias = self.spd_emb(st['dist']).permute(0, 3, 1, 2).to(q.dtype)
            bias = bias.masked_fill(~st['valid'][:, None, None, :], float('-inf'))
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
            outs.append(self.out(a.transpose(1, 2).reshape(b, n, -1))[st['lg'], st['sl']])
        return torch.cat(outs)[inv]                    # back to batch order

    def ffn(self, h):
        a, u = self.w12(self.norm2(h)).chunk(2, -1)
        return h + self.drop(self.w3(self.drop(F.silu(a) * u)))


def fourier(x, w):
    a = x.unsqueeze(-1) * w
    return torch.cat([a.sin(), a.cos()], -1)


class HybridV2(nn.Module):
    def __init__(self, size='M', nb=V.NB, dropout=0.1, fp_bit_dropout=0.1, nfreq=20, npair_freq=12, cond_dim=64,
                 graph_depth=4, peak_freq=12, pool_max=True, graph_heads=8, attn_chunk=2048, pool_ln=False,
                 attn_budget=1 << 19):
        super().__init__()
        c = SIZES[size]
        self.cfg = dict(size=size, nb=nb, dropout=dropout, fp_bit_dropout=fp_bit_dropout, nfreq=nfreq,
                        npair_freq=npair_freq, cond_dim=cond_dim, graph_depth=graph_depth, peak_freq=peak_freq,
                        pool_max=pool_max, graph_heads=graph_heads, attn_chunk=attn_chunk, attn_budget=attn_budget,
                        pool_ln=pool_ln)
        w, g, fw = c['width'], c['graph_width'], c['fp_width']
        self.nb, self.heads, self.fp_bit_dropout = nb, c['heads'], fp_bit_dropout
        self.register_buffer('w', 2 * math.pi / torch.logspace(math.log10(1000.0), math.log10(0.1), nfreq))
        self.register_buffer('wp', 2 * math.pi / torch.logspace(math.log10(1000.0), math.log10(0.1), npair_freq))
        self.register_buffer('wq', 2 * math.pi / torch.logspace(math.log10(1000.0), math.log10(0.5), peak_freq))
        # ---- spectrum tower
        self.peak = nn.Sequential(nn.Linear(8 + 4 * nfreq, w), nn.GELU(), nn.Linear(w, w))
        self.pair_bias = nn.Sequential(nn.Linear(4 + 2 * npair_freq, 32), nn.SiLU(), nn.Linear(32, c['heads']))
        self.meta = nn.Sequential(nn.Linear(NMETA, w), nn.GELU(), nn.Linear(w, w))
        self.adduct = nn.Embedding(V.NADD, w)          # row 0 = UNKNOWN_ADDUCT
        self.adduct_peak = nn.Embedding(V.NADD, w)
        self.unk_ce = nn.Parameter(torch.zeros(w))     # UNKNOWN_CE token (spectrum side)
        self.cls = nn.Parameter(torch.zeros(w))
        self.blocks = nn.ModuleList([EncoderBlock(w, c['heads'], c['ffn_dim'], dropout) for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(w)
        self.z1_head = nn.Linear(w, E1)
        self.z2_head = nn.Linear(w, E2)
        self.fp_head = nn.Linear(w, nb)
        # ---- molecule tower
        self.atom_in = nn.Linear(V.ATOM_DIM, g)
        self.bond_in = nn.Linear(V.BOND_DIM, g)
        self.rw_in = nn.Linear(RW_STEPS, g)
        self.gnn = nn.ModuleList([BondMessageBlock(g, dropout) for _ in range(graph_depth)])
        # GraphGPS: global SPD-biased self-attention branch in every layer (one SPD bias table per layer)
        self.gps = nn.ModuleList([GlobalAttnBlock(g, graph_heads, dropout, nn.Embedding(SPD_MAX + 2, graph_heads))
                                  for _ in range(graph_depth)])
        # size-sorted attention chunks: len(chunk) * max_atoms(chunk)^2 <= attn_budget, at most attn_chunk graphs
        # (2^19: ~6 chunks per B64xK32 step, padded attention cells 15.8M -> 2.7M vs 1.9M unpadded)
        self.attn_budget, self.attn_chunk = attn_budget, attn_chunk
        self.jk = nn.Linear((graph_depth + 1) * g, g)
        self.jk_norm = nn.LayerNorm(g)
        self.att_gate = nn.Linear(g, 1)
        self.pool_max, self.pool_ln = pool_max, pool_ln
        pd = (3 if pool_max else 2) * g
        self.pool_dim = pd
        # cross-molecule centring of the pooled state: removes the shared component that put siblings at cos 1.0
        self.pool_bn = nn.BatchNorm1d(pd, affine=False, momentum=0.05)
        self.fp_mlp = nn.Sequential(nn.Linear(nb, fw), nn.SiLU(), nn.Linear(fw, fw))
        # ---- (adduct, CE) FiLM, applied right before the projection heads
        self.cond_adduct = nn.Embedding(V.NADD, cond_dim)  # row 0 = UNKNOWN_ADDUCT
        self.cond_ce = nn.Linear(8, cond_dim)
        self.unk_ce_cond = nn.Parameter(torch.zeros(cond_dim))  # UNKNOWN_CE token (molecule side)
        self.register_buffer('wce', 2 * math.pi / torch.tensor([400., 200., 100., 50.]))
        self.film = nn.Linear(cond_dim, 2 * pd)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.e1_head = nn.Sequential(nn.Linear(pd + fw, 256), nn.SiLU(), nn.Linear(256, E1))
        self.e2_head = nn.Sequential(nn.Linear(pd, 256), nn.SiLU(), nn.Linear(256, E2, bias=False))
        self.e3_head = nn.Sequential(nn.Linear(pd, 128), nn.SiLU(), nn.Linear(128, E3, bias=False))
        # ---- peak-query decoder
        self.q_adduct = nn.Embedding(V.NADD, 8)
        # strict dot-product decoder: phi(m/z, NL, CE, adduct) -> (q_pres, q_int); no direct phi -> output path
        self.peak_q = nn.Sequential(nn.Linear(4 * peak_freq + 4 + 8, 256), nn.SiLU(), nn.Linear(256, 2 * E3))
        self.pres_bias = nn.Parameter(torch.zeros(1))

    # ------------------------------------------------------------------ spectrum side
    @staticmethod
    def make_meta(prec, ce, ce_known, pol, inst, n_peaks):
        """[prec/1000, CE/100, CE known, polarity, mass defect, instrument one-hot(4), peak richness]."""
        ce = torch.where(ce_known > 0, ce, torch.zeros_like(ce))
        oh = F.one_hot(inst.long().clamp(0, 3), 4).to(prec.dtype)
        return torch.cat([torch.stack([prec / 1000, ce / 100, ce_known, pol, prec % 1.0], -1), oh,
                          (n_peaks.to(prec.dtype) / V.MAXP)[:, None]], -1)

    def peak_features(self, x, prec):
        mz, it = x[..., 0], x[..., 1]
        valid = (mz > 0).to(mz.dtype)
        p = prec[:, None].clamp_min(1e-3).expand_as(mz)
        loss = (p - mz).clamp_min(0.0) * valid
        tic = it / it.sum(1, keepdim=True).clamp_min(1e-6) * valid
        base = torch.stack([mz / 1000.0, it.sqrt(), torch.log1p(100.0 * it) / math.log(101.0), tic, loss / 1000.0,
                            (mz / p).clamp(0.0, 1.05) * valid, (mz - mz.round()) * valid,
                            (loss - loss.round()) * valid], -1)
        a = torch.stack([mz, loss], -1).unsqueeze(-1) * self.w
        vm = valid.unsqueeze(-1)
        return torch.cat([base, a.sin().flatten(2) * vm, a.cos().flatten(2) * vm], -1)

    def pair_features(self, x):
        mz = x[..., 0]
        d = mz[:, :, None] - mz[:, None, :]
        ad = d.abs()
        base = torch.stack([ad / 1000.0, torch.log1p(ad) / math.log(1001.0), d / 1000.0, ad - ad.round()], -1)
        ang = ad.unsqueeze(-1) * self.wp
        return torch.cat([base, ang.sin(), ang.cos()], -1)

    def encode_spectra(self, x, lengths, meta, adduct):
        """x [B, P, 2] (m/z, rel. intensity); meta from make_meta; adduct id (0 = UNKNOWN) -> (z1, z2, fp_logits)."""
        prec = meta[:, 0] * 1000.0
        tok = self.peak(self.peak_features(x, prec)) + self.adduct_peak(adduct)[:, None]
        ce_unknown = (meta[:, 2] <= 0).to(tok.dtype)[:, None, None]
        cls = self.cls.expand(len(x), 1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None] \
            + ce_unknown * self.unk_ce
        tok = torch.cat([cls, tok], 1)
        b, s = tok.shape[:2]
        bias = tok.new_zeros(b, self.heads, s, s)
        bias[:, :, 1:, 1:] = self.pair_bias(self.pair_features(x)).permute(0, 3, 1, 2).to(tok.dtype)
        pad = torch.arange(s, device=x.device)[None] > lengths[:, None]
        bias = bias.masked_fill(pad[:, None, None, :], float('-inf'))
        for blk in self.blocks:
            tok = blk(tok, bias)
        h = self.norm(tok[:, 0])
        return F.normalize(self.z1_head(h).float(), dim=-1), F.normalize(self.z2_head(h).float(), dim=-1), self.fp_head(h)

    # ------------------------------------------------------------------ molecule side
    def mol_backbone(self, g):
        """Condition-free pooled GraphGPS state [N, pool_dim] = BN(attention pool, mean pool[, max pool]) of the JK node states."""
        slot = graph_slots(g)
        structs, rw = [], []
        for gids in plan_chunks(g.sizes, self.attn_budget, self.attn_chunk):
            st, r = chunk_structure(g, gids, slot)
            structs.append(st)
            rw.append(r)
        perm = torch.cat([st['nidx'] for st in structs])
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm), device=perm.device)
        rwse = torch.cat(rw)[inv]
        h, e = self.atom_in(g.atoms) + self.rw_in(rwse), self.bond_in(g.bonds)
        hs = [h]
        for layer, glob in zip(self.gnn, self.gps):
            h = layer(h, e, g.edges) + glob.drop(glob.attend(h, structs, inv)).to(h.dtype)  # local MPNN + global
            h = glob.ffn(h)
            hs.append(h)
        h = self.jk_norm(self.jk(torch.cat(hs, -1)))
        idx = g.graph_index
        logit = self.att_gate(h).squeeze(-1).float()
        mx = torch.full((g.num_graphs,), -1e30, device=h.device).scatter_reduce(0, idx, logit, 'amax')
        w = (logit - mx[idx]).exp()
        den = torch.zeros(g.num_graphs, device=h.device).index_add(0, idx, w)
        w = (w / den[idx].clamp_min(1e-12)).to(h.dtype)
        att = h.new_zeros(g.num_graphs, h.shape[-1]).index_add(0, idx, w[:, None] * h)
        mean = h.new_zeros(g.num_graphs, h.shape[-1]).index_add(0, idx, h) / g.sizes.to(h.dtype).clamp_min(1)[:, None]
        parts = [att, mean]
        if self.pool_max:
            mx = torch.full((g.num_graphs, h.shape[-1]), -1e4, device=h.device, dtype=h.dtype)
            parts.append(mx.scatter_reduce(0, idx[:, None].expand_as(h), h, 'amax'))
        h = self.pool_bn(torch.cat(parts, -1).float())
        return F.layer_norm(h, h.shape[-1:]) if self.pool_ln else h   # per-molecule scale removal after centring

    def fp_features(self, fp):
        fp = fp.float()
        if self.training and self.fp_bit_dropout > 0:
            fp = F.dropout(fp, self.fp_bit_dropout, training=True) * (1 - self.fp_bit_dropout)
        return self.fp_mlp(fp)

    def condition(self, adduct, ce, ce_known):
        ce = torch.where(ce_known > 0, ce, torch.zeros_like(ce))
        ce_feat = self.cond_ce(torch.cat([fourier(ce, self.wce)], -1))
        known = (ce_known > 0).to(ce_feat.dtype)[:, None]
        return self.cond_adduct(adduct) + known * ce_feat + (1 - known) * self.unk_ce_cond

    def mol_heads(self, hg, hf, cond):
        """hg [..., 2g], hf [..., fw] (or None), cond broadcastable [..., C] -> (e1 or None, e2, e3)."""
        gamma, beta = self.film(cond).chunk(2, -1)
        hc = hg * (1 + gamma) + beta
        e2 = F.normalize(self.e2_head(hc).float(), dim=-1)
        e3 = F.normalize(self.e3_head(hc).float(), dim=-1)
        e1 = None
        if hf is not None:
            e1 = F.normalize(self.e1_head(torch.cat([hc, hf.expand(*hc.shape[:-1], hf.shape[-1])], -1)).float(), dim=-1)
        return e1, e2, e3

    # ------------------------------------------------------------------ peak-query decoder
    def peak_decode(self, e3, mz, prec, ce, ce_known, adduct):
        """e3 [B, K, E3] or [B, E3]; mz [B, Q]; prec/ce/ce_known/adduct [B] -> (presence logit, log(1 + intensity%)),
        each [B, (K,) Q]."""
        nl = (prec[:, None] - mz).clamp_min(0)
        ce = torch.where(ce_known > 0, ce, torch.zeros_like(ce))
        phi = torch.cat([fourier(mz, self.wq), fourier(nl, self.wq),
                         torch.stack([mz / 1000, nl / 1000, (ce / 100)[:, None].expand_as(mz),
                                      ce_known[:, None].expand_as(mz)], -1),
                         self.q_adduct(adduct)[:, None].expand(-1, mz.shape[1], -1)], -1)  # [B, Q, dq]
        q_pres, q_int = self.peak_q(phi).float().chunk(2, -1)                            # [B, Q, E3] each
        e = F.normalize(e3.float(), dim=-1)
        if e.dim() == 3:   # [B, K, E3] x [B, Q, E3] -> [B, K, Q]
            pres = torch.einsum('bke,bqe->bkq', e, q_pres)
            inten = torch.einsum('bke,bqe->bkq', e, q_int)
        else:
            pres = torch.einsum('be,bqe->bq', e, q_pres)
            inten = torch.einsum('be,bqe->bq', e, q_int)
        return pres + self.pres_bias, inten

    def peak_score(self, e3, x, lengths, prec, ce, ce_known, adduct):
        """Candidate peak agreement [B, K]: mean over observed peaks of log sigmoid(presence) - Huber(intensity)."""
        pres, inten = self.peak_decode(e3, x[..., 0], prec, ce, ce_known, adduct)
        ov = (torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]).to(pres.dtype)
        if pres.dim() == 3:
            ov = ov[:, None]
        tgt = torch.log1p(100 * x[..., 1])
        tgt = tgt[:, None].expand_as(inten) if inten.dim() == 3 else tgt
        h = F.huber_loss(inten.float(), tgt.float(), reduction='none')
        per = F.logsigmoid(pres.float()) - h
        return (per * ov).sum(-1) / ov.sum(-1).clamp_min(1)


def n_params(model, prefix=None):
    return sum(p.numel() for n, p in model.named_parameters() if prefix is None or n.startswith(prefix))
