#!/usr/bin/env python3
"""Feature-collinearity and embedding diagnostic for the retrieval models (Spec2Mol-R 'old', graph d7, hybrids).

Question: the molecule embedding is supposed to amplify the features that separate the true structure from
its near neighbours. On the masked 1-edit NP test it does the opposite (hybrid_analog: embedding term 0.089,
fingerprint term 0.130, combined 0.089). Why?

Part A, input collinearity (random catalogue sample):
  * 24 descriptors: correlation pairs, VIF, condition number, PCA dimensions.
  * 3,239 fingerprint bits: near-duplicate bits, Morgan r2 vs r3 vs MACCS redundancy, effective rank.
Part B, learned embedding geometry (same sample):
  * effective rank, anisotropy (mean pairwise cosine), redundant dimensions;
  * how much of the embedding a linear map from the 24 descriptors alone explains (R^2).
Part C, inside masked 1-edit candidate pools (truth hidden from the catalogue, blind + oracle parents,
  same construction as analysis/masked_edit_baseline.py but on the newstack compact library):
  * spread of the embedding term vs the fingerprint term (which one decides the order), their correlation;
  * truth rank by each term, by the trained sum, and by a z-balanced sum;
  * descriptor variance inside a pool relative to the catalogue (descriptors are near-constant in a
    mass-matched pool, so a descriptor-driven embedding cannot separate candidates);
  * analog collapse: cosine(truth emb, analog emb) against Morgan Tanimoto(truth, analog);
  * channel ablation: replace one input block (graph / fingerprint / descriptor) by its pool mean and measure
    how much within-pool embedding variance and truth rank change, i.e. which channel the embedding actually
    uses to discriminate.
Writes one JSON with the summary and the per-pool term arrays (for follow-up sweeps without recomputation).
"""
import argparse
import importlib.util
import json
import os
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
sys.path.insert(0, str(ROOT / 'kernels/nnboost_graph/src'))

import compare_retrieval as cr  # noqa: E402
import spec2mol_r_features as g_feat  # noqa: E402
from spec2mol_r_graph import batch_graphs, molecule_graph  # noqa: E402
from spec2mol_r_graph_inference import load_graph_model, load_hybrid_model  # noqa: E402

DESC_NAMES = ['mw', 'heavy', 'C', 'N', 'O', 'S', 'P', 'halogen', 'Cl', 'Br', 'rings', 'arom_rings',
              'aliph_rings', 'heterocycles', 'HBD', 'HBA', 'rot_bonds', 'fsp3', 'tpsa', 'logp', 'bertz',
              'morgan_total', 'morgan_unique', 'morgan_dup_ratio']
BLOCKS = {'morgan_r2': (0, 2048), 'morgan_r3': (2048, 3072), 'maccs': (3072, 3239)}
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DB_PPM = 10
T = 0.1


@lru_cache(maxsize=None)
def ident(smi):
    try:
        return cr.identity(smi)
    except Exception:
        return None


def load_rules(path):
    spec = importlib.util.spec_from_file_location('casmi_analog_gen', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- models
def load_models(a):
    models = {}
    ck = torch.load(Path(a.old_dir) / 'spec2mol_r.pt', map_location='cpu', weights_only=True)
    old = cr.old_module('model').SpecMol(**ck['cfg']).eval()
    old.load_state_dict(ck['model'])
    models['old'] = old
    if a.graph7:
        models['depth7'] = load_graph_model(a.graph7)
    for spec in a.hybrid:
        name, path = spec.split('=', 1)
        models[name] = load_hybrid_model(path)
    for spec in getattr(a, 'v2', []):
        name, path = spec.split('=', 1)
        models[name] = load_v2_model(path)
        V2_NAMES.add(name)
    return models


V2_NAMES = set()
V2_SLICES = {'e1': (0, 64), 'e2': (64, 192), 'e3': (192, 256)}
V2_STATE = {}


def load_v2_model(path):
    sys.path.insert(0, str(ROOT / 'newstack'))
    import v2_common as v2c
    from hybrid_v2 import HybridV2
    import spec2mol_r_losses_v2 as v2l
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['contract']['fp_sha'] != v2c.FP_KEEP_SHA256 or ck['contract']['graph'] != v2c.GRAPH_CONTRACT:
        raise ValueError('v2 checkpoint contract mismatch')
    model = HybridV2(**ck['cfg']).eval()
    model.load_state_dict(ck['model'])
    lp = v2l.LossParams()
    lp.load_state_dict(ck['loss_params'])
    torch.manual_seed(0)
    init = HybridV2(**ck['cfg']).eval()
    if 'init_model' in ck:   # step-0 weights with BN / whitening statistics from the pre-training warm pass
        init.load_state_dict(ck['init_model'])
    V2_STATE[id(model)] = dict(calib=ck['calibration'], taus=[float(t) for t in lp.taus()], resid=None, init=init)
    V2_STATE['keep'] = v2c.load_fp_keep()
    V2_STATE['v2c'], V2_STATE['v2l'] = v2c, v2l
    return model


def v2_batch(store_graphs):
    from hybrid_v2 import graph_store, batch_from_store
    mols = dict(atoms=np.concatenate([g.atoms for g in store_graphs]), edges=np.concatenate([g.edges for g in store_graphs], 1),
                bonds=np.concatenate([g.bonds for g in store_graphs]),
                atom_cnt=np.array([len(g.atoms) for g in store_graphs]),
                edge_cnt=np.array([g.edges.shape[1] for g in store_graphs]))
    return batch_from_store(graph_store(mols, 'cpu'), torch.arange(len(store_graphs)))


@torch.inference_mode()
def v2_mol_embed(model, v2feats, cond):
    """[e1|e2|e3] for v2 features (graph, packed fp) under condition rows `cond` [C, d] -> [C, N, 256]."""
    v2c = V2_STATE['v2c']
    hg, hf = [], []
    for s in range(0, len(v2feats), 256):
        chunk = v2feats[s:s + 256]
        hg.append(model.mol_backbone(v2_batch([f[0] for f in chunk])))
        fp = torch.from_numpy(np.unpackbits(np.stack([f[1] for f in chunk]), axis=1)[:, :v2c.NB]).float()
        hf.append(model.fp_features(fp))
    hg, hf = torch.cat(hg), torch.cat(hf)
    e1, e2, e3 = model.mol_heads(hg[None], hf[None], cond[:, None])
    V2_STATE['last_hg'] = hg
    return torch.cat([e1, e2, e3], -1), hf


def v2_unknown_cond(model):
    z = torch.zeros(1)
    return model.condition(torch.zeros(1, dtype=torch.long), z, z)


def v2_spectra(items):
    """Kernel-format spectra (x[96,2], n, meta12, adduct id) -> HybridV2 inputs (top-64 peaks by intensity)."""
    from hybrid_v2 import HybridV2
    v2c = V2_STATE['v2c']
    xs, ls, prec, ce, ck, pol, inst, add = [], [], [], [], [], [], [], []
    for x, n, m, aid in items:
        x = np.asarray(x)[:n]
        ix = np.argsort(-x[:, 1], kind='stable')[:v2c.MAXP]
        ix = ix[np.argsort(x[ix, 0], kind='stable')]
        out = np.zeros((v2c.MAXP, 2), np.float32)
        out[:len(ix)] = x[ix]
        out[:len(ix), 1] /= max(out[:len(ix), 1].max(), 1e-9)
        xs.append(out); ls.append(len(ix)); prec.append(m[0] * 1000); ce.append(m[1] * 100); ck.append(m[4])
        pol.append(m[5]); inst.append(1 if m[8] else 2 if m[9] else 3 if m[10] else 0); add.append(int(aid))
    t = lambda v, dt=torch.float32: torch.tensor(np.asarray(v), dtype=dt)
    prec, ce, ck = t(prec), t(ce), t(ck)
    l = t(ls, torch.long)
    meta = HybridV2.make_meta(prec, ce, ck, t(pol), t(inst, torch.long), l)
    return dict(x=torch.from_numpy(np.stack(xs)), l=l, meta=meta, add=t(add, torch.long), prec=prec, ce=ce, ck=ck)


@torch.inference_mode()
def v2_global_stats(model, v2feats, fp_pc, desc):
    e, _ = v2_mol_embed(model, v2feats, v2_unknown_cond(model))
    e = e[0].numpy()
    ec = e - e.mean(0, keepdims=True)
    _, sv, vt = np.linalg.svd(ec, full_matrices=True)
    if id(model) in V2_STATE:
        V2_STATE[id(model)]['resid'] = torch.from_numpy(vt[20:].T.copy()).float()
    var = sv ** 2
    stats = {'geometry_cat': eff_rank(e), 'top20_pc_variance_share': float(var[:20].sum() / var.sum()),
             'r2_from_fp_top256_pcs': ridge_r2(fp_pc, e), 'r2_from_mass_and_heavy_atoms_only': ridge_r2(desc[:, :3], e)}
    for name, (a, b) in V2_SLICES.items():
        sl = e[:, a:b] - e[:, a:b].mean(0, keepdims=True)
        v = np.linalg.svd(sl, compute_uv=False) ** 2
        stats[name] = {'geometry': eff_rank(e[:, a:b]), 'mean_pairwise_cos': mean_pair_cos(e[:, a:b]),
                       'participation_ratio': float(v.sum() ** 2 / (v ** 2).sum()),
                       'top20_pc_variance_share': float(v[:20].sum() / v.sum())}
    return stats


@torch.inference_mode()
def v2_pool_stats(model, query, v2feats, truth_idx, tan):
    st = V2_STATE[id(model)]
    v2l, v2c = V2_STATE['v2l'], V2_STATE['v2c']
    sb = v2_spectra([item[1] for item in query])
    z1, z2, fl = model.encode_spectra(sb['x'], sb['l'], sb['meta'], sb['add'])
    cond = model.condition(sb['add'], sb['ce'], sb['ck'])
    e, _ = v2_mol_embed(model, v2feats, cond)
    e1, e2, e3 = e[..., :64], e[..., 64:192], e[..., 192:]
    fp = torch.from_numpy(np.unpackbits(np.stack([f[1] for f in v2feats]), axis=1)[:, :v2c.NB]).float()
    s1 = (z1[:, None] * e1).sum(-1).mean(0)
    s2 = (z2[:, None] * e2).sum(-1).mean(0)
    sfp = v2l.cont_tanimoto(torch.sigmoid(fl)[:, None], fp[None]).mean(0)
    speak = model.peak_score(e3, sb['x'], sb['l'], sb['prec'], sb['ce'], sb['ck'], sb['add']).mean(0)
    feats = {'s1': s1[None].double(), 's2': s2[None].double(), 's_fp': sfp[None].double(), 's_peak': speak[None].double()}
    valid = torch.ones(1, len(v2feats), dtype=torch.bool)
    cal = v2l.calibrated_score(feats, valid, st['calib']['weights'], st['calib']['floors'])[0].numpy()
    tau_fp, tau_1, tau_2 = st['taus']
    e_t = (s1 / tau_1 + s2 / tau_2).numpy().astype(np.float64)
    f_t = (sfp / tau_fp).numpy().astype(np.float64)
    r = {'emb_term': e_t.round(4).tolist(), 'fp_term': f_t.round(5).tolist(), 'std_emb': float(e_t.std()),
         'std_fp': float(f_t.std()), 'spearman_emb_fp': spearman(e_t, f_t),
         'rank': {'sum': rank_of(cal, truth_idx), 'emb': rank_of(e_t, truth_idx), 'fp': rank_of(f_t, truth_idx),
                  'zbal': rank_of(zs(e_t) + zs(f_t), truth_idx), 's1': rank_of(s1.numpy(), truth_idx),
                  's2': rank_of(s2.numpy(), truth_idx), 'peak': rank_of(speak.numpy(), truth_idx)}}
    if st['resid'] is not None:
        zc = torch.cat([z1, z2, torch.zeros_like(z1)], -1) @ st['resid']
        ec = e @ st['resid']
        r['rank']['resid_pc21_256'] = rank_of((zc[:, None] * ec).sum(-1).mean(0).numpy(), truth_idx)
    eu, _ = v2_mol_embed(model, v2feats, v2_unknown_cond(model))
    en = eu[0].numpy()
    if os.environ.get('V2_DUMP_POOLS') and truth_idx is not None:
        V2_STATE.setdefault('dump', []).append((list(v2feats), truth_idx))
    if truth_idx is not None and len(en) > 1:
        e0, _ = v2_mol_embed(st['init'], v2feats, v2_unknown_cond(st['init']))
        hg0 = V2_STATE['last_hg']
        e0 = e0[0].numpy()
        others = [j for j in range(len(en)) if j != truth_idx]
        x2 = e0[:, 64:192] / np.linalg.norm(e0[:, 64:192], axis=1, keepdims=True).clip(1e-12)
        c2 = x2[others] @ x2[truth_idx]
        j = others[int(np.argmax(c2))]
        if round(float(c2.max()), 6) >= 1.0:
            smis_ = V2_STATE.get('cur_smis') or []
            h64 = hg0.double()
            e64 = torch.from_numpy(e0[:, 64:192]).double()
            cosd = lambda a, b: float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
            V2_STATE.setdefault('exact_examples', []).append(dict(
                smiles_truth=smis_[truth_idx] if smis_ else None, smiles_sibling=smis_[j] if smis_ else None,
                dtype_pool=str(hg0.dtype), dtype_e2=str(e0.dtype),
                cos_pool_fp32=cosd(hg0[truth_idx].float(), hg0[j].float()), cos_pool_fp64=cosd(h64[truth_idx], h64[j]),
                cos_e2_fp32=cosd(torch.from_numpy(e0[truth_idx, 64:192]).float(), torch.from_numpy(e0[j, 64:192]).float()),
                cos_e2_fp64=cosd(e64[truth_idx], e64[j]),
                max_abs_pool_diff=float((hg0[truth_idx] - hg0[j]).abs().max()),
                pool_norm=float(hg0[truth_idx].norm()),
                same_fp_bits=bool(np.array_equal(v2feats[j][1], v2feats[truth_idx][1]))))
        others = [j for j in range(len(en)) if j != truth_idx]
        sib = {}
        for tag, arr in (('trained', en), ('step0', e0)):
            for sn, (a, b) in V2_SLICES.items():
                x = arr[:, a:b] / np.linalg.norm(arr[:, a:b], axis=1, keepdims=True).clip(1e-12)
                c = x[others] @ x[truth_idx]
                sib[f'{tag}_{sn}_closest_cos'] = round(float(c.max()), 6)
                sib[f'{tag}_{sn}_n_exact_1'] = int((np.round(c, 6) >= 1.0).sum())
        tf = v2feats[truth_idx]
        same_feat = [j for j in others if np.array_equal(v2feats[j][1], tf[1]) and
                     v2feats[j][0].atoms.shape == tf[0].atoms.shape and
                     np.array_equal(np.sort(v2feats[j][0].atoms, 0), np.sort(tf[0].atoms, 0))]
        sib['n_siblings_identical_fp_and_atom_multiset'] = len(same_feat)
        r['sibling_cos'] = sib
    r['within_pool_mean_cos'] = mean_pair_cos(en) if len(en) > 1 else float('nan')
    if truth_idx is not None and len(en) > 2:
        others = [j for j in range(len(en)) if j != truth_idx]
        e2u = en[:, 64:192]
        cos = e2u[others] @ e2u[truth_idx]
        r['truth_cos_to_others_mean'] = float(cos.mean())
        r['truth_cos_to_others_max'] = float(cos.max())
        r['spearman_cos_vs_tanimoto'] = spearman(cos, np.asarray(tan)[others])
        r['margin_emb'] = float(e_t[truth_idx] - np.delete(e_t, truth_idx).max())
        r['margin_fp'] = float(f_t[truth_idx] - np.delete(f_t, truth_idx).max())
    return r


def kind(name):
    if name in V2_NAMES:
        return 'v2'
    return 'old' if name == 'old' else 'hybrid' if name.startswith('hybrid') else 'graph'


@torch.inference_mode()
def tower_parts(model, name, graphs, fp, desc, ofp):
    """Input blocks right before the molecule readout, as a dict of [N, d] tensors, plus a readout fn."""
    k = kind(name)
    if k == 'old':
        return {'fp': ofp}, lambda p: torch.nn.functional.normalize(model.mol(p['fp']), dim=-1)
    tower = model.mol
    outs = {n: [] for n in (('graph', 'fp', 'desc') if k == 'hybrid' else ('graph', 'desc'))}
    for s in range(0, len(graphs), 256):
        g = batch_graphs(graphs[s:s + 256], 'cpu')
        d = desc[s:s + 256]
        h, e = tower.atom(g.atoms), tower.bond(g.bonds)
        for layer in tower.layers:
            h = layer(h, e, g.edges)
        h = tower.norm(h)
        idx = g.graph_index
        sums = h.new_zeros((g.num_graphs, h.shape[-1])).index_add(0, idx, h)
        counts = g.sizes.to(h.dtype).clamp_min(1)[:, None]
        maxima = h.new_full(sums.shape, -torch.inf).scatter_reduce(
            0, idx[:, None].expand_as(h), h, reduce='amax', include_self=True)
        pooled = torch.cat([sums / counts, sums / counts.sqrt(), maxima], -1)
        if k == 'hybrid':
            outs['graph'].append(tower.g_proj(torch.cat([pooled, d], -1)))
            outs['fp'].append(tower.fp_proj(torch.cat([fp[s:s + 256], d], -1)))
        else:
            outs['graph'].append(pooled)
        outs['desc'].append(d)
    parts = {n: torch.cat(v) for n, v in outs.items()}
    if k == 'hybrid':
        def readout(p):
            return torch.nn.functional.normalize(tower.readout(torch.cat([p['graph'], p['fp'], p['desc']], -1)), dim=-1)
    else:
        def readout(p):
            return torch.nn.functional.normalize(tower.readout(torch.cat([p['graph'], p['desc']], -1)), dim=-1)
    return parts, readout


def hybrid_input_ablation(model, graphs, fp, desc):
    """Hybrid only: the descriptor vector enters three times (g_proj, fp_proj, readout). Mean-replace it at
    every entry point, and separately mean-replace the raw fingerprint input, to separate raw-input reliance."""
    out = {}
    with torch.inference_mode():
        dm = desc.mean(0, keepdim=True).expand_as(desc)
        fm = fp.mean(0, keepdim=True).expand_as(fp)
        for tag, (f, d) in {'desc_all_entries': (fp, dm), 'raw_fp': (fm, desc)}.items():
            embs = []
            for s in range(0, len(graphs), 256):
                embs.append(model.encode_molecules(batch_graphs(graphs[s:s + 256], 'cpu'), f[s:s + 256], d[s:s + 256]))
            out[tag] = torch.cat(embs)
    return out


# ------------------------------------------------------------------------------------------- statistics
def eff_rank(x):
    """Participation ratio and entropy effective rank of the covariance spectrum."""
    x = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False) ** 2
    s = s[s > 1e-12]
    p = s / s.sum()
    return {'participation_ratio': float(s.sum() ** 2 / (s ** 2).sum()), 'entropy_rank': float(np.exp(-(p * np.log(p)).sum())),
            'top1_share': float(p[0]), 'dims_for_90pct': int(np.searchsorted(np.cumsum(p), 0.90) + 1),
            'dims_for_99pct': int(np.searchsorted(np.cumsum(p), 0.99) + 1), 'n_dims': int(x.shape[1])}


def mean_pair_cos(e):
    e = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)
    n = len(e)
    s = e.sum(0)
    return float((s @ s - n) / (n * (n - 1)))


def ridge_r2(x, y, lam=1e-2):
    """In-sample-free R^2: fit on even rows, score on odd rows."""
    xa = np.c_[x, np.ones(len(x))]
    tr, te = slice(0, None, 2), slice(1, None, 2)
    w = np.linalg.solve(xa[tr].T @ xa[tr] + lam * np.eye(xa.shape[1]), xa[tr].T @ y[tr])
    res = y[te] - xa[te] @ w
    return float(1 - (res ** 2).sum() / ((y[te] - y[te].mean(0)) ** 2).sum())


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_of(scores, truth_idx):
    if truth_idx is None:
        return math.inf
    return int((scores > scores[truth_idx]).sum() + 1)


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else v * 0


def mrr(ranks):
    return float(np.mean([1 / r if r <= 25 else 0 for r in ranks])) if ranks else float('nan')


def within_var(e):
    return float(((e - e.mean(0, keepdims=True)) ** 2).sum(1).mean())


# ------------------------------------------------------------------------------------- Part A and B
def global_stats(models, fz, smiles, rng, n):
    pick = rng.choice(len(smiles), size=min(n, len(smiles)), replace=False)
    feats = [f for f in (fz.get(smiles[i]) for i in pick) if f is not None]
    graphs = [f[0] for f in feats]
    fp = np.stack([f[1] for f in feats]).astype(np.float32)
    desc = np.stack([f[2] for f in feats]).astype(np.float32)
    ofp = np.stack([f[3] for f in feats]).astype(np.float32)
    out = {'n': len(feats)}

    # descriptors
    c = np.corrcoef(desc.T)
    c = np.nan_to_num(c)
    pairs = [(DESC_NAMES[i], DESC_NAMES[j], round(float(c[i, j]), 3))
             for i in range(24) for j in range(i + 1, 24) if abs(c[i, j]) >= 0.8]
    std = (desc - desc.mean(0)) / desc.std(0).clip(1e-9)
    vif = np.diag(np.linalg.pinv(np.corrcoef(std.T)))
    ev = np.linalg.eigvalsh(np.corrcoef(std.T))
    out['descriptors'] = {'pairs_abs_r_ge_0.8': sorted(pairs, key=lambda p: -abs(p[2])),
                          'vif': {DESC_NAMES[i]: round(float(v), 1) for i, v in enumerate(vif)},
                          'n_vif_gt_10': int((vif > 10).sum()),
                          'condition_number': float(np.sqrt(ev.max() / max(ev.min(), 1e-12))),
                          'pca': eff_rank(std)}

    # fingerprint bits
    freq = fp.mean(0)
    active = np.where((freq > 0.001) & (freq < 0.999))[0]
    x = fp[:, active]
    xc = (x - x.mean(0)) / x.std(0).clip(1e-9)
    phi = (xc.T @ xc) / len(xc)
    np.fill_diagonal(phi, 0)
    blk = np.array([next(b for b, (s, e) in BLOCKS.items() if s <= j < e) for j in active])
    fpo = {'active_bits': int(len(active)), 'never_on': int((freq == 0).sum()),
           'mean_on_bits_per_mol': {b: float(fp[:, s:e].sum(1).mean()) for b, (s, e) in BLOCKS.items()},
           'pairs_abs_phi_ge_0.95': int((np.abs(np.triu(phi)) >= 0.95).sum()),
           'pairs_abs_phi_ge_0.8': int((np.abs(np.triu(phi)) >= 0.8).sum()),
           'bits_with_near_duplicate_0.9': int((np.abs(phi).max(1) >= 0.9).sum())}
    cross = {}
    for b1 in BLOCKS:
        for b2 in BLOCKS:
            if b1 == b2:
                continue
            m1, m2 = blk == b1, blk == b2
            if m1.any() and m2.any():
                best = np.abs(phi[np.ix_(m1, m2)]).max(1)
                cross[f'{b1}_explained_by_{b2}'] = {'frac_bits_max_phi_ge_0.9': float((best >= 0.9).mean()),
                                                    'frac_bits_max_phi_ge_0.7': float((best >= 0.7).mean()),
                                                    'median_max_phi': float(np.median(best))}
    fpo['cross_block'] = cross
    fpo['effective_rank_active_bits'] = eff_rank(xc)
    out['fingerprint'] = fpo
    del phi, xc

    # learned embeddings
    t_fp, t_desc, t_ofp = (torch.from_numpy(v) for v in (fp, desc, ofp))
    out['embeddings'] = {}
    sub = rng.choice(len(feats), size=min(4000, len(feats)), replace=False)
    pcs = np.linalg.svd(fp[sub] - fp[sub].mean(0), full_matrices=False)[2][:256]
    fp_pc = (fp - fp.mean(0)) @ pcs.T
    for name, model in models.items():
        if kind(name) == 'v2':
            out['embeddings'][name] = v2_global_stats(model, [f[4] for f in feats], fp_pc, desc)
            out['embeddings'][name + '_step0'] = v2_global_stats(V2_STATE[id(model)]['init'], [f[4] for f in feats],
                                                                 fp_pc, desc)
            continue
        parts, readout = tower_parts(model, name, graphs, t_fp, t_desc, t_ofp)
        e = readout(parts).numpy()
        ec = np.corrcoef(e.T)
        np.fill_diagonal(ec, 0)
        stats = {'geometry': eff_rank(e), 'mean_pairwise_cos': mean_pair_cos(e),
                 'dim_pairs_abs_r_ge_0.9': int((np.abs(np.triu(np.nan_to_num(ec))) >= 0.9).sum()),
                 'r2_from_24_descriptors': ridge_r2(desc, e),
                 'r2_from_fp_top256_pcs': ridge_r2(fp_pc, e),
                 'r2_from_desc_plus_fp_pcs': ridge_r2(np.c_[desc, fp_pc], e)}
        if kind(name) != 'old':
            stats['r2_from_mass_and_heavy_atoms_only'] = ridge_r2(desc[:, :3], e)
            w = model.mol.readout[0].weight.detach().numpy()
            if kind(name) == 'hybrid':
                gw = model.mol.g_proj[0].weight.shape[0]
                cols = {'graph': w[:, :gw], 'fp_proj': w[:, gw:2 * gw], 'desc_direct': w[:, 2 * gw:]}
                fw = model.mol.fp_proj[0].weight.detach().numpy()
                stats['fp_proj_input_col_norm'] = {'fp_bits_mean': float(np.linalg.norm(fw[:, :3239], axis=0).mean()),
                                                   'desc_mean': float(np.linalg.norm(fw[:, 3239:], axis=0).mean())}
                gpw = model.mol.g_proj[0].weight.detach().numpy()
                stats['g_proj_input_col_norm'] = {'graph_pool_mean': float(np.linalg.norm(gpw[:, :-24], axis=0).mean()),
                                                  'desc_mean': float(np.linalg.norm(gpw[:, -24:], axis=0).mean())}
            else:
                cols = {'graph': w[:, :-24], 'desc_direct': w[:, -24:]}
            stats['readout_col_norm_mean'] = {k: float(np.linalg.norm(v, axis=0).mean()) for k, v in cols.items()}
            stats['readout_block_frobenius'] = {k: float(np.linalg.norm(v)) for k, v in cols.items()}
            stats['block_activation_scale'] = {k: float(v.std(0).mean()) for k, v in
                                               ((k, p.numpy()) for k, p in parts.items())}
        out['embeddings'][name] = stats
    return out, {'desc_var': desc.var(0)}


# --------------------------------------------------------------------------------------------- Part C
class Featurizer:
    def __init__(self):
        self.old_feat = cr.old_module('features')
        self.cache = {}

    def get(self, smi):
        if smi not in self.cache:
            g, gf, ofp = molecule_graph(smi), g_feat.structure_features(smi), self.old_feat.structure_fp(smi)
            v2r = V2_STATE['v2c'].featurize(smi, V2_STATE['keep']) if V2_NAMES else None
            v2f = v2r[:2] if v2r is not None else None
            bad = g is None or gf is None or ofp is None or (bool(V2_NAMES) and v2f is None)
            self.cache[smi] = None if bad else (g, gf[0], gf[1], ofp, v2f)
        return self.cache[smi]

    def old_fp(self, smi):
        key = ('ofp', smi)
        if key not in self.cache:
            self.cache[key] = self.old_feat.structure_fp(smi)
        return self.cache[key]


@torch.inference_mode()
def pool_stats(models, query, feats, truth_idx, tan, glob_desc_var):
    graphs = [f[0] for f in feats]
    fp = torch.from_numpy(np.stack([np.asarray(f[1]) for f in feats])).float()
    desc = torch.from_numpy(np.stack([np.asarray(f[2]) for f in feats])).float()
    ofp = torch.from_numpy(np.stack([np.asarray(f[3]) for f in feats])).float()
    res = {'n': len(feats), 'truth_idx': truth_idx,
           'desc_var_ratio': (desc.numpy().var(0) / glob_desc_var.clip(1e-12)).tolist()}
    for name, model in models.items():
        if kind(name) == 'v2':
            res[name] = v2_pool_stats(model, query, [f[4] for f in feats], truth_idx, tan)
            continue
        z, logits = cr.encode_spectra(model, [item[2 if name == 'old' else 1] for item in query])
        parts, readout = tower_parts(model, name, graphs, fp, desc, ofp)
        emb = readout(parts)
        f = ofp if name == 'old' else fp
        e_t = (emb @ z / T).numpy().astype(np.float64)
        f_t = (2 * (f @ logits) / f.shape[1]).numpy().astype(np.float64)
        r = {'emb_term': e_t.round(4).tolist(), 'fp_term': f_t.round(5).tolist(),
             'std_emb': float(e_t.std()), 'std_fp': float(f_t.std()),
             'spearman_emb_fp': spearman(e_t, f_t),
             'rank': {'sum': rank_of(e_t + f_t, truth_idx), 'emb': rank_of(e_t, truth_idx),
                      'fp': rank_of(f_t, truth_idx), 'zbal': rank_of(zs(e_t) + zs(f_t), truth_idx)}}
        en = emb.numpy()
        r['within_pool_mean_cos'] = mean_pair_cos(en) if len(en) > 1 else float('nan')
        if truth_idx is not None and len(en) > 2:
            others = [j for j in range(len(en)) if j != truth_idx]
            cos = en[others] @ en[truth_idx]
            r['truth_cos_to_others_mean'] = float(cos.mean())
            r['truth_cos_to_others_max'] = float(cos.max())
            r['spearman_cos_vs_tanimoto'] = spearman(cos, np.asarray(tan)[others])
            r['margin_emb'] = float(e_t[truth_idx] - np.delete(e_t, truth_idx).max())
            r['margin_fp'] = float(f_t[truth_idx] - np.delete(f_t, truth_idx).max())
        if kind(name) != 'old' and len(en) > 1:
            base_v = within_var(en)
            abl = {}
            for blk in parts:
                p2 = dict(parts)
                p2[blk] = parts[blk].mean(0, keepdim=True).expand_as(parts[blk])
                e2 = readout(p2)
                s2 = (e2 @ z / T).numpy()
                abl[blk] = {'var_kept': within_var(e2.numpy()) / max(base_v, 1e-12), 'rank_emb': rank_of(s2, truth_idx)}
            if kind(name) == 'hybrid':
                for tag, e2 in hybrid_input_ablation(model, graphs, fp, desc).items():
                    s2 = (e2 @ z / T).numpy()
                    abl['input_' + tag] = {'var_kept': within_var(e2.numpy()) / max(base_v, 1e-12),
                                           'rank_emb': rank_of(s2, truth_idx)}
            r['ablation'] = abl
        res[name] = r
    return res


def summarize_pools(rows, models):
    out = {}
    for tag in ('blind', 'oracle'):
        rs = [r[tag] for r in rows if tag in r and r[tag]]
        s = {'pools': len(rs), 'truth_in_pool': sum(r['truth_idx'] is not None for r in rs),
             'median_pool': float(np.median([r['n'] for r in rs])),
             'desc_var_ratio_median': {DESC_NAMES[i]: round(float(np.median([r['desc_var_ratio'][i] for r in rs])), 4)
                                       for i in range(24)}}
        for name in models:
            m = [r[name] for r in rs]
            d = {'mrr': {k: mrr([x['rank'][k] for x in m]) for k in ('sum', 'emb', 'fp', 'zbal')},
                 'top1': {k: sum(x['rank'][k] == 1 for x in m) for k in ('sum', 'emb', 'fp', 'zbal')},
                 'median_std_emb': float(np.median([x['std_emb'] for x in m])),
                 'median_std_fp': float(np.median([x['std_fp'] for x in m])),
                 'median_spearman_emb_fp': float(np.nanmedian([x['spearman_emb_fp'] for x in m])),
                 'median_within_pool_cos': float(np.nanmedian([x['within_pool_mean_cos'] for x in m]))}
            d['emb_to_fp_spread_ratio'] = d['median_std_emb'] / max(d['median_std_fp'], 1e-12)
            # sum at different fp weights, from stored terms
            sweep = {}
            for w in (0, 1, 4, 16, 64, 256, 1e9):
                ranks = []
                for x, r in zip(m, rs):
                    e_t, f_t = np.asarray(x['emb_term']), np.asarray(x['fp_term'])
                    sc = f_t if w == 1e9 else e_t + w * f_t
                    ranks.append(rank_of(sc, r['truth_idx']))
                sweep['fp_only' if w == 1e9 else f'w{w:g}'] = mrr(ranks)
            d['fp_weight_sweep_mrr'] = sweep
            have = [x for x in m if 'truth_cos_to_others_mean' in x]
            if have:
                d['truth_cos_to_others_mean'] = float(np.median([x['truth_cos_to_others_mean'] for x in have]))
                d['truth_cos_to_others_max'] = float(np.median([x['truth_cos_to_others_max'] for x in have]))
                d['spearman_cos_vs_tanimoto'] = float(np.nanmedian([x['spearman_cos_vs_tanimoto'] for x in have]))
                d['truth_beats_all_emb'] = float(np.mean([x['margin_emb'] > 0 for x in have]))
                d['truth_beats_all_fp'] = float(np.mean([x['margin_fp'] > 0 for x in have]))
            ab = [x['ablation'] for x in m if 'ablation' in x]
            if ab:
                d['ablation'] = {blk: {'median_var_kept': float(np.median([a_[blk]['var_kept'] for a_ in ab])),
                                       'mrr_emb_after': mrr([a_[blk]['rank_emb'] for a_ in ab])} for blk in ab[0]}
            s[name] = d
        out[tag] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--library', required=True, help='newstack library.npz (keys, smiles, mass)')
    ap.add_argument('--old-dir', required=True, help='dir with spec2mol_r.pt and spec2mol_r_{model,features,spectrum}.py')
    ap.add_argument('--graph7', default='')
    ap.add_argument('--hybrid', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--v2', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--rules', required=True, help='analog_gen.py extracted from v66ag')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--parents', type=int, default=32)
    ap.add_argument('--sample', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--split', default='', help='hybrid split.json: measures train-set near-neighbour leakage')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    old_dir = Path(a.old_dir)
    cr.OLD = old_dir
    cr.old_module.__defaults__ = (old_dir,)
    rules = load_rules(a.rules)
    single = {e: rules.EDIT_MASS[e] for e in rules.ALL_EDITS if rules.EDIT_MASS[e] is not None}
    models = load_models(a)
    fz = Featurizer()
    rng = np.random.default_rng(0)

    lib = np.load(a.library, allow_pickle=False)
    keys, smiles, masses = lib['keys'], lib['smiles'], lib['mass'].astype(np.float64)
    order = np.argsort(masses, kind='stable')
    sm = masses[order]
    print(f'library {len(keys)} structures, models {list(models)} ({time.time() - t0:.0f}s)', flush=True)

    glob, aux = global_stats(models, fz, smiles, rng, a.sample)
    print('Part A/B done', f'({time.time() - t0:.0f}s)', flush=True)
    print(json.dumps(glob, indent=1)[:6000], flush=True)

    queries, _, _, _ = cr.shared_queries(Path(a.train))
    import pyarrow.dataset as pds
    panel = pds.dataset(a.train).to_table(columns=['normalized_smiles'],
                                          filter=pds.field('ingest_lib') == cr.LIBRARY).column(0).to_pylist()
    truth_smiles = {}
    for smi in set(panel):
        truth_smiles.setdefault(ident(smi), smi)
    keys_q = sorted(k for k in queries if k in truth_smiles)[: a.limit or None]
    print(f'{len(keys_q)} queries ({time.time() - t0:.0f}s)', flush=True)

    def window(mass, ppm, extra=0.0):
        r = mass * ppm / 1e6 + extra
        return order[np.searchsorted(sm, mass - r, 'left'):np.searchsorted(sm, mass + r, 'right')].tolist()

    old_cache = {}

    def old_rank(query, idx):
        miss = [i for i in idx if i not in old_cache]
        if miss:
            fps = [(i, fz.old_fp(str(smiles[i]))) for i in miss]
            ok = [(i, f) for i, f in fps if f is not None]
            if ok:
                t = torch.from_numpy(np.stack([np.asarray(f) for _, f in ok])).float()
                with torch.inference_mode():
                    e = models['old'].encode_molecules(t)
                for (i, f), row in zip(ok, e):
                    old_cache[i] = (row, torch.from_numpy(np.asarray(f)).float())
            for i in miss:
                old_cache.setdefault(i, None)
        good = [i for i in idx if old_cache[i] is not None]
        if not good:
            return []
        with torch.inference_mode():
            z, logits = cr.encode_spectra(models['old'], [item[2] for item in query])
            E = torch.stack([old_cache[i][0] for i in good])
            F = torch.stack([old_cache[i][1] for i in good])
            s = (E @ z / T + 2 * (F @ logits) / F.shape[1]).numpy()
        return [good[j] for j in np.argsort(-s, kind='stable')]

    print('Morgan fingerprints of the library for oracle parents...', flush=True)
    lib_fps = [MORGAN.GetFingerprint(Chem.MolFromSmiles(str(s)) or Chem.MolFromSmiles('C')) for s in smiles]
    print(f'  done ({time.time() - t0:.0f}s)', flush=True)

    leak = {}
    if a.split:
        split = json.loads(Path(a.split).read_text())
        in_train = np.isin(keys, np.array(sorted(set(split['train']))))
        key_pos = {k: i for i, k in enumerate(keys)}
        for part in ('stop', 'audit'):
            mx = []
            for k in split[part]:
                i = key_pos.get(k)
                if i is None:
                    continue
                s_ = np.asarray(DataStructs.BulkTanimotoSimilarity(lib_fps[i], lib_fps))
                s_[keys == k] = -1
                mx.append(float(s_[in_train].max()))
            leak[part] = mx
        leak['np_queries'] = []
        print(f'  leakage on stop/audit done ({time.time() - t0:.0f}s)', flush=True)

    rows = []
    for qn, key in enumerate(keys_q, 1):
        query = queries[key]
        m_q = float(np.median([row[0] for row in query]))

        def hidden(i):
            return keys[i] == key or ident(str(smiles[i])) == key

        cand = set()
        for d in single.values():
            cand.update(window(m_q - d, DB_PPM, 0.002))
        blind = old_rank(query, [i for i in cand if not hidden(i)])[: a.parents]
        tfp = MORGAN.GetFingerprint(Chem.MolFromSmiles(truth_smiles[key]))
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(tfp, lib_fps))
        if a.split:
            hid = np.array([hidden(int(i)) for i in np.where(sims >= 0.99)[0]], bool)
            s_ = sims.copy()
            s_[np.where(sims >= 0.99)[0][hid]] = -1
            leak['np_queries'].append(float(s_[in_train].max()))
        oracle = []
        for i in np.argsort(-sims, kind='stable'):
            if not hidden(int(i)):
                oracle.append(int(i))
            if len(oracle) == a.parents:
                break
        row = {'key': key}
        for tag, parents in (('blind', blind), ('oracle', oracle)):
            analogs = {}
            for i in parents:
                for path in rules.edit_paths(m_q - masses[i], max(0.002, m_q * DB_PPM / 1e6), max_steps=1):
                    try:
                        prods = rules.generate(str(smiles[i]), path)
                    except Exception:
                        continue
                    for p in prods:
                        k = ident(p)
                        if k and k not in analogs:
                            analogs[k] = p
            feats, ids, smis = [], [], []
            for k, p in analogs.items():
                f = fz.get(p)
                if f is not None:
                    feats.append(f); ids.append(k); smis.append(p)
            if len(feats) < 2:
                row[tag] = None
                continue
            tidx = ids.index(key) if key in ids else None
            tan = DataStructs.BulkTanimotoSimilarity(tfp, [MORGAN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis])
            V2_STATE['cur_smis'] = smis
            row[tag] = pool_stats(models, query, feats, tidx, tan, aux['desc_var'])
        rows.append(row)
        if qn % 10 == 0 or qn == len(keys_q):
            print(f'{qn}/{len(keys_q)} ({time.time() - t0:.0f}s)', flush=True)

    summary = summarize_pools(rows, models)
    for tag in ('blind', 'oracle'):
        for name in V2_NAMES:
            rs = [r[tag][name] for r in rows if r.get(tag)]
            extra = ('s1', 's2', 'peak', 'resid_pc21_256')
            summary[tag][name]['v2_mrr'] = {k: mrr([x['rank'][k] for x in rs if k in x['rank']]) for k in extra}
            sc = [x['sibling_cos'] for x in rs if 'sibling_cos' in x]
            if sc:
                summary[tag][name]['sibling_cos_median'] = {k: round(float(np.median([d[k] for d in sc])), 6)
                                                            for k in sc[0] if 'closest' in k}
                summary[tag][name]['sibling_cos_max'] = {k: round(float(np.max([d[k] for d in sc])), 6)
                                                         for k in sc[0] if 'closest' in k}
                summary[tag][name]['pools_with_exact_1'] = {k: int(sum(d[k] > 0 for d in sc))
                                                            for k in sc[0] if 'exact' in k}
                summary[tag][name]['pools_with_identical_features'] = int(
                    sum(d['n_siblings_identical_fp_and_atom_multiset'] > 0 for d in sc))
    if leak:
        summary['train_neighbour_leakage'] = {
            part: {'n': len(v), 'median_max_tanimoto': float(np.median(v)),
                   'frac_ge_0.9': float(np.mean(np.asarray(v) >= 0.9)), 'frac_ge_0.7': float(np.mean(np.asarray(v) >= 0.7)),
                   'frac_ge_0.5': float(np.mean(np.asarray(v) >= 0.5))} for part, v in leak.items() if v}
    if V2_STATE.get('dump'):
        import pickle
        with open(os.environ['V2_DUMP_POOLS'], 'wb') as fh:
            pickle.dump(V2_STATE['dump'], fh)
    if V2_STATE.get('exact_examples') is not None:
        summary['v2_step0_exact1_examples'] = V2_STATE['exact_examples']
    out = {'seconds': round(time.time() - t0), 'models': list(models), 'global': glob, 'pools': summary,
           'per_query': rows}
    Path(a.out).write_text(json.dumps(out, default=float))
    print(json.dumps(summary, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
