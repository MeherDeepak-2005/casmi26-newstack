#!/usr/bin/env python3
"""Masked-truth generation benchmark: can 1-2 edit generators recreate a hidden truth from library parents?

Every panel identity (np250 + vis400, with tautomer aliases) is hidden from the library. For each np250 query:
  1. parents: library structures one or two rule-edit masses away, ranked by modified cosine (site_eval),
  2. generators propose candidates from the top parents (pluggable: rules1, rules2, lm),
  3. candidates are scored with the site_eval features (fragment explanation weighted by parent shifts, parent cosine,
     number of deriving parents) and optional priors (LM log-prob).
Reports per generator: pool recall (truth generated), pool size, MRR@25 and top-1 of the ranked pool.

  python newstack/gen_bench.py --gens rules1,rules2 [--limit 40] [--workers 8]
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis/proxy')); sys.path.insert(0, str(ROOT / 'analysis'))
import site_eval as se  # noqa: E402
from chem import ION_OFFSETS, fragment_ions, mod_cos, prep_peaks  # noqa: E402

N_PARENTS = 16
MAX_POOL = 3000
LM = None
FXN = None
FX_TOP = 200


def panel_hide():
    keys = set()
    for p in ('np250', 'vis400'):
        d = ROOT / 'analysis/proxy/out' / p
        keys |= set(pd.read_parquet(d / 'truth.parquet').inchikey14)
        keys |= set(pd.read_parquet(d / 'mask_ik14.parquet').inchikey14)
    return keys


def load_queries(panel):
    import score_proxy as S
    t = S.load_truth(panel)
    te = pd.read_parquet(ROOT / f'analysis/proxy/out/{panel}/test.parquet')
    qs = []
    for mid, g in te.groupby('molecule_id'):
        if mid not in t.index:
            continue
        q = []
        for r in g.itertuples():
            if r.adduct not in ION_OFFSETS:
                continue
            mode = 1 if str(r.adduct).endswith('-') else 0
            q.append((float(r.precursor_mz) - ION_OFFSETS[r.adduct], mode, np.asarray(r.ms2_mzs, float),
                      np.asarray(r.ms2_normalized_intensities, float)))
        if q:
            qs.append((mid, t.at[mid, 'smiles'], sorted(t.at[mid, 'aliases']), int(t.at[mid, 'cls']), q))
    return qs


PS = None


def init(hide, gens, ps_path=None, n_parents=16):
    global PS, N_PARENTS
    N_PARENTS = n_parents
    if ps_path:
        d = pd.read_parquet(ps_path)
        PS = {k: dict(zip(g.i, g.lgb)) for k, g in d[d.panel == 'np250'].groupby('molecule_id')}
    se.load_globals()
    se.LIB_HIDE = hide
    global FXN, LM
    if FRAGX:
        import torch, fragx as FX
        torch.set_num_threads(1)
        ck = torch.load(ROOT / 'runs/fragx/fragx_best.pt', map_location='cpu', weights_only=False)
        FXN = FX.FragX(**ck['cfg']).eval(); FXN.load_state_dict(ck['model'])
    if 'lm' in gens:
        import gen_lm
        LM = gen_lm.Sampler(str(HERE / 'out/np_lm.pt'), device='cpu')


FRAGX = False


def fragx_scores(smiles, qspecs, m_q):
    import torch, fragx as FX
    fr = [FX.enumerate_fragments(x) for x in smiles]
    ok = [f is not None for f in fr]
    out = np.full(len(smiles), np.nan)
    idx = [i for i, o in enumerate(ok) if o]
    if not idx:
        return out
    P = []
    for qmode, qmz, qit in qspecs:
        pk = FX.prep_peaks(qmz, qit, m_q)
        if pk is not None:
            P.append((pk, qmode))
    if not P:
        return out
    B, K = len(P), len(idx)
    mz = np.full((B, FX.PMAX), 100.0); it = np.zeros((B, FX.PMAX)); pm = np.zeros((B, FX.PMAX), bool)
    for i, ((m, t), _) in enumerate(P):
        mz[i, :len(m)], it[i, :len(m)], pm[i, :len(m)] = m, t, True
    fm = np.zeros((K, FX.FMAX)); ff = np.zeros((K, FX.FMAX, FX.NFEAT), np.float32); fk = np.zeros((K, FX.FMAX), bool)
    for j, i in enumerate(idx):
        m, f = fr[i]; fm[j, :len(m)], ff[j, :len(m)], fk[j, :len(m)] = m, f, True
    sc = np.zeros(K)
    with torch.no_grad():
        for c in range(0, K, 64):
            sl = slice(c, c + 64); k = fm[sl].shape[0]
            s = FXN(torch.as_tensor(mz), torch.as_tensor(it, dtype=torch.float32), torch.as_tensor(pm),
                    torch.as_tensor([q[1] for q in P]), torch.as_tensor(np.repeat(fm[None, sl], B, 0)),
                    torch.as_tensor(np.repeat(ff[None, sl], B, 0)), torch.as_tensor(np.repeat(fk[None, sl], B, 0)))
            sc[c:c + k] = s.float().mean(0).numpy()
    out[idx] = sc
    return out


def run(args):
    mid, tsmi, aliases, cls, query, gens = args
    t0 = time.time()
    L = se.LIB
    tkey = se.ident(tsmi)
    alias = set(aliases) | {tkey}
    m_q = float(np.median([q[0] for q in query]))
    qspecs = [(mode, *prep_peaks(mz, it, m_q)) for _, mode, mz, it in query]
    tol = max(0.002, m_q * se.PPM / 1e6)
    R = se.RULES
    # parents within one or two rule-edit masses
    cand = {}
    for d in R.all_deltas(2):
        for i in se.window(m_q - d, tol):
            cand[int(i)] = m_q - float(L['mass'][i])
    pscore = {}
    for i, shift in cand.items():
        if str(L['keys'][i]) in se.LIB_HIDE:
            continue
        best = 0.0
        for s in L['by_key'].get(i, ()):
            pmz, pit, pmode = se.lib_spec(s)
            pmz, pit = prep_peaks(pmz, pit, float(L['mass'][i]))[:2]
            for qmode, qmz, qit in qspecs:
                if qmode == pmode:
                    best = max(best, mod_cos(qmz, qit, pmz, pit, shift))
        pscore[i] = best
    if PS is not None:
        ps = PS.get(f'np250|{mid}', {})
        ranked = sorted(pscore, key=lambda i: -ps.get(i, -1e9))[:N_PARENTS]
    else:
        ranked = sorted(pscore, key=lambda i: -pscore[i])[:N_PARENTS]
    out = dict(molecule_id=mid, cls=cls, n_parents=len(ranked), sec_parents=round(time.time() - t0, 1), gens={})
    # parent reachability inside the ranked parents (does any ranked parent sit within 2 edits of the truth?)
    pools = {}
    for g in gens:
        tg = time.time()
        pool = defaultdict(lambda: {'parents': set(), 'lp': None})
        for i in ranked:
            psmi = str(L['smiles'][i])
            delta = m_q - float(L['mass'][i])
            if g in ('rules1', 'rules2'):
                for path in R.edit_paths(delta, tol, max_steps=1 if g == 'rules1' else 2):
                    try:
                        prods = R.generate(psmi, path)
                    except Exception:
                        continue
                    for p in prods:
                        k = se.ident(p)
                        if k:
                            pool[k]['smi'] = p; pool[k]['parents'].add(i)
            elif g == 'lm':
                for p, lp in LM.edit(psmi, m_q, tol):
                    k = se.ident(p)
                    if k:
                        pool[k]['smi'] = p; pool[k]['parents'].add(i)
                        pool[k]['lp'] = lp if pool[k]['lp'] is None else max(lp, pool[k]['lp'])
            if len(pool) > MAX_POOL:
                break
        pools[g] = (dict(pool), time.time() - tg)
    if 'rules2' in pools and 'lm' in pools:       # union generator
        u = {k: dict(v) for k, v in pools['rules2'][0].items()}
        for k, v in pools['lm'][0].items():
            if k in u:
                u[k]['parents'] = u[k]['parents'] | v['parents']; u[k]['lp'] = v['lp']
            else:
                u[k] = dict(v)
        pools['rules2+lm'] = (u, 0.0)
    pw_cache = {}

    def parent_weights(i, qi):
        if (i, qi) in pw_cache:
            return pw_cache[(i, qi)]
        qmode, qmz, _ = qspecs[qi]
        shift = m_q - float(L['mass'][i])
        sh = np.zeros(len(qmz), bool); un = np.zeros(len(qmz), bool)
        for s in L['by_key'].get(i, ()):
            pmz, _, pmode = se.lib_spec(s)
            if pmode != qmode or not len(pmz):
                continue
            d0 = np.abs(qmz[:, None] - pmz[None, :]).min(1)
            d1 = np.abs(qmz[:, None] - (pmz[None, :] + shift)).min(1)
            un |= d0 < 0.01; sh |= (d1 < 0.01) & (d0 >= 0.01)
        pw_cache[(i, qi)] = (sh, un)
        return sh, un

    for g, (pool, gsec) in pools.items():
        keys, F = [], defaultdict(list)
        for k, a in pool.items():
            ions = fragment_ions(a['smi'])
            if ions is None:
                continue
            num = den = 0.0
            for qi, (qmode, qmz, qit) in enumerate(qspecs):
                w = ions.best_weight(qmz, qmode); amp = np.sqrt(qit); den += amp.sum()
                num += max(float((amp * w * (1 + 3 * parent_weights(i, qi)[0] + parent_weights(i, qi)[1])).sum())
                           for i in a['parents'])
            keys.append(k)
            F['pw'].append(num / max(den, 1e-9))
            F['cos'].append(max(pscore[i] for i in a['parents']))
            F['np'].append(np.log1p(len(a['parents'])))
            F['lp'].append(a['lp'] if a['lp'] is not None else np.nan)
        rec = dict(pool=len(pool), generated=bool(alias & set(keys)), sec=round(gsec, 1))
        if keys:
            F = {n: np.asarray(v, float) for n, v in F.items()}
            z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)  # noqa: E731
            base = z(F['pw']) + z(F['cos']) + 0.3 * z(F['np'])
            variants = {'site': base}
            top = np.argsort(-base, kind='stable')[:FX_TOP] if FRAGX else []
            fx = np.full(len(keys), np.nan)
            if FRAGX:
                fx[top] = fragx_scores([pool[keys[j]]['smi'] for j in top], qspecs, m_q)
            if np.isfinite(fx).any():
                lo = np.nanmin(fx) - 10
                fxf = np.where(np.isfinite(fx), fx, lo)
                variants['fragx'] = fxf
                zf = np.where(np.isfinite(fx), (fx - np.nanmean(fx)) / (np.nanstd(fx) + 1e-9), -10)
                variants['site+fragx'] = base + zf
                variants['site+2fragx'] = base + 2 * zf
            if np.isfinite(F['lp']).any():
                lp = np.where(np.isfinite(F['lp']), F['lp'], np.nanmin(F['lp']))
                variants['site+lm'] = base + 0.5 * z(lp)
                variants['lm'] = lp
            hit = [j for j, k in enumerate(keys) if k in alias]
            rec['ranks'] = {}
            for n, v in variants.items():
                if hit:
                    order = np.argsort(-v, kind='stable')
                    pos = np.empty(len(v), int); pos[order] = np.arange(1, len(v) + 1)
                    rec['ranks'][n] = int(pos[hit].min())
        out['gens'][g] = rec
    out['sec'] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', default='rules1,rules2')
    ap.add_argument('--panel', default='np250')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--parent-scores', default='')
    ap.add_argument('--n-parents', type=int, default=16)
    ap.add_argument('--out', default=str(ROOT / 'analysis/out/gen_bench.json'))
    a = ap.parse_args()
    gens = a.gens.split(',')
    qs = load_queries(a.panel)
    if a.limit:
        qs = qs[:a.limit]
    hide = panel_hide()
    print(f'{len(qs)} queries, {len(hide)} hidden identities', flush=True)
    res, t0 = [], time.time()
    with mp.Pool(a.workers, initializer=init, initargs=(hide, gens, a.parent_scores or None, a.n_parents)) as p:
        for i, r in enumerate(p.imap_unordered(run, [q + (gens,) for q in qs])):
            res.append(r)
            if i % 25 == 0:
                print(f'{i} ({time.time() - t0:.0f}s)', flush=True)
    json.dump(res, open(a.out, 'w'))
    summarize(res)


def summarize(res):
    gens = sorted({g for r in res for g in r['gens']})
    n = len(res)
    print(f'\nqueries {n}')
    for g in gens:
        rs = [r['gens'][g] for r in res if g in r['gens']]
        gen = np.mean([x['generated'] for x in rs])
        pool = np.median([x['pool'] for x in rs])
        sec = np.mean([x['sec'] for x in rs])
        line = f'{g:10s} recall {gen:.3f}  pool median {pool:.0f}  gen sec {sec:.1f}'
        for v in ('site', 'fragx', 'site+fragx', 'site+2fragx', 'site+lm', 'lm'):
            rk = [x.get('ranks', {}).get(v) for x in rs]
            if any(k is not None for k in rk):
                rr = np.mean([1 / k if k and k <= 25 else 0 for k in rk])
                t1 = np.mean([k == 1 for k in rk])
                line += f' | {v}: MRR@25 {rr:.3f} top1 {t1:.3f} in25 {np.mean([bool(k) and k <= 25 for k in rk]):.3f}'
        print(line)


if __name__ == '__main__':
    main()
