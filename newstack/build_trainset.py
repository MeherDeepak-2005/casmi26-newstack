#!/usr/bin/env python3
"""Masked training set for a top-K isomer reranker, built only from features that cannot leak.

Queries: ~N/2 enveda-180 timsTOF molecules + ~N/2 natural products (in LOTUS) from the other libraries; every
proxy-panel identity excluded. Each query's own identity is hidden from the spectral library.
Pool: same-formula structures from the library and LOTUS, first stage = top-K by PubChem substance count,
truth added if missing (flagged). Features per candidate:
  PubChem lsid / lpmid / depositors / NP bits (lookup by InChIKey block), LOTUS organisms,
  model-free derive_cos, derive_n, frag, frag_pw3, tan_cos (newstack/site_eval.py).
  python newstack/build_trainset.py popularity          # PubChem lookup restricted to the candidate universe
  python newstack/build_trainset.py build [--n 5000]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
import site_eval as se  # noqa: E402
from chem import ION_OFFSETS  # noqa: E402

PC = ROOT / 'data/pubchem_prior'
OUT = ROOT / 'newstack/out'
TOPK = 12


def universe_keys():
    L = json.loads((OUT / 'lotus.json').read_text())
    lib = np.load(OUT / 'library.npz')
    keys = set(L) | set(map(str, lib['keys']))
    extra = OUT / 'panel_cand_ik14.json'
    if extra.exists():
        keys |= set(json.loads(extra.read_text()))
    return keys


def popularity():
    """ik14 -> [lsid, lpmid, n_depositors, np_bits] for every key in the candidate universe."""
    U = np.array(sorted(universe_keys()), dtype='S14')
    ik = np.load(PC / 'pc_ik14.npy', mmap_mode='r')
    cols = {n: np.load(PC / f'{n}.npy', mmap_mode='r') for n in ('pc_lsid', 'pc_lpmid', 'pc_n_depositors', 'pc_np')}
    print('tier', ik.shape, ik.dtype, 'universe', len(U), flush=True)
    out = {}
    step = 5_000_000
    for s in range(0, len(ik), step):
        chunk = np.asarray(ik[s:s + step]).astype('S14')
        hit = np.where(np.isin(chunk, U))[0]
        for j in hit:
            k = chunk[j].decode()
            row = [float(cols['pc_lsid'][s + j]), float(cols['pc_lpmid'][s + j]),
                   int(cols['pc_n_depositors'][s + j]), int(cols['pc_np'][s + j])]
            if k not in out or row[0] > out[k][0]:
                out[k] = row
        print(f'  {s + len(chunk):,}  matched {len(out):,}', flush=True)
    (OUT / 'pubchem_pop.json').write_text(json.dumps(out))


JOBS = None


def _run(j):
    qid, truth_key, formula, query, pool = JOBS[j]
    try:
        r = se.run_query((truth_key, formula, query, [], [], [c[1] for c in pool]))
        return qid, r.get('cand_feats', {})
    except Exception as e:
        return qid, {'__error__': repr(e)}


def build(n, workers=6):
    global JOBS
    import pyarrow.dataset as pds
    L = json.loads((OUT / 'lotus.json').read_text())
    P = json.loads((OUT / 'pubchem_pop.json').read_text())
    lib = np.load(OUT / 'library.npz')
    by_formula = defaultdict(dict)                       # formula -> ik14 -> smiles
    for k, v in L.items():
        by_formula[v['f']].setdefault(k, v['s'])
    for k, f, s in zip(lib['keys'], lib['formula'], lib['smiles']):
        by_formula[str(f)].setdefault(str(k), str(s))
    excl = set()
    for p in ('np250', 'vis400'):
        excl |= set(pd.read_parquet(ROOT / f'analysis/proxy/out/{p}/mask_ik14.parquet').inchikey14)
        excl |= set(pd.read_parquet(ROOT / f'analysis/proxy/out/{p}/truth.parquet').inchikey14)
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'instrument_type', 'adduct',
            'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    t = pds.dataset(ROOT / 'data/train.parquet').to_table(columns=cols, filter=pds.field('adduct').isin(list(ION_OFFSETS))).to_pandas()
    t = t[~t.inchikey14.isin(excl) & ~t.ingest_lib.isin(['enveda-np-examples'])]
    tims = t[(t.ingest_lib == 'enveda-180') & (t.instrument_type == 'timsTOF')]
    npl = t[(t.ingest_lib != 'enveda-180') & t.inchikey14.isin(set(L))]
    rng = np.random.default_rng(0)
    picks = []
    for name, df in (('tims', tims), ('np', npl)):
        ks = df.inchikey14.unique()
        ks = rng.choice(ks, min(n // 2, len(ks)), replace=False)
        sub = df[df.inchikey14.isin(set(ks))]
        if name == 'np':                                 # one library per molecule, like one acquisition set
            sub = sub[sub.ingest_lib == sub.groupby('inchikey14').ingest_lib.transform('first')]
        picks.append((name, sub))
    jobs, meta = [], {}
    for name, sub in picks:
        for k, g in sub.groupby('inchikey14'):
            g = g.head(6)
            r0 = g.iloc[0]
            pool = by_formula.get(r0.molecular_formula, {})
            if len(pool) < 2:
                continue
            full = sorted(pool, key=lambda c: -(P.get(c, [0])[0]))
            ranked = full[:TOPK]
            added = k not in ranked                      # truth outside first stage: flagged, dropped when training
            if added:
                ranked = ranked[:TOPK - 1] + [k]
            cands = [(c, pool.get(c) or r0.normalized_smiles) for c in ranked]
            query = [(row.precursor_mz - ION_OFFSETS[row.adduct], 0 if str(row.ionization_mode).lower().startswith('pos') else 1,
                      np.asarray(row.ms2_mzs, float), np.asarray(row.ms2_normalized_intensities, float)) for row in g.itertuples()]
            qid = f'{name}:{k}'
            truth_key = se.ident(r0.normalized_smiles)
            jobs.append((qid, truth_key, r0.molecular_formula, query, cands))
            meta[qid] = {'group': name, 'truth': k, 'truth_id': truth_key, 'cands': cands, 'added': added, 'pool_n': len(pool)}
    print(f'{len(jobs)} queries ({sum(m["group"] == "tims" for m in meta.values())} timsTOF)', flush=True)
    se.load_globals()
    JOBS = jobs
    rows, t0 = [], time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for i, (qid, feats) in enumerate(pool.imap_unordered(_run, range(len(jobs)), chunksize=4), 1):
            m = meta[qid]
            if '__error__' in feats:
                continue
            for rank, (ck, smi) in enumerate(m['cands']):
                f = feats.get(smi)
                if f is None:
                    continue
                p = P.get(ck, [0, 0, 0, 0])
                rows.append({'qid': qid, 'group': m['group'], 'cand': ck, 'smiles': smi, 'stage_rank': rank, 'added': int(m['added']), 'pool_n': m['pool_n'],
                             'label': int(ck == m['truth'] or se.ident(smi) == m['truth_id']),
                             'lsid': p[0], 'lpmid': p[1], 'ndep': p[2], 'npbits': p[3],
                             'lotus_n': (L.get(ck) or {}).get('n', 0), **{kk: (vv if vv is not None else 0.0) for kk, vv in f.items()}})
            if i % 250 == 0:
                print(f'  {i}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / 'rerank_train.parquet')
    print(df.shape, 'queries with a positive', df.groupby('qid').label.max().sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--n', type=int, default=5000); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    popularity() if a.cmd == 'popularity' else build(a.n, a.workers)
