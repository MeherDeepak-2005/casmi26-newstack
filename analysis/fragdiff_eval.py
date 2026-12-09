"""Evaluate differential-fragment evidence variants on one split of the proxy pairs (A = tune, B = confirm once)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
import chem  # noqa: E402
import fragdiff as FD  # noqa: E402


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float('nan')
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(split, variants):
    pairs = pd.read_parquet(ROOT / 'analysis/out/fragdiff/pairs.parquet')
    pairs = pairs[(pairs.split == split) & pairs.same_formula].reset_index(drop=True)
    spectra = {p: pd.read_parquet(ROOT / f'analysis/proxy/out/{p}/test.parquet') for p in ('np250', 'vis400')}
    groups = {(p, m): g.to_dict('records') for p, t in spectra.items() for m, g in t.groupby('molecule_id')}
    out = []
    for v in variants:
        D, ND = [], []
        for r in pairs.itertuples():
            pk = FD.query_peaks(groups[(r.panel, r.molecule_id)], top=v['top'])
            ia, ib = chem.fragment_ions(r.leader), chem.fragment_ions(r.challenger)
            if ia is None or ib is None or not pk:
                D.append(np.nan); ND.append(0); continue
            d, nd = FD.evidence(pk, ia, ib, alpha=v['alpha'], ppm=v['ppm'], chance=v['chance'], exclusive=v['excl'])
            D.append(d); ND.append(nd)
        D = np.array(D); lab = pairs.label.values
        ok = np.isfinite(D) & (lab >= 0)
        res = dict(v, n=int(ok.sum()), auc=auc(D[ok & (lab == 1)], D[ok & (lab == 0)]))
        for k in (5, 10, 20):
            o = np.argsort(-np.where(ok, D, -np.inf))[:k]
            o = o[np.isfinite(D[o])]
            hit = int((lab[o] == 1).sum()); brk = int((lab[o] == 0).sum())
            res[f'top{k}'] = f'{hit}/{brk}'
            res[f'gain{k}'] = 0.5 * (hit - brk)
        res['fires_D>0'] = f'{int(((D > 0) & ok & (lab == 1)).sum())}/{int(((D > 0) & ok & (lab == 0)).sum())}'
        out.append(res)
        print(json.dumps(res), flush=True)
    pd.DataFrame(out).to_csv(ROOT / f'analysis/out/fragdiff/eval_{split}.csv', index=False)
    return pairs, D


if __name__ == '__main__':
    split = sys.argv[1]
    grid = [dict(alpha=a, ppm=p, chance=c, excl=e, top=t) for a, p, c, e, t in
            itertools.product((0.0, 0.5, 1.0), (10,), (True, False), (False, True), (50,))]
    run(split, grid)
