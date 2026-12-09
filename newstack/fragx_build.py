"""Fragment tables for every library structure that has at least one same-formula isomer (panel identities removed).

Output npz: key_idx (library row), off [n+1], mass float64 [N], feat float16 [N, NFEAT].
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fragx as FX  # noqa: E402


def panel_keys(root):
    keys = set()
    for p in ('np250', 'vis400'):
        d = root / 'analysis/proxy/out' / p
        keys |= set(pd.read_parquet(d / 'truth.parquet').inchikey14)
        keys |= set(pd.read_parquet(d / 'mask_ik14.parquet').inchikey14)
    return keys


def work(args):
    i, smi = args
    try:
        return i, FX.enumerate_fragments(smi)
    except Exception:
        return i, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(HERE / 'out/library.npz'))
    ap.add_argument('--out', default=str(HERE / 'out/fragx_frags.npz'))
    ap.add_argument('--workers', type=int, default=30)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.lib, allow_pickle=True)
    keys, smiles, form = z['keys'], z['smiles'], z['formula']
    banned = panel_keys(HERE.parent)
    f = pd.Series(form)
    ok = (f.map(f.value_counts()).values >= 2) & np.array([k not in banned for k in keys]) & (f.values != '')
    idx = np.flatnonzero(ok)
    if a.limit:
        idx = np.random.default_rng(0).choice(idx, a.limit, replace=False)
    print(f'{len(idx):,} structures to enumerate ({int((~np.isin(keys, list(banned))).sum()):,} after panel ban)',
          flush=True)
    t0 = time.time()
    res = {}
    with Pool(a.workers) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(work, ((int(i), smiles[i]) for i in idx), chunksize=64)):
            if r is not None:
                res[i] = r
            if n % 20000 == 0:
                print(f'{n:,} done ({time.time() - t0:.0f}s)', flush=True)
    kept = np.array(sorted(res), np.int64)
    off = np.zeros(len(kept) + 1, np.int64)
    off[1:] = np.cumsum([len(res[i][0]) for i in kept])
    np.savez(a.out, key_idx=kept, off=off, mass=np.concatenate([res[i][0] for i in kept]),
             feat=np.concatenate([res[i][1] for i in kept]).astype(np.float16), banned=np.array(sorted(banned)))
    json.dump(dict(n=len(kept), frags=int(off[-1]), sec=time.time() - t0), sys.stdout)


if __name__ == '__main__':
    main()
