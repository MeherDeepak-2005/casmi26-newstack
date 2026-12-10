"""Paired bootstrap of masked-np250 generation MRR@25 between benchmark runs (analysis/out/gb_*.json)."""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'out'


def rr(path, gen, var='site'):
    d = {}
    for r in json.load(open(path)):
        k = r['gens'].get(gen, {}).get('ranks', {}).get(var)
        d[r['molecule_id']] = 1 / k if k and k <= 25 else 0.0
    return d


base_name = sys.argv[1] if len(sys.argv) > 1 else 'gb_cos16:rules1'
bn, bg = base_name.split(':')
base = rr(OUT / f'{bn}.json', bg)
ids = sorted(base)
b = np.array([base[i] for i in ids])
rng = np.random.default_rng(0)
B = rng.integers(0, len(ids), (5000, len(ids)))
print(f'base {base_name}: MRR {b.mean():.3f}')
for f in sorted(OUT.glob('gb_*.json')):
    for g in ('rules1', 'rules2'):
        d = rr(f, g)
        if set(d) != set(ids):
            continue
        x = np.array([d[i] for i in ids]); diff = x - b
        bs = diff[B].mean(1)
        print(f'{f.stem:10s} {g}: MRR {x.mean():.3f}  delta {diff.mean():+.3f}  95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
              f'  wins/losses {(diff > 0).sum()}/{(diff < 0).sum()}')
