#!/usr/bin/env python3
"""Merge v66ag answer lists with the model-free analog channel; class-1 lock on v66ag direct-match strength."""
import sys, json
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis/proxy')); import score_proxy as sp

def merge(base, mine, direct, lock, w_ours, k0=3):
    if direct >= lock:
        return base[:25]
    sc, smi = defaultdict(float), {}
    for i, s in enumerate(base):
        k = sp.scorer_key(s); sc[k] += 1 / (k0 + i); smi.setdefault(k, s)
    for i, s in enumerate(mine):
        k = sp.scorer_key(s); sc[k] += w_ours / (k0 + i); smi.setdefault(k, s)
    return [smi[k] for k in sorted(sc, key=lambda k: -sc[k])[:25]]

for panel in ['np250', 'vis400']:
    truth = sp.load_truth(panel); ours = json.load(open(ROOT / f'newstack/out/analogs_{panel}.json'))
    v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    A = json.load(open(ROOT / f'runs/proxy_{panel}/analog_cands.json'))
    v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)
    print(panel)
    for lock in (0.6, 0.8, 0.9, 2.0):
        for w in (0.5, 1.0, 2.0):
            per = defaultdict(list)
            for mid, tr in truth.iterrows():
                base = [s for s in v66.get(mid, '').split(';') if s][:25]
                mine = [t[1] for t in ours.get(mid, {'top': []})['top']][:25]
                mk = {sp.scorer_key(s) for s in mine}
                lst = merge(base, mine, float((A.get(mid) or {}).get('direct', 0)), lock, w)
                r = next((i for i, s in enumerate(lst, 1) if sp.scorer_key(s) in tr.aliases
                          and (tr.cls != 3 or v_an.get(mid, False) or sp.scorer_key(s) in mk)), None)
                per[int(tr.cls)].append(1 / r if r else 0)
            c = {k: np.mean(v) for k, v in per.items()}
            mix = sum(m * c[k] for k, m in ((1, .25), (2, .45), (3, .30)) if k in c) / sum(m for k, m in ((1, .25), (2, .45), (3, .30)) if k in c)
            print(f'  lock>={lock} w={w}: ' + ' '.join(f'c{k}={c[k]:.3f}' for k in sorted(c)) + f'  mix={mix:.3f}')
