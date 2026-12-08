#!/usr/bin/env python3
"""Where should the model-free channel's candidates enter the v66ag list?
Simulates inserting our top-n picks at rank p for molecules without a strong library match (direct < tau),
optionally only when our top score clears a floor. A class-3 hit counts when v66ag's analog channel generated the
truth (base-list hit) or when the hit came from OUR channel (model-free, truth hidden from our library).
  python newstack/insert_sim.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import score_proxy as sp  # noqa: E402


def run(panel):
    truth = sp.load_truth(panel)
    v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    A = json.load(open(ROOT / f'runs/proxy_{panel}/analog_cands.json'))
    v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)
    O = json.load(open(ROOT / f'newstack/out/analogs_{panel}.json'))
    key = {}

    def k(s):
        if s not in key:
            key[s] = sp.scorer_key(s)
        return key[s]

    configs = [('base', None, None, None, None)]
    for p in (2, 3, 4, 6):
        for n in (1, 2, 3):
            for tau in (0.5, 0.8, 1.01):
                for floor in (None, 0.0, 1.0):
                    configs.append((f'p{p}_n{n}_dir<{tau}_s>{floor}', p, n, tau, floor))
    res = {}
    for name, p, n, tau, floor in configs:
        per, resc, brk = defaultdict(list), 0, 0
        for mid, tr in truth.iterrows():
            base = [s for s in v66.get(mid, '').split(';') if s][:25]
            src = {k(s): 'v' for s in base}
            lst = list(base)
            top = O.get(mid, {}).get('top', [])
            d = float((A.get(mid) or {}).get('direct', 0.0) or 0.0)
            if p and top and d < tau and (floor is None or top[0][2] >= floor):
                have = {k(s) for s in lst[:p - 1]}
                ins = []
                for t in top:
                    kk = k(t[1])
                    if kk not in have and kk not in {k(x) for x in ins}:
                        ins.append(t[1])
                    if len(ins) >= n:
                        break
                insk = {k(x) for x in ins}
                for x in ins:
                    src[k(x)] = 'o'                      # our channel generated it independently
                lst = (lst[:p - 1] + ins + [s for s in lst[p - 1:] if k(s) not in insk])[:25]
            ok = lambda s: k(s) in tr.aliases and (tr.cls != 3 or (src.get(k(s)) == 'o') or v_an.get(mid, False))
            r = next((i for i, s in enumerate(lst, 1) if ok(s)), None)
            okb = lambda s: k(s) in tr.aliases and (tr.cls != 3 or v_an.get(mid, False))
            r0 = next((i for i, s in enumerate(base, 1) if okb(s)), None)
            resc += (r == 1 and r0 != 1); brk += (r0 == 1 and r != 1)
            per[int(tr.cls)].append(1 / r if r else 0.0)
        res[name] = {'all': float(np.mean([x for v in per.values() for x in v])), 'rescue': resc, 'break': brk,
                     **{f'c{c}': float(np.mean(v)) for c, v in sorted(per.items())}}
    b = res['base']['all']
    print(f'\n== {panel}  base {b:.3f}', flush=True)
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]['all'])[:12]:
        print(f"  {name:26s} {r['all']:.3f} ({r['all'] - b:+.3f}) +{r['rescue']}/-{r['break']} " +
              ' '.join(f"c{c}={r.get(f'c{c}', float('nan')):.3f}" for c in (1, 2, 3)), flush=True)
    return res


if __name__ == '__main__':
    out = {p: run(p) for p in ('np250', 'vis400')}
    (ROOT / 'newstack/out/insert_sim.json').write_text(json.dumps(out, indent=1))
