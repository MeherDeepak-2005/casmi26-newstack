#!/usr/bin/env python3
"""Does our model-free channel generate novel (class-3) truths that v66ag's analog channel misses?
If yes, our candidates belong BEFORE v66ag's shortlist/ranker, not as a tail insert."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import score_proxy as sp
for panel in ('np250', 'vis400'):
    truth = sp.load_truth(panel)
    v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)
    A = json.load(open(ROOT / f'runs/proxy_{panel}/analog_cands.json'))
    O = json.load(open(ROOT / f'newstack/out/analogs_{panel}.json'))
    for cls in (1, 2, 3):
        ids = [m for m in truth.index if truth.at[m, 'cls'] == cls]
        ours_gen = ours_top25 = v66 = both = only_ours = 0
        for m in ids:
            al = truth.at[m, 'aliases']
            o = O.get(m, {})
            top = [t[1] for t in o.get('top', [])][:25]
            og = any(sp.scorer_key(s) in al for s in top)
            vg = bool(v_an.get(m, False))
            ours_top25 += og; v66 += vg; both += og and vg; only_ours += og and not vg
            ours_gen += bool(o.get('generated'))
        n = len(ids)
        print(f'{panel} c{cls} n={n}: v66ag generated {v66}  ours generated {ours_gen}  ours top25 {ours_top25}  '
              f'both {both}  ONLY ours {only_ours}  (v66ag cand list size ~{sum(len((A.get(m) or {}).get("cands") or {}) for m in ids) / max(n, 1):.0f})')
