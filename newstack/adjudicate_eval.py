#!/usr/bin/env python3
"""Parent-shift isomer adjudication of a base list's top-K, scored on the masked proxy panels.

For each molecule the base (v66ag) top-K candidates get model-free evidence (newstack/site_eval.py):
  derive_cos : best modified cosine of a library parent from which the candidate is ONE rule edit away
  frag_pw3   : fragment explanation of the query, weighted by peaks the top-3 parents show shifted/unshifted
  tan_cos    : max over the top-10 parents of  cosine(parent) * Tanimoto(candidate, parent)
Truth identity group hidden from the library throughout. Reports MRR per class and top-1 rescues/breaks.
  python newstack/adjudicate_eval.py [--k 5]
"""
import argparse
import os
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
sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import site_eval as se  # noqa: E402
import score_proxy as sp  # noqa: E402
from gate_eval import panel_queries  # noqa: E402

JOBS = None


def _run(j):
    job, cands = JOBS[j]
    r = se.run_query(job[:4] + ([], cands))
    return job[4], r.get('cand_feats', {})


def features(panel, truth, k, workers):
    tag = '_fragml' if os.environ.get('NS_FRAGML') else ''
    path = ROOT / f'newstack/out/adj_feats_{panel}_k{k}{tag}.json'
    if path.exists():
        return json.loads(path.read_text())
    global JOBS
    v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    jobs = panel_queries(panel, truth)
    JOBS = [(j, [s for s in v66.get(j[4], '').split(';') if s][:k]) for j in jobs]
    out, t0 = {}, time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for n, (mid, f) in enumerate(pool.imap_unordered(_run, range(len(JOBS))), 1):
            out[mid] = f
            if n % 50 == 0:
                print(f'  {panel} {n}/{len(JOBS)} ({time.time() - t0:.0f}s)', flush=True)
    path.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    se.load_globals()
    for panel in ('np250', 'vis400'):
        truth = sp.load_truth(panel)
        F = features(panel, truth, a.k, a.workers)
        v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)

        def feat(f, name):
            if f is None:
                return 0.0
            if name == 'combo':
                return f['derive_cos'] + 0.5 * (f['frag_pw3'] or 0) + 0.5 * f['tan_cos']
            return f[name] or 0.0

        strategies = {'base': None}
        for name in ('derive_cos', 'frag_pw3', 'tan_cos', 'combo'):
            for tau in (0.0, 0.05, 0.1, 0.2):
                strategies[f'swap12:{name}>{tau}'] = ('swap', name, tau)
            for lam in (0.5, 1.0, 2.0):
                strategies[f'rerank{a.k}:{name}*{lam}'] = ('rerank', name, lam)
        rows = {}
        for sname, spec in strategies.items():
            per = defaultdict(list); resc = brk = 0
            for mid, tr in truth.iterrows():
                base = [s for s in v66.get(mid, '').split(';') if s][:25]
                f = F.get(mid, {})
                lst = list(base)
                if spec and len(base) >= 2:
                    kind, name, par = spec
                    if kind == 'swap':
                        if feat(f.get(base[1]), name) - feat(f.get(base[0]), name) > par:
                            lst[0], lst[1] = lst[1], lst[0]
                    else:
                        top = base[:a.k]
                        sc = {s: 1 / (1 + i) + par * feat(f.get(s), name) for i, s in enumerate(top)}
                        lst = sorted(top, key=lambda s: -sc[s]) + base[a.k:]
                ok = lambda s: sp.scorer_key(s) in tr.aliases and (tr.cls != 3 or v_an.get(mid, False))
                r = next((i for i, s in enumerate(lst, 1) if ok(s)), None)
                r0 = next((i for i, s in enumerate(base, 1) if ok(s)), None)
                resc += (r == 1 and r0 != 1); brk += (r0 == 1 and r != 1)
                per[int(tr.cls)].append(1 / r if r else 0.0)
            row = {f'c{c}': float(np.mean(v)) for c, v in sorted(per.items())}
            row['all'] = float(np.mean([x for v in per.values() for x in v]))
            row['rescue'], row['break'] = resc, brk
            rows[sname] = row
        print(f'\n== {panel}')
        b = rows['base']['all']
        for sname, row in sorted(rows.items(), key=lambda kv: -kv[1]['all'])[:14]:
            print(f"  {sname:28s} all {row['all']:.3f} ({row['all'] - b:+.3f})  " +
                  ' '.join(f"c{c}={row.get(f'c{c}', float('nan')):.3f}" for c in (1, 2, 3)) + f"  +{row['rescue']}/-{row['break']}")
        (ROOT / f"newstack/out/adjudicate_{panel}{'_fragml' if os.environ.get('NS_FRAGML') else ''}.json").write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
