#!/usr/bin/env python3
"""Transductive pseudo-label parents: confident panel predictions become extra library parents for the others.

Pseudo label of molecule B = v66ag's rank-1 structure, with B's own spectra, if confident.
Leak guards: a molecule never uses its own pseudo entry; a pseudo entry whose structure is the query's truth
is hidden (hide_keys); a class-3 molecule's rank-1 is dropped when it equals its truth and v66ag's analog channel
did not generate it (in reality that structure would not have been in the database).

Compares, for each confidence rule, the analog channel's MRR@25 per class and the tail/gated combinations.
  python newstack/pseudo_eval.py [--panels np250,vis400]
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
sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import site_eval as se  # noqa: E402
import score_proxy as sp  # noqa: E402
from gate_eval import panel_queries  # noqa: E402

JOBS = None


def _run(j):
    job, extra = JOBS[j]
    r = se.run_query(job[:4] + (extra,))
    r['molecule_id'] = job[4]
    return r


def main():
    global JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument('--panels', default='np250,vis400')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--hide-panel', action='store_true', help='hide every panel identity from the library')
    ap.add_argument('--rules', default='none,direct>=0.7,all_rank1')
    a = ap.parse_args()
    se.load_globals()
    report = {}
    for panel in a.panels.split(','):
        truth = sp.load_truth(panel)
        jobs = panel_queries(panel, truth)
        se.LIB_HIDE = set().union(*[set(a) for a in truth.aliases]) if a.hide_panel else set()
        v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        A = json.load(open(ROOT / f'runs/proxy_{panel}/analog_cands.json'))
        v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)
        pseudo = {}
        for job in jobs:
            mid = job[4]
            top1 = (v66.get(mid, '').split(';') or [''])[0]
            if not top1:
                continue
            tr = truth.loc[mid]
            if tr.cls == 3 and sp.scorer_key(top1) in tr.aliases and not v_an.get(mid, False):
                continue
            from rdkit.Chem.Descriptors import ExactMolWt
            from rdkit import Chem
            m = Chem.MolFromSmiles(top1)
            if m is None:
                continue
            pseudo[mid] = {'smi': top1, 'mass': ExactMolWt(m), 'key': sp.scorer_key(top1),
                           'specs': [(mode, mz, it) for _, mode, mz, it in job[2]],
                           'direct': float((A.get(mid) or {}).get('direct', 0.0)), 'correct': sp.scorer_key(top1) in tr.aliases}
        oracle = {}
        for job in jobs:                                 # ceiling: other molecules' TRUE structures as parents
            mid = job[4]; tr = truth.loc[mid]
            from rdkit.Chem.Descriptors import ExactMolWt
            from rdkit import Chem
            m = Chem.MolFromSmiles(tr.smiles)
            if m is None:
                continue
            oracle[mid] = {'smi': tr.smiles, 'mass': ExactMolWt(m), 'key': sp.scorer_key(tr.smiles), 'cls': int(tr.cls),
                           'specs': [(mode, mz, it) for _, mode, mz, it in job[2]], 'direct': 1.0, 'correct': True}
        print(f'{panel}: {len(pseudo)} pseudo labels, {sum(p["correct"] for p in pseudo.values())} correct', flush=True)
        report[panel] = {}
        for rule, thr in [(r, t) for r, t in (('none', None), ('direct>=0.7', 0.7), ('all_rank1', -1.0),
                                              ('oracle_cls12', 'o12'), ('oracle_all', 'oall')) if r in a.rules.split(',')]:
            t0 = time.time()
            JOBS = []
            for job in jobs:
                if thr is None:
                    extra = []
                elif thr == 'o12':
                    extra = [p for m, p in oracle.items() if m != job[4] and p['cls'] in (1, 2)]
                elif thr == 'oall':
                    extra = [p for m, p in oracle.items() if m != job[4]]
                else:
                    extra = [p for m, p in pseudo.items() if m != job[4] and p['direct'] >= thr]
                JOBS.append((job, extra))
            res = {}
            with mp.get_context('fork').Pool(a.workers) as pool:
                for r in pool.imap_unordered(_run, range(len(JOBS))):
                    res[r['molecule_id']] = r
            per = defaultdict(list); used = 0
            for mid, tr in truth.iterrows():
                lst = [t[1] for t in res.get(mid, {'top': []})['top']][:25]
                used += any(len(t) > 6 and t[6] for t in res.get(mid, {'top': []})['top'][:5])
                rk = next((i for i, s in enumerate(lst, 1) if sp.scorer_key(s) in tr.aliases), None)
                per[int(tr.cls)].append(1 / rk if rk else 0.0)
            row = {f'c{c}': float(np.mean(v)) for c, v in sorted(per.items())}
            row['n_extra'] = len(JOBS[0][1]); row['queries_with_pseudo_in_top5'] = used
            report[panel][rule] = row
            print(f'  {rule:12s} analog-channel MRR ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items())
                  + f'  ({time.time() - t0:.0f}s)', flush=True)
            Path(ROOT / f'newstack/out/analogs_{panel}_pseudo_{rule.replace(">=", "ge")}{"_hidepanel" if a.hide_panel else ""}.json').write_text(json.dumps(res))
    (ROOT / f"newstack/out/pseudo_eval{'_oracle' if 'oracle' in a.rules else ''}{'_hidepanel' if a.hide_panel else ''}.json").write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
