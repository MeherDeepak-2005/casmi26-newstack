#!/usr/bin/env python3
"""Combine v66ag proxy answer lists with the model-free analog channel and score per novelty class.

Step 1 (cached): model-free analog lists for every panel molecule, truth identity group hidden from the library.
Step 2: insertion strategies (tail-only, gated top insertion) scored with the proxy rules:
        class 3 -> a v66ag hit counts only if v66ag's own analog channel generated it; our analogs always count
        (the truth is hidden from our library, and we never use a structure database).

  python newstack/gate_eval.py [--panels vis400,np250] [--workers 6]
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
from chem import ION_OFFSETS  # noqa: E402

MIX = {1: 0.25, 2: 0.45, 3: 0.30}
TAG = ''          # cache suffix for analog lists (set from --n-parents / --hide-panel)
HIDE_PANEL = False


def panel_queries(panel, truth):
    t = pd.read_parquet(ROOT / f'analysis/proxy/out/{panel}/test.parquet')
    q = defaultdict(list)
    for r in t.itertuples():
        if r.adduct not in ION_OFFSETS:
            continue
        mode = 0 if str(r.ionization_mode).lower().startswith('pos') else 1
        q[r.molecule_id].append((r.precursor_mz - ION_OFFSETS[r.adduct], mode,
                                 np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)))
    jobs = []
    for mid, rows in q.items():
        tr = truth.loc[mid]
        jobs.append((se.ident(tr.smiles), tr.formula, rows, sorted(tr.aliases), mid))
    return jobs


def _run(job):
    r = se.run_query(job[:4])
    r['molecule_id'] = job[4]
    return r


def analog_lists(panel, truth, workers):
    path = ROOT / f'newstack/out/analogs_{panel}{TAG}.json'
    if path.exists():
        return json.loads(path.read_text())
    jobs = panel_queries(panel, truth)
    se.load_globals()
    if HIDE_PANEL:
        import gen_bench
        se.LIB_HIDE = gen_bench.panel_hide()
    out, t0 = {}, time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            out[r['molecule_id']] = r
            if n % 50 == 0 or n == len(jobs):
                print(f'  {panel} {n}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    path.write_text(json.dumps(out))
    return out


def rank_in(lst, aliases):
    for i, s in enumerate(lst[:25], 1):
        if sp.scorer_key(s) in aliases:
            return i
    return None


def evaluate(panel, workers):
    truth = sp.load_truth(panel)
    ours = analog_lists(panel, truth, workers)
    v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)

    def strategy(name, mid, base, mine, top):
        if name == 'v66ag':
            return base
        if name.startswith('tail'):
            k = int(name[4:])
            head = base[:25 - k]
            return head + [s for s in mine if s not in head][:k]
        if name.startswith('gate'):                 # gate<tau>_<k>: our top-k first when top parent cosine >= tau
            tau, k = name[4:].split('_'); tau, k = float(tau), int(k)
            if top and top[0][3] >= tau:
                head = mine[:k]
                return head + [s for s in base if s not in head]
            return strategy('tail8', mid, base, mine, top)
        raise ValueError(name)

    names = ['v66ag', 'tail5', 'tail8', 'tail12'] + [f'gate{t}_{k}' for t in (0.7, 0.8, 0.85, 0.9, 0.95) for k in (1, 3, 5)]
    res = {n: defaultdict(list) for n in names}
    for mid, tr in truth.iterrows():
        base = [s for s in v66.get(mid, '').split(';') if s][:25]
        o = ours.get(mid, {'top': []})
        mine = [t[1] for t in o['top']]
        for n in names:
            lst = strategy(n, mid, base, mine, o['top'])
            r = None
            for i, s in enumerate(lst[:25], 1):
                if sp.scorer_key(s) in tr.aliases:
                    from_ours = s in mine
                    if tr.cls == 3 and not from_ours and not v_an.get(mid, False):
                        continue
                    r = i
                    break
            res[n][int(tr.cls)].append(1.0 / r if r else 0.0)
    table = {}
    for n in names:
        row = {f'c{c}': float(np.mean(v)) for c, v in sorted(res[n].items())}
        row['raw'] = float(np.mean([x for v in res[n].values() for x in v]))
        present = [c for c in (1, 2, 3) if res[n].get(c)]
        row['mix'] = sum(MIX[c] * row[f'c{c}'] for c in present) / sum(MIX[c] for c in present)
        table[n] = row
    gen3 = sum(1 for mid, tr in truth.iterrows() if tr.cls == 3 and rank_in([t[1] for t in ours.get(mid, {'top': []})['top']], tr.aliases))
    return table, gen3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panels', default='vis400,np250')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--n-parents', type=int, default=se.N_PARENTS)
    ap.add_argument('--hide-panel', action='store_true')
    a = ap.parse_args()
    global TAG, HIDE_PANEL
    se.N_PARENTS, HIDE_PANEL = a.n_parents, a.hide_panel
    TAG = f'_np{a.n_parents}' + ('_hp' if a.hide_panel else '')
    allres = {}
    for panel in a.panels.split(','):
        table, gen3 = evaluate(panel, a.workers)
        allres[panel] = table
        print(f'\n== {panel}  (class-3 truths in our top-25 analogs: {gen3})')
        print(f"{'strategy':14s} " + ' '.join(f'{c:>7s}' for c in ('c1', 'c2', 'c3', 'raw', 'mix')))
        for n, row in table.items():
            print(f'{n:14s} ' + ' '.join(f"{row.get(c, float('nan')):7.3f}" for c in ('c1', 'c2', 'c3', 'raw', 'mix')))
    (ROOT / f'newstack/out/gate_eval{TAG}.json').write_text(json.dumps(allres, indent=1))


if __name__ == '__main__':
    main()
