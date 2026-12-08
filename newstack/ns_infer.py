#!/usr/bin/env python3
"""Kaggle inference: model-free analog channel merged into an existing submission.csv.

  python ns_infer.py TEST_PARQUET SUBMISSION_CSV ANALOG_CANDS_JSON [--lock 0.9] [--w 0.5] [--pseudo 0.7]

* Library spectra parents (built by build_library.py, path in NS_LIB) plus pseudo-label parents: other test
  molecules whose base rank-1 has direct-match strength >= --pseudo (their own spectra, predicted structure).
* Merge: molecules with base direct-match strength >= --lock keep the base list unchanged; otherwise
  reciprocal-rank fusion  1/(3+i) (base)  +  w/(3+i) (analog channel), deduplicated by identity, top 25.
* The submission is replaced atomically and only after validation; any failure keeps the base file.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_eval as se  # noqa: E402
from chem import ION_OFFSETS  # noqa: E402

JOBS = None


def _run(j):
    mid, query, extra = JOBS[j]
    try:
        r = se.run_query((None, None, query, [], extra))
    except Exception as e:                              # one bad molecule must not sink the run
        r = {'top': [], 'error': repr(e)}
    r['molecule_id'] = mid
    return r


def main():
    global JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument('test'); ap.add_argument('sub'); ap.add_argument('analog')
    ap.add_argument('--lock', type=float, default=0.9)
    ap.add_argument('--w', type=float, default=0.5)
    ap.add_argument('--pseudo', type=float, default=0.7)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--budget', type=float, default=2400, help='seconds for scoring; unfinished molecules keep base')
    a = ap.parse_args()
    t0 = time.time()
    rows = pq.read_table(a.test).to_pylist()
    q = defaultdict(list)
    for r in rows:
        if r['adduct'] not in ION_OFFSETS or not r['ms2_mzs']:
            continue
        mode = 0 if str(r['ionization_mode']).lower().startswith('pos') else 1
        q[r['molecule_id']].append((r['precursor_mz'] - ION_OFFSETS[r['adduct']], mode,
                                    np.asarray(r['ms2_mzs'], float), np.asarray(r['ms2_normalized_intensities'], float)))
    with open(a.sub, encoding='utf8', newline='') as f:
        base_rows = list(csv.DictReader(f))
    base = {r['molecule_id']: [s for s in r['smiles'].split(';') if s] for r in base_rows}
    A = json.loads(Path(a.analog).read_text()) if Path(a.analog).exists() else {}
    direct = {m: float((A.get(m) or {}).get('direct', 0.0) or 0.0) for m in base}

    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    pseudo = {}
    for m, lst in base.items():
        if lst and direct[m] >= a.pseudo and m in q:
            mol = Chem.MolFromSmiles(lst[0])
            if mol is not None:
                pseudo[m] = {'smi': lst[0], 'mass': ExactMolWt(mol), 'key': se.ident(lst[0]),
                             'specs': [(mode, mz, it) for _, mode, mz, it in q[m]]}
    print(f'[modelfree] {len(q)} molecules, {len(pseudo)} pseudo parents ({time.time() - t0:.0f}s)', flush=True)
    se.load_globals()
    print(f'[modelfree] library loaded ({time.time() - t0:.0f}s)', flush=True)
    todo = [m for m in q if m in base and direct[m] < a.lock]
    JOBS = [(m, q[m], [p for k, p in pseudo.items() if k != m]) for m in todo]
    ours, t1 = {}, time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        it = pool.imap_unordered(_run, range(len(JOBS)))
        while len(ours) < len(JOBS):
            left = a.budget - (time.time() - t1)
            if left <= 0:
                print('[modelfree] budget reached; remaining molecules keep the base list', flush=True)
                pool.terminate()
                break
            try:
                r = it.next(timeout=left)
            except (mp.TimeoutError, StopIteration):
                pool.terminate()
                break
            ours[r['molecule_id']] = r
            if len(ours) % 50 == 0:
                print(f'[modelfree] {len(ours)}/{len(JOBS)} ({time.time() - t0:.0f}s)', flush=True)

    changed, out_rows = 0, []
    for r in base_rows:
        m = r['molecule_id']
        lst = base[m]
        mine = [t[1] for t in ours.get(m, {}).get('top', [])][:25]
        if mine:
            sc, smi = defaultdict(float), {}
            for i, s in enumerate(lst[:25]):
                k = se.ident(s) or s; sc[k] += 1 / (3 + i); smi.setdefault(k, s)
            for i, s in enumerate(mine):
                k = se.ident(s) or s; sc[k] += a.w / (3 + i); smi.setdefault(k, s)
            new = [smi[k] for k in sorted(sc, key=lambda k: -sc[k])[:25]]
            changed += new[:25] != lst[:25]
            lst = new
        out_rows.append({'molecule_id': m, 'smiles': ';'.join(lst[:25])})
    assert len(out_rows) == len(base_rows) and all(r['smiles'] for r in out_rows)
    assert all(len(r['smiles'].split(';')) <= 25 for r in out_rows)
    tmp = Path(a.sub).with_suffix('.modelfree.tmp')
    with open(tmp, 'w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['molecule_id', 'smiles']); w.writeheader(); w.writerows(out_rows)
    os.replace(tmp, a.sub)
    errs = sum(1 for r in ours.values() if 'error' in r)
    stats = {'molecules': len(base_rows), 'scored': len(ours), 'locked': len(base_rows) - len(todo),
             'lists_changed': changed, 'errors': errs, 'pseudo_parents': len(pseudo), 'seconds': round(time.time() - t0)}
    Path(a.sub).with_name('modelfree_stats.json').write_text(json.dumps(stats))
    print('[modelfree]', stats, flush=True)


if __name__ == '__main__':
    main()
