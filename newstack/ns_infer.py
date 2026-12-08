#!/usr/bin/env python3
"""Kaggle inference: top-5 isomer reranker + model-free analog channel merged into an existing submission.csv.

  --rerank MODEL.txt : LightGBM reranker (train_rerank.py) reorders the base top-5; rank 1 changes only when the
                       challenger's within-list z-score beats the leader's by --tau (score = lam*z - base rank).
  --mode tail        : the analog channel's picks go in at ranks --tail-at.. (default 6..10); ranks 1-5 untouched.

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
    mid, query, extra, cands = JOBS[j]
    try:
        r = se.run_query((None, None, query, [], extra, cands))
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
    ap.add_argument('--rerank', default=''); ap.add_argument('--pc', default=''); ap.add_argument('--lotus', default='')
    ap.add_argument('--tau', type=float, default=1.5); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--mode', default='tail', choices=['tail', 'rrf'])
    ap.add_argument('--tail-at', type=int, default=6); ap.add_argument('--tail-n', type=int, default=5)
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
    run_ids = [m for m in q if m in base] if a.rerank else todo
    JOBS = [(m, q[m], [p for k, p in pseudo.items() if k != m], base[m][:a.k] if a.rerank else []) for m in run_ids]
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

    reranked = rerank_lists(a, base, ours) if a.rerank else 0
    todo_set = set(todo)
    changed, out_rows = 0, []
    for r in base_rows:
        m = r['molecule_id']
        lst = base[m]
        mine = [t[1] for t in ours.get(m, {}).get('top', [])][:25] if m in todo_set else []
        if mine and a.mode == 'tail':
            seen = {se.ident(s) or s for s in lst[:a.tail_at - 1]}
            ins = []
            for s in mine:
                k = se.ident(s) or s
                if k not in seen:
                    seen.add(k); ins.append(s)
                if len(ins) >= a.tail_n:
                    break
            rest = [s for s in lst[a.tail_at - 1:] if (se.ident(s) or s) not in {se.ident(x) or x for x in ins}]
            new = (lst[:a.tail_at - 1] + ins + rest)[:25]
            changed += new != lst[:25]
            lst = new
        elif mine:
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
    stats = {'molecules': len(base_rows), 'scored': len(ours), 'locked': len(base_rows) - len(todo), 'reranked_r1': reranked,
             'lists_changed': changed, 'errors': errs, 'pseudo_parents': len(pseudo), 'seconds': round(time.time() - t0)}
    Path(a.sub).with_name('modelfree_stats.json').write_text(json.dumps(stats))
    print('[modelfree]', stats, flush=True)


def pop_lookup(pc_dir, keys):
    """ik14 -> [lsid, lpmid, n_depositors, np_bits] from the PubChem tier arrays (memory-mapped scan)."""
    pc = Path(pc_dir)
    ik = np.load(pc / 'pc_ik14.npy', mmap_mode='r')
    cols = [np.load(pc / f'{n}.npy', mmap_mode='r') for n in ('pc_lsid', 'pc_lpmid', 'pc_n_depositors', 'pc_np')]
    U = np.array(sorted(keys), dtype='S14')
    out = {}
    for s0 in range(0, len(ik), 5_000_000):
        chunk = np.asarray(ik[s0:s0 + 5_000_000]).astype('S14')
        for j in np.where(np.isin(chunk, U))[0]:
            k = chunk[j].decode()
            row = [float(cols[0][s0 + j]), float(cols[1][s0 + j]), int(cols[2][s0 + j]), int(cols[3][s0 + j])]
            if k not in out or row[0] > out[k][0]:
                out[k] = row
    return out


def rerank_lists(a, base, ours):
    """Reorder each base top-k with the LightGBM reranker; rank 1 protected by the z-margin tau. In place."""
    import lightgbm as lgb
    import pandas as pd
    import train_rerank as trr
    t0 = time.time()
    booster = lgb.Booster(model_file=a.rerank)
    cols = json.loads(Path(a.rerank).with_name('rerank_cols.json').read_text())
    L = json.loads(Path(a.lotus).read_text()) if a.lotus else {}
    keyof = {}
    for m, r in ours.items():
        for s in base[m][:a.k]:
            keyof.setdefault(s, trr.ik14(s))
    P = pop_lookup(a.pc, {k for k in keyof.values() if k}) if a.pc else {}
    rows = []
    for m, r in ours.items():
        F = r.get('cand_feats') or {}
        for i, s in enumerate(base[m][:a.k]):
            f = F.get(s) or {}
            p = P.get(keyof[s], [0, 0, 0, 0])
            rows.append({'qid': m, 'smiles': s, 'stage_rank': i, 'lsid': p[0], 'lpmid': p[1], 'ndep': p[2], 'npbits': p[3],
                         'lotus_n': (L.get(keyof[s]) or {}).get('n', 0),
                         **{c: (f.get(c) or 0.0) for c in ('derive_cos', 'derive_n', 'frag', 'frag_pw3', 'tan_cos')}})
    if not rows:
        return 0
    D = pd.DataFrame(rows)
    D['score'] = booster.predict(trr.featurize(D)[cols].values)
    D['z'] = D.groupby('qid').score.transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
    moved = 0
    for m, g in D.groupby('qid'):
        if len(g) < 2:
            continue
        full = base[m]
        sc = {r.smiles: a.lam * r.z - r.stage_rank for r in g.itertuples()}
        new = sorted(sc, key=lambda s: -sc[s])
        z = dict(zip(g.smiles, g.z))
        if new[0] != full[0] and z[new[0]] - z[full[0]] < a.tau:
            new.remove(full[0]); new.insert(0, full[0])
        moved += new[0] != full[0]
        base[m] = new + full[len(g):]
    print(f'[rerank] {D.qid.nunique()} lists, rank-1 changed {moved}, pop hits {len(P)}/{len(set(keyof.values()))} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return moved


if __name__ == '__main__':
    main()
