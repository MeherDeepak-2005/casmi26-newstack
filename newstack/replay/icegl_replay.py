#!/usr/bin/env python3
"""Replay v66ag's ICE/GL stage (cells 41+42, unmodified) on a captured pre-ICE/GL list, optionally with the
model-free channel's candidates injected right after rank 1 first, so forward simulation judges them.

  python icegl_replay.py --pre submission_pre_icegl2.csv --out arm.csv [--ours analogs.json --analog analog_cands.json
                         --n 3 --tau 0.8 --analog-out analog_cands_arm.json]
Requires /kaggle/input to hold the ICEBERG/GLACIER packages and exactly one test.parquet (the panel's).
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--pre', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--ours'); ap.add_argument('--analog'); ap.add_argument('--analog-out')
ap.add_argument('--n', type=int, default=0); ap.add_argument('--tau', type=float, default=0.8)
ap.add_argument('--at', type=int, default=2); ap.add_argument('--tag', default='arm')
a = ap.parse_args()

import pandas as pd
from rdkit import Chem
work = Path(f'/kaggle/working/replay_{a.tag}'); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
ICE_W, GL_W = f'/kaggle/working/ice_work_{a.tag}', f'/kaggle/working/gl_work_{a.tag}'
for d in (ICE_W, GL_W):
    shutil.rmtree(d, ignore_errors=True)
sub = pd.read_csv(a.pre, dtype=str, keep_default_na=False)
injected = {}
if a.n > 0:
    O = json.load(open(a.ours)); A = json.load(open(a.analog))
    canon = lambda s: (Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(s)) is not None else s)
    new = []
    for r in sub.itertuples(index=False):
        lst = [s for s in r.smiles.split(';') if s]
        d = float((A.get(r.molecule_id) or {}).get('direct', 0.0) or 0.0)
        top = [t[1] for t in (O.get(r.molecule_id) or {}).get('top', [])]
        if lst and top and d < a.tau:
            have = {canon(s) for s in lst}
            ins = [s for s in top if canon(s) not in have][:a.n]
            if ins:
                injected[r.molecule_id] = ins
                lst = (lst[:a.at - 1] + ins + lst[a.at - 1:])[:25 + len(ins)]
        new.append(';'.join(lst))
    sub['smiles'] = new
    if a.analog_out:                                     # our channel is now part of the analog generators (class-3 credit)
        for m, ins in injected.items():
            e = A.setdefault(m, {'direct': 0.0, 'cands': {}, 'smiles': {}})
            for j, s in enumerate(ins):
                e.setdefault('smiles', {})[f'OURS{j}_{m}'] = s
        json.dump(A, open(a.analog_out, 'w'))
sub.to_csv(work / 'submission.csv', index=False)
print(f'[replay] injected into {len(injected)} molecules (n={a.n}, tau={a.tau}, at={a.at})', flush=True)

g = {'ROOT': str(work), 'IS_RERUN': True, '__name__': '__replay__'}
t0 = time.time()
exec(compile((HERE / 'cell41_icekeep1.py').read_text(), 'cell41', 'exec'), g)
code42 = (HERE / 'cell42_icegl2.py').read_text().replace('/kaggle/working/ice_work', ICE_W).replace('/kaggle/working/gl_work', GL_W)
exec(compile(code42, 'cell42', 'exec'), g)
print(f'[replay] ICE/GL stage {time.time() - t0:.0f}s status={g.get("_FW", {}).get("status")}', flush=True)
out = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
out['smiles'] = [';'.join(s.split(';')[:25]) for s in out.smiles]
out.to_csv(a.out, index=False)
