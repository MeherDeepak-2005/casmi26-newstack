"""Reachability ceiling for edit-based generation: with each panel truth hidden from the library, is any remaining
library structure within 1 or 2 rule edits (newstack/analog_gen.py) of the truth?  Also nearest-neighbour Tanimoto.
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack')); sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import analog_gen as AG  # noqa: E402
import score_proxy as S  # noqa: E402
RDLogger.DisableLog('rdApp.*')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
TOPN = 30


def fp(s):
    m = Chem.MolFromSmiles(s)
    return GEN.GetFingerprint(m) if m else None


def init():
    global LIB, FPS, MASS
    z = np.load(ROOT / 'newstack/out/library.npz', allow_pickle=True)
    LIB = (z['keys'], z['smiles']); MASS = z['mass']
    FPS = [None] * len(LIB[0])


def job(args):
    mid, cls, tsmi, aliases, nn_idx, nn_sim = args
    tkey = S.scorer_key(tsmi)
    keys, smiles = LIB
    tm = Chem.MolFromSmiles(tsmi)
    from rdkit.Chem.Descriptors import ExactMolWt
    tmass = ExactMolWt(tm)
    reach = {1: None, 2: None}
    for j, sim in zip(nn_idx, nn_sim):
        delta = tmass - MASS[j]
        for path in AG.edit_paths(delta, 0.003, 2):
            prods = AG.generate(str(smiles[j]), path)
            if any(S.scorer_key(p) == tkey for p in prods):
                k = len(path)
                if reach[k] is None:
                    reach[k] = (str(keys[j]), round(float(sim), 3), path)
        if reach[1]:
            break
    return dict(molecule_id=mid, cls=cls, nn_sim=float(nn_sim[0]) if len(nn_sim) else 0.0,
                reach1=reach[1], reach2=reach[2])


def main():
    import pandas as pd
    z = np.load(ROOT / 'newstack/out/library.npz', allow_pickle=True)
    keys = z['keys']
    fps_path = ROOT / 'analysis/out/lib_morgan2.npy'
    if fps_path.exists():
        bits = np.load(fps_path)
    else:
        with mp.Pool(8) as p:
            bits = np.stack(p.map(_bits, z['smiles'], chunksize=2000))
        np.save(fps_path, bits)
    U = np.unpackbits(bits, axis=1).astype(np.float32)
    pop = U.sum(1)
    out_jobs = []
    for panel in ('np250', 'vis400'):
        t = S.load_truth(panel)
        for mid, r in t.iterrows():
            tv = np.unpackbits(_bits(r.smiles)).astype(np.float32)
            inter = U @ tv
            sim = inter / (pop + tv.sum() - inter + 1e-9)
            sim[np.isin(keys, list(r.aliases))] = -1
            o = np.argsort(-sim)[:TOPN]
            out_jobs.append((f'{panel}|{mid}', int(r.cls), r.smiles, r.aliases, o, sim[o]))
    print('queries', len(out_jobs), flush=True)
    res = []
    with mp.Pool(8, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(job, out_jobs, chunksize=4)):
            res.append(r)
            if i % 100 == 0:
                print(i, flush=True)
    df = pd.DataFrame(res)
    df['panel'] = df.molecule_id.str.split('|').str[0]
    df.to_json(ROOT / 'analysis/out/edit_reach.json', orient='records')
    for panel, g in df.groupby('panel'):
        for c, h in list(g.groupby('cls')) + [('all', g)]:
            print(panel, 'cls', c, 'n', len(h), 'reach<=1 %.2f' % h.reach1.notna().mean(),
                  'reach<=2 %.2f' % (h.reach1.notna() | h.reach2.notna()).mean(),
                  'nn_sim median %.2f' % h.nn_sim.median(), '>=0.7 %.2f' % (h.nn_sim >= 0.7).mean(), flush=True)


def _bits(s):
    f = fp(s)
    a = np.zeros(2048, np.uint8)
    if f is not None:
        DataStructs.ConvertToNumpyArray(f, a)
    return np.packbits(a)


if __name__ == '__main__':
    main()
