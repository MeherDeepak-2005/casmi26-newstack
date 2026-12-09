#!/usr/bin/env python3
"""analog_gen sibling bank for training lists + masked 1-edit V3 pools for V2 queries -> siblings_v2.pt.

Parents are the nearest training-library structures (Morgan r2 Tanimoto, truth excluded); siblings are mass-matched
1-edit analogs (analog_gen.edit_paths(m_t - m_p, 0.003, max_steps=1) + generate). V1/V2 identities never enter the
training bank; V3 pools keep the truth and drop every other V1/V2 identity.

  python newstack/build_siblings.py --prepared /root/w/v2/prepared_v2.pt --out /root/w/v2/siblings_v2.pt \
      --n-train 30000 --workers 30
"""
import argparse
import importlib.util
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_common as V  # noqa: E402

G = {}


def _init(lib_smiles, lib_keys, banned):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    spec = importlib.util.spec_from_file_location('analog_gen', HERE / 'analog_gen.py')
    rules = importlib.util.module_from_spec(spec)
    sys.modules['analog_gen'] = rules
    spec.loader.exec_module(rules)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    G.update(rules=rules, gen=gen, keys=lib_keys, smiles=lib_smiles, banned=banned, keep=V.load_fp_keep(),
             fps=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in lib_smiles])


def _siblings(job):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors
    from chem import identity
    qid, key, smi, cap, parents, keep_truth = job
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return qid, []
    m_t = Descriptors.ExactMolWt(mol)
    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(G['gen'].GetFingerprint(mol), G['fps']))
    out, seen, used = [], {key}, 0
    for i in np.argsort(-sims)[:parents * 3]:
        if used >= parents or len(out) >= cap:
            break
        pk, ps = G['keys'][i], G['smiles'][i]
        if pk == key:
            continue
        pm = Chem.MolFromSmiles(ps)
        if pm is None:
            continue
        used += 1
        for path in G['rules'].edit_paths(m_t - Descriptors.ExactMolWt(pm), 0.003, max_steps=1):
            try:
                prods = G['rules'].generate(ps, path)
            except Exception:
                continue
            for q in sorted(prods):
                k = identity(q)
                if not k or k in seen or k in G['banned']:
                    continue
                seen.add(k)
                f = V.featurize(q, G['keep'])
                if f is not None:
                    out.append((k, q, f))
                if len(out) >= cap:
                    break
            if len(out) >= cap:
                break
    return qid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-train', type=int, default=30000)
    ap.add_argument('--n-v3', type=int, default=1500)
    ap.add_argument('--train-cap', type=int, default=16)
    ap.add_argument('--v3-cap', type=int, default=47)
    ap.add_argument('--parents', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    d = torch.load(a.prepared, weights_only=False)
    m = d['mols']
    keys, smiles = list(m['keys']), list(m['smiles'])
    tr = d['train_ids']
    held = set(int(i) for i in np.r_[d['v1_ids'], d['v2_ids']])
    banned = {keys[i] for i in held}
    rng = np.random.default_rng(20261209)
    tier = m['tier'][tr]
    mix = (0.40, 0.35, 0.25)
    pick = []
    for t, f in enumerate(mix):
        pool = tr[tier == t]
        pick += rng.choice(pool, min(len(pool), int(a.n_train * f)), replace=False).tolist()
    v3q = [int(i) for i in rng.permutation(d['v2_ids'])[:a.n_v3]]
    jobs = [(int(i), keys[i], smiles[i], a.train_cap, a.parents, False) for i in pick]
    jobs += [(-1 - int(i), keys[i], smiles[i], a.v3_cap, a.parents, True) for i in v3q]
    lib_smiles, lib_keys = [smiles[i] for i in tr], [keys[i] for i in tr]
    print(f'{len(pick)} train positives, {len(v3q)} V3 queries, library {len(tr)}', flush=True)
    key_to_id = {k: i for i, k in enumerate(keys)}
    extra_keys, extra_feats = [], []
    train_bank, v3_pools = {}, {}
    ctx = mp.get_context('fork')
    with ctx.Pool(a.workers, initializer=_init, initargs=(lib_smiles, lib_keys, banned)) as pool:
        for n, (qid, sibs) in enumerate(pool.imap_unordered(_siblings, jobs, chunksize=8), 1):
            ids = []
            for k, q, f in sibs:
                if k not in key_to_id:
                    key_to_id[k] = len(keys) + len(extra_keys)
                    extra_keys.append(k); extra_feats.append(f)
                ids.append(key_to_id[k])
            if qid >= 0:
                if ids:
                    train_bank[qid] = np.asarray(ids, np.int64)
            else:
                q = -1 - qid
                if len(ids) >= 2:
                    v3_pools[q] = np.asarray([q] + ids, np.int64)
            if n % 1000 == 0:
                print(f'{n}/{len(jobs)} extra {len(extra_keys)} ({time.time() - t0:.0f}s)', flush=True)
    graphs = [f[0] for f in extra_feats]
    ext = dict(keys=extra_keys, mass=np.array([f[3] for f in extra_feats]),
               fp=np.stack([f[1] for f in extra_feats]) if extra_feats else np.zeros((0, m['fp'].shape[1]), np.uint8),
               atoms=np.concatenate([g.atoms for g in graphs]).astype(np.float16) if graphs else np.zeros((0, V.ATOM_DIM), np.float16),
               edges=np.concatenate([g.edges for g in graphs], 1).astype(np.int32) if graphs else np.zeros((2, 0), np.int32),
               bonds=np.concatenate([g.bonds for g in graphs]).astype(np.float16) if graphs else np.zeros((0, V.BOND_DIM), np.float16),
               atom_cnt=np.array([len(g.atoms) for g in graphs], np.int64),
               edge_cnt=np.array([g.edges.shape[1] for g in graphs], np.int64))
    rep = dict(train_positives=len(pick), train_bank=len(train_bank),
               train_bank_median=float(np.median([len(v) for v in train_bank.values()])) if train_bank else 0,
               v3_queries=len(v3q), v3_pools=len(v3_pools),
               v3_median=float(np.median([len(v) for v in v3_pools.values()])) if v3_pools else 0,
               extra_molecules=len(extra_keys), seconds=round(time.time() - t0))
    torch.save(dict(mols=ext, train_bank=train_bank, v3_pools=v3_pools, contract=d['contract'], report=rep),
               a.out, pickle_protocol=4)
    print(rep, flush=True)


if __name__ == '__main__':
    main()
