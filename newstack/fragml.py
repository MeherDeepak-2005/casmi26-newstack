#!/usr/bin/env python3
"""Learned fragmentation on timsTOF spectra: P(fragment ion observed | bond/fragment chemistry).

Chemistry is kept explicit: every candidate fragment comes from breaking real bonds of the molecule, carries its
exact mass and hydrogen shift, and is described by what was broken (bond order, ring, aromatic, heteroatom
neighbours) and what the fragment contains. No molecule-level embedding.

  python newstack/fragml.py build   [--n 15000]   # training table from train.parquet (timsTOF [M+H]+)
  python newstack/fragml.py train                  # gradient boosting -> newstack/out/fragml.pkl
Panel identities (np250, vis400) are excluded from training.
"""
import argparse
import multiprocessing as mp
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
from chem import H, MONO, PROTON  # noqa: E402

KS = (-2, -1, 0, 1, 2)
FEATS = ['breaks', 'k', 'absk', 'frac_heavy', 'frac_mass', 'nN', 'nO', 'nS', 'n_arom_atoms', 'n_ring_atoms',
         'b_single', 'b_double', 'b_arom', 'b_ring', 'b_hetero', 'b_carbonyl', 'b_benzylic', 'b_ester_like',
         'heavy', 'mass']


def fragment_table(smiles, max3=28, max_atoms=60):
    """(neutral masses, feature matrix) per fragment ION (fragment x hydrogen shift)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() > max_atoms:
        return None
    n = mol.GetNumAtoms()
    am, sym = [], []
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s not in MONO:
            return None
        am.append(MONO[s] + a.GetTotalNumHs() * H); sym.append(s)
    am = np.array(am); total = am.sum()
    arom = np.array([a.GetIsAromatic() for a in mol.GetAtoms()]); ring = np.array([a.IsInRing() for a in mol.GetAtoms()])
    carbonyl_c = set()
    for b in mol.GetBonds():
        if b.GetBondTypeAsDouble() == 2 and {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {'C', 'O'}:
            carbonyl_c.add(b.GetBeginAtomIdx() if b.GetBeginAtom().GetSymbol() == 'C' else b.GetEndAtomIdx())
    bonds, bfeat = [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); bonds.append((u, v))
        hetero = sym[u] != 'C' or sym[v] != 'C'
        bfeat.append((b.GetBondTypeAsDouble() == 1, b.GetBondTypeAsDouble() == 2, b.GetIsAromatic(), b.IsInRing(), hetero,
                      u in carbonyl_c or v in carbonyl_c, (arom[u] ^ arom[v]) and not b.IsInRing(),
                      hetero and (u in carbonyl_c or v in carbonyl_c)))
    bfeat = np.array(bfeat, float) if bfeat else np.zeros((0, 8))
    nb = len(bonds)
    seen = {}

    def comps(removed):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for bi, (u, v) in enumerate(bonds):
            if bi not in removed:
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
        g = {}
        for x in range(n):
            r = find(x); g[r] = g.get(r, 0) | (1 << x)
        return g.values()

    seen[(1 << n) - 1] = (0, ())
    for k in ((1, 2, 3) if nb <= max3 else (1, 2)):
        for sub in combinations(range(nb), k):
            for mask in comps(set(sub)):
                if mask not in seen:
                    seen[mask] = (k, sub)
    masses, rows = [], []
    for mask, (k, sub) in seen.items():
        idx = [i for i in range(n) if mask >> i & 1]
        m = float(am[idx].sum())
        bf = bfeat[list(sub)].sum(0) if sub else np.zeros(8)
        base = [k, 0, 0, len(idx) / n, m / total, sum(sym[i] == 'N' for i in idx), sum(sym[i] == 'O' for i in idx),
                sum(sym[i] == 'S' for i in idx), int(arom[idx].sum()), int(ring[idx].sum()), *bf, len(idx), m]
        for kk in KS:
            r = list(base); r[1] = kk; r[2] = abs(kk)
            masses.append(m + kk * H); rows.append(r)
    return np.array(masses), np.array(rows, np.float32)


def _label(job):
    smi, mz, it, prec = job
    t = fragment_table(smi)
    if t is None:
        return None
    m, X = t
    keep = (mz > 50) & (mz < prec - 0.5) & (it >= 0.01)
    mz = np.sort(mz[keep])
    ion = m + PROTON
    tol = np.maximum(ion * 10e-6, 0.004)
    lo = np.searchsorted(mz, ion - tol); hi = np.searchsorted(mz, ion + tol)
    y = (hi > lo).astype(np.int8)
    rng = np.random.default_rng(len(smi))
    neg = np.where(y == 0)[0]
    if len(neg) > 300:
        neg = rng.choice(neg, 300, replace=False)
    sel = np.concatenate([np.where(y == 1)[0], neg])
    w = np.ones(len(sel), np.float32)
    w[len(sel) - len(neg):] = max(1.0, (y == 0).sum() / max(len(neg), 1))
    return X[sel], y[sel], w


def build(n):
    import pyarrow.dataset as pds
    import pandas as pd
    excl = set()
    for p in ('np250', 'vis400'):
        excl |= set(pd.read_parquet(ROOT / f'analysis/proxy/out/{p}/mask_ik14.parquet').inchikey14)
        excl |= set(pd.read_parquet(ROOT / f'analysis/proxy/out/{p}/truth.parquet').inchikey14)
    t = pds.dataset(ROOT / 'data/train.parquet').to_table(
        columns=['inchikey14', 'normalized_smiles', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'],
        filter=(pds.field('adduct') == '[M+H]+') & (pds.field('instrument_type') == 'timsTOF')).to_pandas()
    t = t[~t.inchikey14.isin(excl)]
    t = t.sample(frac=1, random_state=0).drop_duplicates('inchikey14').head(n)
    print(f'{len(t)} training molecules (timsTOF [M+H]+, panels excluded)', flush=True)
    jobs = [(s, np.asarray(a, float), np.asarray(b, float), p) for s, a, b, p in
            zip(t.normalized_smiles, t.ms2_mzs, t.ms2_normalized_intensities, t.precursor_mz)]
    Xs, ys, ws = [], [], []
    with mp.get_context('fork').Pool(6) as pool:
        for i, r in enumerate(pool.imap_unordered(_label, jobs, chunksize=20), 1):
            if r is not None:
                Xs.append(r[0]); ys.append(r[1]); ws.append(r[2])
            if i % 2000 == 0:
                print(f'  {i}/{len(jobs)}', flush=True)
    np.savez(ROOT / 'newstack/out/fragml_train.npz', X=np.concatenate(Xs), y=np.concatenate(ys), w=np.concatenate(ws))
    print('rows', sum(len(y) for y in ys), 'positive rate', np.concatenate(ys).mean())


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    d = np.load(ROOT / 'newstack/out/fragml_train.npz')
    X, y, w = d['X'], d['y'], d['w']
    idx = np.random.default_rng(0).permutation(len(y)); cut = int(0.9 * len(y))
    tr, te = idx[:cut], idx[cut:]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0)
    clf.fit(X[tr], y[tr], sample_weight=w[tr])
    p = clf.predict_proba(X[te])[:, 1]
    print('held-out AUC', roc_auc_score(y[te], p, sample_weight=w[te]))
    pickle.dump(clf, open(ROOT / 'newstack/out/fragml.pkl', 'wb'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--n', type=int, default=15000)
    a = ap.parse_args()
    build(a.n) if a.cmd == 'build' else train()
