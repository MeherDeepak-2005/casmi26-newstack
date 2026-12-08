"""Model-free chemistry helpers: identity, peak prep, modified cosine, combinatorial fragment ions."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

PROTON = 1.007276466621
H = 1.00782503207
WATER = 18.01056468403
ION_OFFSETS = {
    '[M+H]+': PROTON, '[M+NH4]+': 17.02654910112 + PROTON, '[M-H2O+H]+': PROTON - WATER,
    '[M-2H2O+H]+': PROTON - 2 * WATER, '[M+Na]+': 22.9892207021, '[M+K]+': 38.9631579065,
    '[M-H]-': -PROTON, '[M-H2O-H]-': -WATER - PROTON, '[M+CH2O2-H]-': 46.0054793036 - PROTON,
    '[M+Cl]-': 34.9694012619,
}
MONO = {'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'P': 30.97376163,
        'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'Si': 27.9769265325,
        'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668}
_TE = None


def identity(smiles):
    """Tautomer-canonical, stereo-free InChIKey first block (same recipe as analysis/compare_retrieval)."""
    global _TE
    if _TE is None:
        _TE = rdMolStandardize.TautomerEnumerator()
        _TE.SetMaxTautomers(16); _TE.SetMaxTransforms(32); _TE.SetReassignStereo(False)
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14]
    except Exception:
        return None


def prep_peaks(mz, it, neutral_mass, top=50):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    keep = (mz > 50) & (mz < neutral_mass + 2.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > top:
        sel = np.sort(np.argsort(-it)[:top])
        mz, it = mz[sel], it[sel]
    if len(it):
        it = it / it.max()
    return mz, it


def mod_cos(qmz, qit, pmz, pit, shift, tol=0.01):
    """Modified cosine with greedy one-to-one peak assignment (sqrt intensities)."""
    if not len(qmz) or not len(pmz):
        return 0.0
    a = np.sqrt(qit); b = np.sqrt(pit)
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    d0 = np.abs(qmz[:, None] - pmz[None, :]) < tol
    d1 = np.abs(qmz[:, None] - (pmz[None, :] + shift)) < tol
    qi, pj = np.nonzero(d0 | d1)
    if not len(qi):
        return 0.0
    sc = a[qi] * b[pj]
    used_q, used_p, tot = set(), set(), 0.0
    for t in np.argsort(-sc):
        i, j = qi[t], pj[t]
        if i in used_q or j in used_p:
            continue
        used_q.add(i); used_p.add(j); tot += sc[t]
    return float(tot)


class Ions:
    def __init__(self, frags):                      # frags: list of (neutral mass, n_breaks)
        ks = np.array([-2, -1, 0, 1, 2])
        kw = np.array([0.5, 0.8, 1.0, 0.8, 0.5])
        m = np.array([f[0] for f in frags]); br = np.array([f[1] for f in frags])
        bw = 0.5 ** np.maximum(br - 1, 0)
        self.by_mode = {}
        for mode, off in ((0, PROTON), (1, -PROTON)):
            ion = (m[:, None] + off + ks[None, :] * H).ravel()
            w = (bw[:, None] * kw[None, :]).ravel()
            o = np.argsort(ion)
            self.by_mode[mode] = (ion[o], w[o])

    def best_weight(self, qmz, mode, ppm=10, floor=0.004):
        ion, w = self.by_mode[mode]
        tol = np.maximum(qmz * ppm / 1e6, floor)
        lo = np.searchsorted(ion, qmz - tol, 'left'); hi = np.searchsorted(ion, qmz + tol, 'right')
        out = np.zeros(len(qmz))
        for t in range(len(qmz)):
            if hi[t] > lo[t]:
                out[t] = w[lo[t]:hi[t]].max()
        return out


@lru_cache(maxsize=50000)
def fragment_ions(smiles, max3=30):
    """Connected heavy-atom fragments after breaking 1, 2 (and 3 for small molecules) bonds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    am = []
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s not in MONO:
            return None
        am.append(MONO[s] + a.GetTotalNumHs() * H)
    am = np.array(am)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = len(bonds)
    seen = {(1 << n) - 1: 0}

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
        groups = {}
        for x in range(n):
            r = find(x)
            groups[r] = groups.get(r, 0) | (1 << x)
        return groups.values()

    sizes = (1, 2, 3) if nb <= max3 else (1, 2)
    for k in sizes:
        for sub in combinations(range(nb), k):
            for mask in comps(set(sub)):
                if mask not in seen:
                    seen[mask] = k
    frags = []
    for mask, k in seen.items():
        idx = [i for i in range(n) if mask >> i & 1]
        frags.append((float(am[idx].sum()), k))
    return Ions(frags)


class LearnedIons:
    """Fragment ions weighted by the learned P(observed) (newstack/fragml.py); same interface as Ions."""

    def __init__(self, masses, p):
        self.by_mode = {}
        for mode, off in ((0, PROTON), (1, -PROTON)):
            ion = masses + off
            o = np.argsort(ion)
            self.by_mode[mode] = (ion[o], p[o])

    def best_weight(self, qmz, mode, ppm=10, floor=0.004):
        return Ions.best_weight(self, qmz, mode, ppm, floor)

    def missing(self, qmz, mode, lo=50.0, hi=None, top=15, ppm=10, floor=0.004):
        """Sum of P over the most confident predicted ions in range that no query peak explains."""
        ion, p = self.by_mode[mode]
        ok = (ion > lo) & (ion < (hi if hi else ion.max() + 1))
        ion, p = ion[ok], p[ok]
        if not len(ion):
            return 0.0
        sel = np.argsort(-p)[:top]
        q = np.sort(qmz)
        tol = np.maximum(ion[sel] * ppm / 1e6, floor)
        a = np.searchsorted(q, ion[sel] - tol); b = np.searchsorted(q, ion[sel] + tol)
        return float(p[sel][b <= a].sum())


_FRAGML = None


@lru_cache(maxsize=50000)
def learned_ions(smiles):
    global _FRAGML
    import os, pickle
    if _FRAGML is None:
        _FRAGML = pickle.load(open(os.environ['NS_FRAGML'], 'rb'))
    import fragml
    t = fragml.fragment_table(smiles)
    if t is None:
        return None
    m, X = t
    return LearnedIons(m, _FRAGML.predict_proba(X)[:, 1])
