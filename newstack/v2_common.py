"""Phase 4 shared contract: frozen 3,176-bit fingerprint mask, v2 molecule graphs, spectrum packing, NP-likeness."""
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FP_KEEP_PATH = HERE / 'frozen' / 'fp_keep_idx.npy'
FP_KEEP_SHA256 = '3cf475d09d52e78f10610fb6f15dff74dda302811c7159d0a55744f6cbf3774e'
NB_FULL = 3239
NB = 3176
MAXP = 64
ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
           '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
UNKNOWN_ADDUCT = 0          # adduct id 0 is the learnable UNKNOWN_ADDUCT token; real adducts are 1..10
NADD = len(ADDUCTS) + 1
ADDUCT_WEIGHT = {'[M-H]-': 1.75, '[M+CH2O2-H]-': 1.75}
SPIKEIN_RUN_POLARITY = {'plant_natural_products_spikein_extracted': 'positive', 'reframe_spikein_lib': 'positive'}
GRAPH_CONTRACT = 'atom34-bond9-ring-v2'
ATOM_DIM = 34
BOND_DIM = 9
ELEMENTS = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)


def load_fp_keep(path=FP_KEEP_PATH):
    """The single immutable fingerprint mask used by training, V2/V3 eval and inference."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FP_KEEP_SHA256:
        raise ValueError(f'fp_keep_idx.npy changed: sha256 {digest} != frozen {FP_KEEP_SHA256}')
    keep = np.load(path)
    if keep.shape != (NB,) or keep.max() >= NB_FULL or len(np.unique(keep)) != NB:
        raise ValueError('fp_keep_idx.npy has the wrong shape')
    return keep.astype(np.int64)


def fp_full(mol):
    """3,239 bits: Morgan r2 2048 + Morgan r3 1024 + MACCS 167 on a stereo-free mol (same as data_audit.fp_one)."""
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    g = fp_full.__dict__
    if 'g2' not in g:
        g['g2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        g['g3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    b = np.zeros(167, np.uint8)
    for i in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
        b[i] = 1
    return np.concatenate([g['g2'].GetFingerprintAsNumPy(mol).astype(np.uint8),
                           g['g3'].GetFingerprintAsNumPy(mol).astype(np.uint8), b])


@dataclass(frozen=True)
class Graph:
    atoms: np.ndarray   # [n, ATOM_DIM] float32
    edges: np.ndarray   # [2, directed bonds] int64
    bonds: np.ndarray   # [directed bonds, BOND_DIM] float32


def mol_graph(mol):
    """Stereo-free graph with ring-size, aromaticity and bond-order features. Returns None on failure."""
    from rdkit import Chem
    try:
        n = mol.GetNumAtoms()
        if n == 0:
            return None
        ri = mol.GetRingInfo()
        hyb_types = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3)
        atoms = []
        for a in mol.GetAtoms():
            z = a.GetAtomicNum()
            el = [float(z == e) for e in ELEMENTS] + [float(z not in ELEMENTS)]
            deg = [float(min(a.GetDegree(), 6) == d) for d in range(7)]
            h = a.GetHybridization()
            hyb = [float(h == t) for t in hyb_types] + [float(h not in hyb_types)]
            idx = a.GetIdx()
            rings = [float(ri.IsAtomInRingOfSize(idx, s)) for s in (3, 4, 5, 6, 7)]
            rings.append(float(a.IsInRing() and not any(rings)))
            atoms.append(el + deg + [a.GetFormalCharge() / 4., a.GetTotalNumHs() / 4., float(a.GetIsAromatic()),
                                     float(a.IsInRing())] + hyb + rings + [min(ri.NumAtomRings(idx), 4) / 4.])
        bt = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
        edges, bonds = [], []
        for b in mol.GetBonds():
            k = b.GetBondType()
            bi = b.GetIdx()
            f = [float(k == t) for t in bt] + [float(k not in bt), float(b.GetIsConjugated()), float(b.IsInRing()),
                                               float(ri.IsBondInRingOfSize(bi, 5)), float(ri.IsBondInRingOfSize(bi, 6))]
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            edges += [(i, j), (j, i)]
            bonds += [f, f]
        at = np.asarray(atoms, np.float32)
        assert at.shape[1] == ATOM_DIM, at.shape
        return Graph(at, np.asarray(edges, np.int64).reshape(-1, 2).T.copy(),
                     np.asarray(bonds, np.float32).reshape(-1, BOND_DIM))
    except Exception:
        return None


_NP_MODEL = None


def np_score(mol):
    """RDKit Ertl NP-likeness score (Contrib NP_Score)."""
    global _NP_MODEL
    from rdkit.Contrib.NP_Score import npscorer
    if _NP_MODEL is None:
        _NP_MODEL = npscorer.readNPModel()
    return float(npscorer.scoreMol(mol, _NP_MODEL))


def featurize(smiles, keep):
    """(graph, packed 3,176-bit fp, formula, exact mass, np_score) or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        g = mol_graph(mol)
        if g is None:
            return None
        fp = fp_full(mol)[keep]
        try:
            nps = np_score(mol)
        except Exception:
            nps = float('nan')
        return g, np.packbits(fp), rdMolDescriptors.CalcMolFormula(mol), float(Descriptors.ExactMolWt(mol)), nps
    except Exception:
        return None


def parse_list(x):
    import ast
    import json
    if x is None:
        return np.zeros(0)
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except Exception:
            try:
                x = ast.literal_eval(x)
            except Exception:
                x = x.replace(',', ' ').split()
    try:
        return np.asarray(x, dtype=np.float64).reshape(-1)
    except Exception:
        return np.zeros(0)


def pack_peaks(mzs, ints, precursor, maxp=MAXP):
    """Top-`maxp` peaks by intensity, m/z-sorted, relative intensity; None if fewer than 3 peaks."""
    mz, it = parse_list(mzs), parse_list(ints)
    if len(mz) != len(it) or precursor is None or not math.isfinite(float(precursor)):
        return None
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= float(precursor) + 1.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return None
    ix = np.argsort(-it, kind='stable')[:maxp]
    ix = ix[np.argsort(mz[ix], kind='stable')]
    out = np.zeros((maxp, 2), np.float32)
    out[:len(ix), 0] = mz[ix]
    out[:len(ix), 1] = it[ix] / it[ix].max()
    return out, len(ix)


def ce_value(ce):
    a = parse_list(ce)
    a = a[np.isfinite(a)] if len(a) else a
    return float(a.mean()) if len(a) else float('nan')


def instrument_code(inst):
    s = str(inst or '').lower()
    return 1 if 'timstof' in s else 2 if ('orbitrap' in s or 'ft' in s) else 3 if 'qtof' in s or 'tof' in s else 0
