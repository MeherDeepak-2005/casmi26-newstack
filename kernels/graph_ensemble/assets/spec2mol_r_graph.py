"""Stereo-free atom/bond graphs and disconnected batching, without PyG/DGL.

Versioned independently from binary/descriptor features. No 3D coordinates,
SMILES tokenization or generation; RDKit atom order is not a model feature.
"""
from dataclasses import dataclass

import numpy as np
import torch

GRAPH_FEATURE_CONTRACT = 'atom27-bond7-no-stereo-v1'
ATOM_DIM = 27
BOND_DIM = 7
ELEMENTS = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)


@dataclass(frozen=True)
class MoleculeGraph:
    atoms: np.ndarray
    edges: np.ndarray  # [2, directed bonds]; both directions explicitly stored
    bonds: np.ndarray


def molecule_graph(smiles):
    """Return graph or None; invalid/empty SMILES are never a zero-node graph."""
    from rdkit import Chem
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        hybridizations = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3)
        atoms = []
        for a in mol.GetAtoms():
            element = a.GetAtomicNum()
            el = [float(element == z) for z in ELEMENTS] + [float(element not in ELEMENTS)]
            degree = min(a.GetDegree(), 6)
            deg = [float(degree == d) for d in range(7)]
            hybrid = a.GetHybridization()
            hyb = [float(hybrid == h) for h in hybridizations] + [float(hybrid not in hybridizations)]
            atoms.append(el + deg + [a.GetFormalCharge()/4., a.GetTotalNumHs()/4.,
                                     float(a.GetIsAromatic()), float(a.IsInRing())] + hyb)
        bond_types = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
        edges, bonds = [], []
        for b in mol.GetBonds():
            kind = b.GetBondType()
            f = [float(kind == t) for t in bond_types] + [float(kind not in bond_types),
                                                       float(b.GetIsConjugated()), float(b.IsInRing())]
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            edges.extend([(i, j), (j, i)]); bonds.extend([f, f])
        return MoleculeGraph(np.asarray(atoms, np.float32),
                             np.asarray(edges, np.int64).reshape(-1, 2).T.copy(),
                             np.asarray(bonds, np.float32).reshape(-1, BOND_DIM))
    except Exception:
        return None


@dataclass(frozen=True)
class GraphBatch:
    atoms: torch.Tensor
    edges: torch.Tensor
    bonds: torch.Tensor
    graph_index: torch.Tensor  # [atoms], graph owner
    sizes: torch.Tensor       # [graphs], atom count
    num_graphs: int

    def to(self, device):
        return GraphBatch(self.atoms.to(device), self.edges.to(device), self.bonds.to(device),
                          self.graph_index.to(device), self.sizes.to(device), self.num_graphs)


def batch_graphs(graphs, device='cpu'):
    """Pack in caller order, offsetting bonds; a duplicate molecule stays a separate graph."""
    if not graphs or any(g is None for g in graphs):
        raise ValueError('Pass a nonempty list of successfully featurized graphs')
    atoms, edges, bonds, owners, sizes = [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        n = len(g.atoms)
        if (g.atoms.shape != (n, ATOM_DIM) or n == 0 or g.edges.ndim != 2
                or g.edges.shape[0] != 2 or g.bonds.shape != (g.edges.shape[1], BOND_DIM)):
            raise ValueError('Invalid graph feature shapes')
        if not np.isfinite(g.atoms).all() or not np.isfinite(g.bonds).all():
            raise ValueError('Non-finite graph features')
        if not np.issubdtype(g.edges.dtype, np.integer):
            raise ValueError('Bond indices must be integers')
        if g.edges.size and (g.edges.min() < 0 or g.edges.max() >= n):
            raise ValueError('Bond index outside graph')
        atoms.append(g.atoms); edges.append(g.edges + offset); bonds.append(g.bonds)
        owners.append(np.full(n, i, np.int64)); sizes.append(n); offset += n
    return GraphBatch(torch.as_tensor(np.concatenate(atoms), device=device),
                      torch.as_tensor(np.concatenate(edges, axis=1), dtype=torch.long, device=device),
                      torch.as_tensor(np.concatenate(bonds), device=device),
                      torch.as_tensor(np.concatenate(owners), dtype=torch.long, device=device),
                      torch.as_tensor(sizes, dtype=torch.long, device=device), len(graphs))
