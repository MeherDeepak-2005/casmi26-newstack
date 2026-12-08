"""Bounded graph molecule tower, retaining the captain's spectrum tower unchanged."""
import inspect

import torch
from torch import nn
from torch.nn import functional as F

from spec2mol_r_graph import ATOM_DIM, BOND_DIM, GraphBatch
from spec2mol_r_model import SpecMol


class BondMessageBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.message = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2*width, 2*width), nn.SiLU(), nn.Linear(2*width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_h, edges):
        src, dst = edges
        normalized = self.norm(h)
        messages = self.message(torch.cat([normalized[src], edge_h], -1))
        aggregate = h.new_zeros(h.shape).index_add(0, dst, messages)
        degree = h.new_zeros(len(h)).index_add(0, dst, h.new_ones(len(dst)))
        aggregate = aggregate / degree.clamp_min(1).sqrt()[:, None]
        return h + self.drop(self.update(torch.cat([normalized, aggregate], -1)))


class GraphMoleculeTower(nn.Module):
    def __init__(self, width=128, depth=3, emb=256, ndesc=24, dropout=.15):
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError('Graph width/depth must be positive')
        self.ndesc = ndesc
        self.atom = nn.Linear(ATOM_DIM, width)
        self.bond = nn.Linear(BOND_DIM, width)
        self.layers = nn.ModuleList([BondMessageBlock(width, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(3*width + ndesc, 2*width), nn.SiLU(),
                                     nn.Dropout(dropout), nn.Linear(2*width, emb))

    def forward(self, graph, desc):
        if not isinstance(graph, GraphBatch):
            raise TypeError('Graph tower requires GraphBatch, not a fingerprint tensor')
        if desc.shape != (graph.num_graphs, self.ndesc):
            raise ValueError('Descriptor shape must match graph order and count')
        h, e = self.atom(graph.atoms), self.bond(graph.bonds)
        for layer in self.layers:
            h = layer(h, e, graph.edges)
        h = self.norm(h)
        index = graph.graph_index
        sums = h.new_zeros((graph.num_graphs, h.shape[-1])).index_add(0, index, h)
        counts = graph.sizes.to(h.dtype).clamp_min(1)[:, None]
        maxima = h.new_full(sums.shape, -torch.inf).scatter_reduce(
            0, index[:, None].expand_as(h), h, reduce='amax', include_self=True)
        pooled = torch.cat([sums/counts, sums/counts.sqrt(), maxima, desc.to(h.dtype)], -1)
        return F.normalize(self.readout(pooled), dim=-1)


class GraphSpecMol(SpecMol):
    """Same spectrum tower/heads, graph+descriptor molecule tower instead of bit MLP.

Fingerprints still supervise the unchanged spectrum head and contribute the
same bit-agreement ranking term; they are not graph-tower inputs.
"""
    def __init__(self, graph_width=128, graph_depth=3, graph_dropout=.15, **spectrum_cfg):
        cfg = {name: p.default for name, p in inspect.signature(SpecMol).parameters.items()}
        cfg.update(spectrum_cfg)
        super().__init__(**cfg)
        self.cfg = dict(cfg, graph_width=graph_width, graph_depth=graph_depth, graph_dropout=graph_dropout)
        self.mol = GraphMoleculeTower(graph_width, graph_depth, cfg['emb'], cfg['ndesc'], graph_dropout)

    def encode_molecules(self, graph, desc=None):
        if desc is None:
            raise ValueError('Graph model requires the real descriptor channel')
        return self.mol(graph, desc)


class HybridMoleculeTower(nn.Module):
    """Fuses 7-hop GNN topology + noisy-student regularized 3,239-bit FP + 24 descriptors."""

    def __init__(
        self,
        width=192,
        depth=7,
        emb=256,
        nb=3239,
        ndesc=24,
        dropout=0.15,
        fp_drop_p=0.40,
        full_fp_zero_p=0.20,
    ):
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError('Graph width/depth must be positive')
        self.nb = nb
        self.ndesc = ndesc
        self.fp_drop_p = float(fp_drop_p)
        self.full_fp_zero_p = float(full_fp_zero_p)
        self.atom = nn.Linear(ATOM_DIM, width)
        self.bond = nn.Linear(BOND_DIM, width)
        self.layers = nn.ModuleList([BondMessageBlock(width, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.g_proj = nn.Sequential(nn.Linear(3 * width + ndesc, 2 * width), nn.SiLU(), nn.Dropout(dropout))
        self.fp_proj = nn.Sequential(nn.Linear(nb + ndesc, 2 * width), nn.SiLU(), nn.Dropout(dropout))
        self.readout = nn.Sequential(
            nn.Linear(4 * width + ndesc, 2 * width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, emb),
        )

    def _regularize_fp(self, fp):
        fp = fp.float()
        if not self.training:
            return fp
        if self.full_fp_zero_p > 0.0:
            keep = (torch.rand((fp.shape[0], 1), device=fp.device) >= self.full_fp_zero_p).to(fp.dtype)
            fp = fp * (keep / max(1e-6, 1.0 - self.full_fp_zero_p))
        if self.fp_drop_p > 0.0:
            fp = F.dropout(fp, p=self.fp_drop_p, training=True)
        return fp

    def forward(self, graph, fp, desc):
        if not isinstance(graph, GraphBatch):
            raise TypeError('Hybrid tower requires GraphBatch')
        if fp.shape != (graph.num_graphs, self.nb):
            raise ValueError('Fingerprint shape must match graph count and nb')
        if desc.shape != (graph.num_graphs, self.ndesc):
            raise ValueError('Descriptor shape must match graph count and ndesc')
        h, e = self.atom(graph.atoms), self.bond(graph.bonds)
        for layer in self.layers:
            h = layer(h, e, graph.edges)
        h = self.norm(h)
        index = graph.graph_index
        sums = h.new_zeros((graph.num_graphs, h.shape[-1])).index_add(0, index, h)
        counts = graph.sizes.to(h.dtype).clamp_min(1)[:, None]
        maxima = h.new_full(sums.shape, -torch.inf).scatter_reduce(
            0, index[:, None].expand_as(h), h, reduce='amax', include_self=True
        )
        desc_t = desc.to(h.dtype)
        g_in = torch.cat([sums / counts, sums / counts.sqrt(), maxima, desc_t], -1)
        g_feat = self.g_proj(g_in)
        fp_reg = self._regularize_fp(fp).to(h.dtype)
        fp_feat = self.fp_proj(torch.cat([fp_reg, desc_t], -1))
        fused = torch.cat([g_feat, fp_feat, desc_t], -1)
        return F.normalize(self.readout(fused), dim=-1)


class HybridGraphSpecMol(SpecMol):
    """SpecMol spectrum tower paired with HybridMoleculeTower (GNN + noisy-student FP)."""

    def __init__(
        self,
        graph_width=192,
        graph_depth=7,
        graph_dropout=0.15,
        fp_drop_p=0.40,
        full_fp_zero_p=0.20,
        **spectrum_cfg,
    ):
        cfg = {name: p.default for name, p in inspect.signature(SpecMol).parameters.items()}
        cfg.update(spectrum_cfg)
        super().__init__(**cfg)
        self.cfg = dict(
            cfg,
            graph_width=graph_width,
            graph_depth=graph_depth,
            graph_dropout=graph_dropout,
            fp_drop_p=fp_drop_p,
            full_fp_zero_p=full_fp_zero_p,
        )
        self.mol = HybridMoleculeTower(
            width=graph_width,
            depth=graph_depth,
            emb=cfg['emb'],
            nb=cfg['nb'],
            ndesc=cfg['ndesc'],
            dropout=graph_dropout,
            fp_drop_p=fp_drop_p,
            full_fp_zero_p=full_fp_zero_p,
        )

    def encode_molecules(self, graph, fp=None, desc=None):
        if fp is None or desc is None:
            raise ValueError('Hybrid model requires both fp and desc channels')
        return self.mol(graph, fp, desc)
