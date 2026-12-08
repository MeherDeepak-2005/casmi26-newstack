"""Graph-specific score/loss adapters and strict checkpoints; no training launcher."""
from pathlib import Path

import numpy as np
import torch

import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_graph import GRAPH_FEATURE_CONTRACT, molecule_graph, batch_graphs
from spec2mol_r_graph_model import GraphSpecMol, HybridGraphSpecMol
from spec2mol_r_inference import TEMPERATURE, FP_WEIGHT
from spec2mol_r_training import training_loss

GRAPH_CONTRACT = 'captain-graph-mpnn-3239-24-12-v1'
HYBRID_CONTRACT = 'captain-hybrid-mpnn-fp-3239-24-12-v1'
SCORING = dict(temperature=TEMPERATURE, fp_weight=FP_WEIGHT, pooling='mean')


def graph_checkpoint(net):
    """Inference export payload (not resumable optimizer/scaler state)."""
    if not isinstance(net, GraphSpecMol):
        raise TypeError('Expected graph model')
    return dict(contract=GRAPH_CONTRACT, graph_features=GRAPH_FEATURE_CONTRACT,
                cfg=dict(net.cfg), scoring=dict(SCORING),
                model={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})


def hybrid_checkpoint(net):
    """Inference export payload for HybridGraphSpecMol."""
    if not isinstance(net, HybridGraphSpecMol):
        raise TypeError('Expected hybrid model')
    return dict(contract=HYBRID_CONTRACT, graph_features=GRAPH_FEATURE_CONTRACT,
                cfg=dict(net.cfg), scoring=dict(SCORING),
                model={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})


def load_graph_model(path, device='cpu'):
    ck = torch.load(Path(path), map_location='cpu', weights_only=True)
    if ck.get('contract') != GRAPH_CONTRACT or ck.get('graph_features') != GRAPH_FEATURE_CONTRACT:
        raise ValueError('Not a compatible graph checkpoint; bit-MLP/v2 checkpoints require their original loader')
    cfg = ck['cfg']
    if (cfg.get('nb'), cfg.get('ndesc'), cfg.get('nmeta')) != (FEAT.NB, FEAT.NDESC, SPEC.NMETA):
        raise ValueError('Graph checkpoint input dimensions mismatch')
    if ck.get('scoring') != SCORING:
        raise ValueError('Graph checkpoint scoring mismatch')
    net = GraphSpecMol(**cfg)
    net.load_state_dict(ck['model'], strict=True)
    return net.to(device).eval()


def load_hybrid_model(path, device='cpu'):
    ck = torch.load(Path(path), map_location='cpu', weights_only=True)
    if ck.get('contract') != HYBRID_CONTRACT or ck.get('graph_features') != GRAPH_FEATURE_CONTRACT:
        raise ValueError('Not a compatible hybrid checkpoint')
    cfg = ck['cfg']
    if (cfg.get('nb'), cfg.get('ndesc'), cfg.get('nmeta')) != (FEAT.NB, FEAT.NDESC, SPEC.NMETA):
        raise ValueError('Hybrid checkpoint input dimensions mismatch')
    if ck.get('scoring') != SCORING:
        raise ValueError('Hybrid checkpoint scoring mismatch')
    net = HybridGraphSpecMol(**cfg)
    net.load_state_dict(ck['model'], strict=True)
    return net.to(device).eval()


def hybrid_candidate_scores(net, graph, fp, desc, z, logits):
    """Mean-pooled query vs hybrid candidates; same bit-agreement term as comparison."""
    if fp.shape != (graph.num_graphs, net.nb):
        raise ValueError('Fingerprint rows must match graph order/count')
    return net.encode_molecules(graph, fp, desc) @ z / TEMPERATURE + FP_WEIGHT * (fp @ logits) / net.nb


def hybrid_training_loss(net, spectra, positive_graphs, negative_graphs, fp, desc,
                         negative_fp, negative_desc, duplicate_mask, pos_weight):
    """Hybrid GNN+FP version of the four-term training objective."""
    b, k, _ = negative_fp.shape
    if positive_graphs.num_graphs != b or negative_graphs.num_graphs != b * k:
        raise ValueError('Graph batch counts do not match [B,K] negatives')
    if fp.shape != (b, net.nb) or negative_desc.shape != (b, k, net.ndesc):
        raise ValueError('Fingerprint/descriptor training shapes mismatch')
    z, p, dp = net.encode_spectra(*spectra, return_desc=True)
    m = net.encode_molecules(positive_graphs, fp, desc)
    nm = net.encode_molecules(
        negative_graphs,
        negative_fp.reshape(b * k, net.nb),
        negative_desc.reshape(b * k, net.ndesc),
    ).reshape(b, k, -1)
    with torch.autocast(device_type=z.device.type, enabled=False):
        return training_loss(z, p, dp, m, nm, fp, desc, negative_fp, duplicate_mask, pos_weight)


def graph_candidate_scores(net, graph, fp, desc, z, logits):
    """Mean-pooled query vs graph candidates; same bit-agreement term as comparison."""
    if fp.shape != (graph.num_graphs, net.nb):
        raise ValueError('Fingerprint rows must match graph order/count')
    return net.encode_molecules(graph, desc) @ z / TEMPERATURE + FP_WEIGHT * (fp @ logits) / net.nb


def graph_training_loss(net, spectra, positive_graphs, negative_graphs, fp, desc,
                        negative_fp, negative_desc, duplicate_mask, pos_weight):
    """Drop-in graph embedding side of the captain's existing four-term objective.

Positive graphs follow batch rows. Negative graphs are flattened query-major
[B,K], in exactly negative_fp/negative_desc order. Candidate generation, molecule
holdout, sampling, early stopping and time limits stay the trainer's responsibility.
This adapter starts no training run and changes no original trainer defaults.
Call within the trainer's autocast context if AMP is wanted.
"""
    b, k, _ = negative_fp.shape
    if positive_graphs.num_graphs != b or negative_graphs.num_graphs != b*k:
        raise ValueError('Graph batch counts do not match [B,K] negatives')
    if fp.shape != (b, net.nb) or negative_desc.shape != (b, k, net.ndesc):
        raise ValueError('Fingerprint/descriptor training shapes mismatch')
    z, p, dp = net.encode_spectra(*spectra, return_desc=True)
    m = net.encode_molecules(positive_graphs, desc)
    nm = net.encode_molecules(negative_graphs, negative_desc.reshape(b*k, net.ndesc)).reshape(b, k, -1)
    # Preserve the captain loss's fp32 BCE/descriptor/combined-score arithmetic
    # even when the caller wraps the encoding adapter in fp16 autocast.
    with torch.autocast(device_type=z.device.type, enabled=False):
        return training_loss(z, p, dp, m, nm, fp, desc, negative_fp, duplicate_mask, pos_weight)


@torch.inference_mode()
def _score_mol_candidates(net, spectra, smiles, batch_size, expected_cls, scorer_fn):
    if not isinstance(net, expected_cls) or net.training:
        raise ValueError(f'Pass an eval-mode {expected_cls.__name__}')
    if not spectra or any(s is None for s in spectra) or batch_size <= 0:
        raise ValueError('Pass valid nonempty spectra and a positive batch size')
    device = next(net.parameters()).device
    zs, ps = [], []
    for start in range(0, len(spectra), batch_size):
        x, lengths, meta, adduct = zip(*spectra[start:start+batch_size])
        z, p = net.encode_spectra(torch.as_tensor(np.stack(x), device=device),
                                torch.as_tensor(lengths, dtype=torch.long, device=device),
                                torch.as_tensor(np.stack(meta), device=device),
                                torch.as_tensor(adduct, dtype=torch.long, device=device))
        zs.append(z.float()); ps.append(p.float())
    z, p = torch.cat(zs).mean(0), torch.cat(ps).mean(0)
    scores = np.full(len(smiles), -np.inf, np.float32)
    for start in range(0, len(smiles), batch_size):
        items = []
        for i, smi in enumerate(smiles[start:start+batch_size], start):
            graph, features = molecule_graph(smi), FEAT.structure_features(smi)
            if graph is not None and features is not None:
                items.append((i, graph, features))
        if not items:
            continue
        ids, graphs, features = zip(*items)
        fp, desc = zip(*features)
        fp = torch.as_tensor(np.stack(fp).astype(np.float32), device=device)
        desc = torch.as_tensor(np.stack(desc), device=device)
        values = scorer_fn(net, batch_graphs(graphs, device), fp, desc, z, p)
        scores[list(ids)] = values.float().cpu().numpy()
    return scores


@torch.inference_mode()
def score_graph_candidates(net, spectra, smiles, batch_size=64):
    """Score candidates in original order; invalid molecules -inf, no valid query raises."""
    return _score_mol_candidates(net, spectra, smiles, batch_size, GraphSpecMol, graph_candidate_scores)


@torch.inference_mode()
def score_hybrid_candidates(net, spectra, smiles, batch_size=64):
    """Score candidates using HybridGraphSpecMol (GNN + FP bits); invalid SMILES get -inf."""
    return _score_mol_candidates(net, spectra, smiles, batch_size, HybridGraphSpecMol, hybrid_candidate_scores)
