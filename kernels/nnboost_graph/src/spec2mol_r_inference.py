"""Inference contract for the captain's 3239-bit / 24-descriptor revision.

Deliberately rejects historical checkpoints; no silent zero-descriptor fallback.
Spectrum tuples are produced by spec2mol_r_spectrum.spectrum, including instrument.
"""
from pathlib import Path

import numpy as np
import torch

import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_model import SpecMol

CONTRACT = 'captain-3239-24-12-v1'
TEMPERATURE = 0.1
FP_WEIGHT = 2.0


def featurize_rows(rows):
    """Competition row mappings -> spectrum tuples, retaining instrument metadata.

Matches training's supported-adduct and minimum-three-valid-peaks filter.
"""
    out = []
    for row in rows:
        if row['adduct'] not in SPEC.ADDUCTS:
            continue
        s = SPEC.spectrum(row['ms2_mzs'], row['ms2_normalized_intensities'],
                          row['precursor_mz'], row['adduct'], row['ionization_mode'],
                          row['collision_energy_ev'], row.get('instrument_type'))
        if s is not None and s[1] >= 3:
            out.append(s)
    return out


def candidate_scores(net, fp, desc, z, logits):
    """Scores [candidates] for mean-pooled spectra, identical to training eval.

Do not renormalize z after averaging or use sigmoid fingerprint probabilities.
"""
    return net.encode_molecules(fp, desc) @ z / TEMPERATURE + FP_WEIGHT * (fp @ logits) / net.nb


def load_model(checkpoint, device='cpu'):
    ck = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
    if ck.get('contract') != CONTRACT:
        raise ValueError(f'Checkpoint must declare contract {CONTRACT}; historical checkpoints require their original code')
    cfg = ck['cfg']
    if (cfg.get('nb'), cfg.get('ndesc'), cfg.get('nmeta')) != (FEAT.NB, FEAT.NDESC, SPEC.NMETA):
        raise ValueError('Checkpoint feature dimensions do not match the captain contract')
    if ck.get('scoring') != {'temperature': TEMPERATURE, 'fp_weight': FP_WEIGHT, 'pooling': 'mean'}:
        raise ValueError('Checkpoint scoring contract mismatch')
    net = SpecMol(**cfg)
    net.load_state_dict(ck['model'], strict=True)
    return net.to(device).eval()


@torch.inference_mode()
def score_candidates(net, spectra, smiles, batch_size=256):
    """Score one molecule's spectra against candidates in original order.

Invalid candidates receive -inf; no valid spectra is an error, not a fake score.
The caller must pass the same first <=64 spectra used by validation when replaying it.
"""
    if net.training:
        raise ValueError('Inference requires net.eval() (disables fingerprint dropout)')
    if not spectra or any(s is None for s in spectra):
        raise ValueError('Pass nonempty, successfully featurized spectra')
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    device = next(net.parameters()).device
    dtype = next(net.parameters()).dtype
    zs, ps = [], []
    for start in range(0, len(spectra), batch_size):
        chunk = spectra[start:start + batch_size]
        x, lengths, meta, adduct = zip(*chunk)
        z, p = net.encode_spectra(
            torch.as_tensor(np.stack(x), device=device, dtype=dtype),
            torch.as_tensor(lengths, device=device, dtype=torch.long),
            torch.as_tensor(np.stack(meta), device=device, dtype=dtype),
            torch.as_tensor(adduct, device=device, dtype=torch.long))
        zs.append(z.float()); ps.append(p.float())
    z, logits = torch.cat(zs).mean(0), torch.cat(ps).mean(0)
    out = np.full(len(smiles), -np.inf, dtype=np.float32)
    for start in range(0, len(smiles), batch_size):
        features = [(i, FEAT.structure_features(s)) for i, s in enumerate(smiles[start:start + batch_size], start)]
        features = [(i, f) for i, f in features if f is not None]
        if not features:
            continue
        ids, fs = zip(*features)
        fp, desc = zip(*fs)
        f = torch.as_tensor(np.stack(fp), device=device, dtype=dtype)
        d = torch.as_tensor(np.stack(desc), device=device, dtype=dtype)
        out[list(ids)] = candidate_scores(net, f, d, z, logits).float().cpu().numpy()
    return out
