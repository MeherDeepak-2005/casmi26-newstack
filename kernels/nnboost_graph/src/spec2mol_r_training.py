"""Importable loss and MRR stopping policy for the captain revision."""
import math

import torch
from torch.nn import functional as F

from spec2mol_r_inference import FP_WEIGHT, TEMPERATURE


def training_loss(z, pred, desc_pred, m, nm, fp, desc, neg_fp, duplicate_mask, pos_weight):
    """Captain loss: retrieval + .5 combined rank + .5 bit BCE + .5 descriptor Huber."""
    pos = (z @ m.T / TEMPERATURE).float()
    negl = (torch.einsum('bd,bkd->bk', z, nm) / TEMPERATURE).float()
    pred, desc_pred = pred.float(), desc_pred.float()
    negl = negl.masked_fill(duplicate_mask, float('-inf'))
    fps = FP_WEIGHT * (pred @ fp.T) / fp.shape[-1]
    nfs = FP_WEIGHT * torch.einsum('bkn,bn->bk', neg_fp, pred) / fp.shape[-1]
    target = torch.arange(len(fp), device=z.device)
    ret = .5 * (F.cross_entropy(torch.cat([pos, negl], 1), target) + F.cross_entropy(pos.T, target))
    comb = F.cross_entropy(torch.cat([pos + fps, negl + nfs], 1), target)
    aux = F.binary_cross_entropy_with_logits(pred, fp, pos_weight=pos_weight)
    return ret + .5 * comb + .5 * aux + .5 * F.smooth_l1_loss(desc_pred, desc)


class MRRStopper:
    """Keep actual best checkpoints; patience counts against meaningful MRR gains."""
    def __init__(self, patience=3, min_delta=.005):
        if patience < 1 or min_delta < 0:
            raise ValueError('Invalid stopping policy')
        self.patience, self.min_delta = patience, min_delta
        self.best = self.reference = -math.inf
        self.bad = 0

    def update(self, score):
        improved = math.isfinite(score) and score > self.best
        if improved:
            self.best = score
        if math.isfinite(score) and score > self.reference + self.min_delta:
            self.reference, self.bad = score, 0
        else:
            self.bad += 1
        return improved, self.bad >= self.patience
