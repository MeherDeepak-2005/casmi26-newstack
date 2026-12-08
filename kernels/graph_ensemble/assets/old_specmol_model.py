"""spec2mol_r: peak-set transformer <-> fingerprint MLP, contrastive + fingerprint-prediction heads."""
import math
import torch
from torch import nn
from torch.nn import functional as F
class SpecMol(nn.Module):
    def __init__(self, nb=2215, width=256, heads=8, layers=4, emb=256, dropout=0.1, nfreq=20, nmeta=8, nadd=11):
        super().__init__()
        periods = torch.logspace(math.log10(1000.), math.log10(0.1), nfreq)
        self.register_buffer('w', 2 * math.pi / periods)
        fin = 6 + 4 * nfreq
        self.peak = nn.Sequential(nn.Linear(fin, width), nn.GELU(), nn.Linear(width, width))
        self.meta = nn.Sequential(nn.Linear(nmeta, width), nn.GELU(), nn.Linear(width, width))
        self.adduct = nn.Embedding(nadd, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, emb)
        self.fp_head = nn.Linear(width, nb)
        self.mol = nn.Sequential(nn.Linear(nb, 1024), nn.GELU(), nn.Dropout(dropout), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, emb))
    def peak_features(self, x, meta):
        mz, it = x[..., 0], x[..., 1]
        prec = (meta[:, 0:1] * 1000).expand_as(mz)
        loss = (prec - mz).clamp_min(0)
        base = torch.stack([mz / 1000, it.sqrt(), torch.log1p(100 * it) / math.log(101), loss / 1000,
                            mz - mz.round(), loss - loss.round()], -1)
        a = torch.stack([mz, loss], -1).unsqueeze(-1) * self.w
        return torch.cat([base, a.sin().flatten(2), a.cos().flatten(2)], -1)
    def encode_spectra(self, x, lengths, meta, adduct):
        tok = self.peak(self.peak_features(x, meta))
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tok = torch.cat([cls, tok], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.tr(tok, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.proj(h), dim=-1), self.fp_head(h)
    def encode_molecules(self, fp):
        return F.normalize(self.mol(fp), dim=-1)
