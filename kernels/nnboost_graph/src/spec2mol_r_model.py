"""spec2mol_r: pairwise mass-difference peak-set transformer <-> fingerprint+descriptor MLP."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class EncoderBlock(nn.Module):
    """Pre-LN Transformer block with SDPA pairwise attention bias and SwiGLU FFN."""

    def __init__(self, width, heads, ffn_dim, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.w12 = nn.Linear(width, 2 * ffn_dim)
        self.w3 = nn.Linear(ffn_dim, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        h = self.norm1(x)
        bsz, seq, dim = h.shape
        q, k, v = self.qkv(h).view(bsz, seq, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = x + self.drop(self.out(attn))
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(self.drop(F.silu(g) * u)))


class SpecMol(nn.Module):
    """Contrastive and substructure-prediction model for MS/MS spectra and candidate molecules."""

    def __init__(
        self,
        nb=3239,
        ndesc=24,
        width=256,
        heads=8,
        layers=4,
        emb=256,
        dropout=0.15,
        fp_dropout=0.1,
        nfreq=20,
        npair_freq=12,
        nmeta=12,
        nadd=11,
        ffn_dim=640,
    ):
        super().__init__()
        self.nb = nb
        self.ndesc = ndesc
        self.heads = heads
        self.fp_dropout = fp_dropout
        periods = torch.logspace(math.log10(1000.0), math.log10(0.1), nfreq)
        self.register_buffer("w", 2 * math.pi / periods)
        pair_periods = torch.logspace(math.log10(1000.0), math.log10(0.1), npair_freq)
        self.register_buffer("wp", 2 * math.pi / pair_periods)

        fin = 8 + 4 * nfreq
        pin = 4 + 2 * npair_freq
        self.peak = nn.Sequential(
            nn.Linear(fin, width), nn.GELU(), nn.Linear(width, width)
        )
        self.pair_bias = nn.Sequential(
            nn.Linear(pin, 32), nn.SiLU(), nn.Linear(32, heads)
        )
        self.meta = nn.Sequential(
            nn.Linear(nmeta, width), nn.GELU(), nn.Linear(width, width)
        )
        self.adduct = nn.Embedding(nadd, width)
        self.adduct_peak = nn.Embedding(nadd, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList(
            [EncoderBlock(width, heads, ffn_dim, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, emb)
        self.fp_head = nn.Linear(width, nb)
        self.desc_head = nn.Linear(width, ndesc)
        self.mol = nn.Sequential(
            nn.Linear(nb + ndesc, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, emb),
        )

    def peak_features(self, x, meta):
        """Compute scaled per-peak features including TIC share, precursor fraction, and neutral losses."""
        mz, it = x[..., 0], x[..., 1]
        valid = (mz > 0).to(mz.dtype)
        prec = (meta[:, 0:1] * 1000.0).clamp_min(1e-3).expand_as(mz)
        loss = (prec - mz).clamp_min(0.0) * valid
        it_tic = (it / it.sum(dim=1, keepdim=True).clamp_min(1e-6)) * valid
        mz_rel = (mz / prec).clamp(0.0, 1.05) * valid
        base = torch.stack(
            [
                mz / 1000.0,
                it.sqrt(),
                torch.log1p(100.0 * it) / math.log(101.0),
                it_tic,
                loss / 1000.0,
                mz_rel,
                (mz - mz.round()) * valid,
                (loss - loss.round()) * valid,
            ],
            -1,
        )
        a = torch.stack([mz, loss], -1).unsqueeze(-1) * self.w
        vmask = valid.unsqueeze(-1)
        return torch.cat(
            [base, a.sin().flatten(2) * vmask, a.cos().flatten(2) * vmask], -1
        )

    def pair_features(self, x):
        """Compute scaled pairwise fragment-to-fragment mass difference features."""
        mz = x[..., 0]
        diff = mz[:, :, None] - mz[:, None, :]
        adiff = diff.abs()
        base = torch.stack(
            [
                adiff / 1000.0,
                torch.log1p(adiff) / math.log(1001.0),
                diff / 1000.0,
                adiff - adiff.round(),
            ],
            -1,
        )
        ang = adiff.unsqueeze(-1) * self.wp
        return torch.cat([base, ang.sin(), ang.cos()], -1)

    def encode_spectra(self, x, lengths, meta, adduct, return_desc=False):
        """Encode MS/MS spectra into L2-normalized embedding, fingerprint logits, and optional descriptors."""
        tok = self.peak(self.peak_features(x, meta)) + self.adduct_peak(adduct)[:, None]
        cls = (
            self.cls.expand(len(x), -1, -1)
            + self.meta(meta)[:, None]
            + self.adduct(adduct)[:, None]
        )
        tok = torch.cat([cls, tok], 1)

        seq = tok.shape[1]
        bsz = tok.shape[0]
        pb = self.pair_bias(self.pair_features(x)).permute(0, 3, 1, 2)
        attn_bias = tok.new_zeros(bsz, self.heads, seq, seq)
        attn_bias[:, :, 1:, 1:] = pb
        pad_mask = torch.arange(seq, device=x.device)[None] > lengths[:, None]
        attn_bias = attn_bias.masked_fill(pad_mask[:, None, None, :], float("-inf"))

        for blk in self.blocks:
            tok = blk(tok, attn_bias)
        h = self.norm(tok[:, 0])
        z, fp_logits = F.normalize(self.proj(h), dim=-1), self.fp_head(h)
        if return_desc:
            return z, fp_logits, self.desc_head(h)
        return z, fp_logits

    def encode_molecules(self, fp, desc=None):
        """Encode binary fingerprints and optional scaled descriptors into L2-normalized embedding."""
        if self.training and self.fp_dropout > 0:
            fp = fp * (torch.rand_like(fp) > self.fp_dropout).to(fp.dtype)
        if desc is None:
            desc = fp.new_zeros(fp.shape[0], self.ndesc)
        return F.normalize(self.mol(torch.cat([fp, desc], -1)), dim=-1)
