#!/usr/bin/env python3
"""Small SMILES GPT for constrained edit generation and log-prob priors.

Train:  python newstack/gen_lm.py train  (LOTUS + library SMILES, every panel identity removed, randomized SMILES)
Use:    Sampler(ckpt).edit(parent_smiles, target_neutral_mass, tol) -> [(smiles, mean token log-prob)]
        Edit = keep a prefix of a randomly rooted SMILES of the parent, sample the rest; keep products whose exact
        mass matches the target and that stay similar to the parent (Tanimoto >= 0.4).
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOK_RE = re.compile(r'(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])')
CTX = 160


def tokenize(s):
    return TOK_RE.findall(s)


class GPT(nn.Module):
    def __init__(self, vocab, d=256, layers=6, heads=8, ctx=CTX, dropout=0.1):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx, dropout=dropout)
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer('mask', torch.triu(torch.full((ctx, ctx), float('-inf')), 1), persistent=False)

    def forward(self, x):
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        h = self.blocks(h, mask=self.mask[:T, :T], is_causal=True)
        return self.head(self.ln(h))


def hidden_keys():
    import pandas as pd
    keys = set()
    for p in ('np250', 'vis400'):
        d = ROOT / 'analysis/proxy/out' / p
        keys |= set(pd.read_parquet(d / 'truth.parquet').inchikey14)
        keys |= set(pd.read_parquet(d / 'mask_ik14.parquet').inchikey14)
    return keys


def corpus():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    hide = hidden_keys()
    lot = json.load(open(HERE / 'out/lotus.json'))
    z = np.load(HERE / 'out/library.npz', allow_pickle=True)
    items = [(k, v['s']) for k, v in lot.items()] + list(zip(z['keys'].tolist(), z['smiles'].tolist()))
    seen, out = set(), []
    for k, s in items:
        if k in hide or k in seen:
            continue
        seen.add(k)
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumHeavyAtoms() > 70:
            continue
        Chem.RemoveStereochemistry(m)
        out.append(Chem.MolToSmiles(m, isomericSmiles=False))
    return out


def train(steps=12000, batch=192, lr=6e-4):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    smiles = corpus()
    print(f'corpus {len(smiles):,} ({time.time() - t0:.0f}s)', flush=True)
    vocab = ['<pad>', '<bos>', '<eos>'] + sorted({t for s in smiles[:200000] for t in tokenize(s)} |
                                                 {t for s in smiles[-50000:] for t in tokenize(s)})
    stoi = {t: i for i, t in enumerate(vocab)}
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    rng = np.random.default_rng(0)
    net = GPT(len(vocab)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    for step in range(1, steps + 1):
        rows = []
        for j in rng.integers(0, len(mols), batch):
            s = Chem.MolToSmiles(mols[j], canonical=False, doRandom=True, isomericSmiles=False) if rng.random() < 0.8 \
                else smiles[j]
            ids = [1] + [stoi.get(t, 0) for t in tokenize(s)][:CTX - 2] + [2]
            rows.append(ids)
        L = max(len(r) for r in rows)
        x = torch.zeros(batch, L, dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, :len(r)] = torch.tensor(r)
        x = x.to(dev)
        lg = net(x[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), ignore_index=0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(json.dumps(dict(step=step, loss=round(float(loss), 4), sec=round(time.time() - t0))), flush=True)
        if step % 2000 == 0 or step == steps:
            torch.save(dict(cfg=net.cfg, model=net.state_dict(), vocab=vocab), HERE / 'out/np_lm.pt')


class Sampler:
    def __init__(self, ckpt, device=None):
        from rdkit.Chem import rdFingerprintGenerator
        self.dev = torch.device(device or ('mps' if torch.backends.mps.is_available() else 'cpu'))
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.vocab = ck['vocab']; self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.net = GPT(**ck['cfg']).to(self.dev).eval(); self.net.load_state_dict(ck['model'])
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def encode(self, s):
        return [1] + [self.stoi.get(t, 0) for t in tokenize(s)]

    @torch.no_grad()
    def logprob(self, smiles_list, bs=256):
        """Mean per-token log-prob of each (canonical) SMILES."""
        out = []
        for i in range(0, len(smiles_list), bs):
            rows = [self.encode(s)[:CTX - 1] + [2] for s in smiles_list[i:i + bs]]
            L = max(map(len, rows))
            x = torch.zeros(len(rows), L, dtype=torch.long)
            for j, r in enumerate(rows):
                x[j, :len(r)] = torch.tensor(r)
            x = x.to(self.dev)
            lp = F.log_softmax(self.net(x[:, :-1]).float(), -1).gather(-1, x[:, 1:, None])[..., 0]
            m = (x[:, 1:] > 0).float()
            out += ((lp * m).sum(1) / m.sum(1)).cpu().tolist()
        return out

    @torch.no_grad()
    def complete(self, prefixes, n, temp=1.0, topk=40, max_new=60):
        """Sample n continuations per prefix (token-id lists). Returns list of token-id lists."""
        seqs = [p for p in prefixes for _ in range(n)]
        L0 = max(map(len, seqs))
        B = len(seqs)
        x = torch.zeros(B, L0, dtype=torch.long)
        lens = torch.tensor([len(s) for s in seqs])
        for i, s in enumerate(seqs):        # right-align so every row continues at the same position
            x[i, L0 - len(s):] = torch.tensor(s)
        x = x.to(self.dev)
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        out = x
        for _ in range(max_new):
            if out.shape[1] >= CTX:
                break
            lg = self.net(out)[:, -1].float() / temp
            v, ix = lg.topk(topk, -1)
            nxt = ix.gather(-1, torch.multinomial(F.softmax(v, -1), 1))
            nxt = torch.where(done[:, None], torch.zeros_like(nxt), nxt)
            out = torch.cat([out, nxt], 1)
            done |= nxt[:, 0] == 2
            if done.all():
                break
        res = []
        for i in range(B):
            row = out[i, L0 - int(lens[i]):].tolist()
            res.append(row)
        return res

    def decode(self, ids):
        toks = []
        for t in ids[1:]:
            if t == 2 or t == 0:
                break
            toks.append(self.vocab[t])
        return ''.join(toks)

    def edit(self, parent, target_mass, tol, roots=10, cuts=(0.55, 0.7, 0.85), n=12, min_sim=0.4):
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem.Descriptors import ExactMolWt
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(parent)
        if m is None:
            return []
        pfp = self.gen.GetFingerprint(m)
        na = m.GetNumAtoms()
        rng = np.random.default_rng(abs(hash(parent)) % 2 ** 32)
        prefixes = []
        for a in rng.choice(na, min(roots, na), replace=False):
            s = Chem.MolToSmiles(m, rootedAtAtom=int(a), canonical=False, isomericSmiles=False)
            ids = self.encode(s)
            for c in cuts:
                prefixes.append(ids[:max(2, int(len(ids) * c))])
        found = {}
        for i in range(0, len(prefixes), 16):
            for ids in self.complete(prefixes[i:i + 16], n):
                s = self.decode(ids)
                q = Chem.MolFromSmiles(s)
                if q is None:
                    continue
                if abs(ExactMolWt(q) - target_mass) > tol:
                    continue
                if DataStructs.TanimotoSimilarity(pfp, self.gen.GetFingerprint(q)) < min_sim:
                    continue
                c = Chem.MolToSmiles(q, isomericSmiles=False)
                found[c] = None
        if not found:
            return []
        keys = list(found)
        return list(zip(keys, self.logprob(keys)))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(steps=int(sys.argv[2]) if len(sys.argv) > 2 else 12000)
