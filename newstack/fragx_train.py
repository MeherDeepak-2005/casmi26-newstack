"""Train FragX listwise over same-formula isomers; evaluate on held-out structures and on proxy pairs (split A).

Split B of the proxy pairs is scored once, for the checkpoint selected on split A, only with --final-b.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import fragx as FX  # noqa: E402


def is_val(key):
    return int(hashlib.sha256(f'fragx-val|{key}'.encode()).hexdigest(), 16) % 100 < 3


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float('nan')
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Data:
    def __init__(self, lib, frags, device):
        z = np.load(lib, allow_pickle=True)
        fz = np.load(frags, allow_pickle=True)
        self.dev = device
        self.keys, self.lmass, form = z['keys'], z['mass'], z['formula']
        self.s_key, self.s_mode, self.s_off = z['s_key'], z['s_mode'].astype(np.int64), z['s_off']
        self.mz, self.it = z['mz'], z['it']
        self.key_idx, self.f_off = fz['key_idx'], fz['off']
        self.f_mass, self.f_feat = fz['mass'], fz['feat']
        row = np.full(len(self.keys), -1, np.int64); row[self.key_idx] = np.arange(len(self.key_idx))
        self.row = row
        groups = pd.Series(np.arange(len(self.key_idx))).groupby(form[self.key_idx]).agg(list)
        self.group_of = np.empty(len(self.key_idx), object)
        for g in groups:
            if len(g) >= 2:
                arr = np.array(g, np.int64)
                for r in g:
                    self.group_of[r] = arr
        val = np.array([is_val(k) for k in self.keys[self.key_idx]])
        srow = row[self.s_key]
        has = (srow >= 0) & np.array([self.group_of[r] is not None if r >= 0 else False for r in srow])
        self.train_spec = np.flatnonzero(has & ~val[np.maximum(srow, 0)])
        self.val_spec = np.flatnonzero(has & val[np.maximum(srow, 0)])
        print(f'structures {len(self.key_idx):,}  train spectra {len(self.train_spec):,}  '
              f'val spectra {len(self.val_spec):,}', flush=True)

    def peaks(self, s, rng=None, drop=0.0):
        a, b = self.s_off[s], self.s_off[s + 1]
        p = FX.prep_peaks(self.mz[a:b], self.it[a:b], self.lmass[self.s_key[s]])
        if p is None:
            return None
        mz, it = p
        if drop > 0 and rng is not None and len(mz) > 4:
            keep = rng.random(len(mz)) >= drop
            keep[np.argmax(it)] = True
            mz, it = mz[keep], it[keep] / it[keep].max()
        return mz, it

    def frag_arrays(self, rows):
        """Pad fragments of frag-table rows to [len(rows), FMAX]."""
        n = len(rows)
        fm = np.zeros((n, FX.FMAX), np.float64); ff = np.zeros((n, FX.FMAX, FX.NFEAT), np.float32)
        fk = np.zeros((n, FX.FMAX), bool)
        for i, r in enumerate(rows):
            if r < 0:
                continue
            a, b = self.f_off[r], self.f_off[r + 1]
            m = b - a
            fm[i, :m] = self.f_mass[a:b]; ff[i, :m] = self.f_feat[a:b]; fk[i, :m] = True
        return fm, ff, fk

    def batch(self, specs, K, rng, drop=0.0):
        B = len(specs)
        mz = np.full((B, FX.PMAX), 100.0); it = np.zeros((B, FX.PMAX)); pm = np.zeros((B, FX.PMAX), bool)
        mode = np.zeros(B, np.int64)
        cand = np.full((B, K), -1, np.int64)
        for i, s in enumerate(specs):
            p = self.peaks(s, rng, drop)
            if p is None:
                continue
            n = len(p[0]); mz[i, :n], it[i, :n], pm[i, :n] = p[0], p[1], True
            mode[i] = self.s_mode[s]
            r = self.row[self.s_key[s]]
            g = self.group_of[r]
            neg = g[g != r]
            neg = rng.choice(neg, min(K - 1, len(neg)), replace=False)
            cand[i, 0] = r; cand[i, 1:1 + len(neg)] = neg
        fm, ff, fk = self.frag_arrays(cand.ravel())
        d = self.dev
        t = lambda x, dt=None: torch.as_tensor(x, dtype=dt, device=d)  # noqa: E731
        return (t(mz), t(it, torch.float32), t(pm), t(mode), t(fm.reshape(B, K, -1)),
                t(ff.reshape(B, K, FX.FMAX, FX.NFEAT)), t(fk.reshape(B, K, -1)), t(cand >= 0), t(pm.any(1)))


def listwise_loss(logits, cmask, ok):
    lg = logits.float().masked_fill(~cmask, float('-inf'))
    return F.cross_entropy(lg[ok], torch.zeros(int(ok.sum()), dtype=torch.long, device=lg.device))


@torch.no_grad()
def eval_val(net, D, specs, K, amp):
    net.eval()
    rng = np.random.default_rng(123)
    rr, top1, rand = [], [], []
    for i in range(0, len(specs), 128):
        b = D.batch(specs[i:i + 128], K, rng)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            lg = net(*b[:7]).float()
        lg = lg.masked_fill(~b[7], float('-inf'))
        ok = b[8] & (b[7].sum(1) >= 2)
        rank = (lg > lg[:, :1]).sum(1) + 1
        rr += (1.0 / rank[ok].double()).tolist(); top1 += (rank[ok] == 1).tolist()
        n = b[7].sum(1)[ok].double()
        rand += [float(sum(1.0 / r for r in range(1, int(k) + 1)) / k) for k in n.tolist()]
    net.train()
    return dict(mrr=float(np.mean(rr)), top1=float(np.mean(top1)), random_mrr=float(np.mean(rand)), n=len(rr))


class PairEval:
    """Proxy leader-vs-runner-up pairs (same formula, decisive label) of one split."""

    def __init__(self, split, device):
        p = pd.read_parquet(HERE / 'frozen/fragx_pairs.parquet')
        self.p = p[(p.split == split) & p.same_formula & (p.label >= 0)].reset_index(drop=True)
        spectra = {k: pd.read_parquet(ROOT / f'analysis/proxy/out/{k}/test.parquet') for k in ('np250', 'vis400')}
        self.groups = {(k, m): g.to_dict('records') for k, t in spectra.items() for m, g in t.groupby('molecule_id')}
        self.frag = {}
        for s in set(self.p.leader) | set(self.p.challenger):
            self.frag[s] = FX.enumerate_fragments(s)
        self.dev = device

    @torch.no_grad()
    def scores(self, net, amp):
        net.eval()
        D = np.full(len(self.p), np.nan)
        for j, r in enumerate(self.p.itertuples()):
            fa, fb = self.frag[r.leader], self.frag[r.challenger]
            if fa is None or fb is None:
                continue
            nm = fa[0][0]                                   # whole-molecule neutral mass (fragment 0)
            rows = self.groups[(r.panel, r.molecule_id)]
            P = []
            for x in rows:
                pk = FX.prep_peaks(x['ms2_mzs'], x['ms2_normalized_intensities'], nm)
                if pk is not None:
                    P.append((pk, 1 if str(x['adduct']).endswith('-') else 0))
            if not P:
                continue
            B = len(P)
            mz = np.full((B, FX.PMAX), 100.0); it = np.zeros((B, FX.PMAX)); pm = np.zeros((B, FX.PMAX), bool)
            for i, ((m, t), _) in enumerate(P):
                mz[i, :len(m)], it[i, :len(m)], pm[i, :len(m)] = m, t, True
            fm = np.zeros((2, FX.FMAX)); ff = np.zeros((2, FX.FMAX, FX.NFEAT), np.float32)
            fk = np.zeros((2, FX.FMAX), bool)
            for i, (m, f) in enumerate((fa, fb)):
                fm[i, :len(m)], ff[i, :len(m)], fk[i, :len(m)] = m, f, True
            d = self.dev
            args = (torch.as_tensor(mz, device=d), torch.as_tensor(it, dtype=torch.float32, device=d),
                    torch.as_tensor(pm, device=d), torch.as_tensor([q[1] for q in P], device=d),
                    torch.as_tensor(np.repeat(fm[None], B, 0), device=d),
                    torch.as_tensor(np.repeat(ff[None], B, 0), device=d),
                    torch.as_tensor(np.repeat(fk[None], B, 0), device=d))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                s = net(*args).float().mean(0).cpu().numpy()
            D[j] = s[1] - s[0]
        net.train()
        return D

    def report(self, D):
        lab = self.p.label.values
        ok = np.isfinite(D)
        out = dict(n=int(ok.sum()), auc=auc(D[ok & (lab == 1)], D[ok & (lab == 0)]))
        for k in (5, 10, 20):
            o = np.argsort(-np.where(ok, D, -np.inf))[:k]
            h, b = int((lab[o] == 1).sum()), int((lab[o] == 0).sum())
            out[f'top{k}'] = f'{h}/{b}'; out[f'gain{k}'] = 0.5 * (h - b)
        out['fires_D>0'] = f'{int(((D > 0) & (lab == 1)).sum())}/{int(((D > 0) & (lab == 0)).sum())}'
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(HERE / 'out/library.npz'))
    ap.add_argument('--frags', default=str(HERE / 'out/fragx_frags.npz'))
    ap.add_argument('--out', default=str(HERE / 'out/fragx'))
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--eval-every', type=int, default=2500)
    ap.add_argument('--val-n', type=int, default=4000)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--n-cross', type=int, default=3)
    ap.add_argument('--final-b', action='store_true')
    ap.add_argument('--fail-step', type=int, default=50)
    ap.add_argument('--fail-sec', type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.type == 'cuda'
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    D = Data(a.lib, a.frags, dev)
    val_specs = np.random.default_rng(1).permutation(D.val_spec)[:a.val_n]
    pairs_a = PairEval('A', dev)
    net = FX.FragX(d=a.d, n_cross=a.n_cross).to(dev)
    print('params', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    hist, evals, best = [], [], dict(auc=-1.0, step=0)
    times, t_last = [], time.time()
    for step in range(1, a.steps + 1):
        specs = rng.choice(D.train_spec, a.batch)
        b = D.batch(specs, a.K, rng, a.drop)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lg = net(*b[:7])
        loss = listwise_loss(lg, b[7], b[8] & (b[7].sum(1) >= 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        now = time.time(); times.append(now - t_last); t_last = now
        if step == a.fail_step and dev.type == 'cuda':
            sec = float(np.median(times[10:]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            print(f'FAILFAST sec/step {sec:.3f} mem {mem:.2f} GiB', flush=True)
            if sec > a.fail_sec:
                sys.exit(3)
        if step % 100 == 0:
            hist.append(dict(step=step, loss=float(loss), sec=float(np.median(times[-100:]))))
            print(json.dumps(hist[-1]), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            te = time.time()
            v = eval_val(net, D, val_specs, a.K, amp)
            pa = pairs_a.report(pairs_a.scores(net, amp))
            rec = dict(step=step, val=v, pairs_A=pa, sec=time.time() - te)
            evals.append(rec)
            print('EVAL', json.dumps(rec), flush=True)
            if pa['auc'] > best['auc']:
                best = dict(auc=pa['auc'], step=step)
                torch.save(dict(cfg=net.cfg, model=net.state_dict(), step=step, val=v, pairs_A=pa),
                           out / 'fragx_best.pt')
            json.dump(dict(evals=evals, best=best, args=vars(a)), open(out / 'evals.json', 'w'), indent=1)
    json.dump(hist, open(out / 'history.json', 'w'))
    if a.final_b:
        ck = torch.load(out / 'fragx_best.pt', map_location=dev, weights_only=False)
        net.load_state_dict(ck['model'])
        pb = PairEval('B', dev)
        Db = pb.scores(net, amp)
        rb = pb.report(Db)
        pd.DataFrame(dict(molecule_id=pb.p.molecule_id, panel=pb.p.panel, cls=pb.p.cls, label=pb.p.label, D=Db)
                     ).to_parquet(out / 'pairs_B_scores.parquet')
        Da = pairs_a.scores(net, amp)
        pd.DataFrame(dict(molecule_id=pairs_a.p.molecule_id, panel=pairs_a.p.panel, cls=pairs_a.p.cls,
                          label=pairs_a.p.label, D=Da)).to_parquet(out / 'pairs_A_scores.parquet')
        json.dump(dict(best=best, pairs_B=rb), open(out / 'final_B.json', 'w'), indent=1)
        print('FINAL_B', json.dumps(dict(best=best, pairs_B=rb)), flush=True)


if __name__ == '__main__':
    main()
