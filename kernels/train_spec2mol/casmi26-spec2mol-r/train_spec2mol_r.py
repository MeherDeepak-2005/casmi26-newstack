"""Train spec2mol_r on the competition train.parquet.

usage: python train_spec2mol_r.py TRAIN_PARQUET OUT_DIR [--hours H] [--max-rows N] [--device cuda]
Holdout = all enveda-np-examples molecules + 1500 random timsTOF (enveda-180) molecules (never trained on).
"""

import argparse
import collections
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_model import SpecMol


def _fp(smi):
    res = FEAT.structure_features(smi)
    if res is None:
        return None, None, float("nan")
    fp, desc = res
    return fp, desc, float(desc[0]) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("out")
    ap.add_argument("--hours", type=float, default=6.5)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--negs", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--seed", type=int, default=20261123)
    args = ap.parse_args()
    T0 = time.monotonic()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    log = lambda *a: print(f"[{(time.monotonic() - T0) / 60:6.1f}m]", *a, flush=True)

    # ---------------------------------------------------------------- 1. spectra
    COLS = [
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "ionization_mode",
        "instrument_type",
        "ingest_lib",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    pf = pq.ParquetFile(args.train)
    X, L, M, A, KEY, LIB, TIMS = [], [], [], [], [], [], []
    smiles_of, formula_of = {}, {}
    seen_rows = 0
    for b in pf.iter_batches(batch_size=65536, columns=COLS):
        d = b.to_pydict()
        for i in range(b.num_rows):
            add = d["adduct"][i]
            if add not in SPEC.ADDUCTS:
                continue
            s = SPEC.spectrum(
                d["ms2_mzs"][i],
                d["ms2_normalized_intensities"][i],
                d["precursor_mz"][i],
                add,
                d["ionization_mode"][i],
                d["collision_energy_ev"][i],
                d["instrument_type"][i],
            )
            if s is None or s[1] < 3:
                continue
            k = d["inchikey14"][i]
            X.append(s[0].astype(np.float32))
            L.append(s[1])
            M.append(s[2])
            A.append(s[3])
            KEY.append(k)
            LIB.append(d["ingest_lib"][i])
            TIMS.append(d["instrument_type"][i] == "timsTOF")
            if k not in smiles_of:
                smiles_of[k] = d["normalized_smiles"][i]
                formula_of[k] = d["molecular_formula"][i]
        seen_rows += b.num_rows
        log("rows", seen_rows, "kept", len(KEY))
        if args.max_rows and seen_rows >= args.max_rows:
            break
    X = np.stack(X)
    L = np.asarray(L, np.int64)
    M = np.stack(M)
    A = np.asarray(A, np.int64)
    LIB = np.asarray(LIB)
    TIMS = np.asarray(TIMS)

    # ---------------------------------------------------------------- 2. molecules
    keys = sorted(smiles_of)



    if args.workers > 1:
        with Pool(args.workers) as pool:
            res = pool.map(_fp, [smiles_of[k] for k in keys], chunksize=512)
    else:
        res = [_fp(smiles_of[k]) for k in keys]
    good = [i for i, (fp, desc, mw) in enumerate(res) if fp is not None and np.isfinite(mw)]
    keys = [keys[i] for i in good]
    FP = np.stack([res[i][0] for i in good]).astype(np.uint8)
    DESC = np.stack([res[i][1] for i in good]).astype(np.float32)
    MASS = np.array([res[i][2] for i in good])
    FORM = np.array([formula_of[k] for k in keys])
    kidx = {k: i for i, k in enumerate(keys)}
    mol_of = np.array([kidx.get(k, -1) for k in KEY])
    ok = mol_of >= 0
    X, L, M, A, LIB, TIMS, mol_of = (
        X[ok],
        L[ok],
        M[ok],
        A[ok],
        LIB[ok],
        TIMS[ok],
        mol_of[ok],
    )
    log("spectra", len(mol_of), "molecules", len(keys), "nb", FP.shape[1])
    by_mol = collections.defaultdict(list)
    for r, m in enumerate(mol_of):
        by_mol[m].append(r)
    by_mol = {m: np.asarray(v) for m, v in by_mol.items()}
    tims_rows = {m: v[TIMS[v]] for m, v in by_mol.items()}

    # ---------------------------------------------------------------- 3. split
    np_mols = np.unique(mol_of[LIB == "enveda-np-examples"])
    tims_mols = np.setdiff1d(np.unique(mol_of[LIB == "enveda-180"]), np_mols)
    tims_hold = (
        rng.choice(tims_mols, min(1500, len(tims_mols)), replace=False)
        if len(tims_mols)
        else np.array([], int)
    )
    hold = np.union1d(np_mols, tims_hold)
    train_ids = np.setdiff1d(np.arange(len(keys)), hold)
    log("holdout np", len(np_mols), "tims", len(tims_hold), "train mols", len(train_ids))


    def hard_pools(ids, pool_ids, count):
        """same formula first, then closest mass, drawn from pool_ids."""
        groups = collections.defaultdict(list)
        for j in pool_ids:
            groups[FORM[j]].append(int(j))
        order = pool_ids[np.argsort(MASS[pool_ids], kind="stable")]
        ms = MASS[order]
        out = {}
        for i in ids:
            same = [j for j in groups[FORM[i]] if j != i]
            if len(same) > count:
                same = list(rng.choice(same, count, replace=False))
            p = int(np.searchsorted(ms, MASS[i]))
            near = order[max(0, p - count) : p + count + 1]
            near = near[np.argsort(np.abs(MASS[near] - MASS[i]), kind="stable")]
            seen = {int(i)}
            o = []
            for j in list(same) + near.tolist():
                if j not in seen:
                    seen.add(j)
                    o.append(j)
                if len(o) >= count:
                    break
            out[int(i)] = np.asarray(o if o else [int(pool_ids[0])], np.int64)
        return out


    pools = hard_pools(train_ids, train_ids, 128)
    all_ids = np.arange(len(keys))
    val_sets = {
        g: {int(i): np.r_[i, v] for i, v in hard_pools(ids, all_ids, 127).items()}
        for g, ids in (("np", np_mols), ("tims", tims_hold))
    }
    nsame = (
        np.mean([np.sum(FORM[v[1:]] == FORM[v[0]]) for v in val_sets["np"].values()])
        if len(np_mols)
        else 0
    )
    log("val sets built; mean same-formula decoys (np):", round(float(nsame), 1))

    # ---------------------------------------------------------------- 4. model
    CFG = dict(
        nb=int(FP.shape[1]),
        ndesc=int(DESC.shape[1]),
        nmeta=int(M.shape[1]),
        width=256,
        heads=8,
        layers=4,
        emb=256,
        dropout=0.15,
        fp_dropout=0.1,
    )
    TEMP, FPW = 0.1, 2.0
    net = SpecMol(**CFG).to(dev)
    log("params", sum(p.numel() for p in net.parameters()) / 1e6, "M")
    counts = FP[train_ids].sum(0).astype(np.float64)
    pos_weight = torch.tensor(
        np.clip((len(train_ids) - counts) / (counts + 1), 1, 20),
        device=dev,
        dtype=torch.float32,
    )
    FPt = torch.from_numpy(FP)  # cpu uint8
    DESCt = torch.from_numpy(DESC)  # cpu float32
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    budget = args.hours * 3600 - (time.monotonic() - T0) - min(600, 0.1 * args.hours * 3600)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


    def tens(rows, augment=False):
        x = torch.from_numpy(X[rows]).to(dev)
        if augment:
            it = x[..., 1] * torch.exp(0.1 * torch.randn_like(x[..., 1]))
            it = torch.where(x[..., 1] > 0, it, torch.zeros_like(it))
            x[..., 1] = it / it.amax(1, keepdim=True).clamp_min(1e-8)
            x[..., 0] = torch.where(
                x[..., 0] > 0,
                x[..., 0] * (1 + 3e-6 * torch.randn_like(x[..., 0])),
                x[..., 0],
            )
        return (
            x,
            torch.from_numpy(L[rows]).to(dev),
            torch.from_numpy(M[rows]).to(dev),
            torch.from_numpy(A[rows]).to(dev),
        )


    @torch.inference_mode()
    def evaluate(sets):
        net.eval()
        rr = []
        for i, ids in sets.items():
            rows = by_mol[i]
            if len(rows) > 64:
                rows = rows[:64]
            z, p = net.encode_spectra(*tens(rows))
            z, p = z.mean(0), p.mean(0)
            f = FPt[ids].to(dev).float()
            dc = DESCt[ids].to(dev).float()
            s = (
                (net.encode_molecules(f, dc) @ z / TEMP + FPW * (f @ p) / CFG["nb"])
                .float()
                .cpu()
                .numpy()
            )
            rank = 1 + int(np.sum(s[1:] >= s[0]))
            rr.append(1 / rank if rank <= 25 else 0.0)
        net.train()
        return float(np.mean(rr)) if rr else float("nan")


    def save(tag):
        d = OUT / "casmi26-spec2mol-r"
        d.mkdir(exist_ok=True)
        torch.save(
            dict(cfg=CFG, model={k: v.detach().cpu() for k, v in net.state_dict().items()}),
            d / f"{tag}.pt",
        )


    total_steps = 10**9
    warm = 2000
    hist = []
    best = -1
    step = 0
    tstart = time.monotonic()
    losses = []
    while True:
        el = time.monotonic() - tstart
        if el > budget:
            break
        frac = el / budget
        lr = (
            3e-4
            * min(1, (step + 1) / warm)
            * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        )
        for g in opt.param_groups:
            g["lr"] = lr
        bid = rng.choice(train_ids, args.batch, replace=False)
        rows = np.array(
            [
                rng.choice(tims_rows[i])
                if len(tims_rows[i]) and rng.random() < 0.5
                else rng.choice(by_mol[i])
                for i in bid
            ]
        )
        neg = np.stack(
            [
                rng.choice(pools[int(i)], args.negs, replace=len(pools[int(i)]) < args.negs)
                for i in bid
            ]
        )
        # mask negatives that are in-batch positives, and repeated negatives within a row
        neg = np.sort(neg, 1)
        first = np.ones_like(neg, bool)
        first[:, 1:] = neg[:, 1:] != neg[:, :-1]
        dup = np.isin(neg, bid) | ~first
        f = FPt[bid].to(dev).float()
        d = DESCt[bid].to(dev).float()
        nf = FPt[neg.reshape(-1)].to(dev).float()
        nd = DESCt[neg.reshape(-1)].to(dev).float()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            z, pred, desc_pred = net.encode_spectra(*tens(rows, augment=True), return_desc=True)
            m = net.encode_molecules(f, d)
            nm = net.encode_molecules(nf, nd).view(len(bid), args.negs, -1)
            pos = z @ m.T / TEMP
            negl = torch.einsum("bd,bkd->bk", z, nm) / TEMP
        pos, negl, pred, desc_pred = pos.float(), negl.float(), pred.float(), desc_pred.float()
        dmask = torch.from_numpy(dup).to(dev)
        negl = negl.masked_fill(dmask, float("-inf"))
        # the inference score is emb/T + FPW * fp.logit / nb, so train that combined ranking too
        fps = FPW * (pred @ f.T) / CFG["nb"]  # [query, candidate]
        nfs = (
            FPW
            * torch.einsum("bkn,bn->bk", nf.view(len(bid), args.negs, -1), pred)
            / CFG["nb"]
        )
        logits = torch.cat([pos, negl], 1)
        logits_comb = torch.cat([pos + fps, negl + nfs], 1)
        tgt = torch.arange(len(bid), device=dev)
        ret = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(pos.T, tgt))
        comb = F.cross_entropy(logits_comb, tgt)
        aux = F.binary_cross_entropy_with_logits(pred, f, pos_weight=pos_weight)
        desc_loss = F.smooth_l1_loss(desc_pred, d)
        loss = ret + 0.5 * comb + 0.5 * aux + 0.5 * desc_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach()))
        step += 1
        if step % args.eval_every == 0:
            r = dict(
                step=step,
                minutes=(time.monotonic() - T0) / 60,
                lr=lr,
                loss=float(np.mean(losses)),
                mrr_np=evaluate(val_sets["np"]),
                mrr_tims=evaluate(val_sets["tims"]),
            )
            losses = []
            hist.append(r)
            log(r)
            score = np.nanmean([r["mrr_np"], r["mrr_tims"]])
            save("last")
            if score > best:
                best = score
                save("spec2mol_r")
                log("  new best", round(best, 4))
            (OUT / "history.json").write_text(json.dumps(hist, indent=1))
    r = dict(
        step=step,
        minutes=(time.monotonic() - T0) / 60,
        mrr_np=evaluate(val_sets["np"]),
        mrr_tims=evaluate(val_sets["tims"]),
    )
    hist.append(r)
    log("final", r)
    save("last")
    if np.nanmean([r["mrr_np"], r["mrr_tims"]]) > best:
        save("spec2mol_r")
    (OUT / "history.json").write_text(json.dumps(hist, indent=1))
    import shutil

    for fn in (
        "spec2mol_r_model.py",
        "spec2mol_r_spectrum.py",
        "spec2mol_r_features.py",
        "train_spec2mol_r.py",
    ):
        shutil.copy(HERE / fn, OUT / "casmi26-spec2mol-r" / fn)
    log("done")


if __name__ == "__main__":
    main()
