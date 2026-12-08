"""Captain's spec2mol_r revision: bounded training, matching descriptor-aware inference.

Usage: python train_spec2mol_r.py TRAIN_PARQUET OUT_DIR [--hours 1.5]
Holdout: enveda-np-examples identities + up to 1500 enveda-180 identities.
Use the generated kernel wrapper for a hard 5400-second subprocess deadline.
"""
import argparse
import collections
import json
import math
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_model import SpecMol
from spec2mol_r_inference import CONTRACT, TEMPERATURE, FP_WEIGHT, candidate_scores
from spec2mol_r_training import training_loss, MRRStopper
from muon import build_optimizer, QKClip


def _fp(smi):
    # Top-level worker is picklable under multiprocessing spawn; no training on import.
    res = FEAT.structure_features(smi)
    if res is None:
        return None, None, float('nan')
    fp, desc = res
    return fp, desc, float(desc[0]) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('train')
    ap.add_argument('out')
    ap.add_argument('--hours', type=float, default=1.5)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--min-delta', type=float, default=.005)
    ap.add_argument('--max-rows', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--negs', type=int, default=32)
    ap.add_argument('--eval-every', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--seed', type=int, default=20261123)
    args = ap.parse_args()
    if not math.isfinite(args.hours) or not 0 < args.hours <= 1.5:
        ap.error('--hours must be positive and at most 1.5')
    if args.batch < 2 or args.negs < 1 or args.eval_every < 1 or args.workers < 1:
        ap.error('batch >= 2, negs >= 1, eval-every >= 1 and workers >= 1 required')
    stopper = MRRStopper(args.patience, args.min_delta)
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    log = lambda *a: print(f'[{(time.monotonic() - start) / 60:6.1f}m]', *a, flush=True)

    # 1. Spectra: identical filtering, instrument features and tims-biased sampling.
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct',
            'ionization_mode', 'instrument_type', 'ingest_lib', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
    xs, lengths, metas, adducts, row_keys, libs, tims = [], [], [], [], [], [], []
    smiles_of, formula_of = {}, {}
    seen_rows = 0
    for batch in pq.ParquetFile(args.train).iter_batches(batch_size=65536, columns=cols):
        d = batch.to_pydict()
        for i in range(batch.num_rows):
            add = d['adduct'][i]
            if add not in SPEC.ADDUCTS:
                continue
            s = SPEC.spectrum(d['ms2_mzs'][i], d['ms2_normalized_intensities'][i],
                              d['precursor_mz'][i], add, d['ionization_mode'][i],
                              d['collision_energy_ev'][i], d['instrument_type'][i])
            if s is None or s[1] < 3:
                continue
            k = d['inchikey14'][i]
            xs.append(s[0].astype(np.float32)); lengths.append(s[1])
            metas.append(s[2]); adducts.append(s[3]); row_keys.append(k)
            libs.append(d['ingest_lib'][i]); tims.append(d['instrument_type'][i] == 'timsTOF')
            if k not in smiles_of:
                smiles_of[k] = d['normalized_smiles'][i]
                formula_of[k] = d['molecular_formula'][i]
        seen_rows += batch.num_rows
        log('rows', seen_rows, 'kept', len(row_keys))
        if args.max_rows and seen_rows >= args.max_rows:
            break
    if not xs:
        raise ValueError('No valid spectra')
    X, L, M, A = np.stack(xs), np.asarray(lengths, np.int64), np.stack(metas), np.asarray(adducts, np.int64)
    LIB, TIMS = np.asarray(libs), np.asarray(tims)

    # 2. Molecules: binary bits, 24 descriptors and descriptor-derived exact mass.
    keys = sorted(smiles_of)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            res = pool.map(_fp, [smiles_of[k] for k in keys], chunksize=512)
    else:
        res = [_fp(smiles_of[k]) for k in keys]
    good = [i for i, (fp, desc, mw) in enumerate(res) if fp is not None and np.isfinite(mw)]
    if not good:
        raise ValueError('No valid molecular features')
    keys = [keys[i] for i in good]
    FP = np.stack([res[i][0] for i in good]).astype(np.uint8)
    DESC = np.stack([res[i][1] for i in good]).astype(np.float32)
    MASS = np.array([res[i][2] for i in good])
    FORM = np.array([formula_of[k] for k in keys])
    kidx = {k: i for i, k in enumerate(keys)}
    mol_of = np.array([kidx.get(k, -1) for k in row_keys])
    ok = mol_of >= 0
    X, L, M, A, LIB, TIMS, mol_of = X[ok], L[ok], M[ok], A[ok], LIB[ok], TIMS[ok], mol_of[ok]
    by_mol = collections.defaultdict(list)
    for row, mol in enumerate(mol_of):
        by_mol[mol].append(row)
    by_mol = {mol: np.asarray(rows) for mol, rows in by_mol.items()}
    tims_rows = {mol: rows[TIMS[rows]] for mol, rows in by_mol.items()}
    log('spectra', len(mol_of), 'molecules', len(keys), 'nb', FP.shape[1])

    # 3. Keep captain's identity split and same-formula / near-mass hard pools.
    np_mols = np.unique(mol_of[LIB == 'enveda-np-examples'])
    tims_mols = np.setdiff1d(np.unique(mol_of[LIB == 'enveda-180']), np_mols)
    tims_hold = rng.choice(tims_mols, min(1500, len(tims_mols)), replace=False) if len(tims_mols) else np.array([], int)
    hold = np.union1d(np_mols, tims_hold)
    train_ids = np.setdiff1d(np.arange(len(keys)), hold)
    if len(train_ids) < args.batch:
        raise ValueError(f'Need at least {args.batch} training molecules after holdout; got {len(train_ids)}')
    log('holdout np', len(np_mols), 'tims', len(tims_hold), 'train mols', len(train_ids))

    def hard_pools(ids, pool_ids, count):
        groups = collections.defaultdict(list)
        for j in pool_ids:
            groups[FORM[j]].append(int(j))
        order = pool_ids[np.argsort(MASS[pool_ids], kind='stable')]
        ms = MASS[order]
        pools = {}
        for i in ids:
            same = [j for j in groups[FORM[i]] if j != i]
            if len(same) > count:
                same = list(rng.choice(same, count, replace=False))
            p = int(np.searchsorted(ms, MASS[i]))
            near = order[max(0, p-count):p+count+1]
            near = near[np.argsort(np.abs(MASS[near]-MASS[i]), kind='stable')]
            seen, selected = {int(i)}, []
            for j in list(same) + near.tolist():
                if j not in seen:
                    seen.add(j); selected.append(j)
                if len(selected) >= count:
                    break
            pools[int(i)] = np.asarray(selected if selected else [int(pool_ids[0])], np.int64)
        return pools

    pools = hard_pools(train_ids, train_ids, 128)
    all_ids = np.arange(len(keys))
    val_sets = {g: {int(i): np.r_[i, v] for i, v in hard_pools(ids, all_ids, 127).items()}
                for g, ids in [('np', np_mols), ('tims', tims_hold)]}
    if not any(len(tims_rows[i]) for sets in val_sets.values() for i in sets):
        raise ValueError('No timsTOF holdout spectra; cannot select checkpoints by MRR')

    # 4. Captain architecture, full Muon (standing rule), AMP and original objective.
    cfg = dict(nb=int(FP.shape[1]), ndesc=int(DESC.shape[1]), nmeta=int(M.shape[1]),
               width=256, heads=8, layers=4, emb=256, dropout=.15, fp_dropout=.1,
               nfreq=20, npair_freq=12, nadd=len(SPEC.ADDUCTS)+1, ffn_dim=640)
    net = SpecMol(**cfg).to(dev)
    log('params', sum(p.numel() for p in net.parameters()) / 1e6, 'M')
    counts = FP[train_ids].sum(0).astype(np.float64)
    pos_weight = torch.tensor(np.clip((len(train_ids)-counts)/(counts+1), 1, 20), device=dev, dtype=torch.float32)
    FPt, DESCt = torch.from_numpy(FP), torch.from_numpy(DESC)
    opt = build_optimizer(net, lr=3e-4, wd=.01, fused=dev.type == 'cuda')
    qk = QKClip(net, tau=100., alpha=.5)
    qk_stats = dict(heads_clipped=0, probes=0, max_logit_seen=None)
    optimizer_contract = dict(name='Muon-Moonlight-NorMuon-PolarExpress-QKClip',
                              routing='all Linear 2D weights; AdamW only embeddings/bias/norm/CLS/scalars',
                              lr_peak=3e-4, weight_decay=.01, momentum=.95, nesterov=True,
                              polar_steps=5, normuon_beta2=.95, normuon_eps=1e-8,
                              adamw_betas=[.9, .999], qk_tau=100., qk_every=25,
                              muon_matrices=len(opt.param_groups[0]['params']),
                              adamw_tensors=sum(len(g['params']) for g in opt.param_groups[1:]))
    log('optimizer', optimizer_contract)
    budget = args.hours * 3600 - (time.monotonic()-start) - min(600, .1*args.hours*3600)
    if budget <= 0:
        raise TimeoutError('Preparation exhausted the training budget')
    use_amp = dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    def tens(rows, augment=False):
        x = torch.from_numpy(X[rows]).to(dev)
        if augment:
            it = x[..., 1] * torch.exp(.1*torch.randn_like(x[..., 1]))
            it = torch.where(x[..., 1] > 0, it, torch.zeros_like(it))
            x[..., 1] = it / it.amax(1, keepdim=True).clamp_min(1e-8)
            x[..., 0] = torch.where(x[..., 0] > 0, x[..., 0]*(1+3e-6*torch.randn_like(x[..., 0])), x[..., 0])
        return x, torch.from_numpy(L[rows]).to(dev), torch.from_numpy(M[rows]).to(dev), torch.from_numpy(A[rows]).to(dev)

    @torch.inference_mode()
    def evaluate(sets):
        net.eval()
        rr = []
        for i, ids in sets.items():
            rows = tims_rows[i][:64]
            if not len(rows):
                continue
            z, p = net.encode_spectra(*tens(rows))
            f, dc = FPt[ids].to(dev).float(), DESCt[ids].to(dev).float()
            scores = candidate_scores(net, f, dc, z.mean(0), p.mean(0)).float().cpu().numpy()
            rank = 1 + int(np.sum(scores[1:] >= scores[0]))
            rr.append(1/rank if rank <= 25 else 0.)
        net.train()
        return float(np.mean(rr)) if rr else float('nan')

    model_out = out / 'casmi26-spec2mol-r'
    model_out.mkdir(exist_ok=True)
    # Export sources before training as well, so a hard timeout cannot strand a best checkpoint.
    for source in HERE.glob('*.py'):
        shutil.copy(source, model_out / source.name)

    def save(tag):
        torch.save(dict(contract=CONTRACT, cfg=cfg, optimizer_contract=optimizer_contract,
                        qk_clip=dict(qk_stats),
                        scoring=dict(temperature=TEMPERATURE, fp_weight=FP_WEIGHT, pooling='mean'),
                        model={k: v.detach().cpu() for k, v in net.state_dict().items()}),
                   model_out / f'{tag}.pt')

    warm, step, hist, losses = 2000, 0, [], []
    tstart = time.monotonic()
    stop_reason = 'time_budget'
    while time.monotonic()-tstart < budget:
        frac = (time.monotonic()-tstart)/budget
        lr = 3e-4 * min(1, (step+1)/warm) * (.5*(1+math.cos(math.pi*frac))*.95+.05)
        for group in opt.param_groups:
            group['lr'] = lr
        bid = rng.choice(train_ids, args.batch, replace=False)
        rows = np.array([rng.choice(tims_rows[i]) if len(tims_rows[i]) and rng.random() < .5
                         else rng.choice(by_mol[i]) for i in bid])
        neg = np.stack([rng.choice(pools[int(i)], args.negs, replace=len(pools[int(i)]) < args.negs) for i in bid])
        neg = np.sort(neg, 1)
        first = np.ones_like(neg, bool)
        first[:, 1:] = neg[:, 1:] != neg[:, :-1]
        dup = np.isin(neg, bid) | ~first
        f, desc = FPt[bid].to(dev).float(), DESCt[bid].to(dev).float()
        nf, nd = FPt[neg.reshape(-1)].to(dev).float(), DESCt[neg.reshape(-1)].to(dev).float()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            z, pred, dp = net.encode_spectra(*tens(rows, augment=True), return_desc=True)
            m = net.encode_molecules(f, desc)
            nm = net.encode_molecules(nf, nd).view(len(bid), args.negs, -1)
        loss = training_loss(z, pred, dp, m, nm, f, desc, nf.view(len(bid), args.negs, -1),
                             torch.from_numpy(dup).to(dev), pos_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt); scaler.update()
        losses.append(float(loss.detach()))
        step += 1
        if step % 25 == 0:
            clipped, top = qk.clip(qk.probe(*tens(rows[:32])))
            qk_stats['heads_clipped'] += clipped
            qk_stats['probes'] += 1
            qk_stats['max_logit_seen'] = top if qk_stats['max_logit_seen'] is None else max(qk_stats['max_logit_seen'], top)
        if step % args.eval_every == 0:
            r = dict(step=step, minutes=(time.monotonic()-start)/60, lr=lr,
                     loss=float(np.mean(losses)), mrr_np=evaluate(val_sets['np']), mrr_tims=evaluate(val_sets['tims']))
            losses = []
            improved, stop = stopper.update(float(np.nanmean([r['mrr_np'], r['mrr_tims']])))
            r['patience_bad'] = stopper.bad
            hist.append(r); log(r); save('last')
            if improved:
                save('spec2mol_r'); log('new best', stopper.best)
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
            if stop:
                stop_reason = 'patience'
                break
    r = dict(step=step, minutes=(time.monotonic()-start)/60,
             mrr_np=evaluate(val_sets['np']), mrr_tims=evaluate(val_sets['tims']), reason=stop_reason)
    hist.append(r); log('final', r); save('last')
    improved, _ = stopper.update(float(np.nanmean([r['mrr_np'], r['mrr_tims']])))
    if improved:
        save('spec2mol_r')
    (out / 'history.json').write_text(json.dumps(hist, indent=1))
    log('done')


if __name__ == '__main__':
    main()
