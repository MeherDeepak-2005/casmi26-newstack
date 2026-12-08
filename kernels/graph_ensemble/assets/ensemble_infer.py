"""Speed-optimized 3-model ensemble inference (Spec2Mol-R + Graph-d5 + Graph-d7).

Optimizations vs baseline per-query scoring:
1. Unique SMILES deduplication across the entire submission (encode each candidate once).
2. Single-pass parallel CPU RDKit featurization (shared MolFromSmiles -> old_fp + graph + desc).
3. Single-pass spectrum peak extraction + batched GPU spectrum encoding for all queries.
4. Atom-count-sorted, atom-budgeted GPU graph batches under fp16 autocast.
5. Vectorized GPU matrix/index scoring and leader-safe RRF + z-score fusion.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_WORKER_STATE: dict = {}


def _load_isolated_module(alias: str, path: Path):
    """Import module under a unique sys.modules alias so v1/graph names never collide."""
    spec = importlib.util.spec_from_file_location(alias, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_graph_dir(assets: Path) -> Path:
    return assets / 'graph_src' if (assets / 'graph_src').is_dir() else assets


def _resolve_old_file(assets: Path, stem: str) -> Path:
    p1 = assets / f'old_specmol_{stem}.py'
    return p1 if p1.is_file() else assets / f'old_src/spec2mol_r_{stem}.py'


def _init_worker(assets_dir_str: str):
    """Initialize RDKit + feature extractors once per worker process."""
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    assets = Path(assets_dir_str)
    gdir = str(_resolve_graph_dir(assets))
    if gdir not in sys.path:
        sys.path.insert(0, gdir)
    import spec2mol_r_features as g_feat
    from spec2mol_r_graph import molecule_graph
    old_feat = _load_isolated_module('_ens_old_features', _resolve_old_file(assets, 'features'))
    _WORKER_STATE['g_feat'] = g_feat
    _WORKER_STATE['molecule_graph'] = molecule_graph
    _WORKER_STATE['old_feat'] = old_feat


def _featurize_batch(smiles_list: list[str]):
    """Featurize a chunk of unique SMILES into (graph, g_fp, g_desc, old_fp) or None."""
    g_feat = _WORKER_STATE['g_feat']
    mol_graph = _WORKER_STATE['molecule_graph']
    old_feat = _WORKER_STATE['old_feat']
    out = []
    for smi in smiles_list:
        g = mol_graph(smi)
        gf = g_feat.structure_features(smi)
        ofp = old_feat.structure_fp(smi)
        if g is None or gf is None or ofp is None:
            out.append(None)
        else:
            out.append((g, gf[0], gf[1], ofp))
    return out


def _featurize_candidates(unique_smiles: list[str], assets: Path, workers: int) -> list:
    """Parallel CPU featurization with fork on POSIX when profitable, else local."""
    if not unique_smiles:
        return []
    if workers > 1 and len(unique_smiles) >= 64:
        chunk_size = max(16, (len(unique_smiles) + workers * 4 - 1) // (workers * 4))
        chunks = [unique_smiles[i:i + chunk_size] for i in range(0, len(unique_smiles), chunk_size)]
        try:
            ctx = mp.get_context('fork')
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(str(assets),),
            ) as pool:
                results = []
                for chunk_out in pool.map(_featurize_batch, chunks):
                    results.extend(chunk_out)
                return results
        except Exception:
            pass
    _init_worker(str(assets))
    return _featurize_batch(unique_smiles)


def _znorm(arr: np.ndarray) -> np.ndarray:
    """Standardize candidate scores within one query shortlist."""
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    sd = float(arr.std())
    return (arr - float(arr.mean())) / (sd if sd > 1e-8 else 1.0)


def _rrf_ranks(scores: np.ndarray, weight: float, offset: float = 3.0) -> list[int]:
    """Reciprocal-rank fusion of current shortlist indices [0..n-1] with external score."""
    n = len(scores)
    if weight == 0.0 or n <= 1:
        return list(range(n))
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind='stable')
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(1, n + 1, dtype=np.float64)
    fused = 1.0 / (offset + np.arange(1, n + 1, dtype=np.float64)) + weight / (offset + rank)
    return [int(i) for i in np.argsort(-fused, kind='stable')]


def _leader_safe_order(
    ens_scores: np.ndarray,
    w_top: float = 0.25,
    w_mid: float = 0.75,
    rrf_k: float = 3.0,
    z_tie: float = 0.05,
    lock_top1: bool = False,
) -> list[int]:
    """Conservative Rank-1 protection + strong RRF/z-score reordering for Ranks 2..N."""
    n = len(ens_scores)
    if n <= 1:
        return list(range(n))
    lead = 0 if lock_top1 else _rrf_ranks(ens_scores, w_top, rrf_k)[0]
    order_ens = np.argsort(-ens_scores, kind='stable')
    rank_ens = np.empty(n, dtype=np.float64)
    rank_ens[order_ens] = np.arange(1, n + 1, dtype=np.float64)
    fused = (
        1.0 / (rrf_k + np.arange(1, n + 1, dtype=np.float64))
        + w_mid / (rrf_k + rank_ens)
        + z_tie * _znorm(ens_scores)
    )
    mid_order = [int(i) for i in np.argsort(-fused, kind='stable')]
    return [lead] + [i for i in mid_order if i != lead]


def _parse_all_spectra(test_df: pd.DataFrame, g_spec, old_spec):
    """Single-pass spectrum extraction producing aligned old(nmeta=8) & graph(nmeta=12) rows."""
    mids, gx, gl, gm, ga, om = [], [], [], [], [], []
    inst_col = test_df['instrument_type'] if 'instrument_type' in test_df.columns else ['timsTOF'] * len(test_df)
    for row, inst in zip(test_df.itertuples(index=False), inst_col):
        p = g_spec.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz)
        if p is None:
            continue
        x, n_pk = p
        g_meta, g_aid = g_spec.meta(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev, inst, n_pk)
        o_meta, _ = old_spec.meta(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
        mids.append(str(row.molecule_id))
        gx.append(x)
        gl.append(n_pk)
        gm.append(g_meta)
        ga.append(g_aid)
        om.append(o_meta)
    if not mids:
        return [], None
    return mids, (
        np.stack(gx).astype(np.float32),
        np.asarray(gl, dtype=np.int64),
        np.stack(gm).astype(np.float32),
        np.asarray(ga, dtype=np.int64),
        np.stack(om).astype(np.float32),
    )


@torch.inference_mode()
def rerank_submission(
    submission_path: Path,
    test_path: Path,
    assets_dir: Path,
    out_path: Path | None = None,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    w_top: float = 0.25,
    w_mid: float = 0.75,
    rrf_k: float = 3.0,
    lock_top1: bool = False,
    direct_hits: dict[str, float] | None = None,
    direct_lock_tau: float = 0.80,
    workers: int | None = None,
    max_atoms: int = 32768,
    max_graphs: int = 256,
    spec_batch: int = 256,
) -> dict:
    """Score deduplicated candidates across (old, graph_d7, graph_d5) and rerank safely."""
    t0 = time.monotonic()
    assets = Path(assets_dir)
    sub_path = Path(submission_path)
    dst_path = Path(out_path) if out_path is not None else sub_path
    orig_bytes = sub_path.read_bytes()

    w_old, w_d7, w_d5 = weights
    frame = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    test_df = pd.read_parquet(test_path)

    gdir = str(_resolve_graph_dir(assets))
    if gdir not in sys.path:
        sys.path.insert(0, gdir)
    import spec2mol_r_spectrum as g_spec
    from spec2mol_r_graph import batch_graphs
    from spec2mol_r_graph_inference import load_graph_model
    old_spec = _load_isolated_module('_ens_old_spectrum', _resolve_old_file(assets, 'spectrum'))
    old_model_mod = _load_isolated_module('_ens_old_model', _resolve_old_file(assets, 'model'))

    # 1. Deduplicate candidate SMILES once globally.
    row_cands: list[list[str]] = []
    unique_map: dict[str, int] = {}
    unique_smiles: list[str] = []
    for s in frame['smiles']:
        cands = [x for x in str(s).split(';') if x]
        row_cands.append(cands)
        for smi in cands:
            if smi not in unique_map:
                unique_map[smi] = len(unique_smiles)
                unique_smiles.append(smi)

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    t_feat0 = time.monotonic()
    feats = _featurize_candidates(unique_smiles, assets, n_workers)
    t_feat = time.monotonic() - t_feat0

    valid_idx = [i for i, f in enumerate(feats) if f is not None]
    unreadable = len(unique_smiles) - len(valid_idx)
    if not valid_idx:
        return dict(status='skipped', reason='no_valid_candidates', seconds=round(time.monotonic() - t0, 2))

    # 2. Parse all test spectra once and encode in GPU batches.
    t_spec0 = time.monotonic()
    mids_spec, spec_pack = _parse_all_spectra(test_df, g_spec, old_spec)
    if spec_pack is None:
        return dict(status='skipped', reason='no_valid_spectra', seconds=round(time.monotonic() - t0, 2))
    gx, gl, gm, ga, om = spec_pack

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = dev.type == 'cuda'
    if use_amp:
        torch.set_float32_matmul_precision('high')

    ck_old = torch.load(assets / 'spec2mol_r.pt', map_location=dev, weights_only=True)
    m_old = old_model_mod.SpecMol(**ck_old['cfg']).to(dev).eval()
    m_old.load_state_dict(ck_old['model'], strict=True)
    m_d5 = load_graph_model(assets / 'graph_d5.pt', device=dev)
    m_d7 = load_graph_model(assets / 'graph_d7.pt', device=dev)

    gx_t = torch.from_numpy(gx).to(dev)
    gl_t = torch.from_numpy(gl).to(dev)
    gm_t = torch.from_numpy(gm).to(dev)
    ga_t = torch.from_numpy(ga).to(dev)
    om_t = torch.from_numpy(om).to(dev)

    z_old_all, l_old_all = [], []
    z_d5_all, l_d5_all = [], []
    z_d7_all, l_d7_all = [], []
    for start in range(0, len(mids_spec), spec_batch):
        sl = slice(start, start + spec_batch)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            zo, lo = m_old.encode_spectra(gx_t[sl], gl_t[sl], om_t[sl], ga_t[sl])
            z5, l5 = m_d5.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
            z7, l7 = m_d7.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
        z_old_all.append(zo.float()); l_old_all.append(lo.float())
        z_d5_all.append(z5.float());  l_d5_all.append(l5.float())
        z_d7_all.append(z7.float());  l_d7_all.append(l7.float())
    z_old_all = torch.cat(z_old_all); l_old_all = torch.cat(l_old_all)
    z_d5_all = torch.cat(z_d5_all);   l_d5_all = torch.cat(l_d5_all)
    z_d7_all = torch.cat(z_d7_all);   l_d7_all = torch.cat(l_d7_all)
    del gx_t, gl_t, gm_t, ga_t, om_t

    rows_by_mid: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids_spec):
        rows_by_mid.setdefault(mid, []).append(idx)
    t_spec = time.monotonic() - t_spec0

    # 3. Encode deduplicated valid molecules once (atom-count-sorted & budgeted for graphs).
    t_mol0 = time.monotonic()
    n_valid = len(valid_idx)
    valid_pos = {u_i: pos for pos, u_i in enumerate(valid_idx)}
    g_fp = torch.from_numpy(np.stack([feats[i][1] for i in valid_idx])).to(dev, dtype=torch.float32)
    g_desc = torch.from_numpy(np.stack([feats[i][2] for i in valid_idx])).to(dev, dtype=torch.float32)
    old_fp = torch.from_numpy(np.stack([feats[i][3] for i in valid_idx])).to(dev, dtype=torch.float32)
    nb_old = float(old_fp.shape[1])
    nb_graph = float(g_fp.shape[1])

    emb_old = torch.empty((n_valid, ck_old['cfg']['emb']), device=dev, dtype=torch.float32)
    for start in range(0, n_valid, 1024):
        sl = slice(start, start + 1024)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            emb_old[sl] = m_old.encode_molecules(old_fp[sl]).float()

    # Sort by atom count for balanced GPU graph batches.
    atom_sorted = sorted(range(n_valid), key=lambda pos: len(feats[valid_idx[pos]][0].atoms), reverse=True)
    emb_d5 = torch.empty((n_valid, m_d5.cfg['emb']), device=dev, dtype=torch.float32)
    emb_d7 = torch.empty((n_valid, m_d7.cfg['emb']), device=dev, dtype=torch.float32)
    chunks, chunk, atoms = [], [], 0
    for pos in atom_sorted:
        sz = len(feats[valid_idx[pos]][0].atoms)
        if chunk and (atoms + sz > max_atoms or len(chunk) >= max_graphs):
            chunks.append(chunk)
            chunk, atoms = [], 0
        chunk.append(pos)
        atoms += sz
    if chunk:
        chunks.append(chunk)
    for ch in chunks:
        pos_t = torch.as_tensor(ch, device=dev, dtype=torch.long)
        gb = batch_graphs([feats[valid_idx[p]][0] for p in ch], dev)
        dc = g_desc[pos_t]
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            emb_d5[pos_t] = m_d5.encode_molecules(gb, dc).float()
            emb_d7[pos_t] = m_d7.encode_molecules(gb, dc).float()
    t_mol = time.monotonic() - t_mol0

    # 4. Score each query shortlist via vectorized GPU gathers + blend.
    t_rank0 = time.monotonic()
    new_smiles_col: list[str] = []
    changed = 0
    changed_top1 = 0
    locked_by_direct = 0
    scored_mols = 0

    for mid, orig_str, cands in zip(frame['molecule_id'], frame['smiles'], row_cands):
        s_rows = rows_by_mid.get(str(mid))
        if not s_rows or len(cands) < 2:
            new_smiles_col.append(orig_str)
            continue
        pos_list = [valid_pos.get(unique_map[s], -1) for s in cands]
        ok_mask = [p >= 0 for p in pos_list]
        if not any(ok_mask):
            new_smiles_col.append(orig_str)
            continue

        scored_mols += 1
        ok_pos = torch.as_tensor([p for p in pos_list if p >= 0], device=dev, dtype=torch.long)
        sr_t = torch.as_tensor(s_rows, device=dev, dtype=torch.long)

        zo, lo = z_old_all[sr_t].mean(0), l_old_all[sr_t].mean(0)
        z5, l5 = z_d5_all[sr_t].mean(0), l_d5_all[sr_t].mean(0)
        z7, l7 = z_d7_all[sr_t].mean(0), l_d7_all[sr_t].mean(0)

        so = ((emb_old[ok_pos] @ zo) / 0.1 + 2.0 * (old_fp[ok_pos] @ lo) / nb_old).cpu().numpy()
        s5 = ((emb_d5[ok_pos] @ z5) / 0.1 + 2.0 * (g_fp[ok_pos] @ l5) / nb_graph).cpu().numpy()
        s7 = ((emb_d7[ok_pos] @ z7) / 0.1 + 2.0 * (g_fp[ok_pos] @ l7) / nb_graph).cpu().numpy()

        blend_ok = w_old * _znorm(so) + w_d7 * _znorm(s7) + w_d5 * _znorm(s5)
        full_scores = np.full(len(cands), float(blend_ok.min()) - 1.0, dtype=np.float64)
        k_ptr = 0
        for idx, is_ok in enumerate(ok_mask):
            if is_ok:
                full_scores[idx] = blend_ok[k_ptr]
                k_ptr += 1

        is_locked = lock_top1 or (direct_hits is not None and float(direct_hits.get(str(mid), 0.0)) >= direct_lock_tau)
        if is_locked and not lock_top1:
            locked_by_direct += 1
        perm = _leader_safe_order(full_scores, w_top=w_top, w_mid=w_mid, rrf_k=rrf_k, lock_top1=is_locked)
        reordered = [cands[i] for i in perm]
        if sorted(reordered) != sorted(cands):
            raise AssertionError(f'Candidate set mismatch on {mid}')
        if reordered != cands:
            changed += 1
            if reordered[0] != cands[0]:
                changed_top1 += 1
        new_smiles_col.append(';'.join(reordered))

    out_frame = frame.copy()
    out_frame['smiles'] = new_smiles_col
    assert out_frame['molecule_id'].tolist() == frame['molecule_id'].tolist()

    tmp_path = dst_path.with_name(dst_path.name + '.ens.tmp')
    try:
        out_frame.to_csv(tmp_path, index=False)
        check = pd.read_csv(tmp_path, dtype=str, keep_default_na=False)
        assert check.equals(out_frame), 'CSV round-trip check failed'
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if dst_path == sub_path:
            dst_path.write_bytes(orig_bytes)
        raise

    rep = dict(
        status='ok',
        device=str(dev),
        molecules=len(frame),
        scored=scored_mols,
        unique_smiles=len(unique_smiles),
        unreadable=unreadable,
        changed=changed,
        changed_top1=changed_top1,
        locked_by_direct=locked_by_direct,
        weights=list(weights),
        w_top=w_top,
        w_mid=w_mid,
        timings=dict(
            feat_s=round(t_feat, 3),
            spec_s=round(t_spec, 3),
            mol_s=round(t_mol, 3),
            rank_s=round(time.monotonic() - t_rank0, 3),
            total_s=round(time.monotonic() - t0, 3),
        ),
    )
    del m_old, m_d5, m_d7, g_fp, g_desc, old_fp, emb_old, emb_d5, emb_d7
    del z_old_all, l_old_all, z_d5_all, l_d5_all, z_d7_all, l_d7_all
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--assets', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--lock-top1', action='store_true')
    ap.add_argument('--w-top', type=float, default=0.25)
    ap.add_argument('--w-mid', type=float, default=0.75)
    ap.add_argument('--workers', type=int, default=None)
    args = ap.parse_args()
    rep = rerank_submission(
        args.submission,
        args.test,
        args.assets,
        out_path=args.out,
        w_top=args.w_top,
        w_mid=args.w_mid,
        lock_top1=args.lock_top1,
        workers=args.workers,
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
    main()
