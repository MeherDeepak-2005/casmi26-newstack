"""Surgical 3-model Graph + Spec2Mol-R hooks for the 0.521 v66ag pipeline.

Hooks:
1. run_upstream_isomer_rescue:
   Before Stage 7 locks the shortlist, scores outside-Top-25 candidates from
   e004_candidate_inputs.json + outsider_neural_features.parquet and rescues
   high-confidence same-formula Class-2 isomers into tail slots (18..25) or free slots.
2. rescore_analog_candidates:
   After Stage 4/analog_cands.json generation, re-scores all generated analogs
   (up to 200/molecule) with (Spec2Mol-R + Graph-d7 + Graph-d5), blending with
   LightGBM+FPNet while preserving per-molecule LightGBM mean/std calibration for
   AN2 and VT-agreement gates.
3. rerank_negative_blind_spots:
   After Stage 7 ICE+GL (H1N1), targets Stage 7's negative-mode blind spots
   ([M-H]-, [M+CH2O2-H]-, etc.) where GLACIER H1N1 has zero forward signal,
   leaving positive-only GLACIER-covered molecules untouched.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_MONO = dict(
    C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100,
    P=30.97376163, Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473,
    Si=27.9769265325, Se=79.9165213, Na=22.9897692809, K=38.96370668,
    B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778,
)
_E = 0.00054857990
_PROTON = _MONO['H'] - _E
_H2O = 2 * _MONO['H'] + _MONO['O']
_NH4 = _MONO['N'] + 4 * _MONO['H']
_FORMATE = _MONO['C'] + 2 * _MONO['H'] + 2 * _MONO['O']
_ACETATE = 2 * _MONO['C'] + 4 * _MONO['H'] + 2 * _MONO['O']
_ADDUCTS = {
    '[M+H]+': (1, 1, _PROTON),
    '[M+NH4]+': (1, 1, _NH4 - _E),
    '[M+Na]+': (1, 1, _MONO['Na'] - _E),
    '[M+K]+': (1, 1, _MONO['K'] - _E),
    '[M-H2O+H]+': (1, 1, _PROTON - _H2O),
    '[M-2H2O+H]+': (1, 1, _PROTON - 2 * _H2O),
    '[M+2H]2+': (1, 2, 2 * _PROTON),
    '[M]+': (1, 1, -_E),
    '[M-H2O]+': (1, 1, -_E - _H2O),
    '[M+CH3OH+H]+': (1, 1, _PROTON + _MONO['C'] + 4 * _MONO['H'] + _MONO['O']),
    '[M+CH3CN+H]+': (1, 1, _PROTON + 2 * _MONO['C'] + 3 * _MONO['H'] + _MONO['N']),
    '[M-H]-': (1, 1, -_PROTON),
    '[M-H2O-H]-': (1, 1, -_PROTON - _H2O),
    '[M+CH2O2-H]-': (1, 1, _FORMATE - _PROTON),
    '[M+HCOO]-': (1, 1, _FORMATE - _PROTON),
    '[M+C2H4O2-H]-': (1, 1, _ACETATE - _PROTON),
    '[M+Cl]-': (1, 1, _MONO['Cl'] + _E),
    '[M]-': (1, 1, _E),
    '[M-2H]-': (1, 2, -2 * _PROTON),
    '[M+Na-2H]-': (1, 1, _MONO['Na'] - 2 * _PROTON),
    '[2M+H]+': (2, 1, _PROTON),
    '[2M+Na]+': (2, 1, _MONO['Na'] - _E),
    '[2M+NH4]+': (2, 1, _NH4 - _E),
    '[2M+K]+': (2, 1, _MONO['K'] - _E),
    '[2M-H]-': (2, 1, -_PROTON),
    '[2M+CH2O2-H]-': (2, 1, _FORMATE - _PROTON),
    '[2M+C2H4O2-H]-': (2, 1, _ACETATE - _PROTON),
    '[2M+Na-2H]-': (2, 1, _MONO['Na'] - 2 * _PROTON),
    '[3M+H]+': (3, 1, _PROTON),
    '[3M-H]-': (3, 1, -_PROTON),
}

_W: dict = {}


def _load_isolated(alias: str, path: Path):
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


def _neutral_mass_arr(mzs: np.ndarray, adducts: np.ndarray) -> np.ndarray:
    out = np.full(len(mzs), np.nan, dtype=np.float64)
    for ad, (n, z, d) in _ADDUCTS.items():
        mask = adducts == ad
        if mask.any():
            out[mask] = (mzs[mask] * z - d) / n
    unmapped = ~np.isfinite(out)
    if unmapped.any():
        for idx in np.flatnonzero(unmapped):
            ad = str(adducts[idx])
            if ad.endswith('+'):
                out[idx] = mzs[idx] - _PROTON
            elif ad.endswith('-'):
                out[idx] = mzs[idx] + _PROTON
    return out


def _is_neg_spectrum(mode, adduct) -> bool:
    m = str(mode or '').strip().lower()
    if m.startswith('neg'):
        return True
    if m.startswith('pos'):
        return False
    return str(adduct or '').strip().endswith('-')


def _znorm(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    sd = float(arr.std())
    return (arr - float(arr.mean())) / (sd if sd > 1e-8 else 1.0)


def _leader_safe_order(scores: np.ndarray, w_top: float, w_mid: float, rrf_k: float = 3.0, lock_top1: bool = False) -> list[int]:
    """Reciprocal-rank fusion combining baseline order (0..n-1) with neural scores."""
    n = len(scores)
    if n <= 1:
        return list(range(n))
    n_order = np.argsort(-scores, kind='stable')
    n_rank = np.empty(n, dtype=np.float64)
    n_rank[n_order] = np.arange(1, n + 1, dtype=np.float64)
    b_rank = np.arange(1, n + 1, dtype=np.float64)

    if lock_top1:
        lead = 0
    else:
        top_score = (1.0 / (rrf_k + b_rank)) + (w_top / (rrf_k + n_rank))
        lead = int(np.argsort(-top_score, kind='stable')[0])

    mid_score = (1.0 / (rrf_k + b_rank)) + (w_mid / (rrf_k + n_rank))
    mid_order = [int(i) for i in np.argsort(-mid_score, kind='stable') if int(i) != lead]
    return [lead] + mid_order


def _init_worker(assets_dir_str: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    assets = Path(assets_dir_str)
    gdir = str(_resolve_graph_dir(assets))
    if gdir not in sys.path:
        sys.path.insert(0, gdir)
    import spec2mol_r_features as g_feat
    from spec2mol_r_graph import molecule_graph
    old_feat = _load_isolated('_ghook_old_features', _resolve_old_file(assets, 'features'))
    _W['Chem'] = Chem
    _W['Descriptors'] = Descriptors
    _W['rdMolDescriptors'] = rdMolDescriptors
    _W['g_feat'] = g_feat
    _W['molecule_graph'] = molecule_graph
    _W['old_feat'] = old_feat


def _featurize_chunk(smiles_list: list[str]):
    Chem = _W['Chem']
    Descriptors = _W['Descriptors']
    rdmd = _W['rdMolDescriptors']
    g_feat = _W['g_feat']
    mol_graph = _W['molecule_graph']
    old_feat = _W['old_feat']
    out = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                out.append(None)
                continue
            formula = rdmd.CalcMolFormula(mol)
            exact_mass = float(Descriptors.ExactMolWt(mol))
            Chem.RemoveStereochemistry(mol)
            ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:
            out.append(None)
            continue
        g = mol_graph(smi)
        gf = g_feat.structure_features(smi)
        ofp = old_feat.structure_fp(smi)
        if g is None or gf is None or ofp is None or not ik14:
            out.append(None)
        else:
            out.append((ik14, formula, exact_mass, g, gf[0], gf[1], ofp))
    return out


def _start_pool(assets: Path, workers: int | None) -> tuple[ProcessPoolExecutor | None, int]:
    """Fork CPU RDKit workers strictly BEFORE CUDA initialization."""
    n_workers = workers if workers is not None else min(4, os.cpu_count() or 1)
    if n_workers > 1:
        try:
            pool = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp.get_context('fork'),
                initializer=_init_worker,
                initargs=(str(assets),),
            )
            list(pool.map(_featurize_chunk, [[] for _ in range(n_workers)]))
            return pool, n_workers
        except Exception:
            pass
    return None, 1


def _run_featurize(smiles_list: list[str], pool: ProcessPoolExecutor | None, assets: Path, n_workers: int) -> list:
    if not smiles_list:
        return []
    if pool is not None and len(smiles_list) >= 64:
        chunk_sz = max(32, (len(smiles_list) + n_workers * 4 - 1) // (n_workers * 4))
        chunks = [smiles_list[i:i + chunk_sz] for i in range(0, len(smiles_list), chunk_sz)]
        out = []
        for ch in pool.map(_featurize_chunk, chunks):
            out.extend(ch)
        return out
    if not _W:
        _init_worker(str(assets))
    return _featurize_chunk(smiles_list)


def _quick_identity_mass(smiles_list: list[str]) -> dict[str, tuple[str, str, float]]:
    """Fast RDKit lookup of (ik14, formula, exact_mass) without full featurization."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    out: dict[str, tuple[str, str, float]] = {}
    for smi in smiles_list:
        if smi in out or not smi:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            fm = rdMolDescriptors.CalcMolFormula(mol)
            em = float(Descriptors.ExactMolWt(mol))
            Chem.RemoveStereochemistry(mol)
            ik = Chem.MolToInchiKey(mol)[:14]
            if ik:
                out[smi] = (ik, fm, em)
        except Exception:
            continue
    return out


class _EnsembleSession:
    """Loads 3 checkpoints on GPU/CPU, encodes spectra, and scores SMILES batches."""

    def __init__(
        self,
        assets: Path,
        test_df: pd.DataFrame,
        weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
        neg_only_spectra: bool = False,
        target_mids: set[str] | None = None,
        spec_batch: int = 256,
        max_atoms: int = 32768,
        max_graphs: int = 256,
    ):
        self.assets = Path(assets)
        self.weights = weights
        self.max_atoms = max_atoms
        self.max_graphs = max_graphs

        gdir = str(_resolve_graph_dir(self.assets))
        if gdir not in sys.path:
            sys.path.insert(0, gdir)
        import spec2mol_r_spectrum as g_spec
        from spec2mol_r_graph import batch_graphs
        from spec2mol_r_graph_inference import load_graph_model
        old_spec = _load_isolated('_ghook_old_spec', _resolve_old_file(self.assets, 'spectrum'))
        old_model_mod = _load_isolated('_ghook_old_model', _resolve_old_file(self.assets, 'model'))
        self.batch_graphs = batch_graphs

        mids_spec, gx, gl, gm, ga, om = [], [], [], [], [], []
        inst_col = test_df['instrument_type'] if 'instrument_type' in test_df.columns else ['timsTOF'] * len(test_df)
        for row, inst in zip(test_df.itertuples(index=False), inst_col):
            mid = str(row.molecule_id)
            if target_mids is not None and mid not in target_mids:
                continue
            ion_val = getattr(row, 'ionization_mode', None)
            add_val = getattr(row, 'adduct', '')
            if neg_only_spectra and not _is_neg_spectrum(ion_val, add_val):
                continue
            try:
                pmz = float(row.precursor_mz)
            except Exception:
                continue
            if not np.isfinite(pmz) or pmz <= 0:
                continue
            p = g_spec.peaks(row.ms2_mzs, row.ms2_normalized_intensities, pmz)
            if p is None:
                continue
            x, n_pk = p
            ce_val = getattr(row, 'collision_energy_ev', None)
            g_meta, g_aid = g_spec.meta(pmz, add_val, ion_val, ce_val, inst, n_pk)
            o_meta, _ = old_spec.meta(pmz, add_val, ion_val, ce_val)
            mids_spec.append(mid)
            gx.append(x); gl.append(n_pk); gm.append(g_meta); ga.append(g_aid); om.append(o_meta)

        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = self.dev.type == 'cuda'
        if self.use_amp:
            torch.set_float32_matmul_precision('high')

        ck_old = torch.load(self.assets / 'spec2mol_r.pt', map_location=self.dev, weights_only=True)
        self.m_old = old_model_mod.SpecMol(**ck_old['cfg']).to(self.dev).eval()
        self.m_old.load_state_dict(ck_old['model'], strict=True)
        self.emb_dim_old = int(ck_old['cfg']['emb'])
        self.m_d5 = load_graph_model(self.assets / 'graph_d5.pt', device=self.dev)
        self.m_d7 = load_graph_model(self.assets / 'graph_d7.pt', device=self.dev)

        self.rows_by_mid: dict[str, list[int]] = {}
        self.z_old_all = self.l_old_all = None
        self.z_d5_all = self.l_d5_all = None
        self.z_d7_all = self.l_d7_all = None

        if mids_spec:
            gx_t = torch.from_numpy(np.stack(gx).astype(np.float32)).to(self.dev)
            gl_t = torch.from_numpy(np.asarray(gl, dtype=np.int64)).to(self.dev)
            gm_t = torch.from_numpy(np.stack(gm).astype(np.float32)).to(self.dev)
            ga_t = torch.from_numpy(np.asarray(ga, dtype=np.int64)).to(self.dev)
            om_t = torch.from_numpy(np.stack(om).astype(np.float32)).to(self.dev)

            zo_l, lo_l, z5_l, l5_l, z7_l, l7_l = [], [], [], [], [], []
            for start in range(0, len(mids_spec), spec_batch):
                sl = slice(start, start + spec_batch)
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                    zo, lo = self.m_old.encode_spectra(gx_t[sl], gl_t[sl], om_t[sl], ga_t[sl])
                    z5, l5 = self.m_d5.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                    z7, l7 = self.m_d7.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                zo_l.append(zo.float()); lo_l.append(lo.float())
                z5_l.append(z5.float()); l5_l.append(l5.float())
                z7_l.append(z7.float()); l7_l.append(l7.float())
            self.z_old_all = torch.cat(zo_l); self.l_old_all = torch.cat(lo_l)
            self.z_d5_all = torch.cat(z5_l);  self.l_d5_all = torch.cat(l5_l)
            self.z_d7_all = torch.cat(z7_l);  self.l_d7_all = torch.cat(l7_l)
            del gx_t, gl_t, gm_t, ga_t, om_t
            for idx, mid in enumerate(mids_spec):
                self.rows_by_mid.setdefault(mid, []).append(idx)

    @torch.inference_mode()
    def score_batch(
        self,
        batch_items: dict[str, list[str]],
        pool: ProcessPoolExecutor | None,
        n_workers: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, tuple[str, str, float]], int]:
        """Score `{mid: [smiles, ...]}` with raw 3-model z-blend scores."""
        unique_map: dict[str, int] = {}
        unique_smiles: list[str] = []
        for smis in batch_items.values():
            for s in smis:
                if s not in unique_map:
                    unique_map[s] = len(unique_smiles)
                    unique_smiles.append(s)

        feats = _run_featurize(unique_smiles, pool, self.assets, n_workers)
        valid_idx = [i for i, f in enumerate(feats) if f is not None]
        n_valid = len(valid_idx)
        valid_pos = {u_i: pos for pos, u_i in enumerate(valid_idx)}
        smi_meta: dict[str, tuple[str, str, float]] = {}
        for pos, u_i in enumerate(valid_idx):
            ik14, fm, em, _, _, _, _ = feats[u_i]
            smi_meta[unique_smiles[u_i]] = (ik14, fm, em)

        scores_by_mid: dict[str, np.ndarray] = {}
        if n_valid == 0 or self.z_old_all is None:
            for mid, smis in batch_items.items():
                scores_by_mid[mid] = np.full(len(smis), np.nan, dtype=np.float64)
            return scores_by_mid, smi_meta, 0

        fp_dtype = torch.float16 if self.use_amp else torch.float32
        g_fp = torch.from_numpy(np.stack([feats[i][4] for i in valid_idx])).to(self.dev, dtype=fp_dtype)
        g_desc = torch.from_numpy(np.stack([feats[i][5] for i in valid_idx])).to(self.dev, dtype=torch.float32)
        old_fp = torch.from_numpy(np.stack([feats[i][6] for i in valid_idx])).to(self.dev, dtype=fp_dtype)
        nb_old = float(old_fp.shape[1])
        nb_graph = float(g_fp.shape[1])

        emb_old = torch.empty((n_valid, self.emb_dim_old), device=self.dev, dtype=torch.float32)
        for start in range(0, n_valid, 1024):
            sl = slice(start, start + 1024)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                emb_old[sl] = self.m_old.encode_molecules(old_fp[sl].float()).float()

        atom_sorted = sorted(range(n_valid), key=lambda pos: len(feats[valid_idx[pos]][3].atoms), reverse=True)
        emb_d5 = torch.empty((n_valid, self.m_d5.cfg['emb']), device=self.dev, dtype=torch.float32)
        emb_d7 = torch.empty((n_valid, self.m_d7.cfg['emb']), device=self.dev, dtype=torch.float32)
        chunks, chunk, atoms = [], [], 0
        for pos in atom_sorted:
            sz = len(feats[valid_idx[pos]][3].atoms)
            if chunk and (atoms + sz > self.max_atoms or len(chunk) >= self.max_graphs):
                chunks.append(chunk)
                chunk, atoms = [], 0
            chunk.append(pos)
            atoms += sz
        if chunk:
            chunks.append(chunk)
        for ch in chunks:
            pos_t = torch.as_tensor(ch, device=self.dev, dtype=torch.long)
            gb = self.batch_graphs([feats[valid_idx[p]][3] for p in ch], self.dev)
            dc = g_desc[pos_t]
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                emb_d5[pos_t] = self.m_d5.encode_molecules(gb, dc).float()
                emb_d7[pos_t] = self.m_d7.encode_molecules(gb, dc).float()

        w_old, w_d7, w_d5 = self.weights
        for mid, smis in batch_items.items():
            s_rows = self.rows_by_mid.get(mid)
            out = np.full(len(smis), np.nan, dtype=np.float64)
            valid_pairs = [(i, valid_pos[unique_map[s]]) for i, s in enumerate(smis) if unique_map[s] in valid_pos]
            if s_rows and valid_pairs:
                ok_pos = torch.as_tensor([p for _, p in valid_pairs], device=self.dev, dtype=torch.long)
                sr_t = torch.as_tensor(s_rows, device=self.dev, dtype=torch.long)
                zo, lo = self.z_old_all[sr_t].mean(0), self.l_old_all[sr_t].mean(0)
                z5, l5 = self.z_d5_all[sr_t].mean(0), self.l_d5_all[sr_t].mean(0)
                z7, l7 = self.z_d7_all[sr_t].mean(0), self.l_d7_all[sr_t].mean(0)
                so = ((emb_old[ok_pos] @ zo) / 0.1 + 2.0 * (old_fp[ok_pos].float() @ lo) / nb_old).cpu().numpy()
                s5 = ((emb_d5[ok_pos] @ z5) / 0.1 + 2.0 * (g_fp[ok_pos].float() @ l5) / nb_graph).cpu().numpy()
                s7 = ((emb_d7[ok_pos] @ z7) / 0.1 + 2.0 * (g_fp[ok_pos].float() @ l7) / nb_graph).cpu().numpy()
                blend = w_old * _znorm(so) + w_d7 * _znorm(s7) + w_d5 * _znorm(s5)
                for (orig_idx, _), val in zip(valid_pairs, blend):
                    out[orig_idx] = float(val)
            scores_by_mid[mid] = out

        del feats, g_fp, g_desc, old_fp, emb_old, emb_d5, emb_d7
        return scores_by_mid, smi_meta, n_valid

    def close(self):
        del self.m_old, self.m_d5, self.m_d7
        del self.z_old_all, self.l_old_all, self.z_d5_all, self.l_d5_all, self.z_d7_all, self.l_d7_all
        gc.collect()
        if self.use_amp:
            torch.cuda.empty_cache()


def _atomic_write_sub(df: pd.DataFrame, sub_path: Path, sample_ids: list[str], tag: str) -> None:
    assert list(df.columns) == ['molecule_id', 'smiles']
    assert df['molecule_id'].astype(str).tolist() == sample_ids
    assert not df['smiles'].isna().any()
    assert df['smiles'].str.split(';').map(lambda a: 1 <= len(a) <= 25 and all(bool(x) for x in a) and len(set(a)) == len(a)).all()
    tmp = sub_path.with_name(f'{sub_path.name}.{tag}.tmp')
    df.to_csv(tmp, index=False)
    chk = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    assert chk.equals(df), f'{tag}: round-trip check failed'
    os.replace(tmp, sub_path)


# ==============================================================================
# Hook 1: Upstream Class-2 Isomer Rescue BEFORE Stage 7 Shortlist Lock
# ==============================================================================
def run_upstream_isomer_rescue(
    work_dir: Path,
    test_path: Path,
    assets_dir: Path,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    head_lock: int = 17,
    max_rescues_per_mol: int = 5,
    z_margin: float = 0.35,
    max_outsiders_per_mol: int = 80,
    mol_batch_size: int = 64,
    workers: int | None = None,
) -> dict:
    """Rescue Class-2 same-formula/tight-mass isomers from outside Top-25 before Stage 7."""
    t0 = time.monotonic()
    work = Path(work_dir)
    sub_path = work / 'submission.csv'
    e004_path = work / 'e004_candidate_inputs.json'
    out_feat_path = work / 'outsider_neural_features.parquet'
    if not sub_path.is_file() or not e004_path.is_file():
        return dict(status='skipped', reason='missing submission.csv or e004_candidate_inputs.json')

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sample_ids = sub_df['molecule_id'].astype(str).tolist()
    orig_bytes = sub_path.read_bytes()

    payload = json.loads(e004_path.read_text(encoding='utf-8'))
    out_feat_by_mid: dict[str, list[str]] = {}
    if out_feat_path.is_file():
        of = pd.read_parquet(out_feat_path)
        if 'neural_ok' in of.columns and 'neural_score' in of.columns:
            sc = pd.to_numeric(of['neural_score'], errors='coerce')
            of = of[of['neural_ok'].astype(bool) & np.isfinite(sc)].assign(_s=sc)
            for mid, g in of.groupby('molecule_id', sort=False):
                out_feat_by_mid[str(mid)] = g.sort_values('_s', ascending=False, kind='stable')['smiles'].astype(str).tolist()

    test_df = pd.read_parquet(test_path).copy()
    test_df['molecule_id'] = test_df['molecule_id'].astype(str)
    test_df['_nm'] = _neutral_mass_arr(
        test_df['precursor_mz'].to_numpy(dtype=np.float64),
        test_df['adduct'].astype(str).to_numpy(dtype=object),
    )
    nm_by_mid = (
        test_df.groupby('molecule_id')['_nm']
        .apply(lambda s: float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else float('nan'))
        .to_dict()
    )

    # Identify molecules that have outside candidates left out of Top-25
    listed_by_mid: dict[str, list[str]] = {}
    raw_outs_by_mid: dict[str, list[str]] = {}
    for mid, smi_str in zip(sample_ids, sub_df['smiles']):
        listed = [s for s in smi_str.split(';') if s][:25]
        listed_by_mid[mid] = listed
        listed_set = set(listed)

        sources = [
            out_feat_by_mid.get(mid, []),
            list(payload.get('fusion_overflow', {}).get(mid) or []),
            list((payload.get('engine2', {}).get(mid) or {}).get('smiles') or []),
            list(payload.get('base_tail', {}).get(mid) or []),
            list((payload.get('pubchem', {}).get(mid) or {}).get('pc') or []),
        ]
        depth = max((len(v) for v in sources), default=0)
        cand_outs: list[str] = []
        seen = set(listed_set)
        for r in range(depth):
            for src_lst in sources:
                if r >= len(src_lst):
                    continue
                s = str(src_lst[r]).strip()
                if s and s != 'CCO' and s not in seen:
                    seen.add(s)
                    cand_outs.append(s)
        if cand_outs:
            raw_outs_by_mid[mid] = cand_outs

    if not raw_outs_by_mid:
        return dict(status='ok', active_molecules=0, changed=0, rescued=0, seconds=round(time.monotonic() - t0, 2))

    # Fast RDKit pass to pre-filter outside candidates to Class-2 same-formula / tight-mass isomers
    all_quick_smis: list[str] = []
    for mid, outs in raw_outs_by_mid.items():
        all_quick_smis.extend(listed_by_mid[mid][:3])
        all_quick_smis.extend(outs[:160])
    quick_meta = _quick_identity_mass(all_quick_smis)

    filtered_outs: dict[str, list[str]] = {}
    for mid, raw_outs in raw_outs_by_mid.items():
        listed = listed_by_mid[mid]
        listed_iks = {quick_meta[s][0] for s in listed if s in quick_meta}
        top3_fms = {quick_meta[s][1] for s in listed[:3] if s in quick_meta and quick_meta[s][1]}
        target_nm = nm_by_mid.get(mid, float('nan'))

        tier_same_fm, tier_mass = [], []
        seen_iks = set(listed_iks)
        for s in raw_outs:
            meta = quick_meta.get(s)
            if meta is None:
                continue
            ik, fm, em = meta
            if ik in seen_iks:
                continue
            if top3_fms and fm in top3_fms:
                seen_iks.add(ik)
                tier_same_fm.append(s)
            elif np.isfinite(target_nm) and target_nm > 0 and abs(em - target_nm) / target_nm * 1e6 <= 15.0:
                seen_iks.add(ik)
                tier_mass.append(s)
            if len(tier_same_fm) + len(tier_mass) >= max_outsiders_per_mol:
                break
        comb = (tier_same_fm + tier_mass)[:max_outsiders_per_mol]
        if comb:
            filtered_outs[mid] = comb

    active_mids = list(filtered_outs.keys())
    if not active_mids:
        return dict(status='ok', active_molecules=0, changed=0, rescued=0, seconds=round(time.monotonic() - t0, 2))

    pool, n_workers = _start_pool(Path(assets_dir), workers)
    sess = None
    updated_lists: dict[str, list[str]] = {}
    rescued_total = changed_mols = total_featurized = 0
    free_filled_total = 0

    try:
        sess = _EnsembleSession(
            Path(assets_dir),
            test_df,
            weights=weights,
            neg_only_spectra=False,
            target_mids=set(active_mids),
        )
        for start in range(0, len(active_mids), mol_batch_size):
            b_mids = active_mids[start:start + mol_batch_size]
            batch_items = {m: listed_by_mid[m] + filtered_outs[m] for m in b_mids}
            scores_map, smi_meta, n_val = sess.score_batch(batch_items, pool, n_workers)
            total_featurized += n_val

            for mid in b_mids:
                listed = list(listed_by_mid[mid])
                outs = filtered_outs[mid]
                all_smis = listed + outs
                sc = scores_map[mid]
                valid_mask = np.isfinite(sc)
                if valid_mask.sum() < 2:
                    continue
                # Z-normalize across combined (listed + same-formula/mass outsiders)
                z_all = np.full(len(all_smis), np.nan, dtype=np.float64)
                z_all[valid_mask] = _znorm(sc[valid_mask])

                n_list = len(listed)
                z_list = z_all[:n_list]
                top3_fms = {smi_meta[s][1] for s in listed[:3] if s in smi_meta and smi_meta[s][1]}
                listed_iks = {smi_meta[s][0] for s in listed if s in smi_meta}

                # Candidate outsiders ranked by combined neural z-score
                cand_outs = []
                for j, s in enumerate(outs):
                    zv = z_all[n_list + j]
                    meta = smi_meta.get(s)
                    if not np.isfinite(zv) or meta is None:
                        continue
                    ik, fm, _ = meta
                    if ik in listed_iks:
                        continue
                    is_same_fm = (not top3_fms) or (fm in top3_fms)
                    cand_outs.append((float(zv), is_same_fm, ik, s))
                cand_outs.sort(key=lambda t: (-t[0], not t[1]))

                new_list = list(listed)
                remaining_outs = []
                # First fill any empty slots below 25 cleanly
                for item in cand_outs:
                    _, _, ik, s = item
                    if len(new_list) < 25 and ik not in listed_iks and s not in new_list:
                        listed_iks.add(ik)
                        new_list.append(s)
                        free_filled_total += 1
                    else:
                        remaining_outs.append(item)

                # Rescue Class-2 same-formula isomers into tail slots (beyond head_lock)
                sf_outs = [item for item in remaining_outs if item[1]]
                if len(new_list) > head_lock and sf_outs:
                    tail_indices = list(range(head_lock, len(new_list)))
                    tail_ranked = sorted(
                        tail_indices,
                        key=lambda idx: (z_list[idx] if idx < n_list and np.isfinite(z_list[idx]) else -999.0),
                    )
                    rescues_here = 0
                    out_ptr = 0
                    for t_idx in tail_ranked:
                        if rescues_here >= max_rescues_per_mol:
                            break
                        while out_ptr < len(sf_outs) and sf_outs[out_ptr][2] in listed_iks:
                            out_ptr += 1
                        if out_ptr >= len(sf_outs):
                            break
                        zv, _, ik, s = sf_outs[out_ptr]
                        tail_z = float(z_list[t_idx]) if (t_idx < n_list and np.isfinite(z_list[t_idx])) else -999.0
                        if zv < max(0.0, tail_z + z_margin):
                            break
                        if s not in new_list:
                            listed_iks.add(ik)
                            new_list[t_idx] = s
                            rescues_here += 1
                            rescued_total += 1
                        out_ptr += 1

                if new_list != listed:
                    updated_lists[mid] = new_list[:25]
                    changed_mols += 1
    finally:
        if sess is not None:
            sess.close()
        if pool is not None:
            pool.shutdown(wait=True)

    if updated_lists:
        shutil.copyfile(sub_path, work / 'submission_pre_upstream_rescue.csv')
        out_df = sub_df.copy()
        out_df['smiles'] = [';'.join(updated_lists.get(m, listed_by_mid[m])) for m in sample_ids]
        try:
            _atomic_write_sub(out_df, sub_path, sample_ids, 'uprescue')
        except Exception:
            sub_path.write_bytes(orig_bytes)
            raise

    rep = dict(
        status='ok',
        active_molecules=len(active_mids),
        changed_molecules=changed_mols,
        tail_rescues=rescued_total,
        free_slots_filled=free_filled_total,
        featurized_smiles=total_featurized,
        head_lock=head_lock,
        z_margin=z_margin,
        seconds=round(time.monotonic() - t0, 2),
    )
    (work / 'graph_upstream_rescue_audit.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    return rep


# ==============================================================================
# Hook 2: Re-score ALL ~200 Analogs in analog_cands.json with Graph+FP Ensemble
# ==============================================================================
def rescore_analog_candidates(
    work_dir: Path,
    test_path: Path,
    assets_dir: Path,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    graph_blend_w: float = 0.55,
    mol_batch_size: int = 128,
    workers: int | None = None,
) -> dict:
    """Re-rank generated analogs inside analog_cands.json using 3-model Graph+FP ensemble."""
    t0 = time.monotonic()
    work = Path(work_dir)
    ac_path = work / 'analog_cands.json'
    if not ac_path.is_file():
        return dict(status='skipped', reason='analog_cands.json missing')

    orig_bytes = ac_path.read_bytes()
    A = json.loads(orig_bytes.decode('utf-8'))

    target_mids: list[str] = []
    for mid, entry in A.items():
        if isinstance(entry, dict) and entry.get('cands') and entry.get('smiles'):
            if len(entry['cands']) >= 2:
                target_mids.append(str(mid))

    if not target_mids:
        return dict(status='ok', rescored_molecules=0, top1_swaps=0, seconds=round(time.monotonic() - t0, 2))

    test_df = pd.read_parquet(test_path).copy()
    test_df['molecule_id'] = test_df['molecule_id'].astype(str)

    pool, n_workers = _start_pool(Path(assets_dir), workers)
    sess = None
    rescored_mols = top1_swaps = total_cands = total_featurized = 0

    try:
        sess = _EnsembleSession(
            Path(assets_dir),
            test_df,
            weights=weights,
            neg_only_spectra=False,
            target_mids=set(target_mids),
        )
        for start in range(0, len(target_mids), mol_batch_size):
            b_mids = target_mids[start:start + mol_batch_size]
            batch_items: dict[str, list[str]] = {}
            keys_order: dict[str, list[str]] = {}
            for mid in b_mids:
                entry = A[mid]
                cands_dict = entry['cands']
                smis_dict = entry['smiles']
                ks = [k for k in cands_dict if k in smis_dict and smis_dict[k]]
                if len(ks) >= 2:
                    keys_order[mid] = ks
                    batch_items[mid] = [str(smis_dict[k]) for k in ks]

            if not batch_items:
                continue
            scores_map, _, n_val = sess.score_batch(batch_items, pool, n_workers)
            total_featurized += n_val

            for mid, ks in keys_order.items():
                sc = scores_map[mid]
                if not np.isfinite(sc).any() or np.isfinite(sc).sum() < 2:
                    continue
                cands_dict = A[mid]['cands']
                lgb_arr = np.asarray([float(cands_dict[k]) for k in ks], dtype=np.float64)
                valid_mask = np.isfinite(sc)
                g_fill = np.where(valid_mask, sc, float(np.nanmin(sc[valid_mask])) - 1.0)
                comb_z = (1.0 - graph_blend_w) * _znorm(lgb_arr) + graph_blend_w * _znorm(g_fill)

                mu = float(lgb_arr.mean())
                sd = float(lgb_arr.std())
                new_preds = (mu + sd * comb_z) if sd > 1e-6 else lgb_arr

                old_top = max(cands_dict.items(), key=lambda kv: kv[1])[0]
                for k, new_v in zip(ks, new_preds):
                    cands_dict[k] = float(new_v)
                new_top = max(cands_dict.items(), key=lambda kv: kv[1])[0]
                if new_top != old_top:
                    top1_swaps += 1
                rescored_mols += 1
                total_cands += len(ks)
    finally:
        if sess is not None:
            sess.close()
        if pool is not None:
            pool.shutdown(wait=True)

    (work / 'analog_cands_pre_graph.json').write_bytes(orig_bytes)
    tmp_ac = work / 'analog_cands.json.graph.tmp'
    tmp_ac.write_text(json.dumps(A), encoding='utf-8')
    os.replace(tmp_ac, ac_path)

    rep = dict(
        status='ok',
        rescored_molecules=rescored_mols,
        total_analogs_rescored=total_cands,
        unique_smiles_featurized=total_featurized,
        top1_swaps=top1_swaps,
        graph_blend_w=graph_blend_w,
        seconds=round(time.monotonic() - t0, 2),
    )
    (work / 'graph_analog_rescore_audit.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    return rep


# ==============================================================================
# Hook 3: Stage 7 Negative-Mode Blind Spot Reranker (Post-ICE+GL, Pre-AINS)
# ==============================================================================
def rerank_negative_blind_spots(
    work_dir: Path,
    test_path: Path,
    assets_dir: Path,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    w_top_blind: float = 0.25,
    w_mid_blind: float = 0.45,
    w_mid_dual_neg: float = 0.25,
    direct_lock_tau: float = 0.80,
    rrf_k: float = 3.0,
    mol_batch_size: int = 128,
    workers: int | None = None,
) -> dict:
    """Apply Graph+Spec2Mol-R selectively on Stage 7's negative-mode blind spots."""
    t0 = time.monotonic()
    work = Path(work_dir)
    sub_path = work / 'submission.csv'
    if not sub_path.is_file():
        return dict(status='skipped', reason='submission.csv missing')

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sample_ids = sub_df['molecule_id'].astype(str).tolist()
    orig_bytes = sub_path.read_bytes()

    test_df = pd.read_parquet(test_path).copy()
    test_df['molecule_id'] = test_df['molecule_id'].astype(str)

    # Check which molecules have negative-mode spectra vs GLACIER H1N1-eligible positive spectra
    has_neg: set[str] = set()
    pos_h1n1_eligible: set[str] = set()
    for row in test_df[['molecule_id', 'ionization_mode', 'adduct']].itertuples(index=False):
        mid = str(row.molecule_id)
        if _is_neg_spectrum(row.ionization_mode, row.adduct):
            has_neg.add(mid)
        elif str(row.ionization_mode or '').strip().lower() == 'positive' and str(row.adduct or '') in ('[M+H]+', '[M+NH4]+', '[M-H2O+H]+'):
            pos_h1n1_eligible.add(mid)

    if not has_neg:
        return dict(status='ok', status_detail='no negative spectra', changed=0, seconds=round(time.monotonic() - t0, 2))

    # Check actual GLACIER H1N1 coverage written by Cell 42 (gl_work/gl_out.json)
    gl_covered: set[str] = set()
    gl_out_loaded = False
    gl_out_path = work / 'gl_work/gl_out.json'
    if gl_out_path.is_file():
        try:
            gl_out = json.loads(gl_out_path.read_text(encoding='utf-8'))
            if isinstance(gl_out, dict) and gl_out:
                gl_out_loaded = True
                for mid, vals in gl_out.items():
                    if isinstance(vals, dict) and any(x is not None for x in vals.values()):
                        gl_covered.add(str(mid))
        except Exception:
            pass
    if not gl_out_loaded:
        gl_covered = pos_h1n1_eligible

    direct_hits: dict[str, float] = {}
    ac_path = work / 'analog_cands.json'
    if ac_path.is_file():
        try:
            for k, v in json.loads(ac_path.read_text(encoding='utf-8')).items():
                if isinstance(v, dict) and 'direct' in v:
                    direct_hits[str(k)] = float(v['direct'])
        except Exception:
            pass

    blind_mids = sorted(m for m in sample_ids if m in has_neg and m not in gl_covered)
    dual_neg_mids = sorted(m for m in sample_ids if m in has_neg and m in gl_covered)
    target_mids = blind_mids + dual_neg_mids

    if not target_mids:
        return dict(status='ok', blind_mols=0, dual_neg_mols=0, changed=0, seconds=round(time.monotonic() - t0, 2))

    cands_by_mid = {
        mid: [s for s in smis.split(';') if s]
        for mid, smis in zip(sample_ids, sub_df['smiles'])
        if mid in has_neg
    }

    pool, n_workers = _start_pool(Path(assets_dir), workers)
    sess = None
    updated: dict[str, list[str]] = {}
    changed_blind = changed_dual = top1_blind = locked_direct = total_featurized = 0

    try:
        # Encode strictly negative-mode spectra so dual-mode scoring is 100% orthogonal to GLACIER H1N1
        sess = _EnsembleSession(
            Path(assets_dir),
            test_df,
            weights=weights,
            neg_only_spectra=True,
            target_mids=set(target_mids),
        )
        active_list = [m for m in target_mids if len(cands_by_mid.get(m, [])) >= 2]
        for start in range(0, len(active_list), mol_batch_size):
            b_mids = active_list[start:start + mol_batch_size]
            batch_items = {m: cands_by_mid[m] for m in b_mids}
            scores_map, _, n_val = sess.score_batch(batch_items, pool, n_workers)
            total_featurized += n_val

            is_blind_set = set(blind_mids)
            for mid in b_mids:
                cands = cands_by_mid[mid]
                sc = scores_map[mid]
                if not np.isfinite(sc).any() or np.isfinite(sc).sum() < 2:
                    continue
                filled = np.where(np.isfinite(sc), sc, float(np.nanmin(sc[np.isfinite(sc)])) - 1.0)
                is_direct = direct_hits.get(mid, 0.0) >= direct_lock_tau
                if is_direct:
                    locked_direct += 1

                if mid in is_blind_set:
                    perm = _leader_safe_order(filled, w_top=w_top_blind, w_mid=w_mid_blind, rrf_k=rrf_k, lock_top1=is_direct)
                else:
                    # Dual-mode where GLACIER scored positive H+: lock Rank 1, resolve Ranks 2-25 via ignored negative fragments
                    perm = _leader_safe_order(filled, w_top=0.0, w_mid=w_mid_dual_neg, rrf_k=rrf_k, lock_top1=True)

                reordered = [cands[i] for i in perm]
                assert sorted(reordered) == sorted(cands)
                if reordered != cands:
                    updated[mid] = reordered
                    if mid in is_blind_set:
                        changed_blind += 1
                        if reordered[0] != cands[0]:
                            top1_blind += 1
                    else:
                        changed_dual += 1
    finally:
        if sess is not None:
            sess.close()
        if pool is not None:
            pool.shutdown(wait=True)

    if updated:
        shutil.copyfile(sub_path, work / 'submission_pre_neg_blindspot.csv')
        out_df = sub_df.copy()
        out_df['smiles'] = [';'.join(updated.get(m, [s for s in smis.split(';') if s])) for m, smis in zip(sample_ids, sub_df['smiles'])]
        try:
            _atomic_write_sub(out_df, sub_path, sample_ids, 'negblind')
        except Exception:
            sub_path.write_bytes(orig_bytes)
            raise

    rep = dict(
        status='ok',
        neg_molecules=len(has_neg),
        blind_mols=len(blind_mids),
        dual_neg_mols=len(dual_neg_mids),
        changed_blind=changed_blind,
        top1_changed_blind=top1_blind,
        changed_dual=changed_dual,
        locked_by_direct=locked_direct,
        featurized_smiles=total_featurized,
        w_top_blind=w_top_blind,
        w_mid_blind=w_mid_blind,
        w_mid_dual_neg=w_mid_dual_neg,
        seconds=round(time.monotonic() - t0, 2),
    )
    (work / 'graph_neg_blindspot_audit.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    return rep
