"""Pure zero-prior neural retrieval from mass-matched candidate catalogues to submission.csv.

Uses ONLY Spec2Mol-R + Graph-d7 + Graph-d5 (0.40 / 0.30 / 0.30 z-score blend).
No PubChem/LOTUS popularity priors, no ExtLib lookup, no ICEBERG/GLACIER/FIORA, no LightGBM.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

# Monoisotopic masses & adduct neutral-mass conversion (from pv.py)
_MONO = dict(
    C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100,
    P=30.97376163, Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473,
    Si=27.9769265325, Se=79.9165213, Na=22.9897692809, K=38.96370668,
    B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778,
)
_TOK = re.compile(r'([A-Z][a-z]?)(\d*)')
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


def formula_mass(formula: str) -> float:
    if not isinstance(formula, str) or not formula:
        return float('nan')
    m = 0.0
    for el, n in _TOK.findall(formula):
        if el not in _MONO:
            return float('nan')
        m += _MONO[el] * (int(n) if n else 1)
    return m


def neutral_mass(mzs: np.ndarray, adducts: np.ndarray) -> np.ndarray:
    out = np.full(len(mzs), np.nan, dtype=np.float64)
    for ad, (n, z, d) in _ADDUCTS.items():
        mask = (adducts == ad)
        if mask.any():
            out[mask] = (mzs[mask] * z - d) / n
    # Fallback for any unlisted adduct
    unmapped = ~np.isfinite(out)
    if unmapped.any():
        for idx in np.flatnonzero(unmapped):
            ad = str(adducts[idx])
            if ad.endswith('+'):
                out[idx] = mzs[idx] - _PROTON
            elif ad.endswith('-'):
                out[idx] = mzs[idx] + _PROTON
    return out


def _find_first(root: Path, name: str, required_sub: str | None = None) -> Path | None:
    hits = sorted(root.rglob(name), key=lambda p: len(str(p)))
    if required_sub:
        sub_hits = [p for p in hits if required_sub in str(p)]
        if sub_hits:
            return sub_hits[0]
    return hits[0] if hits else None


def _load_meta_dict(pkl_path: Path) -> tuple | None:
    try:
        with open(pkl_path, 'rb') as fh:
            obj = pickle.load(fh)
        if isinstance(obj, dict) and 'smiles' in obj:
            return obj['smiles'], obj.get('keys')
    except Exception as exc:
        print(f'[catalogue] skip {pkl_path.name}: {exc!r}', flush=True)
    return None


def _load_curated_catalogue(input_root: Path, train_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load mass-sorted curated structures (COCONUT / ChEBI+LMSD / PubChemLite / train)."""
    masses_all: list[np.ndarray] = []
    smiles_all: list[str] = []
    seen_keys: set[str] = set()

    def _add_records(mass_arr, smi_arr, key_arr=None, label=''):
        m = np.asarray(mass_arr, dtype=np.float64)
        s = np.asarray(smi_arr, dtype=object)
        ok = np.isfinite(m) & (m > 0)
        keep_idx = []
        if key_arr is not None:
            ks = np.asarray(key_arr, dtype=object)
            for idx in np.flatnonzero(ok):
                smi = s[idx]
                if not isinstance(smi, str) or not smi or '.' in smi:
                    continue
                k = ks[idx]
                uid = str(k) if (isinstance(k, str) and k) else smi
                if uid not in seen_keys:
                    seen_keys.add(uid)
                    keep_idx.append(idx)
        else:
            for idx in np.flatnonzero(ok):
                smi = s[idx]
                if not isinstance(smi, str) or not smi or '.' in smi:
                    continue
                if smi not in seen_keys:
                    seen_keys.add(smi)
                    keep_idx.append(idx)
        if keep_idx:
            ix = np.asarray(keep_idx, dtype=np.int64)
            masses_all.append(m[ix])
            smiles_all.extend(s[ix].tolist())
        print(f'[catalogue] +{len(keep_idx):,} from {label} (total={len(smiles_all):,})', flush=True)

    # 1. COCONUT / pool_meta.parquet if it contains SMILES
    pm_path = _find_first(input_root, 'pool_meta.parquet')
    if pm_path is not None:
        cols = pq.ParquetFile(pm_path).schema_arrow.names
        smi_col = next((c for c in ('smiles', 'canonical_smiles', 'normalized_smiles', 'smi') if c in cols), None)
        if smi_col and 'mass' in cols:
            read_cols = ['mass', smi_col] + (['key'] if 'key' in cols else [])
            df = pd.read_parquet(pm_path, columns=read_cols)
            _add_records(df['mass'].to_numpy(), df[smi_col].to_numpy(),
                         df['key'].to_numpy() if 'key' in cols else None, 'pool_meta.parquet')
            del df

    # 2. coco_meta.pkl + coco_mass.npy (if present)
    coco_m = _find_first(input_root, 'coco_mass.npy', 'coconut-casmi26-candidates')
    if coco_m is not None and (coco_m.parent / 'coco_meta.pkl').is_file():
        meta = _load_meta_dict(coco_m.parent / 'coco_meta.pkl')
        if meta is not None:
            _add_records(np.load(coco_m), meta[0], meta[1], 'coco_meta')

    # 3. ChEBI + LIPID MAPS (prefer casmi-chebi-lmsd-structures matching v66ag)
    bio_m = _find_first(input_root, 'bio_mass.npy', 'casmi-chebi-lmsd-structures')
    if bio_m is not None and (bio_m.parent / 'bio_meta.pkl').is_file():
        meta = _load_meta_dict(bio_m.parent / 'bio_meta.pkl')
        if meta is not None:
            _add_records(np.load(bio_m), meta[0], meta[1], 'bio_meta')

    # 4. PubChemLite CC0
    pcl_m = _find_first(input_root, 'pubchemlite_mass.npy', 'pubchemlite')
    if pcl_m is not None and (pcl_m.parent / 'pubchemlite_meta.pkl').is_file():
        meta = _load_meta_dict(pcl_m.parent / 'pubchemlite_meta.pkl')
        if meta is not None:
            _add_records(np.load(pcl_m), meta[0], meta[1], 'pubchemlite_meta')

    # 5. train.parquet unique structures
    if train_path.is_file():
        pf = pq.ParquetFile(train_path)
        tr_ik, tr_smi, tr_mass = [], [], []
        local_seen: set[str] = set()
        fmass_cache: dict[str, float] = {}
        for i in range(pf.num_row_groups):
            tbl = pf.read_row_group(
                i, columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'precursor_mz', 'adduct']
            )
            iks = tbl.column('inchikey14').cast(pa.string()).to_pylist()
            smis = tbl.column('normalized_smiles').cast(pa.string()).to_pylist()
            forms = tbl.column('molecular_formula').cast(pa.string()).to_pylist()
            precs = tbl.column('precursor_mz').to_numpy(zero_copy_only=False)
            adds = tbl.column('adduct').cast(pa.string()).to_pylist()
            for j, (ik, smi, fm) in enumerate(zip(iks, smis, forms)):
                if not ik or not smi or '.' in smi or ik in seen_keys or ik in local_seen:
                    continue
                ms = fmass_cache.get(fm) if fm else None
                if fm and ms is None:
                    ms = formula_mass(fm)
                    fmass_cache[fm] = ms
                if ms is None or not np.isfinite(ms):
                    ms = float(neutral_mass(np.asarray([precs[j]], np.float64), np.asarray([adds[j]], object))[0])
                if np.isfinite(ms) and ms > 0:
                    local_seen.add(ik)
                    tr_ik.append(ik)
                    tr_smi.append(smi)
                    tr_mass.append(ms)
        _add_records(tr_mass, tr_smi, tr_ik, 'train.parquet')

    cat_mass = np.concatenate(masses_all) if masses_all else np.zeros(0, dtype=np.float64)
    order = np.argsort(cat_mass, kind='mergesort')
    cat_mass = cat_mass[order]
    cat_smiles = [smiles_all[i] for i in order]
    return cat_mass, np.asarray(cat_smiles, dtype=object)


def _pc_window_smiles(pc_mass, pc_off, pc_buf, target: float, max_pc: int) -> list[str]:
    """Retrieve zero-prior PubChem SMILES within 5-10 ppm, evenly strided if > max_pc."""
    if pc_mass is None or not np.isfinite(target) or target <= 0:
        return []

    def _decode_indices(idxs: np.ndarray) -> list[str]:
        out = []
        for idx in idxs:
            s = int(pc_off[idx])
            e = int(pc_off[idx + 1])
            smi = bytes(pc_buf[s:e]).decode('ascii', errors='ignore')
            if smi and '.' not in smi:
                out.append(smi)
        return out

    tol10 = target * 10e-6
    a10 = int(np.searchsorted(pc_mass, target - tol10, 'left'))
    b10 = int(np.searchsorted(pc_mass, target + tol10, 'right'))
    if b10 <= a10:
        return []
    if (b10 - a10) <= max_pc:
        return _decode_indices(np.arange(a10, b10, dtype=np.int64))

    tol5 = target * 5e-6
    a5 = int(np.searchsorted(pc_mass, target - tol5, 'left'))
    b5 = int(np.searchsorted(pc_mass, target + tol5, 'right'))
    if 0 < (b5 - a5) <= max_pc:
        chosen = np.arange(a5, b5, dtype=np.int64)
        rem = max_pc - len(chosen)
        if rem > 0:
            outer = np.concatenate([np.arange(a10, a5, dtype=np.int64), np.arange(b5, b10, dtype=np.int64)])
            if len(outer) > rem:
                outer = outer[np.linspace(0, len(outer) - 1, rem, dtype=np.int64)]
            chosen = np.concatenate([chosen, outer])
        return _decode_indices(chosen)

    span_a, span_b = (a5, b5) if (b5 - a5) > 0 else (a10, b10)
    pick = np.linspace(span_a, span_b - 1, max_pc, dtype=np.int64)
    return _decode_indices(pick)


# ---- Worker state for parallel RDKit featurization + stereo-free InChIKey-14 ----
_W: dict = {}


def _load_isolated_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_worker(assets_dir_str: str):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    assets = Path(assets_dir_str)
    gdir = str(assets / 'graph_src' if (assets / 'graph_src').is_dir() else assets)
    if gdir not in sys.path:
        sys.path.insert(0, gdir)
    import spec2mol_r_features as g_feat
    from spec2mol_r_graph import molecule_graph
    p1 = assets / 'old_specmol_features.py'
    old_path = p1 if p1.is_file() else assets / 'old_src/spec2mol_r_features.py'
    old_feat = _load_isolated_module('_pure_old_features', old_path)
    _W['Chem'] = Chem
    _W['g_feat'] = g_feat
    _W['molecule_graph'] = molecule_graph
    _W['old_feat'] = old_feat


def _featurize_chunk(smiles_list: list[str]):
    Chem = _W['Chem']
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
            out.append((ik14, g, gf[0], gf[1], ofp))
    return out


def _featurize_with_pool(unique_smiles: list[str], pool: ProcessPoolExecutor | None, assets: Path, n_workers: int) -> list:
    if not unique_smiles:
        return []
    if pool is not None and len(unique_smiles) >= 64:
        chunk_size = max(32, (len(unique_smiles) + n_workers * 4 - 1) // (n_workers * 4))
        chunks = [unique_smiles[i:i + chunk_size] for i in range(0, len(unique_smiles), chunk_size)]
        results = []
        for chunk_out in pool.map(_featurize_chunk, chunks):
            results.extend(chunk_out)
        return results
    if not _W:
        _init_worker(str(assets))
    return _featurize_chunk(unique_smiles)


def _znorm(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    sd = float(arr.std())
    return (arr - float(arr.mean())) / (sd if sd > 1e-8 else 1.0)


@torch.inference_mode()
def run_pure_neural_retrieval(
    input_root: Path,
    test_path: Path,
    train_path: Path,
    sample_sub_path: Path,
    assets_dir: Path,
    out_path: Path,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    max_pc_per_mol: int = 250,
    max_curated_per_mol: int = 1500,
    mol_batch_size: int = 64,
    workers: int | None = None,
    max_atoms: int = 32768,
    max_graphs: int = 256,
    spec_batch: int = 256,
) -> dict:
    t0 = time.monotonic()
    assets = Path(assets_dir)
    sample_df = pd.read_csv(sample_sub_path, dtype=str, keep_default_na=False)
    test_df = pd.read_parquet(test_path).copy()
    test_df['molecule_id'] = test_df['molecule_id'].astype(str)

    # 1. Build zero-prior mass-sorted candidate catalogues (before CUDA init)
    t_cat0 = time.monotonic()
    cat_mass, cat_smiles = _load_curated_catalogue(input_root, train_path)
    pc_mass_p = _find_first(input_root, 'pc_mass.npy', 'casmi26-pubchem-tier')
    pc_mass = pc_off = pc_buf = None
    if pc_mass_p is not None and (pc_mass_p.parent / 'pc_off.npy').is_file() and (pc_mass_p.parent / 'pc_smiles.npy').is_file():
        pc_mass = np.load(pc_mass_p, mmap_mode='r')
        pc_off = np.load(pc_mass_p.parent / 'pc_off.npy', mmap_mode='r')
        pc_buf = np.load(pc_mass_p.parent / 'pc_smiles.npy', mmap_mode='r')
        print(f'[catalogue] attached PubChem tier: {len(pc_mass):,} entries', flush=True)
    t_cat = time.monotonic() - t_cat0

    # Compute target neutral mass per molecule
    test_df['_nm'] = neutral_mass(
        test_df['precursor_mz'].to_numpy(dtype=np.float64),
        test_df['adduct'].astype(str).to_numpy(dtype=object),
    )
    target_by_mid = (
        test_df.groupby('molecule_id')['_nm']
        .apply(lambda s: float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else float('nan'))
        .to_dict()
    )

    # Start forked RDKit worker pool strictly BEFORE initializing CUDA context
    n_workers = workers if workers is not None else min(4, os.cpu_count() or 1)
    pool: ProcessPoolExecutor | None = None
    if n_workers > 1:
        try:
            pool = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp.get_context('fork'),
                initializer=_init_worker,
                initargs=(str(assets),),
            )
            # Force all workers to fork & initialize RDKit BEFORE CUDA init
            list(pool.map(_featurize_chunk, [[] for _ in range(n_workers)]))
        except Exception as exc:
            print(f'[workers] fork pool unavailable ({exc!r}), using single process', flush=True)
            if pool is not None:
                pool.shutdown(wait=False)
            pool = None

    dev = None
    use_amp = False
    m_old = m_d5 = m_d7 = None
    z_old_all = l_old_all = z_d5_all = l_d5_all = z_d7_all = l_d7_all = None
    try:
        # 2. Encode all test spectra once on GPU
        gdir = str(assets / 'graph_src' if (assets / 'graph_src').is_dir() else assets)
        if gdir not in sys.path:
            sys.path.insert(0, gdir)
        import spec2mol_r_spectrum as g_spec
        from spec2mol_r_graph import batch_graphs
        from spec2mol_r_graph_inference import load_graph_model
        old_spec = _load_isolated_module(
            '_pure_old_spectrum',
            (assets / 'old_specmol_spectrum.py') if (assets / 'old_specmol_spectrum.py').is_file() else (assets / 'old_src/spec2mol_r_spectrum.py'),
        )
        old_model_mod = _load_isolated_module(
            '_pure_old_model',
            (assets / 'old_specmol_model.py') if (assets / 'old_specmol_model.py').is_file() else (assets / 'old_src/spec2mol_r_model.py'),
        )

        mids_spec, gx, gl, gm, ga, om = [], [], [], [], [], []
        inst_col = test_df['instrument_type'] if 'instrument_type' in test_df.columns else ['timsTOF'] * len(test_df)
        for row, inst in zip(test_df.itertuples(index=False), inst_col):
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
            ion_val = getattr(row, 'ionization_mode', None)
            add_val = getattr(row, 'adduct', '')
            g_meta, g_aid = g_spec.meta(pmz, add_val, ion_val, ce_val, inst, n_pk)
            o_meta, _ = old_spec.meta(pmz, add_val, ion_val, ce_val)
            mids_spec.append(str(row.molecule_id))
            gx.append(x); gl.append(n_pk); gm.append(g_meta); ga.append(g_aid); om.append(o_meta)

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_amp = dev.type == 'cuda'
        if use_amp:
            torch.set_float32_matmul_precision('high')

        ck_old = torch.load(assets / 'spec2mol_r.pt', map_location=dev, weights_only=True)
        m_old = old_model_mod.SpecMol(**ck_old['cfg']).to(dev).eval()
        m_old.load_state_dict(ck_old['model'], strict=True)
        m_d5 = load_graph_model(assets / 'graph_d5.pt', device=dev)
        m_d7 = load_graph_model(assets / 'graph_d7.pt', device=dev)

        t_spec0 = time.monotonic()
        rows_by_mid: dict[str, list[int]] = {}
        if mids_spec:
            gx_t = torch.from_numpy(np.stack(gx).astype(np.float32)).to(dev)
            gl_t = torch.from_numpy(np.asarray(gl, dtype=np.int64)).to(dev)
            gm_t = torch.from_numpy(np.stack(gm).astype(np.float32)).to(dev)
            ga_t = torch.from_numpy(np.asarray(ga, dtype=np.int64)).to(dev)
            om_t = torch.from_numpy(np.stack(om).astype(np.float32)).to(dev)

            z_old_list, l_old_list = [], []
            z_d5_list, l_d5_list = [], []
            z_d7_list, l_d7_list = [], []
            for start in range(0, len(mids_spec), spec_batch):
                sl = slice(start, start + spec_batch)
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    zo, lo = m_old.encode_spectra(gx_t[sl], gl_t[sl], om_t[sl], ga_t[sl])
                    z5, l5 = m_d5.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                    z7, l7 = m_d7.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                z_old_list.append(zo.float()); l_old_list.append(lo.float())
                z_d5_list.append(z5.float());  l_d5_list.append(l5.float())
                z_d7_list.append(z7.float());  l_d7_list.append(l7.float())
            z_old_all = torch.cat(z_old_list); l_old_all = torch.cat(l_old_list)
            z_d5_all = torch.cat(z_d5_list);   l_d5_all = torch.cat(l_d5_list)
            z_d7_all = torch.cat(z_d7_list);   l_d7_all = torch.cat(l_d7_list)
            del gx_t, gl_t, gm_t, ga_t, om_t, z_old_list, l_old_list, z_d5_list, l_d5_list, z_d7_list, l_d7_list
            for idx, mid in enumerate(mids_spec):
                rows_by_mid.setdefault(mid, []).append(idx)
        t_spec = time.monotonic() - t_spec0

        # 3. Stream molecule batches: retrieve -> featurize -> GPU encode -> rank -> free RAM/VRAM
        sample_mids = sample_df['molecule_id'].astype(str).tolist()
        out_smiles: list[str] = []
        pool_sizes: list[int] = []
        total_valid_feats = 0
        t_ret = t_feat = t_mol = t_rank = 0.0
        w_old, w_d7, w_d5 = weights
        fp_dtype = torch.float16 if use_amp else torch.float32

        for b_start in range(0, len(sample_mids), mol_batch_size):
            batch_mids = sample_mids[b_start:b_start + mol_batch_size]

            tb0 = time.monotonic()
            cands_by_mid: dict[str, list[str]] = {}
            unique_map: dict[str, int] = {}
            unique_smiles: list[str] = []
            for mid in batch_mids:
                target = target_by_mid.get(mid, float('nan'))
                cands: list[str] = []
                seen_local: set[str] = set()

                def _push(smi_iter):
                    for s in smi_iter:
                        if s and s not in seen_local:
                            seen_local.add(s)
                            cands.append(s)

                if np.isfinite(target) and target > 0:
                    for ppm in (10.0, 25.0, 50.0):
                        tol = target * ppm * 1e-6
                        a = int(np.searchsorted(cat_mass, target - tol, 'left'))
                        b = int(np.searchsorted(cat_mass, target + tol, 'right'))
                        if b > a:
                            sl = cat_smiles[a:b]
                            if len(sl) > max_curated_per_mol:
                                sl = sl[np.linspace(0, len(sl) - 1, max_curated_per_mol, dtype=np.int64)]
                            _push(sl.tolist())
                            break
                    if pc_mass is not None and max_pc_per_mol > 0:
                        _push(_pc_window_smiles(pc_mass, pc_off, pc_buf, target, max_pc_per_mol))

                if len(cands) < 25 and len(cat_mass) > 0:
                    ref_m = target if np.isfinite(target) and target > 0 else float(np.median(cat_mass))
                    pos = int(np.searchsorted(cat_mass, ref_m))
                    lo = max(0, pos - 40)
                    hi = min(len(cat_mass), pos + 40)
                    nearest = np.arange(lo, hi, dtype=np.int64)
                    nearest = nearest[np.argsort(np.abs(cat_mass[nearest] - ref_m))]
                    _push(cat_smiles[nearest[:40]].tolist())
                if not cands:
                    cands = ['CCO']

                pool_sizes.append(len(cands))
                cands_by_mid[mid] = cands
                for smi in cands:
                    if smi not in unique_map:
                        unique_map[smi] = len(unique_smiles)
                        unique_smiles.append(smi)
            t_ret += time.monotonic() - tb0

            tf0 = time.monotonic()
            feats = _featurize_with_pool(unique_smiles, pool, assets, n_workers)
            valid_idx = [i for i, f in enumerate(feats) if f is not None]
            t_feat += time.monotonic() - tf0

            tm0 = time.monotonic()
            n_valid = len(valid_idx)
            total_valid_feats += n_valid
            valid_pos = {u_i: pos for pos, u_i in enumerate(valid_idx)}
            ik14_valid = [feats[i][0] for i in valid_idx]

            g_fp = g_desc = old_fp = emb_old = emb_d5 = emb_d7 = None
            nb_old = nb_graph = 1.0
            if n_valid > 0 and z_old_all is not None:
                g_fp = torch.from_numpy(np.stack([feats[i][2] for i in valid_idx])).to(dev, dtype=fp_dtype)
                g_desc = torch.from_numpy(np.stack([feats[i][3] for i in valid_idx])).to(dev, dtype=torch.float32)
                old_fp = torch.from_numpy(np.stack([feats[i][4] for i in valid_idx])).to(dev, dtype=fp_dtype)
                nb_old = float(old_fp.shape[1])
                nb_graph = float(g_fp.shape[1])

                emb_old = torch.empty((n_valid, ck_old['cfg']['emb']), device=dev, dtype=torch.float32)
                for start in range(0, n_valid, 1024):
                    sl = slice(start, start + 1024)
                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        emb_old[sl] = m_old.encode_molecules(old_fp[sl].float()).float()

                atom_sorted = sorted(range(n_valid), key=lambda pos: len(feats[valid_idx[pos]][1].atoms), reverse=True)
                emb_d5 = torch.empty((n_valid, m_d5.cfg['emb']), device=dev, dtype=torch.float32)
                emb_d7 = torch.empty((n_valid, m_d7.cfg['emb']), device=dev, dtype=torch.float32)
                chunks, chunk, atoms = [], [], 0
                for pos in atom_sorted:
                    sz = len(feats[valid_idx[pos]][1].atoms)
                    if chunk and (atoms + sz > max_atoms or len(chunk) >= max_graphs):
                        chunks.append(chunk)
                        chunk, atoms = [], 0
                    chunk.append(pos)
                    atoms += sz
                if chunk:
                    chunks.append(chunk)
                for ch in chunks:
                    pos_t = torch.as_tensor(ch, device=dev, dtype=torch.long)
                    gb = batch_graphs([feats[valid_idx[p]][1] for p in ch], dev)
                    dc = g_desc[pos_t]
                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        emb_d5[pos_t] = m_d5.encode_molecules(gb, dc).float()
                        emb_d7[pos_t] = m_d7.encode_molecules(gb, dc).float()
            t_mol += time.monotonic() - tm0

            tr0 = time.monotonic()
            for mid in batch_mids:
                cands = cands_by_mid[mid]
                s_rows = rows_by_mid.get(mid)
                valid_pairs = [(smi, valid_pos[unique_map[smi]]) for smi in cands if unique_map[smi] in valid_pos]
                if not s_rows or not valid_pairs or z_old_all is None:
                    out_smiles.append(';'.join(cands[:25]))
                    continue
                ok_pos = torch.as_tensor([p for _, p in valid_pairs], device=dev, dtype=torch.long)
                sr_t = torch.as_tensor(s_rows, device=dev, dtype=torch.long)
                zo, lo = z_old_all[sr_t].mean(0), l_old_all[sr_t].mean(0)
                z5, l5 = z_d5_all[sr_t].mean(0), l_d5_all[sr_t].mean(0)
                z7, l7 = z_d7_all[sr_t].mean(0), l_d7_all[sr_t].mean(0)
                so = ((emb_old[ok_pos] @ zo) / 0.1 + 2.0 * (old_fp[ok_pos].float() @ lo) / nb_old).cpu().numpy()
                s5 = ((emb_d5[ok_pos] @ z5) / 0.1 + 2.0 * (g_fp[ok_pos].float() @ l5) / nb_graph).cpu().numpy()
                s7 = ((emb_d7[ok_pos] @ z7) / 0.1 + 2.0 * (g_fp[ok_pos].float() @ l7) / nb_graph).cpu().numpy()
                blend = w_old * _znorm(so) + w_d7 * _znorm(s7) + w_d5 * _znorm(s5)
                order = np.argsort(-blend, kind='stable')
                top25: list[str] = []
                seen_k14: set[str] = set()
                for idx in order:
                    smi, pos = valid_pairs[int(idx)]
                    k14 = ik14_valid[pos]
                    if k14 in seen_k14:
                        continue
                    seen_k14.add(k14)
                    top25.append(smi)
                    if len(top25) == 25:
                        break
                if not top25:
                    top25 = [cands[0]]
                out_smiles.append(';'.join(top25))
            t_rank += time.monotonic() - tr0

            del feats, g_fp, g_desc, old_fp, emb_old, emb_d5, emb_d7, valid_idx, valid_pos, ik14_valid
            print(
                f'[batch {b_start + len(batch_mids)}/{len(sample_mids)}] '
                f'batch_unique={len(unique_smiles):,} | valid_total={total_valid_feats:,}',
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    out_df = pd.DataFrame({'molecule_id': sample_df['molecule_id'], 'smiles': out_smiles})
    assert out_df['molecule_id'].tolist() == sample_df['molecule_id'].tolist()
    assert not out_df['smiles'].isna().any()
    assert all(1 <= len(s.split(';')) <= 25 for s in out_df['smiles'])
    tmp_path = out_path.with_name(out_path.name + '.tmp')
    out_df.to_csv(tmp_path, index=False)
    assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(out_df)
    os.replace(tmp_path, out_path)

    rep = dict(
        status='ok',
        device=str(dev),
        molecules=len(out_df),
        catalogue_size=int(len(cat_mass)),
        pubchem_attached=bool(pc_mass is not None),
        unique_smiles_featurized=int(total_valid_feats),
        pool_median=float(np.median(pool_sizes)),
        pool_min=int(min(pool_sizes)),
        pool_max=int(max(pool_sizes)),
        weights=list(weights),
        timings=dict(
            cat_s=round(t_cat, 2),
            ret_s=round(t_ret, 2),
            feat_s=round(t_feat, 2),
            spec_s=round(t_spec, 2),
            mol_s=round(t_mol, 2),
            rank_s=round(t_rank, 2),
            total_s=round(time.monotonic() - t0, 2),
        ),
    )
    del m_old, m_d5, m_d7, z_old_all, l_old_all, z_d5_all, l_d5_all, z_d7_all, l_d7_all
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return rep
