"""Regime-gated LightGBM + Graph+FP + DB + MetFrag-lite hooks (zero ICE/GL/FIORA)."""
from __future__ import annotations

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

_MONO = {
    'H': 1.00782503223, 'C': 12.0, 'N': 14.00307400443, 'O': 15.99491461957,
    'S': 31.9720711744, 'P': 30.97376199842, 'F': 18.99840316273,
    'Cl': 34.968852682, 'Br': 78.9183376, 'I': 126.9044719,
}
_PROTON = 1.00727646688
_ADDUCT_OFFSET = {
    '[M+H]+': +_PROTON,
    '[M-H]-': -_PROTON,
    '[M+Na]+': 22.989218,
    '[M+K]+': 38.963158,
    '[M+NH4]+': 18.033823,
    '[M-H2O+H]+': -18.010565 + _PROTON,
    '[M-2H2O+H]+': -36.021130 + _PROTON,
    '[M+CH2O2-H]-': 44.998201,
    '[M+HCOO]-': 44.998201,
    '[M+Cl]-': 34.969402,
}
_W: dict = {}


def _neutral_mass(pmz: np.ndarray, adducts: np.ndarray) -> np.ndarray:
    out = np.full(len(pmz), np.nan, dtype=np.float64)
    for i, (m, a) in enumerate(zip(pmz, adducts)):
        off = _ADDUCT_OFFSET.get(str(a or '').strip())
        if off is not None and np.isfinite(m) and m > 0:
            nm = float(m) - off
            if nm > 0:
                out[i] = nm
    return out


def _is_neg(ion_mode, adduct) -> bool:
    m = str(ion_mode or '').strip().lower()
    if m.startswith('neg'):
        return True
    if m.startswith('pos'):
        return False
    return str(adduct or '').strip().endswith('-')


def _znorm(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() <= 1:
        return np.zeros_like(a, dtype=np.float64)
    sd = float(a[ok].std())
    if sd <= 1e-8:
        return np.zeros_like(a, dtype=np.float64)
    out = np.zeros_like(a, dtype=np.float64)
    out[ok] = (a[ok] - float(a[ok].mean())) / sd
    return out


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_old(assets: Path, kind: str) -> Path:
    for p in (assets / f'old_specmol_{kind}.py', assets / 'old_specmol' / f'{kind}.py'):
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing old_specmol_{kind}.py under {assets}')


def _resolve_graph_dir(assets: Path) -> Path:
    for p in (assets, assets / 'graph_src'):
        if (p / 'spec2mol_r_graph.py').is_file():
            return p
    raise FileNotFoundError(f'Missing spec2mol_r_graph.py under {assets}')


def _init_worker(assets_str: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    assets = Path(assets_str)
    gdir = str(_resolve_graph_dir(assets))
    if gdir not in sys.path:
        sys.path.insert(0, gdir)
    import spec2mol_r_features as g_feat
    from spec2mol_r_graph import molecule_graph
    _W['Chem'] = Chem
    _W['Descriptors'] = Descriptors
    _W['rdMolDescriptors'] = rdMolDescriptors
    _W['g_feat'] = g_feat
    _W['mol_graph'] = molecule_graph
    _W['old_feat'] = _load_mod('_chook_old_feat', _resolve_old(assets, 'features'))


def _featurize_chunk(smiles_list: list[str]):
    Chem, Descriptors, rdmd = _W['Chem'], _W['Descriptors'], _W['rdMolDescriptors']
    g_feat, mol_graph, old_feat = _W['g_feat'], _W['mol_graph'], _W['old_feat']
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


def _start_pool(assets: Path, workers: int | None):
    nw = workers if workers is not None else min(4, os.cpu_count() or 1)
    if nw > 1:
        try:
            pool = ProcessPoolExecutor(
                max_workers=nw,
                mp_context=mp.get_context('fork'),
                initializer=_init_worker,
                initargs=(str(assets),),
            )
            list(pool.map(_featurize_chunk, [[] for _ in range(nw)]))
            return pool, nw
        except Exception:
            pass
    return None, 1


def _run_featurize(smiles_list: list[str], pool, assets: Path, nw: int) -> list:
    if not smiles_list:
        return []
    if pool is not None and len(smiles_list) >= 64:
        csz = max(32, (len(smiles_list) + nw * 4 - 1) // (nw * 4))
        chunks = [smiles_list[i:i + csz] for i in range(0, len(smiles_list), csz)]
        out = []
        for ch in pool.map(_featurize_chunk, chunks):
            out.extend(ch)
        return out
    if not _W:
        _init_worker(str(assets))
    return _featurize_chunk(smiles_list)


def _quick_meta(smiles_list: list[str]) -> dict[str, tuple[str, str, float]]:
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


class _EnsembleScorer:
    """Scores candidate SMILES with 0.40*Spec2Mol-R + 0.30*Graph-d7 + 0.30*Graph-d5."""

    def __init__(self, assets: Path, test_df: pd.DataFrame, weights=(0.40, 0.30, 0.30),
                 spec_batch: int = 256, max_atoms: int = 32768, max_graphs: int = 256):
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
        old_spec = _load_mod('_chook_old_spec', _resolve_old(self.assets, 'spectrum'))
        old_mod = _load_mod('_chook_old_model', _resolve_old(self.assets, 'model'))
        self.batch_graphs = batch_graphs

        mids_spec, gx, gl, gm, ga, om = [], [], [], [], [], []
        inst_col = test_df['instrument_type'] if 'instrument_type' in test_df.columns else ['timsTOF'] * len(test_df)
        for row, inst in zip(test_df.itertuples(index=False), inst_col):
            mid = str(row.molecule_id)
            ion_v = getattr(row, 'ionization_mode', None)
            add_v = getattr(row, 'adduct', '')
            try:
                pmz = float(row.precursor_mz)
            except Exception:
                continue
            if not np.isfinite(pmz) or pmz <= 0:
                continue
            p = g_spec.peaks(row.ms2_mzs, row.ms2_normalized_intensities, pmz)
            if p is None:
                continue
            x, npk = p
            ce_v = getattr(row, 'collision_energy_ev', None)
            g_meta, g_aid = g_spec.meta(pmz, add_v, ion_v, ce_v, inst, npk)
            o_meta, _ = old_spec.meta(pmz, add_v, ion_v, ce_v)
            mids_spec.append(mid)
            gx.append(x); gl.append(npk); gm.append(g_meta); ga.append(g_aid); om.append(o_meta)

        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = self.dev.type == 'cuda'
        if self.use_amp:
            torch.set_float32_matmul_precision('high')

        ck_old = torch.load(self.assets / 'spec2mol_r.pt', map_location=self.dev, weights_only=True)
        self.m_old = old_mod.SpecMol(**ck_old['cfg']).to(self.dev).eval()
        self.m_old.load_state_dict(ck_old['model'], strict=True)
        self.emb_dim_old = int(ck_old['cfg']['emb'])
        self.m_d5 = load_graph_model(self.assets / 'graph_d5.pt', device=self.dev)
        self.m_d7 = load_graph_model(self.assets / 'graph_d7.pt', device=self.dev)

        self.rows_by_mid: dict[str, list[int]] = {}
        self.zo = self.lo = self.z5 = self.l5 = self.z7 = self.l7 = None
        if mids_spec:
            gx_t = torch.from_numpy(np.stack(gx).astype(np.float32)).to(self.dev)
            gl_t = torch.from_numpy(np.asarray(gl, dtype=np.int64)).to(self.dev)
            gm_t = torch.from_numpy(np.stack(gm).astype(np.float32)).to(self.dev)
            ga_t = torch.from_numpy(np.asarray(ga, dtype=np.int64)).to(self.dev)
            om_t = torch.from_numpy(np.stack(om).astype(np.float32)).to(self.dev)
            zol, lol, z5l, l5l, z7l, l7l = [], [], [], [], [], []
            for st in range(0, len(mids_spec), spec_batch):
                sl = slice(st, st + spec_batch)
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                    zo, lo = self.m_old.encode_spectra(gx_t[sl], gl_t[sl], om_t[sl], ga_t[sl])
                    z5, l5 = self.m_d5.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                    z7, l7 = self.m_d7.encode_spectra(gx_t[sl], gl_t[sl], gm_t[sl], ga_t[sl])
                zol.append(zo.float()); lol.append(lo.float())
                z5l.append(z5.float()); l5l.append(l5.float())
                z7l.append(z7.float()); l7l.append(l7.float())
            self.zo, self.lo = torch.cat(zol), torch.cat(lol)
            self.z5, self.l5 = torch.cat(z5l), torch.cat(l5l)
            self.z7, self.l7 = torch.cat(z7l), torch.cat(l7l)
            del gx_t, gl_t, gm_t, ga_t, om_t
            for i, mid in enumerate(mids_spec):
                self.rows_by_mid.setdefault(mid, []).append(i)

    @torch.inference_mode()
    def score_batch(self, batch_items: dict[str, list[str]], pool, nw: int):
        umap: dict[str, int] = {}
        usmi: list[str] = []
        for smis in batch_items.values():
            for s in smis:
                if s not in umap:
                    umap[s] = len(usmi)
                    usmi.append(s)

        feats = _run_featurize(usmi, pool, self.assets, nw)
        vidx = [i for i, f in enumerate(feats) if f is not None]
        nv = len(vidx)
        vpos = {ui: p for p, ui in enumerate(vidx)}
        smeta = {usmi[ui]: (feats[ui][0], feats[ui][1], feats[ui][2]) for ui in vidx}
        out_scores: dict[str, np.ndarray] = {}
        if nv == 0 or self.zo is None:
            for m, smis in batch_items.items():
                out_scores[m] = np.full(len(smis), np.nan, dtype=np.float64)
            return out_scores, smeta, 0

        fp_dt = torch.float16 if self.use_amp else torch.float32
        g_fp = torch.from_numpy(np.stack([feats[i][4] for i in vidx])).to(self.dev, dtype=fp_dt)
        g_desc = torch.from_numpy(np.stack([feats[i][5] for i in vidx])).to(self.dev, dtype=torch.float32)
        o_fp = torch.from_numpy(np.stack([feats[i][6] for i in vidx])).to(self.dev, dtype=fp_dt)
        nb_o, nb_g = float(o_fp.shape[1]), float(g_fp.shape[1])

        eo = torch.empty((nv, self.emb_dim_old), device=self.dev, dtype=torch.float32)
        for st in range(0, nv, 1024):
            sl = slice(st, st + 1024)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                eo[sl] = self.m_old.encode_molecules(o_fp[sl].float()).float()

        asort = sorted(range(nv), key=lambda p: len(feats[vidx[p]][3].atoms), reverse=True)
        e5 = torch.empty((nv, self.m_d5.cfg['emb']), device=self.dev, dtype=torch.float32)
        e7 = torch.empty((nv, self.m_d7.cfg['emb']), device=self.dev, dtype=torch.float32)
        chunks, cur, atoms = [], [], 0
        for p in asort:
            sz = len(feats[vidx[p]][3].atoms)
            if cur and (atoms + sz > self.max_atoms or len(cur) >= self.max_graphs):
                chunks.append(cur)
                cur, atoms = [], 0
            cur.append(p)
            atoms += sz
        if cur:
            chunks.append(cur)
        for ch in chunks:
            pt = torch.as_tensor(ch, device=self.dev, dtype=torch.long)
            gb = self.batch_graphs([feats[vidx[p]][3] for p in ch], self.dev)
            dc = g_desc[pt]
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                e5[pt] = self.m_d5.encode_molecules(gb, dc).float()
                e7[pt] = self.m_d7.encode_molecules(gb, dc).float()

        w_o, w_7, w_5 = self.weights
        for m, smis in batch_items.items():
            srows = self.rows_by_mid.get(m)
            arr = np.full(len(smis), np.nan, dtype=np.float64)
            vp = [(i, vpos[umap[s]]) for i, s in enumerate(smis) if umap[s] in vpos]
            if srows and vp:
                okp = torch.as_tensor([p for _, p in vp], device=self.dev, dtype=torch.long)
                srt = torch.as_tensor(srows, device=self.dev, dtype=torch.long)
                so = ((eo[okp] @ self.zo[srt].mean(0)) / 0.1 + 2.0 * (o_fp[okp].float() @ self.lo[srt].mean(0)) / nb_o).cpu().numpy()
                s5 = ((e5[okp] @ self.z5[srt].mean(0)) / 0.1 + 2.0 * (g_fp[okp].float() @ self.l5[srt].mean(0)) / nb_g).cpu().numpy()
                s7 = ((e7[okp] @ self.z7[srt].mean(0)) / 0.1 + 2.0 * (g_fp[okp].float() @ self.l7[srt].mean(0)) / nb_g).cpu().numpy()
                bl = w_o * _znorm(so) + w_7 * _znorm(s7) + w_5 * _znorm(s5)
                for (oi, _), val in zip(vp, bl):
                    arr[oi] = float(val)
            out_scores[m] = arr

        del feats, g_fp, g_desc, o_fp, eo, e5, e7
        return out_scores, smeta, nv

    def close(self):
        del self.m_old, self.m_d5, self.m_d7
        del self.zo, self.lo, self.z5, self.l5, self.z7, self.l7
        gc.collect()
        if self.use_amp:
            torch.cuda.empty_cache()


def _atomic_write(df: pd.DataFrame, sub_path: Path, sample_ids: list[str], tag: str):
    assert list(df.columns) == ['molecule_id', 'smiles']
    assert df['molecule_id'].astype(str).tolist() == sample_ids
    assert not df['smiles'].isna().any()
    assert df['smiles'].str.split(';').map(lambda a: 1 <= len(a) <= 25 and all(bool(x) for x in a) and len(set(a)) == len(a)).all()
    tmp = sub_path.with_name(f'{sub_path.name}.{tag}.tmp')
    df.to_csv(tmp, index=False)
    chk = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    assert chk.equals(df), f'{tag}: round-trip check failed'
    os.replace(tmp, sub_path)


def _load_frag_mod(work: Path):
    fp = work / 'frag_rescore.py'
    if not fp.is_file():
        return None
    try:
        mod = _load_mod('_chook_frag_rescore', fp)
        mod.warmup()
        return mod
    except Exception:
        return None


def _spec_dicts(test_df: pd.DataFrame) -> dict[str, list[dict]]:
    by = {}
    for mid, g in test_df.groupby('molecule_id', sort=False):
        by[str(mid)] = [
            dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                adduct=r.adduct,
                prec=float(r.precursor_mz),
                mode=1 if str(getattr(r, 'ionization_mode', 'positive')).lower().startswith('pos') else -1,
            )
            for r in g.itertuples()
        ][:16]
    return by


def _load_stage1_signals(work: Path):
    """Load library_max, Engine-1 LightGBM score/margin, and MetFrag-lite scores."""
    lib_max, e1_scores, e1_margin, frag_cached = {}, {}, {}, {}
    ev_p = work / 'frozen_candidate_evidence.parquet'
    if ev_p.is_file():
        ev = pd.read_parquet(ev_p)
        if 'molecule_id' in ev.columns and 'library_max' in ev.columns:
            for mid, g in ev.groupby('molecule_id', sort=False):
                lm = pd.to_numeric(g['library_max'], errors='coerce').max()
                if np.isfinite(lm):
                    lib_max[str(mid)] = float(lm)

    em_p = work / 'engine1_metfrag_scores.parquet'
    if em_p.is_file():
        em = pd.read_parquet(em_p)
        for mid, g in em.groupby('molecule_id', sort=False):
            m = str(mid)
            if 'e1_score' in g.columns:
                es = g[['smiles', 'e1_score']].dropna()
                if len(es):
                    vals = sorted([float(x) for x in es['e1_score']], reverse=True)
                    e1_scores[m] = dict(zip(es['smiles'].astype(str), es['e1_score'].astype(float)))
                    e1_margin[m] = float(vals[0] - vals[1]) if len(vals) > 1 else 99.0
            if 'frag_score' in g.columns:
                fs = g[['smiles', 'frag_score']].dropna()
                if len(fs):
                    frag_cached[m] = dict(zip(fs['smiles'].astype(str), fs['frag_score'].astype(float)))
    return lib_max, e1_scores, e1_margin, frag_cached


def run_combined_ensemble(
    work_dir: Path,
    test_path: Path,
    assets_dir: Path,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    workers: int | None = None,
) -> dict:
    """Run Hook 1 (outside rescue) + Hook 2 (analog+MetFrag) + Hook 3 (gated combined rerank)."""
    t0 = time.monotonic()
    work = Path(work_dir)
    sub_path = work / 'submission.csv'
    if not sub_path.is_file():
        return dict(status='skipped', reason='missing submission.csv')

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sample_ids = sub_df['molecule_id'].astype(str).tolist()
    orig_bytes = sub_path.read_bytes()

    test_df = pd.read_parquet(test_path).copy()
    test_df['molecule_id'] = test_df['molecule_id'].astype(str)
    test_df['_nm'] = _neutral_mass(
        test_df['precursor_mz'].to_numpy(dtype=np.float64),
        test_df['adduct'].astype(str).to_numpy(dtype=object),
    )
    nm_by_mid = test_df.groupby('molecule_id')['_nm'].apply(
        lambda s: float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else float('nan')
    ).to_dict()

    # Determine molecule ionization / GLACIER-blind regimes
    neg_mids, mh_mids = set(), set()
    for mid, g in test_df.groupby('molecule_id', sort=False):
        m = str(mid)
        adds = [str(a or '').strip() for a in g['adduct']]
        ions = [getattr(r, 'ionization_mode', None) for r in g.itertuples(index=False)]
        if '[M+H]+' in adds:
            mh_mids.add(m)
        if all(_is_neg(iv, av) for iv, av in zip(ions, adds)):
            neg_mids.add(m)

    lib_max, e1_scores, e1_margin, frag_cached = _load_stage1_signals(work)
    direct_hits = {}
    analog_cands = {}
    analog_p = work / 'analog_cands.json'
    if analog_p.is_file():
        raw_an = json.loads(analog_p.read_text(encoding='utf-8'))
        for k, v in raw_an.items():
            if isinstance(v, dict):
                if 'direct' in v and v['direct'] is not None:
                    direct_hits[str(k)] = float(v['direct'])
                if v.get('candidates'):
                    analog_cands[str(k)] = v['candidates']

    # Start CPU worker pool BEFORE CUDA initialization
    pool, nw = _start_pool(Path(assets_dir), workers)
    scorer = None
    frag_mod = _load_frag_mod(work)
    spec_by_mid = _spec_dicts(test_df) if frag_mod is not None else {}
    fcache: dict = {}

    def _frag_for(mid: str, smis: list[str]) -> np.ndarray:
        cached = frag_cached.get(mid, {})
        arr = np.full(len(smis), np.nan, dtype=np.float64)
        missing_idx, missing_smis = [], []
        for i, s in enumerate(smis):
            if s in cached:
                arr[i] = float(cached[s])
            else:
                missing_idx.append(i)
                missing_smis.append(s)
        if missing_smis and frag_mod is not None and mid in spec_by_mid:
            try:
                vals = frag_mod.score_molecule(spec_by_mid[mid], missing_smis, cache=fcache)
                for idx_m, smi_m, v in zip(missing_idx, missing_smis, vals):
                    if v is not None and np.isfinite(float(v)):
                        arr[idx_m] = float(v)
                        cached[smi_m] = float(v)
                frag_cached[mid] = cached
            except Exception:
                pass
        return arr

    try:
        scorer = _EnsembleScorer(Path(assets_dir), test_df, weights=weights)

        # ---- Hook 1: Outside Same-Formula / Mass-Matched Isomer Rescue (slots 17..25) ----
        out_feat_by_mid: dict[str, list[str]] = {}
        out_fp = work / 'outsider_neural_features.parquet'
        if out_fp.is_file():
            of = pd.read_parquet(out_fp)
            if 'neural_ok' in of.columns and 'neural_score' in of.columns:
                sc = pd.to_numeric(of['neural_score'], errors='coerce')
                of = of[of['neural_ok'].astype(bool) & np.isfinite(sc)].assign(_s=sc)
                for mid, g in of.groupby('molecule_id', sort=False):
                    out_feat_by_mid[str(mid)] = g.sort_values('_s', ascending=False, kind='stable')['smiles'].astype(str).tolist()
        e004_p = work / 'e004_candidate_inputs.json'
        payload = json.loads(e004_p.read_text(encoding='utf-8')) if e004_p.is_file() else {}

        listed_by_mid: dict[str, list[str]] = {}
        raw_outs: dict[str, list[str]] = {}
        for mid, smi_str in zip(sample_ids, sub_df['smiles']):
            listed = [s for s in smi_str.split(';') if s][:25]
            listed_by_mid[mid] = listed
            seen = set(listed)
            srcs = [
                out_feat_by_mid.get(mid, []),
                list(payload.get('fusion_overflow', {}).get(mid) or []),
                list((payload.get('engine2', {}).get(mid) or {}).get('smiles') or []),
                list(payload.get('base_tail', {}).get(mid) or []),
                list((payload.get('pubchem', {}).get(mid) or {}).get('pc') or []),
            ]
            depth = max((len(v) for v in srcs), default=0)
            cand_outs = []
            for r in range(depth):
                for sl in srcs:
                    if r < len(sl):
                        s = str(sl[r]).strip()
                        if s and s != 'CCO' and s not in seen:
                            seen.add(s)
                            cand_outs.append(s)
            if cand_outs:
                raw_outs[mid] = cand_outs

        h1_changed = h1_rescued = 0
        if raw_outs:
            all_q = []
            for mid, outs in raw_outs.items():
                all_q.extend(listed_by_mid[mid][:3])
                all_q.extend(outs[:120])
            qmeta = _quick_meta(all_q)
            filt_outs: dict[str, list[str]] = {}
            for mid, outs in raw_outs.items():
                listed = listed_by_mid[mid]
                l_iks = {qmeta[s][0] for s in listed if s in qmeta}
                top3_fms = {qmeta[s][1] for s in listed[:3] if s in qmeta and qmeta[s][1]}
                tnm = nm_by_mid.get(mid, float('nan'))
                sf, mp_c = [], []
                seen_ik = set(l_iks)
                for s in outs:
                    mt = qmeta.get(s)
                    if mt is None or mt[0] in seen_ik:
                        continue
                    if top3_fms and mt[1] in top3_fms:
                        seen_ik.add(mt[0]); sf.append(s)
                    elif np.isfinite(tnm) and tnm > 0 and abs(mt[2] - tnm) / tnm * 1e6 <= 15.0:
                        seen_ik.add(mt[0]); mp_c.append(s)
                    if len(sf) + len(mp_c) >= 60:
                        break
                comb = (sf + mp_c)[:60]
                if comb:
                    filt_outs[mid] = comb

            mids_h1 = list(filt_outs)
            for st in range(0, len(mids_h1), 64):
                bm = mids_h1[st:st + 64]
                bi = {m: list(dict.fromkeys(listed_by_mid[m] + filt_outs[m])) for m in bm}
                sc_b, sm_b, _ = scorer.score_batch(bi, pool, nw)
                for m in bm:
                    listed = listed_by_mid[m]
                    if len(listed) <= 17:
                        continue
                    all_c = bi[m]
                    nl = len(listed)
                    scores = sc_b[m]
                    ok_tail = [i for i in range(17, nl) if np.isfinite(scores[i])]
                    ref_cut = float(np.median(scores[ok_tail])) if ok_tail else (
                        float(np.nanmedian(scores[:nl])) if np.isfinite(scores[:nl]).any() else 0.0
                    )
                    head_iks = {sm_b[s][0] for s in listed[:17] if s in sm_b}
                    cands_pick = []
                    for i in range(nl, len(all_c)):
                        s = all_c[i]
                        if np.isfinite(scores[i]) and (scores[i] - ref_cut) >= 0.35:
                            mt = sm_b.get(s)
                            if mt is None or mt[0] not in head_iks:
                                cands_pick.append((float(scores[i]), s, mt[0] if mt else s))
                    if cands_pick:
                        cands_pick.sort(key=lambda x: -x[0])
                        tail_len = min(5, max(0, 25 - 17))
                        ins, seen_p = [], set(head_iks)
                        for _, s, ik in cands_pick:
                            if ik in seen_p:
                                continue
                            seen_p.add(ik)
                            ins.append(s)
                            if len(ins) >= tail_len:
                                break
                        if ins:
                            new_l = list(listed[:17])
                            for s in ins:
                                if s not in new_l:
                                    new_l.append(s)
                            for s in listed[17:]:
                                if len(new_l) >= 25:
                                    break
                                if s not in new_l:
                                    new_l.append(s)
                            if new_l != listed:
                                listed_by_mid[m] = new_l[:25]
                                h1_changed += 1
                                h1_rescued += len(ins)

        # ---- Hook 2: Analog Candidate Scoring (Graph+FP + MetFrag) into ranks 2..10 ----
        h2_eligible = []
        an_map = {}
        for mid in sample_ids:
            if direct_hits.get(mid, 0.0) >= 0.80 or lib_max.get(mid, 0.0) >= 0.80 or e1_margin.get(mid, 0.0) >= 0.80:
                continue
            cand_raw = analog_cands.get(mid)
            if not cand_raw:
                continue
            c_smis = []
            for c in cand_raw:
                s = c[0] if isinstance(c, (list, tuple)) else (c.get('smiles') if isinstance(c, dict) else str(c))
                if isinstance(s, str) and s.strip() and s.strip() != 'CCO':
                    c_smis.append(s.strip())
            c_smis = list(dict.fromkeys(c_smis))[:20]
            if c_smis:
                an_map[mid] = c_smis
                h2_eligible.append(mid)

        h2_changed = h2_inserted = 0
        for st in range(0, len(h2_eligible), 64):
            bm = h2_eligible[st:st + 64]
            bi = {m: list(dict.fromkeys(listed_by_mid[m] + an_map[m])) for m in bm}
            sc_b, sm_b, _ = scorer.score_batch(bi, pool, nw)
            for m in bm:
                listed = listed_by_mid[m]
                if len(listed) < 2:
                    continue
                all_c = bi[m]
                nl = len(listed)
                gfp = sc_b[m]
                mf = _frag_for(m, all_c)
                comb = 0.70 * _znorm(gfp) + 0.30 * _znorm(mf) if np.isfinite(mf).sum() >= 2 else _znorm(gfp)
                l_iks = {sm_b[s][0] for s in listed if s in sm_b}
                l_fms = {sm_b[s][1] for s in listed[:3] if s in sm_b and sm_b[s][1]}
                ref_ok = [comb[i] for i in range(1, min(10, nl)) if np.isfinite(comb[i])]
                if not ref_ok:
                    continue
                ref_sc = float(np.median(ref_ok))
                picks = []
                for i in range(nl, len(all_c)):
                    s = all_c[i]
                    mt = sm_b.get(s)
                    if mt is None or mt[0] in l_iks:
                        continue
                    if l_fms and mt[1] and mt[1] not in l_fms:
                        continue
                    if np.isfinite(comb[i]) and (comb[i] - ref_sc) >= 0.35:
                        picks.append((float(comb[i]), s, mt[0]))
                if picks:
                    picks.sort(key=lambda x: -x[0])
                    cur = list(listed)
                    ins_n = 0
                    for _, s, ik in picks[:2]:
                        slot = min(len(cur), 1 + 2 * ins_n)
                        if s not in cur:
                            cur.insert(slot, s)
                            l_iks.add(ik)
                            ins_n += 1
                    # Dedup InChIKey14 and cap 25
                    out_l, sk = [], set()
                    for s in cur:
                        ik = sm_b[s][0] if s in sm_b else s
                        if ik not in sk:
                            sk.add(ik)
                            out_l.append(s)
                        if len(out_l) >= 25:
                            break
                    if out_l != listed:
                        listed_by_mid[m] = out_l
                        h2_changed += 1
                        h2_inserted += ins_n

        # ---- Hook 3: Regime-Gated Combined (LightGBM + Graph+FP + DB + MetFrag) Top-25 ----
        h3_changed = h3_top1 = h3_locked = 0
        for st in range(0, len(sample_ids), 64):
            bm = sample_ids[st:st + 64]
            bi = {m: listed_by_mid[m] for m in bm if len(listed_by_mid[m]) > 1}
            if not bi:
                continue
            sc_b, sm_b, _ = scorer.score_batch(bi, pool, nw)
            for m, smis in bi.items():
                n = len(smis)
                gfp = sc_b[m]
                if not np.isfinite(gfp).any():
                    continue
                mf = _frag_for(m, smis)
                e1 = np.array([e1_scores.get(m, {}).get(s, np.nan) for s in smis], dtype=np.float64)

                comb = 0.70 * _znorm(gfp)
                if np.isfinite(mf).sum() >= 2:
                    comb = comb + 0.30 * _znorm(mf)
                if np.isfinite(e1).sum() >= 2:
                    comb = comb + 0.15 * _znorm(e1)

                is_locked = (
                    direct_hits.get(m, 0.0) >= 0.80
                    or lib_max.get(m, 0.0) >= 0.80
                    or e1_margin.get(m, 0.0) >= 0.80
                )
                is_blind_or_neg = (m in neg_mids) or (m not in mh_mids)
                w_top = 0.22 if is_blind_or_neg else 0.15
                w_mid = 0.30 if is_blind_or_neg else 0.22
                if is_locked:
                    h3_locked += 1
                    w_mid = 0.20

                # Rank by combined score
                n_order = np.argsort(-np.where(np.isfinite(comb), comb, -1e9), kind='stable')
                n_rank = np.empty(n, dtype=np.float64)
                n_rank[n_order] = np.arange(1, n + 1, dtype=np.float64)
                b_rank = np.arange(1, n + 1, dtype=np.float64)

                if is_locked:
                    lead = 0
                else:
                    f0 = sm_b[smis[0]][1] if smis[0] in sm_b else ''
                    same_fm_mask = np.array([
                        (sm_b[s][1] == f0) if (f0 and s in sm_b and sm_b[s][1]) else (not f0)
                        for s in smis
                    ], dtype=bool)
                    same_fm_mask[0] = True
                    top_sc = (1.0 / (3.0 + b_rank)) + (w_top / (3.0 + n_rank))
                    top_sc = np.where(same_fm_mask, top_sc, -1e9)
                    lead = int(np.argsort(-top_sc, kind='stable')[0])

                mid_sc = (1.0 / (3.0 + b_rank)) + (w_mid / (3.0 + n_rank))
                mid_ord = [int(i) for i in np.argsort(-mid_sc, kind='stable') if int(i) != lead]
                new_order = [lead] + mid_ord
                new_smis = [smis[i] for i in new_order]

                # Deduplicate InChIKey14 safely preserving order
                dedup_smis, seen_ik = [], set()
                for s in new_smis:
                    ik = sm_b[s][0] if s in sm_b else s
                    if ik not in seen_ik:
                        seen_ik.add(ik)
                        dedup_smis.append(s)
                if dedup_smis and dedup_smis != smis:
                    if dedup_smis[0] != smis[0]:
                        h3_top1 += 1
                    listed_by_mid[m] = dedup_smis[:25]
                    h3_changed += 1

        out_df = pd.DataFrame(
            [(m, ';'.join(listed_by_mid[m][:25])) for m in sample_ids],
            columns=['molecule_id', 'smiles'],
        )
        _atomic_write(out_df, sub_path, sample_ids, 'combined_hooks')
        return dict(
            status='ok',
            molecules=len(sample_ids),
            hook1_changed=h1_changed,
            hook1_rescued=h1_rescued,
            hook2_changed=h2_changed,
            hook2_inserted=h2_inserted,
            hook3_locked=h3_locked,
            hook3_changed=h3_changed,
            hook3_top1_swaps=h3_top1,
            neg_mids=len(neg_mids),
            glacier_blind_mids=len(set(sample_ids) - mh_mids),
            e1_score_mols=len(e1_scores),
            frag_cached_mols=len(frag_cached),
            seconds=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        sub_path.write_bytes(orig_bytes)
        return dict(status='fallback', error=f'{type(exc).__name__}: {str(exc)[:300]}', seconds=round(time.monotonic() - t0, 2))
    finally:
        if scorer is not None:
            scorer.close()
        if pool is not None:
            pool.shutdown(wait=True)
