# ===== Forward MS/MS Isomer Fusion v2 (guarded), run after the overlay =====
# exp355 ICE+GL rerank_multi (top 25, base 1/(i+1), lambdas 0.5/0.5) on the overlay's order, so isomers are decided by
# popularity AND simulated spectra. GLACIER: real [M+H]+ (+ proxies). Session guard; validated atomic write.
ICEGL_GL_POLICY = 'H1N1'   # 'H1N1' | 'N1' | 'AS355' (= exp355 GL input)
import os, re, sys as _sys, time, json, math, shutil as _fw_shutil
from pathlib import Path
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as _rdmd
RDLogger.DisableLog("rdApp.*")

_t0_fwd = time.time()
_FW = dict(policy=ICEGL_GL_POLICY, status='not run')
_FW_SITE = '/kaggle/working/ice_site'
_FW_PROTON, _FW_NH4, _FW_H2O, _FW_CUT = 1.007276, 18.033823, 18.010565, 1.5


def _fw_left():
    _t = globals().get('NB_T0')
    if not isinstance(_t, (int, float)):
        return float('inf')
    return 8.75 * 3600 - (time.time() - float(_t)) - 300.0


def _fw_budget(nominal):
    left = _fw_left()
    grace = 300.0 if left > nominal + 600.0 else 60.0
    return min(float(nominal), left - grace - 60.0), grace


def _fw_keep_below(sp, cut):
    keep = [(float(m), float(i)) for m, i in zip(sp.get('mz') or [], sp.get('it') or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp):
    """[M+NH4]+ / [M-H2O+H]+ positive spectrum -> relabelled [M+H]+ proxy (frozen n1_proxy), or None."""
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == '[M-H2O+H]+':
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct='[M+H]+', mode='positive')
    return out


def _fw_gl_items(items_cov, items_all, policy):
    """GLACIER runner input per policy; items stay aligned with the ICE input (same molecules, same order)."""
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        assert ic['mid'] == ia['mid'], 'item order'
        sp = list(ic['spectra'])
        if policy != 'AS355':
            real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
            prox = [p for p in (_fw_proxy(s) for s in ia['spectra']) if p is not None]
            if policy == 'H1N1':
                if real_h:
                    st['na_dropped'] += len(sp) - len(real_h)
                    st['h_only'] += int(len(sp) != len(real_h))
                    sp = real_h
                else:
                    sp = prox
            elif not sp:                                         # 'N1': only molecules exp355 left without spectra
                sp = prox
            if prox and sp is prox:
                st['proxy_mols'] += 1
                st['proxy_spectra'] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


def _fw_selftest():
    nh4 = dict(mz=[100.0, 250.0, 281.0, 281.6, 300.0], it=[0.2, 1.0, 0.5, 0.4, 0.9], prec=300.0,
               adduct='[M+NH4]+', mode='positive')
    p = _fw_proxy(nh4)
    assert p and p['adduct'] == '[M+H]+' and abs(p['prec'] - (300.0 - _FW_NH4 + _FW_PROTON)) < 1e-9
    assert p['mz'] == [100.0, 250.0, 281.0], p['mz']
    wl = dict(mz=[90.0, 180.0, 199.0], it=[1.0, 0.5, 0.3], prec=200.0, adduct='[M-H2O+H]+', mode='positive')
    q = _fw_proxy(wl)
    assert q and abs(q['prec'] - (200.0 + _FW_H2O)) < 1e-9 and q['mz'] == [90.0, 180.0]
    assert _fw_proxy(dict(nh4, mode='negative')) is None and _fw_proxy(dict(nh4, adduct='[M+Na]+')) is None
    assert _fw_proxy(dict(nh4, mz=[299.0], it=[1.0])) is None
    hi = dict(mid='a', cands=['x'], spectra=[dict(nh4, adduct='[M+H]+'), dict(nh4, adduct='[M+Na]+'), nh4])
    cov = dict(hi, spectra=hi['spectra'][:2])
    g, _ = _fw_gl_items([cov, dict(mid='b', cands=['y'], spectra=[])],
                        [hi, dict(mid='b', cands=['y'], spectra=[nh4])], 'H1N1')
    assert [s['adduct'] for s in g[0]['spectra']] == ['[M+H]+'] and g[1]['spectra'][0]['prec'] < 300.0
    g, _ = _fw_gl_items([cov, dict(mid='b', cands=['y'], spectra=[])],
                        [hi, dict(mid='b', cands=['y'], spectra=[nh4])], 'N1')
    assert len(g[0]['spectra']) == 2 and len(g[1]['spectra']) == 1
    g, _ = _fw_gl_items([cov], [hi], 'AS355')
    assert g[0]['spectra'] == cov['spectra']
    return 'ok'


def _fw_meta(workdir, name):
    try:
        m = json.load(open(os.path.join(workdir, name + '.meta.json')))
        return {k: m.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_scored', 'seconds')}
    except Exception:
        return None


try:
    try:
        _FW['selftest'] = _fw_selftest()
    except Exception as _e:
        _FW['selftest'] = f'failed ({type(_e).__name__}): policy AS355'
        ICEGL_GL_POLICY = _FW['policy'] = 'AS355'
    _sub_path = (Path(ROOT) / 'submission.csv') if 'ROOT' in globals() else Path('/kaggle/working/submission.csv')
    import pandas as pd
    _sub_df = pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
    _sub_orig = _sub_df.copy()
    _col = 'smiles' if 'smiles' in _sub_df.columns else 'predicted_smiles'
    _test_hits = sorted([p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))
    _test_df = pd.read_parquet(_test_hits[0])
    _gl_hits = sorted([p for p in Path('/kaggle/input').rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
    _ice_hits = sorted([p for p in Path('/kaggle/input').rglob('fuse.py') if 'iceberg' in str(p).lower()], key=lambda p: len(str(p)))
    if not (_gl_hits and _ice_hits and len(_sub_df) > 0):
        _FW['status'] = 'simulator packages not attached: submission unchanged'
    else:
        _gl_pkg = str(_gl_hits[0].parent)
        _ice_pkg = str(_ice_hits[0].parent)
        _sys.path.insert(0, _gl_pkg)
        _sys.path.insert(0, _ice_pkg)
        import gl_fuse as _gl_fuse
        import fuse as _ice_fuse

        _cands_by_mid, _formulas_by_mid, _all_cands_by_mid, _seps_by_mid = {}, {}, {}, {}
        for _row in _sub_df.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _raw = str(getattr(_row, _col))
            _sep = ';' if ';' in _raw else ' '
            _seps_by_mid[_mid] = _sep
            _cands = [s for s in _raw.split(_sep) if s]
            _all_cands_by_mid[_mid] = _cands
            _top25 = _cands[:25]
            if len(_top25) < 2:
                continue
            _fms = [_rdmd.CalcMolFormula(Chem.MolFromSmiles(str(_smi))) if Chem.MolFromSmiles(str(_smi)) is not None else '' for _smi in _top25]
            _formulas_by_mid[_mid] = _fms
            _ice_cands = _ice_fuse.ice_candidates(_top25, _fms, top_n=25)
            if _ice_cands:
                _cands_by_mid[_mid] = _ice_cands

        if not _cands_by_mid:
            _FW['status'] = 'no multi-isomer groups: submission unchanged'
        else:
            _items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)
            _gl_items = _items
            try:
                if ICEGL_GL_POLICY != 'AS355':
                    _items_all = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=False)
                    _gl_items, _FW['gl_input'] = _fw_gl_items(_items, _items_all, ICEGL_GL_POLICY)
            except Exception as _e:
                _gl_items, _FW['gl_input'] = _items, f'failed ({type(_e).__name__}): exp355 GLACIER input kept'
            _FW['molecules'] = len(_items)
            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))
            _dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            _ice_out, _gl_out = {}, {}
            _b, _g = _fw_budget(1500.0)
            if _b >= 120.0:
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=_b, site=_FW_SITE, grace_s=_g)
                _FW['ice'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/ice_work', 'ice_out.json'))
                _b, _g = _fw_budget(1500.0)
                if _b >= 120.0:
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=_b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=_g)
                    _FW['gl'] = dict(budget=round(_b), meta=_fw_meta('/kaggle/working/gl_work', 'gl_out.json'))
                else:
                    _FW['gl'] = 'skipped: session guard'
            else:
                _FW['ice'] = 'skipped: session guard'
            if not isinstance(_ice_out, dict):
                _ice_out = {}
            if not isinstance(_gl_out, dict):
                _gl_out = {}
            print(f"ICE+GL finished in {time.time() - _t0_fwd:.1f}s (ice={len(_ice_out)}, gl={len(_gl_out)})", flush=True)

            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m, _gl_m = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))

            _new_df = _sub_orig.copy()
            _new_df[_col] = _new_preds
            assert _new_df.molecule_id.tolist() == _sub_orig.molecule_id.tolist(), 'molecule order changed'
            for _a, _b2 in zip(_sub_orig[_col], _new_df[_col]):
                _sa, _sb = sorted(s for s in re.split('[; ]', _a) if s), sorted(s for s in re.split('[; ]', _b2) if s)
                assert _sa == _sb, 'candidate set changed'
            _tmp = _sub_path.with_name('submission.icegl2.tmp.csv')
            _new_df.to_csv(_tmp, index=False)
            assert pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_new_df), 'round trip'
            _fw_shutil.copyfile(_sub_path, _sub_path.with_name('submission_pre_icegl2.csv'))
            os.replace(_tmp, _sub_path)
            _FW.update(status='written', reranked=_n_reranked, r1_isomer_swaps=_n_r1_moved,
                       ice_mols=sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values())),
                       gl_mols=sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values())))
            print(f"ICE+GL rerank_multi complete: reranked={_n_reranked}/{len(_sub_df)}, R1_isomer_swaps={_n_r1_moved}", flush=True)
except Exception as _e:
    _FW['status'] = f'fallback, submission unchanged: {type(_e).__name__}: {str(_e)[:200]}'
_FW['seconds'] = round(time.time() - _t0_fwd, 1)
print(f"[icegl2] {'scoring run' if globals().get('IS_RERUN') else 'commit dry run'} "
      f"{'ok' if _FW.get('selftest') == 'ok' and not str(_FW['status']).startswith('fallback') else 'CHECK'}: {json.dumps(_FW, default=str)}", flush=True)
