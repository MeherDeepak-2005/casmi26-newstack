# ===== PROXY-LB SETUP: masked input overlay (analysis/proxy/proxy_setup.py) =====
# Every '/kaggle/input' path in this notebook (all embedded layers) was rewritten to PXIN at build time.
# This cell builds PXIN as a mirror of /kaggle/input with file symlinks, then replaces:
#   competition test.parquet / sample_submission.csv  -> the proxy panel
#   competition train.parquet                          -> rows of masked identity groups removed
#   MassBank spectra.parquet, GNPS extlib, ext2         -> masked rows removed / zeroed
#   train-structure lists (train_structs.parquet etc.)  -> masked rows renamed and fingerprints zeroed
#   small code/text files mentioning /kaggle/input      -> rewritten to PXIN
# Masks: scope 'all' (classes 2 and 3) drops every spectrum of the identity group; scope 'enveda'
# (class 1) drops only enveda-180 / enveda-np-examples spectra, keeping other public libraries.
import json as _px_json, os as _px_os, shutil as _px_sh, time as _px_time
from pathlib import Path as _PxPath
import numpy as _px_np, pandas as _px_pd, pyarrow as _px_pa, pyarrow.parquet as _px_pq

PROXY_PANEL = '__PANEL__'
PXIN = _PxPath('/tmp/pxin')
_PX_REAL = _PxPath('/kaggle/' + 'input')          # split so the build-time rewrite leaves it alone
_PX_ENVEDA = {'enveda-180', 'enveda-np-examples'}
_px_t0 = _px_time.time()

_px_panel_dir = next(p.parent for p in _PX_REAL.rglob('mask_ik14.parquet') if p.parent.name == PROXY_PANEL)
_PX_PANEL_ROOT = _px_panel_dir.parent
_px_mask = _px_pd.read_parquet(_px_panel_dir / 'mask_ik14.parquet')
PX_ALL = set(_px_mask.loc[_px_mask.scope == 'all', 'inchikey14'])
PX_ENV = set(_px_mask.loc[_px_mask.scope == 'enveda', 'inchikey14'])
PX_AUDIT = {'panel': PROXY_PANEL, 'mask_all': len(PX_ALL), 'mask_enveda': len(PX_ENV), 'files': {}}
print(f'PROXY panel {PROXY_PANEL}: {len(PX_ALL)} keys fully masked, {len(PX_ENV)} keys enveda-masked')

# 1. mirror /kaggle/input (real dirs, file symlinks; the panel dataset itself is left out)
if PXIN.exists():
    _px_sh.rmtree(PXIN)
for _d, _dirs, _files in _px_os.walk(_PX_REAL, followlinks=True):
    _d = _PxPath(_d)
    if _PX_PANEL_ROOT == _d or _PX_PANEL_ROOT in _d.parents:
        _dirs[:] = []
        continue
    _t = PXIN / _d.relative_to(_PX_REAL)
    _t.mkdir(parents=True, exist_ok=True)
    for _f in _files:
        _px_os.symlink(_d / _f, _t / _f)


def _px_replace(link, writer):
    """Swap one mirrored symlink for a real (masked) file."""
    link = _PxPath(link)
    src = link.resolve()
    link.unlink()
    info = writer(src, link)
    PX_AUDIT['files'][str(link.relative_to(PXIN))] = info
    print('  masked', link.relative_to(PXIN), info, flush=True)


def _px_ik14(col):
    return col.astype(str).str[:14]


# 2. competition files
_px_comp = [p.parent for p in PXIN.rglob('sample_submission.csv') if (p.parent / 'train.parquet').exists()]
assert len(_px_comp) == 1, _px_comp
_px_comp = _px_comp[0]
for _f in ('test.parquet', 'sample_submission.csv'):
    (_px_comp / _f).unlink(missing_ok=True)
    _px_sh.copy(_px_panel_dir / _f, _px_comp / _f)


def _px_mask_train(src, dst):
    pf = _px_pq.ParquetFile(src)
    writer, kept, dropped = None, 0, 0
    all_arr, env_arr = _px_pa.array(sorted(PX_ALL)), _px_pa.array(sorted(PX_ENV))
    env_libs = _px_pa.array(sorted(_PX_ENVEDA))
    import pyarrow.compute as pc
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        ik, lib = t.column('inchikey14'), t.column('ingest_lib')
        drop = pc.or_(pc.is_in(ik, value_set=all_arr),
                      pc.and_(pc.is_in(ik, value_set=env_arr), pc.is_in(lib, value_set=env_libs)))
        keep = pc.invert(pc.fill_null(drop, False))
        t2 = t.filter(keep)
        dropped += t.num_rows - t2.num_rows
        kept += t2.num_rows
        if writer is None:
            writer = _px_pq.ParquetWriter(dst, t.schema, compression='zstd')
        writer.write_table(t2)
    writer.close()
    return {'kept': kept, 'dropped': dropped}


_px_replace(_px_comp / 'train.parquet', _px_mask_train)


# 3. other spectral libraries (scope 'all' only: they hold no enveda spectra)
def _px_mask_rows_parquet(key_col):
    def w(src, dst):
        df = _px_pd.read_parquet(src)
        bad = _px_ik14(df[key_col]).isin(PX_ALL)
        df[~bad].to_parquet(dst, index=False)
        return {'rows': int(len(df)), 'dropped': int(bad.sum())}
    return w


for _p in list(PXIN.rglob('spectra.parquet')):
    _cols = _px_pq.read_schema(_p.resolve()).names
    if 'mzs' in _cols and 'inchikey' in _cols:
        _px_replace(_p, _px_mask_rows_parquet('inchikey'))

# GNPS extlib: ext_meta.parquet + aligned [N,128] ext_mz/ext_in -> zero masked intensity rows, rename keys
for _meta in list(PXIN.rglob('ext_meta.parquet')):
    _df = _px_pd.read_parquet(_meta.resolve())
    _bad = _px_ik14(_df.inchikey14).isin(PX_ALL).to_numpy()
    if _bad.any():
        def _w_meta(src, dst, _df=_df, _bad=_bad):
            d = _df.copy()
            d.loc[_bad, 'inchikey14'] = 'PXMASKED' + _px_pd.Series(_px_np.flatnonzero(_bad)).astype(str).str.zfill(6).values
            d.loc[_bad, 'normalized_smiles'] = 'C'
            d.to_parquet(dst, index=False)
            return {'rows': int(len(d)), 'renamed': int(_bad.sum())}
        _px_replace(_meta, _w_meta)
        _in = _meta.parent / 'ext_in.npy'
        if _in.exists():
            def _w_in(src, dst, _bad=_bad):
                a = _px_np.load(src)
                assert a.shape[0] == len(_bad)
                a[_bad] = 0
                _px_np.save(dst, a)
                return {'rows': int(a.shape[0]), 'zeroed': int(_bad.sum())}
            _px_replace(_in, _w_in)

# optional ext2 flat library: meta + offsets + flat arrays -> zero masked intensity spans
for _meta in list(PXIN.rglob('ext2_meta.parquet')):
    _df = _px_pd.read_parquet(_meta.resolve())
    _kc = next(c for c in ('inchikey14', 'inchikey', 'ik14') if c in _df.columns)
    _bad = _px_ik14(_df[_kc]).isin(PX_ALL).to_numpy()
    if _bad.any():
        _off = _px_np.load((_meta.parent / 'ext2_offsets.npy').resolve())
        def _w_flat(src, dst, _bad=_bad, _off=_off):
            a = _px_np.load(src)
            for i in _px_np.flatnonzero(_bad):
                a[_off[i]:_off[i + 1]] = 0
            _px_np.save(dst, a)
            return {'zeroed_spectra': int(_bad.sum())}
        _px_replace(_meta.parent / 'ext2_in_flat.npy', _w_flat)
        def _w_m2(src, dst, _bad=_bad, _kc=_kc, _df=_df):
            d = _df.copy()
            d.loc[_bad, _kc] = 'PXMASKED' + _px_pd.Series(_px_np.flatnonzero(_bad)).astype(str).str.zfill(6).values
            d.to_parquet(dst, index=False)
            return {'renamed': int(_bad.sum())}
        _px_replace(_meta, _w_m2)


# 4. train-structure lists derived from train.parquet (a masked structure must not look 'library-known')
def _px_struct_list(p):
    df = _px_pd.read_parquet(p.resolve())
    kc = next((c for c in ('inchikey14', 'ik14', 'key', 'inchikey') if c in df.columns), None)
    if kc is None:
        return
    bad = _px_ik14(df[kc]).isin(PX_ALL).to_numpy()
    if not bad.any():
        return
    def w(src, dst):
        d = df.copy()
        d.loc[bad, kc] = 'PXMASKED' + _px_pd.Series(_px_np.flatnonzero(bad)).astype(str).str.zfill(6).values
        for c in d.columns:
            if 'smiles' in c.lower():
                d.loc[bad, c] = 'C'
        d.to_parquet(dst, index=False)
        return {'rows': int(len(d)), 'renamed': int(bad.sum())}
    _px_replace(p, w)
    for npy in p.parent.glob('train_*.npy'):          # row-aligned arrays next to the list
        arr = _px_np.load(npy.resolve(), mmap_mode='r')
        if arr.shape[0] == len(df):
            def wa(src, dst):
                a = _px_np.load(src)
                a[bad] = 0
                _px_np.save(dst, a)
                return {'zeroed': int(bad.sum())}
            _px_replace(npy, wa)


for _p in list(PXIN.rglob('train_structs.parquet')):
    _px_struct_list(_p)

# 5. small text/code files that hard-code the input root
_px_n = 0
for _p in list(PXIN.rglob('*')):
    if _p.is_symlink() and _p.suffix in ('.py', '.sh', '.json', '.yaml', '.yml', '.cfg', '.txt', '.ipynb'):
        _r = _p.resolve()
        if _r.stat().st_size < 5_000_000:
            try:
                _s = _r.read_text()
            except Exception:
                continue
            if str(_PX_REAL) in _s:
                _p.unlink()
                _p.write_text(_s.replace(str(_PX_REAL), str(PXIN)))
                _px_n += 1
PX_AUDIT['text_files_rewritten'] = _px_n
PX_AUDIT['setup_seconds'] = round(_px_time.time() - _px_t0, 1)
_PxPath('/kaggle/working/proxy_capture').mkdir(parents=True, exist_ok=True)
_PxPath('/kaggle/working/proxy_capture/mask_audit.json').write_text(_px_json.dumps(PX_AUDIT, indent=1))
print(f'PROXY overlay ready in {PX_AUDIT["setup_seconds"]} s; {_px_n} text files rewritten')
