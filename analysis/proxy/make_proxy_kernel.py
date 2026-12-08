#!/usr/bin/env python3
"""Generate the masked proxy-LB kernels from the v66ag reproduction notebook.

  python analysis/proxy/make_proxy_kernel.py            # writes kernels/proxy_vis400 and kernels/proxy_np250

Each kernel = v66ag (0.521) with every '/kaggle/input' literal, in every embedded layer, pointed at
/tmp/pxin; a first cell that builds /tmp/pxin as a masked mirror (proxy_setup.py); and a last cell that
packs the per-stage answer lists and candidate features into proxy_capture/.
"""
import base64, copy, hashlib, json, lzma, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import layers_lib as L  # noqa: E402

SRC = ROOT / 'kernels/v66ag_repro/casmi26-nnboost-v66ag-repro.ipynb'
META = ROOT / 'kernels/v66ag_repro/kernel-metadata.json'
PANEL_DATASET = 'meherdeepak2005/casmi26-proxy-panels'
OLD, NEW = '/kaggle/input', '/tmp/pxin'

CAPTURE = r'''# ===== PROXY-LB CAPTURE: keep every per-stage answer list and candidate table =====
import tarfile as _px_tar, json as _px_json2, os as _px_os2, time as _px_time2
from pathlib import Path as _PxP2
_w = _PxP2('/kaggle/working'); _cap = _w / 'proxy_capture'; _cap.mkdir(exist_ok=True)
_keep = [p for p in _w.rglob('*') if p.is_file() and not p.is_symlink() and _cap not in p.parents
         and p.suffix in ('.csv', '.json', '.parquet', '.log', '.txt', '.jsonl')
         and p.stat().st_size < 400_000_000 and 'p2s_code' not in p.parts]
with _px_tar.open(_cap / 'stage_outputs.tar.gz', 'w:gz') as _t:
    for _p in _keep:
        _t.add(_p, arcname=str(_p.relative_to(_w)))
(_cap / 'manifest.json').write_text(_px_json2.dumps(
    {'panel': PROXY_PANEL, 'files': sorted(str(p.relative_to(_w)) for p in _keep),
     'stages': [list(map(str, s)) for s in globals().get('STAGES', [])],
     'finished_utc': _px_time2.strftime('%Y-%m-%dT%H:%M:%SZ', _px_time2.gmtime())}, indent=1))
print('PROXY capture:', len(_keep), 'files ->', _cap / 'stage_outputs.tar.gz')
'''


def rewrite(text, name):
    return text.replace(OLD, NEW)


def verify(nb):
    """Re-walk every layer: no OLD literal left, and every sha256 guard matches its payload."""
    left = sum(t.count(OLD) for n, t in L.iter_layers(nb) if 'PROXY-LB SETUP' not in t)
    assert left == 0, f'{left} {OLD} literals remain'
    for i, c in enumerate(nb['cells']):
        src = ''.join(c['source'])
        for m in L.B85.finditer(src):
            body = lzma.decompress(base64.b85decode(m.group(1)))
            tail = src[m.end():m.end() + 400]
            g = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", tail)
            if g:
                assert hashlib.sha256(body).hexdigest() == g.group(1), f'cell{i}: body guard mismatch'
    for name, text in L.iter_layers(nb):
        for m in L.B64NB.finditer(text):
            h = hashlib.sha256(base64.b64decode(m.group(1))).hexdigest()
            g = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", text)
            assert g and g.group(1) == h, f'{name}: FROZEN_SHA256 mismatch'
        for m in L.PAY.finditer(text):
            body = lzma.decompress(base64.b85decode(m.group(2)))
            assert hashlib.sha256(body).hexdigest() == m.group(1), f'{name}: payload hash mismatch'


def code_cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': src.splitlines(keepends=True)}


def main():
    base = json.loads(SRC.read_text())
    changed = L.patch_notebook(base, rewrite)
    print('layers rewritten:', len(changed))
    setup = (Path(__file__).parent / 'proxy_setup.py').read_text()
    meta0 = json.loads(META.read_text())
    for panel in ('vis400', 'np250'):
        nb = copy.deepcopy(base)
        nb['cells'].insert(1, code_cell(setup.replace('__PANEL__', panel)))
        nb['cells'].append(code_cell(CAPTURE))
        verify(nb)
        out = ROOT / f'kernels/proxy_{panel}'
        out.mkdir(parents=True, exist_ok=True)
        slug = f'casmi26-proxy-v66ag-{panel}'
        (out / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        meta = {k: v for k, v in meta0.items() if k != 'id_no'}
        meta.update(id=f'meherdeepak2005/{slug}', title=slug, code_file=f'{slug}.ipynb', is_private=True)
        meta['dataset_sources'] = meta0['dataset_sources'] + [PANEL_DATASET]
        (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
        print('wrote', out)


if __name__ == '__main__':
    main()
