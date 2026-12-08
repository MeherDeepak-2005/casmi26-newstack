"""Offline verification for fast-commit & no-ICE/GL combined ensemble notebook."""
import ast
import base64
import hashlib
import json
import lzma
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path('/Users/meher/Downloads/Python/ML/kaggle/enveda-casmi26-ms-structure-id')
NB_PATH = ROOT_DIR / 'kernels/graph_ensemble_no_icegl/casmi26-graph-ensemble-no-icegl.ipynb'
ASSETS_DIR = ROOT_DIR / 'kernels/graph_ensemble/assets'
COMP_DIR = ROOT_DIR / 'data'


def test_notebook_ast_and_frozen_patches():
    nb = json.loads(NB_PATH.read_text(encoding='utf-8'))
    assert len(nb['cells']) == 46
    for idx, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        if src.strip():
            ast.parse(src)

    # Verify Cell 1 config & Cell 6 patched FROZEN_B64
    # Every compressed Python cell remains syntactically valid, and the three
    # legacy neural subprocesses receive the CPU device in the CPU kernel.
    decoded = {}
    for idx, cell in enumerate(nb['cells']):
        source = ''.join(cell['source'])
        match = re.search(r"b85decode\('([^']+)'\)", source)
        if match:
            body = lzma.decompress(base64.b85decode(match.group(1))).decode()
            ast.parse(body)
            decoded[idx] = body
    metadata = json.loads((NB_PATH.parent / 'kernel-metadata.json').read_text())
    assert metadata['enable_gpu'] is False
    for idx, name in [(7, 'neural_candidate_features.parquet'),
                      (7, 'outsider_neural_features.parquet'),
                      (9, 'outsider_public.parquet')]:
        assert f"ROOT / '{name}', 'cpu']" in decoded[idx]
        assert f"ROOT / '{name}', 'cuda']" not in decoded[idx]
    assert 'GPU required' not in decoded[2]

    c1 = ''.join(nb['cells'][1]['source'])
    assert "COMMIT_MODE = 'fast'" in c1

    src6 = ''.join(nb['cells'][6]['source'])
    m = re.search(r"b85decode\('([^']+)'\)", src6)
    txt6 = lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')
    ns6 = {}
    exec(compile(txt6, 'cell6', 'exec'), ns6)
    frozen_raw = base64.b64decode(ns6['FROZEN_B64'])
    assert hashlib.sha256(frozen_raw).hexdigest() == ns6['FROZEN_SHA256']
    assert hashlib.sha256(ns6['MODULES']['export_evidence.py'].encode('utf-8')).hexdigest() == ns6['MODULE_SHA256']['export_evidence.py']

    fnb = json.loads(frozen_raw.decode('utf-8'))
    c39 = ''.join(fnb['cells'][39]['source'])
    assert c39.index('LEARNED_ENGINE = initialise') < c39.index('for gi, (mid, sub)')
    assert c39.index('choose_order(mid, C, score, lib_max)') < c39.index('if len(smis) >= TOPN')
    assert 'POOLPOP_MU = 0.0' in c39
    assert 'run_combined_ensemble' not in ''.join(nb['cells'][43]['source'])
    for name in ['learned_pipeline.py', 'learned_reranker.py', 'combined_hooks.py', 'learned_reranker_model.json', 'learned_reranker_manifest.json']:
        assert hashlib.sha256(ns6['MODULES'][name].encode()).hexdigest() == ns6['MODULE_SHA256'][name]
    c50 = ''.join(fnb['cells'][50]['source'])
    assert "meta.get('status') == 'skipped_no_icegl'" in c50
    assert "assert not path.exists()" in c50
    assert "meta['device'].startswith('cuda')" not in c50
    c26 = ''.join(fnb['cells'][26]['source'])
    assert 'simulator_rdkit_wheel' not in c26
    c41 = ''.join(fnb['cells'][41]['source'])
    assert 'run_ice(' not in c41 and 'run_gl(' not in c41
    c48 = ''.join(fnb['cells'][48]['source'])
    assert "assert _stage_meta['ice'].get('status') == 'ok'" not in c48
    assert "assert _stage_meta['glacier'].get('status') == 'ok'" not in c48

    # Test _FallbackGlFuse directly inside frozen cell 41 stub
    ns41 = {'os': os, 'sys': __import__('sys'), 'find': lambda pat: (_ for _ in ()).throw(FileNotFoundError(pat))}
    exec(compile(c41.split('def gl_of(m):')[0], 'c41_stub', 'exec'), ns41)
    ord_out = ns41['gl_fuse'].rerank_multi(
        ['CCO', 'OCC', 'CCC'], ['K1', 'K2', 'K3'], [1.0, 0.9, 0.5],
        ['C2H6O', 'C2H6O', 'C3H8'], [{'CCO': 0.1, 'OCC': 0.9}], [0.5], top_n=3,
    )
    assert ord_out[0] == 1 and set(ord_out) == {0, 1, 2}, ord_out
    print('PASS: test_notebook_ast_and_frozen_patches')


def test_scoring_source_materialization_without_inference(tmp_path, monkeypatch):
    """Run the real stage-0 materializer with a stubbed bundle and installer."""
    import sys
    import types
    nb = json.loads(NB_PATH.read_text())
    def decode(idx):
        source = ''.join(nb['cells'][idx]['source'])
        match = re.search(r"b85decode\('([^']+)'\)", source)
        return lzma.decompress(base64.b85decode(match.group(1))).decode()
    source6, source7 = decode(6), decode(7)
    pins = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source6).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {'MODULES', 'MODULE_SHA256', 'FROZEN_B64', 'FROZEN_SHA256', 'MODEL_PINS'}}
    function = next(n for n in ast.parse(source7).body if isinstance(n, ast.FunctionDef)
                    and n.name == 'materialise_sources')
    code = tmp_path / 'code'
    code.mkdir()
    stages = []
    def run_stage(*args, **kwargs):
        stages.append(('stubbed bootstrap', 0, 'ok'))
    monkeypatch.setitem(sys.modules, 'bundle', types.SimpleNamespace(find_bundle=lambda *args: str(tmp_path)))
    import time
    namespace = dict(**pins, ROOT=tmp_path, INPUT=tmp_path, CODE=code, Path=Path,
        sys=types.SimpleNamespace(version_info=(3, 12), path=[], executable=sys.executable),
        hashlib=hashlib, base64=base64, json=json, time=time, STAGES=stages,
        run_stage=run_stage, tiles=lambda items: None, minutes=lambda seconds: '0s')
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'stage0', 'exec'), namespace)
    assert namespace['materialise_sources']() == str(tmp_path)
    assert (code / 'learned_reranker_model.json').read_text() == pins['MODULES']['learned_reranker_model.json']
    assert hashlib.sha256((code / 'frozen_0465.ipynb').read_bytes()).hexdigest() == pins['FROZEN_SHA256']
    assert (code / 'bootstrap.py').is_file()
    assert stages[0][2] == 'ok'


def test_scoring_preflight_cpu_without_nvidia_smi(monkeypatch):
    """Execute the real frozen preflight with CPU-only scoring fixtures."""
    import platform
    import sys
    import types
    import subprocess
    nb = json.loads(NB_PATH.read_text())
    wrapper = ''.join(nb['cells'][6]['source'])
    body = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", wrapper).group(1))).decode()
    assignments = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(body).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == 'FROZEN_B64'}
    frozen = json.loads(base64.b64decode(assignments['FROZEN_B64']))
    source = ''.join(frozen['cells'][28]['source'])
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                    and n.name == '_e004_preflight')
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'cpu_preflight', 'exec'), scope)
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'true')
    monkeypatch.setitem(sys.modules, 'rdkit', types.SimpleNamespace(__version__='2026.03.3'))
    monkeypatch.setattr(platform, 'python_version_tuple', lambda: ('3', '12', '0'))
    monkeypatch.setattr(pd, 'read_parquet', lambda *args, **kwargs: pd.DataFrame({'molecule_id': ['q1']}))
    monkeypatch.setattr(pd, 'read_csv', lambda *args, **kwargs: pd.DataFrame({'molecule_id': ['q1']}))
    def no_nvidia(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi absent on CPU kernel')
    monkeypatch.setattr(subprocess, 'check_output', no_nvidia)
    report = scope['_e004_preflight']({'COMP': '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'})
    assert report['gpu'] == 'none (CPU-only kernel)'
    assert report['input_ids'] == ['q1']


def test_fast_commit_simulation():
    nb = json.loads(NB_PATH.read_text(encoding='utf-8'))
    orig_cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            inp = tdir / 'input'
            comp = inp / 'enveda-casmi26-molecule-id-mass-spectra'
            work = tdir / 'working'
            comp.mkdir(parents=True)
            work.mkdir(parents=True)

            os.symlink(COMP_DIR / 'test.parquet', comp / 'test.parquet')
            os.symlink(COMP_DIR / 'sample_submission.csv', comp / 'sample_submission.csv')
            (comp / 'train.parquet').write_bytes(b'dummy')
            gdir = inp / 'casmi26-graph-ensemble-assets'
            gdir.mkdir(parents=True)
            for fn in ('graph_d7.pt', 'graph_d5.pt', 'spec2mol_r.pt', 'ensemble_infer.py'):
                (gdir / fn).write_bytes(b'ok')
            mdir = inp / 'casmi-spectrum-model-v1'
            mdir.mkdir(parents=True)
            (mdir / 'final_model.pt').write_bytes(b'ok')
            wdir = inp / 'rdkit-2026-3-3-wheel'
            wdir.mkdir(parents=True)
            import sys
            tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
            (wdir / f'rdkit-2026.3.3-{tag}-{tag}-linux_x86_64.whl').write_bytes(b'ok')

            scope = {'__name__': '__main__', 'display': lambda *a, **kw: None}
            for idx, c in enumerate(nb['cells']):
                if c['cell_type'] != 'code':
                    continue
                src = ''.join(c['source'])
                if not src.strip():
                    continue
                if idx == 2:
                    m = re.search(r"b85decode\('([^']+)'\)", src)
                    txt2 = lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')
                    txt2 = txt2.replace("'/kaggle/working'", repr(str(work))).replace("'/kaggle/input'", repr(str(inp)))
                    exec(compile(txt2, f'sim_cell_{idx}', 'exec'), scope)
                else:
                    src_p = src.replace("'/kaggle/working'", repr(str(work))).replace("'/kaggle/input'", repr(str(inp)))
                    exec(compile(src_p, f'sim_cell_{idx}', 'exec'), scope)

            assert scope['RUN_PIPELINE'] is False
            assert (work / 'submission.csv').is_file()
            audit = json.loads((work / 'learned_reranker_audit.json').read_text())
            assert audit['status'] == 'fast_commit_skipped'
            print('PASS: test_fast_commit_simulation')
    finally:
        os.chdir(orig_cwd)



if __name__ == '__main__':
    test_notebook_ast_and_frozen_patches()
    test_fast_commit_simulation()
