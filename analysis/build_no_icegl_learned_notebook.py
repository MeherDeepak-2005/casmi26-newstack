"""Rebuild the locally adapted no-ICEGL notebook from its saved baseline."""
import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / 'kernels/graph_ensemble_no_icegl'
BASE = ROOT / 'analysis/out/no_icegl_learned_update/before.ipynb'
TARGET = KERNEL / 'casmi26-graph-ensemble-no-icegl.ipynb'


def unpack(source):
    m = re.search(r"b85decode\('([^']+)'\)", source)
    if not m:
        raise ValueError('Missing compressed notebook cell')
    return lzma.decompress(base64.b85decode(m.group(1))).decode()


def pack(source):
    raw = source.encode()
    encoded = base64.b85encode(lzma.compress(raw)).decode()
    return ("import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
            f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode({encoded!r}))\n"
            f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == {hashlib.sha256(raw).hexdigest()!r}\n"
            "exec(compile(_v66ag_body, 'embedded_cell', 'exec'))\n")


def main():
    nb = json.loads(BASE.read_text())
    body = unpack(''.join(nb['cells'][6]['source']))
    parsed = ast.parse(body)
    pins = {n.targets[0].id: ast.literal_eval(n.value) for n in parsed.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    frozen = json.loads(base64.b64decode(pins['FROZEN_B64']))
    metadata = json.loads((KERNEL / 'kernel-metadata.json').read_text())
    if not metadata.get('enable_gpu', False):
        cell28 = ''.join(frozen['cells'][28]['source'])
        old = """    # Do not initialize a parent CUDA context before the source's Engine2 subprocess.
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    assert gpu and gpu.strip(), gpu
"""
        assert cell28.count(old) == 1
        cell28 = cell28.replace(old, "    gpu = 'none (CPU-only kernel)'\n")
        frozen['cells'][28]['source'] = cell28.splitlines(keepends=True)
    cell = ''.join(frozen['cells'][39]['source'])
    assert cell.count('POOLPOP_MU = 0.15') == 1
    cell = cell.replace('POOLPOP_MU = 0.15', 'POOLPOP_MU = 0.0')
    anchor = "assert len(POOL_POP) == len(P.key), (len(POOL_POP), len(P.key))\n"
    assert cell.count(anchor) == 1
    cell = cell.replace(anchor, anchor + "from learned_pipeline import initialise\n"
        "LEARNED_ENGINE = initialise(te, P.key, POOL_POP, find('pool_meta.parquet'),\n"
        "    os.path.dirname(find('graph_d7.pt')), 'learned_reranker_audit.json')\n")
    anchor = '                order = np.argsort(-score, kind=\'stable\')\n'
    assert cell.count(anchor) == 1
    cell = cell.replace(anchor, '                order = LEARNED_ENGINE.choose_order(mid, C, score, lib_max)\n')
    # POOLPOP formerly marked generated formulas while reranking; retain that marker.
    old = 'forms.append(C.formula[i]); pids_.append(int(C.pid[i]))'
    assert cell.count(old) == 1
    cell = cell.replace(old, "forms.append(C.formula[i] + ('|gen' if int(C.pid[i]) < 0 else '')); pids_.append(int(C.pid[i]))")
    cell += "\nLEARNED_ENGINE.finalize()\n"
    frozen['cells'][39]['source'] = cell.splitlines(keepends=True)
    # This no-ICEGL notebook deliberately never runs either forward model.
    # The original smoke receipt required their CUDA metadata even though the
    # frozen no-ICEGL stage explicitly reports them as skipped.
    cell50 = ''.join(frozen['cells'][50]['source'])
    start = cell50.index("    stages = {}\n")
    end = cell50.index("    payload = {\n", start)
    original = cell50[start:end]
    assert "meta['device'].startswith('cuda')" in original
    replacement = """    stages = {}
    for stage, stage_key in [('ice', 'ice'), ('gl', 'glacier')]:
        path = Path(f'{stage}_work/{stage}_out.json.meta.json')
        assert not path.exists(), f'Unexpected forward-model output: {path}'
        meta = scope['_stage_meta'][stage_key]
        assert meta.get('status') == 'skipped_no_icegl', (stage, meta)
        stages[stage] = meta
"""
    cell50 = cell50[:start] + replacement + cell50[end:]
    frozen['cells'][50]['source'] = cell50.splitlines(keepends=True)
    raw = json.dumps(frozen, ensure_ascii=False, separators=(',', ':')).encode()
    pins['FROZEN_B64'] = base64.b64encode(raw).decode()
    pins['FROZEN_SHA256'] = hashlib.sha256(raw).hexdigest()
    names = ['combined_hooks.py', 'learned_pipeline.py', 'learned_reranker.py',
             'learned_reranker_model.json', 'learned_reranker_manifest.json']
    for name in names:
        pins['MODULES'][name] = (KERNEL / name).read_text()
    pins['MODULE_SHA256'] = {k: hashlib.sha256(v.encode()).hexdigest() for k,v in pins['MODULES'].items()}
    body = '\n'.join(f'{name} = {pins[name]!r}' for name in
        ['MODEL_PINS', 'MODULES', 'MODULE_SHA256', 'FROZEN_SHA256', 'FROZEN_B64']) + '''
# Validate portable assets in both fast-commit and scoring modes, without torch.
import ast as _learn_ast, hashlib as _learn_hash, json as _learn_json
for _name, _source in MODULES.items():
    assert _learn_hash.sha256(_source.encode()).hexdigest() == MODULE_SHA256[_name], _name
    if _name.endswith('.py'): _learn_ast.parse(_source)
_learn_manifest = _learn_json.loads(MODULES['learned_reranker_manifest.json'])
assert _learn_hash.sha256(MODULES['learned_reranker_model.json'].encode()).hexdigest() == _learn_manifest['model_sha256']
assert _learn_hash.sha256(MODULES['learned_reranker.py'].encode()).hexdigest() == _learn_manifest['runtime_source_sha256']
assert _learn_json.loads(MODULES['learned_reranker_model.json'])['feature_order'] == _learn_manifest['feature_order']
print('Learned Engine 1 portable sources and model verified')
'''
    nb['cells'][6]['source'] = pack(body).splitlines(keepends=True)
    # Preserve each cell's original RUN_PIPELINE guard while adapting the
    # three legacy neural scoring commands to the configured accelerator.
    metadata = json.loads((KERNEL / 'kernel-metadata.json').read_text())
    if not metadata.get('enable_gpu', False):
        wrapper = ''.join(nb['cells'][2]['source'])
        decoded = unpack(wrapper)
        assert decoded.count("'GPU required'") == 1
        decoded = decoded.replace("'GPU required'", "'CPU / GPU automatic'")
        raw = decoded.encode()
        wrapper, count = re.subn(r"(?<=b85decode\(')[^']+(?='\))",
            lambda _: base64.b85encode(lzma.compress(raw)).decode(), wrapper)
        assert count == 1
        wrapper, count = re.subn(r"(?<=hexdigest\(\) == ')[0-9a-f]{64}(?=')",
            hashlib.sha256(raw).hexdigest(), wrapper)
        assert count == 1
        nb['cells'][2]['source'] = wrapper.splitlines(keepends=True)
        for idx, outputs in [(7, ['neural_candidate_features.parquet',
                                  'outsider_neural_features.parquet']),
                             (9, ['outsider_public.parquet'])]:
            wrapper = ''.join(nb['cells'][idx]['source'])
            decoded = unpack(wrapper)
            for output in outputs:
                old = f"ROOT / '{output}', 'cuda']"
                assert decoded.count(old) == 1, (idx, output)
                decoded = decoded.replace(old, f"ROOT / '{output}', 'cpu']")
            raw = decoded.encode()
            encoded = base64.b85encode(lzma.compress(raw)).decode()
            wrapper, count = re.subn(r"(?<=b85decode\(')[^']+(?='\))", lambda _: encoded, wrapper)
            assert count == 1
            wrapper, count = re.subn(r"(?<=hexdigest\(\) == ')[0-9a-f]{64}(?=')",
                hashlib.sha256(raw).hexdigest(), wrapper)
            assert count == 1
            nb['cells'][idx]['source'] = wrapper.splitlines(keepends=True)
    nb['cells'][0]['source'] = ['# CASMI26 | Learned DB + neural reranking in Engine 1 (no ICE/GL)\n',
        '\n', 'The full pool-backed Engine 1 candidate set is reranked by a pretrained model before its top-60 cutoff. Later original pipeline rules, including analog insertion, remain active. Fast commit verifies the portable files and writes the sample submission without running inference.\n']
    nb['cells'][43]['source'] = '''# Learned Engine 1 audit; no final hand-blended ensemble is run.
import json as _learn_json
from pathlib import Path as _LearnPath
_learn_audit = _LearnPath('/kaggle/working') / 'learned_reranker_audit.json'
if globals().get('RUN_PIPELINE', False):
    assert _learn_audit.is_file(), 'Learned Engine 1 audit missing'
    _learn_report = _learn_json.loads(_learn_audit.read_text())
    assert _learn_report['status'] == 'ok', _learn_report
else:
    _learn_report = {'status': 'fast_commit_skipped', 'queries_ranked': 0, 'fallbacks': []}
    _learn_audit.write_text(_learn_json.dumps(_learn_report, indent=2))
print('[learned Engine 1]', _learn_report)
'''.splitlines(keepends=True)
    TARGET.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
