"""Export the pinned Engine 1 candidate scores before sorting and truncation."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import lzma
import os
from pathlib import Path

import numpy as np
import pandas as pd

from replay_pre_lightgbm import ROOT, fingerprint, validate

NOTEBOOK = ROOT / 'kernels/graph_ensemble/casmi26-graph-ensemble.ipynb'
SCORE = '                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))\n'
QUERY = "te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))"


def source_cells(path):
    notebook = json.loads(path.read_text())
    wrappers = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    source = next(cell for cell in wrappers if cell.startswith('# Upstream V66AG code cell 5,'))
    expr = next(node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'b85decode')
    packed = lzma.decompress(base64.b85decode(ast.literal_eval(expr.args[0])))
    assertions = [node.test.comparators[0] for node in ast.walk(ast.parse(source))
                  if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)]
    if hashlib.sha256(packed).hexdigest() != ast.literal_eval(assertions[0]):
        raise ValueError('Outer pinned notebook cell checksum differs')
    pins = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(packed).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {'FROZEN_B64', 'FROZEN_SHA256'}}
    frozen = base64.b64decode(pins['FROZEN_B64'])
    if hashlib.sha256(frozen).hexdigest() != pins['FROZEN_SHA256']:
        raise ValueError('Frozen pipeline checksum differs')
    return pins['FROZEN_SHA256'], [''.join(cell['source']) for cell in json.loads(frozen)['cells']]


def inject_capture(source):
    if source.count(SCORE) != 1 or source.count(QUERY) != 1:
        raise ValueError('Pinned Engine 1 query or score boundary changed')
    return source.replace(QUERY, 'te = REPLAY_QUERIES.copy()').replace(
        SCORE, SCORE + '                capture_scores(mid, C, score)\n')


def score_rows(mid, candidate, scores):
    def as_text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    if (not (len(candidate.key) == len(candidate.smiles) == len(candidate.pid) == len(scores))
            or not np.isfinite(scores).all()):
        raise ValueError(f'Raw candidate and score arrays disagree for {mid}')
    return [(str(mid), as_text(key), as_text(smiles), float(score), int(pid))
            for key, smiles, score, pid in zip(candidate.key, candidate.smiles, scores, candidate.pid)]


def pool_deduplicate(raw):
    """Use the same highest-LightGBM representative and stable tie as Engine 1."""
    return (raw.sort_values('lightgbm_score', ascending=False, kind='stable')
            .drop_duplicates(['molecule_id', 'candidate_id'], keep='first')
            .sort_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--notebook', type=Path, default=NOTEBOOK)
    parser.add_argument('--reference-train', type=Path, help='Use an explicitly filtered reference parquet')
    parser.add_argument('--disable-external-reference', action='store_true',
                        help='Disable the pinned external-library extension for a masked reference experiment')
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        parser.error('Launch with PYTHONHASHSEED=0 for feature and candidate reproducibility')
    if not Path('/kaggle/input').is_dir():
        parser.error('The frozen Engine 1 needs the original assets mounted under /kaggle/input')
    if args.reference_train and not args.disable_external_reference:
        parser.error('Filtered library replays must disable the external extension')

    queries = pd.read_parquet(args.queries)
    columns = ['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
               'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
    validate(queries, columns)
    if not len(queries):
        raise ValueError('Query spectra are empty')
    # Do not pass truth or other metadata from the input parquet to candidate generation.
    queries = queries[columns]
    query_hash = fingerprint(args.queries)
    pinned_hash, cells = source_cells(args.notebook)
    replay_cell = inject_capture(cells[39])
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference = args.reference_train.resolve(strict=True) if args.reference_train else None
    raw_rows = []

    def capture_scores(mid, candidate, scores):
        raw_rows.extend(score_rows(mid, candidate, scores))

    os.chdir(output)
    scope = dict(REPLAY_QUERIES=queries, capture_scores=capture_scores)
    setup_end = "'''Compatibility repair:"
    if setup_end not in cells[26]:
        raise ValueError('Pinned simulator setup boundary changed')
    setup = cells[26].split(setup_end, 1)[0].replace('/kaggle/working/numba_cache', str(output / 'numba_cache'))
    determinism = cells[27].replace('/kaggle/working/v43_v4code', str(output / 'pinned_engine_code'))
    library = cells[36]
    if args.disable_external_reference:
        original = "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)"
        if library.count(original) != 1:
            raise ValueError('Pinned external library boundary changed')
        library = library.replace(original, "_EXTERNAL_REFERENCE_STATE = dict(path=None, error='masked replay')")
    for number, source in [(5, cells[5]), (26, setup), (27, determinism),
                           (36, library), (37, cells[37]), (39, replay_cell)]:
        if number == 36 and reference:
            reference_dir = output / 'reference'
            reference_dir.mkdir()
            (reference_dir / 'train.parquet').symlink_to(reference)
            scope['COMP'] = str(reference_dir)
        if number == 36 and reference is None:
            reference = Path(scope['COMP']) / 'train.parquet'
        exec(compile(source, f'pinned_engine_cell_{number}', 'exec'), scope)

    if scope['n_err']:
        raise RuntimeError(f"Engine 1 failed for {scope['n_err']} queries")
    raw = pd.DataFrame(raw_rows, columns=['molecule_id', 'candidate_id', 'smiles', 'lightgbm_score', 'pool_row'])
    validate(raw, ['molecule_id', 'candidate_id', 'smiles', 'lightgbm_score'])
    raw.to_parquet(output / 'raw_candidates.parquet', index=False)
    pool_deduplicate(raw).to_parquet(output / 'candidates.parquet', index=False)
    state = scope['_EXTERNAL_REFERENCE_STATE']
    receipt = {'frozen_pipeline_sha256': pinned_hash, 'queries_sha256': query_hash,
               'reference_train_sha256': fingerprint(reference),
               'external_reference_added': state.get('added', 0) if state['path'] is not None else 0,
               'external_reference_status': state.get('error'), 'queries': int(queries['molecule_id'].nunique()),
               'raw_candidate_pairs': len(raw), 'generated_pairs': int((raw['pool_row'] < 0).sum())}
    (output / 'capture.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
