"""Observe the three original model scores while replaying the frozen graph scorer."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / 'kernels/graph_ensemble/v66ag_graph_hooks.py'
CAPTURE = ROOT / 'analysis/out/pre_lightgbm_replay/with_metfrag/public_capture.json'
CHECKPOINTS = ('spec2mol_r.pt', 'graph_d5.pt', 'graph_d7.pt')
KEYS = ['molecule_id', 'candidate_id']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_hook():
    spec = importlib.util.spec_from_file_location('matched_graph_hooks', HOOK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--spectra', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--query-batch', type=int, default=12)
    parser.add_argument('--truth', type=Path, help='Optional truth keys for rank diagnostics')
    args = parser.parse_args()
    if args.query_batch < 1:
        parser.error('--query-batch must be positive')
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # The original scorer selects CUDA if visible. This replay must run on CPU.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(4)
    candidates = pd.read_parquet(args.candidates).reset_index(drop=True)
    spectra = pd.read_parquet(args.spectra)
    required = KEYS + ['smiles', 'graph_fp_score']
    if set(required) - set(candidates):
        raise ValueError(f'Missing candidate columns: {sorted(set(required) - set(candidates))}')
    if candidates.duplicated(KEYS).any():
        raise ValueError('Duplicate query/candidate keys')
    for col in KEYS + ['smiles']:
        if not candidates[col].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f'Invalid {col}')
    if len(candidates) != 20531 or candidates.molecule_id.nunique() != 236:
        raise ValueError('Input is not the expected 236-query, 20531-candidate pool')
    saved = candidates.graph_fp_score.to_numpy(dtype=float)
    if not np.isfinite(saved).all():
        raise ValueError('Saved graph scores contain nonfinite values')
    hashes = {name: sha256(args.assets / name) for name in CHECKPOINTS}
    capture_check = None
    if CAPTURE.exists():
        capture = json.loads(CAPTURE.read_text())
        expected = capture['graph_checkpoint_sha256']
        capture_check = {name: hashes[name] == expected[name] for name in CHECKPOINTS}
        if not all(capture_check.values()):
            raise ValueError(f'Checkpoint hash mismatch: {capture_check}')

    module = load_hook()
    original = inspect.unwrap(module._EnsembleSession.score_batch)
    source, first = inspect.getsourcelines(original)
    matches = [first + i for i, line in enumerate(source)
               if line.strip().startswith('blend = w_old * _znorm(so)')]
    if len(matches) != 1:
        raise RuntimeError('Could not uniquely locate original blend statement')
    blend_line = matches[0]
    after_line = blend_line + 1
    captured = {}
    observed_blends = {}

    def trace(frame, event, arg):
        if frame.f_code is not original.__code__:
            return None
        if event == 'line' and frame.f_lineno == blend_line:
            local = frame.f_locals
            mid = local['mid']
            if mid in captured:
                raise RuntimeError(f'Duplicate trace for {mid}')
            captured[mid] = (list(local['valid_pairs']), *(local[k].copy() for k in ('so', 's5', 's7')))
        elif event == 'line' and frame.f_lineno == after_line:
            observed_blends[frame.f_locals['mid']] = frame.f_locals['blend'].copy()
        return trace

    groups = list(candidates.groupby('molecule_id', sort=False, observed=True))
    arrays = np.full((len(candidates), 4), np.nan, dtype=np.float64)
    print('Initializing session', flush=True)
    with torch.inference_mode():
        session = module._EnsembleSession(args.assets, spectra, target_mids={mid for mid, _ in groups})
    usable_queries = len(session.rows_by_mid)
    usable_spectra = sum(len(rows) for rows in session.rows_by_mid.values())
    print(f'Session initialized: {usable_spectra} usable spectra across {usable_queries} queries', flush=True)
    device = str(session.dev)
    asset_root = args.assets.resolve()
    loaded_modules = {}
    try:
        for name, loaded in sorted(sys.modules.items()):
            if not (name.startswith('spec2mol_r_') or name.startswith('_ghook_old_')):
                continue
            path_string = getattr(loaded, '__file__', None)
            if not path_string:
                raise RuntimeError(f'No source path for loaded module {name}')
            path = Path(path_string).resolve()
            if not path.is_relative_to(asset_root):
                raise RuntimeError(f'Loaded module {name} from outside assets: {path}')
            loaded_modules[name] = {'path': str(path), 'sha256': sha256(path)}
        if not loaded_modules:
            raise RuntimeError('No model modules were loaded')
    except Exception:
        session.close()
        raise
    if device != 'cpu':
        session.close()
        raise RuntimeError(f'Expected CPU, got {device}')
    try:
        for start in range(0, len(groups), args.query_batch):
            batch = groups[start:start + args.query_batch]
            captured.clear()
            observed_blends.clear()
            old_trace = sys.gettrace()
            try:
                sys.settrace(trace)
                scores, _, _ = session.score_batch(
                    {mid: group.smiles.tolist() for mid, group in batch}, pool=None, n_workers=1)
            finally:
                sys.settrace(old_trace)
            for mid, group in batch:
                returned = np.asarray(scores[mid], dtype=float)
                arrays[group.index, 3] = returned
                if mid not in captured:
                    continue
                pairs, so, s5, s7 = captured[mid]
                pos = np.asarray([pair[0] for pair in pairs], dtype=int)
                if len(pos) != len(so) or len(pos) != len(s5) or len(pos) != len(s7):
                    raise RuntimeError(f'Trace length mismatch for {mid}')
                if not np.array_equal(returned[pos], observed_blends[mid].astype(float)):
                    raise RuntimeError(f'Observed blend differs from returned score for {mid}')
                arrays[group.index.to_numpy()[pos], :3] = np.column_stack((so, s5, s7))
            print(f'Scored {min(start + args.query_batch, len(groups))}/{len(groups)} queries', flush=True)
    finally:
        session.close()

    unscorable = {name: int((~np.isfinite(arrays[:, i])).sum()) for i, name in enumerate(
        ('spec2mol_r', 'graph_d5', 'graph_d7', 'ensemble'))}
    if any(unscorable.values()):
        raise ValueError(f'Nonfinite scores: {unscorable}')
    output = candidates[KEYS].copy()
    for i, name in enumerate(('spec2mol_r_score', 'graph_d5_score', 'graph_d7_score', 'ensemble_score')):
        output[name] = arrays[:, i]
    observed_path = args.output_dir / 'model_scores_observed.parquet'
    output.to_parquet(observed_path, index=False)
    atol, rtol = 1e-5, 1e-6
    maxdiff = float(np.max(np.abs(arrays[:, 3] - saved)))
    within_tolerance = bool(np.allclose(arrays[:, 3], saved, rtol=rtol, atol=atol))
    truth_by_mid = None
    if args.truth:
        truth = pd.read_parquet(args.truth)
        if not set(KEYS).issubset(truth.columns) or truth[KEYS].isna().any().any():
            raise ValueError('Invalid truth keys')
        if truth.molecule_id.duplicated().any() or set(truth.molecule_id) != set(candidates.molecule_id):
            raise ValueError('Truth must contain one row for each query')
        truth_by_mid = dict(zip(truth.molecule_id, truth.candidate_id))
    rank_mismatches = []
    truth_details = []
    for mid, group in groups:
        idx = group.index.to_numpy()
        ids = group.candidate_id.to_numpy(str)
        saved_order = np.lexsort((ids, -saved[idx]))
        replay_order = np.lexsort((ids, -arrays[idx, 3]))
        saved_ranks = np.empty(len(idx), dtype=int)
        replay_ranks = np.empty(len(idx), dtype=int)
        saved_ranks[saved_order] = np.arange(1, len(idx) + 1)
        replay_ranks[replay_order] = np.arange(1, len(idx) + 1)
        if not np.array_equal(saved_order, replay_order):
            inversions = 0
            max_saved_gap = 0.0
            max_replay_gap = 0.0
            for pos in range(len(idx)):
                others = np.flatnonzero(replay_ranks[saved_order[pos + 1:]] < replay_ranks[saved_order[pos]])
                if len(others):
                    other_pos = saved_order[pos + 1:][others]
                    first_pos = saved_order[pos]
                    inversions += len(others)
                    max_saved_gap = max(max_saved_gap, float(np.max(np.abs(saved[idx[first_pos]] - saved[idx[other_pos]]))))
                    max_replay_gap = max(max_replay_gap, float(np.max(np.abs(arrays[idx[first_pos], 3] - arrays[idx[other_pos], 3]))))
            rank_mismatches.append({'molecule_id': mid, 'inverted_pairs': inversions,
                                    'max_saved_score_gap': max_saved_gap, 'max_replay_score_gap': max_replay_gap})
        if truth_by_mid is not None:
            truth_pos = np.flatnonzero(ids == truth_by_mid[mid])
            if len(truth_pos) != 1:
                raise ValueError(f'Truth candidate missing or duplicated for {mid}')
            p = truth_pos[0]
            truth_details.append({'molecule_id': mid, 'saved_rank': int(saved_ranks[p]), 'replay_rank': int(replay_ranks[p])})
    diagnostic = {'max_abs_difference': maxdiff, 'atol': atol, 'rtol': rtol,
                  'within_tolerance': within_tolerance, 'rank_mismatch_queries': rank_mismatches,
                  'truth_rank_comparison': truth_details if truth_by_mid is not None else None,
                  'observed_scores_sha256': sha256(observed_path)}
    if truth_details:
        for which in ('saved', 'replay'):
            diagnostic[which + '_mrr25'] = float(np.mean([1 / row[which + '_rank'] if row[which + '_rank'] <= 25 else 0 for row in truth_details]))
        diagnostic['truth_rank_changed_queries'] = sum(row['saved_rank'] != row['replay_rank'] for row in truth_details)
    (args.output_dir / 'comparison_diagnostics.json').write_text(json.dumps(diagnostic, indent=2) + '\n')
    if not within_tolerance:
        raise ValueError(f'Replayed blend exceeds tolerance; max abs difference {maxdiff}')
    if rank_mismatches:
        raise ValueError(f'Rank mismatch for {len(rank_mismatches)} queries; see comparison_diagnostics.json')

    output.to_parquet(args.output_dir / 'model_scores.parquet', index=False)
    sources = {str(p.relative_to(args.assets)): sha256(p) for p in sorted(args.assets.rglob('*.py'))}
    report = {
        'queries': len(groups), 'candidates': len(candidates), 'device': device,
        'query_batch': args.query_batch, 'torch_threads': 4, 'n_workers': 1,
        'usable_spectra': usable_spectra, 'usable_queries': usable_queries,
        'spec_batch': 256, 'max_atoms': 32768, 'max_graphs': 256,
        'weights_old_d7_d5': [0.4, 0.3, 0.3],
        'input_sha256': {'candidates': sha256(args.candidates), 'spectra': sha256(args.spectra)},
        'scorer_sha256': sha256(HOOK), 'extraction_script_sha256': sha256(Path(__file__)),
        'asset_source_sha256': sources, 'loaded_model_modules': loaded_modules,
        'checkpoint_sha256': hashes,
        'capture_checkpoint_match': capture_check,
        'capture_sha256': sha256(CAPTURE) if CAPTURE.exists() else None,
        'output_sha256': sha256(args.output_dir / 'model_scores.parquet'),
        'unscorable': unscorable, 'max_abs_saved_blend_difference': maxdiff,
        'rank_mismatch_queries': len(rank_mismatches),
        'saved_blend_tolerance': {'atol': atol, 'rtol': rtol},
        'comparison_diagnostics_sha256': sha256(args.output_dir / 'comparison_diagnostics.json'),
        'truth_sha256': sha256(args.truth) if args.truth else None,
        'versions': {p: version(p) for p in ('numpy', 'pandas', 'torch', 'rdkit', 'pyarrow')},
        'python': sys.version, 'runtime_seconds': time.monotonic() - started,
    }
    (args.output_dir / 'extraction_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
