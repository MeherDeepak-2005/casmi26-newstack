#!/usr/bin/env python3
"""Accept saved extraction scores after independent numerical and ranking checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['molecule_id', 'candidate_id']
COLS = ['spec2mol_r_score', 'graph_d5_score', 'graph_d7_score', 'ensemble_score']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('observed', 'diagnostics', 'candidates', 'spectra', 'assets', 'output-dir', 'truth'):
        p.add_argument('--' + arg, type=Path, required=True)
    a = p.parse_args()
    diag = json.loads(a.diagnostics.read_text())
    if sha(a.observed) != diag['observed_scores_sha256']:
        raise ValueError('Observed score hash does not match extraction diagnostics')
    obs, candidates, truth = (pd.read_parquet(path) for path in (a.observed, a.candidates, a.truth))
    if len(obs) != 20531 or obs.molecule_id.nunique() != 236 or not obs[KEYS].equals(candidates[KEYS]):
        raise ValueError('Candidate keys or order do not match the frozen pool')
    if obs.duplicated(KEYS).any() or not np.isfinite(obs[COLS].to_numpy(float)).all():
        raise ValueError('Duplicate keys or nonfinite scores')
    if truth[KEYS].isna().any().any() or truth.molecule_id.duplicated().any() or set(truth.molecule_id) != set(obs.molecule_id):
        raise ValueError('Truth must contain one identity per query')
    truth_ids = dict(zip(truth.molecule_id, truth.candidate_id))
    saved = candidates.graph_fp_score.to_numpy(float)
    blend = obs.ensemble_score.to_numpy(float)
    if not np.isfinite(saved).all() or not np.allclose(saved, blend, atol=1e-5, rtol=1e-6):
        raise ValueError('Saved and observed blends exceed tolerance')
    maxdiff = float(np.max(np.abs(saved - blend)))
    if not np.isclose(maxdiff, diag['max_abs_difference'], atol=1e-12, rtol=0):
        raise ValueError('Maximum difference does not match diagnostics')
    inversions, truth_ranks, max_blend_error = [], [], 0.0
    for mid, group in obs.groupby('molecule_id', sort=False, observed=True):
        ix = group.index.to_numpy()
        ids = group.candidate_id.to_numpy(str)
        raw = [group[c].to_numpy(dtype=np.float32) for c in COLS[:3]]
        def zn(x):
            if len(x) <= 1: return np.zeros_like(x, dtype=np.float64)
            sd = float(x.std())
            return (x - float(x.mean())) / (sd if sd > 1e-8 else 1.)
        rebuilt = .4 * zn(raw[0]) + .3 * zn(raw[2]) + .3 * zn(raw[1])
        max_blend_error = max(max_blend_error, float(np.max(np.abs(rebuilt - blend[ix]))))
        if not np.allclose(rebuilt, blend[ix], atol=1e-6, rtol=1e-6):
            raise ValueError(f'Blend reconstruction mismatch for {mid}')
        old_order, new_order = np.lexsort((ids, -saved[ix])), np.lexsort((ids, -blend[ix]))
        old_rank, new_rank = np.empty(len(ix), int), np.empty(len(ix), int)
        old_rank[old_order] = new_rank[new_order] = np.arange(1, len(ix) + 1)
        for i, left in enumerate(old_order):
            for right in old_order[i + 1:][new_rank[old_order[i + 1:]] < new_rank[left]]:
                gap1, gap2 = abs(saved[ix[left]] - saved[ix[right]]), abs(blend[ix[left]] - blend[ix[right]])
                if max(gap1, gap2) > 1e-6:
                    raise ValueError(f'Meaningful rank inversion in {mid}')
                inversions.append(dict(molecule_id=mid, candidate_ids=[ids[left], ids[right]], saved_gap=float(gap1), replay_gap=float(gap2)))
        t = np.flatnonzero(ids == truth_ids[mid])
        if len(t) != 1 or old_rank[t[0]] != new_rank[t[0]]:
            raise ValueError(f'Truth rank changed or truth missing for {mid}')
        truth_ranks.append(int(old_rank[t[0]]))
    expected = {v['molecule_id']: v for v in diag['rank_mismatch_queries']}
    actual = {v['molecule_id'] for v in inversions}
    if actual != set(expected) or len(actual) != 2 or len(inversions) != sum(v['inverted_pairs'] for v in expected.values()) or diag['truth_rank_changed_queries'] != 0:
        raise ValueError('Inversions or truth ranks do not match diagnostics')
    for mid in actual:
        pairs = [v for v in inversions if v['molecule_id'] == mid]
        if len(pairs) != expected[mid]['inverted_pairs'] or max(v['saved_gap'] for v in pairs) != expected[mid]['max_saved_score_gap'] or max(v['replay_gap'] for v in pairs) != expected[mid]['max_replay_score_gap']:
            raise ValueError(f'Inversion detail differs from diagnostics for {mid}')
    capture = ROOT / 'analysis/out/pre_lightgbm_replay/with_metfrag/public_capture.json'
    proof = json.loads(capture.read_text())['graph_checkpoint_sha256']
    checkpoints = {name: sha(a.assets / name) for name in ('spec2mol_r.pt', 'graph_d5.pt', 'graph_d7.pt')}
    if checkpoints != proof: raise ValueError('Checkpoints differ from public capture proof')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    obs.to_parquet(a.output_dir / 'model_scores.parquet', index=False)
    report = dict(inputs={str(x.resolve()): sha(x) for x in (a.observed, a.diagnostics, a.candidates, a.spectra, a.truth, capture)},
        scorer_sha256=sha(ROOT / 'kernels/graph_ensemble/v66ag_graph_hooks.py'), extractor_sha256=sha(ROOT / 'analysis/extract_matched_model_scores.py'),
        validator_sha256=sha(__file__), checkpoint_sha256=checkpoints, checkpoint_capture_match=True,
        asset_source_sha256={str(x.relative_to(a.assets)): sha(x) for x in sorted(a.assets.rglob('*.py'))},
        output_sha256=sha(a.output_dir / 'model_scores.parquet'), queries=236, candidates=20531,
        extraction_run_settings={'device': 'cpu', 'spec_batch': 256, 'query_batch': 12, 'n_workers': 1, 'initialization_inference_mode': True},
        settings_note='Execution settings are reported from the supervised extraction run, not independently verified by this validator.',
        saved_blend_atol=1e-5, saved_blend_rtol=1e-6, max_abs_saved_blend_difference=maxdiff,
        max_abs_reconstructed_blend_difference=max_blend_error, truth_rank_changed_queries=0,
        mrr25=float(np.mean([1 / r if r <= 25 else 0 for r in truth_ranks])), rank_inversions=inversions,
        rank_note='Full order differs only for the listed tiny candidate-score ties; truth ranks are unchanged.')
    (a.output_dir / 'acceptance_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
