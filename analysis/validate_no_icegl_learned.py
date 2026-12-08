#!/usr/bin/env python3
"""Replay 12 full cached candidate pools through real neural checkpoints locally."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / 'kernels/graph_ensemble_no_icegl'
sys.path.insert(0, str(KERNEL))
import learned_pipeline as pipeline
from learned_reranker import build_features, predict_proba, rank_candidates


def main():
    started = time.monotonic()
    out = ROOT / 'analysis/out/no_icegl_learned_update/real_replay'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'report.json').exists():
        raise FileExistsError('Replay report already exists')
    base = ROOT / 'analysis/out/matched_db_cv_v1'
    scored_path = ROOT / 'analysis/out/pre_lightgbm_replay/with_metfrag/scored_candidates.parquet'
    main_path = base / 'inputs/main_candidates.parquet'
    spectra_path = base / 'inputs/spectra.parquet'
    cached_path = base / 'scores_validated/model_scores.parquet'
    pool_path = ROOT / 'analysis/audit_inputs/reproduction/casmi26-v2-pool/casmi26-v2-pool/pool_meta.parquet'
    assets = ROOT / 'kernels/graph_ensemble/assets'
    lsid_path = ROOT / 'analysis/audit_inputs/learned_priors/pool_lsid.npy'
    lpmid_path = ROOT / 'analysis/audit_inputs/learned_priors/pool_lpmid.npy'
    scored = pd.read_parquet(scored_path)
    for c in ['molecule_id', 'candidate_id']:
        scored[c] = scored[c].astype(str)
    assert not scored.duplicated(['molecule_id', 'candidate_id']).any()
    queries = sorted(scored.molecule_id.unique())
    assert len(queries) == 236 and len(scored) == 20531
    chosen = sorted(np.random.default_rng(20261207).choice(queries, 12, replace=False).tolist())
    scored = scored.loc[scored.molecule_id.isin(chosen)].copy()
    main = pd.read_parquet(main_path)
    main = main.loc[(main.scenario == 'structure_in_pool_no_reference') & main.molecule.astype(str).isin(chosen),
                    ['molecule', 'candidate_key', 'pool_row', 'popularity', 'pool_source', 'lib_max']]
    main = main.rename(columns={'molecule': 'molecule_id', 'candidate_key': 'candidate_id'})
    main['molecule_id'] = main.molecule_id.astype(str)
    assert not main.duplicated(['molecule_id', 'candidate_id']).any()
    joined = scored.merge(main, on=['molecule_id', 'candidate_id'], how='left', validate='one_to_one', indicator=True)
    assert joined._merge.eq('both').all() and len(joined) == len(scored)
    pool = pd.read_parquet(pool_path, columns=['key', 'pid', 'src'])
    assert len(pool) == 710701 and np.array_equal(pool.pid.to_numpy(), np.arange(len(pool)))
    keys = pool.key.astype(str).to_numpy()
    lsid = np.load(lsid_path).astype(np.float64)
    lpmid = np.load(lpmid_path).astype(np.float64)
    assert len(lsid) == len(keys) == len(lpmid)
    popularity = lsid + lpmid
    pids = joined.pool_row.to_numpy(dtype=int)
    assert (pids >= 0).all() and (pids < len(keys)).all()
    assert np.array_equal(keys[pids], joined.candidate_id.to_numpy())
    assert np.array_equal(popularity[pids], joined.popularity.to_numpy())
    assert np.array_equal(pool.src.to_numpy()[pids], joined.pool_source.to_numpy())
    spectra = pd.read_parquet(spectra_path)
    spectra = spectra.loc[spectra.molecule_id.astype(str).isin(chosen)].copy()
    assert set(spectra.molecule_id.astype(str)) == set(chosen)
    cache = pd.read_parquet(cached_path)
    cache['molecule_id'] = cache.molecule_id.astype(str)
    cache = cache.loc[cache.molecule_id.isin(chosen), ['molecule_id', 'candidate_id', 'ensemble_score']]
    cached = cache.set_index(['molecule_id', 'candidate_id']).ensemble_score
    assert cached.index.is_unique
    torch.set_num_threads(4)
    captured = {}
    original_build = pipeline.build_features
    original_predict = pipeline.predict_proba
    def capture_build(frame):
        captured['frame'] = frame.copy()
        result = original_build(frame)
        captured['features'] = result.copy()
        return result
    def capture_predict(features, model):
        result = original_predict(features, model)
        captured['probabilities'] = result.copy()
        return result
    pipeline.build_features = capture_build
    pipeline.predict_proba = capture_predict
    engine = None
    output, comparisons = [], []
    closed = False
    try:
        engine = pipeline.initialise(spectra, keys, popularity, pool_path, assets, out / 'audit.json')
        with torch.inference_mode():
            for mid in chosen:
                group = joined.loc[joined.molecule_id == mid].reset_index(drop=True)
                assert group.candidate_id.is_unique and group.lib_max.nunique(dropna=False) == 1
                candidate = SimpleNamespace(pid=group.pool_row.to_numpy(dtype=int),
                                            key=group.candidate_id.to_numpy(), smiles=group.smiles.to_numpy())
                captured.clear()
                order = engine.choose_order(mid, candidate, group.lightgbm_score.to_numpy(), float(group.lib_max.iloc[0]))
                assert engine.audit['fallback_count'] == 0 and sorted(order.tolist()) == list(range(len(group)))
                frame, features, prob = captured['frame'], captured['features'], captured['probabilities']
                assert len(frame) == len(group) and (features.pool_sz == len(group)).all()
                expected_ranks = rank_candidates(frame, prob)
                expected_keys = frame.candidate_id.to_numpy()[np.argsort(expected_ranks, kind='stable')]
                assert np.array_equal(group.candidate_id.to_numpy()[order], expected_keys)
                cached_scores = cached.loc[pd.MultiIndex.from_arrays([frame.molecule_id, frame.candidate_id])].to_numpy()
                alternative = frame.copy()
                alternative['ensemble_score'] = cached_scores
                cached_prob = predict_proba(build_features(alternative), engine.model)
                comparisons.append(dict(molecule_id=mid, candidates=len(group),
                    max_neural_score_delta=float(np.max(np.abs(frame.ensemble_score.to_numpy() - cached_scores))),
                    max_probability_delta=float(np.max(np.abs(prob - cached_prob)))))
                for rank, i in enumerate(order, 1):
                    output.append(dict(molecule_id=mid, candidate_id=group.candidate_id.iloc[i], rank=rank,
                                       pool_row=int(group.pool_row.iloc[i])))
                print(f'Replayed {mid}: {len(group)} candidates', flush=True)
        assert engine.audit['queries_ranked'] == 12 and engine.audit['fallback_count'] == 0
    finally:
        if engine is not None:
            engine.finalize()
            closed = True
        pipeline.build_features = original_build
        pipeline.predict_proba = original_predict
    order_path = out / 'candidate_order.parquet'
    pd.DataFrame(output).to_parquet(order_path, index=False)
    paths = [scored_path, main_path, spectra_path, cached_path, pool_path, lsid_path, lpmid_path,
             KERNEL / 'learned_pipeline.py', KERNEL / 'learned_reranker.py',
             KERNEL / 'learned_reranker_model.json', KERNEL / 'learned_reranker_manifest.json',
             *[assets / name for name in ('spec2mol_r.pt', 'graph_d5.pt', 'graph_d7.pt')]]
    report = dict(scope='Real checkpoint replay of 12 selected public candidate pools; not a quality estimate.',
                  seed=20261207, selected_query_ids=chosen, queries=len(chosen), candidates=len(output),
                  fallback_count=engine.audit['fallback_count'], scorer_closed=closed,
                  elapsed_seconds=time.monotonic()-started, comparisons=comparisons,
                  max_neural_score_delta=max(x['max_neural_score_delta'] for x in comparisons),
                  max_probability_delta=max(x['max_probability_delta'] for x in comparisons),
                  input_sha256={str(p): pipeline.sha256(p) for p in paths},
                  output_order_sha256=pipeline.sha256(order_path))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ['queries', 'candidates', 'fallback_count', 'scorer_closed', 'elapsed_seconds', 'max_neural_score_delta', 'max_probability_delta']}, indent=2))

if __name__ == '__main__':
    main()
