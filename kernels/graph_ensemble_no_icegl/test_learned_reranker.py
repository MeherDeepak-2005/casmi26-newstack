"""Parity checks for the local, portable learned reranker."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'analysis'))
from learned_reranker import FEATURES, aggregate_pool_metadata, build_features, load_model, predict_proba, rank_candidates
from train_no_icegl_reranker import export_model


def test_historical_full_panel_feature_parity():
    base = ROOT / 'analysis/out/matched_db_cv_v1'
    historical = pd.read_parquet(base / 'cv/feature_matrix.parquet')
    scores = pd.read_parquet(base / 'scores_validated/model_scores.parquet')
    main = pd.read_parquet(base / 'inputs/main_candidates.parquet')
    main = main.loc[main.scenario == 'structure_in_pool_no_reference',
                    ['molecule', 'candidate_key', 'popularity', 'pool_source', 'lib_max']]
    main = main.rename(columns={'molecule': 'molecule_id', 'candidate_key': 'candidate_id'})
    pool = pd.read_parquet(ROOT / 'analysis/audit_inputs/reproduction/casmi26-v2-pool/casmi26-v2-pool/pool_meta.parquet')
    metadata = aggregate_pool_metadata(pool)
    df = historical[['molecule_id', 'candidate_id']].assign(_order=np.arange(len(historical))).merge(
        scores[['molecule_id', 'candidate_id', 'ensemble_score']], on=['molecule_id', 'candidate_id'], validate='one_to_one')
    df = df.merge(main, on=['molecule_id', 'candidate_id'], validate='one_to_one')
    df = df.merge(metadata, left_on='candidate_id', right_on='key', validate='many_to_one')
    df = df.sort_values('_order').reset_index(drop=True)
    assert len(df) == 20531 and df.molecule_id.nunique() == 236
    # Historical float32 z-scores amplify rounding on constant-valued pools.
    rebuilt = build_features(df)
    np.testing.assert_allclose(rebuilt.to_numpy(), historical[FEATURES].to_numpy(), rtol=1e-6, atol=0.061)
    per_query = pd.concat([build_features(g) for _, g in df.groupby('molecule_id', sort=False)]).sort_index()
    np.testing.assert_array_equal(rebuilt.to_numpy(), per_query.to_numpy())
    deployment = pd.read_parquet(ROOT / 'analysis/out/no_icegl_learned_update/deployment_feature_matrix.parquet')
    np.testing.assert_array_equal(deployment[FEATURES].to_numpy(), rebuilt.to_numpy())
    model = load_model(HERE / 'learned_reranker_model.json')
    frozen_p = predict_proba(deployment[FEATURES], model)
    rebuilt_p = predict_proba(rebuilt, model)
    query_p = predict_proba(per_query, model)
    np.testing.assert_array_equal(frozen_p, rebuilt_p)
    np.testing.assert_array_equal(rebuilt_p, query_p)
    np.testing.assert_array_equal(rank_candidates(df, frozen_p), rank_candidates(df, rebuilt_p))


def test_numeric_trees_thresholds_missing_and_precision():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, len(FEATURES)))
    x[::9, 0] = np.nan
    y = ((np.nan_to_num(x[:, 0]) + x[:, 1]) > 0).astype(int)
    with threadpool_limits(limits=2):
        fit = HistGradientBoostingClassifier(max_iter=8, max_depth=3, min_samples_leaf=5, early_stopping=False).fit(x, y)
        model = json.loads(json.dumps(export_model(fit), allow_nan=False))
        probes = [x]
        for tree in model['trees']:
            for node in tree:
                if not node['is_leaf']:
                    samples = np.zeros((4, len(FEATURES)))
                    threshold = node['threshold']
                    samples[:, node['feature_idx']] = [np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf), np.nan]
                    probes.append(samples)
        probes = np.vstack(probes)
        np.testing.assert_allclose(predict_proba(probes, model), fit.predict_proba(probes)[:, 1], rtol=1e-13, atol=1e-13)


def test_missing_metadata_and_candidate_ties():
    df = pd.DataFrame(dict(molecule_id=['q', 'q'], candidate_id=['z', 'a'], popularity=[1., 2.],
        pool_source=[0., 1.], lib_max=[1., 2.], pm_mass=[10., 11.], n_heavy=[2., 3.], src=[1., 1.],
        train_sid=[-2., 1.], np_likeness=[np.nan, 2.], ensemble_score=[0.5, 0.5]))
    features = build_features(df)
    assert features.log_sid.iloc[0] == 0 and features.np_like.iloc[0] == 0
    assert features.z_np.iloc[0] == -2000000 and (features.pool_sz == 2).all()
    assert rank_candidates(df, [0.5, 0.5]).tolist() == [2, 1]
    with pytest.raises(ValueError): build_features(df.drop(columns='src'))
    with pytest.raises(ValueError): build_features(df.assign(pm_mass=np.nan))
    with pytest.raises(ValueError): build_features(df.assign(ensemble_score=np.nan))
    with pytest.raises(ValueError): build_features(pd.concat([df, df.iloc[[0]]]))
