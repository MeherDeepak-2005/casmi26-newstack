#!/usr/bin/env python3
"""Rebuild deterministic features and evaluate the fixed arm on the original folds."""
import json
import platform
import sklearn
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kernels/graph_ensemble_no_icegl'))
from learned_reranker import FEATURES, aggregate_pool_metadata, build_features, rank_candidates
from train_no_icegl_reranker import PARAMS, sha


def canonical_panel():
    base = ROOT / 'analysis/out/matched_db_cv_v1'
    historical = pd.read_parquet(base / 'cv/feature_matrix.parquet')
    scores = pd.read_parquet(base / 'scores_validated/model_scores.parquet')
    main = pd.read_parquet(base / 'inputs/main_candidates.parquet')
    main = main.loc[main.scenario == 'structure_in_pool_no_reference',
                    ['molecule', 'candidate_key', 'popularity', 'pool_source', 'lib_max']]
    main = main.rename(columns={'molecule': 'molecule_id', 'candidate_key': 'candidate_id'})
    pool_path = ROOT / 'analysis/audit_inputs/reproduction/casmi26-v2-pool/casmi26-v2-pool/pool_meta.parquet'
    metadata = aggregate_pool_metadata(pd.read_parquet(pool_path))
    df = historical[['molecule_id', 'candidate_id', 'label', 'fold']].assign(_order=np.arange(len(historical)))
    df = df.merge(scores[['molecule_id', 'candidate_id', 'ensemble_score']], on=['molecule_id', 'candidate_id'], validate='one_to_one')
    df = df.merge(main, on=['molecule_id', 'candidate_id'], validate='one_to_one')
    df = df.merge(metadata, left_on='candidate_id', right_on='key', validate='many_to_one').sort_values('_order').reset_index(drop=True)
    if len(df) != len(historical) or len(df) != 20531 or df.molecule_id.nunique() != 236:
        raise ValueError('Incomplete source join')
    folds = pd.read_csv(base / 'cv/folds.csv', dtype={'molecule_id': str})
    expected = df.molecule_id.map(folds.set_index('molecule_id').fold)
    if not np.array_equal(df.fold.to_numpy(), expected.to_numpy()):
        raise ValueError('Fold mismatch')
    return df


def main():
    out = ROOT / 'analysis/out/no_icegl_learned_update'
    out.mkdir(exist_ok=True, parents=True)
    matrix_path = out / 'deployment_feature_matrix.parquet'
    oof_path = out / 'deployment_oof_predictions.parquet'
    report_path = out / 'deployment_cv_report.json'
    if any(p.exists() for p in [matrix_path, oof_path, report_path]):
        raise FileExistsError('Deployment output already exists')
    summary = json.loads((ROOT / 'analysis/out/matched_db_cv_v1/cv/summary.json').read_text())
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    if versions != summary['versions']:
        raise ValueError('Environment does not match the original CV')
    df = canonical_panel()
    features = build_features(df)
    matrix = pd.concat([df[['molecule_id', 'candidate_id', 'label', 'fold']], features], axis=1)
    matrix.to_parquet(matrix_path, index=False)
    x, y, fold = features.to_numpy(), df.label.to_numpy(), df.fold.to_numpy()
    prediction = np.empty(len(df))
    with threadpool_limits(limits=4):
        for f in range(5):
            print('Fitting deployment fold', f, flush=True)
            clf = HistGradientBoostingClassifier(**PARAMS).fit(x[fold != f], y[fold != f])
            prediction[fold == f] = clf.predict_proba(x[fold == f])[:, 1]
    rank = rank_candidates(df, prediction)
    truth_rank = rank[y == 1]
    mrr = float(np.mean(np.where(truth_rank <= 25, 1. / truth_rank, 0.)))
    oof = df[['molecule_id', 'candidate_id', 'label', 'fold']].copy()
    oof['probability'], oof['rank'] = prediction, rank
    oof.to_parquet(oof_path, index=False)
    report = dict(preprocessing='float64_query_moments_round_8_v2', feature_order=FEATURES,
                  hgb_params=PARAMS, versions=versions, queries=236, candidates=20531, mrr25=mrr,
                  top1=int((truth_rank == 1).sum()), hits5=int((truth_rank <= 5).sum()),
                  recall25=int((truth_rank <= 25).sum()),
                  feature_matrix_sha256=sha(matrix_path), oof_predictions_sha256=sha(oof_path),
                  folds_sha256=sha(ROOT / 'analysis/out/matched_db_cv_v1/cv/folds.csv'),
                  runtime_sha256=sha(ROOT / 'kernels/graph_ensemble_no_icegl/learned_reranker.py'),
                  historical_cv_summary_sha256=sha(ROOT / 'analysis/out/matched_db_cv_v1/cv/summary.json'),
                  caveats=['Selected public candidate panel; query normalization is transductive.',
                           'Graph panel was used for model selection; upstream exposure remains unresolved.',
                           'Preprocessing differs from historical CV and is assessed by this separate fixed-fold evaluation.'])
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print('Deployment OOF MRR@25:', mrr)

if __name__ == '__main__':
    main()
