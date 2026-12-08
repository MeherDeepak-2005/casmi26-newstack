#!/usr/bin/env python3
"""Fit the preselected matched-CV reranker and export portable numeric trees."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kernels/graph_ensemble_no_icegl'))
from learned_reranker import FEATURES, predict_proba  # noqa: E402

PARAMS = dict(max_depth=4, max_iter=150, learning_rate=.05, min_samples_leaf=30,
              l2_regularization=2., random_state=42, early_stopping=False)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def export_model(model):
    if len(model.classes_) != 2 or list(model.classes_) != [0, 1]:
        raise ValueError('Expected binary classes 0 and 1')
    trees = []
    for iteration in model._predictors:
        if len(iteration) != 1:
            raise ValueError('Expected one binary tree per iteration')
        nodes = []
        for n in iteration[0].nodes:
            if n['is_categorical']:
                raise ValueError('Categorical splits are unsupported')
            nodes.append(dict(value=float(n['value']), feature_idx=int(n['feature_idx']),
                              threshold=float(n['num_threshold']),
                              missing_go_to_left=bool(n['missing_go_to_left']),
                              left=int(n['left']), right=int(n['right']),
                              is_leaf=bool(n['is_leaf'])))
        trees.append(nodes)
    return dict(format_version=1, feature_order=FEATURES,
                baseline_log_odds=float(model._baseline_prediction[0, 0]), trees=trees)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('feature-matrix', 'cv-summary', 'deployment-report', 'output-model', 'output-manifest'):
        p.add_argument('--' + flag, required=True)
    args = p.parse_args()
    frozen_summary_sha = '94cdabb3cf40482c7244a2168bacb6a2e3412d26be47bcf66d48a82890151248'
    if sha(args.cv_summary) != frozen_summary_sha:
        raise ValueError('Input does not match the frozen matched-CV summary')
    deployment = json.loads(Path(args.deployment_report).read_text())
    if (sha(args.feature_matrix) != deployment['feature_matrix_sha256']
            or deployment['preprocessing'] != 'float64_query_moments_round_8_v2'
            or deployment['hgb_params'] != PARAMS
            or deployment['feature_order'] != FEATURES
            or deployment['runtime_sha256'] != sha(ROOT / 'kernels/graph_ensemble_no_icegl/learned_reranker.py')):
        raise ValueError('Deployment feature or preprocessing provenance mismatch')
    matrix = pd.read_parquet(args.feature_matrix)
    summary = json.loads(Path(args.cv_summary).read_text())
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    pandas=pd.__version__, sklearn=sklearn.__version__)
    if versions != summary['versions']:
        raise ValueError(f'Environment differs from frozen CV: {versions} != {summary["versions"]}')
    if len(matrix) != 20531 or matrix.molecule_id.nunique() != 236:
        raise ValueError('Unexpected frozen panel dimensions')
    if matrix[['molecule_id', 'candidate_id']].isna().any().any() or matrix.duplicated(['molecule_id', 'candidate_id']).any():
        raise ValueError('Invalid candidate keys')
    if not matrix.label.isin([0, 1]).all() or not (matrix.groupby('molecule_id').label.sum() == 1).all():
        raise ValueError('Expected exactly one positive per query')
    if summary['features']['db_ensemble'] != FEATURES or summary['hgb_params'] != PARAMS:
        raise ValueError('CV feature or parameter mismatch')
    x = matrix[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite training features')
    with threadpool_limits(limits=4):
        classifier = HistGradientBoostingClassifier(**PARAMS).fit(x, matrix.label.to_numpy())
        model = export_model(classifier)
        # Compare the exact JSON round trip, not just in-memory node values.
        serialized = json.dumps(model, allow_nan=False, separators=(',', ':'))
        actual = predict_proba(x, json.loads(serialized))
        expected = classifier.predict_proba(x)[:, 1]
    error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise ValueError(f'Portable prediction mismatch: {error}')
    output_model = Path(args.output_model)
    output_manifest = Path(args.output_manifest)
    if output_model.exists() or output_manifest.exists():
        raise FileExistsError('Output already exists; do not overwrite frozen artifacts')
    acceptance_path = ROOT / 'analysis/out/matched_db_cv_v1/scores_validated/acceptance_report.json'
    acceptance = json.loads(acceptance_path.read_text())
    reference = next(s for s in summary['summary'] if s['arm'] == 'db_ensemble' and s['fold'] == 'all')
    output_model.write_text(serialized + '\n')
    manifest = dict(format_version=1, feature_order=FEATURES, hgb_params=PARAMS,
                    training=dict(feature_matrix_sha256=sha(args.feature_matrix), rows=len(matrix),
                                  queries=int(matrix.molecule_id.nunique()), positives=int(matrix.label.sum()),
                                  full_panel_export_max_abs_error=error),
                    preprocessing=deployment['preprocessing'],
                    cv_reference=dict(arm='db_ensemble', mrr25=deployment['mrr25'],
                                      report_sha256=sha(args.deployment_report),
                                      oof_predictions_sha256=deployment['oof_predictions_sha256'],
                                      note='Query-disjoint out-of-fold result, not a training metric.'),
                    historical_cv_reference=dict(mrr25=reference['mrr25'],
                                                 summary_sha256=sha(args.cv_summary),
                                                 note='Uses previous preprocessing; not the deployment CV result.'),
                    neural_weights=dict(spec2mol_r=0.4, graph_d7=0.3, graph_d5=0.3),
                    checkpoint_sha256=acceptance['checkpoint_sha256'],
                    model_source_sha256=acceptance['asset_source_sha256'],
                    acceptance_report_sha256=sha(acceptance_path),
                    training_source_sha256=sha(__file__),
                    runtime_source_sha256=sha(ROOT / 'kernels/graph_ensemble_no_icegl/learned_reranker.py'),
                    model_sha256=sha(output_model),
                    versions=versions,
                    caveats=summary['caveats'])
    output_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'Exported {len(model["trees"])} trees; full-panel max absolute prediction error {error:.3g}')


if __name__ == '__main__':
    main()
