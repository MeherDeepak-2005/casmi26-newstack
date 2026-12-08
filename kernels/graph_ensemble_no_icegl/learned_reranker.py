"""Portable inference for the frozen matched-CV DB + ensemble reranker.

Call build_features on the complete candidate pool for each query. The input
must contain aggregated pool metadata, as described by aggregate_pool_metadata.
"""
import json

import numpy as np
import pandas as pd

FEATURES = ['pop_f', 'z_pop', 'log_sid', 'z_log_sid', 'np_like', 'z_np',
            'pool_source', 'src', 'lib_max_f', 'z_lib', 'n_heavy', 'pm_mass',
            'pool_sz', 'ensemble_score', 'z_ensemble_score']
REQUIRED = ['molecule_id', 'candidate_id', 'popularity', 'pool_source', 'lib_max',
            'pm_mass', 'n_heavy', 'src', 'train_sid', 'np_likeness', 'ensemble_score']


def aggregate_pool_metadata(pool):
    """Match the historical pool_meta groupby, including first/max/mean rules."""
    fields = ['key', 'mass', 'n_heavy', 'src', 'train_sid', 'np_likeness']
    if any(c not in pool for c in fields) or pool['key'].isna().any():
        raise ValueError('Pool metadata must contain non-null keys and all fields')
    pool = pool[fields].copy()
    pool['key'] = pool['key'].astype(str)
    return pool.groupby('key', as_index=False, sort=False).agg(
        pm_mass=('mass', 'first'), n_heavy=('n_heavy', 'first'),
        src=('src', 'first'), train_sid=('train_sid', 'max'),
        np_likeness=('np_likeness', 'mean'))


def _qz(df, col):
    # Fixed float64 arithmetic per query; exclude NaNs when estimating moments.
    values = df[col].to_numpy(dtype=np.float64)
    out = np.empty(len(df), dtype=np.float64)
    for indices in df.groupby('molecule_id', sort=False).indices.values():
        sample = values[indices]
        finite = sample[~np.isnan(sample)]
        if not len(finite):
            out[indices] = np.nan
            continue
        mean = np.mean(finite, dtype=np.float64)
        std = np.std(finite, ddof=1, dtype=np.float64) if len(finite) > 1 else 0.
        std = max(std, 1e-6)
        out[indices] = (np.nan_to_num(sample, nan=0.) - mean) / std
    return out


def build_features(frame):
    missing = [c for c in REQUIRED if c not in frame]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    df = frame[REQUIRED].copy()
    if df.empty or df[['molecule_id', 'candidate_id']].isna().any().any():
        raise ValueError('Candidate pool must be nonempty with non-null IDs')
    for c in ['molecule_id', 'candidate_id']:
        df[c] = df[c].astype(str)
    if df.duplicated(['molecule_id', 'candidate_id']).any():
        raise ValueError('Duplicate query/candidate key')
    for c in REQUIRED[2:]:
        try:
            df[c] = pd.to_numeric(df[c], errors='raise')
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid numeric field: {c}') from exc
    # The historical panel permits missing np_likeness; all other source fields
    # must be present so an absent metadata join cannot silently become zeros.
    for c in [x for x in REQUIRED[2:] if x != 'np_likeness']:
        if not np.isfinite(df[c].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite required field: {c}')
    if np.isinf(df.np_likeness.to_numpy(dtype=float)).any():
        raise ValueError('Infinite np_likeness')
    for c in REQUIRED[2:]:
        df[c] = df[c].astype(np.float64)
    df['log_sid'] = np.log1p(df.train_sid.clip(lower=0).fillna(0.))
    for out, col in [('z_pop', 'popularity'), ('z_log_sid', 'log_sid'),
                     ('z_np', 'np_likeness'), ('z_lib', 'lib_max'),
                     ('z_ensemble_score', 'ensemble_score')]:
        df[out] = _qz(df, col)
    for out, col in [('pop_f', 'popularity'), ('np_like', 'np_likeness'),
                     ('lib_max_f', 'lib_max')]:
        df[out] = df[col].fillna(0.)
    df['pool_sz'] = df.groupby('molecule_id', sort=False).candidate_id.transform('count')
    return df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.).astype(float).round(8)


def load_model(path):
    with open(path, encoding='utf-8') as f:
        model = json.load(f)
    if model.get('format_version') != 1 or model.get('feature_order') != FEATURES:
        raise ValueError('Unsupported model format or feature order')
    return model


def predict_proba(features, model):
    """Evaluate numeric trees without importing scikit-learn."""
    if model.get('format_version') != 1 or model.get('feature_order') != FEATURES:
        raise ValueError('Unsupported model format or feature order')
    if isinstance(features, pd.DataFrame):
        if list(features.columns) != FEATURES:
            raise ValueError('Feature order mismatch')
        x = features.to_numpy(dtype=float)
    else:
        x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or np.isinf(x).any():
        raise ValueError('Invalid feature matrix')
    raw = np.full(len(x), model['baseline_log_odds'], dtype=float)
    for tree in model['trees']:
        indices = np.zeros(len(x), dtype=np.int32)
        active = np.ones(len(x), dtype=bool)
        while active.any():
            rows = np.flatnonzero(active)
            node_ids = indices[rows]
            for node_id in np.unique(node_ids):
                selected = rows[node_ids == node_id]
                node = tree[int(node_id)]
                if node['is_leaf']:
                    raw[selected] += node['value']
                    active[selected] = False
                else:
                    values = x[selected, node['feature_idx']]
                    left = np.where(np.isnan(values), node['missing_go_to_left'],
                                    values <= node['threshold'])
                    indices[selected] = np.where(left, node['left'], node['right'])
    # Stable sigmoid for either sign of the log odds.
    p = np.empty_like(raw)
    positive = raw >= 0
    p[positive] = 1. / (1. + np.exp(-raw[positive]))
    e = np.exp(raw[~positive])
    p[~positive] = e / (1. + e)
    return p


def rank_candidates(frame, probabilities):
    t = frame[['molecule_id', 'candidate_id']].copy()
    t['score'] = np.asarray(probabilities, dtype=float)
    if len(t) != len(probabilities) or not np.isfinite(t.score).all():
        raise ValueError('Invalid prediction')
    t['molecule_id'] = t.molecule_id.astype(str)
    t['candidate_id'] = t.candidate_id.astype(str)
    t['_order'] = np.arange(len(t))
    t = t.sort_values(['molecule_id', 'score', 'candidate_id'],
                      ascending=[True, False, True], kind='mergesort')
    t['rank'] = t.groupby('molecule_id', sort=False).cumcount() + 1
    return t.sort_values('_order')['rank'].to_numpy()
