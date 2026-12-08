#!/usr/bin/env python3
"""Matched query-disjoint ablations on a fixed, preselected candidate panel."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

KEYS = ['molecule_id', 'candidate_id']
DB = ['pop_f', 'z_pop', 'log_sid', 'z_log_sid', 'np_like', 'z_np', 'pool_source', 'src', 'lib_max_f', 'z_lib', 'n_heavy', 'pm_mass', 'pool_sz']
SCORES = {'spec2mol_r': 'spec2mol_r_score', 'graph_d5': 'graph_d5_score', 'graph_d7': 'graph_d7_score', 'ensemble': 'ensemble_score'}
PARAMS = dict(max_depth=4, max_iter=150, learning_rate=.05, min_samples_leaf=30, l2_regularization=2., random_state=42, early_stopping=False)
METRICS = ['mrr25', 'top1', 'hits5', 'recall25']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def keys(df, cols=KEYS):
    df = df.copy()
    if df[cols].isna().any().any():
        raise ValueError(f'Null keys in {cols}')
    for col in cols:
        df[col] = df[col].astype(str)
    if df.duplicated(cols).any():
        raise ValueError(f'Duplicate keys in {cols}')
    return df


def exact_join(left, right, on=KEYS, *, allow_extra=False):
    left = keys(left, on); right = keys(right, on)
    check = left[on].merge(right[on], on=on, how='outer', indicator=True, validate='one_to_one')
    if (check['_merge'] == 'left_only').any() or (not allow_extra and (check['_merge'] == 'right_only').any()):
        raise ValueError(f'Key mismatch: {check["_merge"].value_counts().to_dict()}')
    return left.merge(right, on=on, how='left', validate='one_to_one', sort=False)


def qz(df, col):
    group = df.groupby('molecule_id', sort=False)[col]
    mean = group.transform('mean')
    std = group.transform('std').fillna(0.).clip(lower=1e-6)
    return (df[col].fillna(0.) - mean) / std


def prepare(sc, truth, mc, pm, scores):
    sc = keys(sc[KEYS]); scores = keys(scores[KEYS + list(SCORES.values())])
    df = exact_join(sc, scores)
    truth = keys(truth[KEYS]); keys(truth, ['molecule_id'])
    if set(truth.molecule_id) != set(df.molecule_id):
        raise ValueError('Truth query set differs from candidate panel')
    truth['label'] = 1
    df = df.merge(truth, on=KEYS, how='left', validate='one_to_one', sort=False)
    df['label'] = df['label'].fillna(0).astype(int)
    if not (df.groupby('molecule_id')['label'].sum() == 1).all():
        raise ValueError('Every query must have exactly one truth in the panel')
    mc = mc.loc[mc.scenario == 'structure_in_pool_no_reference', ['molecule', 'candidate_key', 'popularity', 'pool_source', 'lib_max', 'is_truth']].rename(columns={'molecule':'molecule_id', 'candidate_key':'candidate_id'})
    df = exact_join(df, mc, allow_extra=True)
    if df.is_truth.isna().any() or not np.array_equal(df.is_truth.astype(int), df.label):
        raise ValueError('Public is_truth does not match separate truth')
    fields = ['mass', 'n_heavy', 'src', 'train_sid', 'np_likeness']
    pm = pm[['key'] + fields].copy()
    if pm.key.isna().any(): raise ValueError('Null pool key')
    pm['key'] = pm.key.astype(str)
    duplicated = pm[pm.duplicated('key', keep=False)]
    conflicts = duplicated.groupby('key', sort=False)[fields].nunique(dropna=False)
    conflicts = conflicts[(conflicts > 1).any(axis=1)].reset_index()
    agg = pm.groupby('key', as_index=False, sort=False).agg(pm_mass=('mass','first'), n_heavy=('n_heavy','first'), src=('src','first'), train_sid=('train_sid','max'), np_likeness=('np_likeness','mean'))
    df = df.merge(agg, left_on='candidate_id', right_on='key', how='left', validate='many_to_one', sort=False, indicator=True)
    if (df['_merge'] != 'both').any(): raise ValueError('Pool metadata missing candidates')
    df = df.drop(columns=['_merge', 'key'])
    source_columns = ['popularity', 'pool_source', 'lib_max', 'pm_mass', 'n_heavy', 'src', 'train_sid', 'np_likeness']
    source_availability = {col: {'finite': int(np.isfinite(pd.to_numeric(df[col], errors='coerce')).sum()), 'missing_or_nonfinite': int((~np.isfinite(pd.to_numeric(df[col], errors='coerce'))).sum())} for col in source_columns}
    df['log_sid'] = np.log1p(df.train_sid.clip(lower=0).fillna(0.))
    for out, col in [('z_pop','popularity'), ('z_log_sid','log_sid'), ('z_np','np_likeness'), ('z_lib','lib_max')]: df[out] = qz(df,col)
    for out, col in [('pop_f','popularity'), ('np_like','np_likeness'), ('lib_max_f','lib_max')]: df[out] = df[col].fillna(0.)
    df['pool_sz'] = df.groupby('molecule_id', sort=False).candidate_id.transform('count')
    for col in SCORES.values():
        if not np.isfinite(df[col].to_numpy(dtype=float)).all(): raise ValueError(f'Nonfinite neural score: {col}')
        df['z_' + col] = qz(df, col)
    features = DB + [v for col in SCORES.values() for v in (col, 'z_' + col)]
    availability = {col: {'finite': int(np.isfinite(pd.to_numeric(df[col], errors='coerce')).sum()), 'imputed': int((~np.isfinite(pd.to_numeric(df[col], errors='coerce'))).sum())} for col in DB}
    df[features] = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.).astype(float)
    return df, conflicts, source_availability, availability


def make_folds(df, folds_in=None):
    groups = df.molecule_id.to_numpy()
    if folds_in:
        folds = pd.read_csv(folds_in, dtype={'molecule_id':str})
        folds = keys(folds, ['molecule_id'])
        if set(folds.molecule_id) != set(groups): raise ValueError('Fold query set mismatch')
        if not folds.fold.isin(range(5)).all() or set(folds.fold) != set(range(5)): raise ValueError('Expected five folds numbered 0–4')
        assignments = folds.set_index('molecule_id').fold
        return np.array([int(assignments[x]) for x in groups])
    result = np.full(len(df), -1, dtype=int)
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(df, df.label, groups)):
        if set(groups[tr]) & set(groups[va]) or (result[va] != -1).any(): raise ValueError('Fold overlap')
        result[va] = fold
    if (result < 0).any(): raise ValueError('Incomplete fold coverage')
    return result


def ranks(df, values):
    t = df[KEYS].copy(); t['score'] = values; t['_order'] = np.arange(len(t))
    if not np.isfinite(t.score).all(): raise ValueError('Nonfinite prediction')
    t = t.sort_values(['molecule_id', 'score', 'candidate_id'], ascending=[True, False, True], kind='mergesort')
    t['rank'] = t.groupby('molecule_id', sort=False).cumcount() + 1
    return t.sort_values('_order')['rank'].to_numpy()


def query_metrics(df, rank):
    t = df.loc[df.label == 1, ['molecule_id', 'fold']].copy()
    t['rank'] = np.asarray(rank)[df.label.to_numpy() == 1]
    t['rr'] = 1. / t['rank']; t['mrr25'] = t.rr.where(t['rank'] <= 25, 0.)
    t['top1'] = (t['rank'] == 1).astype(int); t['hits5'] = (t['rank'] <= 5).astype(int); t['recall25'] = (t['rank'] <= 25).astype(int)
    return t


def arm_features():
    return {'db_only': DB, **{f'db_{name}': DB + [col, 'z_'+col] for name, col in SCORES.items()}}


def fit_oof(df, features, arm="arm"):
    X = df[features].to_numpy(float); y = df.label.to_numpy(); fold = df.fold.to_numpy()
    result = np.full(len(df), np.nan); counts = np.zeros(len(df), dtype=int)
    for f in range(5):
        tr = fold != f; va = fold == f
        if set(df.loc[tr, 'molecule_id']) & set(df.loc[va, 'molecule_id']): raise ValueError('Query leakage')
        start = time.monotonic()
        print(f'{arm} fold {f}: fitting {tr.sum()} rows, predicting {va.sum()} rows', flush=True)
        model = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr])
        result[va] = model.predict_proba(X[va])[:, 1]; counts[va] += 1
        print(f'{arm} fold {f}: completed in {time.monotonic()-start:.1f}s', flush=True)
    if not (counts == 1).all() or not np.isfinite(result).all(): raise ValueError('Invalid OOF coverage')
    return result


def main():
    p = argparse.ArgumentParser()
    for flag in ['model-scores','scored-candidates','truth','main-candidates','pool-meta','output-dir']: p.add_argument('--'+flag, required=True)
    p.add_argument('--folds-in'); p.add_argument('--source', action='append', default=[], help='Additional input/source/checkpoint path to hash (repeatable)')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--bootstrap-seed', type=int, default=42); p.add_argument('--bootstrap-replicates', type=int, default=10000)
    args = p.parse_args(); out = Path(args.output_dir)
    if args.threads < 1: p.error('--threads must be positive')
    if args.bootstrap_replicates < 1: p.error('--bootstrap-replicates must be positive')
    out.mkdir(parents=True, exist_ok=False)
    df, conflicts, source_availability, availability = prepare(*(pd.read_parquet(getattr(args, k)) for k in ['scored_candidates','truth','main_candidates','pool_meta','model_scores']))
    conflicts.to_csv(out / 'pool_conflicting_duplicates.csv', index=False)
    df['fold'] = make_folds(df, args.folds_in)
    if not args.folds_in:
        original = np.full(len(df), -1, dtype=int)
        for f, (_, va) in enumerate(GroupKFold(n_splits=5).split(df, df.label, df.molecule_id.to_numpy())): original[va] = f
        if not np.array_equal(df.fold.to_numpy(), original): raise ValueError('Fold construction differs from original GroupKFold')
    folds = df[['molecule_id', 'fold']].drop_duplicates().sort_values('molecule_id')
    folds.to_csv(out / 'folds.csv', index=False)
    assignments = folds.assign(**{f'fold_{i}_assignment': np.where(folds.fold == i, 'test', 'train') for i in range(5)})
    assignments.to_csv(out / 'fold_assignments.csv', index=False)
    features = DB + [v for col in SCORES.values() for v in (col, 'z_' + col)]
    df[KEYS + ['label','fold'] + features].to_parquet(out/'feature_matrix.parquet', index=False)
    arms = arm_features()
    oof = df[KEYS + ['label','fold']].copy(); queries = []; summaries = []
    with threadpool_limits(limits=args.threads):
      for name, columns in arms.items():
        pred = fit_oof(df, columns, name); rank = ranks(df, pred)
        oof[name+'_probability'] = pred; oof[name+'_rank'] = rank
        qm = query_metrics(df, rank); qm['arm'] = name; queries.append(qm)
        for fold in ['all', *range(5)]:
            part = qm if fold == 'all' else qm[qm.fold == fold]
            summaries.append(dict(arm=name, fold=fold, queries=len(part), top1_count=int(part.top1.sum()), hits5_count=int(part.hits5.sum()), recall25_count=int(part.recall25.sum()), **part[METRICS].mean().to_dict()))
    raw_queries = []
    raw_summary = []
    for name, col in SCORES.items():
        qm = query_metrics(df, ranks(df, df[col].to_numpy())); qm['model'] = name; raw_queries.append(qm)
        raw_summary.append(dict(model=name, queries=len(qm), top1_count=int(qm.top1.sum()), hits5_count=int(qm.hits5.sum()), recall25_count=int(qm.recall25.sum()), **qm[METRICS].mean().to_dict()))
    pd.concat(raw_queries, ignore_index=True).to_csv(out/'raw_neural_query_metrics.csv', index=False)
    pd.DataFrame(raw_summary).to_csv(out/'raw_neural_summary.csv', index=False)
    q = pd.concat(queries, ignore_index=True); oof.to_parquet(out/'oof_predictions.parquet', index=False); q.to_csv(out/'query_metrics.csv', index=False)
    pd.DataFrame(summaries).to_csv(out/'summary.csv', index=False)
    comparisons = []; rng = np.random.default_rng(args.bootstrap_seed)
    qwide = {a: q[q.arm == a].sort_values('molecule_id').reset_index(drop=True) for a in arms}
    idx = rng.integers(0, len(folds), size=(args.bootstrap_replicates, len(folds)))
    for baseline in ['db_only','db_spec2mol_r']:
        for arm in arms:
            if arm == baseline: continue
            a, b = qwide[arm], qwide[baseline]
            if not a.molecule_id.equals(b.molecule_id): raise ValueError('Query alignment failure')
            for metric in METRICS:
                delta = a[metric].to_numpy() - b[metric].to_numpy(); samples = delta[idx].mean(axis=1)
                comparisons.append(dict(arm=arm, baseline=baseline, metric=metric, difference=float(delta.mean()), ci95_low=float(np.quantile(samples,.025)), ci95_high=float(np.quantile(samples,.975)), wins=int((delta>0).sum()), losses=int((delta<0).sum()), ties=int((delta==0).sum())))
    pd.DataFrame(comparisons).to_csv(out/'paired_bootstrap.csv', index=False)
    input_paths = [args.model_scores,args.scored_candidates,args.truth,args.main_candidates,args.pool_meta, __file__, *args.source] + ([args.folds_in] if args.folds_in else [])
    fold_proof = []
    for f in range(5):
        train = sorted(folds.loc[folds.fold != f, 'molecule_id'].tolist()); test = sorted(folds.loc[folds.fold == f, 'molecule_id'].tolist())
        overlap = sorted(set(train) & set(test))
        if overlap: raise ValueError('Fold query overlap')
        fold_proof.append(dict(fold=f, train_queries=train, test_queries=test, overlap=overlap))
    metadata = dict(command=sys.argv, settings=vars(args), db_source_availability=source_availability, db_transformed_feature_availability=availability, fold_query_disjointness=fold_proof, raw_neural_summary=raw_summary, inputs={str(Path(x).resolve()):sha(x) for x in input_paths}, folds_sha256=sha(out/'folds.csv'), queries=len(folds), candidates=len(df), pool_conflicting_keys=len(conflicts), features=arms, hgb_params=PARAMS, versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__), bootstrap=dict(seed=args.bootstrap_seed, replicates=args.bootstrap_replicates), summary=summaries, paired_bootstrap=comparisons, caveats=['Selected public candidate panel; these results do not establish generalization to unseen retrieval settings or unexposed data.', 'Query normalization uses each test query’s unlabeled candidate set (transductive).', 'No hyperparameter or ensemble weight tuning performed.', 'The graph panel was used for stopping/model selection; upstream prior and checkpoint exposure remains unresolved.', 'Early stopping is explicitly disabled; the original benchmark used the scikit-learn auto default.', 'Historical fold assignments were not recovered; GroupKFold on the supplied candidate row order constructs deterministic equivalent folds.' if not args.folds_in else 'Fold assignments supplied by caller; provenance depends on input.'])
    (out/'summary.json').write_text(json.dumps(metadata, indent=2)+'\n')
    artifacts = ['oof_predictions.parquet', 'feature_matrix.parquet', 'query_metrics.csv', 'summary.csv', 'summary.json', 'folds.csv', 'fold_assignments.csv', 'raw_neural_query_metrics.csv', 'raw_neural_summary.csv', 'paired_bootstrap.csv', 'pool_conflicting_duplicates.csv']
    (out/'sha256_manifest.json').write_text(json.dumps({name: sha(out/name) for name in artifacts}, indent=2)+'\n')

if __name__ == '__main__': main()
