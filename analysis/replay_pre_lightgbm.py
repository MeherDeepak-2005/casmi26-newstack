"""Compare three shortlist rankers on one capture and one forward capacity."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import lzma
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'kernels/graph_ensemble/assets'
KEY = ['molecule_id', 'candidate_id']
ARMS = ('lightgbm', 'graph_fp', 'blend')


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(frame, columns, unique=None):
    if set(columns) - set(frame):
        raise ValueError(f'Missing columns: {sorted(set(columns) - set(frame))}')
    for column in set(columns) & {'molecule_id', 'candidate_id', 'smiles'}:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f'Invalid {column}')
    if unique is not None and frame.duplicated(unique).any():
        raise ValueError(f'Duplicate rows for {unique}')


def score_graph(candidates, spectra, assets, query_batch):
    """Reuse the deployed ensemble, including its spectrum processing and score normalization."""
    import torch

    torch.set_num_threads(4)
    module = import_file(ASSETS.parent / 'v66ag_graph_hooks.py', 'shortlist_graph_hooks')
    items = list(candidates.groupby('molecule_id', sort=False, observed=True))
    session = module._EnsembleSession(assets, spectra, target_mids={mid for mid, _ in items})
    values = pd.Series(np.nan, index=candidates.index, dtype=float)
    try:
        for start in range(0, len(items), query_batch):
            groups = items[start:start + query_batch]
            scores, _, _ = session.score_batch(
                {mid: group['smiles'].tolist() for mid, group in groups}, pool=None, n_workers=1)
            for mid, group in groups:
                values.loc[group.index] = scores[mid]
            print(f'Graph+FP scored {min(start + query_batch, len(items))}/{len(items)} candidate pools',
                  flush=True)
    finally:
        session.close()
    return values


def normalized(values):
    finite = np.isfinite(values)
    result = np.zeros(len(values), dtype=float)
    if finite.any():
        scores = values[finite]
        std = scores.std()
        result[finite] = (scores - scores.mean()) / (std if std > 1e-8 else 1.0)
    return result


def rank_candidates(candidates, truth, budget, graph_weight):
    """Score every candidate before selecting the same number of identities per arm."""
    validate(candidates, [*KEY, 'smiles', 'lightgbm_score', 'graph_fp_score'], KEY)
    validate(truth, KEY, KEY)
    if not len(truth) or set(candidates['molecule_id']) - set(truth['molecule_id']):
        raise ValueError('Every captured query must have a truth identity')
    if budget < 1 or not 0 < graph_weight < 1:
        raise ValueError('Budget must be positive and blend weight must be between zero and one')
    if not np.isfinite(candidates['lightgbm_score'].to_numpy(float)).all():
        raise ValueError('LightGBM scores must be finite for the entire capture')
    if not np.isfinite(candidates['graph_fp_score'].to_numpy(float)).any():
        raise ValueError('Graph+FP failed to score any candidate')

    groups = {mid: group for mid, group in candidates.groupby('molecule_id', sort=False, observed=True)}
    plans, records = [], []
    for mid, aliases in truth.groupby('molecule_id', sort=True, observed=True):
        truths = set(aliases['candidate_id'])
        group = groups.get(mid, candidates.iloc[:0])
        ids = group['candidate_id'].to_numpy(str)
        lightgbm = group['lightgbm_score'].to_numpy(float)
        graph = group['graph_fp_score'].to_numpy(float)
        available = np.isfinite(graph)
        blend = (1 - graph_weight) * normalized(lightgbm) + graph_weight * normalized(graph)
        # Unscorable Graph+FP candidates remain eligible for LightGBM and the blend.
        # The blend adds zero graph evidence, and graph-only assigns them the bottom tier.
        graph = np.where(available, graph, -np.inf)
        record = {'molecule_id': mid, 'pool_size': len(ids), 'graph_scored': int(available.sum()),
                  'truth_in_pool': any(candidate in truths for candidate in ids),
                  'truth_graph_scorable': any(candidate in truths and valid for candidate, valid in zip(ids, available))}
        for arm, scores in zip(ARMS, (lightgbm, graph, blend)):
            order = np.lexsort((ids, -scores))[:budget]
            record[arm] = next((r for r, i in enumerate(order, 1) if ids[i] in truths), None)
            selected = group.iloc[order][[*KEY, 'smiles']].copy()
            selected['arm'] = arm
            selected['shortlist_rank'] = np.arange(1, len(selected) + 1)
            plans.append(selected)
        records.append(record)
    return pd.concat(plans, ignore_index=True), records


def demands(plan):
    return plan[[*KEY, 'smiles']].drop_duplicates().sort_values(KEY, ignore_index=True)


def fragment_scores(plan, spectra, module_path):
    """Optional local proxy using the existing MetFrag-lite scorer with its fixed defaults."""
    module = import_file(module_path, 'shortlist_metfrag')
    mapping = {mid: group for mid, group in spectra.groupby('molecule_id', sort=False, observed=True)}
    cache, result = {}, []
    for mid, group in demands(plan).groupby('molecule_id', sort=False, observed=True):
        query = [
            dict(mz=row.ms2_mzs, it=row.ms2_normalized_intensities, adduct=row.adduct,
                 prec=row.precursor_mz, mode=-1 if str(row.ionization_mode).lower().startswith('neg') else 1)
            for row in mapping[mid].itertuples(index=False)
        ]
        scores = module.score_molecule(query, group['smiles'].tolist(), cache=cache)
        result.append(group[KEY].assign(forward_score=scores))
    return pd.concat(result, ignore_index=True)


def materialize_fragment_proxy(output_dir):
    notebook = json.loads((ASSETS.parent / 'casmi26-graph-ensemble.ipynb').read_text())
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if "for _name, (_sha, _payload) in {" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                mapping = getattr(node.iter.func, 'value', None)
                if isinstance(mapping, ast.Dict):
                    bundles = ast.literal_eval(mapping)
                    if 'frag_rescore.py' not in bundles:
                        continue
                    expected, encoded = bundles['frag_rescore.py']
                    body = lzma.decompress(base64.b85decode(encoded))
                    if hashlib.sha256(body).hexdigest() != expected:
                        raise ValueError('Pinned fragment scorer checksum differs')
                    target = output_dir / 'frag_rescore.py'
                    target.write_bytes(body)
                    return target
    raise ValueError('Pinned fragment scorer is missing from the graph notebook')


def replay_forward(plan, forward, truth, records):
    validate(forward, [*KEY, 'forward_score'], KEY)
    selected = plan.merge(forward[[*KEY, 'forward_score']], on=KEY, how='left', validate='many_to_one')
    if not np.isfinite(selected['forward_score'].to_numpy(float)).all():
        raise ValueError('Forward scores must be finite for the union of all three shortlists')
    selected = selected.sort_values(['molecule_id', 'arm', 'forward_score', 'candidate_id'],
                                    ascending=[True, True, False, True]).copy()
    selected['forward_rank'] = selected.groupby(['molecule_id', 'arm'], observed=True).cumcount() + 1
    hits = selected.merge(truth[KEY], on=KEY, how='inner')
    first = hits.groupby(['molecule_id', 'arm'], observed=True)['forward_rank'].min().to_dict()
    for record in records:
        mid = record['molecule_id']
        record['forward'] = {arm: first.get((mid, arm)) for arm in ARMS}


def summarize(records, budget, forward=False):
    ranks = {arm: np.array([(row['forward'] if forward else row)[arm] or np.inf for row in records])
             for arm in ARMS}
    recall = {arm: rank <= budget for arm, rank in ranks.items()}
    rr = {arm: np.where(rank <= 25, 1 / rank, 0.0) for arm, rank in ranks.items()}
    rng = np.random.default_rng(20261207)
    boot_ids = rng.integers(len(records), size=(10000, len(records)))
    result = {}
    for arm, rank in ranks.items():
        delta = rr[arm] - rr['lightgbm']
        gain = recall[arm].astype(int) - recall['lightgbm'].astype(int)
        result[arm] = {
            'recall_count': int(recall[arm].sum()),
            'recall': float(recall[arm].mean()),
            'top1_count': int((rank == 1).sum()),
            'mrr25': float(rr[arm].mean()),
            'recall_rescues_vs_lightgbm': int((gain > 0).sum()),
            'recall_losses_vs_lightgbm': int((gain < 0).sum()),
            'recall_delta_ci95': np.quantile(gain[boot_ids].mean(axis=1), [0.025, 0.975]).tolist(),
            'delta_mrr25_vs_lightgbm': float(delta.mean()),
            'mrr25_delta_ci95': np.quantile(delta[boot_ids].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', required=True, type=Path)
    p.add_argument('--truth', required=True, type=Path)
    p.add_argument('--spectra', type=Path, help='Required to compute Graph+FP or local fragment scores')
    p.add_argument('--assets', type=Path, default=ASSETS)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--cohort', required=True, help='Capture provenance shown on each report')
    p.add_argument('--budget', action='append', type=int, default=[])
    p.add_argument('--graph-weight', type=float, default=0.5)
    p.add_argument('--query-batch', type=int, default=12)
    forward = p.add_mutually_exclusive_group()
    forward.add_argument('--forward-scores', type=Path)
    forward.add_argument('--fragment-module', type=Path)
    forward.add_argument('--fragment-proxy', action='store_true', help='Replay with the pinned MetFrag-lite proxy')
    args = p.parse_args()
    budgets = sorted(set(args.budget or [25, 40, 60]))
    if min(budgets) < 1 or args.query_batch < 1 or not 0 < args.graph_weight < 1:
        p.error('Budgets and query batch must be positive, with a blend weight between zero and one')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    candidates, truth = pd.read_parquet(args.candidates), pd.read_parquet(args.truth)
    validate(candidates, [*KEY, 'smiles', 'lightgbm_score'], KEY)
    validate(truth, KEY, KEY)
    spectra = pd.read_parquet(args.spectra) if args.spectra is not None else None
    if spectra is not None:
        validate(spectra, ['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz',
                           'ms2_mzs', 'ms2_normalized_intensities'])
    if 'graph_fp_score' not in candidates:
        if spectra is None:
            p.error('--spectra is required when the capture has no Graph+FP scores')
        candidates['graph_fp_score'] = score_graph(candidates, spectra, args.assets, args.query_batch)
    candidates.to_parquet(args.output_dir / 'scored_candidates.parquet', index=False)
    plans = {}
    for budget in budgets:
        plan, records = rank_candidates(candidates, truth, budget, args.graph_weight)
        plan.to_parquet(args.output_dir / f'shortlists_k{budget}.parquet', index=False)
        plans[budget] = plan, records
    union = demands(pd.concat([plan for plan, _ in plans.values()], ignore_index=True))
    union.to_parquet(args.output_dir / 'forward_requests.parquet', index=False)
    source, scores = None, None
    if args.forward_scores is not None:
        source, scores = str(args.forward_scores), pd.read_parquet(args.forward_scores)
    elif args.fragment_module is not None or args.fragment_proxy:
        if spectra is None:
            p.error('--spectra is required for fragment replay')
        if args.fragment_proxy:
            args.fragment_module = materialize_fragment_proxy(args.output_dir)
        source, scores = 'MetFrag-lite proxy', fragment_scores(union, spectra, args.fragment_module)
        scores.to_parquet(args.output_dir / 'fragment_scores.parquet', index=False)
    report = {'cohort': args.cohort, 'blend_graph_weight': args.graph_weight, 'forward_source': source,
              'inputs_sha256': {name: fingerprint(path) for name, path in (
                  ('candidates', args.candidates), ('truth', args.truth), ('spectra', args.spectra),
                  ('forward_scores', args.forward_scores), ('fragment_module', args.fragment_module)) if path},
              'candidate_pairs': len(candidates), 'shared_forward_requests': len(union), 'budgets': {}}
    for budget, (plan, records) in plans.items():
        info = {'queries': len(records), 'truth_in_pool': sum(row['truth_in_pool'] for row in records),
                'truth_graph_scorable': sum(row['truth_graph_scorable'] for row in records),
                'graph_scored_pairs': sum(row['graph_scored'] for row in records),
                'candidate_requests_by_arm': {arm: int((plan['arm'] == arm).sum()) for arm in ARMS},
                'shortlist': summarize(records, budget)}
        if scores is not None:
            replay_forward(plan, scores, truth, records)
            info['forward'] = summarize(records, budget, forward=True)
        report['budgets'][budget] = info
        (args.output_dir / f'per_query_k{budget}.json').write_text(json.dumps(records, indent=2) + '\n')
    report['seconds'] = time.monotonic() - start
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
