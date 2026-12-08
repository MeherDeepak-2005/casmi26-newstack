"""Evaluate one stop-selected Hybrid checkpoint against the frozen three-model ensemble."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.dataset as ds
import torch
from rdkit import rdBase

import compare_retrieval as retrieval
import spec2mol_r_features as features
from spec2mol_r_graph import molecule_graph
from spec2mol_r_graph_inference import load_hybrid_model
from spec2mol_r_inference import FP_WEIGHT, TEMPERATURE


BASELINE_WEIGHTS = {'old': 0.40, 'depth7': 0.30, 'depth5': 0.30}
HYBRID_WEIGHTS = {'old': 0.40, 'depth7': 0.30, 'hybrid': 0.30}
PPM = 10
SOURCE = 'enveda-180'
OLD_CHECKPOINT_SHA256 = '7fcb420d7f4849a90a278303439f0965a9645e695ed98e6d474bd6885db70eb3'


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def require_hash(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')
    return actual


def check_selected_checkpoint(run_dir, split_hash):
    base = read_json(run_dir / 'hybrid_base_result.json')
    stage = read_json(run_dir / 'hybrid_np_result.json')
    for result, name in ((base, 'hybrid_base.pt'), (stage, 'hybrid_np.pt')):
        if (result['status'] != 'complete' or result['arch'] != 'hybrid'
                or result['checkpoint'] != name or result['split_sha256'] != split_hash):
            raise ValueError(f'{name} is not a completed Hybrid stage on this split')
    if (base['selected_step'] <= 0 or stage['warm_start_sha256'] != base['checkpoint_sha256']
            or stage['warm_start_fallback'] != (stage['selected_step'] == 0)):
        raise ValueError('Final stage has inconsistent base lineage or selection metadata')
    require_hash(run_dir / base['checkpoint'], base['checkpoint_sha256'])
    checkpoint = run_dir / stage['checkpoint']
    require_hash(checkpoint, stage['checkpoint_sha256'])
    return checkpoint, stage


def checked_holdout(split):
    ids = split['retrieval_holdout']
    holdout = set(ids)
    if not holdout or len(ids) != len(holdout):
        raise ValueError('Expected a nonempty holdout with unique identities')
    for partition in ('train', 'stop', 'audit'):
        if holdout.intersection(split[partition]):
            raise ValueError(f'Retrieval holdout overlaps {partition}')
    raw_keys = split['retrieval_raw_keys']
    if set(raw_keys) != holdout or any(not keys for keys in raw_keys.values()):
        raise ValueError('Missing raw aliases for retrieval holdout')
    lookup = {}
    for key, aliases in raw_keys.items():
        for alias in aliases:
            if lookup.setdefault(alias, key) != key:
                raise ValueError(f'Raw alias {alias} belongs to multiple holdout queries')
    return lookup


def load_queries(train, lookup, old_dir):
    columns = ['inchikey14', 'instrument_type', 'precursor_mz', 'adduct',
               'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
    filt = (ds.field('ingest_lib') == SOURCE) & ds.field('inchikey14').isin(list(lookup))
    queries = {key: [] for key in lookup.values()}
    old_spectrum = retrieval.old_module('spectrum', old_dir)
    for batch in ds.dataset(train).to_batches(columns=columns, filter=filt):
        for row in batch.to_pylist():
            precursor = row['precursor_mz']
            adduct = row['adduct']
            instrument = row['instrument_type']
            if ('timstof' not in str(instrument).lower() or adduct not in retrieval.ION_OFFSETS
                    or precursor is None or not np.isfinite(precursor)):
                continue
            neutral_mass = precursor - retrieval.ION_OFFSETS[adduct]
            if neutral_mass <= 0:
                continue
            args = (row['ms2_mzs'], row['ms2_normalized_intensities'], precursor, adduct,
                    row['ionization_mode'], row['collision_energy_ev'])
            new = retrieval.graph_spectrum.spectrum(*args, instrument)
            old = old_spectrum.spectrum(*args)
            if new is not None and old is not None and min(new[1], old[1]) >= 3:
                queries[lookup[row['inchikey14']]].append((neutral_mass, new, old))
    return queries


def zscore(scores):
    if not len(scores):
        return scores
    sigma = scores.std()
    return (scores - scores.mean()) / (sigma if sigma > 1e-8 else 1.0)


def ensemble_scores(scores, weights):
    return sum(weight * zscore(scores[name]) for name, weight in weights.items())


def rank_truth(keys, scores, truth):
    ranks = np.lexsort((keys, -scores))
    hit = np.flatnonzero(keys[ranks] == truth)
    return int(hit[0]) + 1 if len(hit) else None


def paired_summary(rows, arm):
    baseline = np.array([reciprocal_rank(row['baseline_rank']) for row in rows])
    candidate = np.array([reciprocal_rank(row[arm]) for row in rows])
    delta = candidate - baseline
    rng = np.random.default_rng(20261205)
    boot = rng.choice(delta, size=(10_000, len(delta)), replace=True).mean(axis=1)
    return {
        'baseline_mrr25': float(baseline.mean()),
        'hybrid_ensemble_mrr25': float(candidate.mean()),
        'delta_mrr25': float(delta.mean()),
        'paired_bootstrap_ci95': np.quantile(boot, [0.025, 0.975]).tolist(),
        'top1_rescues': sum(row['baseline_rank'] != 1 and row[arm] == 1 for row in rows),
        'top1_breaks': sum(row['baseline_rank'] == 1 and row[arm] != 1 for row in rows),
        'beats_baseline': bool(delta.mean() > 0),
    }


def reciprocal_rank(rank):
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def load_models(baseline_runs, old_dir, holdout, hybrid_checkpoint, device):
    graph_run = baseline_runs / 'nnboost_graph_v1'
    reference_split = read_json(graph_run / 'split.json')
    if any(holdout.intersection(reference_split[name]) for name in ('train', 'stop', 'audit')):
        raise ValueError('Retrieval holdout overlaps the historical graph split')
    models, hashes = {}, {}
    for name, folder, depth in (('depth5', graph_run, 5),
                                ('depth7', baseline_runs / 'nnboost_graph_d7', 7)):
        for partition in ('stop', 'audit'):
            rows = read_json(folder / f'{partition}_paired.json')['queries']
            if {r['molecule_id'] for r in rows} != set(reference_split[partition]):
                raise ValueError(f'{name} {partition} differs from the historical graph split')
        path = folder / 'graph_best.pt'
        hashes[name] = require_hash(path, read_json(folder / 'result.json')['checkpoint_sha256'])
        models[name] = retrieval.load_graph_model(path, device=device)
        if models[name].cfg['graph_depth'] != depth:
            raise ValueError(f'Unexpected graph depth for {path}')
    old = retrieval.old_module('model', old_dir)
    path = old_dir / 'spec2mol_r.pt'
    hashes['old'] = require_hash(path, OLD_CHECKPOINT_SHA256)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    net = old.SpecMol(**saved['cfg'])
    net.load_state_dict(saved['model'])
    models['old'] = net.to(device).eval()
    if hybrid_checkpoint is not None:
        models['hybrid'] = load_hybrid_model(hybrid_checkpoint, device=device)
    return models, hashes


def encode_candidates(models, smiles, device, old_dir):
    old_features = retrieval.old_module('features', old_dir)
    fingerprints = {'old': [], 'graph': []}
    embeddings = {name: [] for name in models}
    for start in range(0, len(smiles), 64):
        batch = smiles[start:start + 64]
        structures = [features.structure_features(s) for s in batch]
        graphs = [molecule_graph(s) for s in batch]
        old_fp = [old_features.structure_fp(s) for s in batch]
        if any(row is None for row in structures + graphs + old_fp):
            raise ValueError('A candidate could not be encoded by every model')
        g = retrieval.batch_graphs(graphs, device)
        fp, desc = zip(*structures)
        fp = torch.as_tensor(np.stack(fp), dtype=torch.float32, device=device)
        desc = torch.as_tensor(np.stack(desc), device=device)
        old_fp = torch.as_tensor(np.stack(old_fp), dtype=torch.float32, device=device)
        fingerprints['old'].append(old_fp)
        fingerprints['graph'].append(fp)
        embeddings['old'].append(models['old'].encode_molecules(old_fp))
        for name in ('depth5', 'depth7'):
            embeddings[name].append(models[name].encode_molecules(g, desc))
        if 'hybrid' in models:
            embeddings['hybrid'].append(models['hybrid'].encode_molecules(g, fp, desc))
    return ({k: torch.cat(v) for k, v in fingerprints.items()},
            {k: torch.cat(v) for k, v in embeddings.items()})


def score_query(models, query, embeddings, fingerprints, local, device):
    scores = {}
    for name, model in models.items():
        spectra = [row[2 if name == 'old' else 1] for row in query]
        zs, ps = [], []
        for start in range(0, len(spectra), 64):
            x, lengths, meta, adduct = zip(*spectra[start:start + 64])
            z, p = model.encode_spectra(torch.from_numpy(np.stack(x)).to(device),
                                        torch.as_tensor(lengths, device=device),
                                        torch.from_numpy(np.stack(meta)).to(device),
                                        torch.as_tensor(adduct, device=device))
            zs.append(z.float())
            ps.append(p.float())
        z, logits = torch.cat(zs).mean(0), torch.cat(ps).mean(0)
        fp = fingerprints['old' if name == 'old' else 'graph'][local]
        score = embeddings[name][local].float() @ z / TEMPERATURE + FP_WEIGHT * (fp @ logits) / fp.shape[1]
        scores[name] = score.cpu().numpy().astype(np.float64)
        if not np.isfinite(scores[name]).all():
            raise ValueError(f'Nonfinite candidate scores from {name}')
    return scores


@torch.inference_mode()
def score_holdout(models, catalogue, queries, device, old_dir):
    keys, smiles, masses = (catalogue[name] for name in ('keys', 'smiles', 'mass'))
    if (keys.ndim != 1 or not (keys.shape == smiles.shape == masses.shape)
            or len(np.unique(keys)) != len(keys) or not np.isfinite(masses).all()
            or np.any(masses <= 0) or not set(queries).issubset(set(keys))):
        raise ValueError('Invalid or incomplete fixed retrieval catalogue')
    order = np.argsort(masses, kind='stable')
    sorted_mass = masses[order]
    pools = {key: retrieval.mass_search([row[0] for row in query], order, sorted_mass, PPM)
             for key, query in queries.items()}
    needed = sorted({index for pool in pools.values() for index in pool})
    if needed:
        fingerprints, embeddings = encode_candidates(models, smiles[needed].tolist(), device, old_dir)
        lookup = {index: i for i, index in enumerate(needed)}
    rows = []
    for key, pool in sorted(pools.items()):
        labels = keys[pool]
        query = queries[key]
        rec = {'molecule_id': key, 'spectra': len(query), 'candidates': len(pool),
               'truth_in_pool': bool(key in labels), 'baseline_rank': None, 'hybrid_ensemble_rank': None}
        if pool:
            scores = score_query(models, query, embeddings, fingerprints, [lookup[i] for i in pool], device)
            rec['baseline_rank'] = rank_truth(labels, ensemble_scores(scores, BASELINE_WEIGHTS), key)
            if 'hybrid' in models:
                rec['hybrid_ensemble_rank'] = rank_truth(labels, ensemble_scores(scores, HYBRID_WEIGHTS), key)
        rows.append(rec)
    return rows


@torch.inference_mode()
def evaluate(args):
    old_dir = args.baseline_runs / 'spec2mol_r_v1/casmi26-spec2mol-r'
    if args.output.exists():
        raise FileExistsError(args.output)
    split_path = args.run_dir / 'split.json'
    split = read_json(split_path)
    lookup = checked_holdout(split)
    catalogue_path = args.run_dir / 'retrieval_catalogue.npz'
    catalogue_hash = require_hash(catalogue_path, split['retrieval_catalogue_sha256'])
    train_hash = require_hash(args.train, split['train_sha256'])
    split_hash = file_sha256(split_path)
    checkpoint, stage = None, None
    if not args.baseline_only:
        checkpoint, stage = check_selected_checkpoint(args.run_dir, split_hash)
    print(f'Loading measured spectra for {len(split["retrieval_holdout"])} held-out identities', flush=True)
    queries = load_queries(args.train, lookup, old_dir)
    if not any(queries.values()):
        raise ValueError('No compatible spectra found in the reserved holdout')
    models, hashes = load_models(args.baseline_runs, old_dir, set(queries), checkpoint, args.device)
    if checkpoint is not None:
        hashes['hybrid'] = stage['checkpoint_sha256']
    print(f'Scoring {len(queries)} queries at {PPM} ppm on {args.device}', flush=True)
    with np.load(catalogue_path, allow_pickle=False) as catalogue:
        rows = score_holdout(models, catalogue, queries, args.device, old_dir)
    report = {
        'source': SOURCE, 'ppm': PPM, 'queries': len(rows),
        'queries_without_usable_spectra': sum(not row['spectra'] for row in rows),
        'truth_in_pool': sum(row['truth_in_pool'] for row in rows),
        'baseline_weights': BASELINE_WEIGHTS,
        'checkpoint_sha256': hashes, 'catalogue_sha256': catalogue_hash,
        'split_sha256': split_hash, 'train_sha256': train_hash, 'rdkit_version': rdBase.rdkitVersion,
        'legacy_reference_exposure': 'Spec2Mol-R v1 used a different split; its training exposure is unverified.',
        'baseline_mrr25': float(np.mean([reciprocal_rank(row['baseline_rank']) for row in rows])),
    }
    if checkpoint is not None:
        report['hybrid_weights'] = HYBRID_WEIGHTS
        report['hybrid_selected_step'] = stage['selected_step']
        report['hybrid_warm_start_fallback'] = stage['warm_start_fallback']
        report.update(paired_summary(rows, 'hybrid_ensemble_rank'))
    with TemporaryDirectory(prefix='.hybrid-eval-', dir=args.output.parent) as temp_dir:
        temporary_report = Path(temp_dir) / 'report.json'
        temporary_report.write_text(json.dumps(dict(report, per_query=rows), indent=2) + '\n')
        os.link(temporary_report, args.output)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--train', type=Path, default=retrieval.ROOT / 'data/train.parquet')
    parser.add_argument('--baseline-runs', type=Path, default=retrieval.RUNS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args)


if __name__ == '__main__':
    main()
