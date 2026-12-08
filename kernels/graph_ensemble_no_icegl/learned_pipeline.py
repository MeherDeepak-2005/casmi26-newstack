"""Apply the portable learned model to the complete Engine 1 candidate pool."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from learned_reranker import aggregate_pool_metadata, build_features, load_model, predict_proba, rank_candidates


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Engine1LearnedReranker:
    def __init__(self, model, metadata, pool_keys, popularity, scorer, audit_path):
        self.model, self.scorer = model, scorer
        self.pool_keys = np.asarray([_text(k) for k in pool_keys])
        self.popularity = np.asarray(popularity, dtype=np.float32)
        if len(self.pool_keys) != len(self.popularity) or len(metadata) != len(self.pool_keys):
            raise ValueError('Pool arrays and metadata differ in length')
        if not np.array_equal(metadata.key.map(_text).to_numpy(), self.pool_keys):
            raise ValueError('Pool metadata and candidate index differ')
        self.source = metadata.src.to_numpy()
        self.meta = aggregate_pool_metadata(metadata).set_index('key', verify_integrity=True)
        self.audit_path = Path(audit_path)
        self.audit = {'status': 'running', 'queries_seen': 0, 'queries_ranked': 0,
                      'queries_without_pool': 0, 'eligible_queries': 0,
                      'eligible_candidates': 0, 'learned_candidates': 0,
                      'fallback_count': 0, 'fallbacks': [], 'unscorable': 0}
        self.write_audit()

    def write_audit(self, status=None):
        if status is not None:
            self.audit['status'] = status
        self.audit_path.write_text(json.dumps(self.audit, indent=2), encoding='utf-8')

    def choose_order(self, mid, candidate, raw_scores, lib_max):
        raw_scores = np.asarray(raw_scores)
        original = np.argsort(-raw_scores, kind='stable')
        self.audit['queries_seen'] += 1
        has_pool = bool(np.any(np.asarray(candidate.pid) >= 0))
        self.audit['eligible_queries'] += int(has_pool)
        try:
            if not (len(candidate.key) == len(candidate.pid) == len(candidate.smiles) == len(raw_scores)):
                raise ValueError('Candidate lengths differ')
            if not np.isfinite(raw_scores).all():
                raise ValueError('Nonfinite LightGBM scores')
            seen, unique = set(), []
            for i in original:
                key = _text(candidate.key[i])
                if key not in seen:
                    seen.add(key); unique.append(int(i))
            unique = np.asarray(unique, dtype=int)
            pool = [i for i in unique if int(candidate.pid[i]) >= 0]
            if not pool:
                self.audit['eligible_queries'] -= int(has_pool)
                self.audit['queries_without_pool'] += 1
                return unique
            self.audit['eligible_candidates'] += len(pool)
            pids = np.asarray([int(candidate.pid[i]) for i in pool])
            keys = [_text(candidate.key[i]) for i in pool]
            if (pids >= len(self.pool_keys)).any() or not np.array_equal(self.pool_keys[pids], keys):
                raise ValueError('Candidate pool index and key differ')
            smis = [_text(candidate.smiles[i]) for i in pool]
            result, _, _ = self.scorer.score_batch({str(mid): smis}, None, 1)
            neural = np.asarray(result[str(mid)], dtype=float)
            if len(neural) != len(pool):
                raise ValueError('Neural score length differs')
            eligible = np.isfinite(neural)
            self.audit['unscorable'] += int((~eligible).sum())
            if not eligible.all():
                raise ValueError('At least one pool-backed candidate has no neural score')
            meta = self.meta.loc[keys].reset_index()
            frame = meta.assign(molecule_id=str(mid), candidate_id=keys,
                popularity=self.popularity[pids], pool_source=self.source[pids],
                lib_max=np.float32(lib_max), ensemble_score=np.where(eligible, neural, 0.0))
            features = build_features(frame)
            probabilities = predict_proba(features.loc[eligible], self.model)
            ranks = rank_candidates(frame.loc[eligible], probabilities)
            ordered = np.asarray(pool)[eligible][np.argsort(ranks, kind='stable')]
            eligible_indices = set(np.asarray(pool)[eligible].tolist())
            slots = [j for j, i in enumerate(unique) if i in eligible_indices]
            unique[slots] = ordered
            self.audit['queries_ranked'] += 1
            self.audit['learned_candidates'] += len(pool)
            return unique
        except Exception as exc:
            self.audit['fallback_count'] += 1
            self.audit['fallbacks'].append({'molecule_id': str(mid), 'error': repr(exc)})
            self.write_audit()
            print('LEARNED RERANK FALLBACK', mid, repr(exc), flush=True)
            return original


    def finalize(self):
        try:
            if self.audit['eligible_queries'] and not self.audit['queries_ranked']:
                self.write_audit('failed_all_eligible_queries_fell_back')
                raise RuntimeError('Every eligible learned reranking query fell back')
            self.write_audit('ok')
        finally:
            self.scorer.close()


def validate_artifacts(base, assets):
    """Validate portable model, runtime and neural assets without torch."""
    base = Path(base)
    manifest = json.loads((base / 'learned_reranker_manifest.json').read_text())
    for name, expected in [('learned_reranker_model.json', manifest['model_sha256']),
                           ('learned_reranker.py', manifest['runtime_source_sha256'])]:
        if sha256(base / name) != expected:
            raise ValueError('Learned model or runtime checksum differs: ' + name)
    for name, expected in manifest['model_source_sha256'].items():
        candidates = [Path(assets) / name, Path(assets) / 'graph_src' / name]
        if name.startswith('old_specmol_'):
            candidates.append(Path(assets) / 'old_specmol' / name.removeprefix('old_specmol_'))
        matches = [p for p in candidates if p.is_file()]
        if not matches or sha256(matches[0]) != expected:
            raise ValueError('Neural source checksum differs: ' + name)
    for name, expected in manifest['checkpoint_sha256'].items():
        if sha256(Path(assets) / name) != expected:
            raise ValueError('Neural checkpoint checksum differs: ' + name)
    return load_model(base / 'learned_reranker_model.json')


def initialise(test_df, pool_keys, popularity, pool_meta_path, assets, audit_path):
    """Initialize globally; missing assets or metadata must fail before queries."""
    model = validate_artifacts(Path(__file__).resolve().parent, assets)
    metadata = pd.read_parquet(pool_meta_path)
    from combined_hooks import _EnsembleScorer
    import torch
    with torch.inference_mode():
        scorer = _EnsembleScorer(Path(assets), test_df, spec_batch=64, max_atoms=8192, max_graphs=64)
    engine = Engine1LearnedReranker(model, metadata, pool_keys, popularity, scorer, audit_path)
    base = Path(__file__).resolve().parent
    engine.audit['model_sha256'] = sha256(base / 'learned_reranker_model.json')
    engine.audit['manifest_sha256'] = sha256(base / 'learned_reranker_manifest.json')
    engine.audit['scope'] = 'Engine 1 before top-60; later pipeline rules remain active'
    engine.write_audit()
    return engine
