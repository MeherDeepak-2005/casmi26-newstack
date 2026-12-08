"""Small deterministic integration checks for Engine 1 candidate ordering."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import learned_pipeline as lp


class Scorer:
    def __init__(self, scores):
        self.scores = scores
        self.seen = None

    def close(self):
        self.closed = True

    def score_batch(self, items, pool, nw):
        self.seen = items
        return {next(iter(items)): np.asarray(self.scores)}, {}, len(self.scores)


def make_engine(tmp_path, scores):
    meta = pd.DataFrame({'key': ['A', 'B', 'C'], 'mass': [10., 20., 30.],
        'n_heavy': [1, 2, 3], 'src': [1, 2, 3], 'train_sid': [2, 3, 4],
        'np_likeness': [.1, .2, .3]})
    scorer = Scorer(scores)
    engine = lp.Engine1LearnedReranker({}, meta, meta.key, [1., 2., 3.], scorer, tmp_path / 'audit.json')
    # Highest LGB representative of A is index 0, generated is index 1.
    c = SimpleNamespace(key=np.array(['A', 'G', 'B', 'A', 'C']),
        pid=np.array([0, -1, 1, 0, 2]), smiles=np.array(['a', 'g', 'b', 'old_a', 'c']))
    return engine, scorer, c


def test_complete_pool_ranking_and_slots(tmp_path, monkeypatch):
    engine, scorer, c = make_engine(tmp_path, [1., 2., 3.])
    seen = {}
    real_build = lp.build_features
    def capture(frame):
        seen['frame'] = frame.copy()
        seen['features'] = real_build(frame)
        return seen['features']
    monkeypatch.setattr(lp, 'build_features', capture)
    monkeypatch.setattr(lp, 'predict_proba', lambda features, model: np.array([.1, .9, .5]))
    order = engine.choose_order('m', c, [5., 4., 3., 2., 1.], .2)
    assert order.tolist() == [2, 1, 4, 0]
    assert scorer.seen == {'m': ['a', 'b', 'c']}
    assert seen['frame'].candidate_id.tolist() == ['A', 'B', 'C']
    assert seen['frame'].pool_source.tolist() == [1, 2, 3]
    assert str(seen['frame'].popularity.dtype) == 'float32'
    assert str(seen['frame'].lib_max.dtype) == 'float32'
    assert seen['features'].pool_sz.tolist() == [3., 3., 3.]
    assert engine.audit['fallbacks'] == []


def test_unscorable_and_bad_index_fall_back_to_original(tmp_path):
    engine, _, c = make_engine(tmp_path, [1., np.nan, 3.])
    original = [0, 1, 2, 3, 4]
    assert engine.choose_order('m', c, [5., 4., 3., 2., 1.], .2).tolist() == original
    assert 'no neural score' in engine.audit['fallbacks'][0]['error']
    c.pid[2] = 2
    assert engine.choose_order('n', c, [5., 4., 3., 2., 1.], .2).tolist() == original
    assert 'index and key differ' in engine.audit['fallbacks'][1]['error']
    assert (tmp_path / 'audit.json').is_file()


def test_artifact_preflight_rejects_tampering_without_torch(tmp_path):
    import hashlib
    import json
    import pytest
    from learned_reranker import FEATURES
    runtime = tmp_path / 'learned_reranker.py'
    runtime.write_text('runtime source')
    model = tmp_path / 'learned_reranker_model.json'
    model.write_text(json.dumps({'format_version': 1, 'feature_order': FEATURES}))
    source = tmp_path / 'ensemble_infer.py'
    source.write_text('source')
    checkpoint = tmp_path / 'graph_d7.pt'
    checkpoint.write_bytes(b'checkpoint')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {'model_sha256': digest(model), 'runtime_source_sha256': digest(runtime),
        'model_source_sha256': {source.name: digest(source)},
        'checkpoint_sha256': {checkpoint.name: digest(checkpoint)}}
    (tmp_path / 'learned_reranker_manifest.json').write_text(json.dumps(manifest))
    assert lp.validate_artifacts(tmp_path, tmp_path)['feature_order'] == FEATURES
    source.write_text('tampered')
    with pytest.raises(ValueError, match='source checksum'):
        lp.validate_artifacts(tmp_path, tmp_path)
    source.write_text('source')
    checkpoint.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checkpoint checksum'):
        lp.validate_artifacts(tmp_path, tmp_path)


def test_all_fallbacks_fail_finalization_and_close(tmp_path):
    import pytest
    engine, scorer, c = make_engine(tmp_path, [1., np.nan, 3.])
    engine.choose_order('m', c, [5., 4., 3., 2., 1.], .2)
    with pytest.raises(RuntimeError, match='Every eligible'):
        engine.finalize()
    assert scorer.closed
    assert engine.audit['status'] == 'failed_all_eligible_queries_fell_back'
    assert engine.audit['eligible_queries'] == engine.audit['fallback_count'] == 1


def test_missing_model_fails_preflight(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        lp.validate_artifacts(tmp_path, tmp_path)


def test_bad_metadata_falls_back(tmp_path):
    engine, _, c = make_engine(tmp_path, [1., 2., 3.])
    engine.meta.loc['B', 'pm_mass'] = np.nan
    assert engine.choose_order('m', c, [5., 4., 3., 2., 1.], .2).tolist() == [0, 1, 2, 3, 4]
    assert engine.audit['fallback_count'] == 1
