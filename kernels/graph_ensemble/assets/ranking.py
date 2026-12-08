"""Graph-only addition to an immutable v66ag shortlist; no molecule features here."""
import math


GRAPH_WEIGHT = 0.5  # Predeclared, not selected using audit or leaderboard scores.


def fuse_order(scores, weight=GRAPH_WEIGHT):
    """Reciprocal-rank fusion; unsupported candidates retain their exact slots.

    Scores must follow the original candidate order. NaN and +/-inf mean that
    scoring was impossible, not evidence against a molecule. Equal graph scores
    preserve baseline order. This function never adds or removes candidates.
    """
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('graph weight must be finite and positive')
    scores = [float(s) for s in scores]
    valid = [i for i, s in enumerate(scores) if math.isfinite(s)]
    graph = sorted(valid, key=lambda i: (-scores[i], i))
    # Rank equal scores equally, so a constant/failed model is a true no-op.
    ranks = {}
    for rank, i in enumerate(graph):
        ranks[i] = ranks[graph[rank - 1]] if rank and scores[i] == scores[graph[rank - 1]] else rank + 1
    fused = sorted(valid, key=lambda i: (-(1 / (i + 1) + weight / ranks[i]), i))
    order = list(range(len(scores)))
    for slot, candidate in zip(valid, fused):
        order[slot] = candidate
    return order


def paired_metrics(baseline, graph, truths):
    """Same-candidate MRR@25/top-1 changes, with externally canonicalized keys.

    Input mappings share exact query IDs; truth values are sets of equivalent
    candidate keys. This utility does not choose weights or train on labels.
    """
    if not baseline or set(baseline) != set(graph) or set(baseline) != set(truths):
        raise ValueError('nonempty identical query ID sets required')
    rows = []
    for mid, before in baseline.items():
        after = graph[mid]
        if sorted(before) != sorted(after):
            raise ValueError('candidate set changed: ' + str(mid))
        truth = set(truths[mid])
        def rr(items):
            return next((1 / (i + 1) for i, key in enumerate(items[:25]) if key in truth), 0.)
        a, b = rr(before), rr(after)
        rows.append({'molecule_id': mid, 'baseline_rr25': a, 'graph_rr25': b,
                     'rescue': a != 1 and b == 1, 'break': a == 1 and b != 1})
    n = len(rows)
    a = sum(r['baseline_rr25'] for r in rows) / n
    b = sum(r['graph_rr25'] for r in rows) / n
    return {'n': n, 'baseline_mrr25': a, 'graph_mrr25': b, 'delta_mrr25': b - a,
            'top1_rescues': sum(r['rescue'] for r in rows),
            'top1_breaks': sum(r['break'] for r in rows), 'queries': rows}


def rerank_rows(rows, score, expected_ids):
    """score(mid, smiles_list) supplies trained graph scores, not labels.

    Errors propagate: a missing/broken checkpoint must prevent submission.
    Per-candidate unsupported graphs can return a nonfinite score. No broad
    exception handler silently turns a broken graph experiment into baseline.
    """
    ids = [row['molecule_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError('submission IDs do not exactly match expected IDs')
    result, diagnostics = [], {'rows': len(rows), 'changed_lists': 0, 'changed_top1': 0,
                               'finite_scores': 0, 'unscorable_candidates': 0}
    for row in rows:
        candidates = row['smiles'].split(';')
        if not 1 <= len(candidates) <= 25 or not all(candidates) or len(set(candidates)) != len(candidates):
            raise ValueError('invalid top-25 candidate list')
        scores = list(score(row['molecule_id'], candidates))
        if len(scores) != len(candidates):
            raise ValueError('score/candidate alignment mismatch')
        order = fuse_order(scores)
        after = [candidates[i] for i in order]
        diagnostics['changed_lists'] += after != candidates
        diagnostics['changed_top1'] += after[0] != candidates[0]
        finite = sum(math.isfinite(float(s)) for s in scores)
        diagnostics['finite_scores'] += finite
        diagnostics['unscorable_candidates'] += len(scores) - finite
        result.append(dict(row, smiles=';'.join(after)))
    return result, diagnostics


def require_graph_effect(diagnostics):
    if diagnostics['finite_scores'] < 2 or diagnostics['changed_lists'] == 0:
        raise ValueError('no measured graph influence: identical fallback is not submittable')
