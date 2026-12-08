#!/usr/bin/env python3
"""Masked-truth 1-edit analog baseline on NP-238 (HYBRID_NOVELTY_PLAN.md section 3a).

For each NP-238 query the truth's identity is hidden from the 268k-structure catalogue, as if the molecule
were novel (class 3). Parents are picked, 1-edit analogs are generated with the 46 v66ag analog rules,
and the existing models (Spec2Mol-R 'old', Graph d5, Graph d7, 0.4/0.3/0.3 z-score ensemble) rank:
  * the analog pool alone;
  * the analog pool merged with the 10 ppm database mass pool (truth removed), which is what a pipeline
    would see when it adds analogs to retrieval.

Two parent selections:
  blind  : catalogue structures whose mass differs from the measured neutral mass by one rule edit
           (10 ppm + 2 mDa), ranked by the Spec2Mol-R score of the query spectrum; top 32. Label-free.
  oracle : the 32 nearest structures to the truth by Morgan Tanimoto (the upper bound behind the 76%
           reachability in analysis/out/novelty_panel.json). Not usable at inference.

  python analysis/masked_edit_baseline.py [--limit 10] [--parents 32]
Output: analysis/out/masked_edit_baseline.json
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
sys.path.insert(0, str(ROOT / 'kernels/nnboost_graph/src'))

import compare_retrieval as cr  # noqa: E402  (shared queries, model loading, identity)
import measure_novelty as mn  # noqa: E402  (embedded v66ag analog rules)
import spec2mol_r_features as g_feat  # noqa: E402
from spec2mol_r_graph import batch_graphs, molecule_graph  # noqa: E402
from spec2mol_r_graph_inference import load_graph_model, load_hybrid_model  # noqa: E402

WEIGHTS = {'old': 0.4, 'depth7': 0.3, 'depth5': 0.3}
FP_SWEEP = (2, 4, 8, 16, 32, 64)          # score = emb + w * fp for graph/hybrid models (w=1 is the trained formula)
FUSION_LAMBDA = (0.25, 0.5, 1.0)          # z(old) + lambda * z(other) for old + hybrid_analog fusions
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DB_PPM = 10


@lru_cache(maxsize=None)
def ident(smi):
    try:
        return cr.identity(smi)
    except Exception:
        return None


def load_models(hybrids=()):
    models = {n: load_graph_model(p) for n, p in (('depth5', cr.GRAPH5 / 'graph_best.pt'),
                                                  ('depth7', cr.GRAPH7 / 'graph_best.pt'))}
    ck = torch.load(cr.OLD / 'spec2mol_r.pt', map_location='cpu', weights_only=True)
    old = cr.old_module('model').SpecMol(**ck['cfg']).eval()
    old.load_state_dict(ck['model'])
    models['old'] = old
    for name, path in hybrids:
        models[name] = load_hybrid_model(path)
    return models


class Featurizer:
    """Molecule-side features for arbitrary SMILES, cached; catalogue rows reuse prepared tensors."""

    def __init__(self, cat):
        self.cat = cat
        self.old_feat = cr.old_module('features')
        self.cache = {}

    def from_smiles(self, smi):
        if smi not in self.cache:
            g, gf, ofp = molecule_graph(smi), g_feat.structure_features(smi), self.old_feat.structure_fp(smi)
            self.cache[smi] = None if g is None or gf is None or ofp is None else (g, gf[0], gf[1], ofp)
        return self.cache[smi]

    def from_index(self, i):
        key = ('cat', i)
        if key not in self.cache:
            smi = self.cat['smiles'][i]
            ofp = self.old_feat.structure_fp(smi)
            self.cache[key] = None if ofp is None else (self.cat['graphs'][i], self.cat['fp'][i],
                                                       self.cat['desc'][i], ofp)
        return self.cache[key]


@torch.inference_mode()
def score_pool(models, query, feats, components=False):
    """Scores per model for a list of feature tuples (same formula as compare_retrieval)."""
    out = {}
    graphs = [f[0] for f in feats]
    gfp = torch.from_numpy(np.stack([np.asarray(f[1]) for f in feats])).float()
    desc = torch.from_numpy(np.stack([np.asarray(f[2]) for f in feats])).float()
    ofp = torch.from_numpy(np.stack([np.asarray(f[3]) for f in feats])).float()
    for name, model in models.items():
        z, logits = cr.encode_spectra(model, [item[2 if name == 'old' else 1] for item in query])
        if name == 'old':
            emb = model.encode_molecules(ofp)
            fp = ofp
        elif name.startswith('hybrid'):
            embs = []
            for s in range(0, len(feats), 256):
                embs.append(model.encode_molecules(batch_graphs(graphs[s:s + 256], 'cpu'), gfp[s:s + 256], desc[s:s + 256]))
            emb, fp = torch.cat(embs), gfp
        else:
            embs = []
            for s in range(0, len(feats), 256):
                embs.append(model.encode_molecules(batch_graphs(graphs[s:s + 256], 'cpu'), desc[s:s + 256]))
            emb, fp = torch.cat(embs), gfp
        emb_term = (emb @ z / 0.1).numpy().astype(np.float64)
        fp_term = (2 * (fp @ logits) / fp.shape[1]).numpy().astype(np.float64)
        out[name] = emb_term + fp_term
        if components:
            out[name + ':emb'], out[name + ':fp'] = emb_term, fp_term
    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else v * 0
    out['ensemble'] = sum(WEIGHTS[n] * z(out[n]) for n in WEIGHTS)
    if components:
        for n in [m for m in models if m != 'old']:
            for w in FP_SWEEP:
                out[f'{n}@fp{w}'] = out[n + ':emb'] + w * out[n + ':fp']
        if 'hybrid_analog' in models:
            for lam in FUSION_LAMBDA:
                out[f'old+ha_fp@{lam}'] = z(out['old']) + lam * z(out['hybrid_analog:fp'])
                out[f'old+ha@{lam}'] = z(out['old']) + lam * z(out['hybrid_analog'])
    return out


def rank_of(scores, ids, truth_id):
    order = np.argsort(-scores, kind='stable')
    for r, j in enumerate(order, 1):
        if ids[j] == truth_id:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--parents', type=int, default=32)
    ap.add_argument('--out', default=str(ROOT / 'analysis/out/masked_edit_baseline.json'))
    ap.add_argument('--components', action='store_true', help='also rank by embedding term and fingerprint term alone')
    ap.add_argument('--hybrid', action='append', default=[], metavar='NAME=PATH',
                    help='extra hybrid checkpoint to score (name must start with "hybrid")')
    a = ap.parse_args()
    torch.set_num_threads(8)
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    rules, rule_hash = mn.load_rules()
    single = {e: rules.EDIT_MASS[e] for e in rules.ALL_EDITS}

    print('queries...', flush=True)
    queries, _, _, _ = cr.shared_queries(ROOT / 'data/train.parquet')
    keys_q = sorted(queries)[: a.limit or None]
    import pyarrow.dataset as pds
    panel = pds.dataset(ROOT / 'data/train.parquet').to_table(
        columns=['normalized_smiles'], filter=pds.field('ingest_lib') == cr.LIBRARY).column(0).to_pylist()
    truth_smiles = {}
    for smi in set(panel):
        truth_smiles.setdefault(ident(smi), smi)
    assert all(k in truth_smiles for k in keys_q), 'truth SMILES missing for some queries'
    print(f'{len(keys_q)} queries ({time.time() - t0:.0f}s); loading catalogue + models', flush=True)
    cat = torch.load(cr.GRAPH5 / 'prepared.pt', map_location='cpu', weights_only=False, mmap=True)
    keys = cat['keys']
    masses = cat['desc'][:, 0].astype(np.float64) * 1000
    order = np.argsort(masses, kind='stable')
    sm = masses[order]
    hybrids = [tuple(h.split('=', 1)) for h in a.hybrid]
    assert all(n.startswith('hybrid') for n, _ in hybrids), 'hybrid names must start with "hybrid"'
    models = load_models(hybrids)
    model_names = ['old', 'depth5', 'depth7', 'ensemble'] + [n for n, _ in hybrids]
    if a.components:
        model_names += [f'{n}:{c}' for n in ['old', 'depth5', 'depth7'] + [n for n, _ in hybrids] for c in ('emb', 'fp')]
        model_names += [f'{n}@fp{w}' for n in ['depth5', 'depth7'] + [n for n, _ in hybrids] for w in FP_SWEEP]
        if any(n == 'hybrid_analog' for n, _ in hybrids):
            model_names += [f'old+ha_fp@{l}' for l in FUSION_LAMBDA] + [f'old+ha@{l}' for l in FUSION_LAMBDA]
    fz = Featurizer(cat)

    # Spec2Mol-R molecule embeddings over the whole catalogue are needed for blind parent ranking;
    # they are computed lazily per mass window and cached.
    old_emb = {}

    def old_scores(query, idx):
        miss = [i for i in idx if i not in old_emb]
        if miss:
            fps = [fz.from_index(i) for i in miss]
            ok = [(i, f) for i, f in zip(miss, fps) if f is not None]
            if ok:
                t = torch.from_numpy(np.stack([np.asarray(f[3]) for _, f in ok])).float()
                with torch.inference_mode():
                    e = models['old'].encode_molecules(t)
                for (i, f), row in zip(ok, e):
                    old_emb[i] = (row, torch.from_numpy(np.asarray(f[3])).float())
            for i in miss:
                old_emb.setdefault(i, None)
        good = [i for i in idx if old_emb[i] is not None]
        if not good:
            return [], np.zeros(0)
        with torch.inference_mode():
            z, logits = cr.encode_spectra(models['old'], [item[2] for item in query])
            E = torch.stack([old_emb[i][0] for i in good])
            F = torch.stack([old_emb[i][1] for i in good])
            s = (E @ z / 0.1 + 2 * (F @ logits) / F.shape[1]).numpy()
        return good, s

    def window(mass, ppm, extra=0.0):
        r = mass * ppm / 1e6 + extra
        return order[np.searchsorted(sm, mass - r, 'left'):np.searchsorted(sm, mass + r, 'right')].tolist()

    oracle_fps = None
    results = []
    for qn, key in enumerate(keys_q, 1):
        query = queries[key]
        m_q = float(np.median([row[0] for row in query]))
        truth_id = key                                    # queries are keyed by canonical identity
        # catalogue members that are the truth (raw key or tautomer alias) are hidden
        def hidden(i):
            return keys[i] == key or ident(cat['smiles'][i]) == truth_id

        # database pool at 10 ppm, truth removed (what retrieval offers for a novel molecule)
        db = [i for i in window(m_q, DB_PPM) if not hidden(i)]

        # ---- blind parents: mass-delta compatible with one edit, ranked by Spec2Mol-R
        cand = set()
        for e, d in single.items():
            cand.update(window(m_q - d, DB_PPM, 0.002))
        cand = [i for i in cand if not hidden(i)]
        good, s = old_scores(query, cand)
        blind = [good[j] for j in np.argsort(-s, kind='stable')[: a.parents]]

        # ---- oracle parents: nearest to the truth by Morgan Tanimoto
        if oracle_fps is None:
            print('  computing Morgan fingerprints of the catalogue for oracle parents...', flush=True)
            oracle_fps = [MORGAN.GetFingerprint(Chem.MolFromSmiles(s) or Chem.MolFromSmiles('C')) for s in cat['smiles']]
        truth_mol = Chem.MolFromSmiles(truth_smiles[key])
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(MORGAN.GetFingerprint(truth_mol), oracle_fps))
        oracle = []
        for i in np.argsort(-sims, kind='stable'):
            if not hidden(int(i)):
                oracle.append(int(i))
            if len(oracle) == a.parents:
                break

        row = {'key': key, 'neutral_mass': m_q, 'db_pool': len(db)}
        for tag, parents in (('blind', blind), ('oracle', oracle)):
            analogs = {}
            for i in parents:
                psmi = cat['smiles'][i]
                pm = masses[i]
                for path in rules.edit_paths(m_q - pm, max(0.002, m_q * DB_PPM / 1e6), max_steps=1):
                    try:
                        prods = rules.generate(psmi, path)
                    except Exception:
                        continue
                    for p in prods:
                        k = ident(p)
                        if k and k not in analogs:
                            analogs[k] = (p, keys[i], path[0])
            generated = truth_id in analogs
            # merged pool: analogs + DB pool, deduplicated by identity
            feats, ids, src = [], [], []
            for k, (p, _, _) in analogs.items():
                f = fz.from_smiles(p)
                if f is not None:
                    feats.append(f); ids.append(k); src.append('analog')
            seen = set(ids)
            for i in db:
                k = keys[i]
                if k in seen:
                    continue
                f = fz.from_index(i)
                if f is not None:
                    feats.append(f); ids.append(k); src.append('db'); seen.add(k)
            res = {'n_parents': len(parents), 'n_analogs': sum(s_ == 'analog' for s_ in src),
                   'truth_generated': generated,
                   'truth_edit': list(analogs[truth_id][1:]) if generated else None}
            if feats:
                sc = score_pool(models, query, feats, a.components)
                an = np.array([s_ == 'analog' for s_ in src])
                ids_a = [x for x, m_ in zip(ids, an) if m_]
                res['rank_analogs'] = {n: rank_of(v[an], ids_a, truth_id) for n, v in sc.items()} if an.any() else {}
                res['rank_merged'] = {n: rank_of(v, ids, truth_id) for n, v in sc.items()}
                # where does the top analog land among DB candidates?
                res['top1_is_analog'] = {n: bool(an[int(np.argmax(v))]) for n, v in sc.items()}
            row[tag] = res
        results.append(row)
        if qn % 10 == 0 or qn == len(keys_q):
            b = sum(r['blind']['truth_generated'] for r in results)
            o = sum(r['oracle']['truth_generated'] for r in results)
            print(f'{qn}/{len(keys_q)}  generated blind {b} oracle {o}  ({time.time() - t0:.0f}s)', flush=True)

    summ = {}
    for tag in ('blind', 'oracle'):
        rs = [r[tag] for r in results]
        gen = [x for x in rs if x['truth_generated']]
        s = {'queries': len(rs), 'truth_generated': len(gen),
             'median_analogs': float(np.median([x['n_analogs'] for x in rs])),
             'models': {}}
        for n in model_names:
            m = {}
            for where in ('rank_analogs', 'rank_merged'):
                rk = [(x.get(where) or {}).get(n) for x in rs]
                rk = [r_ if r_ is not None else math.inf for r_ in rk]
                m[where] = {'top1': sum(r_ == 1 for r_ in rk), 'top5': sum(r_ <= 5 for r_ in rk),
                            'top25': sum(r_ <= 25 for r_ in rk),
                            'mrr25_all': float(np.mean([1 / r_ if r_ <= 25 else 0 for r_ in rk])),
                            'mrr25_if_generated': float(np.mean([1 / r_ if r_ <= 25 else 0 for r_, x in zip(rk, rs)
                                                                  if x['truth_generated']])) if gen else None}
            m['top1_is_analog_rate'] = float(np.mean([(x.get('top1_is_analog') or {}).get(n, False) for x in rs]))
            s['models'][n] = m
        summ[tag] = s
    out = {'hybrids': dict(hybrids), 'rule_sha256': rule_hash, 'parents': a.parents, 'db_ppm': DB_PPM, 'seconds': round(time.time() - t0),
           'summary': summ, 'per_query': results}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
