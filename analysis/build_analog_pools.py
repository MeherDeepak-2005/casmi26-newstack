#!/usr/bin/env python3
"""Build 1-edit analog hard-negative pools for training (HYBRID_NOVELTY_PLAN.md section 3b).

For a sample of TRAIN-split molecules M (runs/hybrid_prepared split; stop/audit/holdout never touched):
  1. hide M's identity group (stored + scorer keys) from the 268k catalogue;
  2. parents = catalogue structures whose exact mass is one rule edit away from M, ranked by Morgan
     Tanimoto to M (label use is fine at training time; the inference baseline showed label-blind
     parents reach the truth as often: 183 vs 186 of 238);
  3. apply the 46 v66ag analog rules (1 edit) to the top-K parents;
  4. record whether M itself was regenerated, and keep up to --cap analogs (truth and its tautomers
     excluded) as hard negatives.

Output runs/analog_pools/analog_pools.pt:
  pools   {catalogue index of M: list of analog ids}    (negatives only)
  analogs list of dicts {smiles, parent (catalogue index), edit}
  regen   {catalogue index of M: bool}  truth regenerated -> the pool matches the inference situation
  meta    sampling, rule hash, timings, counts
Features (graph / fp / desc) are computed at training-prep time from the SMILES.

  python analysis/build_analog_pools.py --n 80000 --workers 7

Measured: NP-238 regenerated 185/238 with this builder (baseline 183); synthetic-heavy train molecules ~25%.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
sys.path.insert(0, str(ROOT / 'kernels/nnboost_graph/src'))
import measure_novelty as mn  # noqa: E402

PREP = ROOT / 'runs/hybrid_prepared'
STRUCT = ROOT / 'data/folds/casmi26-identity-disjoint-validation-folds/structures.parquet'
OUT = ROOT / 'runs/analog_pools'
TOL = 0.003
BIO_EXCLUDE = {'enveda-180', 'drug_plus'}
G = {}   # read-only state shared with forked workers


def setup(n, seed, parents, cap, cap_nonregen=24):
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    p = torch.load(PREP / 'prepared.pt', map_location='cpu', weights_only=False, mmap=True)
    split = json.loads((PREP / 'split.json').read_text())
    keys, smiles = p['keys'], p['smiles']
    idx_of = {k: i for i, k in enumerate(keys)}
    heldout = set(split['stop']) | set(split['audit']) | set(split['retrieval_holdout'])
    # identity groups: stored key and scorer key -> group
    st = pd.read_parquet(STRUCT, columns=['inchikey14', 'scorer_key', 'identity_group'])
    grp = dict(zip(st.inchikey14, st.identity_group))
    grp.update(dict(zip(st.scorer_key, st.identity_group)))
    group = np.array([grp.get(k, -1 - i) for i, k in enumerate(keys)])
    held_groups = {grp[k] for k in heldout if k in grp}
    parent_ok = np.array([k not in heldout and g not in held_groups for k, g in zip(keys, group)])

    # sample train molecules: bio-library molecules first (test is natural products), then enveda-180
    rng = np.random.default_rng(seed)
    train_idx = np.array([idx_of[k] for k in split['train']])
    bio = np.array([bool(set(p['spectrum_libs'][i]) - BIO_EXCLUDE) for i in train_idx])
    n_bio = min(int(round(0.7 * n)), int(bio.sum()))
    pick = np.concatenate([rng.choice(train_idx[bio], n_bio, replace=False),
                           rng.choice(train_idx[~bio], n - n_bio, replace=False)])
    rng.shuffle(pick)

    masses = p['desc'][:, 0].astype(np.float64) * 1000
    order = np.argsort(masses, kind='stable')
    print(f'loaded {len(keys)} structures, {len(pick)} queries ({n_bio} bio); fingerprints...', flush=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s) or Chem.MolFromSmiles('C')) for s in smiles]
    rules, rule_hash = mn.load_rules()
    G.update(keys=keys, smiles=smiles, group=group, parent_ok=parent_ok, masses=masses, order=order,
             sorted_masses=masses[order], fps=fps, rules=rules, parents=parents, cap=cap, cap_nonregen=cap_nonregen,
             deltas=sorted({round(v, 6) for v in rules.EDIT_MASS.values()}), seed=seed)
    print(f'setup {time.time() - t0:.0f}s', flush=True)
    G['bio_of'] = {int(i): bool(b) for i, b in zip(train_idx, bio)}
    return pick, rule_hash, n_bio


_TAUT = None


def taut_key(smi):
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
        _TAUT.SetMaxTautomers(16); _TAUT.SetMaxTransforms(32); _TAUT.SetRemoveSp3Stereo(True)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]


def one(i):
    g = G
    i = int(i)
    rules, smi_t, m_t = g['rules'], g['smiles'][i], g['masses'][i]
    mol_t = Chem.MolFromSmiles(smi_t)
    if mol_t is None:
        return i, None
    t_keys = {g['keys'][i], taut_key(smi_t)}
    t_formula = CalcMolFormula(mol_t)
    # mass-compatible parents (one edit away), truth group hidden
    cand = set()
    for d in g['deltas']:
        lo = np.searchsorted(g['sorted_masses'], m_t - d - TOL, 'left')
        hi = np.searchsorted(g['sorted_masses'], m_t - d + TOL, 'right')
        cand.update(g['order'][lo:hi].tolist())
    cand = [j for j in cand if g['parent_ok'][j] and g['group'][j] != g['group'][i]]
    if not cand:
        return i, {'regen': False, 'analogs': [], 'n_parents': 0}
    sims = DataStructs.BulkTanimotoSimilarity(g['fps'][i], [g['fps'][j] for j in cand])
    parents = [cand[k] for k in np.argsort(-np.asarray(sims), kind='stable')[:g['parents']]]
    seen, analogs, regen = set(), [], False
    for j in parents:
        for path in rules.edit_paths(m_t - g['masses'][j], TOL, max_steps=1):
            try:
                prods = rules.generate(g['smiles'][j], path)
            except Exception:
                continue
            for s in prods:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                k = Chem.MolToInchiKey(m)[:14]
                if not k or k in seen:
                    continue
                seen.add(k)
                if k in t_keys or (CalcMolFormula(m) == t_formula and taut_key(s) in t_keys):
                    regen = True
                    continue
                analogs.append((Chem.MolToSmiles(m), j, path[0]))
    cap = g['cap'] if regen else g['cap_nonregen']      # regenerated pools match inference; keep more
    if len(analogs) > cap:
        rng = np.random.default_rng(g['seed'] + i)
        analogs = [analogs[k] for k in sorted(rng.choice(len(analogs), cap, replace=False))]
    return i, {'regen': regen, 'analogs': analogs, 'n_parents': len(parents), 'n_generated': len(seen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=80000)
    ap.add_argument('--parents', type=int, default=32)
    ap.add_argument('--cap', type=int, default=64)
    ap.add_argument('--cap-nonregen', type=int, default=24)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--out', default=str(OUT / 'analog_pools.pt'))
    a = ap.parse_args()
    t0 = time.time()
    pick, rule_hash, n_bio = setup(a.n, a.seed, a.parents, a.cap, a.cap_nonregen)
    pools, regen, analogs, stats = {}, {}, [], []
    bio_of = G['bio_of']
    ctx = mp.get_context('fork')
    with ctx.Pool(a.workers) as pool:
        for done, (i, r) in enumerate(pool.imap_unordered(one, pick, chunksize=16), 1):
            if r is None:
                continue
            ids = []
            for s, parent, edit in r['analogs']:
                ids.append(len(analogs))
                analogs.append({'smiles': s, 'parent': int(parent), 'edit': edit})
            pools[i], regen[i] = ids, r['regen']
            stats.append((r['regen'], len(ids), r.get('n_generated', 0), r['n_parents'], bool(bio_of.get(i))))
            if done % 2000 == 0 or done == len(pick):
                s = np.array(stats, dtype=float)
                print(f'{done}/{len(pick)}  regen {s[:, 0].mean():.3f}  median kept {np.median(s[:, 1]):.0f}  '
                      f'median generated {np.median(s[:, 2]):.0f}  ({time.time() - t0:.0f}s)', flush=True)
    s = np.array(stats, dtype=float)
    meta_bio = {'regen_rate_bio': float(s[s[:, 4] == 1, 0].mean()), 'regen_rate_enveda': float(s[s[:, 4] == 0, 0].mean()),
                'n_regen': int(s[:, 0].sum())}
    meta = {**meta_bio, 'n_queries': len(pools), 'n_bio_sampled': n_bio, 'parents': a.parents, 'cap': a.cap, 'cap_nonregen': a.cap_nonregen, 'tol_da': TOL,
            'seed': a.seed, 'rule_sha256': rule_hash, 'regen_rate': float(s[:, 0].mean()),
            'median_kept': float(np.median(s[:, 1])), 'empty_pools': int((s[:, 1] == 0).sum()),
            'n_analogs': len(analogs), 'seconds': round(time.time() - t0),
            'split': str(PREP / 'split.json'), 'heldout_excluded': ['stop', 'audit', 'retrieval_holdout']}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'pools': pools, 'regen': regen, 'analogs': analogs, 'meta': meta, 'keys': list(G['keys'])}, a.out)
    Path(a.out).with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
