#!/usr/bin/env python3
"""Model-free novel-structure completion, measured on masked NP queries (class-3 simulation).

For each enveda-np-examples query the truth (by tautomer-canonical identity) is hidden from the library.
  1. Parents: library structures one rule-edit away in mass, ranked by MODIFIED COSINE between the query
     spectra and the parent's library spectra (molecular networking; no neural model).
  2. Candidates: 1-edit analogs of the top parents (v66ag's 46 biotransformation rules).
  3. Edit-site scoring (ModiFinder-style): each candidate's combinatorial bond-break fragments must explain
     the query peaks; query peaks that the parent spectrum shows SHIFTED by the precursor delta (fragment
     carries the edit) or UNSHIFTED (fragment lacks it) get extra weight, which is what separates
     positional isomers of the same edit.
Reports MRR@25 among analogs for several score variants. Reference: Spec2Mol-R on blind 1-edit pools 0.259.

  python newstack/site_eval.py [--limit 20] [--workers 8]
"""
import argparse
import os
import json
import math
import sys
import time
from collections import defaultdict
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pyarrow.dataset as pds
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
sys.path.insert(0, str(ROOT / 'newstack'))
RDLogger.DisableLog('rdApp.*')

from chem import ION_OFFSETS, identity, fragment_ions, mod_cos, prep_peaks  # noqa: E402
if os.environ.get('NS_FRAGML'):                 # learned fragmentation weights replace the hand-set ones
    from chem import learned_ions as fragment_ions  # noqa: E402,F811

LIB = None
RULES = None
N_PARENTS = 32
PPM = 10


LIB_HIDE = set()                             # extra library-only hides (e.g. every panel identity)


def load_globals():
    global LIB, RULES
    z = np.load(os.environ.get('NS_LIB', ROOT / 'newstack/out/library.npz'), allow_pickle=False)
    LIB = {k: z[k] for k in z.files}
    LIB['order'] = np.argsort(LIB['mass'], kind='stable')
    LIB['smass'] = LIB['mass'][LIB['order']]
    by_key = defaultdict(list)
    for s, k in enumerate(LIB['s_key']):
        by_key[int(k)].append(s)
    LIB['by_key'] = by_key
    rf = os.environ.get('NS_RULES_FILE')
    if rf:                                   # Kaggle: analog_gen.py written next to this file
        import importlib.util
        spec = importlib.util.spec_from_file_location('casmi_analog_gen', rf)
        RULES = importlib.util.module_from_spec(spec); sys.modules['casmi_analog_gen'] = RULES
        spec.loader.exec_module(RULES)
    else:
        import measure_novelty as mn         # v66ag biotransformation rules (chemistry, not a model)
        RULES, _ = mn.load_rules()


def window(mass, tol):
    o, sm = LIB['order'], LIB['smass']
    return o[np.searchsorted(sm, mass - tol, 'left'):np.searchsorted(sm, mass + tol, 'right')]


def lib_spec(s):
    a, b = LIB['s_off'][s], LIB['s_off'][s + 1]
    return LIB['mz'][a:b].astype(np.float64), LIB['it'][a:b].astype(np.float64), int(LIB['s_mode'][s])


@lru_cache(maxsize=200000)
def ident(smi):
    return identity(smi)


def run_query(args):
    key, formula, query = args[:3]      # query: list of (neutral_mass, mode, mz, it)
    hide_keys = set(args[3]) if len(args) > 3 else set()
    extra = args[4] if len(args) > 4 else []   # pseudo-label parents: dicts {smi, mass, specs: [(mode, mz, it)]}
    cands = args[5] if len(args) > 5 else []   # external candidate SMILES to score (e.g. a base list's top-k)
    t0 = time.time()
    m_q = float(np.median([q[0] for q in query]))
    qspecs = [(mode, *prep_peaks(mz, it, m_q)) for _, mode, mz, it in query]
    tol = max(0.002, m_q * PPM / 1e6)

    def p_smi(i):
        return extra[-i - 1]['smi'] if i < 0 else str(LIB['smiles'][i])

    def p_mass(i):
        return extra[-i - 1]['mass'] if i < 0 else float(LIB['mass'][i])

    def p_specs(i):
        if i < 0:
            return [(mz, it, mode) for mode, mz, it in extra[-i - 1]['specs']]
        return [lib_spec(s) for s in LIB['by_key'].get(i, ())]

    def hidden(i):
        if i < 0:
            return extra[-i - 1].get('key') in hide_keys or extra[-i - 1].get('key') == key
        return str(LIB['keys'][i]) in hide_keys or str(LIB['keys'][i]) in LIB_HIDE or (LIB['formula'][i] == formula and ident(str(LIB['smiles'][i])) == key)

    # ---- 1. parents by modified cosine
    deltas = {e: RULES.EDIT_MASS[e] for e in RULES.ALL_EDITS}
    cand = {}
    for e, d in deltas.items():
        for i in window(m_q - d, tol):
            cand[int(i)] = m_q - float(LIB['mass'][i])
        for j, x in enumerate(extra):
            if abs(m_q - d - x['mass']) <= tol:
                cand[-j - 1] = m_q - x['mass']
    pscore = {}
    for i, shift in cand.items():
        best = 0.0
        for pmz, pit, pmode in p_specs(i):
            pmz, pit = prep_peaks(pmz, pit, p_mass(i))[:2]
            for qmode, qmz, qit in qspecs:
                if qmode == pmode:
                    best = max(best, mod_cos(qmz, qit, pmz, pit, shift))
        pscore[i] = best
    ranked = sorted((i for i in pscore if not hidden(i)), key=lambda i: -pscore[i])[:N_PARENTS]

    # ---- 2. candidates
    analogs = {}                         # identity -> dict
    for i in ranked:
        psmi = p_smi(i)
        for path in RULES.edit_paths(m_q - p_mass(i), tol, max_steps=1):
            try:
                prods = RULES.generate(psmi, path)
            except Exception:
                continue
            for p in prods:
                k = ident(p)
                if not k:
                    continue
                a = analogs.setdefault(k, {'smi': p, 'parents': []})
                a['parents'].append(i)
    # parent spectra peaks for shift-consistency weights (per mode)
    def parent_weights(i, qmode, qmz):
        shift = m_q - p_mass(i)
        sh = np.zeros(len(qmz), bool); un = np.zeros(len(qmz), bool)
        for pmz, _, pmode in p_specs(i):
            if pmode != qmode or not len(pmz):
                continue
            d0 = np.abs(qmz[:, None] - pmz[None, :]).min(1)
            d1 = np.abs(qmz[:, None] - (pmz[None, :] + shift)).min(1)
            un |= d0 < 0.01
            sh |= (d1 < 0.01) & (d0 >= 0.01)
        return sh, un

    pw_cache = {}

    def frag_pw_for(smi, parents):
        ions = fragment_ions(smi)
        if ions is None:
            return None
        num = den = 0.0
        for qi, (qmode, qmz, qit) in enumerate(qspecs):
            w = ions.best_weight(qmz, qmode); amp = np.sqrt(qit); den += amp.sum()
            best = float((amp * w).sum()) if not parents else 0.0
            for i in parents:
                if (i, qi) not in pw_cache:
                    pw_cache[(i, qi)] = parent_weights(i, qmode, qmz)
                sh, un = pw_cache[(i, qi)]
                best = max(best, float((amp * w * (1 + 3 * sh + 1 * un)).sum()))
            num += best
        return num / max(den, 1e-9)

    cand_feats = {}
    if cands:
        from rdkit import DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        pf = []
        for i in ranked[:10]:
            m = Chem.MolFromSmiles(p_smi(i))
            if m is not None:
                pf.append((pscore[i], gen.GetFingerprint(m)))
        for smi in cands:
            k = ident(smi)
            a = analogs.get(k)
            m = Chem.MolFromSmiles(smi)
            tan = 0.0
            if m is not None and pf:
                fp = gen.GetFingerprint(m)
                tan = max(c * DataStructs.TanimotoSimilarity(fp, f) for c, f in pf)
            cand_feats[smi] = {
                'derive_cos': max((pscore[i] for i in a['parents']), default=0.0) if a else 0.0,
                'derive_n': len(set(a['parents'])) if a else 0,
                'frag': frag_pw_for(smi, []),
                'frag_pw3': frag_pw_for(smi, ranked[:3]),
                'tan_cos': tan}

    if not analogs:
        return {'key': key, 'n_parents': len(ranked), 'n_analogs': 0, 'generated': False, 'ranks': {}, 'top': [], 'cand_feats': cand_feats}

    keys, feats = [], defaultdict(list)
    for k, a in analogs.items():
        ions = fragment_ions(a['smi'])
        if ions is None:
            continue
        f_plain = f_pw = f_sh = 0.0
        denom = 0.0
        f_miss = 0.0
        for qi, (qmode, qmz, qit) in enumerate(qspecs):
            w = ions.best_weight(qmz, qmode)          # per query peak, 0 if unexplained
            amp = np.sqrt(qit)
            denom += amp.sum()
            f_plain += float((amp * w).sum())
            if hasattr(ions, 'missing'):
                f_miss += ions.missing(qmz, qmode, hi=m_q + 1.5)
            best_pw = best_sh = 0.0
            for i in a['parents']:
                if (i, qi) not in pw_cache:
                    pw_cache[(i, qi)] = parent_weights(i, qmode, qmz)
                sh, un = pw_cache[(i, qi)]
                best_pw = max(best_pw, float((amp * w * (1 + 3 * sh + 1 * un)).sum()))
                best_sh = max(best_sh, float((amp * w * sh).sum()))
            f_pw += best_pw; f_sh += best_sh
        keys.append(k)
        feats['frag'].append(f_plain / max(denom, 1e-9))
        feats['miss'].append(f_miss / max(len(qspecs), 1))
        feats['frag_pw'].append(f_pw / max(denom, 1e-9))
        feats['frag_shift'].append(f_sh / max(denom, 1e-9))
        feats['parent_cos'].append(max(pscore[i] for i in a['parents']))
        feats['n_parents'].append(len(set(a['parents'])))
        feats['pseudo'].append(float(any(i < 0 for i in a['parents'])))
    if not keys:
        return {'key': key, 'n_parents': len(ranked), 'n_analogs': 0, 'generated': False, 'ranks': {}, 'top': [],
                'cand_feats': cand_feats}
    F = {n: np.asarray(v, float) for n, v in feats.items()}

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)
    variants = {
        'frag': F['frag'], 'frag_pw': F['frag_pw'], 'frag_shift': F['frag_shift'],
        'parent_cos': F['parent_cos'] + 1e-6 * F['frag'],
        'pw+cos': z(F['frag_pw']) + z(F['parent_cos']),
        'pw+0.5cos': z(F['frag_pw']) + 0.5 * z(F['parent_cos']),
        'pw+cos+np': z(F['frag_pw']) + z(F['parent_cos']) + 0.3 * z(np.log1p(F['n_parents'])),
        'frag-miss': z(F['frag']) - 0.5 * z(F['miss']),
        'pw-miss': z(F['frag_pw']) - 0.5 * z(F['miss']),
        'pw+cos+np-miss': z(F['frag_pw']) + z(F['parent_cos']) + 0.3 * z(np.log1p(F['n_parents'])) - 0.5 * z(F['miss']),
    }
    ranks = {}
    generated = key in keys
    for n, v in variants.items():
        if generated:
            order = np.argsort(-v, kind='stable')
            ranks[n] = int(np.where(np.asarray(keys)[order] == key)[0][0]) + 1
    out = {'key': key, 'n_parents': len(ranked), 'n_analogs': len(keys), 'generated': generated, 'ranks': ranks,
           'seconds': round(time.time() - t0, 1), 'cand_feats': cand_feats}
    best = variants['pw+cos+np']
    order = np.argsort(-best, kind='stable')[:30]
    smis = {k: a['smi'] for k, a in analogs.items()}
    out['top'] = [(keys[j], smis[keys[j]], float(best[j]), float(F['parent_cos'][j]), float(F['frag_pw'][j]),
                   int(F['n_parents'][j]), int(F['pseudo'][j])) for j in order]
    if generated:
        out['truth_feats'] = {n: float(F[n][keys.index(key)]) for n in F}
    return out


def load_queries(restrict):
    t = pds.dataset(ROOT / 'data/train.parquet').to_table(
        columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'instrument_type', 'precursor_mz', 'adduct',
                 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities'],
        filter=pds.field('ingest_lib') == 'enveda-np-examples').to_pylist()
    q = defaultdict(list); form = {}
    for r in t:
        if 'tims' not in (r['instrument_type'] or '').lower() or r['adduct'] not in ION_OFFSETS:
            continue
        k = ident(r['normalized_smiles'])
        if restrict and k not in restrict:
            continue
        form[k] = r['molecular_formula']
        mode = 0 if r['ionization_mode'].lower().startswith('pos') else 1
        q[k].append((r['precursor_mz'] - ION_OFFSETS[r['adduct']], mode,
                     np.asarray(r['ms2_mzs'], float), np.asarray(r['ms2_normalized_intensities'], float)))
    return [(k, form[k], q[k]) for k in sorted(q)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=str(ROOT / 'newstack/out/site_eval.json'))
    a = ap.parse_args()
    t0 = time.time()
    base = json.loads((ROOT / 'analysis/out/masked_edit_baseline.json').read_text())
    restrict = {r['key'] for r in base['per_query']}
    qs = load_queries(restrict)[: a.limit or None]
    print(f'{len(qs)} queries ({time.time() - t0:.0f}s)', flush=True)
    load_globals()
    res = []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(run_query, qs), 1):
            res.append(r)
            if n % 10 == 0 or n == len(qs):
                g = sum(x['generated'] for x in res)
                mrr = np.mean([1 / x['ranks']['pw+cos'] if x['generated'] and x['ranks']['pw+cos'] <= 25 else 0 for x in res])
                print(f'{n}/{len(qs)} generated {g}  pw+cos MRR {mrr:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    names = sorted({n for x in res for n in x['ranks']})
    summ = {'queries': len(res), 'generated': sum(x['generated'] for x in res),
            'median_analogs': float(np.median([x['n_analogs'] for x in res]))}
    for n in names:
        rk = [x['ranks'].get(n, math.inf) for x in res]
        summ[n] = {'mrr25': float(np.mean([1 / r if r <= 25 else 0 for r in rk])),
                   'top1': sum(r == 1 for r in rk), 'top5': sum(r <= 5 for r in rk), 'top25': sum(r <= 25 for r in rk)}
    Path(a.out).write_text(json.dumps({'summary': summ, 'per_query': res}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
