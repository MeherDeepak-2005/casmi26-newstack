#!/usr/bin/env python3
"""Does a plant-family profile of the test set separate the truth from its same-formula isomers?

np250 leave-one-out: profile = LOTUS families/genera of the OTHER np250 truths. Pool per query = every LOTUS or
library structure with the truth's formula (class-2 simulation: structure exists, no spectrum used at all).
Ranks use expected rank under ties. No spectra, no models.
"""
import json, sys, math
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis/proxy')); import score_proxy as sp
L = json.loads((ROOT / 'newstack/out/lotus.json').read_text())
lib = np.load(ROOT / 'newstack/out/library.npz')
by_formula = defaultdict(set)
for k, v in L.items(): by_formula[v['f']].add(k)
for k, f in zip(lib['keys'], lib['formula']): by_formula[str(f)].add(str(k))
truth = sp.load_truth('np250')
tkeys = {mid: [a for a in tr.aliases if a in L] for mid, tr in truth.iterrows()}
print('np250 truths in LOTUS:', sum(bool(v) for v in tkeys.values()), '/', len(truth))

def profile(exclude, level):
    P = Counter()
    for mid, ks in tkeys.items():
        if mid == exclude or not ks: continue
        tax = set().union(*(L[k][level] for k in ks))
        for t in tax: P[t] += 1 / len(tax)
    tot = sum(P.values()); return {t: c / tot for t, c in P.items()}

def exp_rank(scores, is_truth):
    s = scores[is_truth].max(); return 1 + (scores > s).sum() + ((scores == s).sum() - 1) / 2

res = defaultdict(list); sizes = []
_G = Counter()
for v in L.values():
    for t in v['fam']: _G[t] += 1 / len(v['fam'])
_tot = sum(_G.values()); GLOBAL = {t: c / _tot for t, c in _G.items()}
for mid, tr in truth.iterrows():
    pool = sorted(by_formula.get(tr.formula, set()) | set(tr.aliases & set(L)))
    is_t = np.array([k in tr.aliases for k in pool])
    if not is_t.any(): continue
    sizes.append(len(pool))
    Pf, Pg = profile(mid, 'fam'), profile(mid, 'gen')
    Gf = GLOBAL
    pop = np.array([math.log1p(L[k]['n']) if k in L else 0 for k in pool])
    inl = np.array([k in L for k in pool], float)
    def tax(P, level, agg):
        out = []
        for k in pool:
            v = [P.get(t, 0) for t in (L[k][level] if k in L else [])]
            out.append(0 if not v else (sum(v) if agg == 'sum' else max(v) if agg == 'max' else sum(v) / len(v)))
        return np.array(out)
    fs, fm, fa = tax(Pf, 'fam', 'sum'), tax(Pf, 'fam', 'max'), tax(Pf, 'fam', 'mean')
    gs = tax(Pg, 'gen', 'sum')
    gl = tax(Gf, 'fam', 'sum')
    ratio = np.log((fs + 1e-4) / (gl + 1e-4))
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    V = {'random': np.zeros(len(pool)), 'in_lotus': inl, 'popularity': pop, 'fam_sum': fs, 'fam_max': fm,
         'fam_mean': fa, 'genus_sum': gs, 'pop+fam_max': z(pop) + z(fm), 'pop+fam_sum': z(pop) + z(fs),
         'pop+fam_max+gen': z(pop) + z(fm) + z(gs), 'inl+fam_max': inl + fm * 10, 'GLOBAL_fam_sum(control)': gl, 'pop+GLOBAL(control)': z(pop) + z(gl),
         'lift(np/global)': ratio, 'pop+lift': z(pop) + z(ratio), 'pop+0.5lift': z(pop) + 0.5 * z(ratio)}
    for n, v in V.items():
        r = exp_rank(v, is_t); res[n].append(1 / r if r <= 25 else 0); res[n + '@top1'].append(r == 1)
print(f'queries with truth in pool: {len(sizes)}, median pool {np.median(sizes):.0f}')
for n in [k for k in res if not k.endswith('@top1')]:
    print(f'  {n:18s} MRR@25 {np.mean(res[n]):.3f}   top1 {sum(res[n + "@top1"])}')
