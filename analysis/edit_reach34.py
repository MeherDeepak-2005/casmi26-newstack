"""3-4 edit reachability for truths that no library neighbour reaches within 2 rule edits (analysis/edit_reach.json).
Meet in the middle: parent-side k1-step and truth-side k2-step rule neighbourhoods; reach(k1+k2) if they intersect.
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis')); sys.path.insert(0, str(ROOT / 'analysis/proxy'))
RDLogger.DisableLog('rdApp.*')
CAP = 4000
R = None


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else None


def step(front):
    out = set()
    for s in front:
        for e in R.ALL_EDITS:
            try:
                out |= R.apply_edit(s, e)
            except Exception:
                pass
        if len(out) > CAP:
            break
    return {c for c in map(canon, out) if c}


def hood(s, k):
    levels = [{canon(s)}]
    for _ in range(k):
        levels.append(step(levels[-1]) - set().union(*levels))
    return levels


def init():
    global R
    import measure_novelty as mn
    R, _ = mn.load_rules()


def job(a):
    qid, tsmi, parents = a
    T = hood(tsmi, 2)
    t1, t2 = T[1], T[1] | T[2]
    res = {3: False, 4: False}
    for j, ps in enumerate(parents):
        P = hood(ps, 2 if j < 3 else 1)
        p1 = P[1]; p2 = P[1] | (P[2] if len(P) > 2 else set())
        if (p1 & t2) or (len(P) > 2 and P[2] & t1):
            res[3] = True
        if len(P) > 2 and (p2 & t2):
            res[4] = True
        if res[3]:
            res[4] = True
            break
    return dict(qid=qid, reach3=res[3], reach4=res[4], t_hood=len(t2))


def main():
    import score_proxy as S
    er = pd.DataFrame(json.load(open(ROOT / 'analysis/out/edit_reach.json')))
    un = er[er.reach1.isna() & er.reach2.isna()]
    z = np.load(ROOT / 'newstack/out/library.npz', allow_pickle=True)
    keys, smiles = z['keys'], z['smiles']
    bits = np.load(ROOT / 'analysis/out/lib_morgan2.npy')
    U = np.unpackbits(bits, axis=1).astype(np.float32); pop = U.sum(1)
    sys.path.insert(0, str(ROOT / 'analysis'))
    from edit_reach import _bits
    truth = {p: S.load_truth(p) for p in ('np250', 'vis400')}
    jobs = []
    rng = np.random.default_rng(0)
    for panel, g in un.groupby('panel'):
        ids = g.molecule_id.tolist()
        if panel == 'vis400':
            ids = list(rng.choice(ids, min(60, len(ids)), replace=False))
        for qid in ids:
            mid = qid.split('|')[1]; r = truth[panel].loc[mid]
            tv = np.unpackbits(_bits(r.smiles)).astype(np.float32)
            inter = U @ tv; sim = inter / (pop + tv.sum() - inter + 1e-9)
            sim[np.isin(keys, list(r.aliases))] = -1
            o = np.argsort(-sim)[:6]
            jobs.append((qid, r.smiles, [str(smiles[i]) for i in o]))
    print('unreachable-at-2 queries', len(jobs), flush=True)
    with mp.Pool(8, initializer=init) as p:
        res = list(p.imap_unordered(job, jobs))
    df = pd.DataFrame(res); df['panel'] = df.qid.str.split('|').str[0]
    df.to_json(ROOT / 'analysis/out/edit_reach34.json', orient='records')
    tot = er.groupby('panel').size()
    for panel, g in df.groupby('panel'):
        base = (er[er.panel == panel].reach1.notna() | er[er.panel == panel].reach2.notna()).mean()
        frac3, frac4 = g.reach3.mean(), g.reach4.mean()
        un_share = 1 - base
        print(f'{panel}: <=2 reach {base:.3f}; of the {len(g)} sampled unreachable: +3 edits {frac3:.2f}, +4 edits {frac4:.2f}'
              f' -> ceiling <=3 {base + un_share * frac3:.3f}, <=4 {base + un_share * frac4:.3f}; truth hood median {g.t_hood.median():.0f}')


if __name__ == '__main__':
    main()
