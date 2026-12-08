#!/usr/bin/env python3
"""Top-K isomer reranker trained on the masked, non-leaky set from build_trainset.py, then applied to the
base (v66ag) top-5 on both proxy panels with rank-1 protection (swap only on a clear model margin).

  python newstack/train_rerank.py            # CV report + panel eval
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
sys.path.insert(0, str(ROOT / 'analysis/proxy'))
OUT = ROOT / 'newstack/out'

RAW = ['lsid', 'lpmid', 'ndep', 'npbits', 'lotus_n', 'derive_cos', 'derive_n', 'frag', 'frag_pw3', 'tan_cos']


def featurize(df):
    """Per-candidate raw features plus within-query relative versions (gap to the query's best, rank)."""
    X = pd.DataFrame(index=df.index)
    for c in RAW:
        v = df[c].astype(float).fillna(0.0)
        if c in ('lsid', 'lpmid', 'ndep', 'lotus_n', 'derive_n'):
            v = np.log1p(v.clip(lower=0))
        X[c] = v
        g = v.groupby(df.qid)
        X[c + '_gap'] = v - g.transform('max')
        X[c + '_rk'] = g.rank(ascending=False, method='min')
    X['n_cands'] = df.groupby('qid').qid.transform('size')
    return X


def model():
    try:
        import lightgbm as lgb
        return 'lgb', lgb.LGBMRanker(objective='lambdarank', n_estimators=400, learning_rate=0.03, num_leaves=31,
                                     min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                     verbose=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return 'hgb', HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31)


def fit(kind, m, X, y, q):
    if kind == 'lgb':
        order = np.argsort(q.values, kind='stable')
        sizes = pd.Series(q.values[order]).groupby(q.values[order], sort=False).size().values
        m.fit(X.values[order], y.values[order], group=sizes)
        return lambda Z: m.predict(Z.values)
    m.fit(X.values, y.values)
    return lambda Z: m.predict_proba(Z.values)[:, 1]


def mrr(df, score):
    rr = []
    for _, g in df.assign(s=score).groupby('qid'):
        g = g.sort_values('s', ascending=False)
        hit = np.where(g.label.values == 1)[0]
        rr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return float(np.mean(rr))


def ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else ''


def main():
    df = pd.read_parquet(OUT / 'rerank_train.parquet')
    df = df[df.added == 0].reset_index(drop=True)                 # truth must come from the first stage
    df = df[df.groupby('qid').label.transform('max') == 1].reset_index(drop=True)
    print('train', df.shape, 'queries', df.qid.nunique(), dict(df.drop_duplicates('qid').group.value_counts()))
    X, y = featurize(df), df.label
    kind, _ = model()
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(X, y, df.qid):
        _, m = model()
        pred = fit(kind, m, X.iloc[tr], y.iloc[tr], df.qid.iloc[tr])
        oof[te] = pred(X.iloc[te])
    for grp in ('tims', 'np', None):
        sel = (df.group == grp) if grp else np.ones(len(df), bool)
        d = df[sel]
        print(f"  CV {grp or 'all':5s}  popularity {mrr(d, -d.stage_rank.values):.3f}  model {mrr(d, oof[sel]):.3f}")

    _, m = model()
    pred = fit(kind, m, X, y, df.qid)
    if kind == 'lgb':
        m.booster_.save_model(str(OUT / 'rerank_lgb.txt'))
        (OUT / 'rerank_cols.json').write_text(json.dumps(list(X.columns)))
        print('saved', OUT / 'rerank_lgb.txt')
    if '--no-panel' not in sys.argv:
        panel_eval(pred)


def panel_eval(pred, k=5):
    import score_proxy as sp
    P = json.loads((OUT / 'pubchem_pop.json').read_text())
    L = json.loads((OUT / 'lotus.json').read_text())
    for panel in ('np250', 'vis400'):
        truth = sp.load_truth(panel)
        F = json.loads((OUT / f'adj_feats_{panel}_k{k}.json').read_text())
        v66 = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        v_an = sp.analog_hits(ROOT / f'runs/proxy_{panel}/analog_cands.json', truth)
        rows = []
        for mid in truth.index:
            base = [s for s in v66.get(mid, '').split(';') if s][:k]
            for i, s in enumerate(base):
                f = F.get(mid, {}).get(s) or {}
                key = ik14(s)
                p = P.get(key, [0, 0, 0, 0])
                rows.append({'qid': mid, 'smiles': s, 'stage_rank': i, 'lsid': p[0], 'lpmid': p[1], 'ndep': p[2],
                             'npbits': p[3], 'lotus_n': (L.get(key) or {}).get('n', 0),
                             **{c: (f.get(c) or 0.0) for c in ('derive_cos', 'derive_n', 'frag', 'frag_pw3', 'tan_cos')}})
        D = pd.DataFrame(rows)
        D['score'] = pred(featurize(D))
        D['z'] = D.groupby('qid').score.transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
        res = {}
        for tau in (None, 0.0, 1.0, 1.5, 2.0):
            for lam in ((0.0,) if tau is None else (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)):
                per, resc, brk = defaultdict(list), 0, 0
                for mid, tr in truth.iterrows():
                    full = [s for s in v66.get(mid, '').split(';') if s][:25]
                    g = D[D.qid == mid]
                    lst = list(full)
                    if tau is not None and len(g) >= 2:
                        sc = {r.smiles: lam * r.z - r.stage_rank for r in g.itertuples()}
                        new = sorted(sc, key=lambda s: -sc[s])
                        z = dict(zip(g.smiles, g.z))
                        if new[0] != full[0] and z[new[0]] - z[full[0]] < tau:   # rank-1 protection
                            new.remove(full[0]); new.insert(0, full[0])
                        lst = new + full[k:]
                    ok = lambda s: sp.scorer_key(s) in tr.aliases and (tr.cls != 3 or v_an.get(mid, False))
                    r = next((i for i, s in enumerate(lst, 1) if ok(s)), None)
                    r0 = next((i for i, s in enumerate(full, 1) if ok(s)), None)
                    resc += (r == 1 and r0 != 1); brk += (r0 == 1 and r != 1)
                    per[int(tr.cls)].append(1 / r if r else 0.0)
                name = 'base' if tau is None else f'tau{tau}_lam{lam}'
                res[name] = {'all': float(np.mean([x for v in per.values() for x in v])), 'rescue': resc, 'break': brk,
                             **{f'c{c}': float(np.mean(v)) for c, v in sorted(per.items())}}
        b = res['base']['all']
        print(f'\n== {panel}')
        for name, r in sorted(res.items(), key=lambda kv: -kv[1]['all'])[:8]:
            print(f"  {name:16s} all {r['all']:.3f} ({r['all'] - b:+.3f})  +{r['rescue']}/-{r['break']}  " +
                  ' '.join(f"c{c}={r.get(f'c{c}', float('nan')):.3f}" for c in (1, 2, 3)))
        (OUT / f'rerank_panel_{panel}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
