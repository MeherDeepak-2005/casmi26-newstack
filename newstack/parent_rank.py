#!/usr/bin/env python3
"""Parent ranking: does any truth-blind score put a truth-reaching parent into the top N more often than modified cosine?
Two-fold cross-fit on the pre-registered hash split (sha256('fragdiff-v1|mid') mod 2); np250 metrics reported.
Saves out-of-fold scores to analysis/out/parents_scored.parquet.
"""
import hashlib
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATS = ['cos', 'n_match', 'n_shift', 'expl', 'cos0', 'nl', 'nspec', 'same_mode', 'p1', 'p2', 'delta', 'absdelta',
         'heavy', 'cos_rank', 'cos_gap', 'cons5', 'cons_w']
NS = (1, 4, 8, 16, 32, 64)


def split_of(mid):
    return int(hashlib.sha256(f'fragdiff-v1|{mid}'.encode()).hexdigest(), 16) % 2


def recall(D, col, panel='np250'):
    d = D[D.panel == panel]
    g = d[d.groupby('molecule_id').label.transform('max') > 0]
    r = g.groupby('molecule_id')[col].rank(ascending=False, method='first')
    best = r[g.label == 1].groupby(g.molecule_id[g.label == 1]).min()
    nq_all = d.molecule_id.nunique()
    return {n: round(float((best <= n).sum() / nq_all), 3) for n in NS}


def main():
    D = pd.read_parquet(ROOT / 'analysis/out/parents.parquet')
    D['mid'] = D.molecule_id
    D['fold'] = D.mid.map(split_of)
    D['molecule_id'] = D.panel + '|' + D.molecule_id
    D = D.sort_values(['molecule_id', 'cos'], ascending=[True, False]).reset_index(drop=True)
    print('np250 queries', D[D.panel == 'np250'].molecule_id.nunique(),
          'with reaching parent', round(D[D.panel == 'np250'].groupby('molecule_id').label.max().mean(), 3))
    D['lgb'] = np.nan
    for f in (0, 1):
        tr, te = D[D.fold != f], D[D.fold == f]
        tr = tr[tr.groupby('molecule_id').label.transform('max') > 0]   # queries with a positive only
        # subsample negatives: keep top-300 by cosine plus 300 random per query
        keep = (tr.cos_rank <= 300) | (np.random.default_rng(f).random(len(tr)) < 300 / tr.groupby('molecule_id').i.transform('size'))
        tr = tr[keep | (tr.label == 1)]
        m = lgb.LGBMRanker(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                           lambdarank_truncation_level=64, label_gain=[0, 1])
        m.fit(tr[FEATS], tr.label, group=tr.groupby('molecule_id', sort=False).size().values)
        D.loc[te.index, 'lgb'] = m.predict(te[FEATS])
        if f == 0:
            imp = pd.Series(m.booster_.feature_importance('gain'), FEATS).sort_values(ascending=False)
            print('gain importance (fold0):', ', '.join(f'{k} {v:.0f}' for k, v in imp.head(8).items()))
    D['cos_cons'] = D.cos + 0.5 * D.cons_w
    D['nl_mix'] = D.cos + 0.5 * D.nl
    print(f'{"score":10s}', ' '.join(f'R@{n:<4d}' for n in NS), '(share of ALL np250 queries with a reaching parent in top N)')
    for col in ('cos', 'expl', 'nl', 'nl_mix', 'cons_w', 'cos_cons', 'lgb'):
        r = recall(D, col)
        print(f'{col:10s}', ' '.join(f'{r[n]:<6.3f}' for n in NS))
    for f in (0, 1):
        sub = D[D.fold == f]
        print(f'fold {f}: cos', recall(sub, 'cos')[16], 'lgb', recall(sub, 'lgb')[16], '(R@16)')
    D[['molecule_id', 'panel', 'i', 'cos', 'lgb', 'label']].to_parquet(ROOT / 'analysis/out/parents_scored.parquet')


if __name__ == '__main__':
    sys.exit(main())
