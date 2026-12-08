#!/usr/bin/env python3
"""Leak check for the reranker: CV MRR with each feature group removed / alone, plus 'candidate has its own
library spectrum' rate for truth vs decoys (the truth's own spectrum is always hidden, a decoy's is not)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
import train_rerank as tr  # noqa: E402

GROUPS = {'pop': ['lsid', 'lpmid', 'ndep', 'npbits', 'lotus_n'], 'derive': ['derive_cos', 'derive_n'],
          'frag': ['frag', 'frag_pw3'], 'tan': ['tan_cos']}


def cv(df, X):
    kind, _ = tr.model()
    oof = np.zeros(len(df))
    for a, b in GroupKFold(5).split(X, df.label, df.qid):
        _, m = tr.model()
        oof[b] = tr.fit(kind, m, X.iloc[a], df.label.iloc[a], df.qid.iloc[a])(X.iloc[b])
    return {g: tr.mrr(df[df.group == g], oof[(df.group == g).values]) for g in ('tims', 'np')}


df = pd.read_parquet(ROOT / 'newstack/out/rerank_train.parquet')
df = df[(df.added == 0)]
df = df[df.groupby('qid').label.transform('max') == 1].reset_index(drop=True)
X = tr.featurize(df)
print('tan_cos>0.99 (own spectrum as parent) truth vs decoy:',
      df[df.label == 1].tan_cos.gt(0.99).mean().round(3), df[df.label == 0].tan_cos.gt(0.99).mean().round(3))
for c in ('derive_cos', 'tan_cos', 'frag_pw3'):
    print(f'  mean {c}: truth {df[df.label == 1][c].mean():.3f} decoy {df[df.label == 0][c].mean():.3f}')
for g, cols in GROUPS.items():
    keep = [c for c in X.columns if not any(c == k or c.startswith(k + '_') for k in cols)]
    only = [c for c in X.columns if any(c == k or c.startswith(k + '_') for k in cols)] + ['n_cands']
    print(f'without {g:6s}', cv(df, X[keep]), f'| only {g:6s}', cv(df, X[only]), flush=True)
