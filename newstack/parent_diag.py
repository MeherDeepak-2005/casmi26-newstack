#!/usr/bin/env python3
"""Parent-retrieval dataset: for each masked panel query, every library parent within two rule-edit masses, with
spectrum-side features and a label (1 if two rule edits of this parent regenerate the hidden truth).

Labels are computed only for parents with Tanimoto >= 0.35 to the truth (others are labelled 0 without generating;
two rule edits rarely move a molecule below that). Features never look at the truth.

  python newstack/parent_diag.py [--limit N]  -> analysis/out/parents.parquet
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis/proxy')); sys.path.insert(0, str(ROOT / 'analysis'))
import site_eval as se  # noqa: E402
from chem import prep_peaks  # noqa: E402
import gen_bench as GB  # noqa: E402

FP = None
POP = None
TOL_DA = 0.01


def match(qmz, qit, pmz, pit, shift):
    """Greedy one-to-one modified cosine; returns (score, n_matched, n_shifted_matched, intensity share explained)."""
    if not len(qmz) or not len(pmz):
        return 0.0, 0, 0, 0.0
    a = np.sqrt(qit); b = np.sqrt(pit)
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    d0 = np.abs(qmz[:, None] - pmz[None, :]) < TOL_DA
    d1 = np.abs(qmz[:, None] - (pmz[None, :] + shift)) < TOL_DA
    qi, pj = np.nonzero(d0 | d1)
    if not len(qi):
        return 0.0, 0, 0, 0.0
    sc = a[qi] * b[pj]
    uq, up, tot, ns, expl = set(), set(), 0.0, 0, 0.0
    for t in np.argsort(-sc):
        i, j = qi[t], pj[t]
        if i in uq or j in up:
            continue
        uq.add(i); up.add(j); tot += sc[t]; expl += qit[i]
        ns += int(not d0[i, j])
    return float(tot), len(uq), ns, float(expl / qit.sum())


def init(hide):
    global FP, POP
    se.load_globals(); se.LIB_HIDE = hide
    FP = np.load(ROOT / 'analysis/out/lib_morgan2.npy')
    POP = np.unpackbits(FP, axis=1).sum(1)


def tani_rows(rows, vec):
    U = np.unpackbits(FP[rows], axis=1).astype(np.float32)
    inter = U @ vec
    return inter / (POP[rows] + vec.sum() - inter + 1e-9)


def job(args):
    from edit_reach import _bits
    mid, tsmi, aliases, cls, query, panel = args
    L, R = se.LIB, se.RULES
    alias = set(aliases) | {se.ident(tsmi)}
    m_q = float(np.median([q[0] for q in query]))
    qspecs = [(mode, *prep_peaks(mz, it, m_q)) for _, mode, mz, it in query]
    tol = max(0.002, m_q * se.PPM / 1e6)
    cand = {}
    for d in R.all_deltas(2):
        for i in se.window(m_q - d, tol):
            if str(L['keys'][i]) not in se.LIB_HIDE:
                cand[int(i)] = m_q - float(L['mass'][i])
    if not cand:
        return None
    idx = np.fromiter(cand, int)
    rows = []
    for i in idx:
        shift = cand[i]
        best = (0.0, 0, 0, 0.0); best0 = 0.0; bestnl = 0.0; nspec = 0; same_mode = 0
        for s in L['by_key'].get(i, ()):
            pmz, pit, pmode = se.lib_spec(s)
            pmz, pit = prep_peaks(pmz, pit, float(L['mass'][i]))[:2]
            nspec += 1
            for qmode, qmz, qit in qspecs:
                if qmode != pmode:
                    continue
                same_mode = 1
                r = match(qmz, qit, pmz, pit, shift)
                if r[0] > best[0]:
                    best = r
                best0 = max(best0, match(qmz, qit, pmz, pit, 0.0)[0])
                # neutral-loss cosine: losses from each precursor
                ql, pl = m_q - qmz, float(L['mass'][i]) - pmz
                bestnl = max(bestnl, match(np.sort(ql), qit[np.argsort(ql)], np.sort(pl), pit[np.argsort(pl)], 0.0)[0])
        p1 = len(R.edit_paths(shift, tol, max_steps=1))
        p2 = len(R.edit_paths(shift, tol, max_steps=2)) - p1
        rows.append(dict(i=int(i), cos=best[0], n_match=best[1], n_shift=best[2], expl=best[3], cos0=best0, nl=bestnl,
                         nspec=nspec, same_mode=same_mode, p1=p1, p2=p2, delta=shift, absdelta=abs(shift),
                         heavy=L['smiles'][i].count('C') + L['smiles'][i].count('c')))
    df = pd.DataFrame(rows)
    df['cos_rank'] = df.cos.rank(ascending=False, method='first')
    df['cos_gap'] = df.cos - df.cos.max()
    # consensus: mean Tanimoto to the top-5 parents by cosine (spectrum-chosen, truth-blind)
    top5 = df.nlargest(5, 'cos').i.values
    T5 = np.unpackbits(FP[top5], axis=1).astype(np.float32)
    U = np.unpackbits(FP[df.i.values], axis=1).astype(np.float32)
    inter = U @ T5.T
    tan = inter / (POP[df.i.values][:, None] + POP[top5][None, :] - inter + 1e-9)
    df['cons5'] = np.where(df.i.values[:, None] == top5[None, :], np.nan, tan).mean(1) if len(top5) > 1 else 0.0
    df['cons5'] = df.cons5.fillna(0)
    df['cons_w'] = (tan * df.set_index('i').loc[top5].cos.values[None, :]).max(1)
    # labels
    tv = np.unpackbits(_bits(tsmi)).astype(np.float32)
    df['tan_truth'] = tani_rows(df.i.values, tv)
    df['label'] = 0
    for r in df[df.tan_truth >= 0.35].itertuples():
        psmi = str(L['smiles'][r.i])
        hit = False
        for path in R.edit_paths(r.delta, tol, max_steps=2):
            try:
                prods = R.generate(psmi, path)
            except Exception:
                continue
            if any(se.ident(p) in alias for p in prods):
                hit = True; break
        df.loc[df.i == r.i, 'label'] = int(hit)
    df['molecule_id'] = mid; df['panel'] = panel; df['cls'] = cls
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--panels', default='np250,vis400')
    a = ap.parse_args()
    hide = GB.panel_hide()
    jobs = []
    for p in a.panels.split(','):
        qs = GB.load_queries(p)
        if a.limit:
            qs = qs[:a.limit]
        jobs += [q + (p,) for q in qs]
    print(len(jobs), 'queries', flush=True)
    t0, out = time.time(), []
    with mp.Pool(8, initializer=init, initargs=(hide,)) as pool:
        for k, df in enumerate(pool.imap_unordered(job, jobs)):
            if df is not None:
                out.append(df)
            if k % 50 == 0:
                print(k, f'{time.time() - t0:.0f}s', flush=True)
    D = pd.concat(out, ignore_index=True)
    D.to_parquet(ROOT / 'analysis/out/parents.parquet')
    q = D.groupby('molecule_id')
    print('rows', len(D), 'median cands/query', q.size().median(), 'queries with a reaching parent', (q.label.max() > 0).mean())


if __name__ == '__main__':
    main()
