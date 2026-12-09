"""Differential-fragment evidence for a leader-vs-challenger swap at rank 1 (model-free, any adduct / polarity).

For two candidates A (leader) and B (challenger) and the query peaks of one molecule:
  e_X(p) = best fragment-ion weight of X explaining peak p (newstack.chem.Ions: 1-3 bond breaks, +-k H shifts),
  shared explanations cancel, so the evidence is the intensity-weighted difference over peaks:
      D = sum_p I_p^alpha * (e_B(p) - e_A(p))  -  chance correction,
  chance correction = sum_p I_p^alpha * (cov_B(p) - cov_A(p)), where cov_X(p) is the probability that a random m/z
  near p is explained by X's ion set (local ion density times the tolerance window).  A candidate with more possible
  fragments explains more peaks by chance alone; the correction removes that advantage under a uniform-m/z null.
Positive D favours the challenger.
"""
import hashlib

import numpy as np

import chem


def split_of(mid, salt='fragdiff-v1'):
    """Pre-registered split: 'A' (tune) or 'B' (confirm once), fixed by hash of the molecule id."""
    return 'A' if int(hashlib.sha256(f'{salt}|{mid}'.encode()).hexdigest(), 16) % 2 == 0 else 'B'


def query_peaks(rows, top=50):
    """[(mz, rel_int, mode)] merged over a molecule's spectra; mode 0 positive, 1 negative; precursor peaks dropped."""
    out = []
    for r in rows:
        add = str(r['adduct'])
        mode = 1 if add.endswith('-') else 0
        mz = np.asarray(r['ms2_mzs'], float); it = np.asarray(r['ms2_normalized_intensities'], float)
        prec = float(r['precursor_mz'])
        ok = (mz > 50) & (mz < prec - 1.5) & (it > 0)
        mz, it = mz[ok], it[ok]
        if not len(mz):
            continue
        sel = np.argsort(-it)[:top]
        mz, it = mz[sel], it[sel] / it[sel].max()
        out.append((mz, it, mode))
    return out


def _cover(ions, qmz, mode, ppm, floor, win=5.0):
    """Probability a random m/z in [q-win, q+win] falls within tolerance of an ion of this set (capped at 1)."""
    ion, _ = ions.by_mode[mode]
    tol = np.maximum(qmz * ppm / 1e6, floor)
    lo = np.searchsorted(ion, qmz - win); hi = np.searchsorted(ion, qmz + win)
    return np.minimum((hi - lo) * 2 * tol / (2 * win), 1.0)


def evidence(peaks, ions_a, ions_b, alpha=0.5, ppm=10, floor=0.004, chance=True, exclusive=False):
    """Differential evidence D (positive favours B) and the number of peaks explained by exactly one candidate."""
    D, n_diff = 0.0, 0
    for mz, it, mode in peaks:
        ea = ions_a.best_weight(mz, mode, ppm, floor)
        eb = ions_b.best_weight(mz, mode, ppm, floor)
        if exclusive:                               # only peaks that exactly one candidate can explain
            ea, eb = np.where(eb > 0, 0.0, ea), np.where(ea > 0, 0.0, eb)
        w = it ** alpha
        d = eb - ea
        if chance:
            d = d - (_cover(ions_b, mz, mode, ppm, floor) - _cover(ions_a, mz, mode, ppm, floor))
        D += float((w * d).sum())
        n_diff += int(((ea > 0) != (eb > 0)).sum())
    return D, n_diff
