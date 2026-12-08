"""Spectrum featurisation for spec2mol_r. Returns (peaks[MAXP,2] float32 (mz, rel.int), n, meta[12] float32, adduct_id)."""
import ast, json
import numpy as np

MAXP = 96
NMETA = 12
ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
           '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']


def _arr(x):
    if x is None:
        return np.zeros(0, np.float32)
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except Exception:
            try:
                x = ast.literal_eval(x)
            except Exception:
                x = x.replace(',', ' ').split()
    try:
        return np.asarray(x, dtype=np.float64).reshape(-1)
    except Exception:
        return np.zeros(0)


def peaks(mzs, ints, precursor, maxp=MAXP):
    mz, it = _arr(mzs), _arr(ints)
    if len(mz) != len(it):
        return None
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= float(precursor) + 1.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 1:
        return None
    ix = np.argsort(-it, kind='stable')[:maxp]
    ix = ix[np.argsort(mz[ix], kind='stable')]
    mz, it = mz[ix], it[ix] / it[ix].max()
    out = np.zeros((maxp, 2), np.float32)
    out[:len(mz), 0] = mz
    out[:len(mz), 1] = it
    return out, len(mz)


def meta(precursor, adduct, mode, ce, instrument_type=None, n_peaks=0):
    a = _arr(ce)
    a = a[np.isfinite(a)] if len(a) else a
    known = float(len(a) > 0)
    mean, lo, hi = (float(a.mean()), float(a.min()), float(a.max())) if len(a) else (0., 0., 0.)
    m = str(mode).lower()
    pol = 1. if m.startswith('pos') else -1. if m.startswith('neg') else (1. if str(adduct).endswith('+') else -1.)
    inst = str(instrument_type or '').lower()
    is_tims = float('timstof' in inst)
    is_orbi = float('orbitrap' in inst or 'ft' in inst)
    is_qtof = float('qtof' in inst)
    peak_richness = float(min(max(int(n_peaks), 0), MAXP)) / MAXP
    v = np.array([
        float(precursor) / 1000,
        mean / 100,
        lo / 100,
        hi / 100,
        known,
        pol,
        float(len(a) > 1),
        float(precursor) % 1.0,
        is_tims,
        is_orbi,
        is_qtof,
        peak_richness,
    ], np.float32)
    aid = ADDUCTS.index(adduct) + 1 if adduct in ADDUCTS else 0
    return v, aid


def spectrum(mzs, ints, precursor_mz, adduct, ionization_mode, collision_energy_ev, instrument_type=None):
    try:
        p = peaks(mzs, ints, precursor_mz)
        if p is None:
            return None
        v, aid = meta(precursor_mz, adduct, ionization_mode, collision_energy_ev, instrument_type, p[1])
        x = p[0].copy()
        # pack precursor into column-free form: the model needs it for neutral losses -> meta[0]*1000
        return x, p[1], v, aid
    except Exception:
        return None
