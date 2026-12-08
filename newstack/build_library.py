#!/usr/bin/env python3
"""Compact spectral library built from scratch out of data/train.parquet (no trained models).

One entry per inchikey14: SMILES, formula, monoisotopic neutral mass, and up to K spectra per ion mode
(timsTOF first), each reduced to its top-P peaks. Output: newstack/out/library.npz

Training data excludes NIST by construction (train.parquet is the competition's own release).
"""
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('NS_OUT', ROOT / 'newstack/out'))
TRAIN = Path(os.environ.get('NS_TRAIN', ROOT / 'data/train.parquet'))
K_PER_MODE = 3
TOP_PEAKS = 40

MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    if not f:
        return np.nan
    m = 0.0
    for el, n in FORMULA_RE.findall(f.split('+')[0].split('-')[0]):
        if el not in MONO:
            return np.nan
        m += MONO[el] * (int(n) if n else 1)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = {}                                   # key -> (smiles, formula)
    specs = defaultdict(list)                   # (key, mode) -> list of (priority, ce, mzs, ints)
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'ionization_mode', 'instrument_type',
            'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'ingest_lib']
    f = pq.ParquetFile(TRAIN)
    n = 0
    for batch in f.iter_batches(columns=cols, batch_size=50000):
        d = batch.to_pydict()
        for key, smi, form, mode, inst, mz, it, ce, lib in zip(*(d[c] for c in cols)):
            n += 1
            if not key or not smi or not mz:
                continue
            meta.setdefault(key, (smi, form))
            m = 0 if (mode or '').lower().startswith('pos') else 1
            lst = specs[(key, m)]
            pri = 0 if 'tims' in (inst or '').lower() else 1
            if len(lst) >= K_PER_MODE and pri >= max(x[0] for x in lst):
                continue
            mz = np.asarray(mz, np.float32); it = np.asarray(it, np.float32)
            if len(mz) > TOP_PEAKS:
                sel = np.argsort(-it)[:TOP_PEAKS]
                sel.sort()
                mz, it = mz[sel], it[sel]
            item = (pri, float(np.mean(ce)) if ce else -1.0, mz, it)
            if len(lst) < K_PER_MODE:
                lst.append(item)
            else:
                worst = max(range(len(lst)), key=lambda j: lst[j][0])
                lst[worst] = item
        print(f'{n:,} rows, {len(meta):,} keys ({time.time() - t0:.0f}s)', flush=True)

    keys = sorted(meta)
    kid = {k: i for i, k in enumerate(keys)}
    mass = np.array([formula_mass(meta[k][1]) for k in keys])
    s_key, s_mode, s_ce, s_off, mzs, ints = [], [], [], [0], [], []
    for (k, m), lst in specs.items():
        for pri, ce, mz, it in lst:
            s_key.append(kid[k]); s_mode.append(m); s_ce.append(ce)
            mzs.append(mz); ints.append(it); s_off.append(s_off[-1] + len(mz))
    np.savez(OUT / 'library.npz', keys=np.array(keys), smiles=np.array([meta[k][0] for k in keys]),
             formula=np.array([meta[k][1] or '' for k in keys]), mass=mass,
             s_key=np.array(s_key, np.int32), s_mode=np.array(s_mode, np.int8), s_ce=np.array(s_ce, np.float32),
             s_off=np.array(s_off, np.int64), mz=np.concatenate(mzs), it=np.concatenate(ints))
    print(f'saved {len(keys):,} structures, {len(s_key):,} spectra, nan mass {np.isnan(mass).sum()} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    sys.exit(main())
