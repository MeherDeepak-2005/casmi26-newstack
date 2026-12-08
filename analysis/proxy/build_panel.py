#!/usr/bin/env python3
"""Build the masked proxy-LB panels (see EXPERIMENTS.md section 2).

Panels
  vis400 : the 400 visible test molecules (all enveda-180, timsTOF), labels recovered by exact
           spectrum-key match against train.parquet.
  np250  : the enveda-np-examples molecules, spectra taken from train.parquet.

Every molecule gets a simulated novelty class from a fixed hash of its identity group:
  class 3 (~30%) structure absent: all spectra of the identity group masked; the truth is removed
                 from the final ranked list afterwards unless an analog/de novo channel produced it.
  class 1 (~25%) library match exists: only same-instrument (enveda-*) spectra of the group are
                 masked; spectra from other public libraries stay. Only molecules that have such
                 spectra are eligible; others fall back to class 2.
  class 2 (rest) known structure, no spectra: all spectra of the identity group masked.

Outputs (analysis/proxy/out/<panel>/):
  test.parquet            competition test schema, ids prefixed so the pipeline runs in rerun mode
  sample_submission.csv   matching ids
  truth.parquet           molecule_id, inchikey14, identity_group, smiles, formula, cls, eligible_c1
  mask_ik14.parquet       every inchikey14 alias to mask and how (scope = 'all' or 'enveda')
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'data/train.parquet'
TEST = ROOT / 'data/test.parquet'
STRUCT = ROOT / 'data/folds/casmi26-identity-disjoint-validation-folds/structures.parquet'
ENVEDA = {'enveda-180', 'enveda-np-examples'}
P3, P1 = 0.30, 0.25
TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity',
             'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig',
             'collision_energy_ev', 'collision_energy_orig_units']


def u01(key, salt='casmi26-proxy-v1'):
    return int(hashlib.sha256(f'{salt}|{key}'.encode()).hexdigest()[:12], 16) / 16 ** 12


def spectrum_key(d, npeaks):
    return (d.precursor_mz.round(4).astype(str) + '|' + d.base_peak_intensity.round(1).astype(str) + '|'
            + npeaks.astype(str) + '|' + d.adduct.astype(str))


def load_train(cols):
    return pq.read_table(TRAIN, columns=cols).to_pandas()


def vis400():
    te = pd.read_parquet(TEST)
    tr = load_train(['inchikey14', 'ingest_lib', 'instrument_type', 'precursor_mz', 'base_peak_intensity',
                     'num_peaks', 'adduct'])
    tr = tr[tr.instrument_type.isin(te.instrument_type.unique())]
    tr['k'] = spectrum_key(tr, tr.num_peaks)
    te['k'] = spectrum_key(te, te.ms2_mzs.map(len))
    m = te.merge(tr[['k', 'inchikey14', 'ingest_lib']].drop_duplicates('k'), on='k', how='left', validate='m:1')
    assert m.inchikey14.notna().all(), 'unlabelled visible spectra'
    lab = m.groupby('molecule_id').inchikey14.agg(lambda s: s.unique().tolist())
    assert (lab.map(len) == 1).all(), 'molecule with several labels'
    test = te[TEST_COLS].copy()
    truth = lab.map(lambda x: x[0]).rename('inchikey14').reset_index()
    return test, truth


def np250():
    cols = ['inchikey14', 'ingest_lib'] + [c for c in TEST_COLS if c not in ('molecule_id', 'spectrum_id')]
    tr = load_train(cols)
    tr = tr[tr.ingest_lib == 'enveda-np-examples'].reset_index(drop=True)
    keys = sorted(tr.inchikey14.unique())
    mid = {k: f'm_n{i:05d}' for i, k in enumerate(keys)}
    tr['molecule_id'] = tr.inchikey14.map(mid)
    tr['spectrum_id'] = [f's_n{i:07d}' for i in range(len(tr))]
    test = tr[TEST_COLS].copy()
    truth = pd.DataFrame({'molecule_id': [mid[k] for k in keys], 'inchikey14': keys})
    return test, truth


def build(panel, out):
    test, truth = vis400() if panel == 'vis400' else np250()
    st = pd.read_parquet(STRUCT)
    # identity groups join stored keys and scorer keys, so tautomer aliases are masked together
    grp = pd.concat([st[['inchikey14', 'identity_group']],
                     st[['scorer_key', 'identity_group']].rename(columns={'scorer_key': 'inchikey14'})]).drop_duplicates()
    g_of = grp.drop_duplicates('inchikey14').set_index('inchikey14').identity_group
    truth['identity_group'] = truth.inchikey14.map(g_of)
    assert truth.identity_group.notna().all(), 'truth key missing from identity table'
    truth['identity_group'] = truth.identity_group.astype(int)
    info = st.drop_duplicates('identity_group').set_index('identity_group')
    truth['smiles'] = truth.identity_group.map(info.smiles)
    truth['formula'] = truth.identity_group.map(info.formula)
    truth['n_heavy'] = truth.identity_group.map(info.n_heavy)

    # class-1 eligibility: any spectrum of the group from a non-enveda library
    libs = st.groupby('identity_group').libs.agg(lambda s: set(','.join(s.fillna('')).split(',')) - {''})
    truth['other_libs'] = truth.identity_group.map(lambda g: ','.join(sorted(libs.get(g, set()) - ENVEDA)))
    truth['eligible_c1'] = truth.other_libs != ''
    u = truth.identity_group.map(lambda g: u01(g))
    truth['cls'] = np.where(u < P3, 3, np.where((u < P3 + P1) & truth.eligible_c1, 1, 2))

    aliases = grp[grp.identity_group.isin(truth.identity_group)]
    mask = aliases.merge(truth[['identity_group', 'cls', 'molecule_id']], on='identity_group')
    mask['scope'] = np.where(mask.cls == 1, 'enveda', 'all')

    # ids are prefixed so the test signature differs from the visible file (forces full rerun mode)
    if panel == 'vis400':
        rid = lambda s: s.astype(str).str.replace(r'^([ms])_', r'\1_x', regex=True)
        test['molecule_id'], test['spectrum_id'] = rid(test.molecule_id), rid(test.spectrum_id)
        truth['molecule_id'], mask['molecule_id'] = rid(truth.molecule_id), rid(mask.molecule_id)

    out.mkdir(parents=True, exist_ok=True)
    schema = pq.read_schema(TEST).remove_metadata()
    pq.write_table(pa.Table.from_pandas(test.reset_index(drop=True), preserve_index=False).cast(schema),
                   out / 'test.parquet')
    pd.DataFrame({'molecule_id': sorted(truth.molecule_id), 'smiles': 'C'}).to_csv(out / 'sample_submission.csv', index=False)
    truth.to_parquet(out / 'truth.parquet', index=False)
    mask[['inchikey14', 'identity_group', 'molecule_id', 'cls', 'scope']].to_parquet(out / 'mask_ik14.parquet', index=False)

    print(f'[{panel}] molecules {len(truth)}  spectra {len(test)}  aliases masked {len(mask)}')
    print(truth.cls.value_counts().sort_index().rename('class').to_string())
    print('class-1 eligible', int(truth.eligible_c1.sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=['vis400', 'np250', 'both'], default='both')
    a = ap.parse_args()
    for p in (['vis400', 'np250'] if a.panel == 'both' else [a.panel]):
        build(p, ROOT / 'analysis/proxy/out' / p)
