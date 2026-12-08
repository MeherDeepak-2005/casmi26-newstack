"""Cheap commit preflight; inference runs only for scoring or explicit smoke runs."""
import csv
import hashlib
import os
import shutil
from pathlib import Path

VISIBLE_SIGNATURE = '654e030e4173780e945252b4a5adf70b'


def prepare_run(input_root=Path('/kaggle/input'), work=Path('/kaggle/working'),
                run_visible=False):
    import pyarrow.parquet as pq

    work.mkdir(parents=True, exist_ok=True)
    candidates = [p for p in input_root.rglob('sample_submission.csv')
                  if 'enveda-casmi26' in str(p).lower()
                  and 'sample_submission' not in p.parent.parts]
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one competition sample file, found {candidates}')
    sample = candidates[0]
    test = sample.parent / 'test.parquet'
    with sample.open(newline='') as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ['molecule_id', 'smiles'], reader.fieldnames
        rows = list(reader)
    ids = [r['molecule_id'] for r in rows]
    assert len(set(ids)) == len(ids) and all(ids), 'Invalid sample molecule IDs'

    flag = os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower()
    if flag not in ('', '0', 'false', 'no', '1', 'true', 'yes'):
        raise RuntimeError(f'Unrecognized scoring flag: {flag!r}')
    scoring = flag in ('1', 'true', 'yes')
    signature = VISIBLE_SIGNATURE
    if test.is_file():
        schema = pq.read_schema(test).names
        required = {'spectrum_id', 'molecule_id', 'precursor_mz', 'adduct',
                    'ms2_mzs', 'ms2_normalized_intensities'}
        assert required.issubset(schema), f'Missing test fields: {required - set(schema)}'
        spectra = pq.read_table(test, columns=['spectrum_id']).column(0).to_pylist()
        signature = hashlib.md5(','.join(sorted(map(str, spectra))).encode()).hexdigest()
        # Fallback if the platform omits its scoring flag. Never use molecule count.
        scoring = scoring or signature != VISIBLE_SIGNATURE
    if scoring:
        assert test.is_file() and rows, 'Scoring requires nonempty test and sample data'

    assets = sorted(input_root.rglob('graph_d7.pt'))
    assert assets, 'Graph ensemble assets missing'
    assets_dir = assets[0].parent
    for name in ('graph_d5.pt', 'spec2mol_r.pt'):
        assert (assets_dir / name).is_file(), f'Missing checkpoint: {name}'
    assert (sample.parent / 'train.parquet').is_file(), 'Training catalogue missing'

    run_inference = scoring or run_visible
    if not run_inference:
        # A code submission reruns this notebook; this file is only the commit artifact.
        # Keep the sample format: the host rejects an empty scored submission.
        shutil.copyfile(sample, work / 'submission.csv')
    return dict(scoring=scoring, run_inference=run_inference,
                test_signature=signature, sample_rows=len(rows),
                competition=str(sample.parent), assets_dir=str(assets_dir),
                mode='scoring' if scoring else ('smoke' if run_visible else 'fast-commit'))
