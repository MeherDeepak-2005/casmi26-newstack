"""Adapt the public no-reference LightGBM capture for a local development replay."""
import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from rdkit import RDLogger

import compare_retrieval as retrieval
from replay_pre_lightgbm import ROOT, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-panel-dir', required=True, type=Path)
    parser.add_argument('--pool-meta', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    raw_capture = args.public_panel_dir / 'main_candidates.parquet'
    capture = pd.read_parquet(raw_capture)
    scenario = 'structure_in_pool_no_reference'
    capture = capture[capture['scenario'] == scenario]
    if not len(capture) or not capture['is_truth'].eq(capture['molecule'].eq(capture['candidate_key'])).all():
        raise ValueError('Public capture is missing or its truth keys differ from its published labels')

    original = ROOT / 'analysis/out/retrieval_comparison.json'
    canonical = {row['molecule_id'] for row in json.loads(original.read_text())['per_molecule']}
    spectra = ds.dataset(ROOT / 'data/train.parquet').to_table(
        filter=ds.field('ingest_lib') == 'enveda-np-examples').to_pandas()
    spectra = spectra[spectra['instrument_type'].str.contains('timstof', case=False, na=False)].copy()
    RDLogger.DisableLog('rdApp.*')
    raw_to_canonical = {row.inchikey14: retrieval.identity(row.normalized_smiles)
                        for row in spectra.drop_duplicates('inchikey14').itertuples(index=False)}
    available = set(capture['molecule'])
    mapping = {raw: raw if raw in available else key for raw, key in raw_to_canonical.items()
               if key in canonical and (raw in available or key in available)}
    query_ids = set(mapping.values())
    if not query_ids or len(query_ids) != len(mapping):
        raise ValueError('Public query identities are missing or multiply matched')
    capture = capture[capture['molecule'].isin(query_ids)]
    backed = capture[capture['pool_row'] >= 0].copy()
    pool = pd.read_parquet(args.pool_meta, columns=['pid', 'key', 'smiles'])
    indexed = pool.iloc[backed['pool_row'].to_numpy()]
    if (not (indexed['pid'].to_numpy() == backed['pool_row'].to_numpy()).all()
            or not (indexed['key'].to_numpy() == backed['candidate_key'].to_numpy()).all()):
        raise ValueError('The catalogue does not match the frozen LightGBM pool IDs')
    candidates = backed.rename(columns={'molecule': 'molecule_id', 'candidate_key': 'candidate_id',
                                        'ranker_score': 'lightgbm_score'})
    candidates['molecule_id'] = candidates['molecule_id'].astype(str)
    candidates['smiles'] = indexed['smiles'].to_numpy()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    candidates[['molecule_id', 'candidate_id', 'smiles', 'lightgbm_score']].to_parquet(
        args.output_dir / 'candidates.parquet', index=False)
    truth = pd.DataFrame({'molecule_id': sorted(query_ids), 'candidate_id': sorted(query_ids)})
    truth.to_parquet(args.output_dir / 'truth.parquet', index=False)
    spectra = spectra[spectra['inchikey14'].isin(mapping)].assign(
        molecule_id=lambda f: f['inchikey14'].map(mapping))
    spectra[['molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev',
             'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']].to_parquet(
        args.output_dir / 'spectra.parquet', index=False)
    proof = {'scenario': scenario, 'queries': len(query_ids), 'public_capture_pairs': len(capture),
             'development_queries_unmatched': len(canonical) - len(query_ids),
             'largest_captured_rank': int(capture['rank'].max()),
             'omitted_generated_pairs_without_smiles': len(capture) - len(backed),
             'pool_backed_pairs': len(backed),
             'source_sha256': {'public_capture': fingerprint(raw_capture), 'pool_meta': fingerprint(args.pool_meta),
                               'development_query_ids': fingerprint(original)}}
    (args.output_dir / 'capture.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
