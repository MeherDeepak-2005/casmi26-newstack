"""Audit the unmodified submitted inference module with read-only Python tracing.

Run with the ml environment; downloads live separately under analysis/audit_inputs.
No Kaggle writes or submissions. Model scores are captured from one shared run.
"""
import ast
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/out/pure_retrieval_audit'
INPUT = ROOT / 'analysis/audit_inputs'
ASSETS = ROOT / 'kernels/graph_ensemble/assets'
SOURCE = ROOT / 'kernels/pure_neural_retrieval/pure_neural_infer.py'
ARMS = ('spec2mol_r', 'graph_d5', 'graph_d7', 'ensemble')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=300000)
def connectivity(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None: return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(mol)[:14]


def ranked_keys(pairs, keys, score):
    order = np.argsort(-score, kind='stable')
    result = []
    seen = set()
    for idx in order:
        key = keys[pairs[int(idx)][1]]
        if key not in seen:
            seen.add(key); result.append(key)
    return result


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=('matched-inputs', 'train-truth-removed'), default='matched-inputs')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--curated-only', action='store_true', help='Extra control without PubChem; not the matched submitted inputs')
    args = parser.parse_args()
    OUT = OUT / args.scenario
    if args.curated_only:
        OUT = OUT / 'curated-only-control'
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    notebook = ROOT / 'kernels/pure_neural_retrieval/casmi26-pure-neural-retrieval.ipynb'
    nb = json.loads(notebook.read_text())
    saved = ROOT/'analysis/out/pure_retrieval_audit/submitted-v4/casmi26-pure-neural-retrieval.ipynb'
    if not saved.exists():
        raise RuntimeError('Pull submitted notebook Version 4 before running this audit')
    remote_nb = json.loads(saved.read_text())
    assert [''.join(c['source']) for c in nb['cells']] == [''.join(c['source']) for c in remote_nb['cells']]
    materializer = next(''.join(c['source']) for c in nb['cells']
                        if c['cell_type'] == 'code' and 'write_text(' in ''.join(c['source'])
                        and 'Pure zero-prior neural retrieval' in ''.join(c['source']))
    tree = ast.parse(materializer)
    embedded = next(ast.literal_eval(node.args[0]) for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'write_text')
    assert embedded == SOURCE.read_text(), 'Notebook embedded source differs from module'
    (OUT / 'submitted_pure_neural_infer.py').write_text(embedded)
    spec = importlib.util.spec_from_file_location('submitted_pni', SOURCE)
    pni = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pni
    spec.loader.exec_module(pni)

    # Reuse the alias-excluded NP panel, with all its timsTOF spectra, before validity filtering.
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(16)
    enumerator.SetMaxTransforms(32)
    enumerator.SetReassignStereo(False)
    def panel_identity(smi):
        mol = Chem.MolFromSmiles(smi)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(enumerator.Canonicalize(mol))[:14]
    baseline = json.loads((ROOT / 'analysis/out/retrieval_comparison.json').read_text())
    held = {r['molecule_id'] for r in baseline['per_molecule']}
    split = json.loads((ROOT / 'runs/nnboost_graph_v1/split.json').read_text())
    assert held <= set(split['stop']) and not held.intersection(split['train'])
    panel = ds.dataset(ROOT / 'data/train.parquet').to_table(
        filter=ds.field('ingest_lib') == 'enveda-np-examples').to_pandas()
    raw_to_canonical = {str(r.inchikey14): panel_identity(r.normalized_smiles)
                        for r in panel.drop_duplicates('inchikey14').itertuples()}
    panel['_canonical'] = panel.inchikey14.map(raw_to_canonical)
    panel = panel[panel['_canonical'].isin(held) & panel.instrument_type.str.lower().str.contains('timstof', na=False)].copy()
    truth = {key: set(group.inchikey14.astype(str)) for key, group in panel.groupby('_canonical')}
    assert set(truth) == held
    panel['molecule_id'] = panel['_canonical']
    panel.drop(columns=['_canonical']).to_parquet(OUT / 'queries.parquet', index=False)
    mids = sorted(held)
    pd.DataFrame({'molecule_id': mids, 'smiles': ['CCO']*len(mids)}).to_csv(OUT/'sample.csv', index=False)
    train_path = ROOT/'data/train.parquet'
    if args.scenario == 'train-truth-removed':
        # Hidden-test truths are not provided as competition training structures.
        # Keep inference unchanged and remove query identities from this input only.
        train_path = OUT/'train_catalogue_without_queries.parquet'
        if not train_path.exists():
            excluded_raw = [raw for raw, canonical in raw_to_canonical.items() if canonical in held]
            dataset = ds.dataset(ROOT/'data/train.parquet')
            cols = ['inchikey14','normalized_smiles','molecular_formula','precursor_mz','adduct']
            with pq.ParquetWriter(train_path, pa.schema([dataset.schema.field(c) for c in cols])) as writer:
                for batch in dataset.to_batches(columns=cols, filter=~ds.field('inchikey14').isin(excluded_raw)):
                    writer.write_batch(batch)
    if args.prepare_only:
        print(f'Prepared {args.scenario}: {len(mids)} queries, {len(panel)} spectra', flush=True)
        return

    rows = {mid: dict(molecule_id=mid, truth_raw_keys=sorted(truth[mid]),
                     input_spectra=int((panel.molecule_id == mid).sum()), fallback=None)
            for mid in mids}
    cat_key_presence = {mid: False for mid in mids}
    key_to_mid = {key: mid for mid, keys in truth.items() for key in keys}
    catalogue_sources = []
    source_lines = SOURCE.read_text().splitlines()
    line = lambda text: next(i for i,s in enumerate(source_lines, 1) if s.strip().startswith(text))
    candidates_line = line('pool_sizes.append(len(cands))')
    features_line = line('tm0 = time.monotonic()')
    score_line = line("order = np.argsort(-blend")
    fallback_line = line("out_smiles.append(';'.join(cands[:25]))")
    padded_line = line('if len(cands) < 25 and len(cat_mass) > 0:')
    curated_cap_line = line('if len(sl) > max_curated_per_mol:')
    record_line = line('if not cands:')
    source_name = str(SOURCE)
    journal = (OUT / 'per_query.jsonl').open('w')

    def trace(frame, event, arg):
        if frame.f_code.co_filename != source_name: return None
        name = frame.f_code.co_name
        if name not in ('run_pure_neural_retrieval', '_add_records', '_pc_window_smiles'): return None
        loc = frame.f_locals
        if name == '_pc_window_smiles' and event == 'return':
            mid = frame.f_back.f_locals.get('mid')
            if mid in rows:
                rows[mid]['pubchem_window_10ppm'] = loc.get('b10', 0)-loc.get('a10', 0)
                rows[mid]['pubchem_returned'] = len(arg)
                rows[mid]['pubchem_capped'] = rows[mid]['pubchem_window_10ppm'] > loc['max_pc']
        if name == '_add_records' and event == 'return':
            keys = loc.get('key_arr')
            selected = loc.get('keep_idx', [])
            catalogue_sources.append(dict(label=loc['label'], accepted=len(selected), has_identity_keys=keys is not None))
            if keys is not None:
                for i in selected:
                    mid = key_to_mid.get(str(keys[i]))
                    if mid is not None: cat_key_presence[mid] = True
        if name != 'run_pure_neural_retrieval' or event != 'line': return trace
        n = frame.f_lineno
        if n == curated_cap_line:
            r = rows[loc['mid']]
            r['curated_window_ppm'] = loc['ppm']
            r['curated_window_count'] = len(loc['sl'])
            r['curated_capped'] = len(loc['sl']) > loc['max_curated_per_mol']
        elif n == padded_line:
            r = rows[loc['mid']]
            r['candidates_before_padding'] = len(loc['cands'])
            r['nearest_mass_padding'] = len(loc['cands']) < 25 and len(loc['cat_mass']) > 0
            r['target_mass'] = float(loc['target']) if np.isfinite(loc['target']) else None
            r['truth_before_padding'] = bool({connectivity(s) for s in loc['cands']} & truth[loc['mid']])
        elif n == record_line:
            rows[loc['mid']]['ethanol_fallback'] = not bool(loc['cands'])
        elif n == candidates_line:
            r = rows[loc['mid']]; cands = loc['cands']
            keys = {connectivity(s) for s in cands}
            r['candidate_count'] = len(cands)
            r['truth_retrieved'] = bool(keys & truth[loc['mid']])
        elif n == features_line:
            # This point is after the exact shared featurizer and before model encoding.
            feats = loc['feats']; unique = loc['unique_smiles']
            valid = loc['valid_idx']; valid_set = set(valid)
            for mid in loc['batch_mids']:
                inds = [loc['unique_map'][s] for s in loc['cands_by_mid'][mid]]
                keys = {feats[i][0] for i in inds if i in valid_set}
                rows[mid]['valid_candidates'] = sum(i in valid_set for i in inds)
                rows[mid]['truth_after_features'] = bool(keys & truth[mid])
        elif n == fallback_line:
            mid = loc['mid']; r = rows[mid]
            r['usable_spectra'] = len(loc['s_rows'] or [])
            r['fallback'] = 'no_spectra' if not loc['s_rows'] else 'no_valid_features'
            keys = [connectivity(s) for s in loc['cands'][:25]]
            rank = next((i+1 for i,k in enumerate(keys) if k in truth[mid]), None)
            r['ranks'] = {arm: rank for arm in ARMS}
            journal.write(json.dumps(r)+'\n');journal.flush()
        elif n == score_line:
            mid = loc['mid'];r = rows[mid]
            r['usable_spectra'] = len(loc['s_rows'])
            scores = dict(zip(ARMS, (loc['so'],loc['s5'],loc['s7'],loc['blend'])))
            r['nonfinite_scores'] = {arm:int((~np.isfinite(s)).sum()) for arm,s in scores.items()}
            r['ranks'] = {}
            r['top25'] = {}
            for arm, values in scores.items():
                keys = ranked_keys(loc['valid_pairs'], loc['ik14_valid'], values)
                r['ranks'][arm] = next((i+1 for i,k in enumerate(keys) if k in truth[mid]), None)
                r['top25'][arm] = keys[:25]
            journal.write(json.dumps(r)+'\n');journal.flush()
        return trace

    print(f'Auditing exact submitted code on {len(mids)} queries / {len(panel)} spectra', flush=True)
    sys.settrace(trace)
    try:
        report = pni.run_pure_neural_retrieval(
            input_root=INPUT/'reproduction' if args.curated_only else INPUT,
            test_path=OUT/'queries.parquet', train_path=train_path,
            sample_sub_path=OUT/'sample.csv', assets_dir=ASSETS, out_path=OUT/'ensemble_submission.csv',
            weights=(.4,.3,.3), max_pc_per_mol=250, max_curated_per_mol=1500,
            mol_batch_size=16, workers=4, max_atoms=8192, max_graphs=64, spec_batch=64)
    finally:
        sys.settrace(None);journal.close()
    assert all('ranks' in row for row in rows.values())
    # Confirm observed ensemble ranking exactly matches the actual returned CSV.
    actual = pd.read_csv(OUT/'ensemble_submission.csv', dtype=str)
    for row in actual.itertuples():
        keys = [connectivity(s) for s in row.smiles.split(';')]
        rec = rows[row.molecule_id]
        if rec['fallback'] is None: assert keys == rec['top25']['ensemble']
    def rr(rank): return 1/rank if rank and rank <= 25 else 0.
    summary = {}
    for arm in ARMS:
        ranks = [rows[mid]['ranks'][arm] for mid in mids]
        summary[arm] = dict(mrr25=float(np.mean([rr(r) for r in ranks])),
                            hits_at_1=sum(r == 1 for r in ranks),
                            hits_at_5=sum(r is not None and r <= 5 for r in ranks),
                            hits_at_25=sum(r is not None and r <= 25 for r in ranks))
    paired = {}
    old = np.array([rr(rows[mid]['ranks']['spec2mol_r']) for mid in mids])
    for arm in ARMS[1:]:
        delta = np.array([rr(rows[mid]['ranks'][arm]) for mid in mids])-old
        rng = np.random.default_rng(20261207)
        boot = delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
        paired[arm] = dict(delta_mrr25=float(delta.mean()), wins=int((delta>0).sum()),
                           losses=int((delta<0).sum()), ties=int((delta==0).sum()),
                           bootstrap_95_percent=np.quantile(boot,[.025,.975]).tolist())
    result = dict(scenario=args.scenario, curated_only_control=args.curated_only,
                  queries=len(mids), spectra=len(panel), rdkit_version=rdBase.rdkitVersion,
                  source_sha256=sha(SOURCE), notebook_sha256=sha(notebook),
                  checkpoint_sha256={p.name:sha(p) for p in ASSETS.glob('*.pt')},
                  asset_source_sha256={p.name:sha(p) for p in ASSETS.glob('*.py')},
                  evaluation='NP panel held out from gradient training; used for graph stop selection, not an untouched audit set',
                  excluded_training_aliases=baseline['excluded_old_training_aliases'],
                  coverage=dict(truth_in_source_keys=sum(cat_key_presence.values()),
                                truth_before_padding=sum(r['truth_before_padding'] for r in rows.values()),
                                truth_retrieved=sum(r['truth_retrieved'] for r in rows.values()),
                                truth_after_features=sum(r['truth_after_features'] for r in rows.values())),
                  fallbacks=dict(nearest_mass_padding=sum(r['nearest_mass_padding'] for r in rows.values()),
                                 ethanol=sum(r['ethanol_fallback'] for r in rows.values()),
                                 no_spectra=sum(r['fallback']=='no_spectra' for r in rows.values()),
                                 no_valid_features=sum(r['fallback']=='no_valid_features' for r in rows.values()),
                                 invalid_target_mass=sum(r['target_mass'] is None for r in rows.values()),
                                 unmapped_adduct_spectra=int((~panel.adduct.isin(pni._ADDUCTS)).sum()),
                                 discarded_spectra=sum(r['input_spectra']-r['usable_spectra'] for r in rows.values()),
                                 rejected_candidate_occurrences=sum(r['candidate_count']-r['valid_candidates'] for r in rows.values()),
                                 nonfinite_scores=sum(sum(r.get('nonfinite_scores', {}).values()) for r in rows.values())),
                  caps=dict(curated=sum(r.get('curated_capped', False) for r in rows.values()),
                            pubchem=sum(r.get('pubchem_capped', False) for r in rows.values())),
                  catalogue_sources=catalogue_sources, models=summary, paired_vs_spec2mol_r=paired,
                  submitted_run_report=report, elapsed_seconds=time.monotonic()-t0,
                  per_query=list(rows.values()))
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    pd.DataFrame([dict(model=arm, **metrics) for arm, metrics in summary.items()]).to_csv(OUT/'model_comparison.csv', index=False)
    pd.DataFrame([dict(molecule_id=r['molecule_id'], candidates=r['candidate_count'],
                       truth_retrieved=r['truth_retrieved'], truth_after_features=r['truth_after_features'],
                       fallback=r['fallback'], **{arm+'_rank': rank for arm,rank in r['ranks'].items()})
                  for r in rows.values()]).to_csv(OUT/'query_comparison.csv', index=False)
    print(json.dumps({k:v for k,v in result.items() if k!='per_query'},indent=2),flush=True)

if __name__ == '__main__':main()
