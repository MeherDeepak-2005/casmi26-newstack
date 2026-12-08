"""Compare the three saved Spec2Mol-R rankers after a label-blind mass search.

Run from the project root with PyTorch, PyArrow, NumPy and RDKit 2026.03.3:
    python analysis/compare_retrieval.py
"""
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
GRAPH5 = RUNS / 'nnboost_graph_v1'
GRAPH7 = RUNS / 'nnboost_graph_d7'
OLD = RUNS / 'spec2mol_r_v1/casmi26-spec2mol-r'
sys.path.insert(0, str(ROOT / 'kernels/nnboost_graph/src'))

import spec2mol_r_spectrum as graph_spectrum
from spec2mol_r_graph import batch_graphs
from spec2mol_r_graph_inference import load_graph_model
from train_graph import _tautomer_enumerator

TOLERANCES = (5, 10, 20)
LIBRARY = 'enveda-np-examples'
PROTON = 1.007276466621
WATER = 18.01056468403
ION_OFFSETS = {
    '[M+H]+': PROTON,
    '[M+NH4]+': 17.02654910112 + PROTON,
    '[M-H2O+H]+': PROTON - WATER,
    '[M-2H2O+H]+': PROTON - 2 * WATER,
    '[M+Na]+': 22.9892207021,
    '[M+K]+': 38.9631579065,
    '[M-H]-': -PROTON,
    '[M-H2O-H]-': -WATER - PROTON,
    '[M+CH2O2-H]-': 46.0054793036 - PROTON,
    '[M+Cl]-': 34.9694012619,
}


def old_module(name, model_dir=OLD):
    spec = importlib.util.spec_from_file_location('old_specmol_' + name, model_dir / f'spec2mol_r_{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(_tautomer_enumerator().Canonicalize(mol))[:14]


def shared_queries(train):
    columns = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'instrument_type',
               'precursor_mz', 'adduct', 'ionization_mode', 'ms2_mzs',
               'ms2_normalized_intensities', 'collision_energy_ev']
    panel = ds.dataset(train).to_table(columns=columns, filter=ds.field('ingest_lib') == LIBRARY)
    panel_rows = panel.to_pylist()
    held_raw = {row['inchikey14'] for row in panel_rows}
    hold_identities = {row['inchikey14']: identity(row['normalized_smiles']) for row in
                       {row['inchikey14']: row for row in panel_rows}.values()}
    assert None not in hold_identities.values()
    held_canonical = set(hold_identities.values())
    held_formula = {row['molecular_formula'] for row in panel_rows}

    # The old checkpoint excludes the panel by raw InChIKey. Conservatively
    # remove identities with any non-panel raw alias in the training data.
    aliases = {}
    for batch in pq.ParquetFile(train).iter_batches(
        columns=['inchikey14', 'normalized_smiles', 'molecular_formula']
    ):
        cols = batch.to_pydict()
        for key, smi, formula in zip(*cols.values()):
            if key not in held_raw and formula in held_formula and smi:
                aliases.setdefault(key, smi)
    excluded_aliases = {key for smi in aliases.values() if (key := identity(smi)) in held_canonical}

    old_spectrum = old_module('spectrum')
    old_holdout_ids = set()
    queries = defaultdict(list)
    for row in panel_rows:
        key = hold_identities[row['inchikey14']]
        adduct = row['adduct']
        precursor = row['precursor_mz']
        if adduct not in ION_OFFSETS or precursor is None or not math.isfinite(precursor):
            continue
        args = (row['ms2_mzs'], row['ms2_normalized_intensities'], precursor, adduct,
                row['ionization_mode'], row['collision_energy_ev'])
        old = old_spectrum.spectrum(*args)
        if old is None or old[1] < 3:
            continue
        old_holdout_ids.add(row['inchikey14'])
        if key in excluded_aliases or 'timstof' not in row['instrument_type'].lower():
            continue
        new = graph_spectrum.spectrum(*args, row['instrument_type'])
        if new is not None and new[1] >= 3:
            queries[key].append((precursor - ION_OFFSETS[adduct], new, old))
    return dict(queries), sorted(excluded_aliases), len(held_canonical), len(old_holdout_ids)


def mass_search(neutral_masses, order, sorted_masses, ppm):
    """Search the fixed catalogue using measured neutral masses only."""
    hits = set()
    for mass in neutral_masses:
        radius = mass * ppm / 1e6
        start = np.searchsorted(sorted_masses, mass - radius, side='left')
        stop = np.searchsorted(sorted_masses, mass + radius, side='right')
        hits.update(order[start:stop].tolist())
    return sorted(hits)


def encode_spectra(model, spectra):
    x, lengths, meta, adduct = zip(*spectra)
    z, p = model.encode_spectra(torch.from_numpy(np.stack(x)), torch.tensor(lengths),
                                torch.from_numpy(np.stack(meta)), torch.tensor(adduct))
    return z.mean(0), p.mean(0)


def checkpoint_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    train = ROOT / 'data/train.parquet'
    print('Building the shared natural-product query set', flush=True)
    queries, excluded_aliases, panel_size, old_holdout_size = shared_queries(train)
    print(f'Queries {len(queries)} of {panel_size}, old-training aliases excluded {len(excluded_aliases)}', flush=True)

    print('Loading the fixed structure catalogue and model checkpoints', flush=True)
    catalogue = torch.load(GRAPH5 / 'prepared.pt', map_location='cpu', weights_only=False, mmap=True)
    keys = catalogue['keys']
    split = json.loads((GRAPH5 / 'split.json').read_text())
    assert queries and set(queries) <= set(split['stop'])
    assert not set(queries).intersection(split['train'])
    for folder in (GRAPH5, GRAPH7):
        ids = {r['molecule_id'] for r in json.loads((folder / 'stop_paired.json').read_text())['queries']}
        assert ids == set(split['stop'])
    paths = {'depth5': GRAPH5 / 'graph_best.pt', 'depth7': GRAPH7 / 'graph_best.pt',
             'old': OLD / 'spec2mol_r.pt'}
    hashes = {name: checkpoint_hash(path) for name, path in paths.items()}
    for name, folder in [('depth5', GRAPH5), ('depth7', GRAPH7)]:
        assert hashes[name] == json.loads((folder / 'result.json').read_text())['checkpoint_sha256']
    models = {name: load_graph_model(paths[name]) for name in ('depth5', 'depth7')}
    assert all(model.cfg['graph_depth'] == int(name[-1]) for name, model in models.items())
    ck = torch.load(paths['old'], map_location='cpu', weights_only=True)
    old = old_module('model').SpecMol(**ck['cfg']).eval()
    old.load_state_dict(ck['model'])
    models['old'] = old
    controls = {name: name + '_fingerprint_only' for name in ('depth5', 'depth7')}
    scorers = [*models, *controls.values()]

    masses = catalogue['desc'][:, 0].astype(np.float64) * 1000
    order = np.argsort(masses, kind='stable')
    sorted_masses = masses[order]
    pools = {}
    for key, query in queries.items():
        measured_masses = [row[0] for row in query]
        pools[key] = {ppm: mass_search(measured_masses, order, sorted_masses, ppm)
                      for ppm in TOLERANCES}

    needed = sorted({i for pools_by_ppm in pools.values() for i in pools_by_ppm[max(TOLERANCES)]})
    print(f'Encoding {len(needed)} distinct candidates retrieved from {len(keys)} structures', flush=True)
    graph_fp = torch.from_numpy(catalogue['fp'][needed]).float()
    old_features = old_module('features')
    old_fp = torch.from_numpy(np.stack([
        old_features.structure_fp(catalogue['smiles'][i]) for i in needed
    ])).float()
    desc = torch.from_numpy(catalogue['desc'][needed])
    local_index = {i: j for j, i in enumerate(needed)}
    embeddings = defaultdict(list)
    for start in range(0, len(needed), 64):
        ids = needed[start:start + 64]
        graphs = batch_graphs([catalogue['graphs'][i] for i in ids], 'cpu')
        for name in ('depth5', 'depth7'):
            embeddings[name].append(models[name].encode_molecules(graphs, desc[start:start + len(ids)]))
        embeddings['old'].append(old.encode_molecules(old_fp[start:start + len(ids)]))
    embeddings = {name: torch.cat(chunks) for name, chunks in embeddings.items()}

    details = []
    for number, (key, query) in enumerate(sorted(queries.items()), 1):
        row = {'molecule_id': key, 'spectra': len(query), 'windows': {}}
        wide = pools[key][max(TOLERANCES)]
        if wide:
            local = [local_index[i] for i in wide]
            scores = {}
            for name, model in models.items():
                z, logits = encode_spectra(model, [item[2 if name == 'old' else 1] for item in query])
                fp = old_fp if name == 'old' else graph_fp
                fp_score = 2 * (fp[local] @ logits) / fp.shape[1]
                values = embeddings[name][local] @ z / 0.1 + fp_score
                assert torch.isfinite(values).all()
                scores[name] = dict(zip(wide, values.tolist()))
                if name in controls:
                    scores[controls[name]] = dict(zip(wide, fp_score.tolist()))
        for ppm, ids in pools[key].items():
            window = {'candidates': len(ids), 'truth_in_pool': any(keys[i] == key for i in ids),
                      'ranks': {}, 'top25': {}}
            for name in scorers:
                ranked = sorted(ids, key=lambda i: (-scores[name][i], keys[i]))
                labels = [keys[i] for i in ranked]
                window['ranks'][name] = labels.index(key) + 1 if key in labels else None
                window['top25'][name] = labels[:25]
            row['windows'][str(ppm)] = window
        details.append(row)
        if number % 50 == 0:
            print(f'Scored {number}/{len(queries)} queries', flush=True)

    summaries = {}
    for ppm in map(str, TOLERANCES):
        windows = [row['windows'][ppm] for row in details]
        summaries[ppm] = {
            'truth_in_pool': sum(w['truth_in_pool'] for w in windows),
            'median_candidates': float(np.median([w['candidates'] for w in windows])),
            'pools_over_25': sum(w['candidates'] > 25 for w in windows),
            'models': {},
        }
        for name in scorers:
            ranks = [w['ranks'][name] or math.inf for w in windows]
            summaries[ppm]['models'][name] = {
                'hits_at_1': sum(rank == 1 for rank in ranks),
                'hits_at_5': sum(rank <= 5 for rank in ranks),
                'hits_at_25': sum(rank <= 25 for rank in ranks),
                'mrr_at_25': float(np.mean([1 / rank if rank <= 25 else 0 for rank in ranks])),
            }
    result = {'queries': len(queries), 'panel_size': panel_size, 'excluded_old_training_aliases': excluded_aliases,
              'old_holdout_raw_connectivity_ids': old_holdout_size,
              'catalogue_size': len(keys), 'source': LIBRARY, 'checkpoint_sha256': hashes,
              'rdkit_version': rdBase.rdkitVersion, 'summary': summaries, 'per_molecule': details}
    output = ROOT / 'analysis/out/retrieval_comparison.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    tmp.replace(output)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_molecule'}, indent=2), flush=True)


if __name__ == '__main__':
    evaluate()
