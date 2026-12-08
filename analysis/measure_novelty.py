"""Measure catalogue similarity and rule-based analogs on the public NP panel.

Run with RDKit 2026.03.3: python analysis/measure_novelty.py
"""
import ast
import base64
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import lzma
from pathlib import Path
from types import ModuleType

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
PANEL = 'enveda-np-examples'
ANALOG_PARENTS = 32
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
TAUTOMERS = rdMolStandardize.TautomerEnumerator()
TAUTOMERS.SetMaxTautomers(16)
TAUTOMERS.SetMaxTransforms(32)


def load_rules():
    notebook = ROOT / 'kernels/v66ag_repro/casmi26-nnboost-v66ag-repro.ipynb'
    for cell in json.loads(notebook.read_text())['cells']:
        source = ''.join(cell.get('source', []))
        if "'analog_gen.py': (" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Dict) and any(
                isinstance(key, ast.Constant) and key.value == 'analog_gen.py' for key in node.keys
            ):
                digest, encoded = ast.literal_eval(node)['analog_gen.py']
                payload = lzma.decompress(base64.b85decode(encoded))
                assert hashlib.sha256(payload).hexdigest() == digest
                import sys
                module = ModuleType('casmi_analog_gen')
                sys.modules[module.__name__] = module
                exec(compile(payload, 'analog_gen.py', 'exec'), module.__dict__)
                return module, digest
    raise ValueError('Embedded analog rules not found')


def catalogue():
    smiles = {}
    formulas = {}
    panel = {}
    sources = defaultdict(set)
    info = pq.ParquetFile(ROOT / 'data/train.parquet')
    for batch in info.iter_batches(columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib']):
        for key, smi, formula, source in zip(*(column.to_pylist() for column in batch.columns)):
            if not key or not smi:
                continue
            sources[key].add(source)
            if source == PANEL:
                panel[key] = smi
            else:
                smiles.setdefault(key, smi)
                formulas.setdefault(key, formula)
    return smiles, formulas, panel, sources


def parse(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is not None:
        Chem.RemoveStereochemistry(molecule)
    return molecule


@lru_cache(maxsize=30000)
def canonical_key(smiles):
    return Chem.MolToInchiKey(TAUTOMERS.Canonicalize(parse(smiles)))[:14]


def edit_witness(rules, target, parents, steps):
    target_mass = rules.ExactMolWt(parse(target))
    for parent in parents:
        delta = target_mass - rules.ExactMolWt(parse(parent))
        for path in rules.edit_paths(delta, 0.002, max_steps=steps):
            if len(path) != steps:
                continue
            orders = (path, path[::-1]) if len(set(path)) == 2 else (path,)
            for order in orders:
                if target in rules.generate(parent, order):
                    return parent, order
    return None


def measure():
    RDLogger.DisableLog('rdApp.*')
    rules, rule_hash = load_rules()
    smiles, formulas, panel, sources = catalogue()
    keys, fps = [], []
    for key, smi in sorted(smiles.items()):
        molecule = parse(smi)
        if molecule is not None:
            keys.append(key)
            fps.append(FINGERPRINT.GetFingerprint(molecule))

    print(f'{len(panel)} queries and {len(keys)} reference structures', flush=True)
    rows = []
    same_formula = Counter(formulas[key] for key in keys)
    for key, smi in sorted(panel.items()):
        target = Chem.MolToSmiles(parse(smi))
        target_identity = canonical_key(smi)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(
            FINGERPRINT.GetFingerprint(parse(smi)), fps
        ))
        # Stable ties use raw key order. Ignore the truth and any equivalent
        # structures among the candidates examined, including tautomer aliases.
        shortlist = np.argsort(-sims, kind='stable')
        parents = []
        for i in shortlist:
            other = keys[i]
            if other == key or canonical_key(smiles[other]) == target_identity:
                continue
            parents.append(i)
            if len(parents) == ANALOG_PARENTS:
                break
        parent_smiles = [Chem.MolToSmiles(parse(smiles[keys[i]])) for i in parents]
        witness = edit_witness(rules, target, parent_smiles, 1)
        steps = 1 if witness else None
        if witness is None:
            witness = edit_witness(rules, target, parent_smiles, 2)
            steps = 2 if witness else None
        rows.append(dict(
            key=key, exact_other_source=key in smiles, other_sources=sorted(sources[key] - {PANEL}),
            best_tanimoto=float(sims[parents[0]]), nearest_key=keys[parents[0]],
            same_formula_alternatives=int(same_formula[formulas.get(key)] - (key in smiles)),
            edit_steps=steps, parent_key=keys[parents[parent_smiles.index(witness[0])]] if witness else None,
            edits=witness[1] if witness else None,
        ))
        if len(rows) % 25 == 0:
            print(f'{len(rows)}/{len(panel)}', flush=True)
    assert len(rows) == 250 and len({r['key'] for r in rows}) == 250
    result = dict(reference_size=len(keys), parents_per_query=ANALOG_PARENTS,
                  analog_rule_sha256=rule_hash, analog_rule_count=len(rules.ALL_EDITS), queries=rows)
    (ROOT / 'analysis/out/novelty_panel.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    measure()
