#!/usr/bin/env python3
"""LOTUS (Zenodo 19360665, CC0) -> per-structure taxonomy: ik14 -> formula, smiles2D, families, genera, n_organisms."""
import gzip, csv, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(10**9)
fam, gen, org, meta = defaultdict(set), defaultdict(set), defaultdict(set), {}
with gzip.open(ROOT / 'data/lotus/260413_frozen_metadata.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        k = (r['structure_inchikey'] or '')[:14]
        if not k:
            continue
        meta.setdefault(k, (r['structure_molecular_formula'], r['structure_smiles_2D'] or r['structure_smiles']))
        if r['organism_taxonomy_06family']: fam[k].add(r['organism_taxonomy_06family'])
        if r['organism_taxonomy_08genus']: gen[k].add(r['organism_taxonomy_08genus'])
        if r['organism_name']: org[k].add(r['organism_name'])
out = {k: {'f': m[0], 's': m[1], 'fam': sorted(fam[k]), 'gen': sorted(gen[k]), 'n': len(org[k])} for k, m in meta.items()}
(ROOT / 'newstack/out/lotus.json').write_text(json.dumps(out))
print(len(out), 'structures;', sum(1 for v in out.values() if v['fam']), 'with family')
