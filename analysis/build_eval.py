"""Build a labelled, structure-held-out evaluation for the spec2mol_r model.

Held-out set: every enveda-np-examples molecule. They were excluded from training and are the
closest thing to the hidden test (natural products run through the test pipeline on a timsTOF).

Candidate pool per molecule: the true structure plus up to 127 decoys from the train structure
catalogue. Decoys are every same-formula isomer first (sampled with a fixed seed if there are
more than 127), then the closest neutral masses. This is the same protocol as the training-time
validation, so the numbers are comparable to history.json.

Outputs (analysis/out/):
  eval_molecules.parquet  one row per molecule: rank of the truth, top-1 prediction, chemistry
  eval_spectra.parquet    one row per spectrum: rank of the truth using that spectrum alone
  meta_all.parquet        light metadata of every train spectrum (for distribution plots)

usage: python analysis/build_eval.py [--device cpu|mps]
"""
import argparse, collections, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'runs/spec2mol_r_v1/casmi26-spec2mol-r'
sys.path.insert(0, str(MODEL_DIR))
import spec2mol_r_features as FEAT  # noqa: E402
import spec2mol_r_spectrum as SPEC  # noqa: E402
from spec2mol_r_model import SpecMol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='cpu')
ap.add_argument('--pool', type=int, default=128)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
OUT = ROOT / 'analysis/out'
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)
TRAIN = ROOT / 'data/train.parquet'
dset = ds.dataset(TRAIN)

# ------------------------------------------------------------------ light metadata of all spectra
meta_cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct',
             'ionization_mode', 'instrument_type', 'precursor_mz', 'num_peaks', 'collision_energy_ev']
meta = dset.to_table(columns=meta_cols).to_pandas()
meta['ce_mean'] = [float(np.mean(c)) if c is not None and len(c) else np.nan for c in meta.pop('collision_energy_ev')]
meta.drop(columns=['normalized_smiles']).to_parquet(OUT / 'meta_all.parquet')
log('metadata rows', len(meta))

# ------------------------------------------------------------------ structure catalogue
cat = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']].reset_index(drop=True)
MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668}

def formula_mass(f):
    m = 0.0
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', str(f)):
        if el not in MONO:
            return np.nan
        m += MONO[el] * (int(n) if n else 1)
    return m

cat['mass'] = cat['molecular_formula'].map(formula_mass)
cat = cat[np.isfinite(cat['mass'])].reset_index(drop=True)
log('catalogue structures', len(cat))

# ------------------------------------------------------------------ held-out spectra
cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz',
        'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
hold = dset.to_table(columns=cols, filter=pc.field('ingest_lib') == 'enveda-np-examples').to_pandas()
log('np-example spectra', len(hold), 'molecules', hold['inchikey14'].nunique())
rows = []
for r in hold.itertuples(index=False):
    if r.adduct not in SPEC.ADDUCTS:
        continue
    s = SPEC.spectrum(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, r.ionization_mode,
                      r.collision_energy_ev)
    if s is None or s[1] < 3:
        continue
    ce = r.collision_energy_ev
    rows.append(dict(key=r.inchikey14, x=s[0], n=s[1], m=s[2], a=s[3], adduct=r.adduct, mode=r.ionization_mode,
                     prec=r.precursor_mz, ce=float(np.mean(ce)) if ce is not None and len(ce) else np.nan))
spec = pd.DataFrame(rows)
log('usable spectra', len(spec), 'molecules', spec['key'].nunique())

# ------------------------------------------------------------------ candidate pools
rng = np.random.default_rng(args.seed)
by_formula = collections.defaultdict(list)
for i, f in enumerate(cat['molecular_formula']):
    by_formula[f].append(i)
order = np.argsort(cat['mass'].values, kind='stable')
ms = cat['mass'].values[order]
kidx = {k: i for i, k in enumerate(cat['inchikey14'])}
pools, n_iso_total = {}, {}
for k in spec['key'].unique():
    if k not in kidx:
        continue
    i = kidx[k]
    same = [j for j in by_formula[cat.at[i, 'molecular_formula']] if j != i]
    n_iso_total[k] = len(same)
    if len(same) > args.pool - 1:
        same = list(rng.choice(same, args.pool - 1, replace=False))
    p = int(np.searchsorted(ms, cat.at[i, 'mass']))
    near = order[max(0, p - args.pool):p + args.pool + 1]
    near = near[np.argsort(np.abs(cat['mass'].values[near] - cat.at[i, 'mass']), kind='stable')]
    seen, o = {i}, []
    for j in list(same) + near.tolist():
        if j not in seen:
            seen.add(j); o.append(int(j))
        if len(o) >= args.pool - 1:
            break
    pools[k] = np.r_[i, o]
log('pools built', len(pools))

# ------------------------------------------------------------------ fingerprints for pool members
need = sorted({int(j) for v in pools.values() for j in v})
fp = {}
for j in need:
    f = FEAT.structure_fp(cat.at[j, 'normalized_smiles'])
    if f is not None:
        fp[j] = f
log('fingerprints', len(fp), 'of', len(need))

# ------------------------------------------------------------------ model scoring
dev = torch.device(args.device)
ck = torch.load(MODEL_DIR / 'spec2mol_r.pt', map_location='cpu')
net = SpecMol(**ck['cfg']); net.load_state_dict(ck['model']); net.to(dev).eval()
TEMP, FPW, NB = 0.1, 2.0, ck['cfg']['nb']

def tens(df):
    return (torch.from_numpy(np.stack(df['x'].values).astype(np.float32)).to(dev),
            torch.tensor(df['n'].values, dtype=torch.long, device=dev),
            torch.from_numpy(np.stack(df['m'].values).astype(np.float32)).to(dev),
            torch.tensor(df['a'].values, dtype=torch.long, device=dev))

def rank_of_truth(s):
    return 1 + int(np.sum(s[1:] >= s[0]))

mol_rows, spec_rows = [], []
with torch.inference_mode():
    for k, g in spec.groupby('key', sort=True):
        if k not in pools:
            continue
        ids = np.array([j for j in pools[k] if j in fp])
        if len(ids) == 0 or ids[0] != pools[k][0]:
            continue
        f = torch.from_numpy(np.stack([fp[j] for j in ids]).astype(np.float32)).to(dev)
        me = net.encode_molecules(f)
        z, p = net.encode_spectra(*tens(g.iloc[:64]))
        per = (z @ me.T / TEMP + FPW * (p @ f.T) / NB).float().cpu().numpy()      # [spectra, cands]
        for (_, sr), s in zip(g.iloc[:64].iterrows(), per):
            spec_rows.append(dict(key=k, adduct=sr['adduct'], mode=sr['mode'], ce=sr['ce'], n_peaks=sr['n'],
                                  prec=sr['prec'], rank=rank_of_truth(s)))
        zm, pm = z.mean(0), p.mean(0)
        s = (me @ zm / TEMP + FPW * (f @ pm) / NB).float().cpu().numpy()
        r = rank_of_truth(s)
        iso = np.array([cat.at[j, 'molecular_formula'] == cat.at[ids[0], 'molecular_formula'] for j in ids])
        r_iso = 1 + int(np.sum(s[1:][iso[1:]] >= s[0]))
        top = np.argsort(-s, kind='stable')
        t1 = int(ids[top[0]])
        t1fp, tfp = fp[t1].astype(bool), fp[int(ids[0])].astype(bool)
        tani = float((t1fp & tfp).sum() / max(1, (t1fp | tfp).sum()))
        mol_rows.append(dict(
            key=k, smiles=cat.at[ids[0], 'normalized_smiles'], formula=cat.at[ids[0], 'molecular_formula'],
            mass=cat.at[ids[0], 'mass'], n_spectra=len(g), adducts=';'.join(sorted(g['adduct'].unique())),
            modes=';'.join(sorted(g['mode'].unique())), n_cands=len(ids), n_iso_pool=int(iso[1:].sum()),
            n_iso_catalogue=n_iso_total[k], rank=r, rank_iso=r_iso,
            top1_key=cat.at[t1, 'inchikey14'], top1_smiles=cat.at[t1, 'normalized_smiles'],
            top1_formula=cat.at[t1, 'molecular_formula'], top1_tanimoto=tani,
            margin=float(s[top[0]] - s[0]), top25=';'.join(cat.at[int(ids[t]), 'normalized_smiles'] for t in top[:25])))

mol = pd.DataFrame(mol_rows)

# ------------------------------------------------------------------ chemistry descriptors of the truth
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402
RDLogger.DisableLog('rdApp.*')
CLASSES = [  # first match wins; coarse natural-product families
    ('glycoside', '[OX2;R][CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1'),
    ('flavonoid', 'O=C1CC(c2ccccc2)Oc2ccccc21'),
    ('flavone/isoflavone', 'O=c1cc(-c2ccccc2)oc2ccccc12'),
    ('coumarin', 'O=c1ccc2ccccc2o1'),
    ('peptide-like', '[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)'),
    ('indole alkaloid', 'c1ccc2[nH]ccc2c1'),
    ('fatty acyl / lipid', '[CH2][CH2][CH2][CH2][CH2][CH2]'),
    ('steroid-like', 'C1CCC2C(C1)CCC1C2CCC2CCCC21'),
]
PATS = [(n, Chem.MolFromSmarts(s)) for n, s in CLASSES]

def chem(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {}
    el = collections.Counter(a.GetSymbol() for a in m.GetAtoms())
    cls = next((n for n, p in PATS if p is not None and m.HasSubstructMatch(p)), None)
    if cls is None:
        cls = 'alkaloid (basic N)' if el['N'] > 0 and any(
            a.GetSymbol() == 'N' and not a.GetIsAromatic() and a.GetTotalNumHs() < 2 and
            not any(nb.GetSymbol() == 'C' and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(nb).GetSymbol() == 'O'
                                                  for b in nb.GetBonds()) for nb in a.GetNeighbors())
            for a in m.GetAtoms()) else ('terpenoid / C,H,O only' if set(el) <= {'C', 'O'} else 'other')
    return dict(cls=cls, rings=rdMolDescriptors.CalcNumRings(m), n_N=el['N'], n_O=el['O'], n_S=el['S'],
                halogen=el['F'] + el['Cl'] + el['Br'] + el['I'], heavy=m.GetNumHeavyAtoms(),
                rotb=rdMolDescriptors.CalcNumRotatableBonds(m), stereo=len(Chem.FindMolChiralCenters(m, includeUnassigned=True)),
                logp=Descriptors.MolLogP(m))

mol = pd.concat([mol, pd.DataFrame([chem(s) for s in mol['smiles']])], axis=1)
mol['top1_same_formula'] = mol['top1_formula'] == mol['formula']
mol['rr'] = np.where(mol['rank'] <= 25, 1 / mol['rank'], 0.0)
mol.to_parquet(OUT / 'eval_molecules.parquet')
pd.DataFrame(spec_rows).to_parquet(OUT / 'eval_spectra.parquet')
log(f"molecules {len(mol)}  MRR@25 {mol['rr'].mean():.4f}  top1 {np.mean(mol['rank'] == 1):.3f}  "
    f"isomer-only top1 {np.mean(mol['rank_iso'] == 1):.3f}")
