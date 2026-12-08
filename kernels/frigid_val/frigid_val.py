"""Validate FRIGID-base de novo generation with the PUBLIC MIST encoders (no private E1) on the 250
enveda-np-examples molecules (true formula given, as the pipeline's rank-1 formula usually is).
Two official coleygroup/MIST encoders in parallel, one per T4: NPLIB1 and MassSpecGym (threshold 0.187, FRIGID MSG config).
Output: frigid_<enc>.jsonl and frigid_eval.json (hit@k of the true InChIKey14, gate precision)."""
import json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.compute as pc

T0 = time.time()
try:
    import rdkit  # noqa
except ImportError:
    w = next(Path('/kaggle/input').rglob('rdkit-2026.3.3-cp%d%d-*.whl' % sys.version_info[:2]))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', str(w)], check=True)
ROOT = Path('/kaggle/working')
DS = ROOT / 'frigid_assets'; SITE = ROOT / 'frigid_site'
src = next(p.parent for p in Path('/kaggle/input').rglob('frigid_runner.py') if (p.parent / 'DLM.ckpt').exists())
DS.mkdir(exist_ok=True)
for f in src.iterdir():
    dst = DS / f.name
    if f.suffix == '.tar' and f.stem in ('wheels313', 'frigid_src', 'safes', 'patches'):
        with tarfile.open(f) as t:
            t.extractall(DS)
    elif not dst.exists():
        dst.symlink_to(f)
for name, src_name in (('mist_canopus.pt', 'mist_nplib1.pt'), ('mist_msg.pt', 'mist_massspecgym.pt')):
    p = next(p for p in Path('/kaggle/input').rglob(src_name) if 'mist_official' in str(p))
    (DS / name).unlink(missing_ok=True); (DS / name).symlink_to(p)
print('assets', sorted(p.name for p in DS.iterdir()), flush=True)
whl = sorted(str(p) for p in (DS / 'wheels313').glob('*.whl'))
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', '--target', str(SITE)] + whl, check=True)
shutil.copy2(DS / 'patches/safe__init__.py', SITE / 'safe/__init__.py')
shutil.copytree(DS / 'safes', ROOT / 'frigid_safes', dirs_exist_ok=True)
hf = ROOT / 'frigid_safes/models--datamol-io--safe-gpt'
for n, b in (('config.json', '5ddeb0c57ef8aefeeb6891293106c1ab0849113e'),
             ('generation_config.json', 'de09b1521f1d2e98b57d8c1e1fa9f2587aaf5ef5'),
             ('tokenizer.json', 'a7e35ca3822494f507c15f135dbaaf9f4be2a386')):
    p = hf / 'snapshots/3d5fa0988383e898d5ac5db7cd52bf715bc37061' / n
    if not p.exists() or p.stat().st_size == 0:
        p.unlink(missing_ok=True); shutil.copyfile(hf / 'blobs' / b, p)

# ---- held-out natural products in test schema
train = next(Path('/kaggle/input').rglob('train.parquet'))
cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'instrument_type',
        'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
h = ds.dataset(train).to_table(columns=cols, filter=pc.field('ingest_lib') == 'enveda-np-examples').to_pandas()
h['molecule_id'] = h['inchikey14']; h['spectrum_id'] = ['s%05d' % i for i in range(len(h))]
h.to_parquet(ROOT / 'np_test.parquet')
truth = h.drop_duplicates('molecule_id').set_index('molecule_id')
truth[['molecular_formula']].rename(columns={'molecular_formula': 'formula'}).reset_index().to_csv(
    ROOT / 'np_formulas.tsv', sep='\t', index=False)
order = list(truth.index); np.random.default_rng(0).shuffle(order)
(ROOT / 'np_order.txt').write_text('\n'.join(order))
print('np molecules', len(truth), 'spectra', len(h), 'positive', int((h.ionization_mode == 'positive').sum()), flush=True)

deadline = T0 + 7.4 * 3600
procs = {}
for gpu, enc in ((0, 'mist_canopus'), (1, 'mist_msg')):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(SITE), HF_HUB_OFFLINE='1',
               HF_HUB_CACHE=str(ROOT / 'frigid_safes'))
    procs[enc] = subprocess.Popen([sys.executable, str(DS / 'frigid_runner.py'), '--test', str(ROOT / 'np_test.parquet'),
                                   '--formulas', str(ROOT / 'np_formulas.tsv'), '--out', str(ROOT / f'frigid_{enc}.jsonl'),
                                   '--assets', str(DS), '--order', str(ROOT / 'np_order.txt'), '--deadline', str(deadline),
                                   '--encoder', f'{enc}.pt', '--threshold', '0.187'],
                                  env=env, stdout=open(ROOT / f'frigid_{enc}.log', 'w'), stderr=subprocess.STDOUT)

def evaluate():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    k14 = lambda s: (lambda m: Chem.MolToInchiKey(m)[:14] if m is not None else None)(Chem.MolFromSmiles(s))
    out = {}
    for enc in procs:
        f = ROOT / f'frigid_{enc}.jsonl'
        recs = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        ranks, gate, errs, secs = [], [], 0, []
        for r in recs:
            secs.append(r.get('s', 0))
            if 'error' in r or not r.get('preds'):
                errs += 1; ranks.append(99); continue
            keys = [k14(p[0]) for p in r['preds']]
            rk = keys.index(r['molecule_id']) + 1 if r['molecule_id'] in keys else 99
            ranks.append(rk)
            m1 = Chem.MolFromSmiles(r['preds'][0][0])
            if r['preds'][0][2] >= 0.7 and m1 is not None and m1.GetNumHeavyAtoms() <= 30:
                gate.append(rk == 1)
        ranks = np.array(ranks)
        out[enc] = dict(done=len(recs), errors=errs, sec_per_mol=float(np.mean(secs)) if secs else None,
                        hit1=float(np.mean(ranks == 1)) if len(ranks) else None,
                        hit5=float(np.mean(ranks <= 5)) if len(ranks) else None,
                        hit25=float(np.mean(ranks <= 25)) if len(ranks) else None,
                        mrr=float(np.mean(np.where(ranks <= 25, 1 / ranks, 0))) if len(ranks) else None,
                        gate_n=len(gate), gate_precision=float(np.mean(gate)) if gate else None)
    (ROOT / 'frigid_eval.json').write_text(json.dumps(out, indent=1))
    print('EVAL', json.dumps(out), flush=True)

last = 0
while any(p.poll() is None for p in procs.values()):
    time.sleep(60)
    if time.time() - last > 1800:
        last = time.time()
        try:
            evaluate()
        except Exception as e:
            print('eval failed', repr(e), flush=True)
        for enc in procs:
            print(enc, (ROOT / f'frigid_{enc}.log').read_text()[-400:], flush=True)
evaluate()
for enc in procs:
    print('==', enc, (ROOT / f'frigid_{enc}.log').read_text()[-3000:], flush=True)
shutil.rmtree(DS / 'wheels313', ignore_errors=True); shutil.rmtree(SITE, ignore_errors=True)
shutil.rmtree(ROOT / 'frigid_safes', ignore_errors=True); shutil.rmtree(DS, ignore_errors=True)
print('done', round((time.time() - T0) / 3600, 2), 'h')
