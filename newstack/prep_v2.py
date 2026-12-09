#!/usr/bin/env python3
"""Phase 4 data prep: train.parquet + ext_spectra.parquet -> prepared_v2.pt (molecules, spectra, splits, tiers, pools).

Fixes applied at training-input time:
  * BMDMS-NP: precursor m/z replaced by the exact theoretical m/z from (canonical SMILES, adduct).
  * TIMS-Bench REFRAME / plant spike-ins: inferred adducts must match the source run polarity (all positive runs);
    mismatched rows are dropped.
Sampler tiers by unique ik14: 0 = LOTUS NP, 1 = non-LOTUS NP-like (COCONUT member or Ertl NP score > 0), 2 = general.

  python newstack/prep_v2.py --train /root/w/data/train.parquet --ext /root/w/data/ext --out /root/w/v2 --workers 16
"""
import argparse
import collections
import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as V  # noqa: E402
from chem import ION_OFFSETS  # noqa: E402

CAPS = {'e180': 6, 'v1': 64, 'other': 10, 'ext': 6}
LIBS = ['enveda-180', 'pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'drug_plus',
        'enveda-np-examples', 'masaryk', 'ext_bmdms_np', 'ext_multims2', 'ext_gnps', 'ext_plasma', 'ext_msnlib',
        'ext_vaniya_np', 'ext_tims_bench']
SEED = 20261209
_KEEP = None


def _feat(item):
    global _KEEP
    if _KEEP is None:
        _KEEP = V.load_fp_keep()
    key, smi = item
    return key, V.featurize(smi, _KEEP)


def _exact_mass(smi, cache={}):
    if smi not in cache:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            Chem.RemoveStereochemistry(m)
        cache[smi] = float(Descriptors.ExactMolWt(m)) if m is not None else None
    return cache[smi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--ext', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit-mols', type=int, default=0, help='debug: keep only the first N canonical keys')
    ap.add_argument('--eval-list', type=int, default=64)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = collections.Counter()

    def log(*x):
        print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)

    keep = V.load_fp_keep()
    a.ext.mkdir(parents=True, exist_ok=True)
    frozen = a.ext / 'fp_keep_idx.npy'
    if not frozen.exists():
        shutil.copy(V.FP_KEEP_PATH, frozen)
    V.load_fp_keep(frozen)

    splits = json.loads((a.ext / 'splits.json').read_text())
    V1, V2 = set(splits['V1']), set(splits['V2'])
    lotus = set(json.loads((a.ext / 'lotus_canon.json').read_text()))
    coconut = set(json.loads((Path(__file__).resolve().parent / 'coconut_train_ik14.json').read_text()))
    canon = {r['smiles']: r['ik14'] for r in pq.read_table(a.ext / 'train_canon.parquet').to_pylist()}

    smiles_of, counts = {}, collections.Counter()
    X, L, PREC, ADD, CE, POL, INST, SRC, KEY, W = ([] for _ in range(10))

    def add_row(key, smi, lib, adduct, prec, mzs, ints, ce, inst, mode):
        cls = 'v1' if lib == 'enveda-np-examples' else 'e180' if lib == 'enveda-180' else \
            'ext' if lib.startswith('ext_') else 'other'
        if counts[(key, cls)] >= CAPS[cls]:
            rep['capped'] += 1
            return
        p = V.pack_peaks(mzs, ints, prec)
        if p is None:
            rep['lt3_peaks'] += 1
            return
        counts[(key, cls)] += 1
        smiles_of.setdefault(key, smi)
        X.append(p[0]); L.append(p[1]); PREC.append(prec); ADD.append(V.ADDUCTS.index(adduct) + 1)
        CE.append(V.ce_value(ce)); INST.append(V.instrument_code(inst)); SRC.append(LIBS.index(lib))
        POL.append(1 if adduct.endswith('+') else -1); KEY.append(key); W.append(V.ADDUCT_WEIGHT.get(adduct, 1.0))

    cols = ['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'instrument_type', 'ingest_lib',
            'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
    for rb in pq.ParquetFile(a.train).iter_batches(batch_size=65536, columns=cols):
        d = rb.to_pydict()
        for j in range(rb.num_rows):
            smi, ad = d['normalized_smiles'][j], d['adduct'][j]
            key = canon.get(smi) if smi else None
            if not key or ad not in ION_OFFSETS:
                rep['train_no_key_or_adduct'] += 1
                continue
            add_row(key, smi, d['ingest_lib'][j], ad, d['precursor_mz'][j], d['ms2_mzs'][j],
                    d['ms2_normalized_intensities'][j], d['collision_energy_ev'][j], d['instrument_type'][j],
                    d['ionization_mode'][j])
        log('train scan', len(KEY), 'spectra', len(smiles_of), 'molecules')

    e = pq.read_table(a.ext / 'ext_spectra.parquet', columns=cols + ['adduct_orig', 'source_library']).to_pydict()
    for j in range(len(e['inchikey14'])):
        key, smi, lib, ad = e['inchikey14'][j], e['normalized_smiles'][j], e['ingest_lib'][j], e['adduct'][j]
        prec = e['precursor_mz'][j]
        src = e['source_library'][j]
        if str(e['adduct_orig'][j] or '').startswith('inferred') and src in V.SPIKEIN_RUN_POLARITY:
            want = '+' if V.SPIKEIN_RUN_POLARITY[src] == 'positive' else '-'
            if not ad.endswith(want):
                rep['tims_inferred_polarity_mismatch_dropped'] += 1
                continue
            rep['tims_inferred_polarity_ok'] += 1
        if lib == 'ext_bmdms_np':
            m = _exact_mass(smi)
            if m is None:
                rep['bmdms_bad_smiles'] += 1
                continue
            exact = m + ION_OFFSETS[ad]
            rep['bmdms_precursor_replaced'] += 1
            rep['bmdms_abs_shift_ppm_x100_sum'] += int(abs(exact - prec) / exact * 1e8)
            prec = exact
        add_row(key, smi, lib, ad, prec, e['ms2_mzs'][j], e['ms2_normalized_intensities'][j],
                e['collision_energy_ev'][j], e['instrument_type'][j], e['ionization_mode'][j])
    log('ext added; total', len(KEY), 'spectra', len(smiles_of), 'molecules')

    keys = sorted(smiles_of)
    if a.limit_mols:
        rng0 = np.random.default_rng(SEED)
        must = [k for k in keys if k in V1 or k in V2]
        rest = [k for k in keys if k not in V1 and k not in V2]
        keys = sorted(set(must) | set(rng0.choice(rest, min(a.limit_mols, len(rest)), replace=False).tolist()))
    with Pool(a.workers) as pool:
        feats = dict(pool.imap(_feat, [(k, smiles_of[k]) for k in keys], chunksize=256))
    good = [k for k in keys if feats[k] is not None]
    rep['featurize_failed'] = len(keys) - len(good)
    log('featurized', len(good), 'of', len(keys))
    kid = {k: i for i, k in enumerate(good)}

    sel = np.array([kid.get(k, -1) for k in KEY], np.int64)
    ok = sel >= 0
    spec = dict(x=np.stack(X)[ok], l=np.asarray(L, np.int16)[ok], prec=np.asarray(PREC, np.float32)[ok],
                add=np.asarray(ADD, np.int8)[ok], ce=np.asarray(CE, np.float32)[ok], pol=np.asarray(POL, np.int8)[ok],
                inst=np.asarray(INST, np.int8)[ok], src=np.asarray(SRC, np.int8)[ok], mol=sel[ok],
                w=np.asarray(W, np.float32)[ok])
    del X
    order = np.argsort(spec['mol'], kind='stable')
    spec = {k: v[order] for k, v in spec.items()}
    n = len(good)
    cnt = np.bincount(spec['mol'], minlength=n)
    off = np.r_[0, np.cumsum(cnt)[:-1]]

    graphs = [feats[k][0] for k in good]
    mols = dict(keys=good, smiles=[smiles_of[k] for k in good], formula=[feats[k][2] for k in good],
                mass=np.array([feats[k][3] for k in good]), np_score=np.array([feats[k][4] for k in good], np.float32),
                fp=np.stack([feats[k][1] for k in good]), lotus=np.array([k in lotus for k in good]),
                coconut=np.array([k in coconut for k in good]), spec_off=off, spec_cnt=cnt,
                atoms=np.concatenate([g.atoms for g in graphs]).astype(np.float16),
                edges=np.concatenate([g.edges for g in graphs], 1).astype(np.int32),
                bonds=np.concatenate([g.bonds for g in graphs]).astype(np.float16),
                atom_cnt=np.array([len(g.atoms) for g in graphs]), edge_cnt=np.array([g.edges.shape[1] for g in graphs]))
    nps = np.nan_to_num(mols['np_score'], nan=-99)
    tier = np.where(mols['lotus'], 0, np.where(mols['coconut'] | (nps > 0.0), 1, 2)).astype(np.int8)
    mols['tier'] = tier

    is_v1 = np.array([k in V1 for k in good])
    is_v2 = np.array([k in V2 for k in good])
    has = cnt > 0
    train_ids = np.where(has & ~is_v1 & ~is_v2 & (mols['atom_cnt'] <= 256))[0]
    v1_ids, v2_ids = np.where(is_v1 & has)[0], np.where(is_v2 & has)[0]

    by_form = collections.defaultdict(list)
    for i in train_ids:
        by_form[mols['formula'][i]].append(int(i))
    by_form = {f: np.asarray(v, np.int64) for f, v in by_form.items()}
    rng = np.random.default_rng(SEED)
    pool_ids = np.where(~is_v1)[0]
    pmass = mols['mass'][pool_ids]
    po = np.argsort(pmass, kind='stable')
    pool_sorted, pmass_sorted = pool_ids[po], pmass[po]
    all_form = collections.defaultdict(list)
    for i in pool_ids:
        all_form[mols['formula'][i]].append(int(i))
    v2_lists = {}
    for i in v2_ids:
        same = [j for j in all_form[mols['formula'][i]] if j != i]
        if len(same) > a.eval_list - 1:
            same = rng.choice(same, a.eval_list - 1, replace=False).tolist()
        p = int(np.searchsorted(pmass_sorted, mols['mass'][i]))
        near = pool_sorted[max(0, p - a.eval_list):p + a.eval_list]
        near = near[np.argsort(np.abs(mols['mass'][near] - mols['mass'][i]), kind='stable')]
        cand, seen = [int(i)], {int(i)}
        for j in list(same) + near.tolist():
            if j not in seen:
                seen.add(j); cand.append(int(j))
            if len(cand) >= a.eval_list:
                break
        v2_lists[int(i)] = np.asarray(cand, np.int64)

    nl = ~mols['lotus']
    tr = np.zeros(n, bool); tr[train_ids] = True
    report = dict(
        fixes={k: v for k, v in rep.items()},
        bmdms_mean_abs_shift_ppm=rep['bmdms_abs_shift_ppm_x100_sum'] / 100 / max(rep['bmdms_precursor_replaced'], 1),
        molecules=n, spectra=int(len(spec['mol'])), train_molecules=int(len(train_ids)),
        v1_molecules=int(len(v1_ids)), v2_molecules=int(len(v2_ids)),
        np_likeness=dict(
            scored=int(np.isfinite(mols['np_score']).sum()),
            non_lotus_total=int(nl.sum()),
            non_lotus_np_score_gt_0=int((nl & (nps > 0.0)).sum()),
            non_lotus_np_score_gt_0_5=int((nl & (nps > 0.5)).sum()),
            non_lotus_coconut=int((nl & mols['coconut']).sum()),
            non_lotus_coconut_or_gt_0=int((nl & (mols['coconut'] | (nps > 0.0))).sum()),
            lotus_median_np_score=float(np.nanmedian(mols['np_score'][mols['lotus']])),
            non_lotus_median_np_score=float(np.nanmedian(mols['np_score'][nl]))),
        tiers_train={f'tier{t}': int(((tier == t) & tr).sum()) for t in range(3)},
        sampler_mix={'tier0_lotus': 0.40, 'tier1_np_like': 0.35, 'tier2_general': 0.25},
        spectra_per_source={LIBS[s]: int(c) for s, c in zip(*np.unique(spec['src'], return_counts=True))},
        adduct_spectra={V.ADDUCTS[ad - 1]: int(c) for ad, c in zip(*np.unique(spec['add'], return_counts=True))},
        same_formula_groups=len(by_form),
        train_with_ge31_same_formula=int(sum(len(by_form[mols['formula'][i]]) > 31 for i in train_ids)),
        v2_list_median=float(np.median([len(v) for v in v2_lists.values()])) if v2_lists else 0,
        fp_keep_sha256=V.FP_KEEP_SHA256, graph_contract=V.GRAPH_CONTRACT, seconds=round(time.time() - t0))
    torch.save(dict(mols=mols, spec=spec, train_ids=train_ids, v1_ids=v1_ids, v2_ids=v2_ids, by_form=by_form,
                    v2_lists=v2_lists, report=report, contract=dict(nb=V.NB, maxp=V.MAXP, graph=V.GRAPH_CONTRACT,
                                                                    fp_sha=V.FP_KEEP_SHA256)),
               a.out / 'prepared_v2.pt', pickle_protocol=4)
    (a.out / 'prep_report.json').write_text(json.dumps(report, indent=1))
    log(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
