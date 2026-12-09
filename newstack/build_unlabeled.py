#!/usr/bin/env python3
"""Phase 2: unlabeled real-spectrum pools + V1/V2 split file.

U_meta: TIMS-Bench public timsTOF feature runs (mzmine IIMN mgf) whose adduct is IIMN-annotated and in the 10 test
        adducts. NP enrichment = neutral mass from the annotated adduct has a LOTUS formula within 10 ppm.
        Near-duplicates (cosine > 0.95, precursor within 0.002) collapse to one representative.
U_ssl:  GeMS-A10 (no polarity, no adduct) plus TIMS-Bench features without an adduct annotation.
Leakage guard: U_meta neutral mass within 10 ppm of any V1/V2 molecule -> dropped; U_ssl precursor within 10 ppm of
        any of the 10 adduct m/z of any V1/V2 molecule -> dropped.

  python newstack/build_unlabeled.py --raw /root/w/data/ext/raw --train /root/w/data/train.parquet \
      --ext /root/w/data/ext --lotus newstack/out/lotus.json --workers 16
"""
import argparse, collections, glob, io, json, math, random, re, subprocess, sys, time, zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem import ION_OFFSETS, MONO  # noqa: E402
from ingest_external import iter_text_records, norm_adduct, chem_one  # noqa: E402

H_MASS = 1.00782503207
PPM = 10.0
TOP = 60


def formula_mass(f):
    m = 0.0
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        w = H_MASS if el == 'H' else MONO.get(el)
        if w is None:
            return None
        m += w * (int(n) if n else 1)
    return m


def within_ppm(sorted_arr, x, ppm=PPM):
    """Boolean mask: x within ppm of any value in sorted_arr."""
    x = np.asarray(x, dtype=np.float64)
    tol = x * ppm * 1e-6
    i = np.searchsorted(sorted_arr, x - tol)
    ok = i < len(sorted_arr)
    j = np.minimum(i, len(sorted_arr) - 1)
    return ok & (sorted_arr[j] <= x + tol)


def topk(mz, it, k=TOP):
    mz, it = np.asarray(mz, np.float32), np.asarray(it, np.float32)
    if len(mz) > k:
        o = np.argsort(it)[::-1][:k]
        o.sort()
        mz, it = mz[o], it[o]
    mx = it.max() if len(it) else 1.0
    return mz, it / (mx or 1.0)


def vec(mz, it):
    v = collections.defaultdict(float)
    for m, i in zip(mz, it):
        v[int(round(float(m) * 50))] += float(i)
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {b: x / n for b, x in v.items()}


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def gems_part(args):
    path, guard, out = args
    guard = np.asarray(guard)
    pm, mzs, its, n_raw, n_lt3, n_guard = [], [], [], 0, 0, 0
    p = subprocess.Popen(['zstd', '-dc', path], stdout=subprocess.PIPE)
    fh = io.BufferedReader(p.stdout, buffer_size=1 << 22)
    batch_pm, batch = [], []
    for _, h, pk in iter_text_records(fh, mgf=True):
        n_raw += 1
        if len(pk) < 3:
            n_lt3 += 1
            continue
        x = float(h.get('PEPMASS', '0').split()[0])
        if x <= 0:
            continue
        batch_pm.append(x); batch.append(pk)
    p.wait()
    bad = within_ppm(guard, np.array(batch_pm)) if batch_pm else np.zeros(0, bool)
    n_guard = int(bad.sum())
    L = sum(1 for b in bad if not b)
    MZ = np.zeros((L, TOP), np.float32); IT = np.zeros((L, TOP), np.float32); PM = np.zeros(L, np.float64)
    NP = np.zeros(L, np.int16)
    k = 0
    for x, pk, b in zip(batch_pm, batch, bad):
        if b:
            continue
        mz, it = topk([q[0] for q in pk], [q[1] for q in pk])
        MZ[k, :len(mz)] = mz; IT[k, :len(it)] = it; PM[k] = x; NP[k] = len(mz)
        k += 1
    np.savez(out, precursor_mz=PM, mz=MZ, intensity=IT, n_peaks=NP)
    return dict(part=Path(path).name, raw=n_raw, drop_lt3_peaks=n_lt3, drop_leak_guard=n_guard, kept=L,
                median_peaks=float(np.median(NP)) if L else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--ext', required=True)
    ap.add_argument('--lotus', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--v2', type=int, default=1500)
    ap.add_argument('--gems-parts', type=int, default=999)
    a = ap.parse_args()
    R, E = Path(a.raw), Path(a.ext)
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)

    # ---- splits: V1 = enveda-np-examples, V2 = random LOTUS-NP canonical ik14 (train + ext), seed 0 ----
    tc = pq.read_table(E / 'train_canon.parquet').to_pydict()
    tmap = dict(zip(tc['smiles'], tc['ik14']))
    lotus = json.loads(Path(a.lotus).read_text())
    lotus_canon = set(json.loads((E / 'lotus_canon.json').read_text()))
    tr = pq.read_table(a.train, columns=['ingest_lib', 'normalized_smiles']).to_pydict()
    v1, ik_smiles = set(), {}
    for lib, s in zip(tr['ingest_lib'], tr['normalized_smiles']):
        ik = tmap.get(s)
        if not ik:
            continue
        ik_smiles.setdefault(ik, s)
        if lib == 'enveda-np-examples':
            v1.add(ik)
    ex = pq.read_table(E / 'ext_spectra.parquet', columns=['inchikey14', 'normalized_smiles', 'is_np']).to_pydict()
    for ik, s in zip(ex['inchikey14'], ex['normalized_smiles']):
        ik_smiles.setdefault(ik, s)
    np_pool = sorted(k for k in ik_smiles if k in lotus_canon and k not in v1)
    random.seed(0)
    v2 = set(random.sample(np_pool, min(a.v2, len(np_pool))))
    (E / 'splits.json').write_text(json.dumps({'V1': sorted(v1), 'V2': sorted(v2),
                                               'note': 'V1 = enveda-np-examples; V2 = random LOTUS-NP canonical ik14 over train+ext, seed 0'}))
    log('V1', len(v1), 'V2', len(v2), 'NP pool', len(np_pool))
    with Pool(a.workers) as p:
        ch = p.map(chem_one, [ik_smiles[k] for k in sorted(v1 | v2)], chunksize=32)
    vmass = np.array(sorted(c[1] for c in ch if c))
    guard_ssl = np.array(sorted(m + o for m in vmass for o in ION_OFFSETS.values()))
    lot_mass = np.array(sorted(m for m in (formula_mass(v['f']) for v in lotus.values()) if m))
    log('guard masses', len(vmass), 'adduct m/z', len(guard_ssl), 'lotus masses', len(lot_mass))

    # ---- U_meta / U_ssl from TIMS-Bench feature runs ----
    z = zipfile.ZipFile(R / 'tims_bench.zip')
    feats = [n for n in z.namelist() if re.search(r'raw/mzmine/.*_iimn_fbmn\.mgf$', n)]
    rep = collections.OrderedDict()
    meta, ssl_tims = [], []
    for n in feats:
        ds = n.split('/')[2]
        c = rep.setdefault(ds, collections.Counter())
        for _, h, pk in iter_text_records(io.BytesIO(z.read(n)), mgf=True):
            c['features'] += 1
            if len(pk) < 3:
                c['drop_lt3_peaks'] += 1
                continue
            pmz = float(h.get('PEPMASS', '0').split()[0])
            add = norm_adduct(h.get('ADDUCT'))
            pol = (h.get('IONMODE') or '').lower()
            ce = h.get('COLLISION_ENERGY')
            mz, it = topk([q[0] for q in pk], [q[1] for q in pk])
            row = dict(dataset=ds, feature_id=h.get('FEATURE_ID'), precursor_mz=pmz, adduct=add, polarity=pol,
                       collision_energy=ce, ccs=h.get('CCS'), mz=mz, it=it)
            if add:
                c['adduct_annotated'] += 1
                row['neutral_mass'] = pmz - ION_OFFSETS[add]
                meta.append(row)
            elif h.get('ADDUCT'):
                c['adduct_not_in_10'] += 1
                ssl_tims.append(row)
            else:
                c['no_adduct'] += 1
                ssl_tims.append(row)
    log('tims features', sum(c['features'] for c in rep.values()), 'meta', len(meta), 'ssl', len(ssl_tims))

    nm = np.array([r['neutral_mass'] for r in meta])
    leak = within_ppm(vmass, nm) if len(nm) else np.zeros(0, bool)
    nphit = within_ppm(lot_mass, nm) if len(nm) else np.zeros(0, bool)
    meta_ok = []
    for r, lk, hit in zip(meta, leak, nphit):
        c = rep[r['dataset']]
        if lk:
            c['meta_drop_leak_guard'] += 1
            continue
        if not hit:
            c['meta_drop_no_lotus_mass'] += 1
            continue
        meta_ok.append(r)
    meta_ok.sort(key=lambda r: r['precursor_mz'])
    kept, vs = [], []
    for r in meta_ok:
        v = vec(r['mz'], r['it'])
        dup = False
        for q, qv in zip(reversed(kept[-50:]), reversed(vs[-50:])):
            if r['precursor_mz'] - q['precursor_mz'] > 0.002:
                break
            if q['adduct'] == r['adduct'] and cos(v, qv) > 0.95:
                dup = True
                break
        if dup:
            rep[r['dataset']]['meta_near_duplicate'] += 1
            continue
        kept.append(r); vs.append(v)
    ssl_pm = np.array([r['precursor_mz'] for r in ssl_tims])
    sleak = within_ppm(guard_ssl, ssl_pm) if len(ssl_pm) else np.zeros(0, bool)
    ssl_tims = [r for r, b in zip(ssl_tims, sleak) if not b]

    def to_table(rows, meta_cols):
        cols = {k: [r.get(k) for r in rows] for k in meta_cols}
        cols['ms2_mzs'] = [r['mz'].tolist() for r in rows]
        cols['ms2_normalized_intensities'] = [r['it'].tolist() for r in rows]
        return pa.table(cols)
    pq.write_table(to_table(kept, ['dataset', 'feature_id', 'precursor_mz', 'adduct', 'polarity', 'collision_energy',
                                   'ccs', 'neutral_mass']), E / 'u_meta.parquet')
    pq.write_table(to_table(ssl_tims, ['dataset', 'feature_id', 'precursor_mz', 'polarity', 'collision_energy', 'ccs']),
                   E / 'u_ssl_tims.parquet')
    log('U_meta kept', len(kept), 'U_ssl tims kept', len(ssl_tims))

    # ---- U_ssl from GeMS-A10 ----
    parts = sorted(glob.glob(str(R / 'gems/GeMS_A10.mgf.part-*.mgf.zst')))[:a.gems_parts]
    (E / 'u_ssl_gems').mkdir(exist_ok=True)
    jobs = [(pth, guard_ssl, str(E / 'u_ssl_gems' / (Path(pth).name.split('.mgf')[0] + Path(pth).name.split('.mgf')[1].replace('.', '_') + '.npz')))
            for pth in parts]
    with Pool(min(a.workers, len(jobs) or 1)) as p:
        gems = p.map(gems_part, jobs, chunksize=1)
    log('gems parts', len(gems), 'kept', sum(g['kept'] for g in gems))

    report = dict(
        splits=dict(V1=len(v1), V2=len(v2), np_pool=len(np_pool)),
        u_meta=dict(per_dataset={k: dict(v) for k, v in rep.items()}, kept=len(kept),
                    np_mass_hit_rate_before_filter=round(float(nphit.mean()), 3) if len(nphit) else None,
                    adduct_counts=collections.Counter(r['adduct'] for r in kept),
                    polarity_counts=collections.Counter(r['polarity'] for r in kept)),
        u_ssl=dict(tims_kept=len(ssl_tims), tims_leak_dropped=int(sleak.sum()),
                   gems_parts=gems, gems_kept=sum(g['kept'] for g in gems),
                   gems_raw=sum(g['raw'] for g in gems), gems_leak_dropped=sum(g['drop_leak_guard'] for g in gems)),
    )
    (E / 'unlabeled_report.json').write_text(json.dumps(report, indent=1, default=int))
    log(json.dumps({k: (v if k != 'u_ssl' else {kk: vv for kk, vv in v.items() if kk != 'gems_parts'}) for k, v in report.items() if k != 'u_meta'}))
    log('u_meta', report['u_meta']['kept'], report['u_meta']['adduct_counts'])


if __name__ == '__main__':
    main()
