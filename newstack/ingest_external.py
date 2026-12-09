#!/usr/bin/env python3
"""Phase 1: ingest real measured labeled spectra from external libraries into the train.parquet schema.

  python newstack/ingest_external.py --raw /root/w/data/ext/raw --train /root/w/data/train.parquet \
      --lotus newstack/out/lotus.json --out /root/w/data/ext --workers 16

Writes ext_spectra.parquet, ingest_report.json and spotcheck.txt into --out.
"""
import argparse, collections, hashlib, io, json, math, random, re, sys, time, zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem import ION_OFFSETS, identity  # noqa: E402

ADDUCTS = set(ION_OFFSETS)
ALIASES = {
    'M+H': '[M+H]+', 'M+NH4': '[M+NH4]+', 'M+H-H2O': '[M-H2O+H]+', 'M-H2O+H': '[M-H2O+H]+',
    'M+H-2H2O': '[M-2H2O+H]+', 'M-2H2O+H': '[M-2H2O+H]+', 'M+Na': '[M+Na]+', 'M+K': '[M+K]+',
    'M-H': '[M-H]-', 'M-H2O-H': '[M-H2O-H]-', 'M-H-H2O': '[M-H2O-H]-', 'M+FA-H': '[M+CH2O2-H]-',
    'M+FA': '[M+CH2O2-H]-', 'M+HCOO': '[M+CH2O2-H]-', 'M+CH2O2-H': '[M+CH2O2-H]-',
    'M+HCOOH-H': '[M+CH2O2-H]-', 'M+HCOO-': '[M+CH2O2-H]-', 'M+Cl': '[M+Cl]-',
    'M+H4N': '[M+NH4]+', 'M-HO': '[M-H2O+H]+', 'M-H3O2': '[M-2H2O+H]+', 'M+CH2O2': '[M+CH2O2-H]-',
    'M-H3O': '[M-H2O-H]-',
}
GNPS_EXCLUDE = re.compile(r'NIST|SUSPECT|PROPOGATED|PROPAGATED|BILE-ACID-MODIFICATIONS|MULTIPLEX-SYNTHESIS|'
                          r'^MASSBANK|^MONA$|^RESPECT$|^HMDB$|DEREPLICATOR|MASSQL|^BMDMS-NP$|^MSNLIB', re.I)
SOURCE_ORDER = ['msnlib', 'multims2', 'vaniya_np', 'plasma', 'gnps', 'tims_bench', 'bmdms_np']
PPM_MAX = 20.0


def norm_adduct(a):
    if not a:
        return None
    s = a.strip().replace(' ', '')
    if s in ADDUCTS:
        return s
    m = re.match(r'^\[(.+)\](\d*)([+-])$', s)
    core = m.group(1) if m else s.rstrip('+-') if not s.endswith(('COO-',)) else s
    return ALIASES.get(core)


def nce_to_ev(nce, mz):
    return nce * mz / 500.0


def parse_ce(text, mz, nce_default=False):
    """Returns (list of eV floats, units string)."""
    if text is None:
        return None, 'unknown'
    t = str(text).strip().strip('[]')
    if not t or t.lower() in ('none', 'nan', 'null'):
        return None, 'unknown'
    nce = nce_default or 'nce' in t.lower() or 'hcd' in t.lower()
    vals = [float(v) for v in re.findall(r'\d+(?:\.\d+)?', t)]
    if not vals:
        return None, 'unknown'
    if nce and mz:
        return [round(nce_to_ev(v, mz), 2) for v in vals], 'NCE'
    return vals, 'eV'


def rec(source, raw_file, loc, smiles, inchi, adduct_orig, pmz, mzs, its, ce_text, instrument, nce=False, lib=None,
        inchikey=None, mslevel=2, extra=None):
    return dict(source=source, raw_file=raw_file, loc=loc, smiles=smiles, inchi=inchi, adduct_orig=adduct_orig,
                precursor_mz=pmz, mzs=mzs, its=its, ce_text=ce_text, instrument=instrument, nce=nce, lib=lib,
                inchikey_raw=inchikey, mslevel=mslevel)


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------- parsers (each yields rec dicts; loc lets the spot-check re-read the raw record) ----------------

def parse_msnlib(path):
    t = pq.read_table(path, columns=['identifier', 'mzs', 'intensities', 'smiles', 'inchi', 'inchikey', 'adduct',
                                     'precursor_mz', 'collision_energy', 'spectype', 'mslevel', 'source_instrument'])
    d = t.to_pydict()
    same = {(d['inchikey'][i], d['adduct'][i], d['collision_energy'][i]) for i in range(t.num_rows)
            if d['spectype'][i] == 'SAME_ENERGY'}
    for i in range(t.num_rows):
        st = d['spectype'][i]
        if st == 'SAME_ENERGY':
            pass
        elif st == 'SINGLE_BEST_SCAN' and (d['inchikey'][i], d['adduct'][i], d['collision_energy'][i]) not in same:
            pass
        else:
            continue
        mz = [float(v) for v in d['mzs'][i].split(',') if v]
        it = [float(v) for v in d['intensities'][i].split(',') if v]
        yield rec('msnlib', Path(path).name, d['identifier'][i], d['smiles'][i], d['inchi'][i], d['adduct'][i],
                  d['precursor_mz'][i], mz, it, d['collision_energy'][i], d['source_instrument'][i], nce=True,
                  inchikey=d['inchikey'][i], mslevel=d['mslevel'][i])


def iter_text_records(fh, mgf):
    """Yields (byte_offset, header dict (upper keys), peaks list) from an MGF or MSP binary file handle."""
    off, hdr, peaks, start = 0, {}, [], None
    try:
        nxt = fh.tell()
    except (OSError, AttributeError):
        nxt = 0
    while True:
        pos = nxt
        raw = fh.readline()
        if not raw:
            break
        nxt += len(raw)
        s = raw.decode('utf-8', 'replace').strip()
        if mgf:
            if s == 'BEGIN IONS':
                hdr, peaks, start = {}, [], pos
                continue
            if s == 'END IONS':
                if start is not None:
                    yield start, hdr, peaks
                start = None
                continue
            if start is None:
                continue
        else:
            if not s:
                if start is not None and (hdr or peaks):
                    yield start, hdr, peaks
                hdr, peaks, start = {}, [], None
                continue
            if start is None:
                start = pos
        if s and (s[0].isdigit()):
            p = s.replace('\t', ' ').split()
            if len(p) >= 2:
                a, b = fnum(p[0]), fnum(p[1])
                if a is not None and b is not None:
                    peaks.append((a, b))
                    continue
        if mgf and '=' in s:
            k, v = s.split('=', 1)
            hdr[k.strip().upper()] = v.strip()
        elif not mgf and ':' in s:
            k, v = s.split(':', 1)
            hdr[k.strip().upper()] = v.strip()
    if not mgf and start is not None and (hdr or peaks):
        yield start, hdr, peaks


def parse_msp(path, source):
    with open(path, 'rb') as fh:
        for off, h, pk in iter_text_records(fh, mgf=False):
            pmz = fnum(h.get('PRECURSORMZ'))
            ce = h.get('COLLISIONENERGY')
            yield rec(source, Path(path).name, off, h.get('SMILES'), h.get('INCHI'), h.get('PRECURSORTYPE'), pmz,
                      [p[0] for p in pk], [p[1] for p in pk], ce, h.get('INSTRUMENTTYPE') or h.get('INSTRUMENT'),
                      nce=bool(ce and re.search(r'HCD|NCE', ce, re.I)), inchikey=h.get('INCHIKEY'))


def parse_multims2(path):
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.endswith('multims2_spectra.mgf'))
    fh = io.BytesIO(z.read(name))
    for off, h, pk in iter_text_records(fh, mgf=True):
        if h.get('FRAGMENTATION_METHOD', 'CID').upper() != 'CID':
            continue
        yield rec('multims2', name, off, h.get('SMILES'), h.get('INCHI'), h.get('ADDUCT'), fnum(h.get('PRECURSOR_MZ')),
                  [p[0] for p in pk], [p[1] for p in pk], h.get('COLLISION_ENERGY'), h.get('INSTRUMENT_NAME'),
                  inchikey=h.get('INCHIAUX'))


TIMS_LIBS = ('plasma_spikein_internal_lib', 'plant_natural_products_spikein_extracted', 'reframe_spikein_lib')
TIMS_LIB = 'tims/data_clean_tmp/library_spectra/all_sorted_library_spectra.parquet'


def _lst(v):
    return [float(x) for x in (v if isinstance(v, (list, tuple)) else json.loads(v))]


def parse_tims(R):
    """Only the timsTOF spike-in libraries; the nist23 rows of this file are never read (NIST is banned)."""
    import csv
    smap = json.loads((R / 'tims/data_clean_tmp/cache/inchikey_smiles_map.json').read_text())
    with open(R / 'tims/data_clean_tmp/library_spectra/reframe_smiles_list.csv', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('canonical_ikey') and row.get('smile'):
                smap.setdefault(row['canonical_ikey'], row['smile'])
    lot = Path(__file__).resolve().parent / 'out/lotus.json'
    s14 = {k[:14]: v for k, v in smap.items()}
    if lot.exists():
        for k, v in json.loads(lot.read_text()).items():
            if v.get('s'):
                s14.setdefault(k, v['s'])
    t = pq.read_table(R / TIMS_LIB, filters=[('ingest_lib', 'in', list(TIMS_LIBS))],
                      columns=['inchikey_2d', 'ingest_lib', 'instrument_type', 'normalized_adduct', 'normalized_mzs',
                               'normalized_intensities', 'precursor_mz', '__index_level_0__'])
    d = t.to_pydict()
    for i in range(t.num_rows):
        assert 'nist' not in d['ingest_lib'][i].lower()
        ik = d['inchikey_2d'][i] or ''
        smi = (smap.get(ik) or s14.get(ik[:14])) if ik else None
        mz, it = _lst(d['normalized_mzs'][i]), _lst(d['normalized_intensities'][i])
        yield rec('tims_bench', TIMS_LIB, d['__index_level_0__'][i], smi, None, d['normalized_adduct'][i],
                  fnum(d['precursor_mz'][i]), mz, it, None, 'timsTOF', lib=d['ingest_lib'][i], inchikey=ik)


def parse_gnps(path):
    with open(path, 'rb') as fh:
        for off, h, pk in iter_text_records(fh, mgf=True):
            lib = h.get('ORGANISM', '')
            name = h.get('NAME', '')
            add = name.rsplit(' ', 1)[-1] if ' ' in name else None
            yield rec('gnps', Path(path).name, off, h.get('SMILES'), h.get('INCHI'), add, fnum(h.get('PEPMASS', '').split()[0] if h.get('PEPMASS') else None),
                      [p[0] for p in pk], [p[1] for p in pk], None, h.get('SOURCE_INSTRUMENT'), lib=lib,
                      mslevel=int(fnum(h.get('MSLEVEL')) or 2))


# ---------------- chemistry in workers ----------------

def chem_one(smiles_or_inchi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    s = smiles_or_inchi
    try:
        mol = Chem.MolFromInchi(s) if s.startswith('InChI=') else Chem.MolFromSmiles(s)
        if mol is None:
            return None
        if Chem.GetFormalCharge(mol) != 0 or '.' in Chem.MolToSmiles(mol):
            return None
        smi = Chem.MolToSmiles(mol)
        ik = identity(smi)
        if ik is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return ik, Descriptors.ExactMolWt(mol), rdMolDescriptors.CalcMolFormula(mol), Chem.MolToSmiles(mol), \
            Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def chem_map(keys, workers):
    keys = sorted(set(k for k in keys if k))
    with Pool(workers) as p:
        out = p.map(chem_one, keys, chunksize=256)
    return dict(zip(keys, out))


# ---------------- dedup ----------------

def peak_hash(mz, it, k=20):
    o = np.argsort(it)[::-1][:k]
    return hashlib.md5(','.join(f'{v:.2f}' for v in sorted(np.round(np.asarray(mz)[o], 2))).encode()).hexdigest()[:16]


def binvec(mz, it, top=50):
    o = np.argsort(it)[::-1][:top]
    v = collections.defaultdict(float)
    for m, i in zip(np.asarray(mz)[o], np.asarray(it)[o]):
        v[int(round(m * 50))] += i
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {b: x / n for b, x in v.items()}


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def ce_key(ce):
    return None if not ce else float(np.mean(ce))


def ce_close(a, b):
    return a is None or b is None or abs(a - b) <= 2.0


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--lotus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--sources', default=','.join(SOURCE_ORDER))
    ap.add_argument('--tims-parquet', default=None, help='TIMS-Bench file after unpacking (added once inspected)')
    a = ap.parse_args()
    R, O = Path(a.raw), Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    want = a.sources.split(',')
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)

    gens = []
    if 'msnlib' in want and (R / 'msnlib_ms2.parquet').exists():
        gens.append(('msnlib', lambda: parse_msnlib(R / 'msnlib_ms2.parquet')))
    if 'multims2' in want and (R / 'MultiMS2-0.0.1.zip').exists():
        gens.append(('multims2', lambda: parse_multims2(R / 'MultiMS2-0.0.1.zip')))
    for f in sorted((R / 'msp').glob('*.msp')):
        src = 'vaniya_np' if 'Vaniya' in f.name else 'plasma' if 'PlaSMA' in f.name else 'bmdms_np' if 'bmdms' in f.name else None
        if src and src in want:
            gens.append((src, (lambda f=f, src=src: parse_msp(f, src))))
    if 'gnps' in want and (R / 'gnps_all_noprop.mgf').exists():
        gens.append(('gnps', lambda: parse_gnps(R / 'gnps_all_noprop.mgf')))
    if 'tims_bench' in want and (R / TIMS_LIB).exists():
        gens.append(('tims_bench', lambda: parse_tims(R)))

    rep = collections.OrderedDict()
    recs = []
    import pickle
    for gi, (src, g) in enumerate(gens):
        cache = O / f'parsed_{gi:02d}_{src}.pkl'
        if cache.exists():
            c0, rs = pickle.loads(cache.read_bytes())
            rep.setdefault(src, collections.Counter()).update(c0); recs.extend(rs)
            log(src, 'from cache', len(rs))
            continue
        n0 = len(recs)
        c = collections.Counter()
        for r in g():
            c['raw_records'] += 1
            if r['lib'] is not None:
                c['lib:' + (r['lib'] or '?')] += 1
                if GNPS_EXCLUDE.search(r['lib'] or ''):
                    c['drop_excluded_library'] += 1
                    continue
            if r['lib'] and 'NIST' in r['lib'].upper():
                c['drop_nist'] += 1
                continue
            if (r['mslevel'] or 2) != 2:
                c['drop_mslevel'] += 1
                continue
            r['adduct'] = norm_adduct(r['adduct_orig'])
            if r['adduct'] is None and r['adduct_orig'] is None and src == 'tims_bench':
                r['adduct'] = '?'
            if r['adduct'] is None:
                c['drop_adduct_not_in_10'] += 1
                continue
            r['struct_key'] = (r['smiles'] if r['smiles'] and r['smiles'] not in ('N/A', 'NA', ' ') else None) or \
                              (r['inchi'] if r['inchi'] and r['inchi'].startswith('InChI=') else None)
            if not r['struct_key']:
                c['drop_no_structure'] += 1
                continue
            if not r['precursor_mz']:
                c['drop_no_precursor'] += 1
                continue
            keep = [(m, i) for m, i in zip(r['mzs'], r['its']) if i > 0 and m > 0]
            if len(keep) < 3:
                c['drop_lt3_peaks'] += 1
                continue
            r['mzs'], r['its'] = [k[0] for k in keep], [k[1] for k in keep]
            recs.append(r)
        cache.write_bytes(pickle.dumps((c, recs[n0:]), protocol=5))
        rep.setdefault(src, collections.Counter()).update(c)
        log(src, dict(c.most_common(8)))

    log('chemistry for', len({r['struct_key'] for r in recs}), 'unique structures')
    cm = chem_map([r['struct_key'] for r in recs], a.workers)

    lotus = json.loads(Path(a.lotus).read_text())
    lotus_raw = set(lotus)
    lc_path = O / 'lotus_canon.json'
    if lc_path.exists():
        lotus_canon = set(json.loads(lc_path.read_text()))
    else:
        lm = chem_map([v['s'] for v in lotus.values() if v.get('s')], a.workers)
        lotus_canon = {v[0] for v in lm.values() if v}
        lc_path.write_text(json.dumps(sorted(lotus_canon)))
    log('lotus canonical', len(lotus_canon))

    kept0 = []
    for r in recs:
        c = rep[r['source']]
        ch = cm.get(r['struct_key'])
        if ch is None:
            c['drop_bad_or_charged_structure'] += 1
            continue
        ik, mass, formula, smi, ikraw = ch
        if r['adduct'] == '?':
            hits = [k for k, o in ION_OFFSETS.items() if abs(r['precursor_mz'] - mass - o) / (mass + o) * 1e6 <= 5.0]
            if len(hits) != 1:
                c['drop_unlabeled_adduct_no_unique_match'] += 1
                continue
            r['adduct'] = hits[0]
            r['adduct_orig'] = 'inferred:' + hits[0]
            c['adduct_inferred_unique_5ppm'] += 1
        theo = mass + ION_OFFSETS[r['adduct']]
        ppm = (r['precursor_mz'] - theo) / theo * 1e6
        if abs(ppm) > PPM_MAX:
            c['drop_ppm_gt20'] += 1
            continue
        ce, units = parse_ce(r['ce_text'], r['precursor_mz'], r['nce'])
        mx = max(r['its'])
        r.update(ik14=ik, ik14_raw=ikraw, formula=formula, nsmiles=smi, ppm=ppm, ce=ce, ce_units=units,
                 its=[v / mx for v in r['its']], is_np=(ik in lotus_canon or ikraw in lotus_raw))
        kept0.append(r)
    log('after QC', len(kept0))

    # train side: canonical ik14 for train structures that collide with ext structures
    tc_path = O / 'train_canon.parquet'
    if tc_path.exists():
        tc = pq.read_table(tc_path).to_pydict()
        tmap = dict(zip(tc['smiles'], tc['ik14']))
    else:
        smiles = set()
        for b in pq.ParquetFile(a.train).iter_batches(columns=['normalized_smiles'], batch_size=500000):
            smiles.update(b.column(0).to_pylist())
        log('train unique smiles', len(smiles))
        tm = chem_map(smiles, a.workers)
        tmap = {s: (v[0] if v else None) for s, v in tm.items()}
        pq.write_table(pa.table({'smiles': list(tmap), 'ik14': list(tmap.values())}), tc_path)
    train_ik = {v for v in tmap.values() if v}
    train_np = {v for v in train_ik if v in lotus_canon}
    ext_ik = {r['ik14'] for r in kept0}
    log('train canonical ik14', len(train_ik), 'NP', len(train_np))

    groups = collections.defaultdict(list)   # (ik14, adduct) -> [(prio, src, ce, hash, vec, rec|None)]
    nt = 0
    cols = ['normalized_smiles', 'adduct', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'ingest_lib']
    for b in pq.ParquetFile(a.train).iter_batches(columns=cols, batch_size=200000):
        d = b.to_pydict()
        for i in range(len(d['adduct'])):
            ik = tmap.get(d['normalized_smiles'][i])
            if ik in ext_ik:
                mz, it = d['ms2_mzs'][i], d['ms2_normalized_intensities'][i]
                if not mz:
                    continue
                groups[(ik, d['adduct'][i])].append((0, 'train:' + d['ingest_lib'][i], ce_key(d['collision_energy_ev'][i]),
                                                      peak_hash(mz, it), binvec(mz, it), None))
                nt += 1
    log('train reference spectra in ext groups', nt)
    order = {s: k + 1 for k, s in enumerate(SOURCE_ORDER)}
    for r in kept0:
        groups[(r['ik14'], r['adduct'])].append((order[r['source']], r['source'], ce_key(r['ce']),
                                                 peak_hash(r['mzs'], r['its']), binvec(r['mzs'], r['its']), r))
    coll = collections.Counter()
    final = []
    for key, lst in groups.items():
        lst.sort(key=lambda x: x[0])
        kept = []
        for prio, src, ce, h, v, r in lst:
            dup = None
            for kp, ks, kce, kh, kv in kept:
                if not ce_close(ce, kce):
                    continue
                if h == kh:
                    dup = (ks, 'hash'); break
                if cos(v, kv) > 0.98:
                    dup = (ks, 'cos>0.98'); break
            if dup and r is not None:
                tgt = dup[0] if dup[0].startswith('train:') or dup[0] != src else 'same-source'
                coll[(src, tgt, dup[1])] += 1
                rep[src]['dedup_dropped'] += 1
                continue
            kept.append((prio, src, ce, h, v))
            if r is not None:
                final.append(r)
    log('final ext spectra', len(final))

    out = {
        'ingest_lib': [f"ext_{r['source']}" for r in final], 'normalized_smiles': [r['nsmiles'] for r in final],
        'inchikey': [r['inchikey_raw'] for r in final], 'inchikey14': [r['ik14'] for r in final],
        'inchikey14_raw': [r['ik14_raw'] for r in final], 'molecular_formula': [r['formula'] for r in final],
        'ionization_mode': ['positive' if r['adduct'].endswith('+') else 'negative' for r in final],
        'instrument_type': [r['instrument'] for r in final], 'adduct': [r['adduct'] for r in final],
        'adduct_orig': [r['adduct_orig'] for r in final], 'precursor_mz': [float(r['precursor_mz']) for r in final],
        'precursor_error_ppm': [float(r['ppm']) for r in final], 'ms2_mzs': [r['mzs'] for r in final],
        'ms2_normalized_intensities': [r['its'] for r in final], 'num_peaks': [len(r['mzs']) for r in final],
        'collision_energy_ev': [r['ce'] for r in final], 'collision_energy_orig': [None if r['ce_text'] is None else str(r['ce_text']) for r in final],
        'collision_energy_orig_units': [r['ce_units'] for r in final], 'is_np': [bool(r['is_np']) for r in final],
        'source_library': [r['lib'] for r in final], 'raw_file': [r['raw_file'] for r in final],
        'raw_loc': [str(r['loc']) for r in final],
    }
    pq.write_table(pa.table(out), O / 'ext_spectra.parquet')

    per = collections.OrderedDict()
    for src in rep:
        rs = [r for r in final if r['source'] == src]
        iks = {r['ik14'] for r in rs}
        npk = {r['ik14'] for r in rs if r['is_np']}
        per[src] = dict(rep[src])
        per[src].update(kept_spectra=len(rs), kept_ik14=len(iks), kept_np_ik14=len(npk),
                        new_ik14_not_in_train=len(iks - train_ik), new_np_ik14_not_in_train=len(npk - train_ik),
                        np_spectra_share=round(sum(r['is_np'] for r in rs) / max(1, len(rs)), 3),
                        ppm_abs_median=round(float(np.median([abs(r['ppm']) for r in rs])), 2) if rs else None)
    all_np = train_np | {r['ik14'] for r in final if r['is_np']}
    report = dict(per_source=per, dedup_collisions=[dict(source=s, duplicate_of=t, rule=k, n=n) for (s, t, k), n in coll.most_common()],
                  totals=dict(ext_spectra=len(final), ext_ik14=len({r['ik14'] for r in final}),
                              ext_np_ik14=len({r['ik14'] for r in final if r['is_np']}),
                              train_np_ik14=len(train_np), union_np_ik14=len(all_np),
                              union_np_gate_22000=len(all_np) >= 22000))
    (O / 'ingest_report.json').write_text(json.dumps(report, indent=1))
    log(json.dumps(report['totals']))

    random.seed(0)
    picks = random.sample(final, min(20, len(final)))
    with open(O / 'spotcheck.txt', 'w') as f:
        for r in picks:
            f.write(spot(r, R) + '\n')
    log('done')


def spot(r, R):
    """Re-reads the raw record by its stored location and compares it with the ingested row."""
    lines = [f"### {r['source']} {r['raw_file']} loc={r['loc']} ik14={r['ik14']} np={r['is_np']} adduct={r['adduct']} "
             f"pmz={r['precursor_mz']} ppm={r['ppm']:.2f} ce_ev={r['ce']} peaks={len(r['mzs'])}"]
    if r['source'] == 'tims_bench':
        t = pq.read_table(R / TIMS_LIB, filters=[('__index_level_0__', '=', int(r['loc']))]).to_pylist()[0]
        mz, it = _lst(t['normalized_mzs']), _lst(t['normalized_intensities'])
        raw_hdr = f"RAW ik={t['inchikey_2d']} lib={t['ingest_lib']} adduct={t['normalized_adduct']} pmz={t['precursor_mz']}"
    elif r['source'] == 'msnlib':
        t = pq.read_table(R / 'msnlib_ms2.parquet', filters=[('identifier', '=', r['loc'])]).to_pylist()[0]
        mz = [float(v) for v in t['mzs'].split(',') if v]; it = [float(v) for v in t['intensities'].split(',') if v]
        raw_hdr = f"RAW smiles={t['smiles']} adduct={t['adduct']} pmz={t['precursor_mz']} ce={t['collision_energy']} spectype={t['spectype']}"
    else:
        if r['source'] == 'multims2':
            z = zipfile.ZipFile(R / 'MultiMS2-0.0.1.zip'); fh = io.BytesIO(z.read(r['raw_file']))
        elif r['source'] == 'gnps':
            fh = open(R / r['raw_file'], 'rb')
        else:
            fh = open(R / 'msp' / r['raw_file'], 'rb')
        fh.seek(int(r['loc']))
        mgf = r['source'] in ('gnps', 'multims2')
        block = []
        while True:
            raw = fh.readline()
            if not raw:
                break
            ln = raw.decode('utf-8', 'replace').strip()
            if mgf and ln == 'END IONS':
                break
            if not mgf and not ln:
                if block:
                    break
                continue
            block.append(ln)
        pk = [l.replace('\t', ' ').split() for l in block if l[:1].isdigit()]
        mz = [float(p[0]) for p in pk]; it = [float(p[1]) for p in pk]
        hk = [l for l in block if not l[:1].isdigit()]
        raw_hdr = 'RAW ' + ' | '.join(l for l in hk if re.match(r'(NAME|SMILES|PRECURSOR|PEPMASS|ADDUCT|COLLISION|INSTRUMENT|ORGANISM|Num)', l, re.I))[:600]
    keep = [(m, i) for m, i in zip(mz, it) if i > 0 and m > 0]
    mx = max(i for _, i in keep)
    ok_n = len(keep) == len(r['mzs'])
    ok_mz = ok_n and all(abs(a - b) < 1e-6 for (a, _), b in zip(keep, r['mzs']))
    ok_it = ok_n and all(abs(i / mx - b) < 1e-6 for (_, i), b in zip(keep, r['its']))
    lines += [raw_hdr, f"MATCH n_peaks={ok_n} mz={ok_mz} norm_int={ok_it}  first3 raw={keep[:3]} ingested={list(zip(r['mzs'][:3], [round(x, 4) for x in r['its'][:3]]))}"]
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
