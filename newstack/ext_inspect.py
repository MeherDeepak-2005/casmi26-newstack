#!/usr/bin/env python3
"""Peek at every raw external source (schema, field names, value examples) before writing parsers.
  python newstack/ext_inspect.py /root/w/data/ext/raw > inspect.txt
"""
import collections, io, json, sys, zipfile
from pathlib import Path

R = Path(sys.argv[1])


def show(title, obj):
    print(f'\n===== {title}\n{obj}', flush=True)


def peek_parquet(path_or_buf, title):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path_or_buf)
    show(title, f'rows {pf.metadata.num_rows}\n{pf.schema_arrow}')
    t = pf.read_row_group(0).slice(0, 2).to_pylist()
    for r in t:
        print({k: (str(v)[:160]) for k, v in r.items()})
    cols = pf.schema_arrow.names
    small = [c for c in cols if any(s in c.lower() for s in ('adduct', 'instrument', 'ion', 'mode', 'library',
                                                               'source', 'collision', 'energy', 'level', 'polarity'))]
    if small:
        tab = pf.read(columns=small)
        for c in small:
            try:
                print(c, collections.Counter(map(str, tab.column(c).to_pylist())).most_common(12))
            except Exception as e:
                print(c, 'ERR', e)


def peek_text_records(lines, title, sep_blank=True, n=2):
    keys = collections.Counter()
    recs, cur = [], []
    for ln in lines:
        s = ln.strip()
        if (sep_blank and not s) or s == 'END IONS':
            if cur:
                recs.append(cur); cur = []
            continue
        cur.append(s)
        if ':' in s or '=' in s:
            k = s.split(':', 1)[0] if ':' in s else s.split('=', 1)[0]
            if not k.replace('.', '').replace(' ', '').isdigit():
                keys[k.strip().upper()] += 1
    if cur:
        recs.append(cur)
    show(title, f'records ~{len(recs)}\nkeys {keys.most_common(45)}')
    for r in recs[:n]:
        print('\n'.join(r[:40]))
        print('---')


if (R / 'msnlib_ms2.parquet').exists():
    peek_parquet(R / 'msnlib_ms2.parquet', 'MSnLib v8 MS2 parquet')

if (R / 'MultiMS2-0.0.1.zip').exists():
    z = zipfile.ZipFile(R / 'MultiMS2-0.0.1.zip')
    names = z.namelist()
    show('MultiMS2 zip', '\n'.join(f'{i.file_size:>12} {i.filename}' for i in z.infolist()[:80]))
    for n in names:
        if n.lower().endswith('.mgf'):
            peek_text_records(io.TextIOWrapper(z.open(n), errors='replace'), f'MultiMS2 {n}')

for p in sorted((R / 'msp').glob('*.msp')):
    with open(p, errors='replace') as f:
        peek_text_records(f, f'MSP {p.name}')

if (R / 'gnps_library.json').exists():
    with open(R / 'gnps_library.json') as f:
        d = json.load(f)
    show('GNPS library json', f'type {type(d).__name__} n {len(d)}')
    rows = d if isinstance(d, list) else d.get('spectra', d)
    print({k: str(v)[:120] for k, v in rows[0].items()})
    for k in ('library_membership', 'Library_Class', 'Ion_Mode', 'Instrument', 'Adduct', 'spectrum_status', 'Ion_Source', 'ms_level'):
        print(k, collections.Counter(str(r.get(k)) for r in rows).most_common(60 if k == 'library_membership' else 15))

if (R / 'tims_bench.zip').exists():
    try:
        z = zipfile.ZipFile(R / 'tims_bench.zip')
        show('TIMS-Bench zip', '\n'.join(f'{i.file_size:>14} {i.filename}' for i in z.infolist()))
        for i in z.infolist():
            if i.filename.endswith(('.parquet', '.pq')) and i.file_size < 3_000_000_000:
                peek_parquet(io.BytesIO(z.read(i.filename)), f'TIMS-Bench {i.filename}')
            elif i.filename.lower().endswith(('readme', 'readme.md', 'readme.txt')):
                show(i.filename, z.read(i.filename).decode(errors='replace')[:3000])
    except zipfile.BadZipFile:
        show('TIMS-Bench zip', 'incomplete (still downloading)')

g = R / 'gems'
for f in ('README.txt', 'manifest.csv', 'conversion_report.csv'):
    if (g / f).exists():
        show(f'GeMS {f}', (g / f).read_text(errors='replace')[:2500])
