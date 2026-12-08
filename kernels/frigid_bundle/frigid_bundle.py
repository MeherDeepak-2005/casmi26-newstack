"""Versioned FRIGID bundle for code submissions (the heliosli/flyfish666 datasets are not versioned).
Output /kaggle/working/frigid_bundle: frigid_runner.py, DLM.ckpt, mist_nplib1.pt, mist_msg.pt (official coleygroup/MIST),
frigid_src.tar, safes.tar, patches.tar, wheels312.tar (cp312 builds of heliosli's wheels313 pins). No e1.ckpt (private, random)."""
import shutil, tarfile
from pathlib import Path
OUT = Path('/kaggle/working/frigid_bundle'); OUT.mkdir(parents=True, exist_ok=True)
src = next(p.parent for p in Path('/kaggle/input').rglob('frigid_runner.py') if (p.parent / 'DLM.ckpt').exists())
print('src', src, sorted(p.name for p in src.iterdir()))
for f in src.iterdir():
    if f.name in ('e1.ckpt', 'wheels313', 'wheels313.tar', 'mist-source', 'README_PUBLIC_DEMO.md'):
        continue
    if f.is_dir():
        with tarfile.open(OUT / (f.name + '.tar'), 'w') as t:
            t.add(f, arcname=f.name)
    else:
        shutil.copyfile(f, OUT / f.name)
for name, src_name in (('mist_nplib1.pt', 'mist_nplib1.pt'), ('mist_msg.pt', 'mist_massspecgym.pt')):
    p = next(p for p in Path('/kaggle/input').rglob(src_name) if 'mist_official' in str(p))
    shutil.copyfile(p, OUT / name)
w = next(p for p in Path('/kaggle/input').rglob('wheels312') if p.is_dir())
assert len(list(w.glob('*.whl'))) == 95, len(list(w.glob('*.whl')))
with tarfile.open(OUT / 'wheels312.tar', 'w') as t:
    t.add(w, arcname='wheels312')
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size)
