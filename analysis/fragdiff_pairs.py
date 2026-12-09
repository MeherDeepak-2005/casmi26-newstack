"""Build leader-vs-runner-up pairs from the frozen v66ag proxy lists, with the pre-registered A/B split."""
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack')); sys.path.insert(0, str(ROOT / 'analysis/proxy'))
import fragdiff  # noqa: E402
import score_proxy as S  # noqa: E402
RDLogger.DisableLog('rdApp.*')


def formula(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m else None


rows = []
for p in ('np250', 'vis400'):
    t = S.load_truth(p)
    sub = pd.read_csv(ROOT / f'runs/proxy_{p}/submission.csv', dtype=str, keep_default_na=False).set_index('molecule_id')
    for mid, tr in t.iterrows():
        g = [s for s in sub.smiles.get(mid, '').split(';') if s][:25]
        if len(g) < 2:
            continue
        keys = [S.scorer_key(s) for s in g[:2]]
        lab = 0 if keys[0] in tr.aliases else 1 if keys[1] in tr.aliases else -1
        rows.append(dict(panel=p, molecule_id=mid, cls=int(tr.cls), split=fragdiff.split_of(mid), leader=g[0],
                         challenger=g[1], same_formula=formula(g[0]) == formula(g[1]), label=lab))
df = pd.DataFrame(rows)
df.to_parquet(ROOT / 'analysis/out/fragdiff/pairs.parquet')
print(df.groupby(['split', 'same_formula', 'label']).size().unstack(fill_value=0))
