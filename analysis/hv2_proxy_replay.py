"""Offline replay: leader-safe reorder of frozen v66ag proxy lists by HybridV2-A2 vs old Spec2Mol-R v1 (analysis only)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'newstack'))
from hv2_infer import HV2Scorer  # noqa: E402

W_TOP, W_MID, RRF_K = 0.25, 0.75, 3.0   # same as the base notebook overlay


def rrf_order(scores, weight, offset=RRF_K):
    n = len(scores)
    order = np.argsort(-np.asarray(scores, float), kind='stable')
    rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
    fused = 1.0 / (offset + np.arange(1, n + 1)) + weight / (offset + rank)
    return [int(i) for i in np.argsort(-fused, kind='stable')]


def leader_safe(scores):
    lead = rrf_order(scores, W_TOP)[0]
    return [lead] + [i for i in rrf_order(scores, W_MID) if i != lead]


class OldScorer:
    def __init__(self, d):
        self.m = {}
        for name in ('model', 'spectrum', 'features'):
            spec = importlib.util.spec_from_file_location('_s2m_' + name, d / f'spec2mol_r_{name}.py')
            self.m[name] = importlib.util.module_from_spec(spec); sys.modules[spec.name] = self.m[name]
            spec.loader.exec_module(self.m[name])
        ck = torch.load(d / 'spec2mol_r.pt', map_location='cpu', weights_only=True)
        self.net = self.m['model'].SpecMol(**ck['cfg']).eval(); self.net.load_state_dict(ck['model'])
        self.nb, self.cache = self.m['features'].NB, {}

    @torch.inference_mode()
    def score(self, rows, cands):
        feats = [self.m['spectrum'].spectrum(r['ms2_mzs'], r['ms2_normalized_intensities'], r['precursor_mz'],
                                             r['adduct'], r['ionization_mode'], r['collision_energy_ev']) for r in rows]
        feats = [f for f in feats if f is not None]
        if not feats:
            return None
        for s in cands:
            if s not in self.cache:
                self.cache[s] = self.m['features'].structure_fp(s)
        ok = np.array([self.cache[s] is not None for s in cands])
        if not ok.any():
            return None
        pk = torch.tensor(np.stack([f[0] for f in feats]).astype(np.float32))
        n = torch.tensor([f[1] for f in feats]); me = torch.tensor(np.stack([f[2] for f in feats]))
        ad = torch.tensor([f[3] for f in feats])
        z, logit = self.net.encode_spectra(pk, n, me, ad)
        z, logit = z.mean(0), logit.mean(0)
        F = torch.tensor(np.stack([self.cache[s] for s, k in zip(cands, ok) if k]).astype(np.float32))
        val = ((self.net.encode_molecules(F) @ z) / 0.1 + 2.0 * (F @ logit) / self.nb).numpy()
        out = np.full(len(cands), float(val.min()) - 1.0); out[ok] = val
        return out


def main(panel):
    torch.set_num_threads(8)
    te = pd.read_parquet(ROOT / f'analysis/proxy/out/{panel}/test.parquet')
    sub = pd.read_csv(ROOT / f'runs/proxy_{panel}/submission.csv', dtype=str, keep_default_na=False)
    scorers = dict(hv2=HV2Scorer(ROOT / 'runs/v2_abl/A2_peak_best.pt', device='cpu'),
                   s2m=OldScorer(ROOT / 'runs/spec2mol_r_v1/casmi26-spec2mol-r'))
    groups = {m: g.to_dict('records') for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    outs = {k: {} for k in scorers}
    rep = {k: dict(changed=0, changed_top1=0, scored=0) for k in scorers}
    for i, (mid, sm) in enumerate(zip(sub.molecule_id, sub.smiles)):
        cands = sm.split(';')
        for k, sc in scorers.items():
            s = sc.score(groups.get(mid, []), cands) if mid in groups else None
            new = cands if s is None else [cands[j] for j in leader_safe(s)]
            outs[k][mid] = ';'.join(new)
            rep[k]['scored'] += s is not None
            rep[k]['changed'] += new != cands; rep[k]['changed_top1'] += new[0] != cands[0]
        if i % 50 == 0:
            print(panel, i, flush=True)
    od = ROOT / 'analysis/out/hv2_proxy'
    for k in scorers:
        f = sub.copy(); f['smiles'] = [outs[k][m] for m in f.molecule_id]
        f.to_csv(od / f'{panel}_{k}.csv', index=False)
    json.dump(rep, open(od / f'{panel}_report.json', 'w'), indent=1)
    print(panel, json.dumps(rep))


if __name__ == '__main__':
    main(sys.argv[1])
