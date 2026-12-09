"""HybridV2 inference: score a candidate SMILES list against one molecule's test spectra.

Mirrors train_v2.score_lists + spec2mol_r_losses_v2.calibrated_score, starting from raw parquet rows and SMILES.
The calibration weights and floors come from the checkpoint (fitted on V2 at training time).
"""
import numpy as np
import torch

import v2_common as V
import spec2mol_r_losses_v2 as LS
from hybrid_v2 import HybridV2, batch_from_store, graph_store


class HV2Scorer:
    def __init__(self, ckpt, device=None, max_spec=8):
        self.dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        c = ck['contract']
        if c['fp_sha'] != V.FP_KEEP_SHA256 or c['nb'] != V.NB or c['graph'] != V.GRAPH_CONTRACT:
            raise ValueError(f'checkpoint contract mismatch {c}')
        self.keep = V.load_fp_keep()
        self.net = HybridV2(**ck['cfg']).to(self.dev).eval()
        self.net.load_state_dict(ck['model'])
        self.calib = ck['calibration']
        self.max_spec = max_spec
        self.cache = {}

    def _mol(self, smi):
        if smi not in self.cache:
            f = V.featurize(smi, self.keep)
            self.cache[smi] = None if f is None else (f[0], f[1])
        return self.cache[smi]

    def _spectra(self, rows):
        X, L, P, A, CE, POL, INST = [], [], [], [], [], [], []
        for r in rows:
            p = V.pack_peaks(r['ms2_mzs'], r['ms2_normalized_intensities'], r['precursor_mz'])
            if p is None:
                continue
            ad = str(r['adduct'])
            X.append(p[0]); L.append(p[1]); P.append(float(r['precursor_mz']))
            A.append(V.ADDUCTS.index(ad) + 1 if ad in V.ADDUCTS else V.UNKNOWN_ADDUCT)
            CE.append(V.ce_value(r.get('collision_energy_ev')))
            mode = str(r.get('ionization_mode', '')).lower()
            POL.append(1.0 if (ad.endswith('+') or mode.startswith('pos')) and not ad.endswith('-') else -1.0)
            INST.append(V.instrument_code(r.get('instrument_type')))
            if len(X) >= self.max_spec:
                break
        if not X:
            return None
        d = self.dev
        ce = np.asarray(CE, np.float32)
        ce_known = torch.as_tensor(np.isfinite(ce).astype(np.float32), device=d)
        ce_t = torch.as_tensor(np.nan_to_num(ce, nan=0.0), device=d) * ce_known
        prec = torch.as_tensor(np.asarray(P, np.float32), device=d)
        l = torch.as_tensor(np.asarray(L, np.int64), device=d)
        meta = HybridV2.make_meta(prec, ce_t, ce_known, torch.as_tensor(np.asarray(POL, np.float32), device=d),
                                  torch.as_tensor(np.asarray(INST, np.int64), device=d), l)
        return dict(x=torch.as_tensor(np.stack(X), device=d), l=l, meta=meta,
                    add=torch.as_tensor(np.asarray(A, np.int64), device=d), ce=ce_t, ce_known=ce_known, prec=prec)

    @torch.inference_mode()
    def features(self, rows, smiles):
        """Per-candidate dict s1, s2, s_fp, s_peak (np arrays) and ok mask; None if no usable spectrum."""
        sb = self._spectra(rows)
        if sb is None:
            return None
        mols = [self._mol(s) for s in smiles]
        ok = np.array([m is not None for m in mols])
        out = {k: np.full(len(smiles), np.nan) for k in LS.FEATURES}
        if not ok.any():
            return out, ok
        good = [m for m in mols if m is not None]
        g = [m[0] for m in good]
        store = dict(atoms=np.concatenate([x.atoms for x in g]), bonds=np.concatenate([x.bonds for x in g]),
                     edges=np.concatenate([x.edges for x in g], 1),
                     atom_cnt=np.array([len(x.atoms) for x in g]), edge_cnt=np.array([x.edges.shape[1] for x in g]))
        st = graph_store(store, self.dev)
        fp = torch.as_tensor(np.unpackbits(np.stack([m[1] for m in good]), axis=1)[:, :V.NB], device=self.dev)
        net = self.net
        z1, z2, fl = net.encode_spectra(sb['x'], sb['l'], sb['meta'], sb['add'])
        hg = net.mol_backbone(batch_from_store(st, torch.arange(len(g), device=self.dev)))
        hf = net.fp_features(fp)
        cond = net.condition(sb['add'], sb['ce'], sb['ce_known'])
        e1, e2, e3 = net.mol_heads(hg[None], hf[None], cond[:, None])
        vals = dict(s1=(z1[:, None] * e1).sum(-1).mean(0),
                    s2=(z2[:, None] * e2).sum(-1).mean(0),
                    s_fp=LS.cont_tanimoto(torch.sigmoid(fl.float())[:, None], fp.float()[None]).mean(0),
                    s_peak=net.peak_score(e3, sb['x'], sb['l'], sb['prec'], sb['ce'], sb['ce_known'],
                                          sb['add']).mean(0))
        for k, v in vals.items():
            out[k][ok] = v.float().cpu().numpy()
        return out, ok

    def score(self, rows, smiles):
        """Calibrated score per candidate (higher = better); unreadable candidates get min - 1. None if no spectra."""
        r = self.features(rows, smiles)
        if r is None:
            return None
        f, ok = r
        if not ok.any():
            return np.zeros(len(smiles))
        valid = torch.as_tensor(ok)[None]
        feats = {k: torch.as_tensor(np.nan_to_num(f[k], nan=0.0))[None] for k in LS.FEATURES}
        s = LS.calibrated_score(feats, valid, self.calib['weights'], self.calib['floors'])[0].numpy()
        s[~ok] = s[ok].min() - 1.0
        return s
