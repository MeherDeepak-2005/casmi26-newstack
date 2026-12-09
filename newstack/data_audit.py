#!/usr/bin/env python3
"""Phase 3 data-quality gate: collinearity, interdependency, effective dimension, discriminative power, spectra
coverage, label balance and the spectrum-blind shortcut audit. Writes audit.json and fp_keep_idx.npy.

  python newstack/data_audit.py --train /root/w/data/train.parquet --ext /root/w/data/ext --workers 16
"""
import argparse, collections, json, math, random, re, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unlabeled import formula_mass  # noqa: E402

NB2, NB3, NBM = 2048, 1024, 167
NB = NB2 + NB3 + NBM
BLOCKS = {'morgan_r2': (0, NB2), 'morgan_r3': (NB2, NB2 + NB3), 'maccs': (NB2 + NB3, NB)}
ELEMS = ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
_G = {}


def fp_one(smiles):
    """Same featurisation as kernels/nnboost_graph/src/spec2mol_r_features.py (stereo removed, r2 2048, r3 1024, MACCS)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    if not _G:
        _G['g2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB2)
        _G['g3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=NB3)
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        b = np.zeros(NBM, np.uint8)
        for i in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            b[i] = 1
        fp = np.concatenate([_G['g2'].GetFingerprintAsNumPy(mol).astype(np.uint8),
                             _G['g3'].GetFingerprintAsNumPy(mol).astype(np.uint8), b])
        extra = np.array([rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
                          rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
                          rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
                          rdMolDescriptors.CalcNumAtomStereoCenters(mol), Descriptors.TPSA(mol),
                          rdMolDescriptors.CalcNumBridgeheadAtoms(mol), rdMolDescriptors.CalcNumSpiroAtoms(mol)],
                         np.float32)
        return np.packbits(fp), extra, rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return None


def fps_for(smiles, workers):
    with Pool(workers) as p:
        out = p.map(fp_one, smiles, chunksize=256)
    return out


def unpack(rows):
    return np.unpackbits(np.stack(rows), axis=1)[:, :NB]


def elem_counts(f):
    c = dict.fromkeys(ELEMS, 0)
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        if el in c:
            c[el] += int(n) if n else 1
    v = [c[e] for e in ELEMS]
    dbe = c['C'] - (c['H'] + c['F'] + c['Cl'] + c['Br'] + c['I']) / 2 + c['N'] / 2 + 1
    return v + [dbe, sum(v) - c['H']]


def phi_matrix(X):
    X = X.astype(np.float32)
    n = len(X)
    p = X.mean(0)
    cov = (X.T @ X) / n - np.outer(p, p)
    sd = np.sqrt(np.clip(p * (1 - p), 1e-12, None))
    return cov / np.outer(sd, sd), p, (X.T @ X) / n


def eff_dim(X):
    Xc = X.astype(np.float32) - X.mean(0, dtype=np.float32)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s ** 2
    lam = lam[lam > 1e-9]
    w = lam / lam.sum()
    cum = np.cumsum(w)
    return dict(participation_ratio=round(float(lam.sum() ** 2 / (lam ** 2).sum()), 1),
                entropy_rank=round(float(np.exp(-(w * np.log(w)).sum())), 1),
                dims_90=int(np.searchsorted(cum, 0.90) + 1), dims_99=int(np.searchsorted(cum, 0.99) + 1),
                n=len(X))


def mi_from(p_i, p_j, p_ij):
    """MI (nats) between binary variables from marginals and joint P(1,1); vectorised over matrices."""
    eps = 1e-12
    p11 = p_ij
    p10 = p_i[:, None] - p11
    p01 = p_j[None, :] - p11
    p00 = 1 - p11 - p10 - p01
    tot = 0
    for pxy, px, py in ((p11, p_i[:, None], p_j[None, :]), (p10, p_i[:, None], 1 - p_j[None, :]),
                        (p01, 1 - p_i[:, None], p_j[None, :]), (p00, 1 - p_i[:, None], 1 - p_j[None, :])):
        pxy = np.clip(pxy, eps, None)
        tot = tot + pxy * np.log(pxy / np.clip(px * py, eps, None))
    return tot


def list_stats(F):
    """F: candidates x bits (uint8). Active-union varying fraction, mean pairwise Tanimoto, within-list PR."""
    act = F.any(0)
    var = act & ~F.all(0)
    inter = F.astype(np.float32) @ F.T.astype(np.float32)
    cnt = F.sum(1).astype(np.float32)
    tan = inter / np.clip(cnt[:, None] + cnt[None, :] - inter, 1, None)
    iu = np.triu_indices(len(F), 1)
    Xc = F[:, act].astype(np.float32) - F[:, act].mean(0)
    s = np.linalg.svd(Xc, compute_uv=False) ** 2 if act.sum() else np.zeros(1)
    pr = float(s.sum() ** 2 / (s ** 2).sum()) if s.sum() > 0 else 0.0
    return float(var.sum() / max(1, act.sum())), float(tan[iu].mean()), pr


def build_v3(queries, lib, lib_fps_rd, rules, ident, parents=10, cap=48):
    """Masked 1-edit pools: parents = nearest non-truth library structures; siblings = mass-matched 1-edit analogs."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pools = []
    for key, smi in queries:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        m_t = Descriptors.ExactMolWt(mol)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), lib_fps_rd))
        cands, used = {key: smi}, 0
        for i in np.argsort(-sims)[:parents * 3]:
            if used >= parents or len(cands) >= cap:
                break
            pk, ps = lib[i]
            if pk == key:
                continue
            pm = Chem.MolFromSmiles(ps)
            if pm is None:
                continue
            used += 1
            for path in rules.edit_paths(m_t - Descriptors.ExactMolWt(pm), 0.003, max_steps=1):
                try:
                    prods = rules.generate(ps, path)
                except Exception:
                    continue
                for q in prods:
                    k = ident(q)
                    if k and k not in cands:
                        cands[k] = q
        if len(cands) >= 3:
            pools.append((key, list(cands.items())[:cap]))
    return pools


def v3_worker(args):
    chunk, lib_keys, lib_smis, rules_path = args
    import importlib.util
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from chem import identity
    spec = importlib.util.spec_from_file_location('analog_gen', rules_path)
    rules = importlib.util.module_from_spec(spec)
    sys.modules['analog_gen'] = rules
    spec.loader.exec_module(rules)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in lib_smis]
    return build_v3(chunk, list(zip(lib_keys, lib_smis)), fps, rules, identity)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--ext', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--sample', type=int, default=120000)
    ap.add_argument('--v3', type=int, default=600)
    ap.add_argument('--rules', default=str(Path(__file__).resolve().parent / 'analog_gen.py'))
    a = ap.parse_args()
    E = Path(a.ext)
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)
    rng = np.random.default_rng(0)
    random.seed(0)

    tc = pq.read_table(E / 'train_canon.parquet').to_pydict()
    tmap = dict(zip(tc['smiles'], tc['ik14']))
    lotus_canon = set(json.loads((E / 'lotus_canon.json').read_text()))
    splits = json.loads((E / 'splits.json').read_text())
    V1, V2 = set(splits['V1']), set(splits['V2'])
    if (E / 'audit_ckpt.pkl').exists():
        import pickle
        c = pickle.loads((E / 'audit_ckpt.pkl').read_bytes())
        log('resuming from checkpoint (sections 1-2 done)')
        return section3(a, E, log, rng, c['keys'], c['packed'], c['extra'], c['formula'], c['kept'], c['audit'],
                        c['smi_of'], lotus_canon, V1, V2, c['tr'], c['ex'], t0)

    # ---- structures and spectra tables ----
    cols = ['ingest_lib', 'normalized_smiles', 'adduct', 'collision_energy_ev', 'instrument_type', 'num_peaks',
            'ionization_mode']
    tr = pq.read_table(a.train, columns=cols).to_pydict()
    tr['ik'] = [tmap.get(s) for s in tr['normalized_smiles']]
    ex = pq.read_table(E / 'ext_spectra.parquet', columns=cols + ['inchikey14']).to_pydict()
    ex['ik'] = ex['inchikey14']
    smi_of, src_of = {}, {}
    for d, tag in ((tr, 'train'), (ex, 'ext')):
        for ik, s in zip(d['ik'], d['normalized_smiles']):
            if ik and ik not in smi_of:
                smi_of[ik] = s; src_of[ik] = tag
    keys = sorted(smi_of)
    log('unique structures', len(keys), 'train-only', sum(v == 'train' for v in src_of.values()))
    res = fps_for([smi_of[k] for k in keys], a.workers)
    ok = [i for i, r in enumerate(res) if r is not None]
    keys = [keys[i] for i in ok]
    packed = [res[i][0] for i in ok]
    extra = np.stack([res[i][1] for i in ok])
    formula = [res[i][2] for i in ok]
    is_np = np.array([k in lotus_canon for k in keys])
    is_train = np.array([src_of[k] == 'train' for k in keys])
    kidx = {k: i for i, k in enumerate(keys)}
    log('fingerprints', len(keys), 'NP', int(is_np.sum()))

    samp = rng.choice(len(keys), min(a.sample, len(keys)), replace=False)
    X = unpack([packed[i] for i in samp])
    audit = collections.OrderedDict()

    # ---- 1. collinearity / redundancy ----
    phi, p, pij = phi_matrix(X)
    const = (p < 0.001) | (p > 0.999)
    np.fill_diagonal(phi, 0)
    nonc = ~const
    aphi = np.abs(np.nan_to_num(phi)) * np.outer(nonc, nonc)
    iu = np.triu_indices(NB, 1)
    pairs95 = int((aphi[iu] >= 0.95).sum()); pairs80 = int((aphi[iu] >= 0.8).sum())
    cross = {}
    for bn, (s0, s1) in BLOCKS.items():
        for an, (r0, r1) in BLOCKS.items():
            if an >= bn:
                continue
            m = aphi[s0:s1, r0:r1].max(1)[nonc[s0:s1]]
            cross[f'{bn}_vs_{an}'] = dict(frac_ge_080=round(float((m >= 0.8).mean()), 3),
                                          frac_ge_095=round(float((m >= 0.95).mean()), 3))
    keep = list(np.where(nonc)[0])
    order = sorted(keep, key=lambda j: -min(p[j], 1 - p[j]))
    kept, dropped = [], set()
    for j in order:
        if j in dropped:
            continue
        kept.append(j)
        dropped.update(np.where(aphi[j] >= 0.95)[0].tolist())
    kept = np.array(sorted(kept))
    np.save(E / 'fp_keep_idx.npy', kept)
    Xk = X[:, kept]
    phik = np.abs(np.nan_to_num(phi_matrix(Xk)[0])); np.fill_diagonal(phik, 0)
    np_idx = np.where(is_np[samp])[0]
    tr_idx = np.where(is_train[samp])[0]
    audit['collinearity'] = dict(
        n_molecules_sampled=len(samp), constant_bits=int(const.sum()), nonconstant_bits=int(nonc.sum()),
        pairs_abs_phi_ge_095=pairs95, pairs_abs_phi_ge_080=pairs80, cross_block=cross,
        pruned_keep_bits=len(kept), max_abs_phi_after_prune=round(float(phik.max()), 4),
        eff_dim_all_raw=eff_dim(X[rng.choice(len(X), min(30000, len(X)), replace=False)]),
        eff_dim_all_kept=eff_dim(Xk[rng.choice(len(X), min(30000, len(X)), replace=False)]),
        eff_dim_np_kept=eff_dim(Xk[np_idx[:30000]]),
        eff_dim_train_only_kept_before_ingest=eff_dim(Xk[tr_idx[:30000]]),
        eff_dim_np_train_only_before_ingest=eff_dim(Xk[np.intersect1d(np_idx, tr_idx)[:30000]]))
    log('collinearity', pairs95, pairs80, len(kept))

    # ---- 2. interdependency ----
    mi = mi_from(p, p, pij); np.fill_diagonal(mi, 0)
    blk = {}
    for bn, (s0, s1) in BLOCKS.items():
        for an, (r0, r1) in BLOCKS.items():
            if an > bn:
                blk[f'{bn}~{an}'] = round(float(mi[s0:s1, r0:r1][nonc[s0:s1]][:, nonc[r0:r1]].max(1).mean()), 4)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = connected_components(csr_matrix(aphi >= 0.8), directed=False)
    sizes = np.bincount(lab[nonc])
    sizes = sizes[sizes > 0]
    Fm = np.array([elem_counts(formula[i]) for i in samp], np.float32)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    Z = StandardScaler().fit_transform(PolynomialFeatures(2, include_bias=False).fit_transform(Fm))
    cut = int(0.8 * len(Z))
    Y = Xk.astype(np.float32)
    rr = Ridge(alpha=1.0).fit(Z[:cut], Y[:cut])
    pred = rr.predict(Z[cut:])
    sse = ((Y[cut:] - pred) ** 2).sum(0); sst = ((Y[cut:] - Y[:cut].mean(0)) ** 2).sum(0)
    good = sst > 0
    audit['interdependency'] = dict(
        mean_max_mi_nats_between_blocks=blk, phi_ge_080_clusters=int((sizes > 1).sum()),
        largest_cluster_bits=int(sizes.max()), bits_in_multi_bit_clusters=int(sizes[sizes > 1].sum()),
        formula_only_r2_pooled=round(float(1 - sse[good].sum() / sst[good].sum()), 4),
        formula_only_r2_median_bit=round(float(np.median(1 - sse[good] / sst[good])), 4))
    log('interdependency', audit['interdependency'])

    import pickle
    (E / 'audit_ckpt.pkl').write_bytes(pickle.dumps(dict(keys=keys, packed=packed, extra=extra, formula=formula,
                                                         is_np=is_np, is_train=is_train, kept=kept, audit=audit,
                                                         smi_of=smi_of, tr=tr, ex=ex), protocol=5))
    return section3(a, E, log, rng, keys, packed, extra, formula, kept, audit, smi_of, lotus_canon, V1, V2, tr, ex, t0)


def section3(a, E, log, rng, keys, packed, extra, formula, kept, audit, smi_of, lotus_canon, V1, V2, tr, ex, t0):
    kidx = {k: i for i, k in enumerate(keys)}
    tc = pq.read_table(E / 'train_canon.parquet').to_pydict()
    tmap = dict(zip(tc['smiles'], tc['ik14']))
    # ---- 3. discriminative power: same-formula lists and masked 1-edit (V3) lists ----
    byf = collections.defaultdict(list)
    for i, f in enumerate(formula):
        byf[f].append(i)
    flists = [v for v in byf.values() if len(v) >= 5]
    random.shuffle(flists)
    sf = [list_stats(unpack([packed[i] for i in random.sample(v, min(32, len(v)))])[:, kept]) for v in flists[:2000]]
    lib_keys = keys
    lib_smis = [smi_of[k] for k in keys]
    v2q = [(k, smi_of[k]) for k in sorted(V2) if k in smi_of][:a.v3]
    pool_np = [k for k in keys if k in lotus_canon and k not in V1 and k not in V2]
    random.shuffle(pool_np)
    trq = [(k, smi_of[k]) for k in pool_np[:a.v3]]
    chunks = [(c, lib_keys, lib_smis, a.rules) for c in
              [v2q[i::a.workers] for i in range(a.workers)] + [trq[i::a.workers] for i in range(a.workers)]]
    log('building V3 pools', len(v2q), '+', len(trq))
    with Pool(a.workers) as pl:
        outs = pl.map(v3_worker, chunks, chunksize=1)
    v3_test = [x for o in outs[:a.workers] for x in o]
    v3_train = [x for o in outs[a.workers:] for x in o]
    log('V3 pools test', len(v3_test), 'train', len(v3_train))
    need = sorted({s for _, c in v3_test + v3_train for _, s in c})
    fr = dict(zip(need, fps_for(need, a.workers)))

    def pool_feats(c):
        rows = [fr.get(s) for _, s in c]
        okr = [i for i, r in enumerate(rows) if r is not None]
        F = unpack([rows[i][0] for i in okr])
        ext_ = np.stack([rows[i][1] for i in okr])
        return okr, F, ext_
    v3s = []
    for key, c in v3_test:
        okr, F, _ = pool_feats(c)
        if len(okr) >= 3:
            v3s.append(list_stats(F[:, kept]))
    med = lambda L, j: round(float(np.median([x[j] for x in L])), 3) if L else None
    audit['discriminative'] = dict(
        same_formula_lists=dict(n=len(sf), median_frac_active_union_bits_varying=med(sf, 0),
                                median_mean_tanimoto=med(sf, 1), median_within_list_PR=med(sf, 2)),
        v3_lists=dict(n=len(v3s), median_size=int(np.median([len(c) for _, c in v3_test])) if v3_test else 0,
                      median_frac_active_union_bits_varying=med(v3s, 0), median_mean_tanimoto=med(v3s, 1),
                      median_within_list_PR=med(v3s, 2)))
    log('discriminative', audit['discriminative'])

    # ---- 6. spectrum-blind shortcut audit (molecule-only ranker on V3) ----
    import lightgbm as lgb

    def mk(pools):
        Xs, ys, gs = [], [], []
        for key, c in pools:
            okr, F, ext_ = pool_feats(c)
            if len(okr) < 3 or c[okr[0]][0] != key:
                continue
            Xs.append(np.hstack([F[:, kept], ext_])); ys.append((np.arange(len(okr)) == 0).astype(int)); gs.append(len(okr))
        return Xs, ys, gs
    Xtr, ytr, gtr = mk(v3_train)
    Xte, yte, gte = mk(v3_test)
    rk = lgb.LGBMRanker(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10, verbose=-1)
    rk.fit(np.vstack(Xtr), np.concatenate(ytr), group=gtr)
    rr_, rand_ = [], []
    for Xq, yq in zip(Xte, yte):
        s = rk.predict(Xq) + rng.normal(0, 1e-9, len(Xq))
        rank = int((s > s[yq.argmax()]).sum()) + 1
        rr_.append(1.0 / rank if rank <= 25 else 0.0)
        K = len(Xq)
        rand_.append(sum(1.0 / r for r in range(1, min(K, 25) + 1)) / K)
    blind, rnd = float(np.mean(rr_)), float(np.mean(rand_))
    audit['blind_shortcut'] = dict(n_test_lists=len(rr_), n_train_lists=len(gtr), blind_mrr=round(blind, 4),
                                   random_mrr=round(rnd, 4), ratio=round(blind / rnd, 3))
    log('blind', audit['blind_shortcut'])

    # ---- 4. spectra side ----
    def cov(d, mask):
        c = {}
        for col in ('adduct', 'instrument_type', 'ionization_mode'):
            c[col] = collections.Counter(v for v, m in zip(d[col], mask) if m).most_common(12)
        ce = [x for x, m in zip(d['collision_energy_ev'], mask) if m]
        c['ce_known_frac'] = round(float(np.mean([bool(x) for x in ce])), 3) if ce else None
        pk = [x for x, m in zip(d['num_peaks'], mask) if m]
        c['num_peaks_q10_50_90'] = [float(np.percentile(pk, q)) for q in (10, 50, 90)] if pk else None
        return c
    nps = {'train': [k in lotus_canon for k in tr['ik']], 'ext': [k in lotus_canon for k in ex['ik']]}
    spec = {}
    for tag, d in (('train', tr), ('ext', ex)):
        spec[tag] = dict(np=cov(d, nps[tag]), non_np=cov(d, [not x for x in nps[tag]]))
    test_adducts = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-',
                    '[M+CH2O2-H]-', '[M+Cl]-']
    npcount = collections.Counter()
    for d, tag in ((tr, 'train'), (ex, 'ext')):
        for a_, n_ in zip(d['adduct'], nps[tag]):
            if n_:
                npcount[a_] += 1
    spec['np_spectra_per_test_adduct'] = {x: npcount.get(x, 0) for x in test_adducts}
    spec['binned_effective_dim'] = binned_dim(a.train, E, tmap, lotus_canon, rng)
    audit['spectra'] = spec
    log('spectra done')

    # ---- 5. label balance ----
    per = collections.Counter(k for k in tr['ik'] if k) + collections.Counter(k for k in ex['ik'] if k)
    npk = [k for k in per if k in lotus_canon]
    audit['label_balance'] = dict(
        structures=len(per), np_structures=len(npk), np_share_by_structure=round(len(npk) / len(per), 4),
        spectra_per_structure_np_q50_90=[float(np.percentile([per[k] for k in npk], q)) for q in (50, 90)],
        spectra_per_structure_nonnp_q50_90=[float(np.percentile([v for k, v in per.items() if k not in lotus_canon], q)) for q in (50, 90)],
        unique_formulas=len(byf), np_unique_formulas=len({formula[kidx[k]] for k in npk if k in kidx}),
        compound_class='NPClassifier not available offline on the pod; not computed')

    # ---- gate ----
    lb, cl, it, ds, bs = audit['label_balance'], audit['collinearity'], audit['interdependency'], audit['discriminative'], audit['blind_shortcut']
    gate = collections.OrderedDict(
        no_pair_abs_phi_ge_095_after_prune=dict(value=cl['max_abs_phi_after_prune'], pass_=cl['max_abs_phi_after_prune'] < 0.95),
        v3_median_active_union_varying_ge_020=dict(value=ds['v3_lists']['median_frac_active_union_bits_varying'],
                                                    pass_=(ds['v3_lists']['median_frac_active_union_bits_varying'] or 0) >= 0.20),
        formula_only_r2_lt_050=dict(value=it['formula_only_r2_pooled'], pass_=it['formula_only_r2_pooled'] < 0.5),
        blind_v3_ratio_le_150=dict(value=bs['ratio'], pass_=bs['ratio'] <= 1.5),
        np_ik14_ge_22000=dict(value=lb['np_structures'], pass_=lb['np_structures'] >= 22000),
        diagnostic_eff_dim_before_after=dict(before=cl['eff_dim_train_only_kept_before_ingest'], after=cl['eff_dim_all_kept']))
    audit['gate'] = gate
    audit['seconds'] = round(time.time() - t0)
    (E / 'audit.json').write_text(json.dumps(audit, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    log(json.dumps(gate, default=str))


def binned_dim(train, E, tmap, lotus_canon, rng, n=60000):
    """Effective dimension of 0.01-Da binned spectra (sqrt intensity, L2) via sparse truncated SVD, NP and non-NP."""
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    out = {}
    pf = pq.ParquetFile(train)
    rows = {'np': [], 'non_np': []}
    for b in pf.iter_batches(columns=['normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities'], batch_size=200000):
        d = b.to_pydict()
        for s, mz, it in zip(d['normalized_smiles'], d['ms2_mzs'], d['ms2_normalized_intensities']):
            k = tmap.get(s)
            tag = 'np' if k in lotus_canon else 'non_np'
            if len(rows[tag]) < n and mz and rng.random() < (0.5 if tag == 'np' else 0.03):
                rows[tag].append((mz, it))
        if all(len(v) >= n for v in rows.values()):
            break
    ex = pq.read_table(E / 'ext_spectra.parquet', columns=['is_np', 'ms2_mzs', 'ms2_normalized_intensities']).to_pydict()
    for f, mz, it in zip(ex['is_np'], ex['ms2_mzs'], ex['ms2_normalized_intensities']):
        tag = 'np' if f else 'non_np'
        if len(rows[tag]) < 2 * n and rng.random() < 0.3:
            rows[tag].append((mz, it))
    for tag, rs in rows.items():
        ii, jj, vv = [], [], []
        for r, (mz, it) in enumerate(rs):
            mz = np.asarray(mz); it = np.sqrt(np.asarray(it))
            m = mz < 1000
            b = (mz[m] * 100).astype(int)
            v = it[m] / (np.linalg.norm(it[m]) or 1)
            ii += [r] * len(b); jj += b.tolist(); vv += v.tolist()
        M = csr_matrix((vv, (ii, jj)), shape=(len(rs), 100000))
        M.sum_duplicates()
        svd = TruncatedSVD(256, random_state=0).fit(M)
        lam = svd.explained_variance_
        w = lam / lam.sum()
        out[tag] = dict(n=len(rs), captured_var_256=round(float(svd.explained_variance_ratio_.sum()), 3),
                        pr_top256=round(float(lam.sum() ** 2 / (lam ** 2).sum()), 1),
                        entropy_rank_top256=round(float(np.exp(-(w * np.log(w)).sum())), 1),
                        captured_var_64=round(float(svd.explained_variance_ratio_[:64].sum()), 3))
    return out


if __name__ == '__main__':
    main()
