"""Prepare molecule-disjoint splits and train the graph or hybrid retrieval model."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from multiprocessing import Pool
import time
import tempfile
import rdkit

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_graph import molecule_graph, batch_graphs
from spec2mol_r_graph_model import GraphSpecMol, HybridGraphSpecMol
from spec2mol_r_graph_inference import graph_checkpoint, hybrid_checkpoint
from spec2mol_r_model import SpecMol
from spec2mol_r_training import training_loss, MRRStopper
from muon import build_optimizer, QKClip
from ranking import paired_metrics
from fast_batch import BatchSampler, Prefetcher, gather_graphs

SEED = 20261205
BATCH = int(os.environ.get('BATCH', '128'))
NEGS = int(os.environ.get('NEGS', '24'))
MAX_ATOMS = int(os.environ.get('MAX_ATOMS', str(max(65536, BATCH * (NEGS + 1) * 32))))
MAX_EVAL_ATOMS = 32768
ARCH = os.environ.get('ARCH', 'hybrid')
CFG = dict(nb=3239, ndesc=24, nmeta=12, width=256, heads=8, layers=4, emb=256,
           dropout=.15, fp_dropout=.1, nfreq=20, npair_freq=12, nadd=11, ffn_dim=640,
           graph_width=int(os.environ.get('GRAPH_WIDTH', '192')),
           graph_depth=int(os.environ.get('GRAPH_DEPTH', '7')),
           graph_dropout=.15,
           fp_drop_p=float(os.environ.get('FP_DROP_P', '0.40')),
           full_fp_zero_p=float(os.environ.get('FULL_FP_ZERO_P', '0.20')))


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def _tautomer_enumerator():
    te = getattr(_tautomer_enumerator, '_inst', None)
    if te is None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(16)
        te.SetMaxTransforms(32)
        te.SetReassignStereo(False)
        _tautomer_enumerator._inst = te
    return te


def features(item):
    key, smi = item
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            return key, None
        Chem.RemoveStereochemistry(m)
        # Bounded tautomer canonicalization keeps prepare <10 min without hanging on macrocycles.
        mc = _tautomer_enumerator().Canonicalize(m)
        canonical = Chem.MolToInchiKey(mc)[:14]
        formula = rdMolDescriptors.CalcMolFormula(mc)
        f, g = FEAT.structure_features(smi), molecule_graph(smi)
        if f is None or g is None or not canonical or not formula:
            return key, None
        return key, (canonical, formula, smi, f[0], f[1], g)
    except Exception:
        return key, None


def cache_contract(train, max_tims_spectra, max_other_spectra):
    if train is None or not Path(train).is_file():
        raise ValueError('Training parquet is required to validate cache')
    h = hashlib.sha256()
    with Path(train).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    import inspect
    sources = {name: hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
               for name, fn in (('features', features), ('prepare', prepare), ('tautomer', _tautomer_enumerator))}
    for name in ('spec2mol_r_features.py', 'spec2mol_r_spectrum.py', 'spec2mol_r_graph.py'):
        sources[name] = hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
    return dict(version=4, rdkit=rdkit.__version__, train_sha256=h.hexdigest(), max_tims=max_tims_spectra,
                max_other=max_other_spectra, seed=SEED, sources=sources)


def validate_cache(d, train, max_tims_spectra, max_other_spectra, root=None):
    if d.get('cache_contract') != cache_contract(train, max_tims_spectra, max_other_spectra):
        raise ValueError('Prepared cache is legacy or does not match dataset/config/source; re-run prepare')
    if 'spectrum_libs' not in d or 'retrieval_holdout' not in d:
        raise ValueError('Prepared cache lacks retained spectrum sources or retrieval holdout')
    if root is not None:
        proof = json.loads((root / 'split.json').read_text())
        for name in ('train', 'stop', 'audit', 'retrieval_holdout'):
            if proof[name] != [d['keys'][i] for i in d[name]]:
                raise ValueError(f'Split {name} does not match prepared cache')
        if proof.get('retrieval_raw_keys') != d.get('retrieval_raw_keys'):
            raise ValueError('Retrieval aliases do not match prepared cache')
        if proof['train_sha256'] != d['cache_contract']['train_sha256']:
            raise ValueError('Split dataset identity mismatch')
        if proof['retrieval_catalogue_sha256'] != hashlib.sha256((root / 'retrieval_catalogue.npz').read_bytes()).hexdigest():
            raise ValueError('Retrieval catalogue hash mismatch')
        with np.load(root / 'retrieval_catalogue.npz', allow_pickle=False) as catalog:
            if list(catalog['keys']) != d['keys'] or list(catalog['smiles']) != d['smiles'] or not np.array_equal(catalog['mass'], d['desc'][:, 0].astype(np.float64) * 1000):
                raise ValueError('Retrieval catalogue does not match prepared cache')


def atomic_write(path, writer):
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    os.close(fd)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(json.dumps(value, indent=1)))


def sampling_weights(flags, libs, factor):
    n = len(flags)
    if not n or len(libs) != n:
        raise ValueError('Invalid retained spectra sources')
    t = sum(flags)
    q = np.full(n, (0.5 if t else 1.0) / n)
    if t:
        q += np.asarray(flags, dtype=float) * (0.5 / t)
    q *= np.asarray([factor if lb and lb != 'enveda-180' else 1.0 for lb in libs])
    return q


def prepare(train, output, max_tims_spectra=6, max_other_spectra=24):
    start = time.monotonic()
    if (output / 'prepared.pt').exists():
        raise FileExistsError('Prepared cache already exists; choose a fresh cache directory')
    if min(max_tims_spectra, max_other_spectra) < 1:
        raise ValueError('Spectrum caps must be positive')
    # Bound CPU spectra cache: keep timsTOF compact and preserve rich CE/adduct diversity
    # on biological/non-tims libraries (pluskal_ms2, riken, gnps, massbank, mona).
    spectra, smiles, origins = {}, {}, collections.defaultdict(set)
    columns = ['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode',
               'instrument_type', 'ingest_lib', 'precursor_mz', 'ms2_mzs',
               'ms2_normalized_intensities', 'collision_energy_ev']
    count = collections.Counter()
    for rb in pq.ParquetFile(train).iter_batches(batch_size=65536, columns=columns):
        d = rb.to_pydict()
        for j in range(rb.num_rows):
            k = d['inchikey14'][j]
            if not k or not d['normalized_smiles'][j]:
                continue
            smiles.setdefault(k, d['normalized_smiles'][j])
            origins[k].add(d['ingest_lib'][j])
            tims = 'timstof' in str(d['instrument_type'][j]).lower()
            bucket = (k, tims)
            cap = max_tims_spectra if tims else max_other_spectra
            if count[bucket] >= cap or d['adduct'][j] not in SPEC.ADDUCTS:
                continue
            s = SPEC.spectrum(d['ms2_mzs'][j], d['ms2_normalized_intensities'][j],
                              d['precursor_mz'][j], d['adduct'][j], d['ionization_mode'][j],
                              d['collision_energy_ev'][j], d['instrument_type'][j])
            if s is not None and s[1] >= 3:
                spectra.setdefault(k, []).append((s, tims, d['ingest_lib'][j]))
                count[bucket] += 1
        print('scan', sum(len(s) for s in spectra.values()), 'spectra', len(smiles), 'molecules', flush=True)
    # Cache unique molecular features and graphs once on CPU, shared by every step.
    workers = min(24, os.cpu_count() or 1)
    with Pool(workers) as pool:
        mapped = dict(pool.imap(features, sorted(smiles.items()), chunksize=512))
    print('featurized', len(mapped), 'molecules in', round(time.monotonic() - start, 1), 's', flush=True)
    groups = collections.defaultdict(list)
    invalid = 0
    for raw, f in mapped.items():
        if f is None:
            invalid += 1
        else:
            groups[f[0]].append(raw)
    keys, formulas, smis, fps, descs, graphs, all_spectra, all_tims, all_libs, libs = [], [], [], [], [], [], [], [], [], []
    for canonical, raw_keys in sorted(groups.items()):
        rows = [(s, t, lb) for raw in raw_keys for s, t, lb in spectra.get(raw, [])]
        if not rows:
            continue
        # Canonical aliases never cross train/stop/audit. Use a single stable
        # representative feature set, pooling spectra of all aliases.
        f = mapped[raw_keys[0]]
        t_rows = [(s, lb) for s, t, lb in rows if t][:max_tims_spectra]
        o_rows = [(s, lb) for s, t, lb in rows if not t][:max_other_spectra]
        chosen = t_rows + o_rows
        ts = [True] * len(t_rows) + [False] * len(o_rows)
        keys.append(canonical); formulas.append(f[1]); smis.append(f[2])
        fps.append(f[3]); descs.append(f[4]); graphs.append(f[5])
        all_spectra.append([s for s, lb in chosen]); all_libs.append([lb for s, lb in chosen]); all_tims.append(ts)
        libs.append(set().union(*(origins[k] for k in raw_keys)))
    fp, desc = np.stack(fps).astype(np.uint8), np.stack(descs).astype(np.float32)
    n = len(keys)
    np_ids = {i for i, lib in enumerate(libs) if 'enveda-np-examples' in lib}
    tims = [i for i, lib in enumerate(libs) if 'enveda-180' in lib and any(all_tims[i]) and i not in np_ids]
    tims.sort(key=lambda i: digest(str(SEED) + keys[i]))
    # Reserve audit FIRST; never pass these IDs to checkpoint selection.
    audit = tims[:500]
    stop = [i for i in sorted(np_ids) if any(all_tims[i])] + tims[500:1000]
    retrieval_holdout = tims[1000:1500]
    hold = np_ids | set(tims[:1500])
    train_ids = [i for i in range(n) if i not in hold and len(graphs[i].atoms) <= 256]
    if len(train_ids) < BATCH or not stop or not audit or len(retrieval_holdout) != 500:
        raise ValueError('Insufficient disjoint train/stop/tims audit')

    # Build hard pools prioritizing same-formula isomers first, then closest mass.
    mass = desc[:, 0].astype(float)
    def build_pools(query_ids, source_ids, count):
        by_form = collections.defaultdict(list)
        for j in source_ids:
            by_form[formulas[j]].append(int(j))
        src = np.asarray(source_ids, np.int64)
        order = src[np.argsort(mass[src], kind='stable')]
        ms = mass[order]
        rng_pool = np.random.default_rng(SEED)
        out = {}
        for i in query_ids:
            same = [j for j in by_form[formulas[i]] if j != i]
            if len(same) > count:
                same = list(rng_pool.choice(same, count, replace=False))
            p = int(np.searchsorted(ms, mass[i]))
            near = order[max(0, p - count - 16):p + count + 17]
            near = near[np.argsort(np.abs(mass[near] - mass[i]), kind='stable')]
            seen = {int(i)}
            chosen = []
            for j in list(same) + near.tolist():
                if j not in seen:
                    seen.add(j)
                    chosen.append(int(j))
                    if len(chosen) >= count:
                        break
            out[int(i)] = np.asarray(chosen if chosen else [int(order[0])], np.int64)
        return out

    retrieval_ids = set(retrieval_holdout)
    eval_near = build_pools(stop + audit, [i for i in range(n) if i not in retrieval_ids], 127)
    pools = {i: np.r_[i, eval_near[i]].astype(np.int64) for i in stop + audit}
    train_pools = build_pools(train_ids, train_ids, 128)
    is_np_stop = np.asarray([i in np_ids for i in stop], dtype=bool)
    payload = dict(keys=keys, formulas=formulas, smiles=smis, fp=fp, desc=desc, graphs=graphs,
                   spectra=all_spectra, tims=all_tims, spectrum_libs=all_libs, is_np_stop=is_np_stop,
                   cache_contract=cache_contract(train, max_tims_spectra, max_other_spectra), retrieval_holdout=retrieval_holdout,
                   retrieval_raw_keys={keys[i]: groups[keys[i]] for i in retrieval_holdout},
                   train=train_ids, stop=stop, audit=audit,
                   candidates=pools, train_pools=train_pools)
    def write_catalogue(path):
        with path.open('wb') as stream:
            np.savez_compressed(stream, keys=np.asarray(keys), smiles=np.asarray(smis),
                                mass=desc[:, 0].astype(np.float64) * 1000)

    atomic_write(output / 'retrieval_catalogue.npz', write_catalogue)
    proof = dict(seed=SEED, train_sha256=payload['cache_contract']['train_sha256'],
                 retrieval_catalogue_sha256=hashlib.sha256((output / 'retrieval_catalogue.npz').read_bytes()).hexdigest(), train=[keys[i] for i in train_ids], stop=[keys[i] for i in stop],
                 audit=[keys[i] for i in audit], retrieval_holdout=[keys[i] for i in retrieval_holdout],
                 retrieval_raw_keys={keys[i]: groups[keys[i]] for i in retrieval_holdout}, molecules=n, invalid_features=invalid,
                 spectra=sum(map(len, all_spectra)), seconds=time.monotonic()-start,
                 split_contract='canonical-tautomer16x32-K14-disjoint; enveda180 stable-hash audit 0:500, stop 500:1000, retrieval 1000:1500',
                 candidates_sha256=digest([(keys[i], [keys[j] for j in pools[i]]) for i in stop+audit]))
    atomic_json(output / 'split.json', proof)
    atomic_write(output / 'prepared.pt', lambda path: torch.save(payload, path))
    print({k: len(v) if isinstance(v, (list, dict)) else v for k, v in proof.items()}, flush=True)


def _analog_features(smi):
    RDLogger.DisableLog('rdApp.*')
    try:
        f, g = FEAT.structure_features(smi), molecule_graph(smi)
    except Exception:
        return None
    return None if f is None or g is None else (f[0], f[1], g)


def prepare_analogs(root, pools_path, max_negs=32, include_nonregen=False, workers=None):
    """Featurise the 1-edit analog hard negatives (analysis/build_analog_pools.py) for fit().

    Keeps only pools of TRAIN molecules, up to max_negs analogs each; by default only pools in which the
    truth itself was regenerated (the situation analog scoring faces at inference). Writes
    root/analog_prepared.pt: fp [M,3239] uint8, desc [M,24], graphs, pools {catalogue index: local ids}.
    """
    d = torch.load(root / 'prepared.pt', map_location='cpu', weights_only=False, mmap=True)
    src = torch.load(pools_path, weights_only=False)
    # pools are keyed by the builder's catalogue index; translate through molecule keys so a re-prepared
    # cache with a different row order still lines up
    if 'keys' not in src:
        raise ValueError('analog pool file lacks its catalogue key list')
    here = {k: i for i, k in enumerate(d['keys'])}
    train = set(int(i) for i in d['train'])
    rng = np.random.default_rng(SEED)
    chosen, order = {}, []
    for i_src, ids in src['pools'].items():
        i = here.get(src['keys'][i_src], -1)
        if i not in train or not ids or (not include_nonregen and not src['regen'][i_src]):
            continue
        ids = list(ids)
        if len(ids) > max_negs:
            ids = sorted(rng.choice(ids, max_negs, replace=False).tolist())
        chosen[int(i)] = ids
        order.extend(ids)
    uniq = sorted(set(order))
    smiles = [src['analogs'][j]['smiles'] for j in uniq]
    t = time.monotonic()
    import multiprocessing as _mp
    ctx = _mp.get_context('fork') if 'fork' in _mp.get_all_start_methods() else _mp.get_context()
    with ctx.Pool(workers or os.cpu_count()) as pool:
        feats = pool.map(_analog_features, smiles, chunksize=256)
    ok = [k for k, f in enumerate(feats) if f is not None]
    local = {uniq[k]: n for n, k in enumerate(ok)}
    pools = {i: np.asarray([local[j] for j in ids if j in local], np.int64) for i, ids in chosen.items()}
    pools = {i: v for i, v in pools.items() if len(v)}
    payload = dict(fp=np.stack([feats[k][0] for k in ok]).astype(np.uint8),
                   desc=np.stack([feats[k][1] for k in ok]).astype(np.float32),
                   graphs=[feats[k][2] for k in ok], smiles=[smiles[k] for k in ok], pools=pools,
                   meta=dict(source=str(pools_path), source_meta=src.get('meta'), max_negs=max_negs,
                             include_nonregen=include_nonregen, analogs=len(ok), invalid=len(uniq) - len(ok),
                             queries=len(pools), seconds=time.monotonic() - t))
    atomic_write(root / 'analog_prepared.pt', lambda path: torch.save(payload, path))
    print({k: v for k, v in payload['meta'].items() if k != 'source_meta'}, flush=True)


def _append_analogs(d, a):
    """Append analog molecules as extra rows (no spectra); returns {catalogue index: global analog ids}."""
    n = len(d['graphs'])
    d['fp'] = np.concatenate([np.asarray(d['fp']), a['fp']])
    d['desc'] = np.concatenate([np.asarray(d['desc']), a['desc']])
    d['graphs'] = list(d['graphs']) + list(a['graphs'])
    d['spectra'] = list(d['spectra']) + [[] for _ in a['graphs']]
    d['tims'] = list(d['tims']) + [[] for _ in a['graphs']]
    return {int(i): v + n for i, v in a['pools'].items()}


def _build_resident_stores(d, device='cuda'):
    """Load ALL fingerprints, descriptors, spectra, and graphs once into GPU memory."""
    fp = torch.as_tensor(d['fp'], device=device, dtype=torch.uint8)
    desc = torch.as_tensor(d['desc'], device=device, dtype=torch.float32)

    # Flatten all molecule spectra into contiguous GPU tensors + per-molecule index spans.
    n_mols = len(d['spectra'])
    sx, sl, sm, sa = [], [], [], []
    spec_off = np.zeros(n_mols, np.int64)
    spec_cnt = np.zeros(n_mols, np.int64)
    tims_off = np.zeros(n_mols, np.int64)
    tims_cnt = np.zeros(n_mols, np.int64)
    tims_idx_list = []
    cur = 0
    for i, (rows, tflags) in enumerate(zip(d['spectra'], d['tims'])):
        spec_off[i] = cur
        spec_cnt[i] = len(rows)
        for j, ((x, l, m, a), is_t) in enumerate(zip(rows, tflags)):
            sx.append(x); sl.append(l); sm.append(m); sa.append(a)
            if is_t:
                tims_idx_list.append(cur + j)
        cur += len(rows)
    # Build contiguous tims-only index mapping per molecule for branchless sampling
    t_off = np.zeros(n_mols, np.int64)
    t_cnt = np.zeros(n_mols, np.int64)
    t_map = []
    tcur = 0
    for i, (rows, tflags) in enumerate(zip(d['spectra'], d['tims'])):
        t_off[i] = tcur
        base = spec_off[i]
        t_rows = [base + j for j, is_t in enumerate(tflags) if is_t]
        t_cnt[i] = len(t_rows)
        t_map.extend(t_rows)
        tcur += len(t_rows)

    spec_store = dict(
        x=torch.as_tensor(np.stack(sx), device=device, dtype=torch.float32),
        l=torch.as_tensor(np.asarray(sl, np.int64), device=device),
        m=torch.as_tensor(np.stack(sm), device=device, dtype=torch.float32),
        a=torch.as_tensor(np.asarray(sa, np.int64), device=device),
        off=spec_off, cnt=spec_cnt,
        t_off=t_off, t_cnt=t_cnt, t_map=np.asarray(t_map, np.int64),
    )

    # Flatten all molecule graphs into contiguous GPU tensors.
    graphs = d['graphs']
    atom_off = np.zeros(n_mols, np.int64)
    atom_cnt = np.zeros(n_mols, np.int64)
    edge_off = np.zeros(n_mols, np.int64)
    edge_cnt = np.zeros(n_mols, np.int64)
    a_cur = e_cur = 0
    for i, g in enumerate(graphs):
        na, ne = len(g.atoms), g.edges.shape[1]
        atom_off[i], atom_cnt[i] = a_cur, na
        edge_off[i], edge_cnt[i] = e_cur, ne
        a_cur += na
        e_cur += ne
    g_store = dict(
        atoms=torch.as_tensor(np.concatenate([g.atoms for g in graphs]), device=device, dtype=torch.float32),
        edges=torch.as_tensor(np.concatenate([g.edges for g in graphs], axis=1), device=device, dtype=torch.int32),
        bonds=torch.as_tensor(np.concatenate([g.bonds for g in graphs]), device=device, dtype=torch.float32),
        atom_off=torch.as_tensor(atom_off, device=device, dtype=torch.long),
        atom_cnt=torch.as_tensor(atom_cnt, device=device, dtype=torch.long),
        edge_off=torch.as_tensor(edge_off, device=device, dtype=torch.long),
        edge_cnt=torch.as_tensor(edge_cnt, device=device, dtype=torch.long),
    )
    return fp, desc, spec_store, g_store


def _gather_graphs(g_store, ids_t):
    """Vectorized GPU GraphBatch construction with zero Python loops or H2D copies."""
    from spec2mol_r_graph import GraphBatch
    dev = ids_t.device
    sizes = g_store['atom_cnt'][ids_t]
    a_starts = g_store['atom_off'][ids_t]
    cum_a = sizes.cumsum(0) - sizes
    n_atoms = int(sizes.sum().item())
    n_graphs = int(ids_t.numel())
    graph_index = torch.repeat_interleave(torch.arange(n_graphs, device=dev, dtype=torch.long), sizes)
    a_idx = torch.arange(n_atoms, device=dev, dtype=torch.long) + torch.repeat_interleave(a_starts - cum_a, sizes)

    esizes = g_store['edge_cnt'][ids_t]
    e_starts = g_store['edge_off'][ids_t]
    cum_e = esizes.cumsum(0) - esizes
    n_edges = int(esizes.sum().item())
    if n_edges > 0:
        e_idx = torch.arange(n_edges, device=dev, dtype=torch.long) + torch.repeat_interleave(e_starts - cum_e, esizes)
        e_atom_off = torch.repeat_interleave(cum_a, esizes)
        edges = g_store['edges'][:, e_idx].long() + e_atom_off[None]
        bonds = g_store['bonds'][e_idx]
    else:
        edges = torch.zeros((2, 0), device=dev, dtype=torch.long)
        bonds = torch.zeros((0, 7), device=dev, dtype=torch.float32)
    return GraphBatch(g_store['atoms'][a_idx], edges, bonds, graph_index, sizes, n_graphs)


def augment_spectra_gpu(x, lengths):
    """On-the-fly noisy-student jitter: ±3 ppm m/z, log-intensity noise, and 10-20% low-intensity peak dropout."""
    bsz, maxp, _ = x.shape
    pos_idx = torch.arange(maxp, device=x.device)[None]
    valid = (pos_idx < lengths[:, None]) & (x[..., 0] > 0) & (x[..., 1] > 0)

    # Keep base peak always; drop 10-20% of other peaks preferentially when intensity is lower
    p_drop = torch.empty((bsz, 1), device=x.device).uniform_(0.10, 0.20)
    base_idx = x[..., 1].argmax(dim=1, keepdim=True)
    is_base = pos_idx == base_idx
    # Scale drop chance smoothly so weak peaks drop slightly more often than strong peaks
    rel_it = x[..., 1].clamp(0.0, 1.0)
    keep_prob = (1.0 - p_drop * (1.2 - 0.4 * rel_it)).clamp(0.5, 1.0)
    keep = valid & (is_base | (torch.rand((bsz, maxp), device=x.device) < keep_prob))

    # Left-compact kept peaks preserving m/z order and update lengths cleanly
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
    x_out = torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, 2))
    keep_sorted = torch.gather(keep, 1, order)
    x_out = x_out * keep_sorted.unsqueeze(-1).to(x_out.dtype)
    new_len = keep_sorted.sum(dim=1).clamp_min(1)

    # Jitter m/z by ±3 ppm and multiplicative log-intensity, then re-normalize base peak = 1
    mz = x_out[..., 0] * (1.0 + 3e-6 * torch.randn_like(x_out[..., 0]))
    it = x_out[..., 1] * torch.exp(0.1 * torch.randn_like(x_out[..., 1]))
    mz = torch.where(keep_sorted, mz.clamp_min(1e-4), torch.zeros_like(mz))
    it = torch.where(keep_sorted, it.clamp_min(1e-6), torch.zeros_like(it))
    it = it / it.amax(dim=1, keepdim=True).clamp_min(1e-8)
    return torch.stack([mz, it], dim=-1), new_len




def fit(
    root,
    arch=ARCH,
    batch_sz=BATCH,
    negs_sz=NEGS,
    max_atoms=MAX_ATOMS,
    fit_seconds=None,
    lr_peak=3e-4,
    bio_oversample=1.0,
    train_parquet=None,
    init_ckpt=None,
    out_name=None,
    augment=True,
    benchmark=True,
    max_tims_spectra=6, max_other_spectra=24,
    analog_frac=0.0, analog_pos_boost=1.0,
    amp='fp16', compile_mol=False, prefetch=True,
):
    if amp not in ('fp16', 'bf16'):
        raise ValueError('amp must be fp16 or bf16')
    amp_dtype = torch.float16 if amp == 'fp16' else torch.bfloat16
    start = time.monotonic()
    is_hybrid = (arch == 'hybrid')
    ckpt_name = out_name or ('hybrid_best.pt' if is_hybrid else 'graph_best.pt')
    if Path(ckpt_name).name != ckpt_name or not ckpt_name.endswith('.pt'):
        raise ValueError('Checkpoint output name must be a .pt filename within the run directory')
    best = root / ckpt_name
    if init_ckpt is not None and Path(init_ckpt).resolve() == best.resolve():
        raise ValueError('Warm-start checkpoint and output must differ')
    report_prefix = best.stem
    artifacts = [best] + [root / (report_prefix + '_' + suffix) for suffix in ('history.json', 'result.json', 'stop_paired.json', 'audit_paired.json', 'speed.json')]
    lock = root / ('.' + report_prefix + '.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    if any(path.exists() for path in artifacts):
        raise FileExistsError('Stage output exists; choose a fresh output name or run directory')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    d = torch.load(root / 'prepared.pt', weights_only=False)
    validate_cache(d, train_parquet, max_tims_spectra, max_other_spectra, root)
    analog_pools, analog_meta = {}, None
    if analog_frac > 0:
        a = torch.load(root / 'analog_prepared.pt', weights_only=False)
        analog_meta = a['meta']
        analog_pools = _append_analogs(d, a)
        del a
        print(f'analog hard negatives: {len(analog_pools)} pools, {analog_meta["analogs"]} molecules, '
              f'frac={analog_frac} pos_boost={analog_pos_boost}', flush=True)
    fp, desc, spec_store, g_store = _build_resident_stores(d, 'cuda')
    print(f'GPU resident VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB | arch={arch} B={batch_sz} K={negs_sz} max_atoms={max_atoms}', flush=True)

    train_arr = np.asarray(d['train'], dtype=np.int64)
    if not math.isfinite(bio_oversample) or bio_oversample < 1:
        raise ValueError('bio oversample must be finite and at least 1')
    spectrum_weights = {int(i): sampling_weights(d['tims'][i], d['spectrum_libs'][i], bio_oversample) for i in train_arr}
    molecule_weights = np.asarray([spectrum_weights[int(i)].sum() for i in train_arr])
    if analog_pools and analog_pos_boost != 1.0:
        molecule_weights = molecule_weights * np.where([int(i) in analog_pools for i in train_arr], analog_pos_boost, 1.0)
    train_probs = molecule_weights / molecule_weights.sum()
    sampler = BatchSampler(d, train_arr, train_probs, spectrum_weights, spec_store['off'], analog_pools,
                           batch_sz, negs_sz, max_atoms, analog_frac)
    lib_counts = np.zeros(len(sampler.lib_names), np.int64)

    def to_gpu(b):
        s_t, pos_t, neg_t, ids_t, inv_t, dup_t = (
            torch.as_tensor(b[k]).to('cuda', non_blocking=True) for k in ('s_idx', 'pos', 'neg', 'ids', 'inverse', 'dup'))
        sx, sl = spec_store['x'][s_t], spec_store['l'][s_t]
        if augment:
            sx, sl = augment_spectra_gpu(sx, sl)
        return ((sx, sl, spec_store['m'][s_t], spec_store['a'][s_t]),
                pos_t, neg_t, ids_t, inv_t, gather_graphs(g_store, ids_t, b['n_atoms'], b['n_edges']), dup_t)

    def batch():
        return to_gpu(sampler.sample(rng))

    counts = fp[d['train']].float().sum(0)
    pw = ((len(d['train']) - counts) / (counts + 1)).clamp(1, 20)

    def _build_net(target_arch):
        if target_arch == 'hybrid':
            return HybridGraphSpecMol(**CFG).cuda()
        if target_arch == 'graph':
            g_cfg = {k: v for k, v in CFG.items() if k not in ('fp_drop_p', 'full_fp_zero_p')}
            return GraphSpecMol(**g_cfg).cuda()
        spec_keys = {k: v for k, v in CFG.items() if not k.startswith('graph_') and k not in ('fp_drop_p', 'full_fp_zero_p')}
        return SpecMol(**spec_keys).cuda()

    def loss_for(net, b, target_arch=arch):
        s, pos, neg, ids, inverse, g, dup = b
        with torch.autocast('cuda', dtype=amp_dtype):
            z, p, dp = net.encode_spectra(*s, return_desc=True)
            if target_arch == 'hybrid':
                m = net.encode_molecules(g, fp[ids].float(), desc[ids])
            elif target_arch == 'graph':
                m = net.encode_molecules(g, desc[ids])
            else:
                m = net.encode_molecules(fp[ids].float(), desc[ids])
            m = m[inverse]
        return training_loss(z, p, dp, m[:batch_sz], m[batch_sz:].view(batch_sz, negs_sz, -1),
                             fp[pos].float(), desc[pos], fp[neg].float(), dup, pw)

    if benchmark:
        timings = {}
        for label, t_arch in [('captain_bit_mlp_untrained', 'bit_mlp'), (f'{arch}_untrained', arch)]:
            torch.manual_seed(SEED)
            rng = np.random.default_rng(SEED)
            net = _build_net(t_arch).train()
            opt = build_optimizer(net, fused=True)
            scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
            times = []
            torch.cuda.reset_peak_memory_stats()
            for step in range(8):
                t = time.monotonic(); b = batch(); torch.cuda.synchronize(); prep = time.monotonic()-t
                t = time.monotonic(); opt.zero_grad(set_to_none=True)
                loss = loss_for(net, b, t_arch)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                torch.cuda.synchronize(); backward = time.monotonic()-t
                t = time.monotonic(); scaler.step(opt); scaler.update(); torch.cuda.synchronize()
                if step >= 3:
                    times.append(dict(batch_pack_h2d=prep, forward_backward=backward, optimizer=time.monotonic()-t))
            timings[label] = dict(warmup=3, steps=times, peak_bytes=torch.cuda.max_memory_allocated(),
                                  parameters=sum(p.numel() for p in net.parameters()))
            del opt, net, scaler
            torch.cuda.empty_cache()
        atomic_json(root / (report_prefix + '_speed.json'), timings)

    torch.manual_seed(SEED)
    net = _build_net(arch)
    warm_start_sha256 = None
    if init_ckpt is not None:
        warm_start_sha256 = hashlib.sha256(Path(init_ckpt).read_bytes()).hexdigest()
        sidecar = Path(init_ckpt).with_name(Path(init_ckpt).stem + '_result.json')
        prior = json.loads(sidecar.read_text())
        if prior.get('status') != 'complete' or prior.get('checkpoint_sha256') != warm_start_sha256 or prior.get('split_sha256') != hashlib.sha256((root / 'split.json').read_bytes()).hexdigest():
            raise ValueError('Warm-start checkpoint sidecar is incomplete or belongs to another split')
        ck0 = torch.load(init_ckpt, map_location='cuda', weights_only=True)
        net.load_state_dict(ck0['model'], strict=True)
        print(f'Warm-started from {init_ckpt}', flush=True)
    initial_mol = {k: v.detach().cpu().clone() for k, v in net.mol.state_dict().items()}
    opt = build_optimizer(net, lr=lr_peak, fused=True)
    qk = QKClip(net)
    try:
        net.encode_spectra = torch.compile(net.encode_spectra, mode='default', dynamic=True)
        print('torch.compile(encode_spectra, mode=default, dynamic=True) enabled', flush=True)
    except Exception as e:
        print('torch.compile skipped:', repr(e), flush=True)
    if compile_mol:
        try:
            net.mol.forward = torch.compile(net.mol.forward, mode='default', dynamic=True)
            print('torch.compile(mol.forward, mode=default, dynamic=True) enabled', flush=True)
        except Exception as e:
            print('torch.compile(mol) skipped:', repr(e), flush=True)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
    feeder = Prefetcher(sampler, SEED + 1) if prefetch else None
    stopper = MRRStopper(6, .002)
    source_hash = json.loads((root / 'source_manifest.json').read_text()) if (root / 'source_manifest.json').is_file() else {}
    def save():
        ck = hybrid_checkpoint(net) if is_hybrid else graph_checkpoint(net)
        ck.update(provenance=source_hash, seed=SEED, step=step,
                  training_contract=f'full-Muon-{amp}-b{batch_sz}-n{negs_sz}-{arch}-d{CFG["graph_depth"]}-aug{int(augment)}-bio{bio_oversample}-analog{analog_frac}x{analog_pos_boost}')
        atomic_write(best, lambda path: torch.save(ck, path))
    @torch.inference_mode()
    def evaluate(ids):
        net.eval()
        needed = sorted(set(int(j) for i in ids for j in d['candidates'][i]))
        embeddings = {}
        chunks, chunk, atoms = [], [], 0
        for i in needed:
            size = len(d['graphs'][i].atoms)
            if chunk and (atoms+size > MAX_EVAL_ATOMS or len(chunk) >= 64):
                chunks.append(chunk); chunk, atoms = [], 0
            chunk.append(i); atoms += size
        if chunk:
            chunks.append(chunk)
        for chunk in chunks:
            c_t = torch.as_tensor(chunk, device='cuda', dtype=torch.long)
            g = _gather_graphs(g_store, c_t)
            if is_hybrid:
                values = net.encode_molecules(g, fp[c_t].float(), desc[c_t]).float()
            else:
                values = net.encode_molecules(g, desc[c_t]).float()
            embeddings.update(zip(chunk, values))
        rankings, control, truths = {}, {}, {}
        for i in ids:
            t_idx = [int(spec_store['t_map'][spec_store['t_off'][i] + j]) for j in range(spec_store['t_cnt'][i])]
            s_t = torch.as_tensor(t_idx, device='cuda', dtype=torch.long)
            z, p = net.encode_spectra(spec_store['x'][s_t], spec_store['l'][s_t], spec_store['m'][s_t], spec_store['a'][s_t])
            candidates = d['candidates'][i]
            c_t = torch.as_tensor(candidates, device='cuda', dtype=torch.long)
            fp_scores = 2 * (fp[c_t].float() @ p.float().mean(0)) / 3239
            graph_scores = torch.stack([embeddings[int(j)] for j in candidates]) @ z.float().mean(0) / .1
            scores = fp_scores + graph_scores
            mid = d['keys'][i]
            labels = np.array([d['keys'][j] for j in candidates])
            rankings[mid] = labels[np.lexsort((labels, -scores.cpu().numpy()))].tolist()
            control[mid] = labels[np.lexsort((labels, -fp_scores.cpu().numpy()))].tolist()
            truths[mid] = {mid}
        net.train()
        return paired_metrics(control, rankings, truths)
    history, step = [], 0
    loss_sum = torch.zeros((), device='cuda')
    if init_ckpt is not None:
        baseline = evaluate(d['stop'])
        improved, _ = stopper.update(baseline['graph_mrr25'])
        if not improved:
            raise RuntimeError('Warm-start stop score is not finite')
        save()
        history.append(dict(step=0, seconds=time.monotonic()-start, mrr25=baseline['graph_mrr25'], bad=stopper.bad))
    fit_budget = int(fit_seconds if fit_seconds is not None else os.environ.get('FIT_SECONDS', '4800'))
    while time.monotonic()-start < fit_budget:
        t = time.monotonic()
        raw = feeder.get() if feeder is not None else sampler.sample(rng)
        lib_counts += np.bincount(raw['lib'], minlength=len(lib_counts))
        b = to_gpu(raw)
        lr = lr_peak * min(1, (step+1)/500) * (.05 + .95*.5*(1+math.cos(math.pi*min(1, (t-start)/fit_budget))))
        for group in opt.param_groups:
            group['lr'] = lr
        net.train(); opt.zero_grad(set_to_none=True)
        loss = loss_for(net, b)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt); scaler.update()
        loss_sum += loss.detach(); step += 1
        if step % 25 == 0:
            qk.clip(qk.probe(*b[0]))
        if step % 100 == 0:
            mean_loss = float(loss_sum) / 100
            if not math.isfinite(mean_loss):
                raise FloatingPointError('nonfinite graph loss')
            print('step', step, 'loss', mean_loss, 'seconds', time.monotonic()-start, flush=True)
            loss_sum.zero_()
        if step % 1000 == 0:
            result = evaluate(d['stop'])
            improved, stop = stopper.update(result['graph_mrr25'])
            history.append(dict(step=step, seconds=time.monotonic()-start,
                                mrr25=result['graph_mrr25'], bad=stopper.bad))
            if improved:
                save()
            atomic_json(root / (report_prefix + '_history.json'), history)
            print('stop split', history[-1], flush=True)
            if stop:
                break
    if step and (not history or history[-1]['step'] != step):
        result = evaluate(d['stop'])
        improved, _ = stopper.update(result['graph_mrr25'])
        history.append(dict(step=step, seconds=time.monotonic()-start, mrr25=result['graph_mrr25'], bad=stopper.bad))
        if improved:
            save()
    if feeder is not None:
        feeder.close()
    atomic_json(root / (report_prefix + '_history.json'), history)
    if not best.exists():
        raise RuntimeError('No finite stop evaluation after training; do not export random model')
    selected = torch.load(best, weights_only=True)
    selected_step = int(selected['step'])
    net.load_state_dict(selected['model'])
    mol_weight_delta = sum(float((v.detach().cpu()-initial_mol[k]).abs().sum())
                           for k, v in net.mol.state_dict().items())
    if not math.isfinite(mol_weight_delta) or (mol_weight_delta <= 0 and init_ckpt is None):
        raise RuntimeError('Molecule tower weights did not learn')
    stop = evaluate(d['stop'])
    audit = evaluate(d['audit'])
    for label, result in [('stop', stop), ('audit', audit)]:
        atomic_json(root / (report_prefix + '_' + label + '_paired.json'), result)
    proof = dict(status='complete', arch=arch, step=step, selected_step=selected_step,
                 warm_start_sha256=warm_start_sha256, warm_start_fallback=bool(init_ckpt is not None and selected_step == 0),
                 spectrum_source_counts={str(n): int(c) for n, c in zip(sampler.lib_names, lib_counts) if c}, seconds=time.monotonic()-start,
                 checkpoint=str(best.name),
                 checkpoint_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                 split_sha256=hashlib.sha256((root / 'split.json').read_bytes()).hexdigest(),
                 selected_on='stop only; audit evaluated once after best checkpoint reload',
                 control='trained spectrum head fingerprint-logit term only; molecule tower disabled',
                 graph_term_training_steps=step, mol_weight_l1_delta=mol_weight_delta,
                 optimizer='full Muon', amp=amp, compile_mol=bool(compile_mol), prefetch=bool(prefetch), batch=batch_sz, negs=negs_sz,
                 augment=bool(augment), bio_oversample=bio_oversample,
                 analog_frac=analog_frac, analog_pos_boost=analog_pos_boost,
                 analog_meta={k: v for k, v in (analog_meta or {}).items() if k != 'source_meta'},
                 stop={k:v for k,v in stop.items() if k != 'queries'},
                 audit={k:v for k,v in audit.items() if k != 'queries'})
    atomic_json(root / (report_prefix + '_result.json'), proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'prepare-analogs', 'fit'])
    p.add_argument('--analog-pools', type=Path, help='analog_pools.pt from analysis/build_analog_pools.py')
    p.add_argument('--analog-max-negs', type=int, default=32)
    p.add_argument('--analog-include-nonregen', action='store_true')
    p.add_argument('--analog-frac', type=float, default=0.0, help='share of each row\'s negatives drawn from its analog pool')
    p.add_argument('--analog-pos-boost', type=float, default=1.0, help='sampling weight multiplier for positives with analog pools')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--train', type=Path)
    p.add_argument('--arch', choices=['hybrid', 'graph'], default=ARCH)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--negs', type=int, default=NEGS)
    p.add_argument('--max-atoms', type=int, default=MAX_ATOMS)
    p.add_argument('--fit-seconds', type=int, default=None)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--bio-oversample', type=float, default=1.0)
    p.add_argument('--init-ckpt', type=Path, default=None)
    p.add_argument('--out-name', type=str, default=None)
    p.add_argument('--no-augment', action='store_true')
    p.add_argument('--no-benchmark', action='store_true')
    p.add_argument('--max-tims-spectra', type=int, default=6)
    p.add_argument('--max-other-spectra', type=int, default=24)
    p.add_argument('--amp', choices=['fp16', 'bf16'], default=os.environ.get('AMP', 'fp16'))
    p.add_argument('--compile-mol', action='store_true', help='EXPERIMENTAL: compiled graph tower stalled learning on a 4090 (loss flat at 8.15); off by default')
    p.add_argument('--no-prefetch', action='store_true')
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.mode == 'prepare':
        prepare(a.train, a.root, max_tims_spectra=a.max_tims_spectra, max_other_spectra=a.max_other_spectra)
    elif a.mode == 'prepare-analogs':
        prepare_analogs(a.root, a.analog_pools, max_negs=a.analog_max_negs, include_nonregen=a.analog_include_nonregen)
    else:
        fit(
            a.root,
            arch=a.arch,
            batch_sz=a.batch,
            negs_sz=a.negs,
            max_atoms=a.max_atoms,
            fit_seconds=a.fit_seconds,
            lr_peak=a.lr,
            bio_oversample=a.bio_oversample,
            train_parquet=a.train,
            init_ckpt=a.init_ckpt,
            out_name=a.out_name,
            augment=not a.no_augment,
            benchmark=not a.no_benchmark,
            max_tims_spectra=a.max_tims_spectra, max_other_spectra=a.max_other_spectra,
            analog_frac=a.analog_frac, analog_pos_boost=a.analog_pos_boost,
            amp=a.amp, compile_mol=a.compile_mol, prefetch=not a.no_prefetch,
        )
