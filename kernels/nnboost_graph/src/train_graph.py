"""Single graph experiment orchestrator; imports immutable implementation modules.

No model/graph implementation here. One fit, 5400 s cap including final audit.
The notebook separately bounds preparation and the whole training subprocess.
"""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from multiprocessing import Pool
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_graph import molecule_graph, batch_graphs
from spec2mol_r_graph_model import GraphSpecMol
from spec2mol_r_graph_inference import graph_checkpoint
from spec2mol_r_model import SpecMol
from spec2mol_r_training import training_loss, MRRStopper
from muon import build_optimizer, QKClip
from ranking import paired_metrics

SEED = 20261205
BATCH, NEGS, MAX_ATOMS, MAX_EVAL_ATOMS = 64, 16, 65536, 32768
CFG = dict(nb=3239, ndesc=24, nmeta=12, width=256, heads=8, layers=4, emb=256,
           dropout=.15, fp_dropout=.1, nfreq=20, npair_freq=12, nadd=11, ffn_dim=640,
           graph_width=192, graph_depth=5, graph_dropout=.15)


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


def prepare(train, output):
    start = time.monotonic()
    # Bound CPU spectra cache: at most six tims + six other spectra per raw
    # connectivity identity. Retain first qualifying rows, no label-based choice.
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
            if count[bucket] >= 6 or d['adduct'][j] not in SPEC.ADDUCTS:
                continue
            s = SPEC.spectrum(d['ms2_mzs'][j], d['ms2_normalized_intensities'][j],
                              d['precursor_mz'][j], d['adduct'][j], d['ionization_mode'][j],
                              d['collision_energy_ev'][j], d['instrument_type'][j])
            if s is not None and s[1] >= 3:
                spectra.setdefault(k, []).append((s, tims))
                count[bucket] += 1
        print('scan', sum(len(s) for s in spectra.values()), 'spectra', len(smiles), 'molecules', flush=True)
    # Cache unique molecular features and graphs once on CPU, shared by every step.
    workers = min(8, os.cpu_count() or 1)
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
    keys, formulas, smis, fps, descs, graphs, all_spectra, all_tims, libs = [], [], [], [], [], [], [], [], []
    for canonical, raw_keys in sorted(groups.items()):
        rows = [(s, t) for raw in raw_keys for s, t in spectra.get(raw, [])]
        if not rows:
            continue
        # Canonical aliases never cross train/stop/audit. Use a single stable
        # representative feature set, pooling spectra of all aliases.
        f = mapped[raw_keys[0]]
        chosen = [s for s, t in rows if t][:6] + [s for s, t in rows if not t][:6]
        ts = [True] * min(6, sum(t for _, t in rows)) + [False] * min(6, sum(not t for _, t in rows))
        keys.append(canonical); formulas.append(f[1]); smis.append(f[2])
        fps.append(f[3]); descs.append(f[4]); graphs.append(f[5])
        all_spectra.append(chosen); all_tims.append(ts)
        libs.append(set().union(*(origins[k] for k in raw_keys)))
    fp, desc = np.stack(fps).astype(np.uint8), np.stack(descs).astype(np.float32)
    n = len(keys)
    np_ids = {i for i, lib in enumerate(libs) if 'enveda-np-examples' in lib}
    tims = [i for i, lib in enumerate(libs) if 'enveda-180' in lib and any(all_tims[i]) and i not in np_ids]
    tims.sort(key=lambda i: digest(str(SEED) + keys[i]))
    # Reserve audit FIRST; never pass these IDs to checkpoint selection.
    audit = tims[:500]
    stop = [i for i in sorted(np_ids) if any(all_tims[i])] + tims[500:1000]
    hold = np_ids | set(tims[:1500])
    train_ids = [i for i in range(n) if i not in hold and len(graphs[i].atoms) <= 256]
    if len(train_ids) < BATCH or not stop or not audit:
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

    eval_near = build_pools(stop + audit, list(range(n)), 127)
    pools = {i: np.r_[i, eval_near[i]].astype(np.int64) for i in stop + audit}
    train_pools = build_pools(train_ids, train_ids, 128)
    payload = dict(keys=keys, formulas=formulas, smiles=smis, fp=fp, desc=desc, graphs=graphs,
                   spectra=all_spectra, tims=all_tims, train=train_ids, stop=stop, audit=audit,
                   candidates=pools, train_pools=train_pools)
    torch.save(payload, output / 'prepared.pt')
    proof = dict(seed=SEED, train=[keys[i] for i in train_ids], stop=[keys[i] for i in stop],
                 audit=[keys[i] for i in audit], molecules=n, invalid_features=invalid,
                 spectra=sum(map(len, all_spectra)), seconds=time.monotonic()-start,
                 split_contract='canonical-tautomer16x32-K14-disjoint; audit first500 stable-hash enveda180',
                 candidates_sha256=digest([(keys[i], [keys[j] for j in pools[i]]) for i in stop+audit]))
    (output / 'split.json').write_text(json.dumps(proof, indent=1))
    print({k: len(v) if isinstance(v, list) else v for k, v in proof.items()}, flush=True)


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


def fit(root):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    d = torch.load(root / 'prepared.pt', weights_only=False)
    fp, desc, spec_store, g_store = _build_resident_stores(d, 'cuda')
    print(f'GPU resident VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB', flush=True)

    def batch():
        for attempt in range(100):
            pos = rng.choice(d['train'], BATCH, replace=False)
            neg = np.stack([rng.choice(d['train_pools'][int(i)], NEGS, replace=len(d['train_pools'][int(i)]) < NEGS) for i in pos])
            neg.sort(1)
            ids, inverse = np.unique(np.r_[pos, neg.ravel()], return_inverse=True)
            if sum(len(d['graphs'][i].atoms) for i in ids) <= MAX_ATOMS:
                break
        else:
            raise MemoryError('Unable to draw atom-budgeted batch')
        s_idx = []
        for i in pos:
            tc = spec_store['t_cnt'][i]
            if tc and rng.random() < .5:
                s_idx.append(int(spec_store['t_map'][spec_store['t_off'][i] + int(rng.integers(tc))]))
            else:
                s_idx.append(int(spec_store['off'][i] + int(rng.integers(spec_store['cnt'][i]))))
        s_t = torch.as_tensor(s_idx, device='cuda', dtype=torch.long)
        pos_t = torch.as_tensor(pos, device='cuda', dtype=torch.long)
        neg_t = torch.as_tensor(neg, device='cuda', dtype=torch.long)
        ids_t = torch.as_tensor(ids, device='cuda', dtype=torch.long)
        inv_t = torch.as_tensor(inverse, device='cuda', dtype=torch.long)
        first = np.ones_like(neg, bool); first[:, 1:] = neg[:, 1:] != neg[:, :-1]
        return ((spec_store['x'][s_t], spec_store['l'][s_t], spec_store['m'][s_t], spec_store['a'][s_t]),
                pos_t, neg_t, ids_t, inv_t, _gather_graphs(g_store, ids_t),
                torch.as_tensor(np.isin(neg, pos) | ~first, device='cuda'))
    counts = fp[d['train']].float().sum(0)
    pw = ((len(d['train']) - counts)/(counts+1)).clamp(1, 20)
    def loss_for(net, b, graph=True):
        s, pos, neg, ids, inverse, g, dup = b
        with torch.autocast('cuda', dtype=torch.float16):
            z, p, dp = net.encode_spectra(*s, return_desc=True)
            m = net.encode_molecules(g if graph else fp[ids].float(), desc[ids])
            m = m[inverse]
        return training_loss(z, p, dp, m[:BATCH], m[BATCH:].view(BATCH, NEGS, -1),
                             fp[pos].float(), desc[pos], fp[neg].float(), dup, pw)
    # Single-step timings with explicit warm-up; no parallel control experiment.
    # Control is the immutable captain bit-MLP at same architecture/batch/optimizer.
    timings = {}
    for label, model in [('captain_bit_mlp_untrained', SpecMol), ('graph_untrained', GraphSpecMol)]:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        spec_keys = {k: v for k, v in CFG.items() if not k.startswith('graph_')}
        net = (model(**CFG) if model is GraphSpecMol else model(**spec_keys)).cuda().train()
        opt = build_optimizer(net, fused=True)
        scaler = torch.amp.GradScaler('cuda')
        times = []
        torch.cuda.reset_peak_memory_stats()
        for step in range(8):
            t = time.monotonic(); b = batch(); torch.cuda.synchronize(); prep = time.monotonic()-t
            t = time.monotonic(); opt.zero_grad(set_to_none=True)
            loss = loss_for(net, b, model is GraphSpecMol)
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
    (root / 'speed.json').write_text(json.dumps(timings, indent=1))
    torch.manual_seed(SEED)
    net = GraphSpecMol(**CFG).cuda()
    initial_graph = {k: v.detach().cpu().clone() for k, v in net.mol.state_dict().items()}
    opt = build_optimizer(net, fused=True)
    qk = QKClip(net)
    # Compile fixed-shape spectrum encoder for 1.38x throughput (summary.md Part 1).
    # Note: QKClip probes qkv directly via net.blocks[i], unaffected by compiling encode_spectra.
    try:
        net.encode_spectra = torch.compile(net.encode_spectra, mode='default', dynamic=True)
        print('torch.compile(encode_spectra, mode=default, dynamic=True) enabled', flush=True)
    except Exception as e:
        print('torch.compile skipped:', repr(e), flush=True)
    scaler = torch.amp.GradScaler('cuda')
    stopper = MRRStopper(6, .002)
    best = root / 'graph_best.pt'
    source_hash = json.loads((root / 'source_manifest.json').read_text())
    def save():
        ck = graph_checkpoint(net)
        ck.update(provenance=source_hash, seed=SEED, step=step,
                  training_contract='full-Muon-fp16-b64-n16-g192d5-sameformula-resident-compile-v2')
        torch.save(ck, best)
    @torch.inference_mode()
    def evaluate(ids):
        net.eval()
        needed = sorted(set(int(j) for i in ids for j in d['candidates'][i]))
        embeddings = {}
        # Cache embeddings ONCE per evaluation, bounded by atom count and count.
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
            # Stable ties by candidate key, not truth-first array position.
            labels = np.array([d['keys'][j] for j in candidates])
            rankings[mid] = labels[np.lexsort((labels, -scores.cpu().numpy()))].tolist()
            control[mid] = labels[np.lexsort((labels, -fp_scores.cpu().numpy()))].tolist()
            truths[mid] = {mid}
        net.train()
        return paired_metrics(control, rankings, truths)
    history, step, loss_sum = [], 0, 0.
    fit_budget = int(os.environ.get('FIT_SECONDS', '4800'))
    # Whole fit incl benchmark + final audit <= budget + audit margin.
    while time.monotonic()-start < fit_budget:
        t = time.monotonic()
        b = batch()
        lr = 3e-4 * min(1, (step+1)/500) * (.05 + .95*.5*(1+math.cos(math.pi*min(1, (t-start)/fit_budget))))
        for group in opt.param_groups:
            group['lr'] = lr
        net.train(); opt.zero_grad(set_to_none=True)
        loss = loss_for(net, b)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite graph loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt); scaler.update()
        loss_sum += float(loss.detach()); step += 1
        if step % 25 == 0:
            qk.clip(qk.probe(*b[0]))
        if step % 100 == 0:
            print('step', step, 'loss', loss_sum/100, 'seconds', time.monotonic()-start, flush=True)
            loss_sum = 0.
        if step % 1000 == 0:
            result = evaluate(d['stop'])
            improved, stop = stopper.update(result['graph_mrr25'])
            history.append(dict(step=step, seconds=time.monotonic()-start,
                                mrr25=result['graph_mrr25'], bad=stopper.bad))
            if improved:
                save()
            (root / 'history.json').write_text(json.dumps(history, indent=1))
            print('stop split', history[-1], flush=True)
            if stop:
                break
    if not best.exists():
        raise RuntimeError('No stop evaluation completed; do not export random graph')
    net.load_state_dict(torch.load(best, weights_only=True)['model'])
    graph_weight_delta = sum(float((v.detach().cpu()-initial_graph[k]).abs().sum())
                             for k, v in net.mol.state_dict().items())
    if not math.isfinite(graph_weight_delta) or graph_weight_delta <= 0:
        raise RuntimeError('Graph tower weights did not learn')
    stop = evaluate(d['stop'])
    # First and ONLY audit evaluation, after checkpoint selection is finished.
    audit = evaluate(d['audit'])
    for label, result in [('stop', stop), ('audit', audit)]:
        (root / (label + '_paired.json')).write_text(json.dumps(result, indent=1))
    proof = dict(status='complete', step=step, seconds=time.monotonic()-start,
                 checkpoint_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                 selected_on='stop only; audit evaluated once after best checkpoint reload',
                 control='trained graph model fingerprint-logit term only; graph embedding disabled',
                 graph_term_training_steps=step, graph_weight_l1_delta=graph_weight_delta,
                 optimizer='full Muon', amp='float16',
                 stop={k:v for k,v in stop.items() if k != 'queries'},
                 audit={k:v for k,v in audit.items() if k != 'queries'})
    (root / 'result.json').write_text(json.dumps(proof, indent=1))
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'fit'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--train', type=Path)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.mode == 'prepare':
        prepare(a.train, a.root)
    else:
        fit(a.root)
