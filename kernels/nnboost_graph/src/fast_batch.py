"""Vectorized batch sampling + background prefetch for train_graph_sweep.fit.

Same sampling distribution as the original per-row Python sampler:
  positives  weighted, without replacement      (draws with replacement, first occurrences kept)
  negatives  uniform without replacement from the molecule's train pool (with replacement if
             the pool is shorter than needed), plus k_a = min(len(analog pool), round(frac*negs))
             uniform without replacement from its analog pool
  spectrum   one per positive, drawn from that molecule's spectrum weights
The numpy work runs on a background thread so the GPU never waits for Python, and the
GPU-side graph gather takes its output sizes from the CPU, so it does not force a sync.
"""
import queue
import threading

import numpy as np
import torch


def _pad(rows, lengths):
    width = max(1, int(lengths.max()) if len(lengths) else 1)
    mat = np.zeros((len(rows), width), np.int64)
    for r, row in enumerate(rows):
        mat[r, :len(row)] = row
    return mat


class BatchSampler:
    def __init__(self, d, train_arr, train_probs, spectrum_weights, spec_off, analog_pools,
                 batch_sz, negs_sz, max_atoms, analog_frac):
        self.B, self.K, self.max_atoms = batch_sz, negs_sz, max_atoms
        self.train_arr = np.asarray(train_arr, np.int64)
        probs = np.asarray(train_probs, np.float64)
        self.pos_cdf = np.cumsum(probs)
        n_rows = len(self.train_arr)
        if batch_sz > np.count_nonzero(probs > 0):
            raise ValueError('batch larger than the number of sampleable positives')

        base = [np.asarray(d['train_pools'][int(i)], np.int64) for i in self.train_arr]
        self.base_len = np.asarray([len(b) for b in base], np.int64)
        if (self.base_len == 0).any():
            raise ValueError('empty train pool')
        self.base_mat = _pad(base, self.base_len)

        target = int(round(analog_frac * negs_sz)) if analog_frac > 0 else 0
        ap = [np.asarray(analog_pools.get(int(i), ()), np.int64) for i in self.train_arr]
        alen = np.asarray([len(a) for a in ap], np.int64)
        self.k_a = np.minimum(alen, target)
        self.ka_max = int(self.k_a.max()) if n_rows else 0
        self.analog_mat = _pad(ap, alen) if self.ka_max else None
        self.analog_len = alen

        # Spectrum choice: molecule row r owns the interval [r, r+1) of one flat CDF.
        weights = [np.asarray(spectrum_weights[int(i)], np.float64) for i in self.train_arr]
        cnt = np.asarray([len(w) for w in weights], np.int64)
        self.seg_start = np.r_[0, np.cumsum(cnt)[:-1]]
        self.seg_cnt = cnt
        self.cdf = np.concatenate([r + np.cumsum(w / w.sum()) for r, w in enumerate(weights)])
        libs = [str(lb) for i in self.train_arr for lb in d['spectrum_libs'][int(i)]]
        self.lib_names, self.lib_code = np.unique(np.asarray(libs, dtype=object).astype(str), return_inverse=True)
        self.spec_off = np.asarray(spec_off, np.int64)

        self.atom_cnt = np.asarray([len(g.atoms) for g in d['graphs']], np.int64)
        self.edge_cnt = np.asarray([g.edges.shape[1] for g in d['graphs']], np.int64)

    def _positives(self, rng):
        # Weighted draws with replacement, keeping first occurrences in draw order: exactly
        # sequential weighted sampling without replacement (numpy's replace=False, p=...).
        drawn = np.empty(0, np.int64)
        while True:
            more = np.searchsorted(self.pos_cdf, rng.random(2 * self.B) * self.pos_cdf[-1], side='right')
            drawn = np.r_[drawn, np.minimum(more, len(self.pos_cdf) - 1)]
            _, first = np.unique(drawn, return_index=True)
            if len(first) >= self.B:
                return drawn[np.sort(first)[:self.B]]

    def _negatives(self, rng, rows):
        B, K = len(rows), self.K
        L = self.base_len[rows]
        k_a = self.k_a[rows]
        k_b = K - k_a
        width = self.base_mat.shape[1]
        keys = rng.random((B, width))
        keys[np.arange(width)[None] >= L[:, None]] = 2.0
        order = np.argsort(keys, axis=1)[:, :K]
        repl = L < k_b
        if repl.any():
            order[repl] = (rng.random((int(repl.sum()), K)) * L[repl, None]).astype(np.int64)
        base_sel = np.take_along_axis(self.base_mat[rows], order, 1)
        if not self.ka_max:
            return base_sel
        aw = self.analog_mat.shape[1]
        akeys = rng.random((B, aw))
        akeys[np.arange(aw)[None] >= self.analog_len[rows, None]] = 2.0
        a_sel = np.take_along_axis(self.analog_mat[rows], np.argsort(akeys, axis=1)[:, :self.ka_max], 1)
        cand = np.concatenate([base_sel, a_sel], 1)
        mask = np.concatenate([np.arange(K)[None] < k_b[:, None],
                               np.arange(self.ka_max)[None] < k_a[:, None]], 1)
        return cand[mask].reshape(B, K)

    def sample(self, rng):
        for _ in range(100):
            rows = self._positives(rng)
            pos = self.train_arr[rows]
            neg = self._negatives(rng, rows)
            neg.sort(1)
            ids, inverse = np.unique(np.r_[pos, neg.ravel()], return_inverse=True)
            n_atoms = int(self.atom_cnt[ids].sum())
            if n_atoms <= self.max_atoms:
                break
        else:
            raise MemoryError(f'Unable to draw atom-budgeted batch (batch={self.B}, negs={self.K}, max_atoms={self.max_atoms})')
        flat = np.searchsorted(self.cdf, rows + rng.random(self.B), side='right')
        j = np.minimum(flat - self.seg_start[rows], self.seg_cnt[rows] - 1)
        flat = self.seg_start[rows] + j
        first = np.ones_like(neg, bool)
        first[:, 1:] = neg[:, 1:] != neg[:, :-1]
        return dict(pos=pos, neg=neg, ids=ids, inverse=inverse.astype(np.int64),
                    s_idx=self.spec_off[pos] + j, dup=np.isin(neg, pos) | ~first,
                    n_atoms=n_atoms, n_edges=int(self.edge_cnt[ids].sum()),
                    lib=self.lib_code[flat])


class Prefetcher:
    """Runs BatchSampler.sample on a daemon thread; yields pinned CPU tensors."""
    TENSORS = ('pos', 'neg', 'ids', 'inverse', 's_idx', 'dup')

    def __init__(self, sampler, seed, depth=4, pin=True):
        self.sampler, self.pin = sampler, pin
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                b = self.sampler.sample(self.rng)
                for k in self.TENSORS:
                    t = torch.from_numpy(np.ascontiguousarray(b[k]))
                    b[k] = t.pin_memory() if self.pin else t
                while not self.stop.is_set():
                    try:
                        self.q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        pass
        except BaseException as e:  # surface sampler errors in the training thread
            self.q.put(e)

    def get(self):
        b = self.q.get()
        if isinstance(b, BaseException):
            raise b
        return b

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


def gather_graphs(g_store, ids_t, n_atoms, n_edges):
    """GPU GraphBatch build; output sizes come from the CPU so nothing waits on the GPU."""
    from spec2mol_r_graph import GraphBatch
    dev = ids_t.device
    sizes = g_store['atom_cnt'][ids_t]
    cum_a = sizes.cumsum(0) - sizes
    n_graphs = int(ids_t.numel())
    graph_index = torch.repeat_interleave(torch.arange(n_graphs, device=dev), sizes, output_size=n_atoms)
    a_idx = torch.arange(n_atoms, device=dev) + torch.repeat_interleave(
        g_store['atom_off'][ids_t] - cum_a, sizes, output_size=n_atoms)
    if n_edges > 0:
        esizes = g_store['edge_cnt'][ids_t]
        cum_e = esizes.cumsum(0) - esizes
        e_idx = torch.arange(n_edges, device=dev) + torch.repeat_interleave(
            g_store['edge_off'][ids_t] - cum_e, esizes, output_size=n_edges)
        edges = g_store['edges'][:, e_idx].long() + torch.repeat_interleave(cum_a, esizes, output_size=n_edges)[None]
        bonds = g_store['bonds'][e_idx]
    else:
        edges = torch.zeros((2, 0), device=dev, dtype=torch.long)
        bonds = torch.zeros((0, g_store['bonds'].shape[1]), device=dev, dtype=torch.float32)
    return GraphBatch(g_store['atoms'][a_idx], edges, bonds, graph_index, sizes, n_graphs)
