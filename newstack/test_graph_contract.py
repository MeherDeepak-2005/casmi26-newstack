"""CPU contract tests for HybridV2 + spec2mol_r_losses_v2 (Phase 4 gate)."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as V  # noqa: E402
import spec2mol_r_losses_v2 as LS  # noqa: E402
from hybrid_v2 import HybridV2, batch_from_store, graph_store  # noqa: E402

SMILES = ['CCO', 'OCC(O)CO', 'O=C1C=C(c2ccc(O)cc2)Oc2cc(O)cc(O)c21', 'COc1ccccc1O']


def make_store(smiles):
    keep = V.load_fp_keep()
    feats = [V.featurize(s, keep) for s in smiles]
    gs = [f[0] for f in feats]
    mols = dict(atoms=np.concatenate([g.atoms for g in gs]).astype(np.float16),
                edges=np.concatenate([g.edges for g in gs], 1).astype(np.int32),
                bonds=np.concatenate([g.bonds for g in gs]).astype(np.float16),
                atom_cnt=np.array([len(g.atoms) for g in gs]), edge_cnt=np.array([g.edges.shape[1] for g in gs]))
    fp = torch.as_tensor(np.unpackbits(np.stack([f[1] for f in feats]), axis=1)[:, :V.NB]).float()
    return graph_store(mols, 'cpu'), fp


def spectra(n, adduct=1, ce_known=1.0):
    x = torch.zeros(n, V.MAXP, 2)
    x[:, :3, 0] = torch.tensor([41.0, 77.0, 105.0])
    x[:, :3, 1] = torch.tensor([0.3, 1.0, 0.5])
    lengths = torch.full((n,), 3)
    prec = torch.full((n,), 150.0)
    ce = torch.full((n,), 30.0)
    ck = torch.full((n,), ce_known)
    meta = HybridV2.make_meta(prec, ce, ck, torch.ones(n), torch.ones(n, dtype=torch.long), lengths)
    return x, lengths, meta, torch.full((n,), adduct, dtype=torch.long), ce, ck, prec


class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        cls.net = HybridV2('S').eval()
        cls.store, cls.fp = make_store(SMILES)
        cls.lp = LS.LossParams()

    def forward_lists(self, net, fp=None):
        fp = self.fp if fp is None else fp
        x, l, meta, add, ce, ck, prec = spectra(2)
        z1, z2, logits = net.encode_spectra(x, l, meta, add)
        hg = net.mol_backbone(batch_from_store(self.store, torch.arange(4)))
        hf = net.fp_features(fp)
        cond = net.condition(add, ce, ck)
        lists = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
        e1, e2, e3 = net.mol_heads(hg[lists], hf[lists], cond[:, None])
        s_fp = LS.cont_tanimoto(torch.sigmoid(logits)[:, None], fp[lists])
        s1, s2 = (z1[:, None] * e1).sum(-1), (z2[:, None] * e2).sum(-1)
        return dict(z1=z1, z2=z2, logits=logits, e1=e1, e2=e2, e3=e3, s_fp=s_fp, s1=s1, s2=s2, hf=hf, hg=hg)

    # ---------------------------------------------------------------- SigLIP / KoLeo masking
    def test_siglip_ik14_positive_mask(self):
        z = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
        e = torch.nn.functional.normalize(torch.randn(3, 3, 8), dim=-1).requires_grad_(True)
        keys = torch.tensor([5, 5, 9])
        loss = LS.loss_global(z, e, keys, keys, self.lp)
        logits = (z[:, None] * e).sum(-1) * self.lp.siglip_t.exp() + self.lp.siglip_b
        y = torch.tensor([[1., 1., -1.], [1., 1., -1.], [-1., -1., 1.]])
        ref = -torch.nn.functional.logsigmoid(y * logits).sum() / 3
        self.assertTrue(torch.allclose(loss, ref))
        g, = torch.autograd.grad(loss, e)
        self.assertLess(float((g[0, 1] * z[0]).sum()), 0)   # same-ik14 off-diagonal pair is pulled together
        self.assertGreater(float((g[0, 2] * z[0]).sum()), 0)  # different ik14 pushed apart

    def test_koleo_identical_ik14_masked(self):
        v = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
        e = torch.cat([v[:1], v[:1], v[1:]])          # rows 0 and 1 identical vectors
        same = LS.loss_koleo(e, torch.tensor([0, 0, 1, 2, 3]))
        diff = LS.loss_koleo(e, torch.tensor([0, 4, 1, 2, 3]))
        self.assertTrue(torch.isfinite(same))
        self.assertLess(float(same), 5.0)
        self.assertGreater(float(diff), float(same) + 5.0)  # unmasked identical pair -> log(eps) blow-up
        lone = LS.loss_koleo(e[:2], torch.tensor([0, 0]))
        self.assertEqual(float(lone), 0.0)

    # ---------------------------------------------------------------- stop-grad isolation
    def test_list_res_stopgrad(self):
        net = HybridV2('S').train()
        o = self.forward_lists(net)
        logits = LS.list_logits(o['s_fp'], o['s1'], o['s2'], self.lp, torch.ones(2))
        loss = LS.loss_list_res(logits, torch.ones(2, 4, dtype=torch.bool))
        loss.backward()
        for prefix in ('fp_head.', 'z1_head.', 'e1_head.', 'fp_mlp.'):
            for n, p in net.named_parameters():
                if n.startswith(prefix):
                    self.assertTrue(p.grad is None or float(p.grad.abs().sum()) == 0.0, n)
        self.assertGreater(float(net.z2_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(net.e2_head[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(net.blocks[0].qkv.weight.grad.abs().sum()), 0)   # trunk via z2 only
        self.assertGreater(float(net.gnn[0].update[0].weight.grad.abs().sum()), 0)

    def test_e2_e3_no_fp_path(self):
        net = self.net
        fp = self.fp.clone().requires_grad_(True)
        o = self.forward_lists(net, fp)
        for k in ('e2', 'e3'):
            g = torch.autograd.grad(o[k].sum(), fp, retain_graph=True, allow_unused=True)[0]
            self.assertTrue(g is None or float(g.abs().sum()) == 0.0, k)
        g1 = torch.autograd.grad(o['e1'].sum(), fp, allow_unused=True)[0]
        self.assertGreater(float(g1.abs().sum()), 0)
        flipped = self.forward_lists(net, 1 - self.fp)
        self.assertTrue(torch.allclose(flipped['e2'], o['e2']) and torch.allclose(flipped['e3'], o['e3']))
        self.assertFalse(torch.allclose(flipped['e1'], o['e1']))

    # ---------------------------------------------------------------- floored z-score
    def test_floored_z_identical_lists(self):
        valid = torch.ones(3, 5, dtype=torch.bool)
        s = torch.tensor([[0.4] * 5, [0.4, 0.4 + 1e-9, 0.4, 0.4, 0.4], [0.1, 0.2, 0.3, 0.4, 0.5]], dtype=torch.float64)
        z = LS.floored_z(s, valid, 0.05)
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(float(z[0].abs().max()), 0.0)
        self.assertLess(float(z[1].abs().max()), 1e-6)
        ref = (s[2] - s[2].mean()) / s[2].std(unbiased=False)
        self.assertTrue(torch.allclose(z[2], ref))
        feats = {k: s.clone() for k in LS.FEATURES}
        sc = LS.calibrated_score(feats, valid, {k: 1.0 for k in LS.FEATURES}, {k: 0.05 for k in LS.FEATURES})
        self.assertTrue(torch.isfinite(sc).all())
        w = LS.calibrate(feats, valid, torch.tensor([0, 1, 4]), {k: 0.05 for k in LS.FEATURES})
        self.assertTrue(all(np.isfinite(v) for v in w.values()))

    # ---------------------------------------------------------------- UNKNOWN tokens + FiLM
    def test_unknown_tokens_film(self):
        net = HybridV2('S').train()
        with torch.no_grad():
            net.film.weight.normal_(0, 0.1)
        add0, ck0 = torch.zeros(2, dtype=torch.long), torch.zeros(2)
        c_a = net.condition(add0, torch.tensor([10., 60.]), ck0)
        expect = net.cond_adduct.weight[0] + net.unk_ce_cond
        self.assertTrue(torch.allclose(c_a, expect.expand(2, -1)))      # CE value ignored when unknown
        c_known = net.condition(torch.ones(2, dtype=torch.long), torch.tensor([10., 60.]), torch.ones(2))
        self.assertFalse(torch.allclose(c_known[0], c_known[1]))
        hg = net.mol_backbone(batch_from_store(self.store, torch.arange(4)))
        _, e2a, _ = net.mol_heads(hg[None], None, c_a[:1, None])
        _, e2k, _ = net.mol_heads(hg[None], None, c_known[:1, None])
        self.assertFalse(torch.allclose(e2a, e2k))                        # FiLM modulates the GNN heads
        (e2a.sum() + e2k.sum()).backward()
        self.assertGreater(float(net.unk_ce_cond.grad.abs().sum()), 0)
        self.assertGreater(float(net.cond_adduct.weight.grad[0].abs().sum()), 0)
        x, l, meta, add, ce, ck, prec = spectra(2, adduct=0, ce_known=0.0)
        z1, z2, lg = net.encode_spectra(x, l, meta, add)
        (z1.sum() + z2.sum()).backward()
        self.assertGreater(float(net.unk_ce.grad.abs().sum()), 0)
        self.assertGreater(float(net.adduct.weight.grad[0].abs().sum()), 0)
        self.assertEqual(float(meta[:, 1].abs().sum()), 0.0)

    def test_film_identity_at_init(self):
        net = HybridV2('S').eval()
        self.assertEqual(float(net.film.weight.abs().sum() + net.film.bias.abs().sum()), 0.0)
        hg = net.mol_backbone(batch_from_store(self.store, torch.arange(4)))
        hf = net.fp_features(self.fp)
        c_unk = net.condition(torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.zeros(1))
        c_k = net.condition(torch.tensor([7]), torch.tensor([40.0]), torch.ones(1))
        a, b = net.mol_heads(hg, hf, c_unk), net.mol_heads(hg, hf, c_k)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))          # gamma = 1, beta = 0 for every condition at step 0
        e2 = a[1]
        cos = e2 @ e2.T
        self.assertLess(float(cos[0, 1]), 0.999999)     # distinct molecules never collapse at init

    def test_peak_loss_and_score(self):
        net = HybridV2('S').train()
        hg = net.mol_backbone(batch_from_store(self.store, torch.arange(2)))
        _, _, e3 = net.mol_heads(hg, None, net.condition(torch.ones(2, dtype=torch.long), torch.full((2,), 30.), torch.ones(2)))
        mz = torch.tensor([[41., 77., 105., 60.], [41., 77., 105., 90.]])
        obs = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool)
        tgt = torch.log1p(100 * torch.tensor([[.3, 1., .5, 0.], [.3, 1., .5, 0.]]))
        pres, inten = net.peak_decode(e3, mz, torch.full((2,), 150.), torch.full((2,), 30.), torch.ones(2),
                                      torch.ones(2, dtype=torch.long))
        loss = LS.loss_peak(pres, inten, tgt, obs, torch.ones_like(obs))
        loss.backward()
        self.assertGreater(float(net.gnn[0].update[0].weight.grad.abs().sum()), 0)
        x, l, meta, add, ce, ck, prec = spectra(2)
        sc = net.peak_score(e3[:, None].expand(-1, 3, -1), x, l, prec, ce, ck, add)
        self.assertEqual(sc.shape, (2, 3))
        self.assertTrue(torch.isfinite(sc).all())

    def test_dot_decoder_and_bias_free_heads(self):
        net = HybridV2('S').eval()
        self.assertIsNone(net.e2_head[-1].bias)
        self.assertIsNone(net.e3_head[-1].bias)
        self.assertFalse(hasattr(net, 'peak_dec'))                   # no concatenated [e3, phi] MLP decoder
        from hybrid_v2 import E3
        mz = torch.tensor([[50., 80.], [60., 90.]])
        args = (torch.full((2,), 150.), torch.full((2,), 30.), torch.ones(2), torch.ones(2, dtype=torch.long))
        e3 = torch.nn.functional.normalize(torch.randn(2, E3), dim=-1)
        p1, i1 = net.peak_decode(e3, mz, *args)
        p2, i2 = net.peak_decode(-e3, mz, *args)                      # strict dot product: e3 -> -e3 flips the outputs
        self.assertTrue(torch.allclose(i1, -i2, atol=1e-6))
        self.assertTrue(torch.allclose(p1 - net.pres_bias, -(p2 - net.pres_bias), atol=1e-6))

    def test_anthraquinone_regioisomers_distinct_at_init(self):
        """2,6- vs 2,7-dihydroxyanthraquinone (OH ~9 bonds apart) must give distinct fp32 e2 at step 0."""
        from hybrid_v2 import dense_structure
        store, fp = make_store(['O=C1c2ccc(O)cc2C(=O)c2ccc(O)cc21', 'O=C1c2ccc(O)cc2C(=O)c2cc(O)ccc21'] + SMILES)
        torch.manual_seed(0)
        net = HybridV2('M')
        n = len(SMILES) + 2
        with torch.no_grad():
            net.train()
            net.mol_backbone(batch_from_store(store, torch.arange(n)))   # BN statistics
            net.eval()
            g = batch_from_store(store, torch.arange(2))
            _, rwse, dist, _ = dense_structure(g)
            self.assertFalse(torch.equal(torch.sort(dist[0].flatten())[0], torch.sort(dist[1].flatten())[0])
                             and torch.equal(torch.sort(rwse[:16], 0)[0], torch.sort(rwse[16:], 0)[0]))
            hg = net.mol_backbone(g)
            c = net.condition(torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.zeros(1))
            _, e2, e3 = net.mol_heads(hg, None, c)
        self.assertEqual(e2.dtype, torch.float32)
        self.assertLess(round(float(e2[0] @ e2[1]), 6), 1.0)
        self.assertLess(round(float(e3[0] @ e3[1]), 6), 1.0)

    def test_sorted_chunked_attention_equivalence(self):
        """Many size-sorted chunks == one whole-batch chunk (forward and backward), batch order preserved."""
        from hybrid_v2 import plan_chunks
        ids = torch.tensor([3, 0, 2, 1, 3, 2, 0, 1])                    # mixed sizes, repeated molecules
        torch.manual_seed(0)
        net = HybridV2('S').eval()
        g = batch_from_store(self.store, ids)
        self.assertGreater(len(plan_chunks(g.sizes, 300, 4)), 2)
        out = {}
        for tag, (budget, cap) in {'one': (1 << 30, 1 << 30), 'many': (300, 4)}.items():
            net.zero_grad()
            net.attn_budget, net.attn_chunk = budget, cap
            hg = net.mol_backbone(g)
            hg.pow(2).sum().backward()
            out[tag] = (hg.detach(), net.gps[0].qkv.weight.grad.clone(), net.rw_in.weight.grad.clone())
        for a, b in zip(out['one'], out['many']):
            self.assertTrue(torch.allclose(a, b, atol=1e-4, rtol=1e-4), float((a - b).abs().max()))

    def test_chunking_stress_230_atom_tail(self):
        """2,048 graphs incl. four 230-atom molecules: chunk cost stays within budget, tail chunks shrink,
        forward + backward run cleanly."""
        from hybrid_v2 import plan_chunks
        smi = SMILES + ['C' * 230]
        store, _ = make_store(smi)
        big = len(smi) - 1
        ids = torch.tensor([i % len(SMILES) for i in range(2044)] + [big] * 4)
        ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))]
        torch.manual_seed(0)
        net = HybridV2('M').train()
        g = batch_from_store(store, ids)
        self.assertEqual(int(g.sizes.max()), 230)
        chunks = plan_chunks(g.sizes, net.attn_budget, net.attn_chunk)
        cost = [len(c) * int(g.sizes[c].max()) ** 2 for c in chunks]
        self.assertLessEqual(max(cost), net.attn_budget)
        self.assertEqual(sorted(torch.cat(chunks).tolist()), list(range(len(ids))))
        self.assertLess(len(chunks[-1]), len(chunks[0]))                 # tail chunk holds only the big molecules
        self.assertLessEqual(len(chunks[-1]), net.attn_budget // 230 ** 2)
        hg = net.mol_backbone(g)
        c = net.condition(torch.zeros(len(ids), dtype=torch.long), torch.zeros(len(ids)), torch.zeros(len(ids)))
        _, e2, e3 = net.mol_heads(hg, None, c)
        (e2.sum() + e3.sum()).backward()
        self.assertTrue(torch.isfinite(net.gps[0].qkv.weight.grad).all())

    def test_fp_bias_init_and_tau_cap(self):
        bits = torch.zeros(10, V.NB)
        bits[:3, 0] = 1
        bits[:, 1] = 1
        b = LS.np_logodds_bias(bits)
        self.assertAlmostEqual(float(b[0]), float(np.log(0.3 / 0.7)), places=4)
        self.assertEqual(float(b[1]), 6.0)
        self.assertEqual(float(b[2]), -6.0)
        lp = LS.LossParams()
        with torch.no_grad():
            lp.tau_2.fill_(0.5)
        self.assertAlmostEqual(float(lp.taus()[2]), 0.10, places=6)

    # ---------------------------------------------------------------- 3,176-bit alignment
    def test_fp_shape_alignment(self):
        keep = V.load_fp_keep()
        self.assertEqual(keep.shape, (3176,))
        self.assertEqual(self.net.fp_head.out_features, V.NB)
        self.assertEqual(self.net.fp_mlp[0].in_features, V.NB)
        from rdkit import Chem
        mol = Chem.MolFromSmiles(SMILES[2])
        full = V.fp_full(mol)
        self.assertEqual(full.shape, (V.NB_FULL,))
        self.assertTrue(np.array_equal(self.fp[2].numpy().astype(np.uint8), full[keep]))
        x, l, meta, add, *_ = spectra(1)
        self.assertEqual(self.net.encode_spectra(x, l, meta, add)[2].shape, (1, 3176))
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / 'fp_keep_idx.npy'
            np.save(bad, keep[::-1].copy())
            with self.assertRaises(ValueError):
                V.load_fp_keep(bad)
            good = Path(d) / 'ok.npy'
            shutil.copy(V.FP_KEEP_PATH, good)
            self.assertTrue(np.array_equal(V.load_fp_keep(good), keep))


if __name__ == '__main__':
    unittest.main(verbosity=2)
