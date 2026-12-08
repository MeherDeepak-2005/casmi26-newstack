"""CPU-only synthetic validation for the optional graph molecule encoder."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spec2mol_r_graph import ATOM_DIM, BOND_DIM, MoleculeGraph, molecule_graph, batch_graphs
from spec2mol_r_graph_model import GraphSpecMol, HybridGraphSpecMol
from spec2mol_r_graph_inference import (graph_checkpoint, load_graph_model, graph_candidate_scores,
                                       graph_training_loss, score_graph_candidates,
                                       hybrid_checkpoint, load_hybrid_model,
                                       hybrid_training_loss, score_hybrid_candidates)
from train_graph_sweep import augment_spectra_gpu, sampling_weights
from spec2mol_r_inference import load_model
import spec2mol_r_features as FEAT
import spec2mol_r_spectrum as SPEC
from spec2mol_r_model import SpecMol
from muon import assign_params, build_optimizer, QKClip


class GraphContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(71)
        cls.smiles = ['CCCO', 'CC(O)C', 'c1ccccc1O']
        cls.graphs = [molecule_graph(s) for s in cls.smiles]
        features = [FEAT.structure_features(s) for s in cls.smiles]
        cls.fp = torch.tensor(np.stack([f[0] for f in features]), dtype=torch.float32)
        cls.desc = torch.tensor(np.stack([f[1] for f in features]))
        cls.spectra = [SPEC.spectrum([40., 71., 100.], [1., 2., 1.], 150., '[M+H]+',
                                    'positive', 20., 'timsTOF') for _ in range(2)]
        cls.spectrum_batch = (torch.tensor(np.stack([s[0] for s in cls.spectra])),
                              torch.tensor([s[1] for s in cls.spectra]),
                              torch.tensor(np.stack([s[2] for s in cls.spectra])),
                              torch.tensor([s[3] for s in cls.spectra]))

    def net(self):
        return GraphSpecMol(width=16, heads=2, layers=1, emb=12, ffn_dim=24,
                            graph_width=16, graph_depth=2).eval()

    def test_featurization_connectivity_and_stereo(self):
        g = self.graphs[0]
        self.assertEqual(g.atoms.shape, (4, ATOM_DIM))
        self.assertEqual(g.edges.shape, (2, 6)); self.assertEqual(g.bonds.shape, (6, BOND_DIM))
        edges = {tuple(x) for x in g.edges.T}
        self.assertTrue(all((j, i) in edges for i, j in edges))
        ring = molecule_graph('c1ccccc1')
        self.assertEqual(ring.atoms[:, 22].sum(), 6)  # explicit ring-atom flag
        self.assertEqual(ring.bonds[:, 6].sum(), 12)
        self.assertIsNone(molecule_graph(''))
        self.assertIsNone(molecule_graph('bad-smiles'))
        a, b = molecule_graph('C[C@H](O)Cl'), molecule_graph('C[C@@H](O)Cl')
        for name in ['atoms', 'edges', 'bonds']:
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))

    def test_batch_offsets_and_no_bond_graphs(self):
        single = molecule_graph('[Na+]')
        self.assertEqual(single.edges.shape, (2, 0))
        self.assertEqual(single.bonds.shape, (0, 7))
        batch = batch_graphs([single, self.graphs[0], self.graphs[0]])
        self.assertEqual(batch.num_graphs, 3)
        self.assertEqual(batch.sizes.tolist(), [1, 4, 4])
        self.assertEqual(batch.graph_index.tolist(), [0, 1, 1, 1, 1, 2, 2, 2, 2])
        torch.testing.assert_close(batch.edges[:, :6], torch.tensor(self.graphs[0].edges + 1))
        torch.testing.assert_close(batch.edges[:, 6:], torch.tensor(self.graphs[0].edges + 5))
        self.assertTrue(torch.equal(batch.graph_index[batch.edges[0]], batch.graph_index[batch.edges[1]]))
        with torch.no_grad():
            z = self.net().encode_molecules(batch_graphs([single]), torch.zeros(1, 24))
        self.assertTrue(torch.isfinite(z).all())
        with self.assertRaises(ValueError): batch_graphs([])
        with self.assertRaises(ValueError): batch_graphs([None])
        invalid = MoleculeGraph(single.atoms, np.array([[0], [1]]), np.zeros((1, 7), np.float32))
        with self.assertRaises(ValueError): batch_graphs([invalid])

    def test_batch_and_atom_permutation_invariance(self):
        net = self.net()
        with torch.no_grad():
            together = net.encode_molecules(batch_graphs(self.graphs), self.desc)
            separate = torch.cat([net.encode_molecules(batch_graphs([g]), self.desc[i:i+1]) for i, g in enumerate(self.graphs)])
            g = self.graphs[2]
            perm = np.arange(len(g.atoms))[::-1].copy()
            inverse = np.argsort(perm)
            reordered = MoleculeGraph(g.atoms[perm].copy(), inverse[g.edges], g.bonds.copy())
            changed = net.encode_molecules(batch_graphs([reordered]), self.desc[2:3])
        torch.testing.assert_close(together, separate, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(together[2:3], changed, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(together.norm(dim=-1), torch.ones(3))

    def test_default_graph_tower_shape(self):
        net = GraphSpecMol().eval()
        self.assertEqual(len(net.mol.layers), 3)
        self.assertEqual(net.mol.atom.out_features, 128)
        with torch.no_grad():
            z = net.encode_molecules(batch_graphs(self.graphs), self.desc)
        self.assertEqual(z.shape, (3, 256))
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(3))
        self.assertEqual(len(assign_params(net)[0]), 41)

    def test_connectivity_not_only_atom_feature_pooling(self):
        net = self.net()
        g = self.graphs[0]
        # Same atom/descriptor values, but remove the final two directed edges.
        # This isolates message connectivity from degree/ring scalar features.
        disconnected = MoleculeGraph(g.atoms.copy(), g.edges[:, :-2].copy(), g.bonds[:-2].copy())
        with torch.no_grad():
            z = net.encode_molecules(batch_graphs([g, disconnected]), self.desc[:1].expand(2, -1))
        self.assertGreater((z[0]-z[1]).abs().max().item(), 1e-6)

    def test_distinct_connectivity_can_change_representation(self):
        net = self.net()
        # Hold descriptors identical: distinction must come from graph, not scalar chemistry.
        desc = self.desc[:1].expand(2, -1)
        with torch.no_grad():
            z = net.encode_molecules(batch_graphs(self.graphs[:2]), desc)
        self.assertGreater((z[0]-z[1]).abs().max().item(), 1e-5)
        with self.assertRaises(TypeError): net.encode_molecules(self.fp, self.desc)
        with self.assertRaises(ValueError): net.encode_molecules(batch_graphs(self.graphs))

    def test_spectrum_weights_and_outputs_unchanged(self):
        cfg = dict(width=16, heads=2, layers=1, emb=12, ffn_dim=24)
        torch.manual_seed(123); comparison = SpecMol(**cfg).eval()
        torch.manual_seed(123); graph = GraphSpecMol(graph_width=16, graph_depth=2, **cfg).eval()
        for name, value in comparison.state_dict().items():
            if not name.startswith('mol.'):
                torch.testing.assert_close(value, graph.state_dict()[name], rtol=0, atol=0)
        with torch.no_grad():
            a = comparison.encode_spectra(*self.spectrum_batch, return_desc=True)
            b = graph.encode_spectra(*self.spectrum_batch, return_desc=True)
        for x, y in zip(a, b): torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_score_matches_manual_and_chunking(self):
        net = self.net()
        with torch.no_grad():
            z, p = net.encode_spectra(*self.spectrum_batch)
            graph = batch_graphs(self.graphs)
            expected = net.encode_molecules(graph, self.desc) @ z.mean(0)/.1 + 2*(self.fp @ p.mean(0))/3239
            direct = graph_candidate_scores(net, graph, self.fp, self.desc, z.mean(0), p.mean(0))
        torch.testing.assert_close(expected, direct)
        for size in [1, 2, 8]:
            actual = score_graph_candidates(net, self.spectra, self.smiles + ['bad-smiles'], size)
            np.testing.assert_allclose(actual[:3], expected.numpy(), atol=2e-6, rtol=2e-5)
            self.assertTrue(np.isneginf(actual[3]))
        with self.assertRaises(ValueError): score_graph_candidates(net, [], self.smiles)
        with self.assertRaises(ValueError): score_graph_candidates(net.train(), self.spectra, self.smiles)

    def test_contrastive_backward_and_full_muon_step(self):
        net = self.net().train()
        pos = batch_graphs(self.graphs[:2]); neg = batch_graphs([self.graphs[2], self.graphs[2]])
        nfp = self.fp[2:3].repeat(2, 1)[:, None]
        nd = self.desc[2:3].repeat(2, 1)[:, None]
        optimizer = build_optimizer(net, lr=3e-4)
        loss = graph_training_loss(net, self.spectrum_batch, pos, neg, self.fp[:2], self.desc[:2],
                                   nfp, nd, torch.zeros(2, 1, dtype=torch.bool), torch.ones(3239))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for name in ['mol.atom.weight', 'mol.bond.weight', 'mol.layers.0.message.0.weight',
                     'mol.readout.0.weight', 'blocks.0.qkv.weight', 'fp_head.weight', 'desc_head.weight']:
            self.assertGreater(dict(net.named_parameters())[name].grad.abs().sum().item(), 0., name)
        before = net.mol.atom.weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, net.mol.atom.weight))
        muon, decay, adam = assign_params(net)
        assigned = [id(p) for p, _ in muon] + [id(p) for p in decay+adam]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(assigned), {id(p) for p in net.parameters()})
        self.assertEqual({id(p) for p, _ in muon}, {id(m.weight) for m in net.modules() if isinstance(m, torch.nn.Linear)})
        self.assertTrue(all(torch.isfinite(v).all() for v in QKClip(net).probe(*self.spectrum_batch).values()))

    def test_checkpoint_version_boundaries(self):
        net = self.net()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'graph.pt'
            ck = graph_checkpoint(net); torch.save(ck, path)
            restored = load_graph_model(path)
            np.testing.assert_allclose(score_graph_candidates(net, self.spectra, self.smiles),
                                       score_graph_candidates(restored, self.spectra, self.smiles))
            with self.assertRaisesRegex(ValueError, 'contract'): load_model(path)
            ck['contract'] = 'captain-3239-24-12-v1'; torch.save(ck, path)
            with self.assertRaisesRegex(ValueError, 'graph checkpoint'): load_graph_model(path)
            ck = graph_checkpoint(net); ck['graph_features'] = 'different'; torch.save(ck, path)
            with self.assertRaisesRegex(ValueError, 'graph checkpoint'): load_graph_model(path)

    def test_cooldown_weights_retained_spectrum_sources(self):
        flags = [True, False]
        sources = ['enveda-180', 'riken']
        np.testing.assert_allclose(sampling_weights(flags, sources, 1), [.75, .25])
        np.testing.assert_allclose(sampling_weights(flags, sources, 4), [.75, 1.0])
        self.assertEqual(sampling_weights([False], ['riken'], 4).sum(), 4)
        self.assertEqual(sampling_weights([True], ['enveda-180'], 4).sum(), 1)
        self.assertEqual(sampling_weights([False], [None], 4).sum(), 1)

    def test_hybrid_model_muon_checkpoint_and_augment(self):
        net = HybridGraphSpecMol(width=16, heads=2, layers=1, emb=12, ffn_dim=24,
                                 graph_width=16, graph_depth=2, fp_drop_p=0.40, full_fp_zero_p=0.20).train()
        pos = batch_graphs(self.graphs[:2]); neg = batch_graphs([self.graphs[2], self.graphs[2]])
        nfp = self.fp[2:3].repeat(2, 1)[:, None]
        nd = self.desc[2:3].repeat(2, 1)[:, None]
        optimizer = build_optimizer(net, lr=3e-4)
        loss = hybrid_training_loss(net, self.spectrum_batch, pos, neg, self.fp[:2], self.desc[:2],
                                    nfp, nd, torch.zeros(2, 1, dtype=torch.bool), torch.ones(3239))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name in ['mol.atom.weight', 'mol.bond.weight', 'mol.g_proj.0.weight',
                     'mol.fp_proj.0.weight', 'mol.readout.0.weight', 'blocks.0.qkv.weight']:
            self.assertGreater(dict(net.named_parameters())[name].grad.abs().sum().item(), 0., name)
        optimizer.step()
        muon, decay, adam = assign_params(net)
        assigned = [id(p) for p, _ in muon] + [id(p) for p in decay + adam]
        self.assertEqual(set(assigned), {id(p) for p in net.parameters()})

        # Eval mode must be deterministic and round-trip cleanly through hybrid checkpoint
        net.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'hybrid.pt'
            torch.save(hybrid_checkpoint(net), path)
            restored = load_hybrid_model(path)
            s1 = score_hybrid_candidates(net, self.spectra, self.smiles + ['bad-smiles'])
            s2 = score_hybrid_candidates(restored, self.spectra, self.smiles + ['bad-smiles'])
            np.testing.assert_allclose(s1[:3], s2[:3], atol=1e-6)
            self.assertTrue(np.isneginf(s1[3]))

        # GPU-style spectrum jitter must preserve valid sorted peaks and base peak = 1.0
        x_in, l_in, _, _ = self.spectrum_batch
        x_aug, l_aug = augment_spectra_gpu(x_in.clone(), l_in.clone())
        self.assertEqual(x_aug.shape, x_in.shape)
        self.assertTrue((l_aug >= 1).all() and (l_aug <= l_in).all())
        for i, nl in enumerate(l_aug.tolist()):
            self.assertTrue((x_aug[i, :nl, 0] > 0).all())
            self.assertAlmostEqual(float(x_aug[i, :nl, 1].max()), 1.0, places=5)
            if nl < x_in.shape[1]:
                self.assertTrue((x_aug[i, nl:, 0] == 0).all())


if __name__ == '__main__':
    unittest.main()
