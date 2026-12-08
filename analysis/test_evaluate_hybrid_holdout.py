"""Regression checks for split integrity and label-blind candidate generation."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import evaluate_hybrid_holdout as evaluation


class HybridHoldoutTest(TestCase):
    def test_split_rejects_overlap_and_shared_raw_aliases(self):
        split = {
            'retrieval_holdout': ['A', 'B'],
            'retrieval_raw_keys': {'A': ['rawA'], 'B': ['rawB']},
            'train': [], 'stop': [], 'audit': [],
        }
        self.assertEqual(evaluation.checked_holdout(split), {'rawA': 'A', 'rawB': 'B'})
        for partition in ('train', 'stop', 'audit'):
            with self.assertRaisesRegex(ValueError, f'overlaps {partition}'):
                evaluation.checked_holdout(dict(split, **{partition: ['A']}))
        with self.assertRaisesRegex(ValueError, 'multiple holdout queries'):
            evaluation.checked_holdout(dict(split, retrieval_raw_keys={'A': ['raw'], 'B': ['raw']}))

    def test_10_ppm_uses_measured_mass_and_keeps_misses(self):
        catalogue = {
            'keys': np.array(['decoy', 'truth', 'wide']),
            'smiles': np.array(['CCO', 'CCC', 'CCN']),
            'mass': np.array([100.0005, 100.003, 100.0015]),
        }
        models = dict.fromkeys(('old', 'depth5', 'depth7', 'hybrid'))
        with (patch.object(evaluation, 'encode_candidates', return_value=({}, {})) as encode,
              patch.object(evaluation, 'score_query', return_value=dict.fromkeys(models, np.ones(1)))):
            rows = evaluation.score_holdout(models, catalogue, {'truth': [(100.0, None, None)]}, 'cpu', None)
        self.assertEqual(encode.call_args.args[1], ['CCO'])
        self.assertEqual(rows[0]['candidates'], 1)
        self.assertFalse(rows[0]['truth_in_pool'])
        self.assertIsNone(rows[0]['baseline_rank'])
        self.assertIsNone(rows[0]['hybrid_ensemble_rank'])
        self.assertEqual(evaluation.paired_summary(rows, 'hybrid_ensemble_rank')['delta_mrr25'], 0)
