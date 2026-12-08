from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from capture_pre_lightgbm import NOTEBOOK, inject_capture, pool_deduplicate, score_rows, source_cells
from replay_pre_lightgbm import ARMS, demands, rank_candidates, replay_forward


class ShortlistReplayTest(TestCase):
    def setUp(self):
        self.candidates = pd.DataFrame({
            'molecule_id': pd.Categorical(['q'] * 4, categories=['q', 'unused']),
            'candidate_id': list('abcd'), 'smiles': ['CCC', 'CCO', 'CCN', 'CCF'],
            'lightgbm_score': [5, 4, 0, 1], 'graph_fp_score': [0, 3, 5, np.nan],
        })
        self.truth = pd.DataFrame({'molecule_id': ['q', 'empty'], 'candidate_id': ['c', 'z']})

    def test_arms_use_same_budget_and_shared_forward_scores(self):
        plan, records = rank_candidates(self.candidates, self.truth, 2, .5)
        self.assertEqual(plan.groupby('arm').size().to_dict(), dict.fromkeys(ARMS, 2))
        short = {arm: group['candidate_id'].tolist() for arm, group in plan.groupby('arm')}
        self.assertEqual(short['lightgbm'], ['a', 'b'])
        self.assertEqual(short['graph_fp'], ['c', 'b'])
        self.assertNotIn('unused', plan['molecule_id'].tolist())
        requests = demands(plan)
        self.assertEqual(len(requests), 3)
        forward = requests.assign(forward_score=requests['candidate_id'].map({'a': .1, 'b': .2, 'c': 1}))
        with self.assertRaisesRegex(ValueError, 'union'):
            replay_forward(plan, forward.iloc[:1], self.truth, records)
        replay_forward(plan, forward, self.truth, records)
        self.assertEqual(records[1]['forward']['graph_fp'], 1)
        self.assertIsNone(records[1]['forward']['lightgbm'])

    def test_pinned_boundary_and_production_duplicate_policy(self):
        _, cells = source_cells(NOTEBOOK)
        cell = inject_capture(cells[39])
        compile(cell, 'capture', 'exec')
        self.assertLess(cell.index('capture_scores(mid, C, score)'), cell.index('order = np.argsort'))
        raw = score_rows('q', SimpleNamespace(key=['a', 'a', 'b'], smiles=['CCO', 'CCC', 'CCN'],
                                              pid=[10, 11, -1]), np.array([.2, .4, .3]))
        frame = pd.DataFrame(raw, columns=['molecule_id', 'candidate_id', 'smiles', 'lightgbm_score', 'pool_row'])
        selected = pool_deduplicate(frame)
        self.assertEqual(selected['smiles'].tolist(), ['CCC', 'CCN'])
        self.assertEqual(selected['pool_row'].tolist(), [11, -1])

    def test_capture_includes_generated_candidates_before_topn(self):
        _, cells = source_cells(NOTEBOOK)
        query = pd.DataFrame([{'molecule_id': 'q', 'precursor_mz': 100., 'adduct': '[M+H]+',
                               'ms2_mzs': [50.], 'ms2_normalized_intensities': [1.],
                               'ionization_mode': 'positive', 'collision_energy_ev': [20.]}])
        candidate = SimpleNamespace(key=['a', 'b'], smiles=['CCC', 'CCO'],
                                    formula=['C3H8', 'C2H6O'], pid=[0, -1])
        rows = []
        scope = dict(pd=pd, np=np, REPLAY_QUERIES=query, TOPN=1, time=SimpleNamespace(time=lambda: 0),
                     T0=0, P=SimpleNamespace(key=['a']), find=lambda filename: filename,
                     FEATURES=[], chem=SimpleNamespace(neutral_mass=lambda mz, adduct: mz),
                     V=SimpleNamespace(run=lambda spectra, target: (candidate, np.empty((2, 0)),
                                                                  np.empty((2, 0)), [], {})),
                     rank_score=lambda matrix, names: np.array([.9, .1]),
                     capture_scores=lambda mid, c, scores: rows.extend(score_rows(mid, c, scores)))
        with patch.object(np, 'load', return_value=np.array([0.])):
            exec(compile(inject_capture(cells[39]), 'capture', 'exec'), scope)
        self.assertEqual(scope['n_err'], 0)
        self.assertEqual(scope['BASE']['q'][1], ['a'])
        self.assertEqual(rows, [('q', 'a', 'CCC', .9, 0), ('q', 'b', 'CCO', .1, -1)])
