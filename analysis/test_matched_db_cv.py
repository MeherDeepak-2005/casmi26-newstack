import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import matched_db_cv as cv


class MatchedCVTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([{'molecule_id': f'q{i}', 'candidate_id': f'c{j}', 'label': int(j == 0), 'x': float(i * 3 + j)} for i in range(10) for j in range(3)])

    def test_folds_cover_queries_once_and_are_disjoint(self):
        folds = cv.make_folds(self.df)
        self.assertTrue(np.array_equal(folds, cv.make_folds(self.df)))
        self.assertEqual(set(folds), set(range(5)))
        for _, indices in self.df.groupby('molecule_id').indices.items():
            self.assertEqual(len(set(folds[indices])), 1)

    def test_ties_rank_by_candidate_id(self):
        frame = pd.DataFrame({'molecule_id':['q','q','q'], 'candidate_id':['z','a','b']})
        np.testing.assert_array_equal(cv.ranks(frame, [1,1,2]), [3,2,1])

    def test_oof_prediction_coverage(self):
        class FakeModel:
            def __init__(self, **kwargs): pass
            def fit(self, x, y):
                self.training = set(x[:, 0]); return self
            def predict_proba(self, x):
                assert not (self.training & set(x[:, 0])), 'Held-out candidates seen during fitting'
                return np.column_stack([np.full(len(x), .75), np.full(len(x), .25)])
        self.df['fold'] = cv.make_folds(self.df)
        with patch.object(cv, 'HistGradientBoostingClassifier', FakeModel):
            pred = cv.fit_oof(self.df, ['x'])
        np.testing.assert_array_equal(pred, np.full(len(self.df), .25))

    def test_join_missing_and_duplicate_fail(self):
        left = self.df[cv.KEYS]
        with self.assertRaisesRegex(ValueError, 'Key mismatch'): cv.exact_join(left, left.iloc[:-1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'): cv.exact_join(left, pd.concat([left, left.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, 'Key mismatch'): cv.exact_join(left.iloc[:-1], left)

    def test_prepare_aligns_shuffled_scores_and_tracks_missing_sources(self):
        sc = pd.DataFrame({'molecule_id':['q1','q1','q2','q2'], 'candidate_id':['a','b','c','d']})
        truth = sc.iloc[[0, 2]].copy()
        mc = sc.rename(columns={'molecule_id':'molecule', 'candidate_id':'candidate_key'}).copy()
        mc['scenario'] = 'structure_in_pool_no_reference'
        mc['popularity'] = [np.nan, 2., 3., 4.]
        mc['pool_source'] = 1; mc['lib_max'] = [1., np.nan, 1., 1.]
        mc['is_truth'] = [True, False, True, False]
        pm = pd.DataFrame({'key':['a','b','c','d'], 'mass':[1.,2.,3.,4.], 'n_heavy':[1,2,3,4], 'src':[1,1,1,1], 'train_sid':[0,1,2,3], 'np_likeness':[np.nan,1.,2.,3.]})
        scores = sc.copy()
        for name in cv.SCORES.values(): scores[name] = [11.,22.,33.,44.]
        scores = scores.iloc[[3,1,0,2]]
        prepared, _, source, transformed = cv.prepare(sc, truth, mc, pm, scores)
        self.assertEqual(prepared.spec2mol_r_score.tolist(), [11.,22.,33.,44.])
        self.assertEqual(source['popularity']['missing_or_nonfinite'], 1)
        self.assertEqual(source['lib_max']['missing_or_nonfinite'], 1)
        self.assertEqual(source['np_likeness']['missing_or_nonfinite'], 1)
        self.assertEqual(transformed['pop_f']['imputed'], 0)
        self.assertEqual(prepared.label.tolist(), [1,0,1,0])
        features = [feature for arm in cv.arm_features().values() for feature in arm]
        self.assertFalse(any('truth' in x or 'label' in x or x.endswith('_id') or 'lightgbm' in x.lower() or 'metfrag' in x.lower() for x in features))

    def test_missing_score_fails(self):
        sc = self.df[cv.KEYS]
        truth = sc[sc.candidate_id == 'c0']
        scores = sc.copy()
        for c in cv.SCORES.values(): scores[c] = 1.
        with self.assertRaisesRegex(ValueError, 'Key mismatch'):
            cv.prepare(sc, truth, pd.DataFrame(), pd.DataFrame(), scores.iloc[:-1])

if __name__ == '__main__': unittest.main()
