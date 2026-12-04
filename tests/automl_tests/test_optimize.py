"""C3: optimize_model() contract."""
import math
import unittest

import numpy as np

from netml.automl.models import get_models
from netml.automl.optimize import grid_params, optimize_model, sample_params
from netml.automl.types import (
    Categorical, Float, Int, ModelConfig, OptimizationResult, SearchConfig,
)

from tests.automl_tests import make_data, pending

SPACE = {
    'c': Categorical(('a', 'b')),
    'f': Float(1e-3, 1.0, log=True),
    'i': Int(1, 5),
}


class _Broken:
    """A detector whose fit always raises."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X, y=None):
        raise RuntimeError('boom')

    def decision_function(self, X):
        raise RuntimeError('unreachable')


class TestSampling(unittest.TestCase):

    @pending
    def test_sample_within_bounds(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            p = sample_params(SPACE, rng)
            self.assertEqual(set(p), set(SPACE))
            self.assertIn(p['c'], ('a', 'b'))
            self.assertTrue(1e-3 <= p['f'] <= 1.0)
            self.assertIsInstance(p['i'], int)
            self.assertTrue(1 <= p['i'] <= 5)

    @pending
    def test_sample_reproducible(self):
        a = [sample_params(SPACE, np.random.default_rng(7)) for _ in range(3)]
        b = [sample_params(SPACE, np.random.default_rng(7)) for _ in range(3)]
        self.assertEqual(a, b)

    @pending
    def test_grid_respects_budget(self):
        grid = grid_params(SPACE, n_trials=6)
        self.assertLessEqual(len(grid), 6)
        self.assertGreater(len(grid), 0)


class TestOptimizeModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_val, cls.y_val = make_data()

    @pending
    def test_result_contract(self):
        config = get_models(['IF'])[0]
        search = SearchConfig(n_trials=3, random_state=0)
        result = optimize_model(config, self.X_train, self.X_val, self.y_val, search)

        self.assertIsInstance(result, OptimizationResult)
        self.assertEqual(result.model_name, 'IF')
        self.assertLessEqual(len(result.trials), 3)
        self.assertEqual(result.best_score, max(t.score for t in result.trials if t.ok))
        self.assertGreater(result.best_score, 0.9)
        self.assertIsNotNone(result.best_model)
        scores = result.best_model.decision_function(self.X_val)
        self.assertEqual(scores.shape, (len(self.X_val),))

    @pending
    def test_reproducible(self):
        config = get_models(['KDE'])[0]
        search = SearchConfig(n_trials=4, random_state=1)
        a = optimize_model(config, self.X_train, self.X_val, self.y_val, search)
        b = optimize_model(config, self.X_train, self.X_val, self.y_val, search)
        self.assertEqual([t.params for t in a.trials], [t.params for t in b.trials])

    @pending
    def test_failed_trials_are_recorded(self):
        config = ModelConfig('BROKEN', factory=_Broken, search_space={'x': Int(1, 3)})
        search = SearchConfig(n_trials=2)
        result = optimize_model(config, self.X_train, self.X_val, self.y_val, search)
        self.assertEqual(len(result.trials), 2)
        self.assertTrue(all(not t.ok and 'boom' in t.error for t in result.trials))
        self.assertTrue(math.isnan(result.best_score))
        self.assertIsNone(result.best_model)
        self.assertEqual(result.best_params, {})

    @pending
    def test_pca_components_clipped(self):
        """n_components above the feature width must not fail the trial."""
        config = get_models(['PCA'])[0]
        X_train, X_val, y_val = make_data(d=2)
        result = optimize_model(config, X_train, X_val, y_val, SearchConfig(n_trials=5))
        self.assertTrue(all(t.ok for t in result.trials))

    @pending
    def test_single_class_validation_rejected(self):
        config = get_models(['IF'])[0]
        with self.assertRaises(ValueError):
            optimize_model(config, self.X_train, self.X_val, np.zeros(len(self.X_val)))


if __name__ == '__main__':
    unittest.main()
