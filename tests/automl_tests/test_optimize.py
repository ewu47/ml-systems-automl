"""C3: optimize_model() contract."""
import math
import unittest

import numpy as np

from netml.automl.models import get_models
from netml.automl.optimize import (
    clip_search_space, grid_params, optimize_model, sample_params,
)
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
    def test_sample_log_int_and_degenerate_bounds(self):
        space = {
            'h': Int(8, 64, log=True),
            'one': Int(3, 3),
            'fixed': Float(0.5, 0.5),
            'k': Categorical(('rbf',)),
        }
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = sample_params(space, rng)
            self.assertIsInstance(p['h'], int)
            self.assertTrue(8 <= p['h'] <= 64)
            self.assertEqual(p['one'], 3)
            self.assertEqual(p['fixed'], 0.5)
            self.assertEqual(p['k'], 'rbf')

    @pending
    def test_sample_log_float_spreads_over_decades(self):
        rng = np.random.default_rng(0)
        draws = [sample_params({'g': Float(1e-4, 10.0, log=True)}, rng)['g']
                 for _ in range(500)]
        # Log-uniform: roughly 1/5 of draws per decade, so a fair share
        # lands below 1e-3; a linear draw would almost never go there.
        self.assertGreater(sum(d < 1e-3 for d in draws), 50)

    @pending
    def test_sample_hits_every_categorical_choice(self):
        rng = np.random.default_rng(0)
        space = {'c': Categorical(('full', 'diag', 'tied', 'spherical'))}
        seen = {sample_params(space, rng)['c'] for _ in range(100)}
        self.assertEqual(seen, {'full', 'diag', 'tied', 'spherical'})

    @pending
    def test_grid_respects_budget(self):
        grid = grid_params(SPACE, n_trials=6)
        self.assertLessEqual(len(grid), 6)
        self.assertGreater(len(grid), 0)

    @pending
    def test_grid_covers_every_categorical_choice(self):
        space = {
            'kernel': Categorical(('gaussian', 'tophat', 'exponential')),
            'bandwidth': Float(1e-2, 10.0, log=True),
        }
        grid = grid_params(space, n_trials=20)
        self.assertEqual({p['kernel'] for p in grid},
                         {'gaussian', 'tophat', 'exponential'})
        # 3 kernels x 6 bandwidths: the leftover budget goes to the numeric
        self.assertEqual(len(grid), 18)

    @pending
    def test_grid_does_not_waste_budget_on_capped_params(self):
        space = {
            'nu': Float(0.01, 0.5),
            'gamma': Float(1e-4, 10.0, log=True),
            'kernel': Categorical(('rbf',)),
        }
        grid = grid_params(space, n_trials=20)
        self.assertEqual(len(grid), 20)
        self.assertEqual({p['kernel'] for p in grid}, {'rbf'})

    @pending
    def test_grid_int_capped_at_range(self):
        grid = grid_params({'i': Int(1, 5)}, n_trials=20)
        self.assertEqual(sorted(p['i'] for p in grid), [1, 2, 3, 4, 5])
        self.assertTrue(all(isinstance(p['i'], int) for p in grid))

    @pending
    def test_grid_categoricals_exceed_budget(self):
        space = {
            'a': Categorical(tuple('abcd')),
            'b': Categorical(tuple('xyz')),
            'f': Float(0.0, 1.0),
        }
        grid = grid_params(space, n_trials=6)
        self.assertLessEqual(len(grid), 6)
        self.assertEqual({p['f'] for p in grid}, {0.5})

    @pending
    def test_grid_unique_configs(self):
        grid = grid_params(SPACE, n_trials=20)
        keys = {tuple(sorted(p.items())) for p in grid}
        self.assertEqual(len(keys), len(grid))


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
    def test_grid_strategy(self):
        config = get_models(['GMM'])[0]
        search = SearchConfig(strategy='grid', n_trials=8)
        result = optimize_model(config, self.X_train, self.X_val, self.y_val, search)
        self.assertEqual([t.params for t in result.trials],
                         grid_params(config.search_space, 8))
        self.assertEqual({t.params['covariance_type'] for t in result.trials},
                         {'full', 'diag', 'tied', 'spherical'})

    @pending
    def test_best_model_is_the_best_trials_model(self):
        config = get_models(['IF'])[0]
        result = optimize_model(config, self.X_train, self.X_val, self.y_val,
                                SearchConfig(n_trials=3, random_state=0))
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(self.y_val, result.best_model.decision_function(self.X_val))
        self.assertAlmostEqual(val_auc, result.best_score)

    @pending
    def test_timeout_stops_new_trials(self):
        config = get_models(['IF'])[0]
        search = SearchConfig(n_trials=20, timeout_s=1e-9)
        result = optimize_model(config, self.X_train, self.X_val, self.y_val, search)
        self.assertEqual(len(result.trials), 1)  # at least one trial always runs

    @pending
    def test_mismatched_widths_rejected(self):
        config = get_models(['IF'])[0]
        with self.assertRaises(ValueError):
            optimize_model(config, self.X_train, self.X_val[:, :2], self.y_val)

    def test_clip_search_space(self):
        space = {'n_components': Int(1, 10), 'c': Categorical(('a',))}
        clipped = clip_search_space('PCA', space, n_train=100, d=3)
        self.assertEqual(clipped['n_components'], Int(1, 3))
        self.assertIs(clipped['c'], space['c'])
        self.assertEqual(clip_search_space('GMM', space, n_train=5, d=3)['n_components'],
                         Int(1, 5))
        self.assertEqual(clip_search_space('IF', space, n_train=5, d=3), space)

    @pending
    def test_single_class_validation_rejected(self):
        config = get_models(['IF'])[0]
        with self.assertRaises(ValueError):
            optimize_model(config, self.X_train, self.X_val, np.zeros(len(self.X_val)))


if __name__ == '__main__':
    unittest.main()
