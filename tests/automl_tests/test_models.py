"""C2: model registry, default search spaces, and the shared param specs."""
import inspect
import unittest

from netml.automl import models
from netml.automl.types import Categorical, Float, Int, ModelConfig, SearchConfig

from tests.automl_tests import make_data


class TestParamSpecs(unittest.TestCase):

    def test_valid(self):
        Categorical(['a'])
        Float(0.0, 1.0)
        Float(1e-3, 1.0, log=True)
        Int(1, 10)

    def test_invalid(self):
        bad = (
            lambda: Categorical(()),
            lambda: Float(1.0, 0.0),
            lambda: Float(0.0, 1.0, log=True),
            lambda: Float(0.0, float('inf')),
            lambda: Int(1.5, 3),
            lambda: Int(True, 3),
        )
        for make in bad:
            with self.assertRaises(ValueError):
                make()

    def test_search_config(self):
        SearchConfig()
        for kwargs in ({'strategy': 'bayes'}, {'n_trials': 0}, {'n_trials': 2.0},
                       {'timeout_s': 0}):
            with self.assertRaises(ValueError):
                SearchConfig(**kwargs)


class TestRegistry(unittest.TestCase):

    def test_default_models_registered(self):
        names = [c.name for c in models.get_models(skip_unavailable=False)]
        self.assertEqual(names, ['OCSVM', 'IF', 'KDE', 'GMM', 'PCA', 'AE'])

    def test_get_by_name_keeps_order(self):
        self.assertEqual([c.name for c in models.get_models(['KDE', 'IF'])], ['KDE', 'IF'])

    def test_unknown_name(self):
        with self.assertRaises(KeyError):
            models.get_models(['NOPE'])

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            models.register_model(models.get_models(['IF'])[0])

    def test_unavailable_skipped(self):
        fake = ModelConfig('FAKE', factory=dict, requires=('no_such_module_xyz',))
        models.register_model(fake)
        try:
            self.assertNotIn('FAKE', [c.name for c in models.get_models()])
            self.assertIn('FAKE', [c.name for c in models.get_models(skip_unavailable=False)])
        finally:
            del models._REGISTRY['FAKE']

    def test_search_space_keys_are_constructor_args(self):
        """A typo in a search space would otherwise surface only mid-search."""
        for config in models.get_models():
            detector = config.build()
            accepted = inspect.signature(type(detector).__init__).parameters
            for key in list(config.search_space) + list(config.default_params):
                self.assertIn(key, accepted, f'{config.name}: {key!r} is not a constructor arg')

    def test_defaults_fit_and_score(self):
        X_train, X_eval, _ = make_data()
        for config in models.get_models():
            detector = config.build()
            self.assertEqual(detector.name, config.name)
            detector.fit(X_train)
            self.assertEqual(detector.decision_function(X_eval).shape, (len(X_eval),))


if __name__ == '__main__':
    unittest.main()
