"""C4: split_data(), evaluate(), run_automl(), and the report."""
import tempfile
import pathlib
import unittest

import numpy as np

from netml.automl.models import get_models
from netml.automl.pipeline import evaluate, run_automl, split_data
from netml.automl.report import RANKING_COLUMNS, export, ranking_table
from netml.automl.types import AutoMLResults, FeatureSet, SearchConfig

from tests.automl_tests import make_data, pending


def feature_sets():
    X_train, X_eval, y_eval = make_data()
    X = np.vstack([X_train, X_eval])
    y = np.r_[np.zeros(len(X_train)), y_eval]
    return {'A': FeatureSet('A', X, y), 'B': FeatureSet('B', X[:, :2], y)}


class TestSplit(unittest.TestCase):

    @pending
    def test_split_shapes_and_normal_only_train(self):
        fs = feature_sets()['A']
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(fs.X, fs.y, val_size=0.2, test_size=0.2)
        n = len(fs.X)
        self.assertAlmostEqual(len(X_va) / n, 0.2, delta=0.02)
        self.assertAlmostEqual(len(X_te) / n, 0.2, delta=0.02)
        self.assertEqual(len(X_tr), len(y_tr))
        self.assertTrue(np.all(y_tr == 0))          # anomalies dropped from train
        self.assertEqual(set(y_va), {0, 1})         # stratified
        self.assertEqual(set(y_te), {0, 1})


class TestEvaluate(unittest.TestCase):

    @pending
    def test_auc_on_easy_data(self):
        X_train, X_eval, y_eval = make_data()
        model = get_models(['IF'])[0].build()
        model.fit(X_train)
        self.assertGreater(evaluate(model, X_eval, y_eval), 0.9)


class TestRunAutoML(unittest.TestCase):

    @pending
    def test_end_to_end_on_features(self):
        results = run_automl(feature_sets=feature_sets(), models=['IF', 'KDE'],
                             search_config=SearchConfig(n_trials=2))
        self.assertIsInstance(results, AutoMLResults)
        pairs = {(r.representation, r.model_name) for r in results.results}
        self.assertEqual(pairs, {('A', 'IF'), ('A', 'KDE'), ('B', 'IF'), ('B', 'KDE')})
        self.assertTrue(all(r.test_score is not None for r in results.results))
        self.assertIs(results.best, max(results.results, key=lambda r: r.test_score))

    @pending
    def test_needs_exactly_one_input(self):
        with self.assertRaises(ValueError):
            run_automl()
        with self.assertRaises(ValueError):
            run_automl('x.pcap', feature_sets=feature_sets())


class TestReport(unittest.TestCase):

    @pending
    def test_ranking_and_export(self):
        results = run_automl(feature_sets=feature_sets(), models=['IF'],
                             search_config=SearchConfig(n_trials=2))
        table = ranking_table(results)
        self.assertEqual(tuple(table.columns), RANKING_COLUMNS)
        self.assertEqual(list(table['rank']), list(range(1, len(table) + 1)))
        self.assertTrue(table['test_score'].is_monotonic_decreasing)
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in ('.csv', '.json', '.md'):
                out = pathlib.Path(tmp) / f'ranking{suffix}'
                export(results, out)
                self.assertGreater(out.stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
