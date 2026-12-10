"""C4: split_data(), evaluate(), run_automl(), and the report."""
import json
import math
import pathlib
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

from netml.automl.models import get_models
from netml.automl.pipeline import evaluate, run_automl, split_data
from netml.automl.report import RANKING_COLUMNS, export, ranking_table
from netml.automl.types import (
    AutoMLResults, FeatureSet, OptimizationResult, SearchConfig, Trial,
)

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


#
# C4 tests that do not wait for C3: optimize_model() is replaced by a stand-in
#


def fake_optimize(config, X_train, X_val, y_val, search_config=None, *, verbose=0):
    """Fit the default configuration once; a stand-in for C3's optimize_model()."""
    model = config.build()
    model.fit(X_train)
    score = evaluate(model, X_val, y_val)
    return OptimizationResult(config.name, {}, score, trials=[Trial({}, score)],
                              best_model=model)


def failed_optimize(config, X_train, X_val, y_val, search_config=None, *, verbose=0):
    """What optimize_model() returns when every trial fails."""
    return OptimizationResult(config.name, {}, math.nan,
                              trials=[Trial({'x': 1}, math.nan, error='boom')])


def patch_optimize(fake=fake_optimize):
    return mock.patch('netml.automl.pipeline.optimize_model', side_effect=fake)


def make_results(*scores):
    """AutoMLResults from (representation, model, test_score, val_score) tuples."""
    return AutoMLResults(results=[
        OptimizationResult(model, {'k': 1}, val, trials=[Trial({'k': 1}, val)],
                           representation=rep, test_score=test)
        for rep, model, test, val in scores])


class TestSplitEdgeCases(unittest.TestCase):

    def setUp(self):
        fs = feature_sets()['A']
        self.X, self.y = fs.X, fs.y

    def test_partitions_every_row_when_keeping_anomalies(self):
        X_tr, y_tr, X_va, _, X_te, _ = split_data(self.X, self.y, normal_only_train=False)
        self.assertEqual(len(X_tr) + len(X_va) + len(X_te), len(self.X))
        self.assertIn(1, set(y_tr))
        rows = {tuple(r) for X in (X_tr, X_va, X_te) for r in X}
        self.assertEqual(len(rows), len(self.X))          # no row in two splits

    def test_random_state_controls_the_split(self):
        a = split_data(self.X, self.y, random_state=7)
        b = split_data(self.X, self.y, random_state=7)
        c = split_data(self.X, self.y, random_state=8)
        for x, z in zip(a, b):
            np.testing.assert_array_equal(x, z)
        self.assertFalse(np.array_equal(a[0], c[0]))

    def test_rejects_bad_inputs(self):
        n = len(self.y)
        cases = {
            'one class': dict(y=np.zeros(n)),
            'two anomalies': dict(y=np.r_[np.zeros(n - 2), 1, 1]),
            'no normal label 0': dict(y=np.where(self.y == 1, 1, -1)),
            'val_size 0': dict(val_size=0),
            'test_size 1': dict(test_size=1.0),
            'sizes sum to 1': dict(val_size=0.5, test_size=0.5),
        }
        for name, kwargs in cases.items():
            y = kwargs.pop('y', self.y)
            with self.subTest(name), self.assertRaises(ValueError):
                split_data(self.X, y, **kwargs)

    def test_val_and_test_keep_both_classes_with_few_anomalies(self):
        # stratifying 10 rows with 3 anomalies leaves val with none
        with self.assertRaises(ValueError):
            split_data(np.arange(10.0)[:, None], np.r_[np.zeros(7), np.ones(3)])


class TestEvaluateEdgeCases(unittest.TestCase):

    def test_rejects_unknown_metric_and_one_class(self):
        X_train, X_eval, y_eval = make_data()
        model = get_models(['IF'])[0].build()
        model.fit(X_train)
        with self.assertRaises(ValueError):
            evaluate(model, X_eval, y_eval, metric='f1')
        with self.assertRaises(ValueError):
            evaluate(model, X_eval, np.zeros(len(y_eval)))


class TestRunAutoMLWithStandIn(unittest.TestCase):

    def test_every_pair_is_searched_and_tested(self):
        config = SearchConfig(n_trials=2)
        with patch_optimize() as opt:
            results = run_automl(feature_sets=feature_sets(), models=['IF', 'KDE'],
                                 search_config=config)
        self.assertEqual(opt.call_count, 4)
        self.assertTrue(all(call.args[4] is config for call in opt.call_args_list))
        pairs = {(r.representation, r.model_name) for r in results.results}
        self.assertEqual(pairs, {('A', 'IF'), ('A', 'KDE'), ('B', 'IF'), ('B', 'KDE')})
        self.assertTrue(all(r.test_score > 0.9 for r in results.results))
        self.assertIs(results.best, max(results.results, key=lambda r: r.test_score))

    def test_train_passed_to_c3_has_no_anomalies(self):
        fs = feature_sets()['A']
        with patch_optimize() as opt:
            run_automl(feature_sets={'A': fs}, models=['IF'])
        X_train = opt.call_args.args[1]
        anomalies = {tuple(r) for r in fs.X[fs.y == 1]}
        self.assertFalse(anomalies & {tuple(r) for r in X_train})

    def test_default_search_config_uses_random_state(self):
        with patch_optimize():
            results = run_automl(feature_sets=feature_sets(), models=['IF'], random_state=3)
        self.assertEqual(results.search_config.random_state, 3)

    def test_representations_filters_feature_sets(self):
        with patch_optimize():
            results = run_automl(feature_sets=feature_sets(),
                                 representations=(r for r in ['B']), models=['IF'])
        self.assertEqual([r.representation for r in results.results], ['B'])
        with self.assertRaises(KeyError):
            run_automl(feature_sets=feature_sets(), representations=['C'], models=['IF'])

    def test_unlabelled_features_raise(self):
        fs = FeatureSet('A', feature_sets()['A'].X)
        with self.assertRaises(ValueError):
            run_automl(feature_sets={'A': fs}, models=['IF'])

    def test_failed_search_gets_nan_test_score_without_evaluating(self):
        with patch_optimize(failed_optimize), warnings.catch_warnings():
            warnings.simplefilter('error')      # evaluate(None) would warn
            results = run_automl(feature_sets=feature_sets(), models=['IF'])
        self.assertTrue(all(math.isnan(r.test_score) for r in results.results))

    def test_failed_evaluation_warns_and_continues(self):
        def broken(*args, **kwargs):
            result = fake_optimize(*args, **kwargs)
            result.best_model = mock.Mock(**{'decision_function.side_effect': RuntimeError('x')})
            return result

        with patch_optimize(broken), self.assertWarns(RuntimeWarning):
            results = run_automl(feature_sets=feature_sets(), models=['IF'])
        self.assertTrue(all(math.isnan(r.test_score) for r in results.results))

    def test_pcap_file_goes_through_extract_features(self):
        fs = feature_sets()
        with patch_optimize(), mock.patch(
                'netml.automl.representations.extract_features', return_value=fs) as ext:
            results = run_automl('x.pcap', label_file='x.csv', representations=['A', 'B'],
                                 models=['IF'])
        self.assertEqual(ext.call_args.args, ('x.pcap', ['A', 'B']))
        self.assertEqual(ext.call_args.kwargs['label_file'], 'x.csv')
        self.assertEqual(len(results.results), 2)


class TestReportEdgeCases(unittest.TestCase):

    def test_ranking_falls_back_like_best_and_puts_nan_last(self):
        results = make_results(('A', 'IF', 0.7, 0.9),
                               ('A', 'KDE', None, 0.8),       # untested: ranks on val 0.8
                               ('B', 'IF', math.nan, 0.99),   # test failed: ranks last
                               ('B', 'KDE', 0.95, 0.5))
        table = ranking_table(results)
        self.assertEqual(list(zip(table['representation'], table['model'])),
                         [('B', 'KDE'), ('A', 'KDE'), ('A', 'IF'), ('B', 'IF')])
        self.assertEqual((table.loc[0, 'representation'], table.loc[0, 'model']),
                         (results.best.representation, results.best.model_name))

    def test_sort_by_val_score_and_bad_column(self):
        results = make_results(('A', 'IF', 0.7, 0.9), ('B', 'IF', 0.95, 0.5))
        self.assertEqual(list(ranking_table(results, sort_by='val_score')['representation']),
                         ['A', 'B'])
        with self.assertRaises(ValueError):
            ranking_table(results, sort_by='n_trials')

    def test_counts_failed_trials(self):
        results = AutoMLResults(results=[OptimizationResult(
            'IF', {}, 0.5, representation='A', test_score=0.5,
            trials=[Trial({}, 0.5), Trial({}, math.nan, error='e')])])
        row = ranking_table(results).iloc[0]
        self.assertEqual((row['n_trials'], row['n_failed']), (2, 1))

    def test_empty_results(self):
        table = ranking_table(AutoMLResults())
        self.assertEqual(tuple(table.columns), RANKING_COLUMNS)
        self.assertEqual(len(table), 0)

    def test_export_contents_and_formats(self):
        results = make_results(('A', 'IF', 0.7, 0.9), ('B', 'KDE', None, 0.6))
        results.results[0].best_params = {'n_estimators': np.int64(100)}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            export(results, tmp / 'r.json')
            rows = json.loads((tmp / 'r.json').read_text())
            self.assertEqual(rows[0]['best_params'], {'n_estimators': 100})
            self.assertIsNone(rows[1]['test_score'])

            export(results, tmp / 'r.csv')
            csv = (tmp / 'r.csv').read_text().splitlines()
            self.assertEqual(csv[0], ','.join(RANKING_COLUMNS))
            self.assertIn('{""n_estimators"": 100}', csv[1])

            export(results, tmp / 'r.txt', fmt='md')
            md = (tmp / 'r.txt').read_text().splitlines()
            self.assertTrue(md[0].startswith('| rank |'))
            self.assertEqual(len(md), 4)

            with self.assertRaises(ValueError):
                export(results, tmp / 'r.txt')
            with self.assertRaises(ValueError):
                export(results, tmp / 'r.csv', fmt='xlsx')


if __name__ == '__main__':
    unittest.main()
