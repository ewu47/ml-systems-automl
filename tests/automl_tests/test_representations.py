"""C1: extract_features() and the BURST feature type."""
import pathlib
import unittest

import numpy as np

from netml.automl.representations import REPRESENTATIONS, extract_features
from netml.automl.types import FeatureSet

from tests.automl_tests import pending

DATA = pathlib.Path(__file__).parent.parent.parent / 'examples' / 'data'
NORMAL = DATA / 'srcIP_10.42.0.1' / 'srcIP_10.42.0.1_normal.pcap'
ANOMALY = DATA / 'srcIP_10.42.0.1' / 'srcIP_10.42.0.119_anomaly.pcap'


class TestExtractFeatures(unittest.TestCase):

    @pending
    def test_one_featureset_per_representation(self):
        reps = ('IAT', 'STATS')
        out = extract_features(NORMAL, reps, label=0)
        self.assertEqual(list(out), list(reps))
        for name, fs in out.items():
            self.assertIsInstance(fs, FeatureSet)
            self.assertEqual(fs.name, name)
            self.assertEqual(fs.X.shape, (len(fs.y), fs.dim))
            self.assertTrue(np.all(fs.y == 0))
        self.assertEqual(out['STATS'].dim, 12)

    @pending
    def test_dims_shared_across_captures(self):
        train = extract_features(NORMAL, ('IAT',), label=0)
        dims = {'IAT': train['IAT'].dim}
        test = extract_features(ANOMALY, ('IAT',), label=1, dims=dims)
        self.assertEqual(test['IAT'].X.shape[1], dims['IAT'])

    @pending
    def test_unknown_representation(self):
        with self.assertRaises(ValueError):
            extract_features(NORMAL, ('NOPE',))


class TestBurst(unittest.TestCase):

    def test_registered(self):
        self.assertIn('BURST', REPRESENTATIONS)

    # TODO(C1): add a flow2features('BURST') test once BURST is registered in parser.py


if __name__ == '__main__':
    unittest.main()
