"""C1: extract_features() and the BURST feature type."""
import pathlib
import unittest

import numpy as np

from netml.automl.representations import REPRESENTATIONS, extract_features
from netml.automl.types import FeatureSet
from netml.pparser.burst import BURST_FIELDS, get_BURST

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

    def test_invalid_input_rejected_before_parsing(self):
        for kwargs in ({'representations': ()}, {'label': 7}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                extract_features('does-not-exist.pcap', **kwargs)


class TestBurst(unittest.TestCase):

    def test_registered(self):
        self.assertIn('BURST', REPRESENTATIONS)

    def test_get_burst_vector(self):
        # bursts: [0.00, 0.05] | [1.00] | [1.50, 1.55, 1.60]  (gap 0.1)
        pkts = [_Pkt(0.00, 100), _Pkt(0.05, 50), _Pkt(1.00, 60),
                _Pkt(1.50, 10), _Pkt(1.55, 20), _Pkt(1.60, 30)]
        features, fids = get_BURST([('f1', pkts)], lambda p: p.time, burst_gap=0.1)
        self.assertEqual(fids, ['f1'])
        np.testing.assert_allclose(features[0], [
            2, 150, 0.05, 0.00,
            1, 60, 0.00, 0.95,
            3, 60, 0.10, 0.50,
        ])
        self.assertEqual(len(features[0]) % len(BURST_FIELDS), 0)

    def test_get_burst_single_burst(self):
        pkts = [_Pkt(0.0, 40), _Pkt(0.01, 40)]
        features, _ = get_BURST([('f', pkts)], lambda p: p.time)
        np.testing.assert_allclose(features[0], [2, 80, 0.01, 0.0])

    def test_get_burst_rejects_negative_gap(self):
        with self.assertRaises(ValueError):
            get_BURST([], lambda p: p.time, burst_gap=-1)

    def test_extract_burst(self):
        fs = extract_features(NORMAL, ('BURST',), label=0)['BURST']
        self.assertEqual(fs.X.shape, (len(fs.y), fs.dim))
        self.assertEqual(fs.dim % len(BURST_FIELDS), 0)
        self.assertTrue(np.all(fs.X >= 0))
        # the first burst of every flow has at least one packet
        self.assertTrue(np.all(fs.X[:, 0] >= 1))

    def test_burst_dims_shared_across_captures(self):
        train = extract_features(NORMAL, ('BURST',), label=0)['BURST']
        test = extract_features(ANOMALY, ('BURST',), label=1,
                                dims={'BURST': train.dim})['BURST']
        self.assertEqual(test.X.shape[1], train.dim)


class _Pkt:
    """Minimal stand-in for a scapy packet: a timestamp and a length."""

    def __init__(self, time, size):
        self.time = time
        self._size = size

    def __len__(self):
        return self._size


if __name__ == '__main__':
    unittest.main()
