"""Shared helpers for the automl tests."""
import functools
import unittest

import numpy as np


def pending(test):
    """Skip a test while the code under test still raises NotImplementedError.

    The test runs normally (and can fail) as soon as the stub is replaced.
    """
    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        try:
            return test(*args, **kwargs)
        except NotImplementedError as exc:
            raise unittest.SkipTest(f'not implemented yet: {exc}') from exc
    return wrapper


def make_data(seed=0, n_train=200, n_normal=100, n_anomaly=20, d=4):
    """Easy novelty data: normal ~ N(0, 1), anomalies ~ N(6, 1)."""
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_train, d))
    X_eval = np.vstack([rng.normal(0, 1, size=(n_normal, d)),
                        rng.normal(6, 1, size=(n_anomaly, d))])
    y_eval = np.r_[np.zeros(n_normal), np.ones(n_anomaly)]
    return X_train, X_eval, y_eval
