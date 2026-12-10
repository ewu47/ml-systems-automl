"""C4: end-to-end automl: extract -> split -> optimize -> evaluate.

Data flow
---------
pcap --C1 extract_features--> {rep: FeatureSet}
     --C4 split_data--------> train (normal only) / val / test
     --C3 optimize_model----> OptimizationResult per (rep, model)
     --C4 evaluate----------> OptimizationResult.test_score
     --> AutoMLResults --C4 report--> ranking table
"""
import math
import time
import warnings

import numpy as np
from sklearn import metrics
from sklearn.model_selection import train_test_split

from netml.automl import representations as _representations
from netml.automl.models import get_models
from netml.automl.optimize import optimize_model
from netml.automl.types import AutoMLResults, SearchConfig


def split_data(X, y, *, val_size=0.2, test_size=0.2, normal_only_train=True,
               random_state=42):
    """Split one FeatureSet's arrays into train / validation / test.

    Stratify val and test on y. If normal_only_train, drop anomalies
    (y == 1) from the train split, as novelty detectors expect.

    val_size and test_size are fractions of all rows, so the train split
    gets 1 - val_size - test_size of them before anomalies are dropped.

    Returns
    -------
        (X_train, y_train, X_val, y_val, X_test, y_test)

    Raises
    ------
    ValueError
        if val or test lacks a class, or if normal_only_train leaves no
        normal rows in train. sklearn also raises ValueError for sizes out
        of range and for a class with a single row.
    """
    # Carve off test, then val from the rest; both stratified on y.
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest,
        random_state=random_state)

    # Stratifying does not guarantee both classes when anomalies are few.
    if len(np.unique(y_val)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError('val and test must each contain both normal (0) and anomaly (1) '
                         'rows; add anomalies or increase val_size / test_size')

    if normal_only_train:
        normal = y_train == 0
        if not normal.any():
            raise ValueError('train has no normal (y == 0) rows; '
                             'labels must be 0 = normal, 1 = anomaly')
        X_train, y_train = X_train[normal], y_train[normal]

    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate(model, X_test, y_test, metric='auc'):
    """Score a fitted detector on held-out data. Higher is better.

    metric: 'auc', the ROC AUC of model.decision_function(X_test), where
        higher = more anomalous.

    Returns
    -------
        float

    Raises
    ------
    ValueError
        if metric is not 'auc' or y_test has only one class (sklearn would
        only warn and return nan).
    """
    if metric != 'auc':
        raise ValueError(f"metric ({metric!r}) must be 'auc'")
    if len(np.unique(y_test)) < 2:
        raise ValueError('y_test must contain both classes to compute AUC')
    return metrics.roc_auc_score(y_test, model.decision_function(X_test))


def run_automl(pcap_file=None, *, feature_sets=None, label_file=None,
               representations=None, models=None, search_config=None,
               val_size=0.2, test_size=0.2, random_state=42, verbose=0):
    """Search every (representation, model) pair and rank them.

    Give exactly one of pcap_file or feature_sets.

    Parameters
    ----------
    pcap_file: str or path or None
        parsed with representations.extract_features().

    feature_sets: dict {name: FeatureSet} or None
        precomputed features; skips extraction (useful in tests).

    label_file: str or None
        flow labels for pcap_file.

    representations: iterable of str or None
        None uses representations.DEFAULT_REPRESENTATIONS with pcap_file, and
        every entry of feature_sets with feature_sets; otherwise only these
        names are used.

    models: iterable of str or None
        model names; None uses every available model from models.get_models().

    search_config: SearchConfig or None
        passed to optimize_model() for every pair. None uses
        SearchConfig(random_state=random_state).

    Returns
    -------
        AutoMLResults, with one OptimizationResult per (representation, model)
        pair. If a pair has no fitted model (every trial failed) or its test
        evaluation fails, its test_score is nan; the run continues.
    """
    if (pcap_file is None) == (feature_sets is None):
        raise ValueError('give exactly one of pcap_file or feature_sets')

    start = time.perf_counter()

    if pcap_file is not None:
        if representations is None:
            representations = _representations.DEFAULT_REPRESENTATIONS
        feature_sets = _representations.extract_features(
            pcap_file, representations, label_file=label_file, verbose=verbose)
    elif representations is not None:
        feature_sets = {r: feature_sets[r] for r in representations}

    # list(): get_models() reads names twice, which would exhaust a generator
    model_configs = get_models(None if models is None else list(models))

    if search_config is None:
        search_config = SearchConfig(random_state=random_state)

    results = []
    for rep_name, fs in feature_sets.items():
        if fs.y is None:
            raise ValueError(f'feature set {rep_name!r} has no labels; '
                             f'automl needs labelled flows to score detectors')
        X_train, _, X_val, y_val, X_test, y_test = split_data(
            fs.X, fs.y, val_size=val_size, test_size=test_size,
            random_state=random_state)
        if verbose:
            print(f'[automl] {rep_name}: train={len(X_train)} val={len(X_val)} '
                  f'test={len(X_test)} dim={fs.X.shape[1]}')

        for config in model_configs:
            result = optimize_model(config, X_train, X_val, y_val, search_config,
                                    verbose=verbose)
            result.representation = rep_name
            result.test_score = _test_score(result, X_test, y_test, search_config.metric)
            results.append(result)
            if verbose:
                print(f'[automl] {rep_name} + {config.name}: '
                      f'val={result.best_score:.4f} test={result.test_score:.4f} '
                      f'({result.elapsed_s:.1f}s)')

    return AutoMLResults(results=results, search_config=search_config,
                         elapsed_s=time.perf_counter() - start)


def _test_score(result, X_test, y_test, metric):
    """evaluate() result.best_model, or nan if there is none or it fails."""
    if result.best_model is None:
        return math.nan
    try:
        return evaluate(result.best_model, X_test, y_test, metric=metric)
    except Exception as exc:  # one bad pair must not end the whole run
        warnings.warn(f'evaluating {result.representation} + {result.model_name} '
                      f'failed: {exc}', RuntimeWarning, stacklevel=3)
        return math.nan
