"""C4: end-to-end automl: extract -> split -> optimize -> evaluate.

Data flow
---------
pcap --C1 extract_features--> {rep: FeatureSet}
     --C4 split_data--------> train (normal only) / val / test
     --C3 optimize_model----> OptimizationResult per (rep, model)
     --C4 evaluate----------> OptimizationResult.test_score
     --> AutoMLResults --C4 report--> ranking table
"""
from netml.automl.types import AutoMLResults, SearchConfig  # noqa: F401  (contract)


def split_data(X, y, *, val_size=0.2, test_size=0.2, normal_only_train=True,
               random_state=42):
    """Split one FeatureSet's arrays into train / validation / test.

    Stratify val and test on y. If normal_only_train, drop anomalies
    (y == 1) from the train split, as novelty detectors expect.

    Returns
    -------
        (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    raise NotImplementedError('C4: split_data()')


def evaluate(model, X_test, y_test, metric='auc'):
    """Score a fitted detector on held-out data. Higher is better.

    Returns
    -------
        float
    """
    raise NotImplementedError('C4: evaluate()')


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
        None uses representations.DEFAULT_REPRESENTATIONS.

    models: iterable of str or None
        model names; None uses every available model from models.get_models().

    search_config: SearchConfig or None
        passed to optimize_model() for every pair.

    Returns
    -------
        AutoMLResults
    """
    raise NotImplementedError('C4: run_automl()')
