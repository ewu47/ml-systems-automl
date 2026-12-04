"""C3: hyperparameter search for one detector on one representation.

Validation protocol (semi-supervised novelty detection, as in netml.ndm):
fit on ``X_train`` (normal flows only), score ``X_val`` with
``decision_function`` (higher = more anomalous), and compare against
``y_val`` (1 = anomaly) with ``search_config.metric``.
"""
from netml.automl.types import (  # noqa: F401  (contract)
    Categorical,
    Float,
    Int,
    OptimizationResult,
    SearchConfig,
    Trial,
)


def sample_params(search_space, rng):
    """Draw one configuration from search_space.

    Parameters
    ----------
    search_space: dict {name: Categorical | Float | Int}

    rng: numpy.random.Generator

    Returns
    -------
        dict {name: value}
    """
    raise NotImplementedError('C3: sample_params()')


def grid_params(search_space, n_trials):
    """Return at most n_trials configurations that cover search_space on a grid.

    Returns
    -------
        list of dict
    """
    raise NotImplementedError('C3: grid_params()')


def optimize_model(model_config, X_train, X_val, y_val, search_config=None, *, verbose=0):
    """Search model_config.search_space and return the best configuration.

    Parameters
    ----------
    model_config: ModelConfig
        the detector to tune (from netml.automl.models.get_models()).

    X_train: array of shape (n_train, d)
        normal flows used to fit each trial.

    X_val: array of shape (n_val, d)
        flows used to score each trial.

    y_val: array of shape (n_val,)
        0 = normal, 1 = anomaly. Must contain both classes for metric='auc'.

    search_config: SearchConfig or None (default is None)
        None uses SearchConfig().

    verbose: int (default is 0)

    Returns
    -------
        OptimizationResult with best_model refit on X_train using best_params.
        A trial that raises is recorded with score=nan and its error text;
        it does not stop the search. If no trial succeeds, return
        best_params={}, best_score=nan, best_model=None (do not raise).

    Raises
    ------
    ValueError
        if the inputs are malformed, e.g. y_val has only one class.
    """
    # TODO(C3):
    #   1. validate inputs (shapes, both classes in y_val)
    #   2. clip data-dependent bounds (e.g. PCA n_components <= d)
    #   3. candidates = random (sample_params) or grid (grid_params)
    #   4. per candidate: build, fit, score, record Trial; respect timeout_s
    #   5. pick best ok Trial; refit; return OptimizationResult
    raise NotImplementedError('C3: optimize_model()')
