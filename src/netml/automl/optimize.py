"""C3: hyperparameter search for one detector on one representation.

Validation protocol (semi-supervised novelty detection, as in netml.ndm):
fit on ``X_train`` (normal flows only), score ``X_val`` with
``decision_function`` (higher = more anomalous), and compare against
``y_val`` (1 = anomaly) with ``search_config.metric``.
"""

import time
from math import prod

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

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
        Each parameter is drawn independently:
        Categorical: a uniform choice.
        Float: uniform on [low, high], or log-uniform if log.
        Int: uniform integer on [low, high]; if log, drawn log-uniformly,
        then rounded and clipped to [low, high].
        Values are plain Python types (str/float/int), not numpy scalars.
    """
    return {name: _sample_value(parameter, rng)
            for name, parameter in search_space.items()}

def _sample_value(parameter, rng):
    """Draw one value for a single parameter. See sample_params()."""
    if isinstance(parameter, Categorical):
        # Index instead of rng.choice(choices) so values keep their type.
        return parameter.choices[int(rng.integers(len(parameter.choices)))]

    low, high = parameter.low, parameter.high

    if isinstance(parameter, Int):
        if not parameter.log:
            return int(rng.integers(low, high + 1))
        value = np.exp(rng.uniform(np.log(low), np.log(high)))
        return int(np.clip(np.round(value), low, high))

    if parameter.log:
        value = np.exp(rng.uniform(np.log(low), np.log(high)))
        return float(np.clip(value, low, high))
    return float(rng.uniform(low, high))

def max_count(parameter):
    """Return the number of distinct values parameter can take.

    Parameters
    ----------
    parameter: Categorical | Float | Int

    Returns
    -------
        int or float('inf')
        Categorical: len(choices). Int: high - low + 1.
        Float: inf, or 1 if low == high.
    """
    if isinstance(parameter, Categorical):
        return len(parameter.choices)
    if isinstance(parameter, Int):
        return parameter.high - parameter.low + 1
    return 1 if parameter.low == parameter.high else float('inf')

def _grow_round_robin(counts, names, caps, n_trials):
    """Grow counts round-robin while the grid still fits in n_trials.

    Each round tries to add 1 to counts[name] for every name in names, in
    order. A step is undone if prod(counts) would exceed n_trials or if
    counts[name] is already at caps[name]. Stops after a round in which no
    step succeeds.

    Parameters
    ----------
    counts: dict {name: int}
        current counts; modified in place.

    names: list of str
        the parameters allowed to grow.

    caps: dict {name: int or float('inf')}
        maximum count per parameter, from max_count().

    n_trials: int

    Returns
    -------
        dict {name: int}, the same object as counts.
    """
    while True:
        increased = False
        for name in names:
            if counts[name] >= caps[name]:
                continue
            counts[name] += 1
            if prod(counts.values()) > n_trials:
                counts[name] -= 1
            else:
                increased = True
        if not increased:
            return counts

def allocate_budget(search_space, n_trials):
    """Decide how many grid values each parameter gets.

    Categoricals get every choice first if the product of their sizes fits in
    n_trials; numeric parameters then share the remaining budget round-robin.
    If the categoricals alone do not fit, numerics stay at 1 (the midpoint)
    and the categoricals share the budget instead. No count exceeds the
    number of distinct values its parameter can take.

    Parameters
    ----------
    search_space: dict {name: Categorical | Float | Int}

    n_trials: int
        upper bound on the grid size; must be >= 1.

    Returns
    -------
        dict {name: count} with prod(counts.values()) <= n_trials

    Raises
    ------
    ValueError
        if n_trials < 1.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")

    caps = {name: max_count(p) for name, p in search_space.items()}
    categorical = [n for n, p in search_space.items() if isinstance(p, Categorical)]
    numeric = [n for n in search_space if n not in categorical]

    counts = {name: 1 for name in search_space}

    if prod(caps[n] for n in categorical) <= n_trials:
        for name in categorical:
            counts[name] = caps[name]
        return _grow_round_robin(counts, numeric, caps, n_trials)

    return _grow_round_robin(counts, categorical, caps, n_trials)

def generate_values(parameter, count):
    """Return up to count evenly spread grid values for one parameter.

    Parameters
    ----------
    parameter: Categorical | Float | Int

    count: int
        number of values allocated by allocate_budget().

    Returns
    -------
        list
        Categorical: the first count choices.
        Float / Int: count points from low to high, both ends included
        (geometric spacing if parameter.log). count == 1 gives the midpoint
        (geometric midpoint if log). Int values are rounded and deduplicated,
        so the list can be shorter than count.
    """
    if isinstance(parameter, Categorical):
        return list(parameter.choices)[:count]

    low = parameter.low
    high = parameter.high

    if count == 1:
        if parameter.log:
            values = np.array([np.sqrt(low * high)])
        else:
            values = np.array([(low + high) / 2])
    elif parameter.log:
        values = np.geomspace(low, high, count)
    else:
        values = np.linspace(low, high, count)

    if isinstance(parameter, Int):
        values = np.round(values).astype(int)
        values = np.unique(values)

    return values.tolist()

def grid_params(search_space, n_trials):
    """Return at most n_trials configurations that cover search_space on a grid.

    allocate_budget() picks how many values each parameter gets,
    generate_values() spreads them over its range, and
    sklearn.model_selection.ParameterGrid takes the Cartesian product.

    Parameters
    ----------
    search_space: dict {name: Categorical | Float | Int}

    n_trials: int
        upper bound on the number of configurations; must be >= 1.

    Returns
    -------
        list of dict {name: value}
        An empty search_space gives [{}] (one trial with default parameters).

    Raises
    ------
    ValueError
        if n_trials < 1.
    """
    counts = allocate_budget(search_space, n_trials)
    values = {
        name: generate_values(parameter, counts[name])
        for name, parameter in search_space.items()
    }

    return list(ParameterGrid(values))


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
        > 0 prints one line per trial.

    Returns
    -------
        OptimizationResult whose best_model is the detector fitted on X_train
        in the best trial (it is kept, not refit). Ties go to the earlier
        trial. A trial that raises is recorded with score=nan and its error
        text; it does not stop the search. If no trial succeeds, return
        best_params={}, best_score=nan, best_model=None (do not raise).

        search_config.timeout_s is checked before each trial: once it is
        used up, no new trial starts, but a running fit is not interrupted,
        so the search can overrun by one trial. At least one trial always runs.

        With strategy='random', small search spaces can repeat a
        configuration; repeats are evaluated again, not skipped.

    Raises
    ------
    ValueError
        if the inputs are malformed, e.g. y_val has only one class.
    """
    start = time.perf_counter()
    if search_config is None:
        search_config = SearchConfig()
    X_train, X_val, y_val = _validate_inputs(X_train, X_val, y_val, search_config.metric)

    space = clip_search_space(model_config.name, model_config.search_space,
                              n_train=X_train.shape[0], d=X_train.shape[1])

    if search_config.strategy == 'grid':
        candidates = grid_params(space, search_config.n_trials)
    else:
        rng = np.random.default_rng(search_config.random_state)
        candidates = [sample_params(space, rng) for _ in range(search_config.n_trials)]

    trials = []
    best_trial, best_model = None, None
    for i, params in enumerate(candidates):
        if (trials and search_config.timeout_s is not None
                and time.perf_counter() - start >= search_config.timeout_s):
            if verbose:
                print(f'[optimize] {model_config.name}: timeout after {len(trials)} trials')
            break

        trial, model = _run_trial(model_config, params, X_train, X_val, y_val)
        trials.append(trial)
        if trial.ok and (best_trial is None or trial.score > best_trial.score):
            best_trial, best_model = trial, model

        if verbose:
            outcome = f'{trial.score:.4f}' if trial.ok else f'failed ({trial.error})'
            print(f'[optimize] {model_config.name} trial {i + 1}/{len(candidates)} '
                  f'{params}: {outcome} ({trial.fit_time_s:.2f}s)')

    return OptimizationResult(
        model_name=model_config.name,
        best_params=dict(best_trial.params) if best_trial else {},
        best_score=best_trial.score if best_trial else float('nan'),
        trials=trials,
        best_model=best_model,
        elapsed_s=time.perf_counter() - start,
    )


def _validate_inputs(X_train, X_val, y_val, metric):
    """Check shapes and labels for optimize_model(). Return them as arrays.

    Raises
    ------
    ValueError
        if X_train or X_val is not 2-D or empty, their widths differ, y_val
        does not have one label per row of X_val, metric is not 'auc', or
        y_val does not contain both classes.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val)

    for name, X in (('X_train', X_train), ('X_val', X_val)):
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError(f'{name} must be a non-empty 2-D array; got shape {X.shape}')
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(f'X_train has {X_train.shape[1]} columns but X_val has '
                         f'{X_val.shape[1]}')
    if y_val.shape != (X_val.shape[0],):
        raise ValueError(f'y_val shape {y_val.shape} does not match X_val rows '
                         f'({X_val.shape[0]})')
    if metric != 'auc':
        raise ValueError(f"metric ({metric!r}) must be 'auc'")
    if len(np.unique(y_val)) < 2:
        raise ValueError('y_val must contain both classes to compute AUC')
    return X_train, X_val, y_val


# Upper bounds that depend on the data, keyed by (model name, parameter).
# Each rule maps (n_train, d) to the largest valid value.
CLIP_RULES = {
    ('PCA', 'n_components'): lambda n_train, d: min(n_train, d),
    ('GMM', 'n_components'): lambda n_train, d: n_train,
}


def clip_search_space(model_name, search_space, n_train, d):
    """Return a copy of search_space with data-dependent Int bounds clipped.

    Parameters
    ----------
    model_name: str

    search_space: dict {name: Categorical | Float | Int}

    n_train: int
        number of training rows.

    d: int
        number of feature columns.

    Returns
    -------
        dict {name: Categorical | Float | Int}
        For each Int with a rule in CLIP_RULES, high is lowered to the rule's
        limit (and low too, if the limit is below it). Other parameters are
        unchanged.
    """
    clipped = dict(search_space)
    for name, parameter in search_space.items():
        rule = CLIP_RULES.get((model_name, name))
        if rule is None or not isinstance(parameter, Int):
            continue
        limit = max(1, int(rule(n_train, d)))
        high = min(parameter.high, limit)
        clipped[name] = Int(min(parameter.low, high), high, log=parameter.log)
    return clipped


def _run_trial(model_config, params, X_train, X_val, y_val):
    """Build, fit and score one configuration.

    Returns
    -------
        (Trial, fitted model or None)
        On any exception, the Trial has score=nan and error set to
        '<ExceptionType>: <message>', and the model is None.
    """
    t0 = time.perf_counter()
    try:
        model = model_config.build(**params)
        model.fit(X_train)
        score = float(roc_auc_score(y_val, model.decision_function(X_val)))
    except Exception as e:  # a failing trial must not stop the search
        return Trial(params=params, score=float('nan'),
                     fit_time_s=time.perf_counter() - t0,
                     error=f'{type(e).__name__}: {e}'), None
    return Trial(params=params, score=score, fit_time_s=time.perf_counter() - t0), model
