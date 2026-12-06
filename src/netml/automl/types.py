"""Shared contracts for the automl subpackage.

Every component (C1–C4) exchanges data through these types only.
Change a type here first, then update the producers and consumers.

Search-space parameters
-----------------------
A search space is a ``dict`` that maps a detector keyword argument to one
of ``Categorical``, ``Float`` or ``Int``. ``optimize_model()`` samples from
these specs; ``ModelConfig.factory(**params)`` consumes the sampled values.
"""
from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np


#
# search-space parameter specs
#

@dataclasses.dataclass(frozen=True)
class Categorical:
    """A choice from a finite list of values."""

    choices: tuple

    def __post_init__(self):
        object.__setattr__(self, 'choices', tuple(self.choices))
        if not self.choices:
            raise ValueError('Categorical needs at least one choice')


@dataclasses.dataclass(frozen=True)
class Float:
    """A float in the closed interval [low, high]. If log, sample on a log scale."""

    low: float
    high: float
    log: bool = False

    def __post_init__(self):
        _check_bounds(self)


@dataclasses.dataclass(frozen=True)
class Int:
    """An integer in the closed interval [low, high]. If log, sample on a log scale."""

    low: int
    high: int
    log: bool = False

    def __post_init__(self):
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                   for v in (self.low, self.high)):
            raise ValueError(f'Int bounds must be integers; got {self.low!r}, {self.high!r}')
        _check_bounds(self)


def _check_bounds(spec):
    if not (math.isfinite(spec.low) and math.isfinite(spec.high)):
        raise ValueError(f'{type(spec).__name__} bounds must be finite')
    if spec.low > spec.high:
        raise ValueError(f'{type(spec).__name__}: low ({spec.low}) > high ({spec.high})')
    if spec.log and spec.low <= 0:
        raise ValueError(f'{type(spec).__name__}: log scale needs low > 0; got {spec.low}')


Param = typing.Union[Categorical, Float, Int]
SearchSpace = typing.Dict[str, Param]


#
# component contracts
#

@dataclasses.dataclass
class FeatureSet:
    """One representation of one capture (C1 -> C4).

    X: array of shape (n_flows, n_columns); n_columns == dim unless header
        features were added (then n_columns > dim)
    y: array of shape (n_flows,), 0 = normal, 1 = anomaly; None if unlabelled
    dim: per-flow feature width before header columns; pass it back to
        extract_features(dims=...) to give another capture the same width
    """

    name: str
    X: np.ndarray
    y: typing.Optional[np.ndarray] = None
    dim: typing.Optional[int] = None
    fids: typing.Optional[list] = None

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim != 2:
            raise ValueError(f'FeatureSet.X must be 2-D; got shape {self.X.shape}')
        if self.y is not None:
            self.y = np.asarray(self.y)
            if self.y.shape != (self.X.shape[0],):
                raise ValueError(f'FeatureSet.y shape {self.y.shape} does not match '
                                 f'X rows ({self.X.shape[0]})')
        if self.dim is None:
            self.dim = self.X.shape[1]


@dataclasses.dataclass
class ModelConfig:
    """A registered detector and its default search space (C2 -> C3).

    factory: callable(**params) -> unfitted detector with fit(X) and
        decision_function(X), where higher scores mean more anomalous.
    default_params: keyword arguments always passed to factory; sampled
        params override them.
    requires: optional third-party modules (e.g. 'torch') that the factory imports.
    """

    name: str
    factory: typing.Callable[..., typing.Any]
    search_space: SearchSpace = dataclasses.field(default_factory=dict)
    default_params: dict = dataclasses.field(default_factory=dict)
    requires: tuple = ()

    def build(self, **params):
        """Return a new detector with default_params updated by params."""
        model = self.factory(**{**self.default_params, **params})
        model.name = self.name  # MODEL() and the existing demos read .name
        return model


@dataclasses.dataclass
class SearchConfig:
    """How optimize_model() searches one model's space (C4 -> C3)."""

    strategy: str = 'random'          # 'random' | 'grid'  (C3 may add more)
    n_trials: int = 20                # upper bound on evaluated configurations
    metric: str = 'auc'               # validation metric; higher is better
    timeout_s: typing.Optional[float] = None  # wall-clock budget per model, seconds
    random_state: int = 42

    STRATEGIES = ('random', 'grid')

    def __post_init__(self):
        if self.strategy not in self.STRATEGIES:
            raise ValueError(f'strategy ({self.strategy!r}) must be one of {self.STRATEGIES}')
        if isinstance(self.n_trials, bool) or not isinstance(self.n_trials, int) \
                or self.n_trials < 1:
            raise ValueError(f'n_trials ({self.n_trials!r}) must be a positive integer')
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError(f'timeout_s ({self.timeout_s!r}) must be > 0 or None')


@dataclasses.dataclass
class Trial:
    """One evaluated configuration."""

    params: dict
    score: float                      # validation metric; nan if the trial failed
    fit_time_s: float = 0.0
    error: typing.Optional[str] = None  # exception text if the trial failed

    @property
    def ok(self):
        return self.error is None and not math.isnan(self.score)


@dataclasses.dataclass
class OptimizationResult:
    """Output of optimize_model() for one (representation, model) pair (C3 -> C4)."""

    model_name: str
    best_params: dict
    best_score: float                 # validation metric of best_params
    trials: list = dataclasses.field(default_factory=list)   # list[Trial]
    best_model: typing.Any = None     # detector refit on the train set with best_params
    representation: typing.Optional[str] = None
    test_score: typing.Optional[float] = None   # filled in by pipeline.evaluate()
    elapsed_s: float = 0.0


@dataclasses.dataclass
class AutoMLResults:
    """Output of run_automl() (C4 -> report)."""

    results: list = dataclasses.field(default_factory=list)  # list[OptimizationResult]
    search_config: typing.Optional[SearchConfig] = None
    elapsed_s: float = 0.0

    @property
    def best(self):
        """The result with the highest test score (validation score if untested)."""
        if not self.results:
            return None

        def key(r):
            s = r.test_score if r.test_score is not None else r.best_score
            return -math.inf if s is None or math.isnan(s) else s

        return max(self.results, key=key)
