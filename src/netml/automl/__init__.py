"""AutoML for netml: search feature representations x detectors x hyperparameters.

Public API::

    from netml.automl import run_automl, get_models, optimize_model

Ownership: C1 representations.py (+ pparser/burst.py), C2 models.py,
C3 optimize.py, C4 pipeline.py and report.py. Shared types live in types.py.
"""
from netml.automl.models import get_models, register_model
from netml.automl.optimize import optimize_model
from netml.automl.pipeline import run_automl
from netml.automl.types import (
    AutoMLResults,
    Categorical,
    FeatureSet,
    Float,
    Int,
    ModelConfig,
    OptimizationResult,
    SearchConfig,
    Trial,
)

__all__ = [
    'run_automl',
    'get_models',
    'optimize_model',
    'register_model',
    'AutoMLResults',
    'Categorical',
    'FeatureSet',
    'Float',
    'Int',
    'ModelConfig',
    'OptimizationResult',
    'SearchConfig',
    'Trial',
]
