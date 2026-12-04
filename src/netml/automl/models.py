"""C2: model registry and default search spaces.

Each entry wraps one ``netml.ndm`` detector. Factories import lazily, so
that a missing optional dependency (torch for AE) fails only when that
model is built, not when ``netml.automl`` is imported.

The search spaces below are starting values. C2 owns tuning them.
"""
import importlib.util

from netml.automl.types import Categorical, Float, Int, ModelConfig


def _ocsvm(**params):
    from netml.ndm.ocsvm import OCSVM
    return OCSVM(**params)


def _iforest(**params):
    from netml.ndm.iforest import IF
    return IF(**params)


def _kde(**params):
    from netml.ndm.kde import KDE
    return KDE(**params)


def _gmm(**params):
    from netml.ndm.gmm import GMM
    return GMM(**params)


def _pca(**params):
    from netml.ndm.pca import PCA
    return PCA(**params)


def _ae(**params):
    from netml.ndm.ae import AE
    return AE(**params)


DEFAULT_MODELS = (
    ModelConfig(
        name='OCSVM',
        factory=_ocsvm,
        search_space={
            'nu': Float(0.01, 0.5),
            'gamma': Float(1e-4, 10.0, log=True),
            'kernel': Categorical(('rbf',)),
        },
    ),
    ModelConfig(
        name='IF',
        factory=_iforest,
        search_space={
            'n_estimators': Int(50, 300),
            'max_samples': Float(0.1, 1.0),
        },
        default_params={'random_state': 42, 'verbose': 0},
    ),
    ModelConfig(
        name='KDE',
        factory=_kde,
        search_space={
            'bandwidth': Float(1e-2, 10.0, log=True),
            'kernel': Categorical(('gaussian', 'tophat', 'exponential')),
        },
    ),
    ModelConfig(
        name='GMM',
        factory=_gmm,
        search_space={
            'n_components': Int(1, 10),
            'covariance_type': Categorical(('full', 'diag', 'tied', 'spherical')),
        },
        default_params={'random_state': 42},
    ),
    ModelConfig(
        name='PCA',
        factory=_pca,
        # n_components must be <= n_features; optimize_model() clips it.
        search_space={
            'n_components': Int(1, 10),
        },
        default_params={'random_state': 42},
    ),
    ModelConfig(
        name='AE',
        factory=_ae,
        search_space={
            'hid_dim': Int(8, 64, log=True),
            'lat_dim': Int(2, 16, log=True),
            'lr': Float(1e-4, 1e-2, log=True),
        },
        default_params={'epochs': 50, 'batch_size': 32, 'verbose': 0},
        requires=('torch',),
    ),
)

_REGISTRY = {}


def register_model(config, *, overwrite=False):
    """Add a ModelConfig to the registry. Return it."""
    if not isinstance(config, ModelConfig):
        raise TypeError(f'expected ModelConfig; got {type(config).__name__}')
    if config.name in _REGISTRY and not overwrite:
        raise ValueError(f'model {config.name!r} is already registered')
    _REGISTRY[config.name] = config
    return config


def is_available(config):
    """True if every module in config.requires can be imported."""
    return all(importlib.util.find_spec(mod) is not None for mod in config.requires)


def get_models(names=None, *, skip_unavailable=True):
    """Return registered ModelConfigs.

    Parameters
    ----------
    names: iterable of str or None (default is None)
        model names to return, in this order. None returns every model.

    skip_unavailable: bool (default is True)
        if names is None, leave out models whose optional dependencies are
        missing. Models requested by name are always returned.

    Returns
    -------
        list of ModelConfig
    """
    if names is None:
        configs = list(_REGISTRY.values())
        return [c for c in configs if is_available(c)] if skip_unavailable else configs

    unknown = [n for n in names if n not in _REGISTRY]
    if unknown:
        raise KeyError(f'unknown model(s): {unknown}; registered: {list(_REGISTRY)}')
    return [_REGISTRY[n] for n in names]


for _config in DEFAULT_MODELS:
    register_model(_config)
