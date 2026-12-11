# netml.automl

AutoML for netml. It searches feature representations, NDM detectors and hyperparameters, and ranks every (representation, model) pair.

```python
from netml.automl import run_automl, get_models, optimize_model
```

## Usage

### Install

From the repository root:

```zsh
pip install .            # or: pip install '.[torch]' to include the AE model
```

Without torch, AE is left out of the search and every other model still runs.

### Quickstart

To run our functions end-to-end, open the notebook [`examples/automl/automl_walkthrough.ipynb`](../../../examples/automl/automl_walkthrough.ipynb). It walks through every call a user can make: listing models, `run_automl()`, reading and exporting the ranking, customising the search, using separate normal and anomaly captures, the step-by-step functions (`extract_features()`, `split_data()`, `optimize_model()`, `evaluate()`) and registering your own detector. 

This notebook runs a demo on `examples/data/demo.pcap`:

```zsh
python examples/automl/automl_demo.py
```

It prints the ranking and writes it to `examples/out/automl/ranking.csv`.

```python
from netml.automl import SearchConfig, run_automl
from netml.automl.report import export, ranking_table

results = run_automl(
    'examples/data/demo.pcap',
    label_file='examples/data/demo.csv',
    representations=['IAT', 'SIZE', 'STATS'],
    search_config=SearchConfig(strategy='random', n_trials=10),
    verbose=1,                      # print each trial
)

print(ranking_table(results))       # pandas DataFrame, best first
best = results.best                 # the top-ranked OptimizationResult
print(best.representation, best.model_name, best.test_score, best.best_params)
export(results, 'ranking.csv')      # or .json / .md
```

`run_automl()` extracts each representation, splits the flows, tunes every model on every representation, and scores each tuned model on the held-out test set.

### Demo results

```
 rank representation model  test_score  val_score  n_trials  n_failed  elapsed_s
    1          STATS    IF    0.911111   0.777778        10         0   1.261190
    2          STATS   GMM    0.866667   0.866667        10         0   0.019566
    3           SIZE   GMM    0.822222   0.888889        10         0   0.022022
```

| Column | Meaning |
|---|---|
| `test_score` | ROC AUC on the held-out test set. Rows are ranked by this. |
| `val_score` | ROC AUC on the validation set for the best trial. It picks `best_params`. |
| `n_trials` / `n_failed` | Configurations tried, and how many raised an error or gave no score. |
| `elapsed_s` | Search time for this pair, in seconds. |
| `best_params` | The winning hyperparameters. |

### Labels

Flows are labelled 0 (normal) or 1 (anomaly) with training uses only normal flows while validation and test using both classes.

```python
import numpy as np
from netml.automl import FeatureSet, run_automl
from netml.automl.representations import extract_features

reps = ('IAT', 'STATS')
normal = extract_features('examples/data/srcIP_10.42.0.1/srcIP_10.42.0.1_normal.pcap',
                          reps, label=0)
anomaly = extract_features('examples/data/srcIP_10.42.0.1/srcIP_10.42.0.119_anomaly.pcap',
                           reps, label=1, dims={r: normal[r].dim for r in reps})

feature_sets = {
    r: FeatureSet(r, np.vstack([normal[r].X, anomaly[r].X]),
                  np.r_[normal[r].y, anomaly[r].y], dim=normal[r].dim)
    for r in reps
}
results = run_automl(feature_sets=feature_sets)
```

### Representations

Pick them with `representations=`. The default is `IAT`, `SIZE`, `IAT_SIZE` and `STATS`.

| Name | A flow is represented as |
|---|---|
| `IAT` | inter-arrival times between packets |
| `SIZE` | packet sizes in bytes |
| `IAT_SIZE` | inter-arrival times and packet sizes together |
| `STATS` | 12 summary statistics (duration, rates, packet-size statistics, totals) |
| `SAMP_NUM` | packet counts in equal time intervals |
| `SAMP_SIZE` | byte counts in equal time intervals |
| `BURST` | 4 values per burst: packets, bytes, duration, and idle gap before it |

The [top-level README](../../../README.md) describes the first six in more detail. A burst is our additional implementation defined as a run of packets in which no gap between consecutive packets exceeds 0.1 s.

### Models and search settings

Pick models with `models=`, e.g. `models=['IF', 'GMM']`. The default is every available model:

| Model | Searched hyperparameters |
|---|---|
| `OCSVM` | `nu`, `gamma` |
| `IF` (isolation forest) | `n_estimators`, `max_samples` |
| `KDE` | `bandwidth`, `kernel` |
| `GMM` | `n_components`, `covariance_type` |
| `PCA` | `n_components` |
| `AE` (autoencoder, needs torch) | `hid_dim`, `lat_dim`, `lr` |

`SearchConfig` controls how each model is searched:

| Field | Default | Meaning |
|---|---|---|
| `strategy` | `'random'` | `'random'` samples configurations; `'grid'` spreads them evenly over the space. |
| `n_trials` | `20` | Maximum configurations tried per (representation, model) pair. |
| `timeout_s` | `None` | Time budget per pair, in seconds, checked before each trial. |
| `random_state` | `42` | Seed, for repeatable runs. |
| `metric` | `'auc'` | The only metric supported. |

`run_automl()` also takes `val_size` and `test_size` (default 0.2 each, as fractions of all flows) and `random_state`.

To search your own detector, register a `ModelConfig`. Its factory must return an object with `fit(X)` and `decision_function(X)`, where a higher score means more anomalous:

```python
from netml.automl import Categorical, Float, ModelConfig, register_model
from netml.ndm.ocsvm import OCSVM

register_model(ModelConfig(
    name='OCSVM-linear',
    factory=OCSVM,
    search_space={'nu': Float(0.01, 0.5), 'kernel': Categorical(('linear',))},
))
```

Registered models join every later search that uses the default `models=None`. Registering a name twice raises `ValueError` unless you pass `overwrite=True`.

### Limitations

- Small data gives noisy rankings. `demo.pcap` has 88 labelled flows, only 15 of them anomalies, so validation and test each get about 3. 
- Each pair is tuned on one validation split, without cross-validation.

## Ownership

| Owner | Files | Responsibility |
|---|---|---|
| C1 | `representations.py`, `../pparser/burst.py` | Turn a pcap into one `FeatureSet` per representation. Add the BURST feature type. |
| C2 | `models.py` | Model registry and default search spaces. |
| C3 | `optimize.py` | Hyperparameter search for one model on one representation. |
| C4 | `pipeline.py`, `report.py` | Split, run the search, evaluate on the test set, rank, export. |
| Shared | `types.py` | Contracts between components. Change a type here first, then tell the other owners. |

## Data flow

```
pcap ──C1 extract_features()──▶ {rep: FeatureSet}
     ──C4 split_data()────────▶ train (normal only) / val / test
     ──C3 optimize_model()────▶ OptimizationResult per (rep, model)
     ──C4 evaluate()──────────▶ OptimizationResult.test_score
     ──▶ AutoMLResults ──C4 ranking_table() / export()──▶ table / file
```

## Tests

The tests are in `tests/automl_tests/`:

| File | Covers |
|---|---|
| `test_models.py` | `types.py`, `models.py` |
| `test_representations.py` | C1 (`extract_features()` and BURST) |
| `test_optimize.py` | C3 |
| `test_pipeline.py` | C4 (`pipeline.py` and `report.py`) |

Tests for stubs use the `@pending` decorator from `tests/automl_tests/__init__.py`. A `@pending` test is skipped while its target raises `NotImplementedError`. It runs automatically after you replace the stub, so you do not remove any skip.

Run the tests from the repository root:

```zsh
python -m unittest                                     # whole repo
python -m unittest tests.automl_tests.test_optimize -v  # one component
```