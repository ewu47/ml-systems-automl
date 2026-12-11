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

For a guided tour, open the notebook [`examples/automl/automl_walkthrough.ipynb`](../../../examples/automl/automl_walkthrough.ipynb). It walks through every call a user makes: listing models, `run_automl()`, reading and exporting the ranking, customising the search, using separate normal and anomaly captures, the step-by-step functions (`extract_features()`, `split_data()`, `optimize_model()`, `evaluate()`) and registering your own detector. It needs Jupyter (`pip install jupyter`) and runs in about a minute.

Run the end-to-end demo on `examples/data/demo.pcap`:

```zsh
python examples/automl/automl_demo.py
```

It prints the ranking and writes it to `examples/out/automl/ranking.csv` (git-ignored). The same run in Python:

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

### Reading the results

The top of the demo's ranking (`best_params` omitted):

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

An AUC of 1.0 means the detector separates normal and anomalous flows perfectly, and 0.5 means it does no better than chance. Below 0.5, it scores normal flows as more anomalous than the anomalies. A pair whose every trial failed gets a `nan` score and sorts last.

### Labels

Flows are labelled 0 (normal) or 1 (anomaly). Training uses only normal flows; validation and test need both classes.

**One capture with a label file.** `label_file` is a CICIDS-2017-style CSV. `netml` matches each flow on the columns ` Source IP`, ` Destination IP`, ` Source Port`, ` Destination Port` and ` Protocol`, and reads ` Label` (each name starts with a space, as in CICIDS). `BENIGN` or `NORMAL` becomes 0; any other label becomes 1. Flows missing from the CSV are dropped. `examples/data/demo.csv` is an example.

**Separate normal and anomaly captures.** Extract each capture with a single label, then combine them and pass `feature_sets`. Pass the normal capture's `dim` to the anomaly capture so that both have the same feature width:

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

The [top-level README](../../../README.md) describes the first six in more detail. A burst is a run of packets in which no gap between consecutive packets exceeds 0.1 s. Every representation except `STATS` is cut or zero-padded to a fixed width; `FeatureSet.dim` reports it.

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

A registered model joins every later search that uses the default `models=None`. Registering a name twice raises `ValueError` unless you pass `overwrite=True`.

### Limitations

- **Small data gives noisy rankings.** `demo.pcap` has 88 labelled flows, only 15 of them anomalies, so validation and test each get about 3. Scores can swing widely: in the demo, `IAT` + `OCSVM` scores 0.88 on validation but 0.60 on test. Use more data, such as the separate captures above, before trusting a ranking.
- **Each pair is tuned on one validation split**, without cross-validation.
- **`split_data()` raises `ValueError`** if the validation or test split ends up with no anomalies. Add anomalies or increase `val_size` / `test_size`.
- **Some `KDE` trials fail** with the `tophat` kernel, which can give infinite scores. They appear in `n_failed`; the search continues.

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

C3 gets its `ModelConfig` objects from C2 `get_models()`.

## Status

| File | Function | Owner | Status |
|---|---|---|---|
| `types.py` | `Categorical`, `Float`, `Int`, `FeatureSet`, `ModelConfig`, `SearchConfig`, `Trial`, `OptimizationResult`, `AutoMLResults` | Shared | Done, tested |
| `models.py` | `register_model()`, `get_models()`, `is_available()`, `DEFAULT_MODELS` | C2 | Done, tested. Search spaces are starting values for C2 to tune. |
| `representations.py` | `extract_features()` | C1 | Done, tested |
| `../pparser/burst.py` | `get_BURST()` | C1 | Done, tested. Registered in `parser.py` as `flow2features('BURST')`: 4 values per burst (packets, bytes, duration, gap before). |
| `optimize.py` | `sample_params()`, `grid_params()`, `optimize_model()` | C3 | Done, tested. Grid gives every categorical all its choices first, then spreads the rest of the budget over numeric parameters. Random draws each parameter independently (log-uniform if `log`). `best_model` is the best trial's fitted model, not a refit. `timeout_s` is checked before each trial. `CLIP_RULES` caps PCA/GMM `n_components`. |
| `pipeline.py` | `split_data()`, `evaluate()`, `run_automl()` | C4 | Done, tested against a stand-in for `optimize_model()`. `split_data()` raises `ValueError` if val or test lacks a class, or if train has no normal rows. A pair with no fitted model, or whose test evaluation fails, gets `test_score=nan`, and the run continues. |
| `report.py` | `ranking_table()`, `export()` | C4 | Done, tested. With the default `sort_by`, rank 1 is `AutoMLResults.best`; rows with a nan score sort last. `export()` writes csv, json or md (no `tabulate` needed). |
| `cli.py` | `netml automl` subcommand | Later | Not started. `cli.py` is unchanged. |

Each function's docstring gives its parameters, return value and edge cases.

## Decisions

- Detectors follow the netml.ndm convention: a higher `decision_function` score means more anomalous.
- Labels: 0 = normal, 1 = anomaly.
- `split_data()` drops anomalies from train. Val and test are stratified, so both contain both classes.
- `optimize_model()` fits on `X_train` and scores `X_val` with `SearchConfig.metric` (default AUC; higher is better).
- `optimize_model()` returns the best trial's fitted model as `best_model` (fit on `X_train`; not refit).
- `optimize_model()` records a trial that raises as `score=nan` with its error text. The search continues.
- If every trial fails, `optimize_model()` returns `best_params={}`, `best_score=nan` and `best_model=None`. It does not raise.
- `optimize_model()` raises `ValueError` if `y_val` contains only one class.
- `optimize_model()` clips data-dependent bounds, e.g. PCA `n_components` <= the feature width.
- `ModelConfig.build()` sets `model.name`, because `ndm.MODEL` and the demos read it.
- Factories in `models.py` import lazily. A missing optional dependency (torch for AE) fails only when that model is built.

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

## Working on your part

1. Replace the `NotImplementedError` in your files. Keep the signatures in this README unless you agree a change.
2. Run your test file. Your `@pending` tests now run instead of skipping.
3. Add tests for any behavior that the existing tests do not cover.
4. Update the Status table in this README.

After a change, also run the end-to-end demo (see the top of this README).
