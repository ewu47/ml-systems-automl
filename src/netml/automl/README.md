# netml.automl

AutoML for netml. It searches feature representations, NDM detectors and hyperparameters, and ranks every (representation, model) pair.

```python
from netml.automl import run_automl, get_models, optimize_model
```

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

Each stub raises `NotImplementedError('<owner>: <function>()')`. Its docstring gives the parameters, the return value and the edge cases.

## Contract decisions

The tests enforce these. To change one, agree with the affected owner, then update the docstring and the test together.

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
| `test_models.py` | `types.py`, `models.py` (runs now) |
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

The end-to-end demo is `examples/automl/automl_demo.py`. It runs once C1, C3 and C4 are done.
