"""C4: ranking table and export for AutoMLResults."""
import json
import pathlib

import pandas as pd

RANKING_COLUMNS = (
    'rank', 'representation', 'model', 'test_score', 'val_score',
    'n_trials', 'n_failed', 'elapsed_s', 'best_params',
)


def ranking_table(results, *, sort_by='test_score'):
    """Return a pandas.DataFrame with RANKING_COLUMNS, best first.

    Parameters
    ----------
    results: AutoMLResults

    sort_by: str (default is 'test_score')
        'test_score' or 'val_score'. 'test_score' falls back to 'val_score'
        where test_score is missing (None), as AutoMLResults.best does.

    Rows whose sort value is nan go last; ties keep the order of
    results.results, so rank 1 is results.best.
    """
    if sort_by not in ('test_score', 'val_score'):
        raise ValueError(f"sort_by ({sort_by!r}) must be 'test_score' or 'val_score'")

    table = pd.DataFrame([{
        'representation': r.representation,
        'model': r.model_name,
        'test_score': r.test_score,
        'val_score': r.best_score,
        'n_trials': len(r.trials),
        'n_failed': sum(not t.ok for t in r.trials),
        'elapsed_s': r.elapsed_s,
        'best_params': r.best_params,
    } for r in results.results], columns=RANKING_COLUMNS[1:])
    table = table.astype({'test_score': float, 'val_score': float})  # None -> nan

    if sort_by == 'test_score':
        key = pd.Series([r.best_score if r.test_score is None else r.test_score
                         for r in results.results], dtype=float)
    else:
        key = table['val_score']
    # stable: ties keep their order, like max() in AutoMLResults.best
    table = table.loc[key.sort_values(ascending=False, kind='stable').index]
    table = table.reset_index(drop=True)
    table.insert(0, 'rank', range(1, len(table) + 1))
    return table


def export(results, out_file, *, fmt=None):
    """Write the ranking table to out_file.

    fmt: 'csv' | 'json' | 'md' | None. None infers it from the file suffix.
    """
    out_file = pathlib.Path(out_file)
    fmt = fmt or out_file.suffix[1:]
    if fmt not in ('csv', 'json', 'md'):
        raise ValueError(f"fmt ({fmt!r}) must be 'csv', 'json' or 'md'")

    table = ranking_table(results)
    if fmt == 'json':
        table.to_json(out_file, orient='records')  # best_params stays an object; nan -> null
        return

    # csv and md cells are text: write best_params as JSON. C3 samples numpy
    # scalars, which json.dumps rejects, so convert them with .item().
    table['best_params'] = table['best_params'].map(
        lambda params: json.dumps(params, default=lambda value: value.item()))
    if fmt == 'csv':
        table.to_csv(out_file, index=False)
    else:
        out_file.write_text(_to_markdown(table))


def _to_markdown(table):
    """A markdown table; DataFrame.to_markdown needs tabulate, which netml does not install."""
    lines = ['| ' + ' | '.join(table.columns) + ' |',
             '|' + '|'.join('---' for _ in table.columns) + '|']
    lines += ['| ' + ' | '.join(map(str, row)) + ' |' for row in table.itertuples(index=False)]
    return '\n'.join(lines) + '\n'
