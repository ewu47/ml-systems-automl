"""C4: ranking table and export for AutoMLResults."""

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
        falls back to 'val_score' where test_score is missing.
    """
    raise NotImplementedError('C4: ranking_table()')


def export(results, out_file, *, fmt=None):
    """Write the ranking table to out_file.

    fmt: 'csv' | 'json' | 'md' | None. None infers it from the file suffix.
    """
    raise NotImplementedError('C4: export()')
