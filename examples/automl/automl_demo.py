"""A demo for automl: search representations x detectors x hyperparameters on a pcap.

Run from the repository root:

    python examples/automl/automl_demo.py
"""
import pathlib

from netml.automl import SearchConfig, get_models, run_automl
from netml.automl.report import export, ranking_table


RANDOM_STATE = 42

EXAMPLES_PATH = pathlib.Path(__file__).parent.parent

PCAP_FILE = EXAMPLES_PATH / 'data' / 'demo.pcap'
LABEL_FILE = EXAMPLES_PATH / 'data' / 'demo.csv'
OUT_FILE = EXAMPLES_PATH / 'out' / 'automl' / 'ranking.csv'


def main(pcap_file=PCAP_FILE, label_file=LABEL_FILE, out_file=OUT_FILE):
    print('models:', [c.name for c in get_models()])

    results = run_automl(
        pcap_file,
        label_file=label_file,
        representations=['IAT', 'SIZE', 'STATS'],
        search_config=SearchConfig(strategy='random', n_trials=10, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        verbose=1,
    )

    print(ranking_table(results).to_string(index=False))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    export(results, out_file)
    print(f'best: {results.best.representation} + {results.best.model_name} '
          f'(test AUC {results.best.test_score:.3f}); ranking written to {out_file}')


if __name__ == '__main__':
    main()
