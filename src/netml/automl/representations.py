"""C1: feature extraction for automl, a thin wrapper over ``netml.pparser.PCAP``.

Responsibility: turn one pcap into one ``FeatureSet`` per representation.
Keep all feature math in ``netml.pparser`` (``burst.py`` for BURST).
"""
import numpy as np

from netml.automl.types import FeatureSet
from netml.pparser.parser import PCAP

# feat_type strings accepted by PCAP.flow2features(), plus the new BURST type
REPRESENTATIONS = (
    'IAT', 'SIZE', 'IAT_SIZE', 'STATS', 'SAMP_NUM', 'SAMP_SIZE',
    'BURST',
)

DEFAULT_REPRESENTATIONS = ('IAT', 'SIZE', 'IAT_SIZE', 'STATS')


def extract_features(pcap_file, representations=DEFAULT_REPRESENTATIONS, *,
                     label_file=None, label=0, q_interval=0.9, dims=None,
                     fft=False, header=False, flow_ptks_thres=2, verbose=0):
    """Parse a pcap once and return one FeatureSet per representation.

    Parameters
    ----------
    pcap_file: str or path
        the capture to parse.

    representations: iterable of str (default is DEFAULT_REPRESENTATIONS)
        feat_type names; each must be in REPRESENTATIONS.

    label_file: str or None (default is None)
        passed to PCAP.label_flows(); if None, every flow gets ``label``.

    label: int (default is 0)
        label for every flow when label_file is None: 0 = normal, 1 = anomaly.

    q_interval: float (default is 0.9)
        passed to PCAP.pcap2flows().

    dims: dict or None (default is None)
        {representation: dim}. Fixes the feature width, e.g. to match a
        training capture. Missing entries use PCAP's own default.

    fft, header, flow_ptks_thres, verbose:
        passed to PCAP unchanged.

    Returns
    -------
        dict {representation: FeatureSet}, in the order of ``representations``.
        FeatureSet.y is the flow labels; FeatureSet.dim is the width used,
        i.e. the value to pass back in ``dims``. With header=True, X also has
        header columns, so X.shape[1] > dim.
    """
    if isinstance(representations, str):
        representations = (representations,)
    representations = tuple(representations)
    if not representations:
        raise ValueError('representations must name at least one representation')
    unknown = [rep for rep in representations if rep not in REPRESENTATIONS]
    if unknown:
        raise ValueError(f'unknown representation(s): {unknown}; '
                         f'choose from {list(REPRESENTATIONS)}')
    if label_file is None and label not in (0, 1):
        raise ValueError(f'label ({label!r}) must be 0 (normal) or 1 (anomaly)')
    dims = dims or {}

    # Parse once; every representation reuses these flows.
    pcap = PCAP(str(pcap_file), flow_ptks_thres=flow_ptks_thres, verbose=verbose)
    pcap.pcap2flows(q_interval=q_interval)

    # Label before extracting features: with a label_file, label_flows() drops
    # flows missing from the CSV, so features must be built from the kept flows.
    pcap.label_flows(label_file=label_file, label=label)

    feature_sets = {}
    for rep in representations:
        pcap.flow2features(rep, fft=fft, header=header, dim=dims.get(rep))
        feature_sets[rep] = FeatureSet(
            name=rep,
            X=np.asarray(pcap.features, dtype=float),
            y=np.asarray(pcap.labels, dtype=int),
            dim=pcap.dim,
            fids=list(pcap.fids),
        )
    return feature_sets
