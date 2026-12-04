"""C1: feature extraction for automl, a thin wrapper over ``netml.pparser.PCAP``.

Responsibility: turn one pcap into one ``FeatureSet`` per representation.
Keep all feature math in ``netml.pparser`` (``burst.py`` for BURST).
"""
from netml.automl.types import FeatureSet  # noqa: F401  (contract)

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
        label for every flow when label_file is None.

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
        FeatureSet.y is the flow labels; FeatureSet.dim is the width used.
    """
    # TODO(C1): PCAP(...).pcap2flows(q_interval) once, then per representation:
    #   flow2features(rep, fft=fft, header=header, dim=dims.get(rep)), then
    #   label_flows(label_file, label) and build FeatureSet(rep, features, labels, dim, fids).
    raise NotImplementedError('C1: extract_features()')
