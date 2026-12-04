"""C1: burst / time-series features for flows.

Consumed by ``PCAP.flow2features('BURST')`` in ``parser.py``.

Same contract as the other ``_get_*`` extractors in ``parser.py``:
take ``flows`` (a list of ``(fid, pkts)``) and return ``(features, fids)``,
where ``features`` is a list of per-flow lists of floats (variable length is
fine; ``flow2features`` cuts or zero-pads each one to ``dim``).

This module must not import ``parser.py`` (circular import). Pass any helper,
such as a packet-time function, in as an argument.
"""

DEFAULT_BURST_GAP = 0.1   # seconds; packets closer than this belong to one burst


def get_BURST(flows, get_time, *, burst_gap=DEFAULT_BURST_GAP):
    """Extract burst features from each flow.

    Parameters
    ----------
    flows: list of (fid, pkts)

    get_time: callable(pkt) -> float
        packet timestamp in seconds (parser.py passes ``_get_frame_time``).

    burst_gap: float (default is DEFAULT_BURST_GAP)
        inter-arrival gap in seconds that ends a burst.

    Returns
    -------
    features: list of list of float
    fids: list of five-tuples
    """
    # TODO(C1): define the per-flow burst vector (e.g. burst sizes, durations, gaps)
    raise NotImplementedError('C1: get_BURST()')
