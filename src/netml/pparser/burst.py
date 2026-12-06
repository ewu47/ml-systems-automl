"""C1: burst / time-series features for flows.

Consumed by ``PCAP.flow2features('BURST')`` in ``parser.py``.

Same contract as the other ``_get_*`` extractors in ``parser.py``:
take ``flows`` (a list of ``(fid, pkts)``) and return ``(features, fids)``,
where ``features`` is a list of per-flow lists of floats (variable length is
fine; ``flow2features`` cuts or zero-pads each one to ``dim``).

This module must not import ``parser.py`` (circular import). Pass any helper,
such as a packet-time function, in as an argument.

Feature vector
--------------
A burst is a maximal run of packets in which every inter-arrival gap is
<= ``burst_gap``. Each burst contributes ``BURST_FIELDS`` values, in order:

    n_pkts      packets in the burst
    n_bytes     total bytes in the burst (``len(pkt)``, as in SIZE)
    duration    last packet time - first packet time, in seconds
    gap_before  idle time since the previous burst ended, in seconds (0 for the first)

A flow's vector is its bursts' values concatenated in time order, so cutting
it to ``dim`` keeps whole leading bursts when ``dim`` is a multiple of
``BURST_FIELDS``.
"""
import numpy as np

DEFAULT_BURST_GAP = 0.1   # seconds; packets closer than this belong to one burst

BURST_FIELDS = ('n_pkts', 'n_bytes', 'duration', 'gap_before')


def _flow_bursts(pkts, get_time, burst_gap):
    """Return the flat burst vector of one flow (len is a multiple of len(BURST_FIELDS))."""
    if not pkts:
        return []
    times = np.array([get_time(pkt) for pkt in pkts], dtype=float)
    sizes = np.array([len(pkt) for pkt in pkts], dtype=float)

    # index of the first and last packet of each burst
    starts = np.r_[0, np.flatnonzero(np.diff(times) > burst_gap) + 1]
    ends = np.r_[starts[1:], len(times)] - 1

    n_pkts = ends - starts + 1
    n_bytes = np.add.reduceat(sizes, starts)
    duration = times[ends] - times[starts]
    gap_before = np.r_[0.0, times[starts[1:]] - times[ends[:-1]]]

    # one row per burst, flattened burst by burst: [n_pkts, n_bytes, duration, gap_before, ...]
    return np.column_stack([n_pkts, n_bytes, duration, gap_before]).ravel().tolist()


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
        per flow, ``len(BURST_FIELDS)`` values per burst (see module docstring).
    fids: list of five-tuples
    """
    if burst_gap < 0:
        raise ValueError(f'burst_gap ({burst_gap!r}) must be >= 0')

    features = []
    fids = []
    for fid, pkts in flows:
        features.append(_flow_bursts(pkts, get_time, burst_gap))
        fids.append(fid)
    return features, fids
