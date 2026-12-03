"""Encode runs within each physically contiguous valid segment.

Unlike the MS fixed-window encoder, this permits breaks *between* segments.
No episode can bridge a missing sample or an inference reset. The caller
chooses onset windows, thresholds, censor policy and motif definitions.
"""
import numpy as np
from .episodes import encode, positive_int


def segmented_runs(states, k, valid, boundary_after):
    """Return (start, exclusive end, state) in chronological order."""
    k = positive_int(k, 'k')
    x, valid, boundary = map(np.asarray, (states, valid, boundary_after))
    if x.ndim != 1 or not x.size or x.dtype.kind not in 'iu':
        raise ValueError('Expected nonempty integer state path')
    if valid.shape != x.shape or valid.dtype.kind != 'b' or boundary.shape != (len(x)-1,) or boundary.dtype.kind != 'b':
        raise ValueError('Invalid valid/boundary masks')
    if np.any((x[valid] < 0) | (x[valid] >= k)):
        raise ValueError('Invalid state label on valid sample')
    cuts = np.r_[0, np.flatnonzero(boundary | ~valid[:-1] | ~valid[1:]) + 1, len(x)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if not valid[a]:
            continue
        starts, ends, labels = encode(x[a:b], k)
        for start, end, label in zip(starts, ends, labels):
            yield int(a+start), int(a+end), int(label)
