"""Run-length encoding of one contiguous, already validated analysis window.

Internal state labels are zero-based. End indices are exclusive. A window edge
censors an episode even when its state is known beyond the window. No bridging.
"""
from numbers import Integral
import numpy as np


def positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def encode(x, k, *, boundary_after=None):
    """Return starts, exclusive ends and labels; reject invalid or split windows.

    If provided, boundary_after must have one Boolean per adjacent sample pair.
    A marked boundary is rejected, not silently joined or turned into a trial.
    Upstream alignment must establish physical continuity when no mask is supplied.
    """
    k = positive_int(k, "k")
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= k):
        raise ValueError("Expected a nonempty 1D integer path with labels in [0, k)")
    if boundary_after is not None:
        b = np.asarray(boundary_after)
        if b.shape != (len(x)-1,) or b.dtype.kind != 'b' or b.any():
            raise ValueError("Window contains a boundary or invalid boundary mask")
    cuts = np.r_[0, np.flatnonzero(x[1:] != x[:-1])+1, len(x)]
    return cuts[:-1], cuts[1:], x[cuts[:-1]].astype(int)


def threshold_samples(ms, sampling_hz=250):
    """Minimum clipped episode length; ceil to whole samples, zero means one."""
    if not np.isfinite(ms) or ms < 0 or not np.isfinite(sampling_hz) or sampling_hz <= 0:
        raise ValueError("Invalid threshold or sampling frequency")
    return max(1, int(np.ceil(ms * sampling_hz / 1000)))


# Historical mapping; keep exact order for compatibility.
THRESHOLDS = {0: 1, 16: 4, 28: 7}
