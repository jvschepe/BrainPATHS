"""Adjacent qualifying episodes and participant-pooled directed metrics."""
import numpy as np
from .episodes import positive_int


def div(n, d):
    return float(n/d) if d > 0 else np.nan


def adjacent_counts(labels, durations, k, minimum):
    """Both ORIGINAL neighbouring episodes must qualify; never bridge a short run.

    Input is an encoding of a single contiguous window, not concatenated trials.
    """
    k = positive_int(k, 'k')
    minimum = positive_int(minimum, 'minimum')
    labels, durations = np.asarray(labels), np.asarray(durations)
    if (labels.ndim != 1 or not labels.size or labels.shape != durations.shape
        or labels.dtype.kind not in 'iu' or durations.dtype.kind not in 'iu'
        or np.any(labels < 0) or np.any(labels >= k) or np.any(durations <= 0)
        or np.any(labels[1:] == labels[:-1])):
        raise ValueError('Invalid run-length encoding')
    q = durations >= minimum
    ok = q[:-1] & q[1:]
    tr = np.zeros((k,k), int)
    np.add.at(tr, (labels[:-1][ok], labels[1:][ok]), 1)
    return tr


def incoming(tr, s, min_opportunities):
    """Destination probability among departures from all OTHER states."""
    inc = tr[:,s].sum()
    den = tr.sum() - tr[s].sum()
    return (100*div(inc, den) if den >= min_opportunities else np.nan, inc, den)


def transition_rows(tr, min_opportunities=5):
    """One-based off-diagonal rows, with reference denominator conventions."""
    positive_int(min_opportunities, 'min_opportunities')
    tr = np.asarray(tr)
    if (tr.ndim != 2 or tr.shape[0] != tr.shape[1] or not tr.size
        or tr.dtype.kind not in 'iu' or (tr < 0).any() or tr.diagonal().any()):
        raise ValueError('Expected square nonnegative integer counts with zero diagonal')
    total = tr.sum()
    rows = []
    for s in range(len(tr)):
        den = tr[s].sum()
        for dest,c in enumerate(tr[s]):
            if s == dest:
                continue
            other_den = total - den - tr[dest].sum()
            other_in = tr[:,dest].sum() - c
            rows.append(dict(source=s+1,destination=dest+1,count=int(c),source_departures=int(den),
                probability_pp=100*div(c,den) if den>=min_opportunities else np.nan,
                other_source_departures=int(other_den),source_specificity_pp=100*(div(c,den)-div(other_in,other_den)) if min(den,other_den)>=min_opportunities else np.nan))
    return rows
