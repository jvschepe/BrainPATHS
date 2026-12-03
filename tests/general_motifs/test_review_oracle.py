"""Independent-review oracle tests for portable motif extraction and LOTO expectations.

The oracle below is written from the documented contract (TRIAL_FORMAT_V1.md,
general.py and website/methods/null-models.md), not from the package helpers.
It uses exact fractions and plain loops. Synthetic data only.
"""
from fractions import Fraction as F
from itertools import product
import math
import random

import numpy as np
import pytest

from brainpaths.data import TrialDataset
from brainpaths.motifs.general import blocks, observed


# --------------------------------------------------------------------------- oracle
def _episodes(x, valid, boundary):
    out, i, n = [], 0, len(x)
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and valid[j] and not boundary[j - 1] and x[j] == x[i]:
            j += 1
        out.append((i, j, int(x[i])))
        i = j
    return out


def oracle_blocks(states, valid, boundary, time_ms, fs, minimum_ms):
    zero = [k for k, t in enumerate(time_ms) if abs(t) < 1e-8][0]
    minimum = max(1, math.ceil(minimum_ms * fs / 1000))
    result = []
    for tr, (x, v, b) in enumerate(zip(states, valid, boundary)):
        chain, prev_end = [], None
        for s, e, lab in _episodes(list(x), list(v), list(b)):
            if s < zero:
                continue
            if e - s < minimum:
                if len(chain) >= 2:
                    result.append((tr, chain))
                chain, prev_end = [], None
                continue
            if chain and not (prev_end == s and not b[s - 1]):
                if len(chain) >= 2:
                    result.append((tr, chain))
                chain = []
            chain.append((lab, s - zero))
            prev_end = e
        if len(chain) >= 2:
            result.append((tr, chain))
    return result


def oracle_counts(chains):
    c = {}
    for _, chain in chains:
        seq = [s for s, _ in chain]
        for L in (2, 3, 4):
            for i in range(len(seq) - L + 1):
                c[tuple(seq[i:i + L])] = c.get(tuple(seq[i:i + L]), 0) + 1
    return c


def oracle_loto(chains, trial_subject, K, fs, bin_ms, post_end_ms, alpha):
    nb = 1 if bin_ms is None else max(1, math.ceil(post_end_ms / bin_ms - 1e-10))
    alpha = F(alpha).limit_denominator(10**6)

    def bin_of(t):
        return 0 if nb == 1 else min(nb - 1, math.floor(t * 1000 / fs / bin_ms + 1e-10))

    tc = {}
    for tr, chain in chains:
        for (a, _), (d, t) in zip(chain, chain[1:]):
            tc[(tr, bin_of(t), a, d)] = tc.get((tr, bin_of(t), a, d), 0) + 1
    S = max(trial_subject) + 1
    E = {L: [dict() for _ in range(S)] for L in (3, 4)}
    for tr, s in enumerate(trial_subject):
        others = [u for u, z in enumerate(trial_subject) if z == s and u != tr]

        def cnt(bi, a, d):
            return sum(tc.get((u, bi, a, d), 0) for u in others)

        def P(bi, a, d):
            row = sum(cnt(bi, a, x) for x in range(K) if x != a)
            if row == 0 and nb > 1:
                num = sum(cnt(b2, a, d) for b2 in range(nb))
                den = sum(cnt(b2, a, x) for b2 in range(nb) for x in range(K) if x != a)
                return (num + alpha) / (den + (K - 1) * alpha)
            return (cnt(bi, a, d) + alpha) / (row + (K - 1) * alpha)

        for t2, chain in chains:
            if t2 != tr:
                continue
            seq = [x for x, _ in chain]
            bins = [bin_of(t) for _, t in chain]
            for L in (3, 4):
                for i in range(len(seq) - L + 1):
                    for rest in product(range(K), repeat=L - 1):
                        path = (seq[i], *rest)
                        if any(p == q for p, q in zip(path, path[1:])):
                            continue
                        pr = F(1)
                        for step in range(1, L):
                            pr *= P(bins[i + step], path[step - 1], path[step])
                        E[L][s][path] = E[L][s].get(path, F(0)) + pr
    return E, nb


# --------------------------------------------------------------------------- fixtures
def dataset(paths, subjects, fs=100., zero=0, valid=None, boundary=None, k=3):
    x = np.asarray(paths, np.int16)
    n, t = x.shape
    v = np.ones_like(x, bool) if valid is None else np.asarray(valid, bool)
    x = np.where(v, x, -1).astype(np.int16)
    b = np.zeros((n, t - 1), bool) if boundary is None else np.asarray(boundary, bool)
    return TrialDataset(dict(
        schema_version=np.array(1), sampling_hz=np.array(fs), n_states=np.array(k), decoder=np.array('oracle'),
        subject_id=np.asarray(subjects), trial_id=np.array([str(i) for i in range(n)]),
        time_ms=(np.arange(t) - zero) * 1000 / fs, states=x, sample_valid=v, boundary_after=b))


HAND = dataset([[0, 0, 1, 1, 0, 0, 2, 2],     # A1 -> 0,1,0,2
                [0, 0, 1, 1, 2, 2, 1, 1],     # A2 -> 0,1,2,1
                [1, 1, 2, 2, 1, 1, 0, 0],     # B1 -> 1,2,1,0
                [1, 1, 0, 0, 1, 1, 2, 2]],    # B2 -> 1,0,1,2
               ['A', 'A', 'B', 'B'])

# Derived by hand for subject A, stationary null, alpha = 1/2, K = 3.
# A1 is scored with probabilities from A2 only (0->1, 1->2, 2->1); A2 with A1 only (0->1, 1->0, 0->2).
HAND_E3_A = {(0, 1, 0): F(9, 16), (0, 1, 2): F(11, 16), (0, 2, 0): F(5, 16), (0, 2, 1): F(7, 16),
             (1, 0, 1): F(9, 16), (1, 0, 2): F(7, 16), (1, 2, 0): F(5, 16), (1, 2, 1): F(11, 16)}
HAND_E4_A = {(0, 1, 0, 1): F(21, 64), (0, 1, 0, 2): F(15, 64), (0, 1, 2, 0): F(13, 64), (0, 1, 2, 1): F(31, 64),
             (0, 2, 0, 1): F(11, 64), (0, 2, 0, 2): F(9, 64), (0, 2, 1, 0): F(15, 64), (0, 2, 1, 2): F(13, 64)}


def code(m, K):
    c = 0
    for v in m:
        c = c * K + v
    return c


# --------------------------------------------------------------------------- tests
def test_hand_calculated_blocks_and_counts():
    ep = blocks(HAND, 20)
    rows = {r['motif']: (r['count'], r['n_trials_with_motif'], r['n_subjects_with_motif']) for r in observed(ep)}
    assert rows['0→1'] == (3, 3, 2)          # A1, A2 and B2
    assert rows['1→2→1'] == (2, 2, 2)        # A2 and B1, overlapping windows counted
    assert rows['0→1→0→2'] == (1, 1, 1)
    assert sum(c for m, (c, _, _) in rows.items() if m.count('→') == 2) == 8   # 2 L3 windows x 4 trials


def test_hand_calculated_loto_expectations():
    kernel = pytest.importorskip('brainpaths.motifs._schedule_kernel')
    ep = blocks(HAND, 20)
    o3, e3, o4, e4 = kernel.analyse(ep['block_states'], ep['block_ptr'], ep['block_trial'],
                                    np.zeros_like(ep['block_times']), ep['trial_subject'], 2, 3, 1, 1, .5)
    for m, v in HAND_E3_A.items():
        assert e3[0, code(m, 3)] == pytest.approx(float(v), abs=1e-12), m
    for m, v in HAND_E4_A.items():
        assert e4[0, code(m, 3)] == pytest.approx(float(v), abs=1e-12), m
    assert [o3[0, code(m, 3)] for m in [(0, 1, 0), (1, 0, 2), (0, 1, 2), (1, 2, 1)]] == [1, 1, 1, 1]
    assert e3.sum(1) == pytest.approx(o3.sum(1)) and e4.sum(1) == pytest.approx(o4.sum(1))


def _random(rng):
    K, S, per, T = rng.choice([2, 3, 4]), rng.choice([2, 3]), rng.choice([2, 3]), rng.choice([12, 18, 25])
    fs, zero = rng.choice([100., 250., 256.]), rng.choice([0, 2, 4])
    x = np.empty((S * per, T), np.int16)
    for i in range(len(x)):
        s, t = rng.randrange(K), 0
        while t < T:
            d = rng.choice([1, 1, 2, 2, 3, 4, 6])
            x[i, t:t + d] = s
            t += d
            if rng.random() < .9:
                s = rng.choice([z for z in range(K) if z != s])
    v = np.ones_like(x, bool)
    b = np.zeros((len(x), T - 1), bool)
    for i in range(len(x)):
        if rng.random() < .5:
            a = rng.randrange(T)
            v[i, a:a + rng.choice([1, 2, 3])] = False
        if rng.random() < .3:
            b[i, rng.randrange(T - 1)] = True
    return dataset(x, np.repeat([f's{i}' for i in range(S)], per), fs=fs, zero=zero, valid=v, boundary=b, k=K)


@pytest.mark.parametrize('seed', range(4))
def test_random_blocks_and_observed_match_oracle(seed):
    rng = random.Random(seed)
    for _ in range(40):
        d = _random(rng)
        a = d.arrays
        minimum_ms = rng.choice([0, 10, 20, 30])
        ep = blocks(d, minimum_ms)
        want = oracle_blocks(a['states'], a['sample_valid'], a['boundary_after'], a['time_ms'], d.fs, minimum_ms)
        got = [(int(ep['block_trial'][i]), list(zip(ep['block_states'][lo:hi].tolist(), ep['block_times'][lo:hi].tolist())))
               for i, (lo, hi) in enumerate(zip(ep['block_ptr'][:-1], ep['block_ptr'][1:]))]
        assert got == want
        assert {tuple(map(int, r['motif'].split('→'))): r['count'] for r in observed(ep)} == oracle_counts(want)


@pytest.mark.parametrize('seed', range(4))
def test_random_loto_expectations_match_oracle(seed):
    kernel = pytest.importorskip('brainpaths.motifs._schedule_kernel')
    from brainpaths.motifs.schedule import destination_bins, validate_schedule
    rng = random.Random(100 + seed)
    checked = 0
    while checked < 10:
        d = _random(rng)
        minimum_ms = rng.choice([0, 10, 20])
        ep = blocks(d, minimum_ms)
        end = float(d.arrays['time_ms'][-1])
        for bin_ms in (None, rng.choice([30., 50., 70.])):
            alpha = rng.choice([.1, .5, 1.])
            try:
                nb, _ = validate_schedule(ep, fs=d.fs, post_end_ms=end, bin_ms=bin_ms, alpha=alpha, replicates=19, seed=1)
            except ValueError:
                continue
            K = ep['k']
            times = destination_bins(ep, d.fs, bin_ms, nb)
            _, e3, _, e4 = kernel.analyse(ep['block_states'], ep['block_ptr'], ep['block_trial'], times,
                                          ep['trial_subject'], ep['n_subjects'], K, nb, 1, alpha)
            # Expectations are computed from the oracle's own block extraction.
            chains = oracle_blocks(d.arrays['states'], d.arrays['sample_valid'], d.arrays['boundary_after'],
                                   d.arrays['time_ms'], d.fs, minimum_ms)
            E, nb2 = oracle_loto(chains, ep['trial_subject'].tolist(), K, d.fs, bin_ms, end, alpha)
            assert nb2 == nb
            for L, arr in ((3, e3), (4, e4)):
                for s in range(ep['n_subjects']):
                    for m in product(range(K), repeat=L):
                        if any(p == q for p, q in zip(m, m[1:])):
                            continue
                        assert arr[s, code(m, K)] == pytest.approx(float(E[L][s].get(m, 0)), abs=1e-9)
            checked += 1
