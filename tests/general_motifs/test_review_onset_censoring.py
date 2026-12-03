"""Characterise onset handling next to gaps (independent review).

Current policy (unchanged): a run that starts after an invalid sample or a reset
is treated as an onset. These tests pin that behaviour and the descriptive QC
that makes it visible; they do not change counts.
"""
import numpy as np
from brainpaths.data import TrialDataset
from brainpaths.motifs.general import blocks, observed, onset_censoring


def dataset(missing_pre_sample):
    # 100 Hz, stimulus at index 3. State 0 runs from -30 ms to +10 ms, then 1, 2, 1.
    x = np.array([[0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1]], np.int16)
    v = np.ones_like(x, bool)
    if missing_pre_sample:
        v[0, 2] = False
        x[0, 2] = -1
    return TrialDataset(dict(schema_version=np.array(1), sampling_hz=np.array(100.), n_states=np.array(3),
                             decoder=np.array('t'), subject_id=np.array(['a']), trial_id=np.array(['1']),
                             time_ms=(np.arange(11) - 3) * 10., states=x, sample_valid=v,
                             boundary_after=np.zeros((1, 10), bool)))


def test_observed_onset_excludes_run_spanning_stimulus():
    d = dataset(False)
    ep = blocks(d, 20)
    assert not [r for r in observed(ep) if r['length'] == 4]
    assert onset_censoring(d, ep) == dict(blocks_with_unobserved_first_onset=0, n_blocks=1)


def test_single_missing_pre_sample_creates_onset_and_is_reported():
    d = dataset(True)
    ep = blocks(d, 20)
    assert [r['motif'] for r in observed(ep) if r['length'] == 4] == ['0→1→2→1']
    assert onset_censoring(d, ep) == dict(blocks_with_unobserved_first_onset=1, n_blocks=1)
