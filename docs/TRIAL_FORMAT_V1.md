# BrainPATHS portable trial format v1

A NumPy `.npz` containing one rectangular, regularly sampled, event-aligned set of decoded hard-state paths. No pickle/object arrays. The producer is responsible for alignment to the acquisition, decoder provenance, event validity and state identities. BrainPATHS verifies internal consistency, not hardware timestamps or HMM correctness. This format is independent of the BRUMEG cohort, OSL-dynamics and MEG. It does not represent multiple HMMs in one archive.

## Required arrays

| Field | Shape | Type and contract |
|---|---|---|
| `schema_version` | scalar | integer 1 |
| `sampling_hz` | scalar | positive finite numeric |
| `n_states` | scalar | integer 2–32767, declared by producer; not inferred from observed labels |
| `decoder` | scalar | nonempty Unicode label, e.g. `viterbi` |
| `subject_id` | N | nonempty Unicode, no surrounding whitespace |
| `trial_id` | N | nonempty Unicode; unique `(subject_id, trial_id)` pairs |
| `time_ms` | T | finite regular shared event-relative grid at `1000/sampling_hz` ms, contains 0 and later samples |
| `states` | N×T | integer zero-based labels, valid range 0..K−1; missing samples −1 |
| `sample_valid` | N×T | Boolean, true if sample may be analysed |
| `boundary_after` | N×(T−1) | Boolean, true prohibits joining sample j to j+1 even if both valid |

Optional: `rt_s` (N finite nonnegative numbers in seconds or NaN); `group` and `condition` (N nonempty Unicode strings); `baseline_usable` (N Boolean flags supplied by producer); `posterior` (N×T×K floating probabilities in [0,1] summing to one on valid samples, NaN on invalid samples). Posterior need not match hard Viterbi labels. It is not used by current motif analysis. Missing optional fields have no implied defaults. Unequal trial durations can be represented on one common grid using invalid padding, not fabricated valid states. Unknown fields rejected. Raw timestamps, full continuous recordings, EEG/MEG sensor arrays, multiple sampling rates and inter-model alignment are outside v1.

## Construct from another HMM implementation

```python
import numpy as np
from brainpaths.data import TrialDataset, save_trials

# Replace these arrays with aligned exports. Set all physical gaps and
# inference resets in boundary_after. These examples are synthetic.
paths = np.array([[0,0,1,1,2,2,1,1], [1,1,2,2,0,0,2,2]])
d = TrialDataset(dict(
    schema_version=np.array(1), sampling_hz=np.array(100.),
    n_states=np.array(3), decoder=np.array('viterbi'),
    subject_id=np.array(['example_A','example_B']),
    trial_id=np.array(['1','1']), time_ms=np.arange(8)*10.-20.,
    states=paths, sample_valid=np.ones_like(paths,dtype=bool),
    boundary_after=np.zeros((2,7),dtype=bool),
))
save_trials('/tmp/my_private_states.npz',d)  # refuses overwrite; select a secure private location
```

This tiny example is descriptive only: the LOTO bootstrap requires at least two selected trials per subject and eligible L3 opportunities. Subject identifiers should be pseudonymous; pseudonymous data are still private. The checkout CLI refuses outputs inside the repository. The Python API/module entry point is not a security sandbox; the caller must select an appropriate private directory. Use only trusted NPZ files (pickle is disabled, but decompression and memory exhaustion remain possible). `TrialDataset` copies arrays and exposes them read-only by convention.

## BRUMEG adapter

`brainpaths-motif convert-brumeg` accepts script-50 NPZ + its exact row-aligned CSV. Checks integer subject/trial/study-code keys and baseline flags if present; normalises invalid hard states to −1, optional invalid soft posterior to NaN; retains the actual 250 Hz grid. Declared K and decoder are mandatory. Numeric subject IDs are zero-padded to the maximum width within the export to retain numerical ordering for bootstrap parity. RT is copied in seconds; no hidden RT filter. No clinical group map is inferred, and study-code linkage and physical onset indices are not exported. Keep the original raw/export provenance separately. This adapter does not replace the acquisition audit.
