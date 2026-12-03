# Portable data format v1

BrainPATHS accepts a rectangular NumPy `.npz` archive containing regularly sampled, event-aligned hard state paths. The format is independent of the model-fitting software. It does not accept object arrays or pickle data. Use only trusted files and keep participant data private.

| Required field | Shape and meaning |
| --- | --- |
| `schema_version` | Scalar integer `1` |
| `sampling_hz` | Scalar positive sampling rate |
| `n_states` | Scalar declared K, at least two |
| `decoder` | Scalar nonempty Unicode label |
| `subject_id`, `trial_id` | N nonempty Unicode labels, unique pairs |
| `time_ms` | T regularly spaced event-relative samples, including zero and later samples |
| `states` | N × T integer zero-based state paths; invalid samples use −1 |
| `sample_valid` | N × T Boolean mask |
| `boundary_after` | N × (T−1) Boolean mask prohibiting joins across resets or gaps |

Optional fields include `rt_s`, `group`, `condition`, `baseline_usable` and `posterior`. Missing optional fields have no implied defaults. Posterior probabilities are not used in the current motif analysis. The full contract is `docs/TRIAL_FORMAT_V1.md` in the source checkout, including valid ranges and optional-field constraints.

The producer must verify physical alignment and provenance; a successful format validation does not validate the HMM or the acquisition timestamps. Use pseudonymous identifiers and authorised private storage. See the [Python API example](api.md).
