# Your first motif analysis

This tutorial uses the bundled synthetic first-order generator. It creates 240 trials from 12 synthetic participants, three states, 100 Hz sampling and fixed 50 ms episodes. It does not use MEG, patients, trained HMMs or TensorFlow.

## 1. Install and generate data

Start in the root of the reviewed source checkout. Keep generated data outside the repository.

```bash
ROOT="$PWD"
WORK="$(mktemp -d)"
python3.11 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install "$ROOT"
"$WORK/venv/bin/python" "$ROOT/examples/portable_motifs.py" \
    --out "$WORK/synthetic.npz"
```

## 2. Validate the portable archive

```bash
"$WORK/venv/bin/brainpaths-motif" validate --input "$WORK/synthetic.npz"
```

The report includes the declared number of states, sampling frequency, trial and participant counts and event-relative time range. It validates the internal data contract, not acquisition alignment.

## 3. Count observed motifs

```bash
"$WORK/venv/bin/brainpaths-motif" analyse \
    --input "$WORK/synthetic.npz" --minimum-ms 20 \
    --out "$WORK/observed"
```

Without `--execute`, the command prints a plan and writes no files. After inspecting it, execute:

```bash
"$WORK/venv/bin/brainpaths-motif" analyse \
    --input "$WORK/synthetic.npz" --minimum-ms 20 \
    --out "$WORK/observed" --execute
```

Use a new output directory for each run. You should obtain `observed_motifs.csv` and `manifest.json`.

## 4. Interpret the output

| Column | Meaning |
| --- | --- |
| `length` | Number of episodes in the motif |
| `motif` | Ordered zero-based state labels |
| `count` | Number of eligible occurrences, including overlapping windows |
| `n_trials_with_motif` | Number of distinct trials containing the motif |
| `n_subjects_with_motif` | Number of distinct participants containing the motif |

For this seeded example, the following are actual software-generated synthetic counts (not empirical data):

| Motif | Count | Trials containing motif | Participants containing motif |
| --- | ---: | ---: | ---: |
| 2→0→1 | 389 | 205 | 12 |
| 0→2→0 | 385 | 189 | 12 |
| 2→1→2 | 376 | 189 | 12 |
| 0→1→2 | 371 | 210 | 12 |
| 1→2→1 | 370 | 195 | 12 |

The manifest records input and source hashes, settings, quality-control counts and output hashes. These counts do not establish enrichment or statistical significance.

## Next steps

Use the [portable data format](input-format.md) to bring your own aligned decoded state paths. The optional [schedule-conditioned null](../methods/null-models.md) is experimental and needs separate installation (`.[motif]`) and calibration; it is deliberately not part of this introductory analysis.
