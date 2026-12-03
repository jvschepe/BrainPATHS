# Validation and limitations

![Describe, predict and test are complementary](../assets/figures/evidence.svg)

BrainPATHS distinguishes software verification from scientific validation. Passing a unit test confirms a particular behaviour under its test conditions, not the validity of every statistical conclusion.

| Component | Current status |
| --- | --- |
| Portable archive and descriptive motif extraction | Core workflow with synthetic and regression tests |
| Historical HMM and clinical workflows | Not distributed in this release |
| Schedule-conditioned bootstrap | Experimental: calibration depends on the generating model and estimation |
| Smoothed transition models | Experimental: prediction improvement does not imply calibrated inference |
| Hierarchical / higher-order predictive comparison | Experimental: held-out trial prediction, no formal inferential p-values |

## Statistical limitations

First-order dynamics can vary with time; fine temporal resolution may introduce sparse transition estimates. Regularisation can bias surrogate generation even when it improves held-out prediction. Conditional episode schedules, state-dependent dwell times, decoder uncertainty, task conditions and participant heterogeneity may all affect inference. Existing stress tests do not establish calibration for arbitrary empirical datasets. Within-length corrections do not by themselves control error across multiple motif lengths or analyses.

The portable CLI marks schedule-null results as experimental in its warnings, manifest and CSV. Transition-support and onset-censoring diagnostics help identify limitations but do not validate inference. The current release does not establish a confirmatory test of higher-order physiological memory.

## Software verification

The source checkout provides synthetic and independent numerical oracle tests, plus an isolated installation smoke test. Run from the repository root with the appropriate dependencies:

```bash
python -m pytest -q
```

Review failures and skips. These tests do not retrain HMMs or reproduce empirical analyses. The full private reference suite is separate. A clean-environment installation and full test run are recommended for each release.

## Scope

No clinical deployment, diagnostic performance, causal network interpretation or universal test of latent physiological memory is claimed. Additional calibration and empirical generalisation are ongoing research, not requirements that can be inferred from software execution alone.
