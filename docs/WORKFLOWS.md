# Checkout tools

The portable entry point is `brainpaths-motif`. The following checkout scripts can also be run with Python from the repository root. Consult `--help` for inputs; where offered, plan mode does not write until `--execute` is passed. Use fresh output directories outside the source tree.

| Script | Purpose |
| --- | --- |
| `motif_analysis/run_general.py` | Portable analysis adapter |
| `motif_analysis/run_predictive_experiment.py` | Experimental nested held-out prediction |
| `motif_analysis/audit_smooth_transitions.py` | Experimental audit for script-50 exports; defaults are reference conventions, not universal choices |
| `motif_analysis/simulations/run_portable_calibration.py` | Synthetic calibration |
| `motif_analysis/simulations/run_portable_stress.py` | Synthetic confound experiments |
| `motif_analysis/simulations/run_oracle_calibration.py` | Synthetic oracle calibration |
| `motif_analysis/simulations/run_smooth_calibration.py` | Synthetic smoothing calibration |

Inference and prediction remain experimental. The scripts do not establish clinical validity or a calibrated general test of physiological memory. Original study-specific launchers, HMM training and clinical reference workflows remain private pending separate review.
