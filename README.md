# BrainPATHS

![BrainPATHS: from neural activity to recurring state sequences](website/assets/figures/hero.svg)

**Research software for the temporal organisation of brain activity.** BrainPATHS brings together brain-state modelling, sequence analysis and reproducible research workflows to investigate how dynamic neural networks relate to cognition and neurological disease.

> **v0.1.0 — initial research software release.** Experimental inference is not a validated general test of physiological memory. Study data, trained models and participant-level outputs are not distributed.

Developed at **Vrije Universiteit Brussel (VUB)**, within ETRO and AIMS. Project maintainer: [Jeroen Van Schependom](https://jeroenvanschependom.be).

## Scientific foundations and previous research

BrainPATHS builds on the time-delay embedded hidden Markov model (TDE-HMM) introduced by [Vidaurre et al. (2018)](https://doi.org/10.1038/s41467-018-05316-z) and task-related HMM analysis by [Quinn et al. (2018)](https://doi.org/10.3389/fnins.2018.00603). Our recent MEG studies use [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics), the dynamic brain modelling toolbox described by [Gohil et al. (2024)](https://doi.org/10.7554/eLife.91949).

The VUB research programme has applied TDE-HMMs to resting-state activity in multiple sclerosis ([Van Schependom et al., 2019](https://doi.org/10.1002/hbm.24737)), working memory ([Rossi et al., 2023](https://doi.org/10.1038/s42003-023-05448-z); [2024](https://doi.org/10.1038/s42003-024-07283-2)) and information processing speed ([Burta et al., 2026](https://doi.org/10.1002/hbm.70478)). BrainPATHS complements these approaches by analysing the organisation of decoded state sequences; it is not a replacement for HMM fitting software.

See [Publications and methodological foundations](website/publications/index.md) for the papers and citation guidance.

## Why sequences?

Two recordings may have identical state occupancies and even identical first-order transition counts, yet contain different sequences of three or more states. BrainPATHS provides tools to describe this temporal structure and investigate whether it goes beyond specified first-order models.

![Two synthetic sequences with identical state and transition counts but distinct motif counts](website/assets/figures/same-transitions.svg)

## Explore BrainPATHS

| Area | Scope |
| --- | --- |
| **[The science](website/science/index.md)** | Brain dynamics, sequence organisation and cognitive performance |
| **[Methods](website/methods/index.md)** | HMMs, episode extraction, motifs and time-aware nulls |
| **[Tutorials](website/tutorials/first-analysis.md)** | Run an analysis on synthetic data without MEG or TensorFlow |
| **[Research applications](website/applications/index.md)** | Research context: MEG and multiple sclerosis |
| **[Validation and limitations](website/validation/index.md)** | What is tested, what is experimental and what remains unresolved |

A dedicated documentation site is provided in `website/`. Preview instructions: [website guide](docs/WEBSITE_PREVIEW.md). Online documentation: [BrainPATHS website](https://jvschepe.github.io/BrainPATHS/).

## Quick start

From the reviewed source checkout, using Python 3.11 on Linux:

```bash
ROOT="$PWD"
WORK="$(mktemp -d)"
python3.11 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install "$ROOT"
"$WORK/venv/bin/python" "$ROOT/examples/portable_motifs.py" --out "$WORK/synthetic.npz"
"$WORK/venv/bin/brainpaths-motif" validate --input "$WORK/synthetic.npz"
"$WORK/venv/bin/brainpaths-motif" analyse --input "$WORK/synthetic.npz" \
    --minimum-ms 20 --out "$WORK/observed" --execute
```

This produces motif counts and a reproducibility manifest. Outputs are outside the repository. State labels are zero-based. See [the full tutorial](website/tutorials/first-analysis.md) and [input schema](website/tutorials/input-format.md).

## What is available?

- **Reusable library:** portable trial format, state metrics and descriptive motif extraction (NumPy core).
- **Research context:** HMM fitting and clinical reference workflows remain private. This release begins with aligned decoded state paths.
- **Experimental:** schedule-conditioned parametric bootstrap, smooth transition estimation and higher-order prediction. These require additional methodological validation before confirmatory use.

## Repository and installation

| Path | Role |
| --- | --- |
| `src/brainpaths/` | Reusable Python package |
| `motif_analysis/` | Portable analysis and experimental simulation runners |
| `examples/` · `tests/` | Synthetic examples and regression tests |
| `website/` | Reviewed public-facing science and usage documentation |
| `docs/` | Public technical documentation |

See [installation](docs/INSTALLATION.md) for optional extras and tests. See [checkout tools](docs/WORKFLOWS.md) for the portable and experimental runners.

## Scientific status, citation and data governance

All website figures are schematic or synthetic. No unpublished empirical results are presented. The validation page distinguishes numerical verification, predictive performance and statistical calibration. The [publications page](website/publications/index.md) cites already published work that motivates the software. Unpublished manuscript-specific results and conclusions are not included.

BrainPATHS is distributed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for attribution. Cite the exact software version using [CITATION.cff](CITATION.cff) and its archived DOI when available. The [GitHub releases page](https://github.com/jvschepe/BrainPATHS/releases) identifies the released versions. Keep research data, clinical identifiers, trained models and private outputs outside version control. See [release and citation status](website/about/index.md).
