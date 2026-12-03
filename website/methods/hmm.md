# Brain-state modelling

A hidden Markov model (HMM) represents a time series using a latent discrete state and state-specific observation distributions. In a conventional first-order HMM the latent state transition depends on the preceding latent state. The decoded hard paths are estimates, not direct observations of neural state.

## Time-delay embedded HMMs

The TDE-HMM introduced by [Vidaurre et al. (2018)](https://doi.org/10.1038/s41467-018-05316-z) models lagged covariance structure, allowing transient states to be characterised in terms of their spatial and spectral properties. [Quinn et al. (2018)](https://doi.org/10.3389/fnins.2018.00603) demonstrated the use of HMMs for task-evoked MEG network dynamics. Earlier work by [Vidaurre et al. (2017)](https://doi.org/10.1073/pnas.1705120114) investigated hierarchical temporal organisation in resting-state fMRI.

Our recent MEG studies use [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics), described by [Gohil et al. (2024)](https://doi.org/10.7554/eLife.91949). Consult its [documentation](https://osl-dynamics.readthedocs.io/en/latest/) for model fitting and decoding. The study-specific reference pipeline includes training, decoding, export, posterior-weighted spectral characterisation and state correspondence checks; that historical pipeline is not distributed in this release.

BrainPATHS takes aligned decoded state paths as input and investigates their episode-level organisation. A recurring motif is not by itself evidence against a first-order HMM: time variation, decoding, duration selection and estimation can affect the observed sequences. See [time-aware null models](null-models.md) and [validation](../validation/index.md).

![Conceptual analysis pipeline](../assets/figures/pipeline.svg)

## What the library requires

For general motif analysis you do **not** need to train an HMM using BrainPATHS. You can export a decoded path from a different model into the [portable format](../tutorials/input-format.md). The producer must establish valid alignment, state identities and decoder provenance.

Model fitting, decoding and state correspondence must be performed externally. Historical HMM training workflows are not included. Do not load untrusted model pickles.
