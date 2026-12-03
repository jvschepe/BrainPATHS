# Publications and methodological foundations

BrainPATHS grew out of research on transient brain network dynamics and cognition at Vrije Universiteit Brussel (VUB). It builds on established dynamic network modelling techniques and focuses on a complementary problem: the organisation of decoded brain-state sequences. The papers below are published antecedents, not reports of results from the current BrainPATHS motif-inference implementation.

## Our previous research

### Resting-state dynamics and multiple sclerosis

**Van Schependom et al. (2019).** Altered transient brain dynamics in multiple sclerosis: Treatment or pathology? *Human Brain Mapping*. [Article (DOI)](https://doi.org/10.1002/hbm.24737).

Application of TDE-HMMs to resting-state MEG to investigate network dynamics in MS and distinguish disease- and medication-related associations.

### Working memory

**Rossi et al. (2023).** A data-driven network decomposition of the temporal, spatial, and spectral dynamics underpinning visual-verbal working memory processes. *Communications Biology*. [Article (DOI)](https://doi.org/10.1038/s42003-023-05448-z).

Characterisation of transient functional networks during a visual-verbal working memory task in healthy participants.

**Rossi et al. (2024).** Disrupted working memory event-related network dynamics in multiple sclerosis. *Communications Biology*. [Article (DOI)](https://doi.org/10.1038/s42003-024-07283-2).

Extension of task-related dynamic network analysis to working memory impairment in MS.

### Information processing speed

**Burta et al. (2026).** Temporally Defined Brain Network Activation Associated With Slowed Information Processing Speed in Multiple Sclerosis. *Human Brain Mapping*. [Article (DOI)](https://doi.org/10.1002/hbm.70478).

Application of TDE-HMMs to MEG during the Symbol Digit Modalities Test. This work motivates investigation of how brain-state recruitment and sequence organisation relate to cognitive performance.

## Methodological foundations

**Vidaurre, Smith & Woolrich (2017).** Brain network dynamics are hierarchically organized in time. *Proceedings of the National Academy of Sciences*. [Article (DOI)](https://doi.org/10.1073/pnas.1705120114).

Evidence for hierarchical temporal organisation in resting-state fMRI networks, an important conceptual precedent for studying dependencies between brain states.

**Vidaurre et al. (2018).** Spontaneous cortical activity transiently organises into frequency specific phase-coupling networks. *Nature Communications*. [Article (DOI)](https://doi.org/10.1038/s41467-018-05316-z).

Introduction of the time-delay embedded HMM for identifying transient, spectrally defined networks in MEG.

**Vidaurre et al. (2018).** Discovering dynamic brain networks from big data in rest and task. *NeuroImage*. [Article (DOI)](https://doi.org/10.1016/j.neuroimage.2017.06.077).

Scalable HMM inference for dynamic network analysis of large resting-state and task neuroimaging datasets.

**Quinn et al. (2018).** Task-Evoked Dynamic Network Analysis Through Hidden Markov Modeling. *Frontiers in Neuroscience*. [Article (DOI)](https://doi.org/10.3389/fnins.2018.00603).

Demonstration of HMM-based analysis of rapidly changing, task-related MEG networks.

## Software: osl-dynamics

**Gohil et al. (2024).** osl-dynamics, a toolbox for modeling fast dynamic brain activity. *eLife*. [Article (DOI)](https://doi.org/10.7554/eLife.91949).

[osl-dynamics on GitHub](https://github.com/OHBA-analysis/osl-dynamics) · [Documentation](https://osl-dynamics.readthedocs.io/en/latest/)

We acknowledge Diego Vidaurre, Mark Woolrich and the osl-dynamics developers for their foundational methodological and software contributions. Our recent MEG applications use osl-dynamics for dynamic network modelling. BrainPATHS complements, rather than replaces, this software; its portable motif library works with aligned state paths from externally fitted models and does not require osl-dynamics at runtime.

## What to cite

Cite the exact BrainPATHS software release when it becomes available, and separately cite the model and implementation used to infer the states (for example, Vidaurre et al., 2018 and Gohil et al., 2024 for TDE-HMM analyses with osl-dynamics). Cite the relevant application papers when discussing their findings. For the two first-author Vidaurre papers from 2018, use the titles or DOIs above to disambiguate them.

The associated BrainPATHS methods and clinical manuscripts will be listed when publicly available. The cited earlier studies do not establish calibration of the new motif tests; see [validation and limitations](../validation/index.md) and [release and citation status](../about/index.md).
