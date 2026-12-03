# Understanding the temporal organisation of brain activity

![BrainPATHS visual introduction](assets/figures/hero.svg)

BrainPATHS is a research software framework for studying how transient brain networks are recruited and organised into sequences. It connects dynamic neural modelling with sequence analysis and research on cognitive performance and neurological disease.

Developed at **Vrije Universiteit Brussel (VUB)**, within ETRO and AIMS. Project maintainer: [Jeroen Van Schependom](https://jeroenvanschependom.be).

**For researchers:** use the portable motif tools with your own aligned state sequences, or explore the source-checkout research workflows. **For students and collaborators:** start with the science pages and interactive demonstration.

## Scientific foundations

BrainPATHS builds on the TDE-HMM framework developed by Diego Vidaurre and colleagues, and on our published MEG research at VUB, from resting-state dynamics in multiple sclerosis (Van Schependom et al., 2019) to working memory (Rossi et al., 2023, 2024) and information processing speed (Burta et al., 2026). Our recent work uses the [osl-dynamics toolbox](https://github.com/OHBA-analysis/osl-dynamics) for dynamic brain modelling.

BrainPATHS addresses a complementary question: how are the inferred brain states organised into sequences? See [Publications and methodological foundations](publications/index.md) for the original research and software citations.

## Explore

| | |
| --- | --- |
| **[The science](science/index.md)** | Why state occupancies and individual transitions do not tell the whole story. |
| **[Methods](methods/index.md)** | From neural time series to episodes, motifs and statistical models. |
| **[Try a synthetic analysis](tutorials/first-analysis.md)** | Install the core library and count motifs in example data. |
| **[Research applications](applications/index.md)** | How we investigate cognition and multiple sclerosis using these tools. |

## What counts as evidence?

![Describe, predict and test: complementary analyses](assets/figures/evidence.svg)

We distinguish descriptive sequence patterns, held-out predictive information and inference relative to a calibrated null model. These are complementary questions rather than interchangeable conclusions.

> **Initial release (v0.1.0).** All illustrations are schematic or synthetic. Statistical inference and higher-order prediction remain experimental. Read [validation and limitations](validation/index.md) and [release status](about/index.md).
