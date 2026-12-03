# Methods overview

![From continuous signals to motif counts](../assets/figures/pipeline.svg)

BrainPATHS supports a workflow from model-derived hard state paths to episode-level sequence analysis. HMM fitting and decoding are performed externally; historical training workflows are not included. The reusable motif library begins with a portable, event-aligned state dataset.

| Stage | Output |
| --- | --- |
| [Brain-state modelling](hmm.md) | State probabilities and decoded state paths |
| [Episode and motif extraction](motifs.md) | Eligible sustained episodes, sequence counts and prevalence |
| [Time-aware null models](null-models.md) | Experimental conditional motif expectations and bootstrap statistics |
| [Higher-order prediction](prediction.md) | Experimental held-out next-state log loss |

A state number is an arbitrary model label. State identities across separate fits must be assessed rather than matched by number alone. No motif is inherently a causal pathway.
