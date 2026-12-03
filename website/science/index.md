# Why study sequences?

Brain activity changes over time. Dynamic network models describe this activity through a set of recurrent latent states, each representing a statistical pattern of neural activity rather than a fixed anatomical module.

Common summaries include fractional occupancy (how much time is assigned to a state), lifetime (episode duration) and transition probabilities (how often one state is followed by another). These measures describe important properties but do not fully specify how longer sequences are arranged in a realised recording.

![Matched occupancy and transitions with distinct A B A motifs](../assets/figures/same-transitions.svg)

Both illustrative sequences have seven equal-duration episodes, identical occupancy and exactly one occurrence of every directed edge between distinct states. Yet the second contains an A → B → A motif and the first does not. This is a finite-sequence example, **not** a demonstration that either sequence is non-Markovian.

BrainPATHS asks whether specific recurring sequences contain information beyond simpler summaries, and whether sequence organisation is related to task performance or neurological disease.

Earlier work on the hierarchical organisation of brain network dynamics ([Vidaurre et al., 2017](https://doi.org/10.1073/pnas.1705120114)) provides an important precedent for studying temporal structure beyond isolated states. BrainPATHS focuses on episode-level motifs and explicitly specified comparison models; see the [scientific foundations](../publications/index.md).

Continue with [motif extraction](../methods/motifs.md), [time-aware null models](../methods/null-models.md) or [cognition and disease](cognition.md).
