# Time-aware first-order null models

A frequently recurring motif need not imply higher-order dynamics. If two states have strong reciprocal first-order transitions, their return motif will occur often even without dependence on the penultimate state.

![First-order preference in early and late windows](../assets/figures/time-aware.svg)

In this illustration both steps occur in the same time window. A reciprocal transition probability of 0.9 gives a conditional return probability of 0.81; with 0.5 it is 0.25. For transitions at different times, the product uses the probabilities at their respective destination onsets. A stationary matrix can conceal task-related variation.

**[Open the interactive return-probability demonstration](../assets/return-demo.html)** — change reciprocal probabilities, without adding any second-order memory. The demonstration is an analytic toy model, not an HMM fit or a significance test.

## Conditional bootstrap (experimental)

The portable schedule-conditioned null fixes the eligible episode schedules and initial states, then generates successor states using participant-specific stationary or binned first-order transition estimates. For motif expectations it excludes the held-out trial from transition estimation. The statistic is recalculated in each surrogate; max-T and max-absolute-T corrections are supplied separately within motif length (L3 or L4). Inference across lengths requires an additional multiplicity decision.

![Illustrative regularisation effect on return motifs](../assets/figures/regularisation.svg)

Sparse rows, pseudocounts, temporal binning and smooth estimates can distort the surrogate-generating probabilities. Simulation studies have identified inflated false-positive rates under some strictly first-order processes. Oracle generation is a useful diagnostic in synthetic settings, not a practical solution for unknown empirical transition probabilities. Model selection based on prediction alone does not ensure calibration.

Conditioning on observed episode schedules also does not establish a general sample-level Markov null; state-dependent durations, preprocessing and decoding uncertainty may matter. The current methods are experimental, and neither a small p-value nor an enriched motif establishes latent physiological memory. See [validation](../validation/index.md).

The portable CLI prints an experimental-inference warning and records it in `manifest.json` and every row of `schedule_null.csv`. The `p_enrichment` column is unadjusted; the two max-statistic columns adjust within length only. The manifest also reports transition support and pseudocount influence. These diagnostics are not a calibration certificate. Independent stress tests reproduced false-positive inflation even with correctly specified 50 ms bins and a pseudocount of 0.5. Reducing the pseudocount in those tests helped, but is not a general fix.
