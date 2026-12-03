# Episode and motif extraction

An episode is a contiguous run of a decoded state. A motif is an ordered window of consecutive eligible episodes, such as A → B → A (length three). Overlapping windows are counted; each occurrence belongs to a trial and participant.

![Example of matched transitions but different motifs](../assets/figures/same-transitions.svg)

## Current portable extraction policy

The event-aligned hard-state path is segmented at invalid samples and explicit inference boundaries. Only runs beginning at or after stimulus onset enter the analysis. A run that began before onset is excluded, even if it continues afterwards. Eligible episodes must meet the specified duration threshold on the observed portion; short runs break the motif rather than being silently bridged. A clipped right-edge run can be retained if long enough. No motif joins separate trials or discontinuous blocks.

At a recording start, immediately after a missing sample or after an inference boundary, the true onset of a run may be unknown. The current observed-run policy retains eligible runs in those circumstances. `onset_qc` in the portable CLI manifest reports how many retained blocks have an unobserved first onset. Missingness immediately before the stimulus can therefore affect motif counts even if all post-stimulus samples are valid. This is a descriptive diagnostic, not a correction or an alternative extraction policy.

The reusable implementation enumerates lengths 2, 3 and 4 and returns sparse observed counts, numbers of trials containing each motif and numbers of participants containing it. These are descriptive quantities; they are not p-values or evidence for higher-order dependence. State labels in files are zero-based integers.

The threshold is a scientific design choice. Sampling frequency, decoding, gaps, resets and truncation can all alter the resulting episodes. Use the same explicit policy when comparing datasets and report the manifest settings.

Try the [synthetic tutorial](../tutorials/first-analysis.md).
