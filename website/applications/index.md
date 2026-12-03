# Research applications

BrainPATHS grew out of research on task-related MEG brain-state dynamics, information processing speed and multiple sclerosis. The research workflows and reusable package address different needs.

## Previous published applications

| Study | Research focus |
| --- | --- |
| [Van Schependom et al. (2019)](https://doi.org/10.1002/hbm.24737) | Resting-state MEG in MS, including treatment-related differences in brain network dynamics. |
| [Rossi et al. (2023)](https://doi.org/10.1038/s42003-023-05448-z) | Dynamic network organisation during visual-verbal working memory in healthy participants. |
| [Rossi et al. (2024)](https://doi.org/10.1038/s42003-024-07283-2) | Event-related working memory network dynamics in MS. |
| [Burta et al. (2026)](https://doi.org/10.1002/hbm.70478) | Task-related network dynamics and information processing speed in MS. |

These earlier applications used HMM-based dynamic network analysis and motivated BrainPATHS; they are not validation studies of the current motif-inference implementation. See [Publications](../publications/index.md) for the methodological references as well.

## Task-related brain-state sequences

The methodological workflow investigates recurring sequences of decoded states, temporal first-order confounds and the relationship between motifs and behaviour. Simulations assess how modelling assumptions affect inference. See [methods](../methods/index.md) and [validation](../validation/index.md).

## Multiple sclerosis and cognition

Study-specific clinical workflows can quantify state metrics, transitions and selected motif properties, and investigate their relationships with group and clinical variables. They require authorised MEG exports, metadata and fit-specific state correspondence. They are not distributed in this release and do not constitute a diagnostic tool.

## Reproduction versus reuse

The reusable library begins with [portable state paths](../tutorials/input-format.md). Exact reproduction requires approved original data, code, settings and environment. Cleared manuscript-specific materials can be added later.
