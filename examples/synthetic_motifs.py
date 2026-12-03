"""Synthetic observed motif counts using the existing Paper 1 block policy.

No HMM fit, null model, p-value or research data. State labels are zero-based.
Run from the checkout with PYTHONPATH=src, or after installing brainpaths.
"""
from collections import Counter
import numpy as np
from brainpaths.motifs.blocks import onset_conditioned_blocks
from brainpaths.states.episodes import threshold_samples


def example_counts():
    time_ms = np.arange(-500, 704, 4)
    # 125 pre-stimulus samples, then four sustained post-stimulus runs.
    trial = np.repeat([0, 1, 2, 1, 0], [125, 40, 40, 40, 56])
    paths = np.stack([trial, trial])
    valid = np.ones_like(paths, dtype=bool)
    boundaries = np.zeros((2, len(time_ms) - 1), dtype=bool)
    # The second trial has a reset at the 2 -> 1 transition. A motif cannot cross it.
    boundaries[1, 125 + 40 + 40 - 1] = True
    blocks = onset_conditioned_blocks(paths, valid, boundaries, time_ms,
                                       np.array(['synthetic_A', 'synthetic_B']),
                                       k=3, minimum_samples=threshold_samples(16))
    counts = Counter()
    for start, end in zip(blocks['block_ptr'][:-1], blocks['block_ptr'][1:]):
        states = blocks['block_states'][start:end].tolist()
        for length in (2, 3, 4):
            counts.update(tuple(states[i:i + length])
                          for i in range(len(states) - length + 1))
    return counts


if __name__ == '__main__':
    print('Synthetic observed counts; 16 ms; zero-based states')
    for motif, count in sorted(example_counts().items(), key=lambda p: (len(p[0]), p[0])):
        print(f"{' -> '.join(map(str, motif))}: {count}")
