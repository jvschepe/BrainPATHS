# Python API: a minimal example

The core Python library can be used without the repository-level launcher.

```python
import numpy as np
from brainpaths.data import TrialDataset
from brainpaths.motifs.general import blocks, observed

paths = np.array([[0, 0, 1, 1, 0, 0, 2, 2]])
dataset = TrialDataset(dict(
    schema_version=np.array(1),
    sampling_hz=np.array(100.),
    n_states=np.array(3),
    decoder=np.array("synthetic"),
    subject_id=np.array(["example"]),
    trial_id=np.array(["1"]),
    time_ms=np.arange(8) * 10.,
    states=paths,
    sample_valid=np.ones_like(paths, dtype=bool),
    boundary_after=np.zeros((1, 7), dtype=bool),
))
episodes = blocks(dataset, minimum_ms=20)
for row in observed(episodes, lengths=(3,)):
    print(row["motif"], row["count"])
```

Expected output:

```text
0→1→0 1
1→0→2 1
```

Use `brainpaths.data.save_trials(path, dataset)` to write the archive to a new authorised path and `brainpaths.data.load_trials(path)` to read it. This example is descriptive only; it has too few participants and trials for bootstrap inference.

The current API is a development interface; stability across future releases is not promised. The source checkout contains additional reusable modules for states and statistics.
