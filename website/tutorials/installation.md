# Installation

Use a reviewed source checkout and an isolated Python environment. Python 3.11 on Linux is the initial target; package metadata permits Python 3.10 or later, but broad compatibility is not yet certified. Installation requires access to compatible packages (or a local wheelhouse). No PyPI release exists yet.

```bash
ROOT="$PWD"  # from repository root
WORK="$(mktemp -d)"
python3.11 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install "$ROOT"
"$WORK/venv/bin/python" -m pip check
"$WORK/venv/bin/brainpaths-motif" --help
```

| Need | Install from checkout root |
| --- | --- |
| Core portable data and descriptive motifs | `python -m pip install .` |
| Experimental schedule inference | `python -m pip install '.[motif]'` |
| Statistical helpers | `python -m pip install '.[statistics]'` |
| Plotting and statistical helpers | `python -m pip install '.[statistics,plotting]'` |
| Neuroimaging dependencies | `python -m pip install '.[neuroimaging]'` |
| Repository CPU tests | `python -m pip install '.[test]'` |

The installable wheel contains reusable modules and `brainpaths-motif`; checkout scripts are not installed as commands. Historical HMM resources are not distributed. The `docs/INSTALLATION.md` file in the reviewed checkout records the current environment and smoke-test instructions.

Continue with [your first analysis](first-analysis.md).
