# Installation and verification

Python 3.11 on Linux is the initial target. Install from a clean source snapshot in an isolated environment. No PyPI release is asserted.

```bash
WORK=$(mktemp -d)
python3.11 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install '.[test]'
python -m pip check
python -m pytest -q
python -m unittest discover -s tools/tests -v
python tools/check_release.py
```

The NumPy-only core is installed with `pip install .`; schedule inference requires `.[motif]`. See the [installation tutorial](../website/tutorials/installation.md) for other extras. The full historical HMM environment and reference tests are not included. Build distributions in a fresh clone or extracted committed archive to avoid stale build files. Keep research outputs outside the checkout.

For wheel/sdist validation, install `build`, build into a fresh output directory and use `tools/check_release.py --wheel PATH --sdist PATH`. Install the wheel into a second isolated environment and use `tools/smoke_install.py --expect-core-only` or `--schedule` (with the motif extra).
