"""Exercise the installed wheel outside the checkout, using synthetic data only.

Run with python -I /path/to/checkout/tools/smoke_install.py [--schedule] [--expect-core-only].
No source-tree imports, research data, pickle, or network access.
"""
import argparse
import csv
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import brainpaths
from brainpaths.data import TrialDataset, load_trials, save_trials
from brainpaths.motifs.general import blocks, observed


def fixture():
    x = np.tile(np.repeat([0, 1, 2, 1, 0], [4, 2, 3, 2, 3]), (4, 1)).astype(np.int16)
    return TrialDataset(dict(
        schema_version=np.array(1), sampling_hz=np.array(100.0),
        n_states=np.array(3), decoder=np.array("synthetic"),
        subject_id=np.array(["a", "a", "b", "b"]),
        trial_id=np.array(["1", "2", "1", "2"]),
        time_ms=(np.arange(14)-3)*10.0, states=x,
        sample_valid=np.ones_like(x, dtype=bool),
        boundary_after=np.zeros((4, 13), dtype=bool),
    ))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", action="store_true")
    p.add_argument("--expect-core-only", action="store_true")
    a = p.parse_args()
    check(not (a.schedule and a.expect_core_only), "Choose core-only or schedule")
    installed = Path(brainpaths.__file__).resolve()
    checkout = Path(__file__).resolve().parents[1]
    check(not installed.is_relative_to(checkout), "Imported checkout rather than installed wheel")
    check(installed.is_relative_to(Path(sys.prefix).resolve()), "Package not installed in active environment")
    if a.expect_core_only:
        for name in ("numba", "tensorflow", "osl_dynamics", "pandas", "statsmodels", "mne"):
            check(importlib.util.find_spec(name) is None, f"Unexpected dependency installed: {name}")
    entry = next(e for e in importlib.metadata.distribution("brainpaths").entry_points
                 if e.group == "console_scripts" and e.name == "brainpaths-motif")
    check(entry.value == "brainpaths.motifs.general_cli:main", "Wrong CLI entry point")
    command = Path(sys.executable).parent / ("brainpaths-motif.exe" if sys.platform == "win32" else "brainpaths-motif")
    check(command.is_file(), "Missing installed console command")
    with tempfile.TemporaryDirectory(prefix="brainpaths-smoke-") as tmp:
        tmp = Path(tmp)
        f = tmp / "input.npz"
        save_trials(f, fixture())
        d = load_trials(f)
        rows = observed(blocks(d, 20))
        counts = {r["motif"]: r["count"] for r in rows}
        check(counts.get("1→2→1→0") == 4, "Unexpected L4 count")
        out = tmp / "descriptive"
        def run(*args):
            env = {k: v for k, v in os.environ.items()
                   if k not in ("PYTHONPATH", "PYTHONHOME")}
            return subprocess.run([str(command), *map(str, args)], cwd=tmp, env=env,
                                  check=True, capture_output=True, text=True).stdout
        report = json.loads(run("validate", "--input", f))
        check(report["n_trials"] == 4, "Wrong trial count")
        base = ["analyse", "--input", f, "--minimum-ms", "20"]
        run(*base, "--out", out)
        check(not out.exists(), "Plan mode wrote outputs")
        run(*base, "--out", out, "--execute")
        with (out / "observed_motifs.csv").open(encoding="utf-8") as handle:
            got = {r["motif"]: int(r["count"]) for r in csv.DictReader(handle)}
        check(got == counts, "Installed CLI and API differ")
        check(json.loads((out / "manifest.json").read_text())["complete"], "Incomplete manifest")
        if a.schedule:
            out2 = tmp / "schedule"
            run(*base, "--out", out2, "--null", "schedule", "--stationary",
                "--alpha", "0.1", "--replicates", "19", "--seed", "17", "--execute")
            check((out2 / "schedule_null.csv").is_file(), "Missing schedule result")
            check(json.loads((out2 / "manifest.json").read_text())["complete"], "Incomplete schedule manifest")
    check("tensorflow" not in sys.modules and "osl_dynamics" not in sys.modules,
          "Unexpected HMM imports")
    print(json.dumps({"status": "PASS", "version": importlib.metadata.version("brainpaths"),
                      "installed_package": str(installed), "python": sys.version.split()[0],
                      "numpy": np.__version__, "schedule": a.schedule,
                      "core_only_dependency_check": a.expect_core_only}, indent=2))


if __name__ == "__main__":
    main()
