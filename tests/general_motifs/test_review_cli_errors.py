"""Regression tests for input-error handling and optional-dependency checks (independent review)."""
import importlib.util
import numpy as np
import pytest

from brainpaths.data import TrialDataset, load_trials, save_trials
from brainpaths.motifs import general_cli


def fixture():
    x = np.tile(np.repeat([0, 1, 2, 1, 0], [4, 2, 3, 2, 3]), (4, 1)).astype(np.int16)
    return TrialDataset(dict(schema_version=np.array(1), sampling_hz=np.array(100.), n_states=np.array(3),
                             decoder=np.array('test'), subject_id=np.array(['a', 'a', 'b', 'b']),
                             trial_id=np.array(['1', '2', '1', '2']), time_ms=(np.arange(14) - 3) * 10.,
                             states=x, sample_valid=np.ones_like(x, dtype=bool),
                             boundary_after=np.zeros((4, 13), bool)))


@pytest.mark.parametrize('kind', ['npy', 'truncated', 'empty'])
def test_malformed_inputs_raise_value_error(tmp_path, kind):
    good = tmp_path / 'good.npz'
    save_trials(good, fixture())
    bad = tmp_path / f'bad_{kind}.npz'
    if kind == 'npy':
        with bad.open('wb') as f:
            np.save(f, np.arange(3))
    elif kind == 'truncated':
        data = good.read_bytes()
        bad.write_bytes(data[:len(data) // 2])
    else:
        bad.write_bytes(b'')
    with pytest.raises(ValueError):
        load_trials(bad)


def test_cli_reports_malformed_input_as_usage_error(tmp_path, capsys):
    bad = tmp_path / 'array.npz'
    with bad.open('wb') as f:
        np.save(f, np.arange(3))
    with pytest.raises(SystemExit) as e:
        general_cli.main(['validate', '--input', str(bad)])
    assert e.value.code == 2
    assert 'single array' in capsys.readouterr().err


def test_schedule_without_numba_fails_before_writing(tmp_path, monkeypatch):
    p = tmp_path / 'in.npz'
    save_trials(p, fixture())
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *a, **k: None if name == 'numba' else real(name, *a, **k))
    out = tmp_path / 'out'
    with pytest.raises(SystemExit) as e:
        general_cli.main(['analyse', '--input', str(p), '--minimum-ms', '20', '--out', str(out), '--null', 'schedule',
                          '--stationary', '--alpha', '0.5', '--replicates', '19', '--seed', '1', '--execute'])
    assert e.value.code == 2
    assert not out.exists()
