"""Check that experimental warnings travel with portable inference outputs."""
import csv
import json
import numpy as np
import pytest
from brainpaths.data import TrialDataset, save_trials
from brainpaths.motifs import general_cli
from brainpaths.motifs.general import blocks
from brainpaths.motifs.schedule import schedule_test


def fixture():
    x=np.tile(np.repeat([0,1,2,1,0],[4,2,3,2,3]),(4,1)).astype(np.int16)
    return TrialDataset(dict(schema_version=np.array(1),sampling_hz=np.array(100.),n_states=np.array(3),decoder=np.array('test'),subject_id=np.array(['a','a','b','b']),trial_id=np.array(['1','2','1','2']),time_ms=(np.arange(14)-3)*10.,states=x,sample_valid=np.ones_like(x,bool),boundary_after=np.zeros((4,13),bool)))


def command(tmp_path):
    d=fixture();p=tmp_path/'in.npz';save_trials(p,d);out=tmp_path/'out'
    args=['analyse','--input',str(p),'--out',str(out),'--minimum-ms','20']
    return d,out,args


def test_descriptive_has_no_inference_caveat(tmp_path,capsys):
    _,out,args=command(tmp_path)
    general_cli.main(args+['--execute'])
    m=json.loads((out/'manifest.json').read_text())
    assert 'calibration_caveat' not in m and 'transition_support' not in m
    assert 'Experimental inference' not in capsys.readouterr().err
    assert m['onset_qc']['blocks_with_unobserved_first_onset']==0


@pytest.mark.parametrize('execute',[False,True])
def test_schedule_caveat_and_numerical_parity(tmp_path,capsys,execute):
    pytest.importorskip('numba');d,out,args=command(tmp_path)
    args+=['--null','schedule','--bin-ms','40','--alpha','.5','--replicates','19','--seed','17']
    general_cli.main(args+(['--execute'] if execute else []))
    io=capsys.readouterr();assert 'Experimental inference' in io.err and 'unadjusted' in io.err
    if not execute:
        assert not out.exists()
        m=json.loads(io.out.split('\nPLAN only;')[0]);assert m['inference_status']=='experimental'
        return
    m=json.loads((out/'manifest.json').read_text());assert m['complete'] and m['inference_status']=='experimental'
    assert 'false-positive' in m['calibration_caveat']
    assert 0<=m['transition_support']['loto_effective_prior_weight']<=1
    assert m['transition_support']['n_transitions']>0
    rows,arrays,_=schedule_test(blocks(d,20),fs=100.,post_end_ms=100.,bin_ms=40.,alpha=.5,replicates=19,seed=17)
    with (out/'schedule_null.csv').open() as f: got=list(csv.DictReader(f))
    assert len(got)==len(rows)
    for r,e in zip(got,rows):
        assert r['inference_status']=='experimental' and r['calibration_caveat']==m['calibration_caveat']
        assert r['multiplicity_caveat']==m['multiplicity_caveat']
        assert {k:r[k] for k in e}=={k:str(v) if v is not None else '' for k,v in e.items()}
    with np.load(out/'schedule_statistics.npz',allow_pickle=False) as z:
        assert all(np.array_equal(z[k],v) for k,v in arrays.items())
