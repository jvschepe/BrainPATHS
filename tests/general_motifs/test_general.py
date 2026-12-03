import json
from pathlib import Path
import subprocess
import sys
import importlib.util
import numpy as np
import pytest
from brainpaths.data import TrialDataset, load_trials, save_trials
from brainpaths.data.brumeg import from_script50
from brainpaths.motifs.general import blocks, observed
from brainpaths.motifs.blocks import onset_conditioned_blocks
from brainpaths.motifs.schedule import schedule_test

ROOT=Path(__file__).resolve().parents[2]


def fixture(fs=100):
    # Starts before event; one ongoing pre-event run, then four post runs.
    x=np.tile(np.repeat([0,1,2,1,0],[4,2,3,2,3]),(4,1)).astype(np.int16)
    return dict(schema_version=np.array(1),sampling_hz=np.array(float(fs)),n_states=np.array(3),decoder=np.array('test'),
                subject_id=np.array(['a','a','b','b']),trial_id=np.array(['1','2','1','2']),time_ms=(np.arange(14)-3)*1000/fs,
                states=x,sample_valid=np.ones_like(x,dtype=bool),boundary_after=np.zeros((4,13),bool))


def test_roundtrip(tmp_path):
    a=fixture();d=TrialDataset(a);p=tmp_path/'states.npz';save_trials(p,d);r=load_trials(p)
    assert all(np.array_equal(v,r.arrays[k]) for k,v in a.items())
    with pytest.raises(FileExistsError):save_trials(p,d)
    assert not r.arrays['states'].flags.writeable


@pytest.mark.parametrize('bad', ['version','grid','duplicate','float','invalid_state','invalid_mask','state_out_of_range','posterior','rt','unknown'])
def test_reject_bad(bad):
    a=fixture()
    if bad=='version':a['schema_version']=np.array(2)
    if bad=='grid':a['time_ms'][3]=.1
    if bad=='duplicate':a['trial_id'][1]='1'
    if bad=='float':a['states']=a['states'].astype(float)
    if bad=='invalid_state':a['sample_valid'][0,0]=False
    if bad=='invalid_mask':a['boundary_after']=a['boundary_after'].astype(int)
    if bad=='state_out_of_range':a['states'][0,0]=3
    if bad=='posterior':a['posterior']=np.ones((4,14,3))
    if bad=='rt':a['rt_s']=np.array([.5,.6,-1,.7])
    if bad=='unknown':a['other']=np.array(1)
    with pytest.raises(ValueError):TrialDataset(a)


def test_onset_duration_and_boundaries():
    a=fixture();a['boundary_after'][1,8]=True;a['sample_valid'][2,7]=False;a['states'][2,7]=-1
    d=TrialDataset(a);ep=blocks(d,20)
    assert ep['qc']['invalid_post_samples']==1
    assert ep['qc']['inference_boundaries']==1
    # Uninterrupted trials preserve 1->2->1->0; never connect through a reset or gap.
    counts={r['motif']:r['count'] for r in observed(ep)}
    assert counts['1→2→1→0']==2
    assert all(m.split('→')[0]!='0' for m in counts)
    assert not observed(blocks(d,40))


def test_historical_block_parity():
    rng=np.random.default_rng(42);n=12;t=np.arange(-500,704,4);x=rng.integers(0,4,(n,len(t)),dtype=np.int16)
    for i in range(n):x[i]=np.repeat(rng.integers(0,4,43),7)[:301]
    v=np.ones_like(x,bool);b=np.zeros((n,300),bool);b[:,180]=True;v[0,10]=False;x[0,10]=-1
    a=dict(schema_version=np.array(1),sampling_hz=np.array(250.),n_states=np.array(4),decoder=np.array('test'),subject_id=np.repeat(['a','b','c'],4),trial_id=np.tile(np.arange(4).astype(str),3),time_ms=t,states=x,sample_valid=v,boundary_after=b)
    for ms in (16,28):
        g=blocks(TrialDataset(a),ms);h=onset_conditioned_blocks(x,v,b,t,a['subject_id'],4,ms//4)
        for f in ('block_states','block_times','block_ptr','block_trial','block_subject','trial_subject'):assert np.array_equal(g[f],h[f]),f


def test_posterior_and_subset():
    a=fixture();a['posterior']=np.eye(3)[a['states']];a['rt_s']=np.array([.5,np.nan,.8,.9]);a['group']=np.array(['A','A','B','B']);a['baseline_usable']=np.ones(4,bool)
    d=TrialDataset(a).subset(np.array([False,False,True,True]));assert d.n_trials==2;assert d.arrays['posterior'].shape==(2,14,3)


def test_brumeg_adapter(tmp_path):
    n=2; x=np.zeros((n,301),np.int16);v=np.ones_like(x,bool);v[0,0]=False
    p=tmp_path/'legacy.npz';m=tmp_path/'metadata.csv'
    np.savez(p,viterbi=x,argmax=x,time_ms=np.arange(-500,704,4),sample_valid=v,boundary_after=np.zeros((n,300),bool),hmm_subject=[1,2],original_trial=[1,1],study_code=[21,22],baseline_usable=[False,True])
    m.write_text('subject,trial,study_code,reaction_time_s\n1,1,21,0.8\n2,1,22,\n');d=from_script50(p,m,k=3,decoder='viterbi');assert d.k==3 and d.arrays['states'][0,0]==-1 and np.isnan(d.arrays['rt_s'][1])
    m.write_text('subject,trial,study_code,reaction_time_s\n2,1,22,0.8\n1,1,21,\n')
    with pytest.raises(ValueError,match='Metadata mismatch'):from_script50(p,m,k=3,decoder='viterbi')


def test_schedule_repeatability_and_mass():
    pytest.importorskip('numba');d=TrialDataset(fixture());ep=blocks(d,20)
    for bins in (None,40):
        kw=dict(fs=100,post_end_ms=100,bin_ms=bins,alpha=.5,replicates=19,seed=17)
        a,ar,diag=schedule_test(ep,**kw);b,br,_=schedule_test(ep,**kw)
        assert a==b
        assert all(np.array_equal(v,br[k]) for k,v in ar.items())
        for L in (3,4):
            rows=[r for r in a if r['length']==L];assert np.isclose(sum(r['observed'] for r in rows),sum(r['expected'] for r in rows));assert len(rows)==3*2**(L-1)
        assert all(r['p_maxT_enrichment'] is None or r['p_maxT_enrichment']>=r['p_enrichment'] for r in a)


def test_no_loto_and_no_opportunities():
    pytest.importorskip('numba');d=TrialDataset(fixture()).subset(np.array([True,False,True,False]));kw=dict(fs=100,post_end_ms=100,bin_ms=40,alpha=.5,replicates=19,seed=17)
    with pytest.raises(ValueError,match='LOTO'):schedule_test(blocks(d,20),**kw)
    with pytest.raises(ValueError,match='opportunities'):schedule_test(blocks(d,100),**kw)


def test_cli_plan_and_complete(tmp_path):
    d=TrialDataset(fixture());p=tmp_path/'in.npz';save_trials(p,d);out=tmp_path/'out';cmd=[sys.executable,str(ROOT/'motif_analysis/run_general.py'),'analyse','--input',str(p),'--minimum-ms','20','--out',str(out)]
    subprocess.run(cmd,check=True);assert not out.exists()
    subprocess.run(cmd+['--execute'],check=True);m=json.loads((out/'manifest.json').read_text());assert m['complete'] and m['selected']['n_trials']==4
    assert subprocess.run(cmd+['--execute']).returncode!=0
    assert subprocess.run(cmd[:-1]+[str(ROOT/'do_not_write'),'--execute']).returncode!=0


def test_noninteger_grid():
    d=TrialDataset(fixture(128.));ep=blocks(d,15.625)
    assert {r['motif']:r['count'] for r in observed(ep)}['1→2→1→0']==4
    # Slightly higher than two samples: short episodes now break all L3/L4 motifs.
    assert not observed(blocks(d,15.626))


def test_invalid_block_indices():
    from brainpaths.motifs.schedule import validate_schedule
    ep=blocks(TrialDataset(fixture()),20);ep['block_trial'][0]=-1
    with pytest.raises(ValueError,match='index'):
        validate_schedule(ep,fs=100,post_end_ms=100,bin_ms=40,alpha=.5,replicates=19,seed=17)
