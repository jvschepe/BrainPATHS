import numpy as np
import pytest
from brainpaths.motifs.predictive import Predictor,opportunities,split_trials,second_probabilities
from brainpaths.motifs.general import blocks
from brainpaths.motifs.stress import cases,simulate


def model(scenario='return_p0.85',trials=20):
    d=simulate(next(c for c in cases('all') if c['scenario']==scenario),12345,subjects=6,trials=trials)
    return Predictor(blocks(d,20),fs=d.fs,end=990.,bandwidths=(None,40.),pools=(0.,10.),shrinkages=(None,5.,20.))


def test_opportunities():
    m=model();assert len(m.obs)==6*20*18
    assert np.all(m.obs[:,3]!=m.obs[:,4]) and np.all(m.obs[:,4]!=m.obs[:,5])


def test_boundary_exclusion():
    from brainpaths.data.trials import TrialDataset
    d=simulate(cases('confounds')[0],42,subjects=2,trials=6);a=dict(d.arrays);b=a['boundary_after'].copy();b[:,49]=True;a['boundary_after']=b
    _,o=opportunities(blocks(TrialDataset(a),20),100.,990.)
    assert len(o)==2*6*16


def test_split_no_trial_leakage():
    m=model();l=split_trials(m.ep['trial_subject'],m.eligible,5,12);assert (l>=0).all()
    assert np.array_equal(l,split_trials(m.ep['trial_subject'],m.eligible,5,12))
    for s in range(m.S):assert np.bincount(l[m.ep['trial_subject']==s]).tolist()==[4]*5
    with pytest.raises(ValueError):m.evaluate(l==0,l==0)


def test_no_memory_limit():
    m=model();l=split_trials(m.ep['trial_subject'],m.eligible,5,12);a,b,n=m.evaluate(l!=0,l==0)
    np.testing.assert_array_equal(a,b[:,0]);assert n.sum()==6*4*18
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_nested_strong_positive_control():
    m=model();rows,r=m.nested(outer=3,inner=2,seed=12)
    assert r['n_opportunities']==len(m.obs) and r['memory_gain']>.08
    assert len(rows)==3 and all(r['selected_memory_shrinkage']!='no_memory' for r in rows)
    assert (rows,r)==m.nested(outer=3,inner=2,seed=12)


def test_group_singleton_rejected():
    m=model()
    with pytest.raises(ValueError,match='two participants'):Predictor(m.ep,fs=100.,end=990.,groups=np.arange(m.S))


def test_second_row_normalisation():
    c=np.array([[0.,2.,3.],[0.,0.,0.]]) ; p=np.array([[0.,.9,.1],[0.,.2,.8]])
    np.testing.assert_allclose(second_probabilities(c,p,5.).sum(1),1.)
    np.testing.assert_allclose(second_probabilities(c,p,5.)[1],p[1])
