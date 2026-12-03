import numpy as np
import pandas as pd
import pytest
from brainpaths.states import encode, trial_metrics, summarise, aggregate, FIELDS, threshold_samples
from brainpaths.states.transitions import transition_rows


def values(f, state):
    return dict(zip(FIELDS,f[state]))


def test_constant_window():
    f,tr=trial_metrics([1,1,1,1],3,1)
    a=values(f,1)
    assert a['samples']==a['visits']*4==4
    assert a['left_censored']==a['right_censored']==1
    assert a['complete_visits']==a['entries']==a['exits']==0
    assert a['exit_risk_samples']==3
    assert not tr.any()
    v,_=summarise(f,tr,1,4,1)
    assert v[1]['mean_clipped_ms']==16
    assert np.isnan(v[1]['mean_complete_ms'])
    assert np.isnan(v[1]['incoming_probability_pp'])


def test_revisit_and_censoring():
    f,tr=trial_metrics([1,1,2,2,2,1,1],3,1)
    a,b=values(f,1),values(f,2)
    assert (a['visits'],a['revisits'],a['gaps'],a['gap_samples'])==(2,1,1,3)
    assert (a['entries'],a['exits'],a['complete_visits'])==(1,1,0)
    assert b['complete_visits']==1 and b['complete_samples']==3
    assert tr[1,2]==tr[2,1]==1 and tr.sum()==2


def test_short_intervening_episode_no_bridge():
    f,tr=trial_metrics([0,0,1,2,2],3,2)
    assert tr.sum()==0
    assert values(f,1)['samples']==1 and values(f,1)['sustained_samples']==0
    assert values(f,0)['exits']==1 and values(f,2)['entries']==1
    assert values(f,0)['exit_risk_samples']==2


def test_opportunities_zero_vs_undefined():
    tr=np.array([[0,5,0],[0,0,5],[0,0,0]])
    rows={(r['source'],r['destination']):r for r in transition_rows(tr,5)}
    assert rows[1,3]['probability_pp']==0
    assert np.isnan(rows[3,1]['probability_pp'])
    assert rows[1,3]['source_specificity_pp']==-100
    assert np.isnan(rows[1,2]['source_specificity_pp'])


def test_separate_trials_and_excluded_sentinel():
    t=pd.DataFrame({'study_code':[1,1,1], 'group':['HC']*3})
    x=np.array([[0,0],[1,1],[-1,-1]])
    v,tr=aggregate({'name':'test','k':2},t,x,'viterbi','post',np.array([True,True,False]),1,1)
    assert all(r['count']==0 for r in tr)
    q=[r for r in v if r['threshold_ms']==0]
    assert all(r['prevalence_pp']==50 and r['n_trials']==2 for r in q)


@pytest.mark.parametrize('bad', [[],[0.0,1.0],[-1,0],[0,2],[[0,1]],[True,False]])
def test_invalid_labels(bad):
    with pytest.raises(ValueError): encode(bad,2)


def test_boundary_rejected():
    with pytest.raises(ValueError): trial_metrics([0,0,1],2,1,boundary_after=[False,True])
    t=pd.DataFrame({'study_code':[1], 'group':['HC']})
    with pytest.raises(ValueError): aggregate({'name':'x','k':2},t,[[0,1]],'v','post',[True],1,1,boundary_after=[[True]])


def test_sampling_rate_and_threshold():
    assert [threshold_samples(x) for x in (0,16,28)]==[1,4,7]
    assert threshold_samples(17,250)==5
    f,tr=trial_metrics([0,0,1,1],2,1)
    v,_=summarise(f,tr,1,4,1,sampling_hz=500)
    assert v[0]['mean_clipped_ms']==4 and v[0]['visits_per_second']==125


def test_permutation_invariance():
    x=np.array([0,0,2,2,1,1,0,0]); p=np.array([2,0,1])
    f,tr=trial_metrics(x,3,2); g,u=trial_metrics(p[x],3,2)
    np.testing.assert_array_equal(f,g[p]); np.testing.assert_array_equal(tr,u[np.ix_(p,p)])


def test_pool_counts_not_trial_average():
    t=pd.DataFrame({'study_code':[1,1], 'group':['MS','MS']})
    x=np.array([[0,1,1,1,1],[0,2,0,2,0]])
    _,tr=aggregate({'name':'test','k':3},t,x,'viterbi','post',[True,True],1,1)
    r=next(r for r in tr if r['threshold_ms']==0 and r['source']==1 and r['destination']==2)
    assert r['source_departures']==3 and r['count']==1
    assert r['probability_pp']==pytest.approx(100/3)
