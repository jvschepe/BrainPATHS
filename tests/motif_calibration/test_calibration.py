import numpy as np
import pytest
from brainpaths.motifs.calibration import simulate, run_study, summarise, wilson, endpoint
from brainpaths.motifs.general import blocks

@pytest.mark.parametrize('scenario',['stationary','time_varying','return_memory'])
def test_schedule(scenario):
    d=simulate(scenario,17,subjects=4,trials=20);e=blocks(d,20)
    assert np.all(np.diff(e['block_ptr'])==20)
    assert np.array_equal(e['block_times'][:20],np.arange(20)*5)
    assert np.array_equal(d.arrays['states'],simulate(scenario,17,subjects=4,trials=20).arrays['states'])
    s=d.arrays['states'][:,::5]
    assert np.all(s[:,1:]!=s[:,:-1])
    cw=(s[:,1:]-s[:,:-1])%3==1
    if scenario=='stationary':assert .43<cw.mean()<.57
    if scenario=='time_varying':assert cw[:,:9].mean()>.8 and cw[:,9:].mean()<.2
    if scenario=='return_memory':assert .8<(s[:,2:]==s[:,:-2]).mean()<.9

def test_wilson():
    assert wilson(0,100)[0]==0
    assert wilson(100,100)[1]==1
    lo,hi=wilson(5,100);assert lo<.05<hi
    with pytest.raises(ValueError):wilson(0,0)

def test_undefined_endpoint():
    rows=[dict(length=3,motif='0→1→0',p_maxT_enrichment=None),dict(length=4,motif='0→1→2→0',p_maxT_enrichment=.01)]
    r=endpoint(rows,dict(degenerate_null_statistics={'3':0,'4':0}))
    assert r['reject_L3'] is None and r['reject_either_bonferroni'] is None and r['reject_L4']==1

def test_end_to_end():
    kw=dict(datasets=1,replicates=79,seed=38,subjects=4,trials=8)
    a=run_study(**kw);b=run_study(**kw)
    assert a==b and len(a)==6
    assert all(a[i]['data_seed']==a[i+1]['data_seed'] for i in range(0,6,2))
    assert len({a[i]['data_seed'] for i in range(0,6,2)})==3
    r=summarise(a);assert len(r)==24 and all(x['n_valid']+x['n_undefined']==1 for x in r)
