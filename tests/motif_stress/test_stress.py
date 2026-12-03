import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from brainpaths.motifs.stress import cases,transition_matrix,simulate,seeds,run_dataset,summarise,endpoints
from brainpaths.motifs.general import blocks
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('scenario',['abrupt_return','smooth_return'])
def test_first_order_matrix(scenario):
    for t in range(50,1000,50):
        p=transition_matrix(scenario,t)
        assert np.allclose(p.sum(1),1) and np.all(p.diagonal()==0)
        assert np.all(p[~np.eye(3,dtype=bool)]>0)
    assert not np.allclose(transition_matrix(scenario,50),transition_matrix(scenario,350))
    if scenario=='abrupt_return':
        assert np.allclose(transition_matrix(scenario,50),transition_matrix(scenario,200))
        assert np.isclose(transition_matrix(scenario,50)[0,1],.9)
        assert np.isclose(transition_matrix(scenario,300)[1,2],.9)

@pytest.mark.parametrize('case',cases('all'),ids=lambda c:c['scenario'])
def test_generator(case):
    d=simulate(case,37,subjects=20,trials=40);s=d.arrays['states'][:,::5];e=blocks(d,20)
    assert np.array_equal(d.arrays['states'],simulate(case,37,subjects=20,trials=40).arrays['states'])
    assert np.all(np.diff(e['block_ptr'])==20) and np.all(s[:,1:]!=s[:,:-1])
    if case['return_probability'] is not None:
        assert abs((s[:,2:]==s[:,:-2]).mean()-case['return_probability'])<.025
    else:
        for i in (3,8,13,18):
            p=transition_matrix(case['scenario'],i*50)
            for cur in range(3):
                for prev in set(range(3))-{cur}:
                    keep=(s[:,i-1]==cur)&(s[:,i-2]==prev)
                    if keep.sum()>=100:assert abs((s[keep,i]==(cur+1)%3).mean()-p[cur,(cur+1)%3])<.17

def test_seed_stability():
    c=cases('power')[0]
    assert seeds(c,0,42,79)==seeds(cases('all')[2],0,42,79)
    assert seeds(c,0,42,79)!=seeds(c,1,42,79)
    assert seeds(c,0,42,79)!=seeds(cases('power')[1],0,42,79)

def test_endpoints_global_threshold():
    r=[dict(length=3,motif='0→1→0',p_maxT_enrichment=.04),dict(length=4,motif='0→1→2→0',p_maxT_enrichment=.01)]
    x=endpoints(r,dict(degenerate_null_statistics={'3':0,'4':0}))
    assert x['reject_return_L3']==1 and x['reject_return_L3_bonferroni']==0 and x['reject_either_bonferroni']==1
    r[1]['p_maxT_enrichment']=None
    assert endpoints(r,dict(degenerate_null_statistics={'3':0,'4':0}))['reject_return_L3_bonferroni'] is None

def test_paired_results():
    c=cases('power')[0];kw=dict(seed=22,replicates=79,subjects=4,trials=8)
    a=run_dataset(c,0,**kw);assert a==run_dataset(c,0,**kw)
    summary,paired=summarise(a,[c],1)
    assert len(summary)==15 and len(paired)==10
    assert all(r['neither']+r['stationary_only']+r['time_aware_only']+r['both']==r['n_paired'] for r in paired)
    a[-1]['data_seed']+=1
    with pytest.raises(ValueError):summarise(a,[c],1)

def test_cli_resume(tmp_path):
    out=tmp_path/'study';cmd=[sys.executable,str(ROOT/'motif_analysis/simulations/run_portable_stress.py'),'--panel','confounds','--out',str(out),'--datasets','1','--replicates','79','--seed','44','--subjects','4','--trials','8']
    subprocess.run(cmd,check=True);assert not out.exists()
    subprocess.run(cmd+['--execute'],check=True)
    assert json.loads((out/'manifest.json').read_text())['complete']
    original=(out/'dataset_results.csv').read_bytes()
    subprocess.run(cmd+['--execute','--resume'],check=True)
    (out/'manifest.json').unlink();(out/'checkpoints'/'smooth_return_00000.json').unlink()
    subprocess.run(cmd+['--execute','--resume'],check=True)
    assert (out/'dataset_results.csv').read_bytes()==original
    (out/'summary.csv').write_text('corrupt')
    assert subprocess.run(cmd+['--execute','--resume']).returncode!=0
