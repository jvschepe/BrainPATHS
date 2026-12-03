"""Direct stress tests of the portable schedule null, without HMM fitting."""
import numpy as np
from ..data.trials import TrialDataset, require
from .general import blocks
from .schedule import schedule_test
from .calibration import endpoint, wilson, ENDPOINTS

CONFOUNDS = ('abrupt_return', 'smooth_return')
POWER = (0.50, 0.51, 0.52, 0.53, 0.55, 0.60, 0.65, 0.70, 0.85)
BINS = {'stationary': None, 'time50': 50., 'time100': 100., 'time200': 200., 'time250': 250., 'time500': 500.}
ENDPOINTS = (*ENDPOINTS, 'reject_return_L3_bonferroni')
EDGES = np.array([[0,1],[1,2],[0,2]])


def cases(panel):
    require(panel in ('confounds','power','all'), 'Unknown panel')
    a = [dict(scenario=s, return_probability=None, methods=list(BINS)) for s in CONFOUNDS]
    b = [dict(scenario=f'return_p{p:.2f}', return_probability=p, methods=['stationary','time100','time200']) for p in POWER]
    return a if panel=='confounds' else b if panel=='power' else a+b


def transition_matrix(scenario, onset_ms):
    """Rows: current state; columns: destination. No prior state input."""
    require(scenario in CONFOUNDS and 0<=onset_ms<1000, 'Invalid confound/time')
    if scenario=='abrupt_return':
        w=np.ones(3);w[int(onset_ms//250)%3]=9.
    else:
        w=np.exp(2*np.cos(2*np.pi*onset_ms/1000-2*np.pi*np.arange(3)/3))
    p=np.zeros((3,3));p[EDGES[:,0],EDGES[:,1]]=w;p[EDGES[:,1],EDGES[:,0]]=w
    return p/p.sum(axis=1,keepdims=True)


def simulate(case, seed, *, subjects=12, trials=20):
    require(2<=subjects<=100 and 2<=trials<=200,'Invalid subject/trial count')
    scenario=case['scenario'];q=case['return_probability']
    require((scenario in CONFOUNDS and q is None) or (q in POWER and scenario==f'return_p{q:.2f}'),'Invalid scenario')
    rng=np.random.default_rng(seed);n=subjects*trials
    s=np.empty((n,20),dtype=np.int16);s[:,0]=rng.integers(0,3,n)
    for i in range(1,20):
        u=rng.random(n);cur=s[:,i-1];cw=(cur+1)%3;ccw=(cur+2)%3
        if scenario in CONFOUNDS:
            p=transition_matrix(scenario,i*50);s[:,i]=np.where(u<p[cur,cw],cw,ccw)
        elif i==1:s[:,i]=np.where(u<.5,cw,ccw)
        else:
            prev=s[:,i-2];s[:,i]=np.where(u<q,prev,3-cur-prev)
    x=np.repeat(s,5,axis=1)
    return TrialDataset(dict(schema_version=np.array(1),sampling_hz=np.array(100.),n_states=np.array(3),decoder=np.array('synthetic'),
        subject_id=np.repeat([f's{i:03d}' for i in range(subjects)],trials),trial_id=np.tile(np.arange(trials).astype(str),subjects),
        time_ms=np.arange(100)*10.,states=x,sample_valid=np.ones_like(x,dtype=bool),boundary_after=np.zeros((n,99),dtype=bool)))


def seeds(case,index,seed,replicates):
    si=[c['scenario'] for c in cases('all')].index(case['scenario'])
    ds,bs=np.random.SeedSequence([seed,si,index]).spawn(2)
    return int(ds.generate_state(1,dtype=np.uint64)[0]),int(bs.generate_state(1)[0])%(2**32-10007*(replicates-1))


def endpoints(rows,diag):
    out=endpoint(rows,diag)
    p=[v['p_maxT_enrichment'] for v in rows if v['length']==3 and v['motif'].split('→')[0]==v['motif'].split('→')[-1]]
    out['min_p_return_L3']=min(p) if p and all(v is not None and np.isfinite(v) for v in p) else None
    out['reject_return_L3_bonferroni']=int(out['min_p_return_L3']<=.025) if out['min_p_return_L3'] is not None and out['reject_either_bonferroni'] is not None else None
    return out


def run_dataset(case,index,*,seed,replicates,subjects,trials,alpha=.5):
    ds,bs=seeds(case,index,seed,replicates)
    d=simulate(case,ds,subjects=subjects,trials=trials);ep=blocks(d,20)
    require(np.all(np.diff(ep['block_ptr'])==20) and len(ep['block_trial'])==d.n_trials,'Generator/extractor schedule mismatch')
    s=d.arrays['states'][:,::5];result=[]
    for method in case['methods']:
        rows,_,diag=schedule_test(ep,fs=d.fs,post_end_ms=990.,bin_ms=BINS[method],alpha=alpha,replicates=replicates,seed=bs)
        result.append(dict(scenario=case['scenario'],return_probability=case['return_probability'],dataset=index,method=method,
            bin_ms=BINS[method],data_seed=ds,bootstrap_seed=bs,empirical_return_fraction=float((s[:,2:]==s[:,:-2]).mean()),**endpoints(rows,diag)))
    return result


def summarise(rows, selected_cases, datasets):
    result=[];paired=[]
    for case in selected_cases:
        scenario=case['scenario'];ref={r['dataset']:r for r in rows if r['scenario']==scenario and r['method']=='stationary'}
        require(set(ref)==set(range(datasets)),'Incomplete stationary results')
        for method in case['methods']:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==method]
            require(len(rr)==datasets and {r['dataset'] for r in rr}==set(ref),'Incomplete or duplicate method results')
            require(all(r['data_seed']==ref[r['dataset']]['data_seed'] and r['bootstrap_seed']==ref[r['dataset']]['bootstrap_seed'] for r in rr),'Unpaired seeds')
            for key in ENDPOINTS:
                values=[r[key] for r in rr if r[key] is not None];n=len(values);hits=sum(values)
                lo,hi=wilson(hits,n) if n else (None,None)
                result.append(dict(scenario=scenario,return_probability=case['return_probability'],method=method,bin_ms=BINS[method],endpoint=key,n_datasets=datasets,n_valid=n,n_undefined=datasets-n,rejections=hits,rate=hits/n if n else None,ci_low=lo,ci_high=hi))
                if method=='stationary':continue
                pairs=[(ref[r['dataset']][key],r[key]) for r in rr if ref[r['dataset']][key] is not None and r[key] is not None]
                counts=[pairs.count((i,j)) for i,j in ((0,0),(1,0),(0,1),(1,1))]
                paired.append(dict(scenario=scenario,method=method,endpoint=key,n_paired=len(pairs),neither=counts[0],stationary_only=counts[1],time_aware_only=counts[2],both=counts[3],rate_difference=(counts[2]-counts[1])/len(pairs) if pairs else None))
    return result,paired
