"""Synthetic operating-characteristic study of the portable schedule null.
Episode schedules are fixed and state independent. No HMM is fitted.
"""
from math import sqrt
import numpy as np
from ..data.trials import TrialDataset, require
from .general import blocks
from .schedule import schedule_test

SCENARIOS = ('stationary', 'time_varying', 'return_memory')
METHODS = ('stationary', 'time500')
ENDPOINTS = ('reject_L3','reject_L4','reject_either_bonferroni','reject_return_L3')


def simulate(scenario, seed, *, subjects=12, trials=20):
    """K=3; 100 Hz; 20 episodes of 50 ms each, onset at zero.
    Stationary: uniform among distinct destinations.
    Time varying: clockwise .9 in first 500 ms, .1 thereafter.
    Return memory: .85 chance of returning to the penultimate state.
    First transition in the memory scenario is uniform.
    """
    require(scenario in SCENARIOS, 'Unknown simulation scenario')
    require(2 <= subjects <= 100 and 2 <= trials <= 200, 'Invalid subject/trial count')
    rng=np.random.default_rng(seed)
    n=subjects*trials
    s=np.empty((n,20),dtype=np.int16)
    s[:,0]=rng.integers(0,3,n)
    for i in range(1,20):
        u=rng.random(n)
        cw=(s[:,i-1]+1)%3;ccw=(s[:,i-1]+2)%3
        if scenario=='return_memory' and i>=2:
            prev=s[:,i-2];other=3-s[:,i-1]-prev
            s[:,i]=np.where(u<.85,prev,other)
        else:
            p=(.9 if i*50<500 else .1) if scenario=='time_varying' else .5
            s[:,i]=np.where(u<p,cw,ccw)
    x=np.repeat(s,5,axis=1)
    return TrialDataset(dict(schema_version=np.array(1),sampling_hz=np.array(100.),n_states=np.array(3),decoder=np.array('synthetic'),
        subject_id=np.repeat([f's{i:03d}' for i in range(subjects)],trials),trial_id=np.tile(np.arange(trials).astype(str),subjects),
        time_ms=np.arange(100)*10.,states=x,sample_valid=np.ones_like(x,dtype=bool),boundary_after=np.zeros((n,99),dtype=bool)))


def wilson(hits,n,z=1.959963984540054):
    require(0<=hits<=n and n>0,'Invalid binomial counts')
    p=hits/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (0. if hits==0 else max(0.,mid-half),1. if hits==n else min(1.,mid+half))


def endpoint(rows, diagnostics, level=.05):
    """Global-null rejection per length; Bonferroni across the two lengths.
    Any undefined observed test makes the dataset-length incomplete.
    """
    out={};mins=[]
    for L in (3,4):
        r=[v for v in rows if v['length']==L];p=[v['p_maxT_enrichment'] for v in r]
        ok=bool(r) and all(v is not None and np.isfinite(v) for v in p)
        m=min(p) if ok else None;mins.append(m)
        out[f'min_p_L{L}']=m;out[f'reject_L{L}']=int(m<=level) if ok else None
        out[f'undefined_L{L}']=sum(v is None or not np.isfinite(v) for v in p)
        out[f'degenerate_null_L{L}']=diagnostics['degenerate_null_statistics'][str(L)]
    out['reject_either_bonferroni']=int(min(mins)<=level/2) if all(v is not None for v in mins) else None
    r=[v for v in rows if v['length']==3 and v['motif'].split('→')[0]==v['motif'].split('→')[-1]]
    p=[v['p_maxT_enrichment'] for v in r]
    out['reject_return_L3']=int(min(p)<=level) if p and all(v is not None and np.isfinite(v) for v in p) else None
    return out


def run_study(*, datasets, replicates, seed, subjects, trials, progress=None):
    require(1<=datasets<=10000,'Datasets must be 1..10000 per scenario')
    require(79<=replicates<=10000,'Use >=79 bootstrap replicates to resolve the 0.025 endpoint')
    require(0<=seed<=2**32-1,'Seed out of range')
    seeds=np.random.SeedSequence(seed).spawn(len(SCENARIOS))
    out=[]
    for si,scenario in enumerate(SCENARIOS):
        for i,ss in enumerate(seeds[si].spawn(datasets)):
            ds,bs=ss.spawn(2)
            data_seed=int(ds.generate_state(1)[0]);boot_seed=int(bs.generate_state(1)[0])%(2**32-10007*(replicates-1))
            d=simulate(scenario,data_seed,subjects=subjects,trials=trials)
            ep=blocks(d,20)
            require(len(ep['block_states'])==d.n_trials*20,'Generator/extractor schedule mismatch')
            for method in METHODS:
                rows,_,diag=schedule_test(ep,fs=d.fs,post_end_ms=990.,bin_ms=None if method=='stationary' else 500.,alpha=.5,replicates=replicates,seed=boot_seed)
                out.append(dict(scenario=scenario,dataset=i,method=method,data_seed=data_seed,bootstrap_seed=boot_seed,**endpoint(rows,diag)))
            if progress:progress(scenario,i+1,datasets)
    return out


def summarise(rows):
    result=[]
    for scenario in SCENARIOS:
        for method in METHODS:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==method]
            for key in ENDPOINTS:
                values=[r[key] for r in rr if r[key] is not None];n=len(values);hits=sum(values)
                lo,hi=wilson(hits,n) if n else (None,None)
                result.append(dict(scenario=scenario,method=method,endpoint=key,n_datasets=len(rr),n_valid=n,n_undefined=len(rr)-n,rejections=hits,rate=hits/n if n else None,ci_low=lo,ci_high=hi))
    return result
