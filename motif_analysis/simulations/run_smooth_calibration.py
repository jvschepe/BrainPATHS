#!/usr/bin/env python3
"""Calibrate the entire adaptive smooth estimator, repeating selection in each surrogate."""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from brainpaths.data.trials import require
from brainpaths.motifs.general import blocks
from brainpaths.motifs.general_cli import digest,write_csv
from brainpaths.motifs.stress import cases,seeds,simulate,endpoints,ENDPOINTS,transition_matrix,CONFOUNDS
from brainpaths.motifs.calibration import wilson
from brainpaths.motifs.smooth import SmoothModel,candidates,DEFAULT_BANDWIDTHS,DEFAULT_ALPHAS
from run_portable_stress import atomic_json,SOURCES

OUTPUTS=('dataset_results.csv','summary.csv','selection.csv')
DEFAULT_SCENARIOS=('abrupt_return','smooth_return','return_p0.50','return_p0.55','return_p0.85')

def bandwidth(x):return None if x=='stationary' else float(x)

def run_one(case,i,c):
    ds,bs=seeds(case,i,c['seed'],c['replicates']);d=simulate(case,ds,subjects=c['subjects'],trials=c['trials']);ep=blocks(d,20)
    require(np.all(np.diff(ep['block_ptr'])==20) and len(ep['block_trial'])==d.n_trials,'Unexpected simulation schedules')
    m=SmoothModel(ep,fs=d.fs,end=990.,bandwidths=c['bandwidths'],alphas=c['alphas'],replicates=c['replicates'],seed=bs)
    P=None
    if c['oracle']:
        if case['scenario'] in CONFOUNDS:P=np.stack([transition_matrix(case['scenario'],t) for t in m.grid])
        elif case['return_probability']==.5:P=np.repeat(((1-np.eye(3))/2)[None],len(m.grid),axis=0)
        if P is not None:P=np.repeat(P[None],m.S,axis=0)
    modes=['fitted','oracle'] if P is not None else ['fitted'];result=[]
    for mode in modes:
        rows,diag,_=m.bootstrap(replicates=c['replicates'],seed=bs,oracle=P if mode=='oracle' else None)
        v=dict(scenario=case['scenario'],dataset=i,mode=mode,data_seed=ds,bootstrap_seed=bs,**endpoints(rows,diag))
        v.update({k:v2 for k,v2 in diag.items() if k!='degenerate_null_statistics'});result.append(v)
    return result

def check_batch(batch,case,i,c):
    ds,bs=seeds(case,i,c['seed'],c['replicates']);expected=['fitted','oracle'] if c['oracle'] and (case['scenario'] in CONFOUNDS or case['return_probability']==.5) else ['fitted']
    require([r['mode'] for r in batch]==expected,'Checkpoint modes mismatch')
    cand=candidates(c['bandwidths'],c['alphas'])
    for r in batch:
        require(r['scenario']==case['scenario'] and r['dataset']==i and r['data_seed']==ds and r['bootstrap_seed']==bs and all(r[k] in (0,1,None) for k in ENDPOINTS),'Checkpoint identity mismatch')
        j=r['selected_candidate'];ct=r['surrogate_selection_counts'];require(0<=j<len(cand) and len(ct)==len(cand) and all(isinstance(v,int) and v>=0 for v in ct) and sum(ct)==c['replicates'],'Invalid selection counts')
        b,a=cand[j];require(r['selected_alpha']==a and r['selected_bandwidth_ms']==('stationary' if b is None else b),'Selected candidate mismatch')

def summarise(rows,c):
    sums=[];sel=[];cand=candidates(c['bandwidths'],c['alphas'])
    for scenario in c['scenarios']:
        for mode in ('fitted','oracle'):
            rr=[r for r in rows if r['scenario']==scenario and r['mode']==mode]
            if not rr:continue
            require(len(rr)==c['datasets'] and {r['dataset'] for r in rr}==set(range(c['datasets'])),'Incomplete results')
            for key in ENDPOINTS:
                x=[r[key] for r in rr if r[key] is not None];n=len(x);hits=sum(x);lo,hi=wilson(hits,n) if n else (None,None)
                sums.append(dict(scenario=scenario,mode=mode,endpoint=key,n_datasets=len(rr),n_valid=n,n_undefined=len(rr)-n,rejections=hits,rate=hits/n if n else None,ci_low=lo,ci_high=hi))
            for j,(b,a) in enumerate(cand):sel.append(dict(scenario=scenario,mode=mode,candidate=j,bandwidth_ms=b if b is not None else 'stationary',alpha=a,observed_selections=sum(r['selected_candidate']==j for r in rr),surrogate_selections=sum(r['surrogate_selection_counts'][j] for r in rr)))
    return sums,sel

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--out',type=Path,required=True);p.add_argument('--datasets',type=int,required=True);p.add_argument('--replicates',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--subjects',type=int,default=12);p.add_argument('--trials',type=int,default=20);p.add_argument('--scenarios',nargs='+',default=DEFAULT_SCENARIOS,choices=[c['scenario'] for c in cases('all')]);p.add_argument('--bandwidths',nargs='+',type=bandwidth,default=DEFAULT_BANDWIDTHS);p.add_argument('--alphas',nargs='+',type=float,default=DEFAULT_ALPHAS);p.add_argument('--oracle',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    require(1<=a.datasets<=10000 and 79<=a.replicates<=10000 and 0<=a.seed<2**32 and 2<=a.subjects<=100 and 2<=a.trials<=200,'Invalid settings');require(len(set(a.scenarios))==len(a.scenarios),'Duplicate scenarios')
    cand=candidates(a.bandwidths,a.alphas);require(len(cand)<=32,'Too many candidates');out=a.out.resolve();require(not out.is_relative_to(ROOT) and (out.is_dir() if a.resume else not out.exists()),'Use new output outside repository or --resume')
    selected=[next(c for c in cases('all') if c['scenario']==s) for s in a.scenarios];n=a.datasets*sum(1+int(a.oracle and (c['scenario'] in CONFOUNDS or c['return_probability']==.5)) for c in selected)
    c=dict(datasets=a.datasets,replicates=a.replicates,seed=a.seed,subjects=a.subjects,trials=a.trials,scenarios=list(a.scenarios),bandwidths=list(a.bandwidths),alphas=list(a.alphas),oracle=a.oracle,n_analyses=n,n_surrogates=n*a.replicates,n_candidate_evaluations=n*(a.replicates+1)*len(cand),selection='subject-equal LOTO log loss; reselect in every surrogate')
    print(json.dumps(c,indent=2),flush=True)
    if not a.execute:return
    import numba,fcntl
    sources=(*SOURCES,'src/brainpaths/motifs/smooth.py','motif_analysis/simulations/run_smooth_calibration.py');prov=dict(settings=c,software=dict(python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__),source_sha256={s:digest(ROOT/s) for s in sources})
    if not a.resume:out.mkdir(mode=0o700,parents=True,exist_ok=False);(out/'checkpoints').mkdir(mode=0o700);atomic_json(out/'plan.json',prov)
    else:require(json.loads((out/'plan.json').read_text())==prov,'Resume settings, source or software differs')
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'manifest.json').exists():
            m=json.loads((out/'manifest.json').read_text());require(m.get('complete') is True and all(m.get(k)==v for k,v in prov.items()) and all(m['output_sha256'][s]==digest(out/s) for s in OUTPUTS),'Completed output failed verification');print('Already complete');return
        rows=[]
        for case in selected:
            for i in range(a.datasets):
                f=out/'checkpoints'/f"{case['scenario']}_{i:05d}.json"
                if f.exists():batch=json.loads(f.read_text());check_batch(batch,case,i,c)
                else:batch=run_one(case,i,c);check_batch(batch,case,i,c);atomic_json(f,batch)
                rows.extend(batch)
                if (i+1)%5==0 or i+1==a.datasets:print(f"{case['scenario']}: {i+1}/{a.datasets}",flush=True)
        sums,sel=summarise(rows,c)
        for name,data in zip(OUTPUTS,(rows,sums,sel)):
            # List in CSV is JSON for transparent reading.
            tmp=out/('.'+name+'.tmp');tmp.unlink(missing_ok=True);write_csv(tmp,data,list(data[0]));os.replace(tmp,out/name)
        atomic_json(out/'manifest.json',dict(**prov,output_sha256={s:digest(out/s) for s in OUTPUTS},complete=True));print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
