#!/usr/bin/env python3
"""Paired fitted versus oracle generation with identical time50 LOTO statistics."""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from brainpaths.data.trials import require
from brainpaths.motifs.diagnostics import oracle_dataset
from brainpaths.motifs.stress import cases,seeds,ENDPOINTS
from brainpaths.motifs.calibration import wilson
from brainpaths.motifs.general_cli import digest,write_csv
from run_portable_stress import atomic_json,SOURCES
OUTPUTS=('dataset_results.csv','summary.csv','paired_results.csv')

def check_batch(batch,case,i,a):
    ds,bs=seeds(case,i,a.seed,a.replicates)
    require([(r['alpha'],r['mode']) for r in batch]==[(alpha,mode) for alpha in a.alphas for mode in ('fitted','oracle')],'Checkpoint methods mismatch')
    require(all(r['scenario']==case['scenario'] and r['dataset']==i and r['trials']==a.trials and r['data_seed']==ds and r['bootstrap_seed']==bs and all(r[k] in (0,1,None) for k in ENDPOINTS) for r in batch),'Checkpoint identity mismatch')

def summarise(rows):
    sums=[];pairs=[]
    for scenario in sorted({r['scenario'] for r in rows}):
        for alpha in sorted({r['alpha'] for r in rows}):
            groups={mode:{r['dataset']:r for r in rows if r['scenario']==scenario and r['alpha']==alpha and r['mode']==mode} for mode in ('fitted','oracle')}
            require(groups['fitted'].keys()==groups['oracle'].keys(),'Unpaired results')
            for key in ENDPOINTS:
                for mode,g in groups.items():
                    vals=[r[key] for r in g.values() if r[key] is not None];n=len(vals);hits=sum(vals);lo,hi=wilson(hits,n) if n else (None,None)
                    sums.append(dict(scenario=scenario,alpha=alpha,mode=mode,endpoint=key,n_datasets=len(g),n_valid=n,n_undefined=len(g)-n,rejections=hits,rate=hits/n if n else None,ci_low=lo,ci_high=hi))
                ps=[(r[key],groups['oracle'][i][key]) for i,r in groups['fitted'].items() if r[key] is not None and groups['oracle'][i][key] is not None];n=len(ps);counts=[ps.count(p) for p in ((0,0),(1,0),(0,1),(1,1))]
                pairs.append(dict(scenario=scenario,alpha=alpha,endpoint=key,n_paired=n,neither=counts[0],fitted_only=counts[1],oracle_only=counts[2],both=counts[3],rate_difference=(counts[2]-counts[1])/n if n else None))
    return sums,pairs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--datasets',required=True,type=int);p.add_argument('--replicates',required=True,type=int);p.add_argument('--seed',type=int,default=20261203);p.add_argument('--subjects',type=int,default=12);p.add_argument('--trials',type=int,required=True);p.add_argument('--alphas',type=float,nargs='+',default=[.5,.1]);p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    require(1<=a.datasets<=10000 and 79<=a.replicates<=10000 and 0<=a.seed<2**32 and 2<=a.subjects<=100 and 2<=a.trials<=200,'Invalid simulation settings');require(len(set(a.alphas))==len(a.alphas) and all(np.isfinite(x) and x>0 for x in a.alphas),'Invalid alphas')
    out=a.out.resolve();require(not out.is_relative_to(ROOT) and (out.is_dir() if a.resume else not out.exists()),'Use new output outside repository or --resume')
    config=dict(datasets=a.datasets,replicates=a.replicates,seed=a.seed,subjects=a.subjects,trials=a.trials,alphas=a.alphas,statistic_bin_ms=50,scenarios=['abrupt_return','smooth_return'],surrogates=a.datasets*2*len(a.alphas)*2*a.replicates)
    print(json.dumps(config,indent=2),flush=True)
    if not a.execute:return
    import numba,fcntl
    sources=(*SOURCES,'motif_analysis/simulations/run_oracle_calibration.py','src/brainpaths/motifs/diagnostics.py')
    provenance=dict(settings=config,software=dict(python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__),source_sha256={s:digest(ROOT/s) for s in sources})
    if not a.resume:out.mkdir(mode=0o700,parents=True,exist_ok=False);(out/'checkpoints').mkdir(mode=0o700);atomic_json(out/'plan.json',provenance)
    else:require(json.loads((out/'plan.json').read_text())==provenance,'Resume settings or source hashes differ')
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'manifest.json').exists():
            m=json.loads((out/'manifest.json').read_text());require(m.get('complete') is True and all(m.get(k)==v for k,v in provenance.items()) and all(m['output_sha256'][s]==digest(out/s) for s in OUTPUTS),'Completed output failed verification');print('Already complete');return
        rows=[]
        for case in cases('confounds'):
            for i in range(a.datasets):
                f=out/'checkpoints'/f"{case['scenario']}_{i:05d}.json"
                if f.exists():batch=json.loads(f.read_text());check_batch(batch,case,i,a)
                else:batch=oracle_dataset(case,i,seed=a.seed,replicates=a.replicates,subjects=a.subjects,trials=a.trials,alphas=a.alphas);check_batch(batch,case,i,a);atomic_json(f,batch)
                rows.extend(batch)
                if (i+1)%10==0 or i+1==a.datasets:print(case['scenario'],i+1,'/',a.datasets,flush=True)
        sums,pairs=summarise(rows)
        for name,data in zip(OUTPUTS,(rows,sums,pairs)):
            tmp=out/('.'+name+'.tmp');tmp.unlink(missing_ok=True);write_csv(tmp,data,list(data[0]));os.replace(tmp,out/name)
        atomic_json(out/'manifest.json',dict(**provenance,output_sha256={s:digest(out/s) for s in OUTPUTS},complete=True));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
