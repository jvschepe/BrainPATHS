#!/usr/bin/env python3
"""Experimental hierarchical and direct higher-order prediction; descriptive nested CV only."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from brainpaths.data.trials import load_trials,require
from brainpaths.motifs.general import blocks
from brainpaths.motifs.general_cli import digest,write_csv,summary
from brainpaths.motifs.predictive import Predictor

SOURCES=('motif_analysis/run_predictive_experiment.py','src/brainpaths/motifs/predictive.py','src/brainpaths/motifs/smooth.py','src/brainpaths/motifs/schedule.py','src/brainpaths/motifs/general.py','src/brainpaths/motifs/general_cli.py','src/brainpaths/data/trials.py','src/brainpaths/states/episodes.py','src/brainpaths/states/segmented.py')

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--minimum-ms',type=float,required=True);p.add_argument('--min-rt-s',type=float);p.add_argument('--condition');p.add_argument('--group');p.add_argument('--pool-within-group',action='store_true');p.add_argument('--outer',type=int,default=5);p.add_argument('--inner',type=int,default=3);p.add_argument('--seed',type=int,default=42);p.add_argument('--execute',action='store_true');a=p.parse_args()
    require(np.isfinite(a.minimum_ms) and a.minimum_ms>0 and 0<=a.seed<2**32-100000 and 2<=a.outer<=10 and 2<=a.inner<=10,'Invalid analysis settings')
    out=a.out.resolve();require(not out.is_relative_to(ROOT) and not out.exists(),'Output must be new and outside repository')
    sha=digest(a.input);d=load_trials(a.input);keep=np.ones(d.n_trials,bool)
    for key in ('condition','group'):
        val=getattr(a,key)
        if val is not None:require(key in d.arrays,f'Missing {key}');keep &= d.arrays[key]==val
    if a.min_rt_s is not None:
        require('rt_s' in d.arrays and np.isfinite(a.min_rt_s) and a.min_rt_s>=0,'Invalid RT filter');keep &= np.isfinite(d.arrays['rt_s']) & (d.arrays['rt_s']>=a.min_rt_s)
    d=d.subset(keep);ep=blocks(d,a.minimum_ms);groups=None
    if a.pool_within_group:
        require('group' in d.arrays,'Group metadata required for group-specific pooling');groups=[]
        for subject in ep['subject_values']:
            vals=np.unique(d.arrays['group'][d.arrays['subject_id']==subject]);require(len(vals)==1,'Participant group inconsistent');groups.append(vals[0])
    m=Predictor(ep,fs=d.fs,end=float(d.arrays['time_ms'][-1]),groups=groups)
    report=dict(input_sha256=sha,selected=summary(d),settings=dict(minimum_ms=a.minimum_ms,min_rt_s=a.min_rt_s,condition=a.condition,group=a.group,pool_within_group=a.pool_within_group,outer=a.outer,inner=a.inner,seed=a.seed,alpha=m.alpha,candidates=m.candidates,memory_shrinkages=m.shrinkages),qc=ep['qc'],scope='Experimental descriptive nested trial CV within participants; identical triple opportunities. No p-values, no causal or Markov-order inference. Duration and condition effects not jointly modelled.',software=dict(python=sys.version.split()[0],numpy=np.__version__))
    print(json.dumps(report,indent=2),flush=True)
    if not a.execute:return
    rows,result=m.nested(outer=a.outer,inner=a.inner,seed=a.seed);require(digest(a.input)==sha,'Input changed')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    write_csv(out/'folds.csv',rows,list(rows[0]));write_csv(out/'summary.csv',[result],list(result));report['source_sha256']={s:digest(ROOT/s) for s in SOURCES};report['output_sha256']={f.name:digest(f) for f in out.iterdir()};report['complete']=True;(out/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
