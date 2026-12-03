#!/usr/bin/env python3
"""Run portable motif stress study; resume only with identical settings/source."""
import argparse
import json
from pathlib import Path
import sys
import os
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from brainpaths.motifs.stress import cases, run_dataset, summarise, seeds, BINS, ENDPOINTS
from brainpaths.motifs.general_cli import write_csv,digest
from brainpaths.data.trials import require

SOURCES=('motif_analysis/simulations/run_portable_stress.py','src/brainpaths/motifs/stress.py',
         'src/brainpaths/motifs/calibration.py','src/brainpaths/motifs/general.py','src/brainpaths/motifs/schedule.py',
         'src/brainpaths/motifs/_schedule_kernel.py','src/brainpaths/data/trials.py','src/brainpaths/states/segmented.py',
         'src/brainpaths/states/episodes.py','src/brainpaths/motifs/general_cli.py')
OUTPUTS=('dataset_results.csv','summary.csv','paired_results.csv')

def atomic_json(path,obj):
    fd,tmp=tempfile.mkstemp(prefix='.tmp-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def validate_checkpoint(rows,case,index,config):
    ds,bs=seeds(case,index,config['seed'],config['bootstrap_replicates'])
    require(isinstance(rows,list) and [r['method'] for r in rows]==case['methods'],'Invalid checkpoint methods')
    for r in rows:
        require(r['scenario']==case['scenario'] and r['dataset']==index and r['return_probability']==case['return_probability'] and r['data_seed']==ds and r['bootstrap_seed']==bs and r['bin_ms']==BINS[r['method']], 'Checkpoint identity mismatch')
        require(all(r[k] in (0,1,None) for k in ENDPOINTS),'Invalid checkpoint endpoint')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--panel',choices=['confounds','power','all'],required=True)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--datasets',required=True,type=int)
    p.add_argument('--replicates',required=True,type=int);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--subjects',type=int,default=12);p.add_argument('--trials',type=int,default=20)
    p.add_argument('--alpha',type=float,default=.5,help='Transition pseudocount; default matches reference')
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args(argv)
    try:
        require(1<=a.datasets<=10000 and 79<=a.replicates<=10000 and 0<=a.seed<2**32,'Invalid datasets, replicates or seed')
        require(2<=a.subjects<=100 and 2<=a.trials<=200,'Invalid subjects or trials')
        require(np.isfinite(a.alpha) and a.alpha>0,'Invalid pseudocount')
        out=a.out.resolve();require(not out.is_relative_to(ROOT),'Output must be outside repository')
        require(out.is_dir() if a.resume else not out.exists(),'Use a new output directory or --resume')
        selected=cases(a.panel)
        config=dict(panel=a.panel,datasets_per_scenario=a.datasets,bootstrap_replicates=a.replicates,seed=a.seed,subjects=a.subjects,trials_per_subject=a.trials,
                    cases=selected,k=3,sampling_hz=100,episode_ms=50,minimum_ms=20,alpha=a.alpha,significance=.05,
                    n_analyses=a.datasets*sum(len(c['methods']) for c in selected))
        config['n_surrogates']=config['n_analyses']*a.replicates
        print(json.dumps(config,indent=2),flush=True)
        if not a.execute:print('PLAN only; no files written.');return 0
        import numba
        provenance=dict(settings=config,software=dict(python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__),source_sha256={s:digest(ROOT/s) for s in SOURCES})
        if not a.resume:
            out.mkdir(mode=0o700,parents=True,exist_ok=False);(out/'checkpoints').mkdir(mode=0o700);atomic_json(out/'plan.json',provenance)
        else:
            require(json.loads((out/'plan.json').read_text())==provenance,'Resume settings, software or source hashes differ')
        import fcntl
        with (out/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/'manifest.json').exists():
                report=json.loads((out/'manifest.json').read_text())
                require(report.get('complete') is True and all(report.get(k)==v for k,v in provenance.items()) and all(report['output_sha256'][s]==digest(out/s) for s in OUTPUTS),'Completed output failed verification')
                print('Already complete; output hashes verified.',out);return 0
            rows=[]
            for case in selected:
                for i in range(a.datasets):
                    path=out/'checkpoints'/f"{case['scenario']}_{i:05d}.json"
                    if path.exists():batch=json.loads(path.read_text());validate_checkpoint(batch,case,i,config)
                    else:
                        batch=run_dataset(case,i,seed=a.seed,replicates=a.replicates,subjects=a.subjects,trials=a.trials,alpha=a.alpha)
                        validate_checkpoint(batch,case,i,config);atomic_json(path,batch)
                    rows.extend(batch)
                    if (i+1)%10==0 or i+1==a.datasets:print(f"{case['scenario']}: {i+1}/{a.datasets}",flush=True)
            summary,paired=summarise(rows,selected,a.datasets)
            for name,data in zip(OUTPUTS,(rows,summary,paired)):
                tmp=out/('.'+name+'.tmp');tmp.unlink(missing_ok=True);write_csv(tmp,data,list(data[0]));os.replace(tmp,out/name)
            atomic_json(out/'manifest.json',dict(**provenance,output_sha256={s:digest(out/s) for s in OUTPUTS},complete=True))
            print('COMPLETE',out,flush=True)
    except (ValueError,OSError,KeyError,TypeError) as e:p.error(str(e))
    return 0

if __name__=='__main__':raise SystemExit(main())
