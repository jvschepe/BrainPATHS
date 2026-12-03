#!/usr/bin/env python3
"""Run synthetic dataset-level calibration of the portable motif test."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from brainpaths.motifs.calibration import run_study,summarise,SCENARIOS,METHODS
from brainpaths.motifs.general_cli import write_csv,digest
from brainpaths.data.trials import require


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--datasets',required=True,type=int,help='Independent datasets per scenario')
    p.add_argument('--replicates',required=True,type=int,help='Bootstrap draws per dataset and method')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--subjects',type=int,default=12);p.add_argument('--trials',type=int,default=20)
    p.add_argument('--execute',action='store_true');a=p.parse_args(argv)
    try:
        require(1<=a.datasets<=10000 and 79<=a.replicates<=10000 and 0<=a.seed<2**32,'Invalid datasets, replicates or seed')
        require(2<=a.subjects<=100 and 2<=a.trials<=200,'Invalid subjects or trials')
        out=a.out.resolve();require(not out.is_relative_to(ROOT),'Output must be outside repository');require(not out.exists(),'Output already exists')
        config=dict(datasets_per_scenario=a.datasets,bootstrap_replicates=a.replicates,seed=a.seed,subjects=a.subjects,trials_per_subject=a.trials,scenarios=SCENARIOS,methods=METHODS,k=3,sampling_hz=100,episode_ms=50,minimum_ms=20,alpha=.5,significance=.05)
        print(json.dumps(config,indent=2),flush=True)
        if not a.execute:print('PLAN only; no simulations executed.');return 0
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        rows=run_study(datasets=a.datasets,replicates=a.replicates,seed=a.seed,subjects=a.subjects,trials=a.trials,progress=lambda s,i,n:print(f'{s}: {i}/{n}',flush=True))
        summary=summarise(rows)
        write_csv(out/'dataset_results.csv',rows,list(rows[0]));write_csv(out/'summary.csv',summary,list(summary[0]))
        import numba
        sources=['motif_analysis/simulations/run_portable_calibration.py','src/brainpaths/motifs/calibration.py','src/brainpaths/motifs/general.py','src/brainpaths/motifs/schedule.py','src/brainpaths/motifs/_schedule_kernel.py','src/brainpaths/data/trials.py','src/brainpaths/states/segmented.py','src/brainpaths/states/episodes.py']
        report=dict(settings=config,software=dict(python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__),source_sha256={s:digest(ROOT/s) for s in sources},output_sha256={s:digest(out/s) for s in ('dataset_results.csv','summary.csv')},complete=True)
        (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',out)
    except (ValueError,OSError) as e:p.error(str(e))
    return 0

if __name__=='__main__':raise SystemExit(main())
