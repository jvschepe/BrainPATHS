"""Portable motif entry point. Run with python -m brainpaths.motifs.general_cli."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from ..data.trials import load_trials,save_trials,require
from ..data.brumeg import from_script50
from .general import blocks, observed, onset_censoring

CALIBRATION_CAVEAT = ('Experimental inference: estimated first-order surrogate probabilities can '
    'produce inflated false-positive rates, including with correctly specified fine bins and '
    'alpha=0.5. Smaller alpha is not a general remedy. Conditional episode schedules, '
    'state-dependent durations and decoding uncertainty may affect validity. '
    'Not validated for confirmatory inference or physiological memory claims.')
MULTIPLICITY_CAVEAT = ('p_enrichment is unadjusted; max-T and max-absolute-T are within motif '
    'length only, not across lengths or analysis configurations.')


def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else _digest(f)


def _digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def write_csv(path, rows, columns):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def summary(d):
    a=d.arrays
    return dict(schema_version=1,n_states=d.k,sampling_hz=d.fs,n_trials=d.n_trials,
                n_subjects=len(np.unique(a['subject_id'])),decoder=str(a['decoder']),
                time_range_ms=[float(a['time_ms'][0]),float(a['time_ms'][-1])],
                optional_fields=sorted(set(a)-{'schema_version','sampling_hz','n_states','decoder','subject_id','trial_id','time_ms','states','sample_valid','boundary_after'}))


def select(d,a):
    x=d.arrays;keep=np.ones(d.n_trials,dtype=bool)
    if a.min_rt_s is not None:
        require(np.isfinite(a.min_rt_s) and a.min_rt_s>=0 and 'rt_s' in x,'RT filter requires RT in seconds and a nonnegative threshold');keep &= np.isfinite(x['rt_s']) & (x['rt_s']>=a.min_rt_s)
    if a.group is not None:
        require('group' in x,'Group filter requires group field');keep &= x['group']==a.group
    if a.require_valid_post:
        zero=np.argmin(np.abs(x['time_ms']));keep &= x['sample_valid'][:,zero:].all(axis=1)
    return d.subset(keep)


def analyse(a):
    sha=digest(a.input);d=load_trials(a.input);selected=select(d,a)
    ep=blocks(selected,a.minimum_ms)
    if a.null=='schedule':
        require(a.replicates is not None and a.seed is not None and a.alpha is not None,'Specify --replicates, --seed and --alpha for inference')
        require(a.stationary or a.bin_ms is not None,'Specify --stationary or --bin-ms for inference')
        # Fail before any output is created if the optional kernel dependency is absent.
        import importlib.util
        require(importlib.util.find_spec('numba') is not None,'--null schedule requires the optional Numba dependency; install brainpaths[motif]')
        from .schedule import validate_schedule
        validate_schedule(ep,fs=selected.fs,post_end_ms=float(selected.arrays['time_ms'][-1]),bin_ms=a.bin_ms,alpha=a.alpha,replicates=a.replicates,seed=a.seed)
    else:
        require(a.replicates is None and a.seed is None and a.alpha is None and not a.stationary and a.bin_ms is None,'Null-model options require --null schedule')
    report=dict(input_sha256=sha,input=summary(d),selected=summary(selected),
                settings=dict(minimum_ms=a.minimum_ms,min_rt_s=a.min_rt_s,group=a.group,require_valid_post=a.require_valid_post,
                              null=a.null,bin_ms=a.bin_ms,stationary=a.stationary,alpha=a.alpha,replicates=a.replicates,seed=a.seed),
                qc=ep['qc'],onset_qc=onset_censoring(selected,ep),policy='onset-conditioned clipped sustained episodes; short runs and gaps break motifs; no physical alignment verification',
                scope='descriptive or conditional first-order parametric bootstrap; not sample-level HMM simulation or strong FWER proof',
                software=dict(python=sys.version.split()[0],numpy=np.__version__))
    if a.null=='schedule':
        report['inference_status']='experimental'
        report['calibration_caveat']=CALIBRATION_CAVEAT
        report['multiplicity_caveat']=MULTIPLICITY_CAVEAT
        print('WARNING: '+CALIBRATION_CAVEAT+' '+MULTIPLICITY_CAVEAT,file=sys.stderr)
    if report['onset_qc']['blocks_with_unobserved_first_onset']:
        print('WARNING: Retained blocks include unobserved first onsets; see onset_qc. Counts retain the observed-run policy.',file=sys.stderr)
    if not a.execute:
        print(json.dumps(report,indent=2));print('PLAN only; no files written or null draws executed.');return
    require(digest(a.input)==sha,'Input changed during read')
    if a.null=='schedule':
        # Import before creating the output directory, including broken installations.
        import numba
        from .diagnostics import audit_config
        info,_,_=audit_config(ep,selected.fs,float(selected.arrays['time_ms'][-1]),a.bin_ms,a.alpha)
        report['transition_support']={key:info[key] for key in (
            'n_transitions','n_active_cells','n_empty_cells','empty_cell_fraction',
            'mean_prior_weight_nonempty','loto_empty_origin_fraction','loto_fallback_fraction',
            'loto_effective_prior_weight')}
    out=a.out.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    write_csv(out/'observed_motifs.csv',observed(ep),['length','motif','count','n_trials_with_motif','n_subjects_with_motif'])
    if a.null=='schedule':
        from .schedule import schedule_test
        import numba
        report['software']['numba']=numba.__version__
        rows,arrays,diag=schedule_test(ep,fs=selected.fs,post_end_ms=float(selected.arrays['time_ms'][-1]),bin_ms=a.bin_ms,alpha=a.alpha,replicates=a.replicates,seed=a.seed)
        rows=[dict(r,inference_status='experimental',calibration_caveat=CALIBRATION_CAVEAT,
                   multiplicity_caveat=MULTIPLICITY_CAVEAT) for r in rows]
        write_csv(out/'schedule_null.csv',rows,list(rows[0]));np.savez_compressed(out/'schedule_statistics.npz',**arrays);report['null_diagnostics']=diag
    root=Path(__file__).resolve().parents[1]
    files=['data/trials.py','data/brumeg.py','states/episodes.py','states/segmented.py','motifs/general.py','motifs/general_cli.py']
    if a.null=='schedule':files+=['motifs/schedule.py','motifs/_schedule_kernel.py','motifs/diagnostics.py','motifs/stress.py','motifs/calibration.py']
    report['source_sha256']={f:digest(root/f) for f in files}
    report['outputs']={p.name:digest(p) for p in sorted(out.iterdir())}
    report['complete']=True
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE portable motif analysis:',out)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate',allow_abbrev=False);v.add_argument('--input',type=Path,required=True)
    c=sub.add_parser('convert-brumeg',allow_abbrev=False);c.add_argument('--npz',type=Path,required=True);c.add_argument('--metadata',type=Path,required=True);c.add_argument('--k',type=int,required=True);c.add_argument('--decoder',choices=['viterbi','argmax'],required=True);c.add_argument('--out',type=Path,required=True);c.add_argument('--include-posterior',action='store_true')
    a=sub.add_parser('analyse',allow_abbrev=False);a.add_argument('--input',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--minimum-ms',type=float,required=True);a.add_argument('--min-rt-s',type=float);a.add_argument('--group');a.add_argument('--require-valid-post',action='store_true');a.add_argument('--null',choices=['none','schedule'],default='none',help='schedule: experimental inference; known calibration limitations');b=a.add_mutually_exclusive_group();b.add_argument('--stationary',action='store_true');b.add_argument('--bin-ms',type=float);a.add_argument('--alpha',type=float);a.add_argument('--replicates',type=int);a.add_argument('--seed',type=int);a.add_argument('--execute',action='store_true')
    args=p.parse_args(argv)
    try:
        if args.command=='validate':print(json.dumps(summary(load_trials(args.input)),indent=2))
        elif args.command=='convert-brumeg':
            d=from_script50(args.npz,args.metadata,k=args.k,decoder=args.decoder,include_posterior=args.include_posterior);save_trials(args.out,d);print('WROTE private portable export:',args.out)
        else:analyse(args)
    except (ValueError,OSError,KeyError,ImportError) as e:p.error(str(e))
    return 0

if __name__=='__main__':raise SystemExit(main())
