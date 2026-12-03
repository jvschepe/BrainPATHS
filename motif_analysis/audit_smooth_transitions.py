#!/usr/bin/env python3
"""Experimental smooth transition prediction audit; no bootstrap or empirical p-values."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from brainpaths.data.trials import require
from brainpaths.data.brumeg import from_script50
from brainpaths.motifs.general import blocks
from brainpaths.motifs.general_cli import digest,write_csv,summary
from brainpaths.motifs.smooth import SmoothModel,DEFAULT_BANDWIDTHS,DEFAULT_ALPHAS

SOURCES=('src/brainpaths/motifs/smooth.py','src/brainpaths/motifs/schedule.py','src/brainpaths/motifs/_schedule_kernel.py','src/brainpaths/motifs/general.py','src/brainpaths/data/trials.py','src/brainpaths/data/brumeg.py','src/brainpaths/states/episodes.py','src/brainpaths/states/segmented.py','src/brainpaths/motifs/general_cli.py','motif_analysis/audit_smooth_transitions.py')

def bandwidth(x):
    return None if x=='stationary' else float(x)

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--audit-manifest',type=Path);p.add_argument('--k',type=int,default=6);p.add_argument('--minimum-ms',type=float,default=16);p.add_argument('--min-rt-s',type=float,default=.7);p.add_argument('--bandwidths',nargs='+',type=bandwidth,default=DEFAULT_BANDWIDTHS);p.add_argument('--alphas',nargs='+',type=float,default=DEFAULT_ALPHAS);p.add_argument('--execute',action='store_true');a=p.parse_args()
    require(np.isfinite(a.minimum_ms) and a.minimum_ms>0 and np.isfinite(a.min_rt_s) and a.min_rt_s>=0,'Invalid filters')
    out=a.out.resolve();require(not out.is_relative_to(ROOT) and not out.exists(),'Output must be new and outside repository')
    src=a.run_dir/'05_baseline_50';npz=src/'50_prestim_poststim_states.npz';meta=src/'50_trial_metadata.csv';hashes=dict(npz=digest(npz),metadata=digest(meta))
    d=from_script50(npz,meta,k=a.k,decoder='viterbi');d=d.subset(np.isfinite(d.arrays['rt_s']) & (d.arrays['rt_s']>=a.min_rt_s));ep=blocks(d,a.minimum_ms)
    selected=summary(d);m=SmoothModel(ep,fs=d.fs,end=float(d.arrays['time_ms'][-1]),bandwidths=a.bandwidths,alphas=a.alphas)
    report=dict(input_sha256=hashes,selected=selected,settings=dict(minimum_ms=a.minimum_ms,min_rt_s=a.min_rt_s,post_valid_filter=False,candidates=m.candidates,selection='subject-equal LOTO log loss'),qc=ep['qc'],n_blocks=len(ep['block_trial']),n_block_episodes=len(ep['block_states']),scope='Analytical expectations only. LOTO used for tuning, not independent performance estimation. No empirical p-values.')
    if a.audit_manifest:
        ref=json.loads(a.audit_manifest.read_text());require(ref.get('complete') is True and ref['input_sha256']==hashes and ref['selected']==selected and ref['qc']==ep['qc'] and ref['settings']['minimum_ms']==a.minimum_ms and ref['settings']['min_rt_s']==a.min_rt_s and ref['settings']['post_valid_filter'] is False and ref['n_blocks']==report['n_blocks'] and ref['n_block_episodes']==report['n_block_episodes'],'Prior audit input/selection mismatch');report['prior_audit_manifest_sha256']=digest(a.audit_manifest)
    print(json.dumps(report,indent=2),flush=True)
    if not a.execute:return
    best,losses,arrays,P=m.fit(ep['block_states']);print('Selected',losses[best],flush=True)
    for r in losses:r['selected']=r['candidate']==best
    rows=m.motif_rows(arrays);curves=[]
    # Model curves: equal participant average, including unsupported participants via fallback.
    for q,t in enumerate(m.grid):
        for i in range(d.k):
            for j in range(d.k):
                if i!=j:curves.append(dict(time_ms=float(t),origin_one=i+1,dest_one=j+1,probability_subject_equal=float(P[:,q,i,j].mean())))
    require(hashes==dict(npz=digest(npz),metadata=digest(meta)),'Input changed')
    import numba
    report['software']=dict(python=sys.version.split()[0],numpy=np.__version__,numba=numba.__version__);report['source_sha256']={s:digest(ROOT/s) for s in SOURCES};report['selected_candidate']=losses[best]
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,r in [('prediction.csv',losses),('selected_motifs.csv',rows),('selected_curves.csv',curves)]:write_csv(out/name,r,list(r[0]))
    report['output_sha256']={f.name:digest(f) for f in out.iterdir()};report['complete']=True;(out/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
