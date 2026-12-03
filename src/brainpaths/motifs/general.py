"""General onset-conditioned observed motifs, using shared segmented runs."""
from collections import Counter
from itertools import product
import numpy as np
from ..states.segmented import segmented_runs
from ..states.episodes import threshold_samples
from ..data.trials import require


def blocks(dataset, minimum_ms):
    a=dataset.arrays;k=dataset.k;minimum=threshold_samples(minimum_ms,dataset.fs)
    zero=int(np.argmin(np.abs(a['time_ms'])))
    subjects, sub=np.unique(a['subject_id'],return_inverse=True)
    sub=sub.astype(np.int32);states=[];times=[];ptr=[0];trial=[]
    qc=dict(short_post_runs=0,right_crop_post_runs=0,reset_truncated_post_runs=0,
            gap_truncated_post_runs=0,invalid_post_samples=int((~a['sample_valid'][:,zero:]).sum()),
            inference_boundaries=int(a['boundary_after'].sum()))
    for i,(x,v,b) in enumerate(zip(a['states'],a['sample_valid'],a['boundary_after'])):
        block=[];prev_end=None
        def flush():
            if len(block)>=2:
                states.extend(s for s,_ in block);times.extend(t for _,t in block)
                ptr.append(len(states));trial.append(i)
            block.clear()
        for start,end,s in segmented_runs(x,k,v,b):
            if start<zero:continue
            if end==len(x):qc['right_crop_post_runs']+=1
            elif b[end-1]:qc['reset_truncated_post_runs']+=1
            elif not v[end]:qc['gap_truncated_post_runs']+=1
            if end-start<minimum:
                qc['short_post_runs']+=1;flush();prev_end=None;continue
            if block and (start!=prev_end or b[start-1]):flush()
            block.append((s,start-zero));prev_end=end
        flush()
    trial=np.asarray(trial,dtype=np.int32)
    return dict(block_states=np.asarray(states,np.int32),block_times=np.asarray(times,np.int32),
                block_ptr=np.asarray(ptr,np.int64),block_trial=trial,block_subject=sub[trial],
                trial_subject=sub,subject_values=subjects,k=k,n_subjects=len(subjects),n_trials=len(sub),qc=qc)


def onset_censoring(dataset, ep):
    """Descriptive QC only; does not change blocks or counts.

    Counts retained blocks whose first episode starts at the first grid sample,
    or directly after an invalid sample or an inference reset. Its onset is not
    observed, so it may have begun before stimulus onset or before the gap.
    """
    a=dataset.arrays;zero=int(np.argmin(np.abs(a['time_ms'])));v=a['sample_valid'];b=a['boundary_after'];n=0
    for i,lo in zip(ep['block_trial'],ep['block_ptr'][:-1]):
        s=zero+int(ep['block_times'][lo])
        n+=int(s==0 or not v[i,s-1] or bool(b[i,s-1]))
    return dict(blocks_with_unobserved_first_onset=n,n_blocks=int(len(ep['block_trial'])))


def observed(ep,lengths=(2,3,4)):
    """Sparse observed counts, trial prevalence, subject prevalence; no p-values."""
    require(bool(lengths) and all(L in (2,3,4) for L in lengths) and len(set(lengths))==len(lengths),'Choose unique lengths 2,3,4')
    counts=Counter();trials={};subjects={}
    for i,(lo,hi) in enumerate(zip(ep['block_ptr'][:-1],ep['block_ptr'][1:])):
        x=ep['block_states'][lo:hi].tolist();tr=int(ep['block_trial'][i]);su=int(ep['block_subject'][i])
        for L in lengths:
            for j in range(len(x)-L+1):
                motif=tuple(x[j:j+L]);counts[motif]+=1;trials.setdefault(motif,set()).add(tr);subjects.setdefault(motif,set()).add(su)
    return [dict(length=len(m),motif='→'.join(map(str,m)),count=n,n_trials_with_motif=len(trials[m]),n_subjects_with_motif=len(subjects[m]))
            for m,n in sorted(counts.items(),key=lambda z:(len(z[0]),z[0]))]
