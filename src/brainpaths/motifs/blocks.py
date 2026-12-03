"""Episode-onset-conditioned blocks for the historical Paper 1 method.

This policy is intentionally distinct from the MS paper's fixed-window metrics.
The input includes the entire -500..700 ms available sample grid, allowing a
run that began before stimulus to be identified correctly. Right-crop and reset
censoring are counted exactly as in the historical core; no bridging occurs.
"""
import numpy as np
from ..states.segmented import segmented_runs
from ..states.episodes import positive_int


def onset_conditioned_blocks(states, valid, boundary_after, time_ms, subjects, k, minimum_samples):
    k=positive_int(k,'k'); minimum_samples=positive_int(minimum_samples,'minimum_samples')
    x, valid, boundary, t, subjects=map(np.asarray,(states,valid,boundary_after,time_ms,subjects))
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=301 or not np.array_equal(t,np.arange(-500,704,4)):
        raise ValueError('Historical method requires 301 samples at 250 Hz, -500..700 ms')
    n=len(x)
    if subjects.shape!=(n,) or valid.shape!=x.shape or boundary.shape!=(n,300):raise ValueError('Inconsistent trial arrays')
    if x.dtype.kind not in 'iu' or valid.dtype.kind!='b' or boundary.dtype.kind!='b':raise ValueError('Invalid path or masks')
    # Match the historical contract: full valid post period, but gaps in pre allowed.
    if not valid[:,125:].all():raise ValueError('Invalid poststimulus samples')
    values, sub=np.unique(subjects,return_inverse=True);sub=sub.astype(np.int32)
    pre=np.zeros((n,k,k),np.int16);post=np.zeros_like(pre)
    block_states=[];block_times=[];ptr=[0];block_trial=[];block_subject=[]
    qc=dict(n_short_post_episodes=0,n_post_right_crop_censored_runs=0,n_post_right_crop_short_runs=0,n_post_inference_reset_truncated_runs=0,n_inference_boundaries=int(boundary.sum()),n_post_sustained_blocks=0)
    for i,(path,v,b) in enumerate(zip(x,valid,boundary)):
        runs=list(segmented_runs(path,k,v,b))
        for is_post,mat in ((False,pre),(True,post)):
            block=[];prev_end=None
            def flush():
                if is_post and len(block)>=2:
                    block_states.extend(s for s,_ in block);block_times.extend(tm for _,tm in block)
                    ptr.append(len(block_states));block_trial.append(i);block_subject.append(sub[i]);qc['n_post_sustained_blocks']+=1
                block.clear()
            for a,e,s in runs:
                if (a>=125)!=is_post:continue
                duration=e-a
                if is_post:
                    if e==len(path):
                        qc['n_post_right_crop_censored_runs']+=1
                        if duration<minimum_samples:qc['n_post_right_crop_short_runs']+=1
                    elif b[e-1]:qc['n_post_inference_reset_truncated_runs']+=1
                if duration<minimum_samples:
                    if is_post:qc['n_short_post_episodes']+=1
                    flush();prev_end=None;continue
                if block and (a!=prev_end or b[a-1]):flush()
                if block:mat[i,block[-1][0],s]+=1
                block.append((s,int(t[a]//4)));prev_end=e
            flush()
    return dict(subject_values=values,trial_subject=sub,block_states=np.asarray(block_states,np.int16),block_times=np.asarray(block_times,np.int16),block_ptr=np.asarray(ptr,np.int32),block_trial=np.asarray(block_trial,np.int32),block_subject=np.asarray(block_subject,np.int32),pre_transition_counts=pre,post_transition_counts=post,qc=qc,n_trials=n,k=k,n_subjects=len(values))
