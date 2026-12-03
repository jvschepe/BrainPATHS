"""Portable L3/L4 schedule-conditioned first-order parametric bootstrap.
Uses the archived numerical kernels, with explicit destination-onset bins.
"""
from itertools import product
import numpy as np
from ..data.trials import require


def validate_schedule(ep, *, fs, post_end_ms, bin_ms, alpha, replicates, seed):
    k=ep['k'];S=ep['n_subjects'];N=ep['n_trials']
    require(2<=k<=16 and S>=2,'Inference requires 2..16 states and at least two subjects')
    require(isinstance(replicates,int) and 19<=replicates<=100000,'Replicates must be 19..100000')
    require(isinstance(seed,int) and 0<=seed<=2**32-1-10007*(replicates-1),'Seed range exceeded')
    require(np.isfinite(alpha) and alpha>0,'Pseudocount must be positive')
    require(np.isfinite(fs) and fs>0 and np.isfinite(post_end_ms) and post_end_ms>0,'Invalid time grid')
    require(bin_ms is None or (np.isfinite(bin_ms) and bin_ms>0),'Invalid bin width')
    ratio=1. if bin_ms is None else post_end_ms/bin_ms
    require(np.isfinite(ratio) and ratio<=100000,'Too many time bins')
    nb=max(1,int(np.ceil(ratio-1e-10)))
    # Limit dense intermediates before allocating. Estimate, not a hard memory guarantee.
    estimated=8*(4*N*nb*k*k+8*S*k**4+replicates*(k**3+k**4))
    require(estimated<=512*1024**2,'Estimated dense allocation exceeds 512 MiB; reduce K, bins or repetitions')
    st,ptr,tr,sub,bs,times=[np.asarray(ep[x]) for x in ('block_states','block_ptr','block_trial','trial_subject','block_subject','block_times')]
    require(all(v.ndim==1 and v.dtype.kind=='i' for v in (st,ptr,tr,sub,bs,times)), 'Expected integer block arrays from blocks()')
    require(len(ptr)==len(tr)+1 and ptr[0]==0 and ptr[-1]==len(st) and np.all(np.diff(ptr)>=2), 'Invalid block pointers')
    require(len(times)==len(st) and len(sub)==N and len(bs)==len(tr), 'Invalid block lengths')
    require(np.all((st>=0)&(st<k)) and np.all((sub>=0)&(sub<S)) and np.all((tr>=0)&(tr<N)), 'Invalid block state or subject/trial index')
    require(np.all(np.diff(tr)>=0) and np.array_equal(bs,sub[tr]), 'Invalid block ordering or subject mapping')
    require(np.all(times>=0) and np.all(times*1000/fs<=post_end_ms+1e-7), 'Invalid block times')
    within=np.ones(max(len(st)-1,0),dtype=bool)
    if len(tr)>1:within[ptr[1:-1]-1]=False
    require(np.all(np.diff(times)[within]>0) and np.all((st[1:]!=st[:-1])[within]), 'Non-increasing onsets or repeated adjacent states')
    require(np.any(np.diff(ptr)>=3),'No eligible L3/L4 opportunities')
    require(np.all(np.bincount(sub,minlength=S)>=2),'Each subject must have at least two selected trials for LOTO')
    return nb,estimated


def destination_bins(ep, fs, bin_ms, nb):
    # Destination onsets; the final sample at an exact bin edge belongs to the last bin.
    return np.zeros_like(ep['block_times']) if nb==1 else np.minimum(nb-1,np.floor(ep['block_times']*1000/fs/bin_ms+1e-10)).astype(np.int32)


def schedule_test(ep, *, fs, post_end_ms, bin_ms, alpha, replicates, seed):
    nb,estimated=validate_schedule(ep,fs=fs,post_end_ms=post_end_ms,bin_ms=bin_ms,alpha=alpha,replicates=replicates,seed=seed)
    from . import _schedule_kernel as kernel
    k=ep['k'];S=ep['n_subjects'];N=ep['n_trials']
    st,ptr,tr,sub,bs=[ep[x] for x in ('block_states','block_ptr','block_trial','trial_subject','block_subject')]
    times=destination_bins(ep,fs,bin_ms,nb)
    args=(ptr,tr,times,sub,S,k,nb,1,alpha)
    o3,e3,o4,e4=kernel.analyse(st,*args)
    for O,E in [(o3,e3),(o4,e4)]:
        require(np.allclose(O.sum(axis=1),E.sum(axis=1),rtol=0,atol=1e-5),'Expected motif mass mismatch')
    indices={};names={};D={};T={};null={}
    for L,O,E in [(3,o3,e3),(4,o4,e4)]:
        motifs=[m for m in product(range(k),repeat=L) if all(a!=b for a,b in zip(m,m[1:]))]
        indices[L]=np.array([sum(v*k**(L-1-j) for j,v in enumerate(m)) for m in motifs]);names[L]=['→'.join(map(str,m)) for m in motifs]
        D[L]=(O-E)[:,indices[L]];T[L]=kernel.tstat(D[L]);null[L]=np.empty((replicates,len(motifs)))
    C=kernel.trial_transition_counts(st,ptr,tr,times,N,nb,k,1)
    G=kernel.subject_transition_counts(C,sub,S)
    P=np.stack([kernel.probs_from_counts(g,alpha) for g in G])
    for i in range(replicates):
        sim=kernel.generate_episode_states(st,ptr,bs,times,P,1,seed+10007*i)
        so3,se3,so4,se4=kernel.analyse(sim,*args)
        for L,O,E in [(3,so3,se3),(4,so4,se4)]:null[L][i]=kernel.tstat((O-E)[:,indices[L]])
    rows=[]
    for L,O,E in [(3,o3,e3),(4,o4,e4)]:
        boot=null[L];t=T[L];ix=indices[L];maxT=boot.max(axis=1);maxAbs=np.abs(boot).max(axis=1)
        for j,c in enumerate(ix):
            degenerate=bool(abs(t[j])>=1e8); supported=bool(O.sum()>0)
            rows.append(dict(length=L,motif=names[L][j],observed=float(O[:,c].sum()),expected=float(E[:,c].sum()),
                t=float(t[j]),degenerate_statistic=degenerate,has_length_opportunities=supported,
                p_enrichment=(1+int(np.sum(boot[:,j]>=t[j])))/(replicates+1) if supported and not degenerate else None,
                p_maxT_enrichment=(1+int(np.sum(maxT>=t[j])))/(replicates+1) if supported and not degenerate else None,
                p_maxAbsT=(1+int(np.sum(maxAbs>=abs(t[j]))))/(replicates+1) if supported and not degenerate else None))
    return rows,dict(t_L3=T[3],t_L4=T[4],null_L3=null[3],null_L4=null[4],motifs_L3=np.asarray(names[3]),motifs_L4=np.asarray(names[4])),dict(n_bins=nb,estimated_bytes=estimated,degenerate_null_statistics={str(L):int((np.abs(null[L])>=1e8).sum()) for L in (3,4)})
