"""Diagnostic tools; reference inference kernels are not modified."""
from itertools import product
import numpy as np
from . import _schedule_kernel as kernel
from .schedule import destination_bins, validate_schedule
from .stress import transition_matrix, endpoints, simulate, seeds
from .general import blocks
from ..data.trials import require


def oracle_probabilities(scenario, subjects):
    p=np.stack([transition_matrix(scenario,i*50) for i in range(20)])
    return np.repeat(p[None],subjects,axis=0)


def oracle_test(ep, scenario, *, alpha, replicates, seed, mode='oracle'):
    """Time50 LOTO statistic in both arms. Only generation probabilities differ."""
    require(mode in ('oracle','fitted'),'Unknown generation mode')
    nb,_=validate_schedule(ep,fs=100.,post_end_ms=990.,bin_ms=50.,alpha=alpha,replicates=replicates,seed=seed)
    k=ep['k'];S=ep['n_subjects'];N=ep['n_trials']
    st,ptr,tr,sub,bs=[ep[x] for x in ('block_states','block_ptr','block_trial','trial_subject','block_subject')]
    require(k==3 and nb==20 and np.all(np.diff(ptr)==20) and np.array_equal(ep['block_times'],np.tile(np.arange(20)*5,len(tr))) and len(tr)==N and np.array_equal(tr,np.arange(N)), 'Oracle requires exact fixed stress-generator schedule')
    times=destination_bins(ep,100.,50.,nb)
    args=(ptr,tr,times,sub,S,k,nb,1,alpha)
    o3,e3,o4,e4=kernel.analyse(st,*args)
    require(np.allclose(o3.sum(axis=1),e3.sum(axis=1)) and np.allclose(o4.sum(axis=1),e4.sum(axis=1)), 'Motif mass mismatch')
    motifs={L:[m for m in product(range(k),repeat=L) if all(a!=b for a,b in zip(m,m[1:]))] for L in (3,4)}
    ix={L:np.array([sum(v*k**(L-1-j) for j,v in enumerate(m)) for m in motifs[L]]) for L in (3,4)}
    T={3:kernel.tstat((o3-e3)[:,ix[3]]),4:kernel.tstat((o4-e4)[:,ix[4]])}
    null={L:np.empty((replicates,len(ix[L]))) for L in (3,4)}
    if mode=='oracle':P=oracle_probabilities(scenario,S)
    else:
        C=kernel.trial_transition_counts(st,ptr,tr,times,N,nb,k,1)
        G=kernel.subject_transition_counts(C,sub,S)
        P=np.stack([kernel.probs_from_counts(g,alpha) for g in G])
    require(np.allclose(P.sum(axis=-1),1) and np.all(P>=0) and np.all(np.diagonal(P,axis1=-2,axis2=-1)==0),'Invalid generation probabilities')
    for i in range(replicates):
        sim=kernel.generate_episode_states(st,ptr,bs,times,P,1,seed+10007*i)
        a,b,c,d=kernel.analyse(sim,*args)
        null[3][i]=kernel.tstat((a-b)[:,ix[3]]);null[4][i]=kernel.tstat((c-d)[:,ix[4]])
    rows=[]
    for L in (3,4):
        mx=null[L].max(axis=1)
        for j,m in enumerate(motifs[L]):
            t=T[L][j];rows.append(dict(length=L,motif='→'.join(map(str,m)),t=float(t),p_maxT_enrichment=(1+int(np.sum(mx>=t)))/(replicates+1) if abs(t)<1e8 else None))
    diag=dict(degenerate_null_statistics={str(L):int((np.abs(null[L])>=1e8).sum()) for L in (3,4)})
    return rows,diag,T,null


def oracle_dataset(case,i,*,seed,replicates,subjects,trials,alphas):
    ds,bs=seeds(case,i,seed,replicates)
    d=simulate(case,ds,subjects=subjects,trials=trials);ep=blocks(d,20)
    s=d.arrays['states'][:,::5];out=[]
    for alpha in alphas:
        for mode in ('fitted','oracle'):
            rows,diag,_,_=oracle_test(ep,case['scenario'],alpha=alpha,replicates=replicates,seed=bs,mode=mode)
            out.append(dict(scenario=case['scenario'],dataset=i,trials=trials,alpha=alpha,mode=mode,data_seed=ds,bootstrap_seed=bs,empirical_return_fraction=float((s[:,2:]==s[:,:-2]).mean()),**endpoints(rows,diag)))
    return out


def quantiles(x):
    return dict(min=float(np.min(x)),p10=float(np.quantile(x,.1)),median=float(np.median(x)),p90=float(np.quantile(x,.9)),max=float(np.max(x))) if len(x) else dict(min=None,p10=None,median=None,p90=None,max=None)


def audit_config(ep,fs,end,bin_ms,alpha):
    nb,_=validate_schedule(ep,fs=fs,post_end_ms=end,bin_ms=bin_ms,alpha=alpha,replicates=19,seed=1)
    k,S,N=ep['k'],ep['n_subjects'],ep['n_trials'];st,ptr,tr,sub=[ep[x] for x in ('block_states','block_ptr','block_trial','trial_subject')]
    times=destination_bins(ep,fs,bin_ms,nb)
    C=kernel.trial_transition_counts(st,ptr,tr,times,N,nb,k,1);G=kernel.subject_transition_counts(C,sub,S)
    P=np.stack([kernel.probs_from_counts(g,alpha) for g in G]);counts=G.sum(axis=-1)
    # Full-data diagnostics are unweighted across subject/bin/origin cells in bins with any data for that subject.
    active=np.broadcast_to(counts.sum(axis=-1,keepdims=True)>0,counts.shape)
    full=counts[active];nonempty=full[full>0]
    prior=(k-1)*alpha
    # Held-out observed transitions only, never use held-out counts in training.
    held_n=0;fallback_n=0;empty_n=0;prior_mass=0.;loss=np.zeros(S);ns=np.zeros(S,dtype=np.int64);brier=0.
    for t in range(N):
        g=G[sub[t]]-C[t];r=g.sum(axis=-1);p=kernel.probs_from_counts(g,alpha);held=C[t].sum(axis=-1)
        n=int(held.sum());held_n+=n;ns[sub[t]]+=n
        empty_n+=int(held[r==0].sum());fallback_n+=int(held[r==0].sum()) if nb>1 else 0
        effective=r.copy()
        if nb>1:effective=np.where(r==0,g.sum(axis=(0,2))[None,:],r)
        prior_mass+=float((held*prior/(effective+prior)).sum())
        nz=C[t]>0;loss[sub[t]]-=float((C[t][nz]*np.log(p[nz])).sum())
        brier+=float((held*(1+(p*p).sum(axis=-1))-2*(C[t]*p).sum(axis=-1)).sum())
    require(held_n>0 and held_n==int(G.sum()),'No transitions or count mismatch')
    tag=dict(bin_ms=bin_ms if bin_ms is not None else 'stationary',alpha=alpha)
    info=dict(**tag,n_bins=nb,n_transitions=held_n,n_active_cells=len(full),n_empty_cells=int((full==0).sum()),empty_cell_fraction=float((full==0).mean()),**{'support_'+a:b for a,b in quantiles(full).items()},mean_prior_weight_nonempty=float((prior/(nonempty+prior)).mean()),loto_empty_origin_fraction=empty_n/held_n,loto_fallback_fraction=fallback_n/held_n,loto_effective_prior_weight=prior_mass/held_n,loto_logloss_transition_weighted=float(loss.sum()/held_n),loto_logloss_subject_equal=float((loss[ns>0]/ns[ns>0]).mean()),loto_brier_transition_weighted=brier/held_n,n_subjects_with_transitions=int((ns>0).sum()))
    curves=[]
    for b in range(nb):
        for i in range(k):
            supported=counts[:,b,i]>0;n=int(supported.sum());c=G[:,b,i,:].sum(axis=0);total=int(c.sum())
            for j in range(k):
                if i==j:continue
                raw=G[supported,b,i,j]/counts[supported,b,i] if n else np.array([])
                curves.append(dict(**tag,bin=b,start_ms=0 if bin_ms is None else b*bin_ms,end_ms=end if bin_ms is None else min(end,(b+1)*bin_ms),origin_zero=i,dest_zero=j,origin_one=i+1,dest_one=j+1,origin_count=total,pair_count=int(c[j]),subjects_with_origin=n,raw_pooled=float(c[j]/total) if total else None,raw_subject_equal=float(raw.mean()) if n else None,fitted_subject_equal=float(P[:,b,i,j].mean()),fitted_supported_subject_equal=float(P[supported,b,i,j].mean()) if n else None))
    O3,E3,O4,E4=kernel.analyse(st,ptr,tr,times,sub,S,k,nb,1,alpha)
    motifs=[]
    for L,O,E in [(3,O3,E3),(4,O4,E4)]:
        require(np.allclose(O.sum(axis=1),E.sum(axis=1),rtol=0,atol=1e-5),'Motif mass mismatch')
        T=kernel.tstat(O-E)
        for m in product(range(k),repeat=L):
            if any(a==b for a,b in zip(m,m[1:])):continue
            j=sum(v*k**(L-1-i) for i,v in enumerate(m));o=float(O[:,j].sum());e=float(E[:,j].sum());diff=O[:,j]-E[:,j]
            motifs.append(dict(**tag,length=L,motif_zero='→'.join(map(str,m)),motif_one='→'.join(str(v+1) for v in m),observed=o,expected=e,ratio=o/e if e else None,mean_subject_residual=float(diff.mean()),sd_subject_residual=float(diff.std(ddof=1)),t=float(T[j]) if abs(T[j])<1e8 else None,degenerate=bool(abs(T[j])>=1e8),n_subjects_observed=int((O[:,j]>0).sum())))
    return info,curves,motifs
