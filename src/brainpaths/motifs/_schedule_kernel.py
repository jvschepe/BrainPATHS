"""Numerical kernels copied unchanged from archived Paper 1 source.
Source SHA-256:
52_l34_post_markov_null.py: 631ed1b36b7575bc067bb9326f263feb33f893e88a286d65ad64985fbc0fc934
paper1_episode_core.py: 5f8ac8e0a0022c1d066be0249f6db4c5db7dab6bb062b4b90ca225c6d66d376d
"""
import numpy as np
from numba import njit

@njit(cache=True)
def trial_transition_counts(states,ptr,bt,btimes,n_trials,nbins,k,width):
    out=np.zeros((n_trials,nbins,k,k),np.int32)
    for b in range(len(bt)):
        trial=bt[b]
        for p in range(ptr[b]+1,ptr[b+1]):
            i=states[p-1];j=states[p]
            if i==j:continue
            bi=0 if nbins==1 else min(nbins-1,btimes[p]//width)
            out[trial,bi,i,j]+=1
    return out

@njit(cache=True)
def subject_transition_counts(C,sub,nsub):
    S=np.zeros((nsub,C.shape[1],C.shape[2],C.shape[3]),np.int32)
    for tr in range(len(sub)):S[sub[tr]]+=C[tr]
    return S

@njit(cache=True)
def probs_from_counts(C,alpha):
    # C [n_bins,k,k] -> P [n_bins,k,k], per-origin time-bin fallback to stationary row.
    nb,k,_=C.shape
    P=np.zeros((nb,k,k),np.float64)
    for bi in range(nb):
        for a in range(k):
            count=0.
            for d in range(k):
                if d!=a:count+=C[bi,a,d]
            if count==0 and nb>1:
                for j in range(nb):
                    for d in range(k):
                        if d!=a:count+=C[j,a,d]
                for d in range(k):
                    if d!=a:
                        count_d=0
                        for j in range(nb):count_d+=C[j,a,d]
                        P[bi,a,d]=(count_d+alpha)/(count+(k-1)*alpha)
            else:
                for d in range(k):
                    if d!=a:P[bi,a,d]=(C[bi,a,d]+alpha)/(count+(k-1)*alpha)
    return P

@njit(cache=True)
def generate_episode_states(orig,ptr,blocksub,btimes,Pgen,width,seed):
    np.random.seed(seed)
    out=orig.copy()
    nb=Pgen.shape[1];k=Pgen.shape[2]
    for b in range(len(blocksub)):
        subj=blocksub[b]
        for i in range(ptr[b]+1,ptr[b+1]):
            current=out[i-1]
            bi=0 if nb==1 else min(nb-1,btimes[i]//width)
            u=np.random.random();acc=0.;last=k-1
            for dest in range(k):
                acc+=Pgen[subj,bi,current,dest]
                if u<=acc:
                    last=dest;break
            out[i]=last
    return out

@njit(cache=True)
def analyse(states,ptr,blocktrial,btimes,sub,S,K,nbins,width,alpha):
    N=len(sub)
    per_trial=trial_transition_counts(states,ptr,blocktrial,btimes,N,nbins,K,width)
    group=subject_transition_counts(per_trial,sub,S)
    # Dense base-K encoded arrays; output selects only adjacent-distinct combinations.
    O3=np.zeros((S,K**3),np.float64);E3=np.zeros_like(O3)
    O4=np.zeros((S,K**4),np.float64);E4=np.zeros_like(O4)
    block_ix=0
    for tr in range(N):
        si=sub[tr]
        C=(group[si]-per_trial[tr]).astype(np.int32)
        P=probs_from_counts(C,alpha)
        while block_ix<len(blocktrial) and blocktrial[block_ix]==tr:
            lo=ptr[block_ix];hi=ptr[block_ix+1]
            for i in range(lo,hi-2):
                a=int(states[i]);b=int(states[i+1]);c=int(states[i+2])
                code3=(a*K+b)*K+c
                O3[si,code3]+=1.
                t1=0 if nbins==1 else min(nbins-1,btimes[i+1]//width)
                t2=0 if nbins==1 else min(nbins-1,btimes[i+2]//width)
                for j in range(K):
                    if j==a:continue
                    p1=P[t1,a,j]
                    for d in range(K):
                        if d==j:continue
                        E3[si,(a*K+j)*K+d]+=p1*P[t2,j,d]
            for i in range(lo,hi-3):
                a=int(states[i]);b=int(states[i+1]);c=int(states[i+2]);d=int(states[i+3])
                code4=((a*K+b)*K+c)*K+d
                O4[si,code4]+=1.
                t1=0 if nbins==1 else min(nbins-1,btimes[i+1]//width)
                t2=0 if nbins==1 else min(nbins-1,btimes[i+2]//width)
                t3=0 if nbins==1 else min(nbins-1,btimes[i+3]//width)
                for j in range(K):
                    if j==a:continue
                    p1=P[t1,a,j]
                    for l in range(K):
                        if l==j:continue
                        p12=p1*P[t2,j,l]
                        for m in range(K):
                            if m==l:continue
                            E4[si,((a*K+j)*K+l)*K+m]+=p12*P[t3,l,m]
            block_ix+=1
    return O3,E3,O4,E4


@njit(cache=True)
def tstat(D):
    S,M=D.shape
    out=np.zeros(M,dtype=np.float64)
    for m in range(M):
        mean=0.
        for s in range(S):mean+=D[s,m]
        mean/=S
        v=0.
        for s in range(S):v+=(D[s,m]-mean)**2
        if S>1:v/=(S-1)
        if v>1e-16:out[m]=mean/np.sqrt(v/S)
        elif abs(mean)>1e-12:out[m]=np.sign(mean)*1e8 # flag degenerate, no fake p from arbitrary epsilon
    return out


