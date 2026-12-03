"""Experimental Gaussian kernel transition model; destination-onset smoothing.
All training counts exclude the entire held-out trial (including all its blocks).
The peak of the Gaussian is one, so alpha is in units of weighted transitions.
"""
from itertools import product
import numpy as np
from numba import njit
from ..data.trials import require
from . import _schedule_kernel as kernel
from .schedule import validate_schedule

DEFAULT_BANDWIDTHS = (None, 10., 20., 40., 80., 160.)
DEFAULT_ALPHAS = (.1, .5)


def candidates(bandwidths=DEFAULT_BANDWIDTHS, alphas=DEFAULT_ALPHAS):
    require(len(bandwidths)>0 and len(alphas)>0 and len(set(bandwidths))==len(bandwidths) and len(set(alphas))==len(alphas), 'Empty or duplicate candidates')
    require(all(b is None or np.isfinite(b) and b>=0 for b in bandwidths) and all(np.isfinite(a) and a>0 for a in alphas), 'Invalid bandwidth or alpha')
    # Deterministic tie break: prefer broader bandwidth, then larger alpha.
    return [(b,float(a)) for b in sorted(bandwidths,key=lambda b: np.inf if b is None else b,reverse=True) for a in sorted(alphas,reverse=True)]


def weights(grid_ms, bandwidth):
    if bandwidth is None:return np.ones((len(grid_ms),len(grid_ms)))
    if bandwidth==0:return np.eye(len(grid_ms))
    z=(grid_ms[:,None]-grid_ms[None,:])/bandwidth
    return np.where(np.abs(z)<=4.,np.exp(-.5*z*z),0.)


def prepare(ep,fs,end,replicates=19,seed=1):
    # Validate common block schema without allocating dense trial x grid counts.
    validate_schedule(ep,fs=fs,post_end_ms=end,bin_ms=None,alpha=.1,replicates=replicates,seed=seed)
    grid,idx=np.unique(ep['block_times'],return_inverse=True)
    n=len(grid);k=ep['k'];s=ep['n_subjects'];N=ep['n_trials']
    require(n<=1000 and 8*(3*s*n*k*k+20*n*n+replicates*(k**3+k**4))<=512*1024**2,'Smooth allocation safeguard exceeded')
    ptr=ep['block_ptr'];tr=ep['block_trial'];sub=ep['trial_subject']
    # Transition positions grouped by trial, excluding first episode of every block.
    pos=np.concatenate([np.arange(ptr[b]+1,ptr[b+1],dtype=np.int64) for b in range(len(tr))])
    sizes=np.bincount(tr,weights=np.diff(ptr)-1,minlength=N).astype(np.int64)
    offsets=np.r_[0,np.cumsum(sizes)]
    require(offsets[-1]==len(pos),'Transition offsets mismatch')
    return (grid*1000./fs,idx.astype(np.int64),pos,offsets,ptr,tr,sub,s,k)


@njit(cache=True)
def counts(st,idx,pos,offsets,sub,S,K,Q):
    g=np.zeros((S,Q,K,K),np.float64)
    for t in range(len(sub)):
        for p in pos[offsets[t]:offsets[t+1]]:
            g[sub[t],idx[p],st[p-1],st[p]]+=1.
    return g


@njit(cache=True)
def smooth_counts(g,W):
    S,Q,K,_=g.shape
    out=np.zeros_like(g)
    for s in range(S):
        for q in range(Q):
            for u in range(Q):
                w=W[q,u]
                if w>0:
                    for i in range(K):
                        for j in range(K):out[s,q,i,j]+=w*g[s,u,i,j]
    return out


@njit(cache=True)
def normalise(c, fallback, alpha):
    K=c.shape[0];P=np.zeros_like(c)
    for i in range(K):
        total=0.
        for j in range(K):
            if i!=j:total+=max(0.,c[i,j])
        use_fallback=total<=1e-10
        if use_fallback:
            total=0.
            for j in range(K):
                if i!=j:total+=max(0.,fallback[i,j])
        for j in range(K):
            if i!=j:P[i,j]=(max(0.,fallback[i,j] if use_fallback else c[i,j])+alpha)/(total+(K-1)*alpha)
    return P


@njit(cache=True)
def full_probs(g,sm,alpha):
    S,Q,K,_=g.shape;P=np.empty_like(sm)
    for s in range(S):
        fallback=g[s].sum(axis=0)
        for q in range(Q):P[s,q]=normalise(sm[s,q],fallback,alpha)
    return P


@njit(cache=True)
def loto(st,idx,pos,offsets,ptr,tr,sub,S,K,g,sm,W,alpha,with_motifs):
    Q=g.shape[1];P=np.zeros((Q,K,K));seen=np.full(Q,-1,np.int64)
    stationary=g.sum(axis=1)
    loss=np.zeros(S);n=np.zeros(S,np.int64);brier=np.zeros(S)
    O3=np.zeros((S,K**3 if with_motifs else 0));E3=np.zeros_like(O3)
    O4=np.zeros((S,K**4 if with_motifs else 0));E4=np.zeros_like(O4)
    block=0
    for t in range(len(sub)):
        s=sub[t];held=pos[offsets[t]:offsets[t+1]]
        fallback=stationary[s].copy()
        for p in held:fallback[st[p-1],st[p]]-=1.
        for p in held:
            q=idx[p]
            if seen[q]!=t:
                c=sm[s,q].copy()
                for r in held:c[st[r-1],st[r]]-=W[q,idx[r]]
                P[q]=normalise(c,fallback,alpha);seen[q]=t
            i=st[p-1];j=st[p];v=P[q,i,j]
            loss[s]-=np.log(v);n[s]+=1
            brier[s]+=1.+(P[q,i]*P[q,i]).sum()-2.*v
        if with_motifs:
            while block<len(tr) and tr[block]==t:
                lo,hi=ptr[block],ptr[block+1]
                for i in range(lo,hi-2):
                    a,b,c=st[i],st[i+1],st[i+2];O3[s,(a*K+b)*K+c]+=1.
                    p1=P[idx[i+1]];p2=P[idx[i+2]]
                    for j in range(K):
                        if j==a:continue
                        for d in range(K):
                            if d!=j:E3[s,(a*K+j)*K+d]+=p1[a,j]*p2[j,d]
                for i in range(lo,hi-3):
                    a,b,c,d=st[i],st[i+1],st[i+2],st[i+3];O4[s,((a*K+b)*K+c)*K+d]+=1.
                    p1=P[idx[i+1]];p2=P[idx[i+2]];p3=P[idx[i+3]]
                    for j in range(K):
                        if j==a:continue
                        for l in range(K):
                            if l==j:continue
                            v=p1[a,j]*p2[j,l]
                            for m in range(K):
                                if m!=l:E4[s,((a*K+j)*K+l)*K+m]+=v*p3[l,m]
                block+=1
    return loss,n,brier,O3,E3,O4,E4


class SmoothModel:
    def __init__(self,ep,*,fs,end,bandwidths=DEFAULT_BANDWIDTHS,alphas=DEFAULT_ALPHAS,replicates=19,seed=1):
        self.ep=ep;self.grid,self.idx,self.pos,self.offsets,self.ptr,self.tr,self.sub,self.S,self.K=prepare(ep,fs,end,replicates,seed)
        self.candidates=candidates(bandwidths,alphas)
        require(len(self.candidates)<=32,'At most 32 candidates')
        require(8*len(set(b for b,a in self.candidates))*len(self.grid)**2<=128*1024**2,'Weight allocation safeguard exceeded')
        self.W={b:weights(self.grid,b) for b,a in self.candidates}
        self.motifs={L:[m for m in product(range(self.K),repeat=L) if all(a!=b for a,b in zip(m,m[1:]))] for L in (3,4)}
        self.ix={L:np.array([sum(v*self.K**(L-1-j) for j,v in enumerate(m)) for m in self.motifs[L]]) for L in (3,4)}

    def fit(self,st):
        g=counts(st,self.idx,self.pos,self.offsets,self.sub,self.S,self.K,len(self.grid))
        best=None;best_loss=np.inf;rows=[];last=-1;sm=None;best_sm=None
        for i,(b,a) in enumerate(self.candidates):
            if b!=last:sm=smooth_counts(g,self.W[b]);last=b
            loss,n,brier,*_=loto(st,self.idx,self.pos,self.offsets,self.ptr,self.tr,self.sub,self.S,self.K,g,sm,self.W[b],a,False)
            valid=n>0;require(valid.any(),'No transition opportunities')
            score=float(np.mean(loss[valid]/n[valid]))
            rows.append(dict(candidate=i,bandwidth_ms=b if b is not None else 'stationary',alpha=a,logloss_subject_equal=score,logloss_transition_weighted=float(loss.sum()/n.sum()),brier_transition_weighted=float(brier.sum()/n.sum()),n_transitions=int(n.sum()),n_subjects=int(valid.sum())))
            if score<best_loss-1e-12:best=i;best_loss=score;best_sm=sm
        b,a=self.candidates[best]
        res=loto(st,self.idx,self.pos,self.offsets,self.ptr,self.tr,self.sub,self.S,self.K,g,best_sm,self.W[b],a,True)
        O3,E3,O4,E4=res[3:]
        for O,E in ((O3,E3),(O4,E4)):require(np.allclose(O.sum(1),E.sum(1),rtol=0,atol=1e-5),'Motif mass mismatch')
        return best,rows,(O3,E3,O4,E4),full_probs(g,best_sm,a)

    def statistic(self,arrays):
        return {3:kernel.tstat((arrays[0]-arrays[1])[:,self.ix[3]]),4:kernel.tstat((arrays[2]-arrays[3])[:,self.ix[4]])}

    def motif_rows(self,arrays,null=None):
        T=self.statistic(arrays);rows=[]
        for L,O,E in [(3,arrays[0],arrays[1]),(4,arrays[2],arrays[3])]:
            supported=O.sum()>0
            for j,m in enumerate(self.motifs[L]):
                c=self.ix[L][j];t=float(T[L][j]);o=float(O[:,c].sum());e=float(E[:,c].sum())
                r=dict(length=L,motif='→'.join(map(str,m)),motif_one='→'.join(str(v+1) for v in m),observed=o,expected=e,ratio=o/e if e else None,t=t if abs(t)<1e8 else None,degenerate_statistic=abs(t)>=1e8,has_length_opportunities=bool(supported))
                if null is not None:
                    boot=null[L];r['p_maxT_enrichment']=(1+int(np.sum(boot.max(1)>=t)))/(len(boot)+1) if supported and abs(t)<1e8 else None
                rows.append(r)
        return rows

    def bootstrap(self,*,replicates,seed,oracle=None):
        require(isinstance(replicates,int) and 19<=replicates<=100000 and isinstance(seed,int) and 0<=seed<=2**32-1-10007*(replicates-1),'Invalid bootstrap settings')
        st=self.ep['block_states'];best,losses,arrays,P=self.fit(st)
        if oracle is not None:
            require(oracle.shape==P.shape and np.all(np.isfinite(oracle)) and np.all(oracle>=0) and np.allclose(oracle.sum(-1),1) and np.all(np.diagonal(oracle,axis1=-2,axis2=-1)==0),'Invalid oracle probabilities');P=oracle
        null={L:np.empty((replicates,len(self.ix[L]))) for L in (3,4)};chosen=np.zeros(len(self.candidates),dtype=int)
        for i in range(replicates):
            sim=kernel.generate_episode_states(st,self.ptr,self.ep['block_subject'],self.idx,P,1,seed+10007*i)
            si,_,arr,_=self.fit(sim);chosen[si]+=1
            for L,t in self.statistic(arr).items():null[L][i]=t
        diag=dict(selected_candidate=best,selected_bandwidth_ms=losses[best]['bandwidth_ms'],selected_alpha=losses[best]['alpha'],selected_logloss=losses[best]['logloss_subject_equal'],surrogate_selection_counts=chosen.tolist(),degenerate_null_statistics={str(L):int((np.abs(null[L])>=1e8).sum()) for L in (3,4)})
        return self.motif_rows(arrays,null),diag,null
