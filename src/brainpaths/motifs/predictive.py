"""Experimental nested trial CV for partial pooling and second-order prediction.
No inferential p-values. All models use identical eligible triple opportunities.
"""
from itertools import product
import numpy as np
from ..data.trials import require
from .schedule import validate_schedule
from .smooth import weights


def opportunities(ep, fs, end):
    validate_schedule(ep, fs=fs, post_end_ms=end, bin_ms=None, alpha=.1, replicates=19, seed=1)
    pos=np.concatenate([np.arange(lo+2,hi,dtype=np.int64) for lo,hi in zip(ep['block_ptr'][:-1],ep['block_ptr'][1:])])
    trial=np.repeat(ep['block_trial'], np.maximum(0,np.diff(ep['block_ptr'])-2))
    grid,q=np.unique(ep['block_times'][pos],return_inverse=True)
    st=ep['block_states'];sub=ep['trial_subject'][trial]
    return grid*1000./fs, np.column_stack((trial,sub,q,st[pos-2],st[pos-1],st[pos])).astype(np.int64)


def split_trials(sub, eligible, folds, seed):
    """Split entire trials within subject; -1 denotes excluded trials."""
    rng=np.random.default_rng(seed);labels=np.full(len(sub),-1,dtype=int)
    for s in np.unique(sub):
        idx=np.flatnonzero((sub==s)&eligible)
        require(len(idx)>=folds,'Not enough eligible trials per subject for nested CV')
        labels[rng.permutation(idx)]=np.arange(len(idx))%folds
    return labels


def second_probabilities(second, base, shrinkage):
    """Shrink history-specific row towards matched first-order probabilities."""
    if shrinkage is None:return base
    return (second+shrinkage*base)/(second.sum(-1,keepdims=True)+shrinkage)


class Predictor:
    def __init__(self,ep,*,fs,end,groups=None,bandwidths=(None,40.,80.,160.),pools=(0.,10.,40.),shrinkages=(None,5.,20.,80.),alpha=.1):
        self.ep=ep;self.grid,self.obs=opportunities(ep,fs,end);self.S=ep['n_subjects'];self.K=ep['k'];self.Q=len(self.grid)
        require(8*(5*self.S*self.Q*self.K**3+len(bandwidths)*self.Q**2)<512*1024**2,'Predictive allocation safeguard exceeded')
        require(len(bandwidths)>0 and len(set(bandwidths))==len(bandwidths) and all(b is None or np.isfinite(b) and b>=0 for b in bandwidths),'Invalid bandwidths')
        require(len(set(pools))==len(pools) and 0 in pools and any(p>0 for p in pools) and all(np.isfinite(p) and p>=0 for p in pools),'Include zero and positive pooling strengths')
        require(len(set(shrinkages))==len(shrinkages) and None in shrinkages and any(x is not None for x in shrinkages) and all(x is None or np.isfinite(x) and x>0 for x in shrinkages),'Include no-memory limit and finite positive shrinkage')
        require(np.isfinite(alpha) and alpha>0,'Invalid alpha')
        self.candidates=list(product(bandwidths,pools));self.shrinkages=tuple(shrinkages);self.alpha=alpha
        self.W={b:weights(self.grid,b) for b in bandwidths};self.groups=np.zeros(self.S,int) if groups is None else np.asarray(groups)
        require(self.groups.shape==(self.S,),'Expected one group per participant')
        require(all(np.sum(self.groups==g)>=2 for g in np.unique(self.groups)),'Pooling requires at least two participants per group')
        self.eligible=np.zeros(ep['n_trials'],bool);self.eligible[self.obs[:,0]]=True
        require(np.all(np.bincount(self.obs[:,1],minlength=self.S)>0),'Each subject must have eligible triples')

    def _smooth(self,a,b):
        # Flatten state axes. W has peak 1, same convention as smooth.py.
        return (self.W[b] @ a.reshape(self.S,self.Q,-1)).reshape(a.shape)

    def evaluate(self,train,test):
        """Candidate losses per subject. Neither held-out outcomes nor histories enter training counts."""
        require(train.shape==test.shape==self.eligible.shape and train.dtype.kind==test.dtype.kind=='b' and not np.any(train&test),'Train/test overlap or invalid masks')
        tr=self.obs[train[self.obs[:,0]]];te=self.obs[test[self.obs[:,0]]]
        require(len(tr)>0 and len(te)>0,'Empty transition set')
        _,s,q,p,i,j=tr.T
        c=np.zeros((self.S,self.Q,self.K,self.K,self.K),float);np.add.at(c,(s,q,p,i,j),1.)
        _,s,q,p,i,j=te.T; n=np.bincount(s,minlength=self.S)
        require(np.all(n>0),'Each subject needs held-out triples')
        first=np.empty((len(self.candidates),self.S));second=np.empty((len(self.candidates),len(self.shrinkages),self.S))
        last=object()
        for z,(b,pool) in enumerate(self.candidates):
            if b!=last:
                sm=self._smooth(c,b);base=sm.sum(axis=2);pop=np.empty_like(base)
                for g in np.unique(self.groups):
                    mask=self.groups==g;pop[mask]=np.maximum(0.,base[mask].sum(0)-base[mask])
                own=base[s,q,i];others=pop[s,q,i];hist=sm[s,q,p,i];last=b
            # Rows of gathered probabilities: current-state diagonal structural zero.
            off=1-np.eye(self.K)[i];prior=(others+self.alpha*off)/(others.sum(-1,keepdims=True)+(self.K-1)*self.alpha)
            pred=(own+self.alpha*off+pool*prior)/(own.sum(-1,keepdims=True)+(self.K-1)*self.alpha+pool)
            v=pred[np.arange(len(te)),j];first[z]=np.bincount(s,weights=-np.log(v),minlength=self.S)
            for m,sh in enumerate(self.shrinkages):
                pv=second_probabilities(hist,pred,sh)[np.arange(len(te)),j]
                second[z,m]=np.bincount(s,weights=-np.log(pv),minlength=self.S)
        return first,second,n

    def nested(self,*,outer=5,inner=3,seed=42):
        require(isinstance(outer,int) and isinstance(inner,int) and outer>=2 and inner>=2,'Need at least two folds')
        sub=self.ep['trial_subject'];o=split_trials(sub,self.eligible,outer,seed)
        # All comparisons are paired, tested on identical outer folds.
        total=np.zeros((3,self.S));n_all=np.zeros(self.S,int);rows=[]
        for fold in range(outer):
            train=(o>=0)&(o!=fold);test=o==fold
            labels=split_trials(sub,train,inner,seed+1009*(fold+1));a=0.;b=0.;n=0
            for f in range(inner):
                a0,b0,n0=self.evaluate((labels>=0)&(labels!=f),labels==f);a=a+a0;b=b+b0;n=n+n0
            mean=(a/n).mean(-1);unpooled=[z for z,(_,p) in enumerate(self.candidates) if p==0];pooled=[z for z,(_,p) in enumerate(self.candidates) if p>0]
            u=min(unpooled,key=lambda z:mean[z]);v=min(pooled,key=lambda z:mean[z]);best=min((u,v),key=lambda z:mean[z])
            mem=int(np.argmin((b[best]/n).mean(-1)))
            a1,b1,n1=self.evaluate(train,test);sel=np.array([a1[u],a1[best],b1[best,mem]])
            total+=sel;n_all+=n1
            h0,p0=self.candidates[u];h,p=self.candidates[best]
            rows.append(dict(fold=fold,n_opportunities=int(n1.sum()),unpooled_bandwidth=h0 if h0 is not None else 'stationary',selected_bandwidth=h if h is not None else 'stationary',selected_pooling=p,selected_memory_shrinkage=self.shrinkages[mem] if self.shrinkages[mem] is not None else 'no_memory',unpooled_logloss=float((sel[0]/n1).mean()),first_logloss=float((sel[1]/n1).mean()),second_logloss=float((sel[2]/n1).mean())))
        require(n_all.sum()==len(self.obs),'Outer test opportunities lost or duplicated')
        loss=total/n_all;delta=loss[1]-loss[2];pool_delta=loss[0]-loss[1]
        return rows,dict(n_subjects=self.S,n_opportunities=int(n_all.sum()),unpooled_logloss=float(loss[0].mean()),first_logloss=float(loss[1].mean()),second_logloss=float(loss[2].mean()),pooling_gain=float(pool_delta.mean()),memory_gain=float(delta.mean()),median_memory_gain=float(np.median(delta)),fraction_subjects_positive=float((delta>0).mean()))
