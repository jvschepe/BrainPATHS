"""Historical planned-family Holm/BH and joint wild-bootstrap corrections."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

def need(ok, msg):
    if not ok: raise ValueError(msg)

def correct(df,keys):
    """Conservative Holm across every planned row; failed/undefined tests count as p=1."""
    df=df.copy(); df['p_holm']=np.nan; df['family_size']=0
    for _,q in df.groupby(keys,dropna=False,sort=False):
        ok=q.p.notna(); p=q.p.fillna(1).to_numpy(); adj=multipletests(p,method='holm')[1]; df.loc[q.index,'family_size']=len(q); df.loc[q.index[ok],'p_holm']=adj[ok.to_numpy()]
    return df


def adjust(d,keys):
    d=d.copy(); d['p_bh']=np.nan
    for _,q in d.groupby(keys,dropna=False,sort=False):
        if not q.family_size.eq(len(q)).all(): raise ValueError('Original family size mismatch')
        ok=q.p.notna().to_numpy(); p=q.p.fillna(1).to_numpy(float)
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid p values')
        order=np.argsort(p); ranks=np.arange(1,len(p)+1); h=np.empty(len(p)); b=np.empty(len(p)); h[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-ranks+1))); b[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/ranks)[::-1])[::-1])
        if not np.allclose(q.p_holm.to_numpy()[ok],h[ok],atol=1e-10,rtol=1e-8): raise ValueError('Cannot reproduce original Holm family')
        d.loc[q.index[ok],'p_bh']=b[ok]
    return d


def stepdown(t,boot):
    """Two-sided single-step and Romano-Wolf step-down, +1 Monte Carlo adjustment."""
    t=np.abs(np.asarray(t)); b=np.abs(np.asarray(boot)); need(b.ndim==2 and b.shape[1]==len(t) and len(b)>0,'Bad bootstrap matrix')
    order=np.argsort(-t,kind='stable'); B=len(b)
    remain=np.maximum.accumulate(b[:,order][:,::-1],axis=1)[:,::-1]
    raw=(1+(remain>=t[order]).sum(axis=0))/(B+1)
    rw=np.empty(len(t)); rw[order]=np.maximum.accumulate(raw)
    single=(1+(b.max(axis=1)[:,None]>=t).sum(axis=0))/(B+1)
    return rw,single


def family(rows, draws, weights):
    df=pd.DataFrame(rows); df['family_size_rw']=len(df); df['p_rw']=np.nan; df['p_maxT']=np.nan; df['p_holm_joint']=np.nan; df['p_bh_joint']=np.nan
    ok=np.flatnonzero(df.p.notna().to_numpy()); df['estimable_family_size']=len(ok)
    if len(ok):
        boot=np.column_stack([draws[i] for i in ok])
        need(len(boot)==len(weights) and np.isfinite(boot).all(),'Invalid bootstrap statistics')
        rw,single=stepdown(df.loc[ok,'t'].to_numpy(),boot)
        df.loc[ok,'p_rw']=rw; df.loc[ok,'p_maxT']=single
        for method,col in [('holm','p_holm_joint'),('fdr_bh','p_bh_joint')]:
            df.loc[ok,col]=multipletests(df.p.fillna(1).to_numpy(),method=method)[1][ok]
    return df
