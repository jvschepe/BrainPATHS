"""Historical participant-level HC3 OLS; outcome-specific complete cases."""
import numpy as np
import statsmodels.api as sm

def design(q,y,x):
    z=q.dropna(subset=[y]+x).copy(); Y=z[y].to_numpy(float); X=np.column_stack([np.ones(len(z)),z[x].to_numpy(float)])
    if len(z)<15 or len(z)-X.shape[1]<10 or not np.isfinite(X).all() or not np.isfinite(Y).all() or np.linalg.matrix_rank(X)!=X.shape[1] or np.ptp(Y)==0: raise ValueError('insufficient, constant or rank deficient')
    return z,X,Y


def fit(q,y,x,term):
    out=dict(n=int(q.dropna(subset=[y]+x).shape[0]),status='ok',estimate=np.nan,ci_low=np.nan,ci_high=np.nan,p=np.nan,r2=np.nan)
    try:
        z,X,Y=design(q,y,x); f=sm.OLS(Y,X).fit(cov_type='HC3',use_t=True); i=x.index(term)+1
        if np.max(f.get_influence().hat_matrix_diag)>=1-1e-10 or not np.isfinite(f.pvalues[i]): raise ValueError('invalid robust inference')
        out.update(n=len(z),estimate=f.params[i],ci_low=f.conf_int()[i,0],ci_high=f.conf_int()[i,1],p=f.pvalues[i],r2=f.rsquared)
        if 'MS' in z: out.update(n_HC=int(z.MS.eq(0).sum()),n_MS=int(z.MS.eq(1).sum()))
    except (ValueError,np.linalg.LinAlgError) as e: out['status']=str(e)
    return out


def ols_r2(X,y):
    if np.linalg.matrix_rank(X)!=X.shape[1] or np.ptp(y)==0: return np.nan
    pred=X@np.linalg.lstsq(X,y,rcond=None)[0]; return 1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
