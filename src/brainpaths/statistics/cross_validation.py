"""Historical fixed-feature paired CV and participant bootstrap (not external validation)."""
import numpy as np
from sklearn.model_selection import KFold
from .regression import ols_r2

def cv_boot(z,base,metric,nboot,repeats,seed):
    """Fixed sorted IDs, identical splits within a complete-case cohort. No model selection."""
    z=z.sort_values('study_code'); X=np.column_stack([np.ones(len(z)),z[base].to_numpy(float)]); W=np.column_stack([X,z[metric].to_numpy(float)]); y=z.sdmt.to_numpy(float)
    n=len(z); rng=np.random.default_rng(seed); r0,r1=ols_r2(X,y),ols_r2(W,y); delta=[]
    for _ in range(nboot):
        ii=rng.integers(0,n,n); d=ols_r2(W[ii],y[ii])-ols_r2(X[ii],y[ii]);
        if np.isfinite(d): delta.append(d)
    cv=[]
    for rep in range(repeats):
        pred0=np.full(n,np.nan); pred1=pred0.copy()
        for train,test in KFold(5,shuffle=True,random_state=seed+rep).split(X):
            if np.linalg.matrix_rank(W[train])<W.shape[1]: break
            pred0[test]=X[test]@np.linalg.lstsq(X[train],y[train],rcond=None)[0]; pred1[test]=W[test]@np.linalg.lstsq(W[train],y[train],rcond=None)[0]
        if not np.isfinite(pred1).all(): continue
        ss=np.sum((y-y.mean())**2); e0=y-pred0; e1=y-pred1
        cv.append([1-np.sum(e0**2)/ss,1-np.sum(e1**2)/ss,np.sqrt(np.mean(e0**2)),np.sqrt(np.mean(e1**2)),np.mean(abs(e0)),np.mean(abs(e1))])
    arr=np.array(cv); out=dict(n=n,r2_base=r0,r2_added=r1,delta_r2=r1-r0,bootstrap_valid=len(delta),bootstrap_requested=nboot,cv_valid=len(cv),cv_requested=repeats)
    if delta: out.update(bootstrap_low=np.quantile(delta,.025),bootstrap_high=np.quantile(delta,.975))
    if cv:
        for i,col in enumerate(('cv_r2_base','cv_r2_added','cv_rmse_base','cv_rmse_added','cv_mae_base','cv_mae_added')): out[col]=arr[:,i].mean()
        out.update(cv_delta_r2=np.mean(arr[:,1]-arr[:,0]),cv_improved_rmse_fraction=np.mean(arr[:,3]<arr[:,2]))
    return out
