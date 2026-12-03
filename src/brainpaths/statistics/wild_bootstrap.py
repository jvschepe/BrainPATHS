"""Historical participant-level HC3 wild bootstrap; shared participant weights."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from .regression import design
from .multiplicity import need

def hc3_score(q,y,x,term,ids):
    """HC3 influence contributions divided by HC3 standard error; zero for missing IDs."""
    z,X,Y=design(q,y,x)
    need(z.study_code.is_unique,'Duplicate subject in regression')
    f=sm.OLS(Y,X).fit(cov_type='HC3',use_t=True); j=x.index(term)+1
    h=f.get_influence().hat_matrix_diag
    need(np.max(h)<1-1e-10 and np.isfinite(f.tvalues[j]) and f.bse[j]>0,'Invalid HC3 test')
    a=np.linalg.pinv(X)[j,:]*f.resid/(1-h)
    need(np.isclose(np.linalg.norm(a),f.bse[j],rtol=1e-7,atol=1e-10),'HC3 influence mismatch')
    s=pd.Series(a/f.bse[j],index=z.study_code).reindex(ids,fill_value=0).to_numpy()
    return dict(n=len(z),estimate=f.params[j],ci_low=f.conf_int()[j,0],ci_high=f.conf_int()[j,1],p=f.pvalues[j],t=f.tvalues[j]),s


def wild_t(q,y,x,term,ids,weights):
    """Unrestricted fitted model residuals; leverage-adjusted, centred bootstrap t.

    Refit the perturbation Y*=e/(1-h)*w, equivalent to adding it to X beta_hat
    and subtracting the original coefficient. Recompute HC3 SE for each draw.
    """
    z,X,Y=design(q,y,x); P=np.linalg.pinv(X); h=np.sum(X*P.T,axis=1); j=x.index(term)+1
    e=Y-X@(P@Y); lookup=pd.Index(ids).get_indexer(z.study_code); need(np.all(lookup>=0),'Unknown participant')
    out=np.empty(len(weights)); a=P[j]/(1-h)
    for i in range(0,len(weights),1024):
        W=weights[i:i+1024,lookup]*(e/(1-h)); beta=W@P.T; resid=W-beta@X.T
        se=np.linalg.norm(resid*a,axis=1); need(np.all(np.isfinite(se)&(se>0)),'Undefined bootstrap HC3 SE')
        out[i:i+len(W)]=beta[:,j]/se
    return out
