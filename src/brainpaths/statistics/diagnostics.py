"""Non-invasive diagnostic details; deliberately separate from historical fits."""
import numpy as np


def diagnose_design(q, y, x):
    """Report all relevant design problems without changing the historical estimand.

    Group counts are for the complete-case fitted sample, not the available outcome.
    No participant identifiers or row-level data are returned.
    """
    z = q.dropna(subset=[y]+x)
    Y = z[y].to_numpy(float)
    X = np.column_stack([np.ones(len(z)), z[x].to_numpy(float)])
    n, p = X.shape
    issues = []
    if n < 15: issues.append('insufficient_n')
    if n-p < 10: issues.append('insufficient_residual_df')
    finite = np.isfinite(X).all() and np.isfinite(Y).all()
    if not finite: issues.append('nonfinite_design_or_outcome')
    if n and finite:
        if np.ptp(Y)==0: issues.append('constant_outcome')
        if np.linalg.matrix_rank(X)!=p: issues.append('rank_deficient')
        elif np.max(np.sum(X*np.linalg.pinv(X).T,axis=1))>=1-1e-10:
            issues.append('unit_leverage')
    out = dict(n=n, n_parameters=p, issues=issues)
    if 'MS' in z:
        out.update(n_HC=int(z.MS.eq(0).sum()), n_MS=int(z.MS.eq(1).sum()))
        if 'MS' in x and min(out['n_HC'],out['n_MS'])<5:
            issues.append('too_few_complete_cases_per_group')
    return out
