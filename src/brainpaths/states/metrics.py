"""Reference-compatible fixed-window state metrics.

Pool additive counts within each participant before taking ratios. All units,
threshold definitions, column names and one-based export labels match the
historical MS pipeline at 250 Hz. Sampling rate is configurable for new work.
"""
import numpy as np
from .episodes import encode, positive_int, THRESHOLDS
from .transitions import adjacent_counts, div, incoming, transition_rows

FIELDS=['samples','sustained_samples','visits','prevalent','revisits','entries','visit_samples','complete_visits','complete_samples','gaps','gap_samples','exit_risk_samples','exits','left_censored','right_censored']
METRICS=['sustained_occupancy_pp','prevalence_pp','visits_per_trial','revisits_per_trial','entries_per_trial','mean_clipped_ms','mean_complete_ms','mean_gap_ms','exit_probability_pp','incoming_probability_pp']


def trial_metrics(x,k,minimum,*,boundary_after=None):
    """Additive per-state metrics and directed counts for one window.

    Clipped qualifying visits count even at window edges. True entries/exits
    depend on the qualifying episode, not on whether its neighbour qualifies.
    Gaps are measured between successive qualifying visits of the same state.
    """
    minimum = positive_int(minimum, 'minimum')
    x = np.asarray(x)
    start,end,label=encode(x,k,boundary_after=boundary_after)
    dur=end-start
    q=dur>=minimum
    complete=(start>0)&(end<len(x))
    def count(mask):
        return np.bincount(label[mask],minlength=k).astype(float)
    def sums(mask,w):
        return np.bincount(label[mask],weights=w[mask],minlength=k)
    n=count(q)
    g=np.zeros(k); gd=np.zeros(k)
    for s in np.unique(label[q]):
        a=np.flatnonzero(q&(label==s))
        g[s]=len(a)-1
        gd[s]=np.sum(start[a[1:]]-end[a[:-1]])
    f=np.stack([np.bincount(x.astype(np.int64),minlength=k),sums(q,dur),n,n>0,
        np.maximum(n-1,0),count(q&(start>0)),sums(q,dur),count(q&complete),
        sums(q&complete,dur),g,gd,sums(q,dur-(end==len(x))),count(q&(end<len(x))),
        count(q&(start==0)),count(q&(end==len(x)))],axis=1)
    return f, adjacent_counts(label,dur,k,minimum)


def summarise(f,tr,n_trials,n_samples,min_opportunities=5,*,sampling_hz=250):
    """Convert participant-pooled counts to historical metrics and transition rows."""
    positive_int(n_trials, 'n_trials'); positive_int(n_samples, 'n_samples')
    if not np.isfinite(sampling_hz) or sampling_hz <= 0:
        raise ValueError('Invalid sampling rate')
    f, tr = np.asarray(f), np.asarray(tr)
    transitions = transition_rows(tr,min_opportunities)
    if (f.shape != (len(tr),len(FIELDS)) or not np.isfinite(f).all() or (f<0).any()
        or f[:,0].sum()!=n_samples or np.any(f[:,1]>f[:,0])):
        raise ValueError('Invalid pooled state counts or exposure')
    ms=1000/sampling_hz
    vals=[]
    for s,row in enumerate(f):
        a=dict(zip(FIELDS,row))
        prob, inc, den = incoming(tr,s,min_opportunities)
        vals.append(dict(state=s+1,**a,n_trials=n_trials,n_samples=n_samples,
            occupancy_pp=100*a['samples']/n_samples,sustained_occupancy_pp=100*a['sustained_samples']/n_samples,
            prevalence_pp=100*a['prevalent']/n_trials,visits_per_trial=a['visits']/n_trials,
            revisits_per_trial=a['revisits']/n_trials,entries_per_trial=a['entries']/n_trials,
            visits_per_second=sampling_hz*a['visits']/n_samples,
            mean_clipped_ms=ms*div(a['visit_samples'],a['visits']),
            mean_complete_ms=ms*div(a['complete_samples'],a['complete_visits']),
            mean_gap_ms=ms*div(a['gap_samples'],a['gaps']),
            exit_probability_pp=100*div(a['exits'],a['exit_risk_samples']),
            incoming_probability_pp=prob,incoming_n=inc,incoming_den=den))
    return vals,transitions


def aggregate(run,t,hard,representation,window,keep,min_trials,min_opportunities,*,
              thresholds=None,sampling_hz=250,boundary_after=None):
    """Historical participant table interface; one independent window per row.

    Excluded rows can contain sentinel labels. Included rows must have consistent
    metadata and contain no supplied boundary flags. The historical study_code
    integer export is retained; general participant identifiers are future work.
    """
    k=positive_int(run['k'],'k'); positive_int(min_trials,'min_trials')
    positive_int(min_opportunities,'min_opportunities')
    hard,keep=np.asarray(hard),np.asarray(keep)
    if hard.ndim!=2 or hard.shape[1]==0 or len(t)!=len(hard) or keep.shape!=(len(t),) or keep.dtype.kind!='b':
        raise ValueError('Invalid trial array, metadata or selection mask')
    if not np.isfinite(sampling_hz) or sampling_hz<=0:
        raise ValueError('Invalid sampling rate')
    if thresholds is None:
        if sampling_hz!=250:
            raise ValueError('Supply explicit ms-to-sample thresholds for non-reference sampling')
        thresholds=THRESHOLDS
    for threshold, minimum in thresholds.items():
        if not np.isfinite(threshold) or threshold<0:
            raise ValueError('Invalid threshold label')
        positive_int(minimum,'minimum')
    if boundary_after is not None:
        boundary_after=np.asarray(boundary_after)
        if (boundary_after.shape!=(len(hard),hard.shape[1]-1) or boundary_after.dtype.kind!='b'
            or boundary_after[keep].any()):
            raise ValueError('Selected window crosses a boundary or invalid mask')
    metrics=[]; transitions=[]; sids=t.study_code.to_numpy(); group=t.group.to_numpy(); ntime=hard.shape[1]
    for sid in np.unique(sids[keep]):
        ii=np.flatnonzero(keep&(sids==sid)); n=len(ii)
        if n<min_trials: continue
        if len(set(group[ii]))!=1:
            raise ValueError('Inconsistent participant group')
        for threshold,minimum in thresholds.items():
            f=np.zeros((k,len(FIELDS))); tr=np.zeros((k,k),int)
            for i in ii:
                x,y=trial_metrics(hard[i],k,minimum); f+=x; tr+=y
            vv,tt=summarise(f,tr,n,n*ntime,min_opportunities,sampling_hz=sampling_hz)
            common=dict(run=run['name'],representation=representation,window=window,threshold_ms=threshold,study_code=int(sid),group=group[ii[0]])
            metrics.extend(dict(**common,**v) for v in vv)
            transitions.extend(dict(**common,**v) for v in tt)
    return metrics,transitions
