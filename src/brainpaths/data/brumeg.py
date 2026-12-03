"""Explicit adapter from script-50 NPZ + metadata; no historical hashes required."""
import csv
import numpy as np
from .trials import TrialDataset, require


def from_script50(npz, metadata, *, k, decoder, include_posterior=False):
    require(decoder in {'viterbi','argmax'},'Specify viterbi or argmax')
    with open(metadata,newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    require(bool(rows),'Empty metadata')
    require(isinstance(k,int) and not isinstance(k,bool) and 2<=k<=32767,'Invalid K')
    with np.load(npz,allow_pickle=False) as z:
        for field,column in [('hmm_subject','subject'),('original_trial','trial'),('study_code','study_code')]:
            require(z[field].dtype.kind in 'iu' and np.array_equal(z[field],np.array([int(r[column]) for r in rows])),f'Metadata mismatch: {field}')
        v=z['sample_valid'];raw=z[decoder]
        require(raw.dtype.kind in 'iu' and v.dtype.kind=='b' and raw.shape==v.shape,'Invalid legacy states/mask')
        require(np.all((raw[v]>=0)&(raw[v]<k)),'Invalid legacy state label')
        x=raw.astype(np.int32);x[~v]=-1
        ids=z['hmm_subject'];require(np.all(ids>=0),'Negative subject identifier')
        width=max(len(str(int(s))) for s in ids)
        subject_ids=np.array([str(int(s)).zfill(width) for s in ids])
        a=dict(schema_version=np.array(1),sampling_hz=np.array(250.),n_states=np.array(k),decoder=np.array(decoder),
               subject_id=subject_ids,trial_id=z['original_trial'].astype(str),time_ms=z['time_ms'],
               states=x,sample_valid=v,boundary_after=z['boundary_after'],baseline_usable=z['baseline_usable'])
        require(np.array_equal(a['time_ms'],np.arange(-500,704,4)),'Not canonical script-50 grid')
        if 'baseline_usable' in rows[0]:
            flags=[r['baseline_usable'].strip().lower() for r in rows]
            require(all(f in {'true','false','1','0'} for f in flags),'Invalid baseline flags')
            require(np.array_equal(a['baseline_usable'],np.array([f in {'true','1'} for f in flags])),'Metadata mismatch: baseline_usable')
        if 'reaction_time_s' in rows[0]:
            a['rt_s']=np.array([float(r['reaction_time_s']) if r['reaction_time_s'].strip() else np.nan for r in rows])
        if include_posterior:
            p=z['posterior'].copy();p[~v]=np.nan;a['posterior']=p
    return TrialDataset(a)
