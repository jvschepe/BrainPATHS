"""Version 1: rectangular event-aligned state trajectories, no pickle.

This validates arrays, not their physical alignment to an acquisition.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import zipfile
import zlib
import numpy as np

REQUIRED = {'schema_version','sampling_hz','n_states','decoder','subject_id','trial_id',
            'time_ms','states','sample_valid','boundary_after'}
OPTIONAL = {'posterior','rt_s','group','condition','baseline_usable'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def scalar(a, key, kinds):
    v = np.asarray(a[key])
    require(v.ndim == 0 and v.dtype.kind in kinds, f'Invalid scalar {key}')
    return v.item()


@dataclass(frozen=True)
class TrialDataset:
    arrays: dict

    def __post_init__(self):
        a = {key: np.asarray(value).copy() for key,value in self.arrays.items()}
        require(REQUIRED <= a.keys() <= REQUIRED | OPTIONAL, 'Missing or unknown schema fields')
        require(scalar(a,'schema_version','iu') == 1, 'Unsupported schema version')
        fs = scalar(a,'sampling_hz','fiu')
        k = scalar(a,'n_states','iu')
        require(np.isfinite(fs) and fs > 0 and 2 <= k <= 32767, 'Invalid sampling rate or state count')
        require(bool(scalar(a,'decoder','U').strip()), 'Empty decoder label')
        x,v,b,t = (a[i] for i in ('states','sample_valid','boundary_after','time_ms'))
        require(x.ndim == 2 and x.shape[0] > 0 and x.shape[1] >= 2 and x.dtype.kind in 'iu','Expected rectangular integer states')
        n,m=x.shape
        require(v.shape == x.shape and v.dtype.kind == 'b' and b.shape == (n,m-1) and b.dtype.kind == 'b','Invalid masks')
        require(np.all((x[v]>=0)&(x[v]<k)) and np.all(x[~v]==-1),'State labels must be zero-based; invalid samples must be -1')
        require(t.shape == (m,) and t.dtype.kind in 'fiu' and np.isfinite(t).all(),'Invalid time grid')
        zeros=np.flatnonzero(np.isclose(t,0,rtol=0,atol=1e-8))
        require(len(zeros)==1 and zeros[0]<m-1,'Grid must include stimulus 0 and at least one later sample')
        require(np.allclose(t,(np.arange(m)-zeros[0])*1000/fs,rtol=0,atol=1e-7),'Time grid must match sampling_hz')
        for key in ('subject_id','trial_id','group','condition'):
            if key not in a:continue
            z=a[key]
            require(z.shape==(n,) and z.dtype.kind=='U' and all(s.strip() and s==s.strip() for s in z),f'Invalid {key}: use nonempty Unicode strings')
        require(len(set(zip(a['subject_id'],a['trial_id'])))==n,'Duplicate (subject_id, trial_id)')
        if 'baseline_usable' in a:
            z=a['baseline_usable'];require(z.shape==(n,) and z.dtype.kind=='b','Invalid baseline_usable')
        if 'rt_s' in a:
            r=a['rt_s'];require(r.shape==(n,) and r.dtype.kind in 'fiu' and np.all(np.isnan(r)|(np.isfinite(r)&(r>=0))),'Invalid RT in seconds')
        if 'posterior' in a:
            p=a['posterior'];require(p.shape==(n,m,k) and p.dtype.kind=='f','Invalid posterior shape/type')
            q=p[v];require(np.isfinite(q).all() and np.all((q>=0)&(q<=1)) and np.allclose(q.sum(axis=1),1,rtol=0,atol=1e-5),'Invalid posterior probabilities')
            require(np.isnan(p[~v]).all(),'Invalid posterior samples must be NaN')
        for v in a.values():v.flags.writeable=False
        from types import MappingProxyType
        object.__setattr__(self,'arrays',MappingProxyType(a))

    @property
    def k(self):return int(self.arrays['n_states'])
    @property
    def fs(self):return float(self.arrays['sampling_hz'])
    @property
    def n_trials(self):return len(self.arrays['states'])

    def subset(self, keep):
        keep=np.asarray(keep)
        require(keep.dtype.kind=='b' and keep.shape==(self.n_trials,) and keep.any(),'No eligible trials or invalid selection')
        return TrialDataset({key:(v[keep] if key not in {'schema_version','sampling_hz','n_states','decoder','time_ms'} else v) for key,v in self.arrays.items()})


def load_trials(path):
    # Report malformed archives as validation errors rather than tracebacks.
    try:
        z=np.load(path,allow_pickle=False)
    except (zipfile.BadZipFile,EOFError,zlib.error) as e:
        raise ValueError(f'Not a readable NPZ archive: {e}') from e
    if not hasattr(z,'files'):
        raise ValueError('Expected NPZ with named fields, not a single array')
    with z:
        require(len(z.files)==len(set(z.files)), 'Expected NPZ with unique fields')
        try:
            arrays={key:z[key] for key in z.files}
        except (zipfile.BadZipFile,EOFError,zlib.error) as e:
            raise ValueError(f'Corrupt NPZ member: {e}') from e
        return TrialDataset(arrays)


def save_trials(path, dataset):
    path=Path(path)
    require(path.suffix=='.npz','Output must end in .npz')
    # Never overwrite existing files; mode x also protects against races.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        np.savez_compressed(f,**dataset.arrays)
