"""Create a synthetic portable dataset outside the checkout; no research data."""
import argparse
from pathlib import Path
import numpy as np
from brainpaths.data import TrialDataset,save_trials


def example(seed=19):
    rng=np.random.default_rng(seed);n=12*20;fs=100.;t=np.arange(-20,101)*10.
    x=np.empty((n,len(t)),dtype=np.int16)
    for i in range(n):
        # Independent first-order episode process with fixed 5-sample durations.
        s=[int(rng.integers(3))]
        while len(s)*5<len(t):s.append(int(rng.choice([j for j in range(3) if j!=s[-1]])))
        x[i]=np.repeat(s,5)[:len(t)]
    return TrialDataset(dict(schema_version=np.array(1),sampling_hz=np.array(fs),n_states=np.array(3),decoder=np.array('synthetic'),
        subject_id=np.repeat([f'synthetic_{i:02d}' for i in range(12)],20),trial_id=np.tile(np.arange(20).astype(str),12),time_ms=t,
        states=x,sample_valid=np.ones_like(x,dtype=bool),boundary_after=np.zeros((n,len(t)-1),dtype=bool)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):p.error('Write outside repository')
    save_trials(a.out,example());print(a.out)
