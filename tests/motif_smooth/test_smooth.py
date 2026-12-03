import numpy as np
import pytest
from brainpaths.motifs.smooth import SmoothModel,weights,candidates,counts,smooth_counts,loto,normalise
from brainpaths.motifs.stress import cases,simulate,transition_matrix
from brainpaths.motifs.general import blocks
from brainpaths.motifs.schedule import schedule_test
from brainpaths.motifs.diagnostics import audit_config

@pytest.fixture(scope='module')
def ep():return blocks(simulate(cases('confounds')[0],33,subjects=3,trials=8),20)

@pytest.mark.parametrize('b,bin_ms',[(None,None),(0.,50.)])
def test_limit_parity(ep,b,bin_ms):
    m=SmoothModel(ep,fs=100,end=990,bandwidths=(b,),alphas=(.1,));r,d,n=m.bootstrap(replicates=19,seed=12)
    ref,arr,diag=schedule_test(ep,fs=100,post_end_ms=990,bin_ms=bin_ms,alpha=.1,replicates=19,seed=12)
    for key in ('observed','expected','t'):np.testing.assert_allclose([v[key] for v in r],[v[key] for v in ref],atol=1e-10)
    for L in (3,4):np.testing.assert_allclose(n[L],arr[f'null_L{L}'],atol=1e-10)
    assert [v['p_maxT_enrichment'] for v in r]==[v['p_maxT_enrichment'] for v in ref]
    _,loss,_,_=m.fit(ep['block_states']);info,*_=audit_config(ep,100,990,bin_ms,.1)
    assert loss[0]['logloss_subject_equal']==pytest.approx(info['loto_logloss_subject_equal'])
    assert loss[0]['brier_transition_weighted']==pytest.approx(info['loto_brier_transition_weighted'])


def test_loto_independent_brute_force(ep):
    m=SmoothModel(ep,fs=100,end=990,bandwidths=(40.,),alphas=(.1,));st=ep['block_states'];W=m.W[40.];g=counts(st,m.idx,m.pos,m.offsets,m.sub,m.S,m.K,len(m.grid))
    best,loss,arrays,P=m.fit(st);losses=np.zeros(m.S);n=np.zeros(m.S);ex3=np.zeros_like(arrays[1]);ex4=np.zeros_like(arrays[3]);k=m.K
    for t,s in enumerate(m.sub):
        # independently count training transitions from all OTHER trials of this subject
        train=np.zeros_like(g[s]);held=m.pos[m.offsets[t]:m.offsets[t+1]]
        for u in np.flatnonzero(m.sub==s):
            if u==t:continue
            for p in m.pos[m.offsets[u]:m.offsets[u+1]]:train[m.idx[p],st[p-1],st[p]]+=1
        p=np.stack([normalise(np.einsum('u,uij->ij',W[q],train),train.sum(0),.1) for q in range(len(m.grid))])
        for a in held:losses[s]-=np.log(p[m.idx[a],st[a-1],st[a]]);n[s]+=1
        for block in np.flatnonzero(m.tr==t):
            for L,E in [(3,ex3),(4,ex4)]:
                for i in range(m.ptr[block],m.ptr[block+1]-L+1):
                    for motif,j in zip(m.motifs[L],m.ix[L]):
                        if motif[0]!=st[i]:continue
                        v=1.
                        for l in range(1,L):v*=p[m.idx[i+l],motif[l-1],motif[l]]
                        E[s,j]+=v
    assert loss[0]['logloss_subject_equal']==pytest.approx(np.mean(losses/n))
    np.testing.assert_allclose(arrays[1],ex3,atol=1e-10);np.testing.assert_allclose(arrays[3],ex4,atol=1e-10)
    np.testing.assert_allclose(P.sum(-1),1);assert np.all(np.diagonal(P,axis1=-2,axis2=-1)==0)


def test_adaptive_reselection_repeatable(ep):
    m=SmoothModel(ep,fs=100,end=990,bandwidths=(None,20.,80.),alphas=(.1,.5));r,d,n=m.bootstrap(replicates=19,seed=15);r2,d2,n2=m.bootstrap(replicates=19,seed=15)
    assert r==r2 and d==d2;assert sum(d['surrogate_selection_counts'])==19
    for L in (3,4):np.testing.assert_array_equal(n[L],n2[L])
    P=np.repeat(np.stack([transition_matrix('abrupt_return',t) for t in m.grid])[None],m.S,axis=0);ro,do,no=m.bootstrap(replicates=19,seed=15,oracle=P)
    assert [v['t'] for v in r]==[v['t'] for v in ro];assert not np.array_equal(n[3],no[3]);assert sum(do['surrogate_selection_counts'])==19


def test_weights_and_validation():
    x=np.arange(4)*10.;np.testing.assert_array_equal(weights(x,0),np.eye(4));np.testing.assert_array_equal(weights(x,None),np.ones((4,4)));assert weights(x,10)[0,1]==pytest.approx(np.exp(-.5))
    for b,a in [([0,0],[.1]),([-1],[.1]),([None],[0])]:
        with pytest.raises(ValueError):candidates(b,a)


def test_multiple_blocks_and_missing_trials(ep):
    # Split one trial into two valid blocks, and remove another trial's blocks.
    # Ensure no transition is counted at a split, and LOTO removes both blocks.
    e=dict(ep);st=e['block_states'];times=e['block_times'];p=e['block_ptr'];tr=e['block_trial'];sub=e['trial_subject']
    pieces=[];ts=[];bt=[]
    for i,t in enumerate(tr):
        if t==1:continue
        cuts=[p[i],p[i]+8,p[i+1]] if t==0 else [p[i],p[i+1]]
        for lo,hi in zip(cuts,cuts[1:]):pieces.append(st[lo:hi]);ts.append(times[lo:hi]);bt.append(t)
    e.update(block_states=np.concatenate(pieces),block_times=np.concatenate(ts),block_ptr=np.r_[0,np.cumsum([len(x) for x in pieces])],block_trial=np.array(bt,dtype=np.int32),block_subject=sub[np.array(bt)])
    m=SmoothModel(e,fs=100,end=990,bandwidths=(None,),alphas=(.1,));r,d,n=m.bootstrap(replicates=19,seed=12)
    ref,arr,_=schedule_test(e,fs=100,post_end_ms=990,bin_ms=None,alpha=.1,replicates=19,seed=12)
    for L in (3,4):np.testing.assert_allclose(n[L],arr[f'null_L{L}'],atol=1e-10)
    assert [v['observed'] for v in r]==[v['observed'] for v in ref]


def test_empirical_cli(tmp_path):
    import sys,subprocess,json,csv
    from pathlib import Path
    from brainpaths.motifs.general_cli import digest
    root=Path(__file__).resolve().parents[2];run=tmp_path/'run';src=run/'05_baseline_50';src.mkdir(parents=True)
    # 3 subjects, 4 trials each, valid task episodes, multiple reset blocks.
    rng=np.random.default_rng(42);n=12;x=np.repeat(rng.integers(0,3,(n,43)),7,axis=1)[:,:301].astype(np.int16);v=np.ones_like(x,bool);b=np.zeros((n,300),bool);b[:,180]=True
    s=np.repeat(np.arange(1,4),4);tr=np.tile(np.arange(1,5),3);study=s+100
    p=src/'50_prestim_poststim_states.npz';meta=src/'50_trial_metadata.csv'
    np.savez(p,viterbi=x,argmax=x,time_ms=np.arange(-500,704,4),sample_valid=v,boundary_after=b,hmm_subject=s,original_trial=tr,study_code=study,baseline_usable=np.ones(n,bool))
    with meta.open('w') as f:
        f.write('subject,trial,study_code,reaction_time_s\n');f.writelines(f'{a},{t},{c},0.8\n' for a,t,c in zip(s,tr,study))
    out=tmp_path/'out';cmd=[sys.executable,str(root/'motif_analysis/audit_smooth_transitions.py'),'--run-dir',str(run),'--out',str(out),'--k','3','--bandwidths','stationary','40','--alphas','0.1']
    subprocess.run(cmd,check=True);assert not out.exists();subprocess.run(cmd+['--execute'],check=True)
    manifest=json.loads((out/'manifest.json').read_text());assert manifest['complete'] and manifest['selected']['n_trials']==12
    assert all(digest(out/f)==h for f,h in manifest['output_sha256'].items())
    with (out/'selected_motifs.csv').open() as f:assert len(list(csv.DictReader(f)))==36
    prior=tmp_path/'prior.json';prior.write_text(json.dumps(manifest));new=tmp_path/'new'
    cmd[cmd.index(str(out))]=str(new);subprocess.run(cmd+['--audit-manifest',str(prior),'--execute'],check=True)
    manifest['input_sha256']['npz']='wrong';prior.write_text(json.dumps(manifest));cmd[cmd.index(str(new))]=str(tmp_path/'bad');assert subprocess.run(cmd+['--audit-manifest',str(prior),'--execute']).returncode!=0


def test_calibration_cli_resume(tmp_path):
    import sys,subprocess,json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2];out=tmp_path/'cal'
    cmd=[sys.executable,str(root/'motif_analysis/simulations/run_smooth_calibration.py'),'--out',str(out),'--datasets','1','--replicates','79','--seed','7','--subjects','3','--trials','4','--scenarios','abrupt_return','--bandwidths','stationary','40','--alphas','0.1','--oracle','--execute']
    subprocess.run(cmd,check=True);m=json.loads((out/'manifest.json').read_text());assert m['complete'] and m['settings']['n_analyses']==2
    subprocess.run(cmd+['--resume'],check=True);(out/'manifest.json').unlink();subprocess.run(cmd+['--resume'],check=True);assert json.loads((out/'manifest.json').read_text())==m
    cmd[cmd.index('7')]='8';assert subprocess.run(cmd+['--resume']).returncode!=0
