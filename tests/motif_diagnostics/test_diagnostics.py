import numpy as np
import pytest
from brainpaths.motifs.diagnostics import oracle_test,oracle_probabilities,audit_config
from brainpaths.motifs.stress import cases,simulate,transition_matrix
from brainpaths.motifs.general import blocks
from brainpaths.motifs.schedule import schedule_test

@pytest.mark.parametrize('case',cases('confounds'))
def test_fitted_parity(case):
    ep=blocks(simulate(case,123,subjects=3,trials=8),20)
    for alpha in (.5,.1):
        rows,diag,t,null=oracle_test(ep,case['scenario'],alpha=alpha,replicates=19,seed=12,mode='fitted')
        ref,arr,d=schedule_test(ep,fs=100.,post_end_ms=990.,bin_ms=50.,alpha=alpha,replicates=19,seed=12)
        for L in (3,4):
            np.testing.assert_array_equal(t[L],arr[f't_L{L}']);np.testing.assert_array_equal(null[L],arr[f'null_L{L}'])
        assert [x['p_maxT_enrichment'] for x in rows]==[x['p_maxT_enrichment'] for x in ref]
        assert diag['degenerate_null_statistics']==d['degenerate_null_statistics']
        _,_,ot,on=oracle_test(ep,case['scenario'],alpha=alpha,replicates=19,seed=12)
        for L in (3,4):np.testing.assert_array_equal(t[L],ot[L])
        assert not np.array_equal(on[3],null[3])

@pytest.mark.parametrize('case',cases('confounds'))
def test_oracle_grid(case):
    p=oracle_probabilities(case['scenario'],2);assert p.shape==(2,20,3,3)
    np.testing.assert_allclose(p.sum(-1),1)
    for i in range(20):np.testing.assert_array_equal(p[0,i],transition_matrix(case['scenario'],50*i))

@pytest.mark.parametrize('bin_ms',[None,50.,200.])
def test_audit(bin_ms):
    ep=blocks(simulate(cases('confounds')[0],32,subjects=3,trials=8),20)
    info,curves,motifs=audit_config(ep,100.,990.,bin_ms,.5)
    assert info['n_transitions']==3*8*19 and 0<=info['loto_effective_prior_weight']<=1
    assert 0<=info['loto_brier_transition_weighted']<=2
    for L in (3,4):
        r=[x for x in motifs if x['length']==L];assert sum(x['observed'] for x in r)==3*8*(21-L);assert np.isclose(sum(x['expected'] for x in r),sum(x['observed'] for x in r))
    assert next(x for x in motifs if x['motif_zero']=='0→1→0')['motif_one']=='1→2→1'
    assert sum(x['pair_count'] for x in curves)==info['n_transitions']
