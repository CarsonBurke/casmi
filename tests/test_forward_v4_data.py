"""Pure collation/probability tests; no neural CPU execution."""
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtr

from casmi.forward.data import BatchOverflow
from casmi.forward.v4_data import (
    GroupPlan,
    GroupSampler,
    V4Collator,
    gaussian_grid_kernel,
    grid_distribution,
    interval_probability,
    raw_support,
    static_memory_inventory,
)


def test_stable_gaussian_intervals_include_extreme_tail():
    np.testing.assert_allclose(interval_probability([-1,8,-9], [1,9,-8]),
        [ndtr(1)-ndtr(-1),ndtr(-8)-ndtr(-9),ndtr(-8)-ndtr(-9)],rtol=1e-13,atol=0)


def test_alias_splitting_preserves_physical_bin_distribution():
    def compute(items,probability):
        grid=grid_distribution(np.array(items),np.ones(len(items),bool),np.array([100.]),np.array([1.]),200.,0.,4.,.0005)
        mass=np.bincount(grid['bin'],weights=np.array(probability)[grid['item']]*grid['prob'],minlength=len(grid['width']))
        return grid,mass
    one,a=compute([100.],[1.])
    split,b=compute([100.,100.],[.3,.7])
    np.testing.assert_array_equal(one['bin_id'],split['bin_id'])
    np.testing.assert_allclose(a,b,atol=3e-8,rtol=0)
    np.testing.assert_allclose(a.sum(),1.,atol=3e-8)
    assert .3**2+.7**2 < 1. # The literal item L2 is explicitly not invariant.


def test_grid_normalizes_edge_kernels_and_keeps_unrepresented_background():
    for sigma in [.0005,.02]:
        grid=grid_distribution(np.array([.001,1.999]),np.ones(2,bool),np.array([1.]),np.array([1.]),2.,0.,0.,sigma)
        np.testing.assert_allclose(np.bincount(grid['item'],weights=grid['prob']),[1.,1.],atol=8e-8)
        np.testing.assert_allclose(grid['width'].sum()/2+grid['missing_uniform'],1.,atol=3e-8)
        assert grid['prob'].min() >= 0


def test_raw_support_retains_all_peaks_and_original_sqrt_weighting():
    mass,weight,end=raw_support(np.r_[np.arange(1,201),1.],np.r_[np.ones(200),9.],300.)
    assert len(mass)==200 and end==302.
    np.testing.assert_allclose(weight[0],4./203.)
    np.testing.assert_allclose(weight.sum(),1.)


def test_capped_acquisition_can_censor_every_absence_penalty():
    grid=grid_distribution(np.array([100.]),np.ones(1,bool),np.array([50.]),np.array([1.]),200.,0.,4.,.0005,
                           penalize_absence=False)
    assert not grid['penalize'].any()
    np.testing.assert_allclose(grid['weight'].sum(),1.,atol=1e-7)


def test_gaussian_target_normalizes_and_matches_correct_mean_at_grid_boundary():
    def distribution(candidate,target_rule='gaussian_observed_v2'):
        grid=grid_distribution(np.array([candidate]),np.array([True]),np.array([100.]),np.array([1.]),
                               200.,0.,4.,.0005,target_rule=target_rule)
        predicted=np.bincount(grid['bin'],weights=grid['prob'],minlength=len(grid['width']))
        return grid,float(np.square(predicted-grid['weight']).sum())
    exact,error=distribution(100.)
    _,shifted_error=distribution(100.004)
    _,delta_error=distribution(100.,'delta_observed_v1')
    np.testing.assert_allclose(exact['weight'].sum(),1.,atol=1e-7)
    assert error<1e-13 and shifted_error>error and delta_error>.1


def test_target_all_tails_are_in_union_independent_of_candidate_and_offset():
    def target(candidate,offset):
        grid=grid_distribution(np.array([candidate]),np.array([True]),np.array([100.]),np.array([1.]),
                               200.,offset,0.,.02)
        q={int(i):float(w) for i,w in zip(grid['bin_id'],grid['weight'],strict=True) if w>0}
        assert grid['weight'][~grid['observed']].sum()>0
        np.testing.assert_allclose(sum(q.values()),1.,atol=1e-7)
        return q
    assert target(100.,0.)==target(150.,5000.)


def test_overflow_never_separates_truth_from_three_negatives():
    class Atomic(V4Collator):
        def __init__(self):
            pass
        def _groups(self,data,groups):
            if len(groups)>1:
                raise BatchOverflow('force group split')
            return {'n_groups':1,'owner_ids':[groups[0].owner],'molecules':groups[0].molecules}
    groups=[GroupPlan(i,(4*i,4*i+1,4*i+2,4*i+3),7,True) for i in range(3)]
    parts=Atomic().collate_groups(None,groups)
    assert [p['owner_ids'][0] for p in parts]==[0,1,2]
    assert all(len(p['molecules'])==4 for p in parts)


def test_sampler_replay_has_independent_epoch_owner_masks_and_spectra():
    data=SimpleNamespace(owners=np.arange(100),molecules=np.arange(400).reshape(100,4),
                         acquisitions=[[2*i,2*i+1] for i in range(100)])
    sampler=GroupSampler(data,None)
    a,b=sampler.plans(2),sampler.plans(2)
    assert a==b and sorted(g.owner for g in a)==list(range(100))
    assert sum(g.library_drop for g in a)>0
    assert a!=sampler.plans(3)


def test_memory_inventory_counts_current_prefetch_and_both_gpu_buffers():
    class Shape:
        def layout(self):
            return {},1234
    inventory=static_memory_inventory(Shape(),100)
    assert inventory['host_current_plus_one_prefetch_bytes']==2468
    assert inventory['gpu_static_input_and_staging_bytes']==2468
    assert inventory['minimum_gpu_input_plus_parent_weights_bytes']==2568


def test_zero_width_right_endpoint_is_removed_for_prediction_and_target():
    # This is a concrete floating-grid failure, not a physical tail truncation.
    assert int(np.ceil(.07/.01)-1)==7 and 7*.01==.07
    for end in (.07,2.22,64.07,100.01,500.14,1000.28):
        observed=end-.001
        source,cells,probability=gaussian_grid_kernel(np.array([observed]),end,0.,0.,.01)
        assert (cells*.01<end).all() and (probability>0).all()
        np.testing.assert_allclose(np.bincount(source,weights=probability),[1.],atol=2e-13)
        grid=grid_distribution(np.array([end/2,observed]),np.array([True,True]),
                               np.array([observed]),np.array([1.]),end,0.,0.,.01)
        assert (grid['bin']<len(grid['width'])).all()
        np.testing.assert_allclose(grid['weight'].sum(),1.,atol=1e-7)
        np.testing.assert_allclose(np.bincount(grid['item'],weights=grid['prob']),[1.,1.],atol=1e-7)


def test_empty_interval_never_reaches_gaussian_cdf(monkeypatch):
    from casmi.forward import v4_data
    original=v4_data.interval_probability
    def strict_interval(low,high):
        assert np.all(np.asarray(high)>np.asarray(low))
        return original(low,high)
    monkeypatch.setattr(v4_data,'interval_probability',strict_interval)
    v4_data.gaussian_grid_kernel(np.array([.069]),.07,0.,0.,.01)
