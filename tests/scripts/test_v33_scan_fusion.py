"""Measurement, invariance and gradient tests for the optional v33 fusion operator."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
import torch

from casmi.forward.serve_scorer import ServeScanRecord
from casmi.v33.scan_fusion import (
    ScanFusion,
    _bin_ids,
    build_scan_plan,
    collate_scan_plans,
    scan_evidence,
    select_scans,
)
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33.scan_fusion_cap import _stats
from scripts.v33.scan_fusion_read import _m1_specific, _observations, _reconstruct


def _scan(tic, ce=(), *, adduct="[M+H]+", pmz=250.0, mz=None, domain="timstof"):
    if mz is None:
        mz = 10 + np.arange(len(tic)) * 20
    return ServeScanRecord(np.asarray(mz), np.asarray(tic), pmz, adduct, tuple(ce), domain)


def _pack(*scans):
    return ServeSpectraPacker().pack_chunk([list(scans)], max_scans_per_bag=max(1, len(scans)))[:2]


def _plan(*scans):
    data, [ids] = _pack(*scans)
    return build_scan_plan(scan_evidence(data, ids))


def _three():
    return _scan([1, 0], [10]), _scan([0, 4], [30]), _scan([1, 4], [30, 10])


def test_complete_mixture_and_conditional_peak_shares():
    low, high, step = _three()
    np.testing.assert_allclose(_plan(low, high, step).weight, [1, 1, 0], atol=1e-14)
    # A new fragment in the stepped record gets full evidence at its mass.
    fresh = _scan([1, 4, 1], [10, 30])
    p = _plan(low, high, fresh)
    np.testing.assert_allclose(p.weight, [1, 1, 1 / 6], atol=1e-7)
    np.testing.assert_allclose(p.peak_share[-1], [0.0, 0.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(_plan(low, high, _scan([1, 4, 0.0001], [10, 30])).peak_share[-1][-1], 1.0)
    # A parent with missing ions cannot fabricate the other energy.
    np.testing.assert_allclose(_plan(low, step).weight, [1, 1])


def test_sums_and_means_agree_with_plain_reductions_when_acquisitions_are_independent():
    low, high, _ = _three()
    fusion = ScanFusion()(collate_scan_plans([_plan(low, high), _plan(low)]))
    x = torch.tensor([[[1.0, 5.0], [3.0, -2.0]], [[2.0, 1.0], [torch.nan, torch.nan]]])
    torch.testing.assert_close(fusion.pool(x, reduction="mean"), torch.tensor([[2.0, 1.5], [2.0, 1.0]]))
    torch.testing.assert_close(fusion.pool(x, reduction="sum"), torch.tensor([[4.0, 3.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="reduction"):
        fusion.pool(x, reduction="unknown")
    with pytest.raises(ValueError, match="aligned"):
        fusion.pool(x[:, :1], reduction="mean")


def test_disjoint_carriers_precursors_instruments_and_unresolved_steps():
    low, high, _ = _three()
    for kw in (dict(pmz=250.2), dict(adduct="[M-H]-"), dict(domain="orbitrap")):
        np.testing.assert_allclose(_plan(low, high, _scan([1, 4], [10, 30], **kw)).weight, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(_plan(low, high, _scan([1, 4], [10, 30, 50])).weight, 1.0)
    np.testing.assert_allclose(_plan(low, high, _scan([1, 4], [np.nan, -1, 0])).weight, 1.0)
    np.testing.assert_allclose(_plan(low, _scan([1, 0], [30])).weight, 1.0)
    np.testing.assert_allclose(_plan(_scan([1]), _scan([1])).weight, 0.5)


def test_replicates_share_only_the_common_signal():
    one, two = _scan([1, 0], [10]), _scan([1, 1], [10])
    p = _plan(one, two)
    np.testing.assert_allclose(p.weight, [2 / 3, 5 / 6])
    np.testing.assert_allclose(p.peak_share[1], [2 / 3, 1])
    assert p.weight.sum() == pytest.approx(1.5)
    p2 = _plan(two, two, one)
    np.testing.assert_allclose(p2.weight, [5 / 12, 5 / 12, 2 / 3])


def test_scan_permutations_and_duplication_preserve_fused_outputs_and_gradients():
    low, high, _ = _three()
    scans = [low, high, _scan([1, 1, 3], [10]), _scan([10, 2, 1], [10, 30])]
    packed, _ = _pack(*scans)
    gate = ScanFusion(learnable=True)
    gate.tilt.data.fill_(0.7)
    evidence = torch.tensor([[1.0, 2.0], [7.0, -5.0], [3.0, 2.0], [-0.2, 8.0]], requires_grad=True)

    def outputs(order):
        plan = build_scan_plan(scan_evidence(packed, order))
        weights = gate(collate_scan_plans([plan]))
        x = evidence[list(order)].unsqueeze(0)
        y = torch.cat([weights.pool(x, reduction=r) for r in ("sum", "mean")])
        grad, g_gate = torch.autograd.grad(y.sum(), (evidence, gate.tilt))
        return y, grad, g_gate

    baseline = outputs(range(4))
    for ids in [*permutations(range(4)), *[(0, 1, 2, 3, i) for i in range(4)]]:
        torch.testing.assert_close(outputs(ids), baseline, atol=2e-6, rtol=2e-6)


def test_bounded_trainable_gate_respects_endpoints_and_gradients():
    a = _scan([1, 1, 0], [10])
    b = _scan([0, 1, 1], [20])
    step = _scan([1, 4, 1], [10, 20])
    plan = _plan(a, b, step)
    assert plan.elasticity[2] > 0
    obs = collate_scan_plans([plan])
    gate = ScanFusion(learnable=True)
    frozen = ScanFusion()(obs)
    torch.testing.assert_close(gate(obs).total, frozen.total)
    x = torch.tensor([[1.0, 2.0, 8.0]])
    gate(obs).pool(x, reduction="mean").sum().backward()
    assert torch.isfinite(gate.tilt.grad).all() and gate.tilt.grad.abs().sum() > 0
    for limit in (-1e6, 1e6):
        gate.tilt.data.fill_(limit)
        weights = gate(obs)
        assert ((weights.total >= 0) & (weights.total <= 1)).all()
        assert torch.isclose(weights.mean.sum(), torch.tensor(1.0))
        assert x.min() <= weights.pool(x, reduction="mean") <= x.max()
        torch.testing.assert_close(weights.total[0, :2], torch.ones(2))


def test_cand_map_chunks_reassemble_across_scan_boundaries():
    a, b, _ = _three()
    plans = [_plan(a, b, a), _plan(b)]
    weights = ScanFusion()(collate_scan_plans(plans))
    bag = torch.tensor([0, 0, 0, 1, 0, 0, 0])
    cand = torch.tensor([0, 1, 1, 0, 1, 0, 0])
    scan = torch.tensor([0, 0, 1, 0, 2, 2, 1])
    values = torch.tensor([1.0, 4.0, 2.0, 7.0, 4.0, 1.0, 3.0], requires_grad=True)
    for mode in ("sum", "mean"):
        y = sum(
            weights.reduce_chunk(values[s], bag[s], cand[s], scan[s], n_candidates=2, reduction=mode)
            for s in (slice(0, 2), slice(2, None))
        )
        k = 1 if mode == "sum" else 0.5
        torch.testing.assert_close(y, torch.tensor([[4 * k, 6 * k], [7.0, 0.0]]))
        (grad,) = torch.autograd.grad(y.sum(), values)
        torch.testing.assert_close(grad, torch.tensor([k / 2, k / 2, k, 1, k / 2, k / 2, k]))


def test_empty_scans_bad_ids_missing_metadata_and_nonfinite_weights():
    data, [ids] = _pack(*_three())
    data.precursor_mz[0] = np.nan
    data.w[data.off[1]] = np.nan
    data.kept[2] = False
    plan = build_scan_plan(scan_evidence(data, ids))
    np.testing.assert_array_equal(plan.weight, 0.0)
    p = collate_scan_plans([plan, _plan()])
    for mode in ("mean", "sum"):
        result = ScanFusion()(p).pool(torch.full((2, 3), torch.nan), reduction=mode)
        torch.testing.assert_close(result, torch.zeros(2))
    assert ScanFusion()(collate_scan_plans([])).mean.shape == (0, 0)
    with pytest.raises(IndexError):
        scan_evidence(data, [-1])
    with pytest.raises(ValueError):
        scan_evidence(data, [0.4])


def test_deterministic_tolerance_bins_do_not_link_a_mass_chain():
    x = np.array([10.018, 10.0, 10.009, 10.03, 2000.015, 2000.0])
    assert _bin_ids(x).tolist() == [1, 0, 0, 2, 3, 3]
    assert _bin_ids(x[::-1])[::-1].tolist() == [1, 0, 0, 2, 3, 3]
    a = _scan([1, 1], [20], mz=[50.0, 100.0])
    b = _scan([4, 4], [20], mz=[50.005, 100.005])
    np.testing.assert_allclose(_plan(a, b).weight, 0.5)


def test_read_never_fits_parent_coefficients_on_held_out_bins():
    x = np.array([[0.4, 0.6, 0.0, 0.0], [0.0, 0.0, 0.4, 0.6]])
    y = np.array([0.36, 0.06, 0.04, 0.54])  # mutually inconsistent coefficients across halves
    findings = _reconstruct(x, y)
    assert findings["cv_fit"] < findings["cv_mean"] < findings["fit"]
    sx = _reconstruct(x, np.array([0.1, 0.15, 0.3, 0.45]))
    assert sx["cv_fit"] == pytest.approx(1.0)
    assert sx["cv_fit"] > sx["cv_mean"]
    data, [ids] = _pack(*_three())
    obs = _observations(scan_evidence(data, ids))
    assert obs["covered"] == [1] and obs["exact.frag.unseen_tic"] == [0.0]


def test_isotope_predicate_excludes_inverted_pair_and_counts_satellite_once():
    data, _ = _pack(_scan([1.0, 1.0, 0.1, 1.0], mz=[50.0, 50.0001, 51.003355, 52.00671]))
    center, side = _m1_specific(data, 0)
    assert center == pytest.approx(0.1 / 3.1)
    assert side == 0.0


def test_selector_keeps_precursor_anchor_and_adds_new_adduct_before_same_channel_mixtures():
    low, high, step = _three()
    extra = _scan([1, 1], [40, 60])
    salt = _scan([1, 0], [10], adduct="[M+Na]+", pmz=272.0)
    data, [ids] = _pack(low, high, step, extra, salt)
    ev = scan_evidence(data, ids)
    pick = select_scans(ev, cap=2, primary=0)
    assert pick.tolist() == [0, 4]
    metrics = _stats(ev)
    assert metrics["first.lost_adducts"] == 1
    assert metrics["greedy.lost_adducts"] == 0
    assert metrics["greedy"] > metrics["first"] and metrics["held"] > metrics["first"]
    with pytest.raises(ValueError, match="cap"):
        select_scans(ev, 0)
    with pytest.raises(ValueError, match="primary"):
        select_scans(ev, 2, primary=5)
    with pytest.raises(ValueError, match="visible"):
        select_scans(ev, 2, visible=np.ones(1, dtype=bool))


def test_selector_permutation_and_duplication_invariance():
    low, high, step = _three()
    extra = _scan([1, 4, 6], [5], pmz=99.0)
    data, [original] = _pack(low, high, step, extra)
    for primary in (None, 0):
        base = select_scans(scan_evidence(data, original), 3, primary=primary)
        for seq in permutations((0, 1, 2, 3)):
            ids = np.asarray((*seq, seq[-1]))
            index = seq.index(primary) if primary is not None else None
            selected = select_scans(scan_evidence(data, ids), 3, primary=index)
            np.testing.assert_array_equal(ids[selected], base)
    assert select_scans(scan_evidence(data, [3, 3]), 4, primary=1).tolist() == [1]
    assert select_scans(scan_evidence(data, []), 4).size == 0


def test_selector_uses_only_visible_mass_bins_and_prediction_targets():
    # Four distinct valid rows. Exchanging intensities of hidden ions
    # cannot change the choice computed from the other masses.
    a, b, c = _scan([1, 0, 3], [10]), _scan([0, 1, 20], [20]), _scan([1, 1, 1], [30])
    data, [ids] = _pack(a, b, c, _scan([0, 2, 3], [40]))
    ev = scan_evidence(data, ids)
    visible = np.array([True, True, False])
    expected = select_scans(ev, 2, primary=0, visible=visible)
    assert expected.tolist() == [0, 1]
    data.w[data.mz == 50.0] *= 100
    after = select_scans(scan_evidence(data, ids), 2, primary=0, visible=visible)
    np.testing.assert_array_equal(after, expected)
