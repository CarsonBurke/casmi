from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_isoformer_library_topology import _evidence

from casmi.isoformer.library_route_plan import (
    _pack_formula_routes,
    assert_route_layout,
    stage_native_routes,
    staged_site_features,
)
from casmi.isoformer.library_routes import NativeRouteIndex
from casmi.isoformer.library_topology import JointSiteContext, LibraryTopologyReadout
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import responsibilities


def _fixture():
    # Candidate 0 draws two routes for formula 0. Candidate 1 draws formula 2
    # at a different packed fragment offset. Both read the same raw spectrum.
    v = {name: torch.tensor(value) for name, value in {
        "n": [2, 2],
        "i_cell": [0, 1],
        "i_spec": [0, 0],
        "i_mol": [0, 1],
        "m_formulas": [2, 1],
        "m_frags": [3, 1],
        "m_slot0": [1, 5],
        "s_peaks": [4],
        "q_truth": [0],
        "q_n": [2],
        "q_mol": [0, 1],
        "q_prior": [1, 1],
        "q_query": [0],
        "frag_lo": [1, 2, 2, 1],
        "frag_hi": [0, 0, 0, 0],
        "frag_formula": [0, 0, 1, 0],
    }.items()}
    for name in ("m_formulas", "m_frags", "m_slot0", "frag_formula"):
        v[name] = v[name].int()
    shape = SimpleNamespace(units=1, members=1, cands=2, uspectra=1, weighted=False, queries=1)
    pre = SimpleNamespace(
        n_inst=2, bag_valid=torch.tensor([[True, True, False, False]]),
        scan_slot=torch.tensor([[0]]), bag_scan_idx=torch.zeros(1, 4, dtype=torch.long),
        bag_local_pos=torch.tensor([[3, 0, 2, 1]]), cell_slot_inst=None,
    )
    ev = _evidence(1, 2, 4)
    return v, shape, pre, ev


def test_formula_routes_preserve_stable_draw_order_and_exact_site_fractions():
    molecules = np.array([1, 0, 1, 2])
    bags = np.array([0, 0, 1, 1])
    candidates = np.array([0, 1, 0, 1])
    f_start = np.array([0, 5, 9, 9])
    u_start = np.array([0, 4, 7, 9])
    slot0 = np.array([32, 44, 96], dtype=np.int32)
    local_formula = np.array([2, 0, 2, 0, 2, 1, 0, 1, 1], dtype=np.int32)
    high_bit = np.iinfo(np.int64).min
    low = np.array([2, 0, 3, 1, high_bit, 1, 2, 0, -1], dtype=np.int64)
    high = np.array([0, 0, 0, high_bit, 1, 0, 0, 0, 0], dtype=np.int64)
    core = np.tile(np.array([[1, high_bit], [-1, 0]]), (2, 2, 1, 1))
    modified = np.tile(np.array([[2, 0], [high_bit, 1]]), (2, 2, 1, 1))
    valid = np.array([[[True, False], [True, True]], [[False, True], [True, True]]])

    starts, formulas, offsets, slots, fractions = _pack_formula_routes(
        molecules, bags, candidates, f_start, u_start, slot0, local_formula, low, high, core, modified, valid,
    )
    assert starts.tolist() == [0, 2, 4, 6, 6]
    assert formulas.tolist() == [4, 5, 0, 2, 4, 5]
    assert offsets.tolist() == [0, 1, 4, 6, 9, 10, 13]
    assert slots.tolist() == [45, 44, 46, 47, 33, 35, 32, 34, 36, 45, 44, 46, 47]
    expected = []
    fragment = np.column_stack((low, high))
    for m, q, k in zip(molecules, bags, candidates, strict=True):
        a, z = f_start[m:m + 2]
        for form in np.unique(local_formula[a:z]):
            words = fragment[a:z][local_formula[a:z] == form, None]
            present = (words != 0).any(-1) & valid[q, k]
            inside = ((words & ~core[q, k]) == 0).all(-1) & present
            touches = ((words & modified[q, k]) != 0).any(-1) & present
            hits = np.concatenate((inside, touches), axis=-1).sum(0).astype(np.float32)
            expected.append(hits / np.float32(len(words)))
    np.testing.assert_array_equal(fractions, np.asarray(expected))

    local_formula[0] = -1
    with pytest.raises(ValueError, match="formula outside its native molecule"):
        _pack_formula_routes(molecules, bags, candidates, f_start, u_start, slot0, local_formula,
                             low, high, core, modified, valid)


def test_staged_routes_match_native_support_and_vjp():
    v, shape, pre, ev = _fixture()
    plan = stage_native_routes(v, shape, pre, ev)
    assert plan.active_count == 4
    assert plan.selected.tolist() == [0, 1, 4, 5]
    assert plan.peak.tolist() == [3, 0, 7, 4]
    assert plan.formula.tolist() == [0, 1, 2]
    assert plan.frag_off.tolist() == [0, 2, 3, 4]
    assert plan.frag_slot.tolist() == [1, 2, 3, 5]

    # Isotope/column aliases stay distinct. Lattice/out-of-formula items
    # retain probability in the peak without entering the drawn events.
    peak = torch.tensor([0, 0, 3, 3, 3, 4, 7, 8])
    row = torch.tensor([0, 1, 0, 0, 3, 2, 2, 4])
    iso = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0])
    col = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0])
    log_share = (torch.arange(8) / 10).requires_grad_()
    zero = torch.zeros_like(log_share)
    table = EdgeTable(peak, row, iso, col, zero, zero, zero, log_share, torch.tensor(7))
    rp = responsibilities(table, 8, 4)
    routes = NativeRouteIndex(torch.tensor([0, 1, 5]), torch.tensor([0, 0, 1, 2]),
                              torch.tensor([1, 2, 3, 5]), torch.tensor(4))
    lo = torch.tensor([0, 1, 2, 2, 0, 1])
    phys = torch.tensor([[[3, 0, -1, -1], [7, 4, -1, -1]]])
    context = JointSiteContext(routes, lo, torch.zeros_like(lo), torch.arange(8) // 4,
                               table, rp, phys, phys >= 0, 3)
    readout = LibraryTopologyReadout()
    with torch.no_grad():
        readout.sites.weight.copy_(torch.tensor([[1., 2., 3., 4.]]))
        readout.exact.weight.fill_(0.5)
    live = staged_site_features(rp.dead, table.table_row, rp.pi, plan, bags=1, candidates=2, peaks=4, live_pi=True)
    detach = staged_site_features(rp.dead, table.table_row, rp.pi, plan, bags=1, candidates=2, peaks=4, live_pi=False)
    assert torch.equal(live, detach)
    assert not detach.requires_grad
    candidates = torch.ones((1, 2), dtype=torch.bool)
    a = readout(None, ev, pre.bag_valid, candidates, routes=context, live_pi=True)
    b = readout(None, ev, pre.bag_valid, candidates, staged_features=live)
    torch.testing.assert_close(a, b)
    expected, = torch.autograd.grad(a.sum(), log_share, retain_graph=True)
    actual, = torch.autograd.grad(b.sum(), log_share)
    assert expected.abs().sum() > 0
    torch.testing.assert_close(expected, actual)


def test_route_staging_rebuilds_from_the_final_scan_and_retained_layout():
    v, shape, pre, ev = _fixture()
    pre.cell_slot_inst = torch.tensor([[0], [1]])
    pre.bag_local_pos[0, 0] = 2
    pre.bag_valid[0, 1] = False
    plan = stage_native_routes(v, shape, pre, ev)
    assert plan.selected.tolist() == [0, 4]
    assert plan.peak.tolist() == [2, 6]
    pre.bag_local_pos[0, 0] = 4
    with pytest.raises(ValueError, match="outside"):
        stage_native_routes(v, shape, pre, ev)


def test_missing_signed_ions_keep_exact_comparator_and_empty_site_gradients():
    v, shape, pre, ev = _fixture()
    plan = stage_native_routes(v, shape, pre, ev, instance_edges=np.array([0, 0]))
    assert plan.active_count == 0
    live = stage_native_routes(v, shape, pre, ev, instance_edges=np.array([0, 2]))
    assert live.peak.tolist() == [7, 4]
    ev.mcs_valid.zero_()
    assert stage_native_routes(v, shape, pre, ev).active_count == 0
    readout = LibraryTopologyReadout()
    with torch.no_grad():
        readout.exact.weight.fill_(1)
    sites = staged_site_features(None, None, torch.empty(0), plan, bags=1, candidates=2, peaks=4, live_pi=True)
    value = readout(None, ev, pre.bag_valid, torch.ones((1, 2), dtype=torch.bool), staged_features=sites)
    torch.testing.assert_close(value, ev.exact_scan_score)
    value.sum().backward()
    assert not readout.sites.weight.grad.any()



def test_staged_layout_rejects_a_stale_retained_peak_or_candidate():
    v, shape, pre, ev = _fixture()
    plan = stage_native_routes(v, shape, pre, ev)
    projection = torch.tensor([[[3, 0, -1, -1], [7, 4, -1, -1]]])
    molecules = torch.tensor([[0, 1]])
    valid = torch.ones((1, 2), dtype=torch.bool)
    assert_route_layout(plan, projection, molecules, pre.bag_valid, valid)
    with pytest.raises(RuntimeError, match="stale signed library route layout"):
        assert_route_layout(plan, projection.flip(-1), molecules, pre.bag_valid, valid)
    with pytest.raises(RuntimeError, match="stale signed library route layout"):
        assert_route_layout(plan, projection, molecules.flip(-1), pre.bag_valid, valid)
    pre.bag_valid[0, 1] = False
    with pytest.raises(RuntimeError, match="stale signed library route layout"):
        assert_route_layout(plan, projection, molecules, pre.bag_valid, valid)
