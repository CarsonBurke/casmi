from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.isoformer.library_route_plan import assert_route_layout, stage_native_routes, staged_site_features
from casmi.isoformer.library_routes import NativeRouteIndex
from casmi.isoformer.library_topology import JointSiteContext, LibraryTopologyReadout
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import responsibilities
from test_isoformer_library_topology import _evidence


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
    shape = SimpleNamespace(units=1, members=1, cands=2, uspectra=1, weighted=False, queries=1)
    pre = SimpleNamespace(
        n_inst=2, bag_valid=torch.tensor([[True, True, False, False]]),
        scan_slot=torch.tensor([[0]]), bag_scan_idx=torch.zeros(1, 4, dtype=torch.long),
        bag_local_pos=torch.tensor([[3, 0, 2, 1]]), cell_slot_inst=None,
    )
    ev = _evidence(1, 2, 4)
    return v, shape, pre, ev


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
