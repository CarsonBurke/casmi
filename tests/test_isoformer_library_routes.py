import math

import torch

from casmi.isoformer.library_routes import NativeRouteIndex, joint_fragment_events
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import responsibilities


def _fixture():
    # Native formula capacity is 2. Formula 2 is a lattice item and would
    # alias instance 1, formula 0 if its key were packed without the guard.
    log_share = torch.tensor([math.log(3.), 0., math.log(2.), 0., float("nan")], requires_grad=True)
    zero = torch.zeros_like(log_share, requires_grad=False)
    table = EdgeTable(
        peak=torch.tensor([0, 0, 0, 1, 3]), table_row=torch.tensor([0, 1, 2, 0, 3]),
        iso=torch.zeros(5, dtype=torch.long), col=torch.zeros(5, dtype=torch.long),
        dmz=zero, ppm=zero, gate=zero, log_share=log_share, n=torch.tensor(4),
    )
    rp = responsibilities(table, P=3, T=3)
    routes = NativeRouteIndex(
        row_key=torch.tensor([0, 1, 2, torch.iinfo(torch.int64).max]),
        pair_row=torch.tensor([0, 0, 0, 1, 2, 3, 3], dtype=torch.int32),
        pair_frag=torch.tensor([0, 1, 2, 3, 0, 1, 1], dtype=torch.int32), n_pairs=torch.tensor(5),
    )
    top_low_bit = -(1 << 63)
    frag_lo = torch.tensor([top_low_bit, 0, 2, top_low_bit + 2])
    frag_hi = torch.tensor([0, 1, 0, 1])
    peak_spec = torch.tensor([0, 1, 1])
    inst_peak = torch.tensor([[[1, 0, 2, 0], [0, 1, -1, 2]]])
    active = torch.tensor([[[True, True, True, False], [True, True, True, True]]])
    core = torch.tensor([[[[top_low_bit, 0], [0, 1]], [[0, 1], [top_low_bit, 0]]]])
    modified = torch.tensor([[[[0, 1], [top_low_bit, 0]], [[top_low_bit, 0], [0, 1]]]])
    pair_valid = torch.tensor([[[True, False], [True, False]]])
    return routes, frag_lo, frag_hi, peak_spec, table, rp, inst_peak, active, core, modified, pair_valid


def test_joint_events_bind_physical_instance_candidate_and_native_bits():
    inputs = _fixture()
    core, modified = joint_fragment_events(*inputs, formula_stride=2, live_pi=True)
    torch.testing.assert_close(core, torch.tensor([[[[1., 0.], [1/6, 0.], [0., 0.], [0., 0.]],
                                                    [[1/6, 0.], [0., 0.], [0., 0.], [0., 0.]]]]))
    torch.testing.assert_close(modified, torch.tensor([[[[0., 0.], [1/3, 0.], [0., 0.], [0., 0.]],
                                                        [[1/3, 0.], [1., 0.], [0., 0.], [0., 0.]]]]))
    # An unknown route and the lattice item retain posterior mass while
    # abstaining in both compared events.
    torch.testing.assert_close((core + modified)[0, 0, 1, 0], torch.tensor(.5))


def test_joint_event_live_pi_has_identical_forward_and_correct_gradient():
    inputs = _fixture()
    control = joint_fragment_events(*inputs, formula_stride=2, live_pi=False)
    live = joint_fragment_events(*inputs, formula_stride=2, live_pi=True)
    for a, b in zip(control, live, strict=True):
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
        assert not a.requires_grad
    live[0][0, 0, 1, 0].backward()
    table = inputs[4]
    torch.testing.assert_close(table.log_share.grad, torch.tensor([1/12, -1/36, -1/18, 0., 0.]))


def test_missing_edges_and_drawn_routes_abstain_without_breaking_backward():
    inputs = list(_fixture())
    inputs[0] = inputs[0]._replace(n_pairs=torch.tensor(0))
    for _ in range(2):
        out = joint_fragment_events(*inputs, formula_stride=2, live_pi=True)
        assert out[0].shape == out[1].shape == (1, 2, 4, 2)
        loss = out[0].sum() + out[1].sum()
        assert loss.item() == 0.
        loss.backward(retain_graph=True)
        assert torch.count_nonzero(inputs[4].log_share.grad).item() == 0
        inputs[7] = torch.zeros_like(inputs[7])


def test_a_formula_with_routes_in_another_instance_does_not_ground_the_peak():
    inputs = list(_fixture())
    table = inputs[4]._replace(table_row=torch.tensor([0, 1, 2, 1, 3]))
    inputs[4:6] = table, responsibilities(table, P=3, T=3)
    out = joint_fragment_events(*inputs, formula_stride=2, live_pi=True)
    for event in out:
        assert event[0, 0, 0, 0].item() == 0.
        assert event[0, 1, 1, 0].item() == 0.
        assert event[0, 0, 1, 0].item() > 0.


def _dose(inputs):
    from casmi.isoformer.library_route_dose import measure_route_dose

    invariant = torch.full((*inputs[6].shape, 2), .5)
    return measure_route_dose(
        *inputs, invariant, torch.zeros_like(invariant), torch.tensor([[2., 3., 4., 5.]]), formula_stride=2,
    )


def test_dose_counts_native_retained_intensity_once_and_verifies_vjp():
    with torch.inference_mode():
        dose = _dose(_fixture())
    assert (dose["signed_peaks"], dose["varied_peaks"], dose["gradient_peaks"]) == (6, 2, 2)
    assert (dose["signed_tic"], dose["varied_tic"], dose["gradient_tic"]) == (67., 13., 13.)
    assert (dose["multi_edge_peaks"], dose["multi_edge_tic"]) == (2, 13.)
    assert (dose["signed_alignment"], dose["varied_alignment"]) == (3., 1.)
    assert (dose["signed_events"], dose["varied_events"]) == (12, 4)
    assert dose["forward_bitwise"]
    assert dose["vjp_events"] == 1 and dose["vjp_max_ref_abs"] > 0 and dose["vjp_close"]


def test_dose_same_formula_aliases_and_single_items_carry_no_variation():
    inputs = list(_fixture())
    table = inputs[4]._replace(
        table_row=torch.tensor([0, 0, 0, 0, 3]),
        iso=torch.tensor([0, 1, 2, 0, 0]),
        col=torch.tensor([2, 0, 6, 0, 0]),
    )
    inputs[4:6] = table, responsibilities(table, P=3, T=3)
    dose = _dose(inputs)
    assert dose["signed_peaks"] == 6 and dose["varied_peaks"] == dose["gradient_peaks"] == 0
    assert dose["multi_edge_peaks"] == 2 and dose["multi_edge_tic"] == 13.
    assert dose["forward_bitwise"] and dose["vjp_events"] == 0


def test_dose_distinguishes_event_variation_from_a_clipped_native_gradient():
    inputs = list(_fixture())
    table = inputs[4]._replace(log_share=torch.full((5,), -100.))
    inputs[4:6] = table, responsibilities(table, P=3, T=3)
    dose = _dose(inputs)
    assert dose["signed_peaks"] == 6 and dose["varied_peaks"] == 2
    assert dose["gradient_peaks"] == dose["vjp_events"] == 0
    assert dose["forward_bitwise"]
