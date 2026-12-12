"""Frozen, sampled and full-gradient Forward must train the same ranking bridge."""

import test_joint_forward_pairformer_v33 as joint_fixture
import torch
from torch import nn

from casmi.v33.joint_forward_pairformer import (
    _build_row_pair_csr,
    _compute_channel_conditioned_row_col_states,
    _fragment_slot_moments,
    _project_fragment_moments,
)

toy_world = joint_fixture.toy_world


def test_projection_commutes_with_conditioned_posterior_including_empty_lanes():
    slots = torch.tensor([[1.0, 2.0], [0.2, -0.4], [-4.0, 2.0]], requires_grad=True)
    logits = torch.tensor([[1.0, -torch.inf], [3.0, 2.0], [2.0, -torch.inf]], requires_grad=True)
    proj = nn.Sequential(nn.RMSNorm(2), nn.Linear(2, 3))
    with torch.no_grad():
        proj[0].weight.copy_(torch.tensor([1.7, -0.2]))
        proj[1].bias.fill_(0.8)

    # Row 1 has no fragments. Row 0 has no support in lane 1. Row 2 has
    # both lanes and shares a fragment with row 0.
    csr = _build_row_pair_csr(torch.tensor([0, 2, 0]), n_rows=3)
    frag = torch.tensor([1, 1, 0])
    moments, _, inv = _compute_channel_conditioned_row_col_states(
        torch.tensor([0, 1, 2, 5, 0]),
        logits,
        *csr,
        frag,
        _fragment_slot_moments(slots),
        torch.zeros(3),
        n_items=2,
        d_fp=3,
    )
    # Partial mass on the final peak exercises the linear bias term.
    posterior = torch.tensor(
        [[0.6, 0.0, 0.0, 0.4, 0.0], [0.0, 0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.3]]
    )
    actual = _project_fragment_moments(posterior @ moments[inv], proj)
    expected = proj(slots)
    mixed = torch.softmax(logits[[0, 2], 0], dim=0) @ expected[[1, 0]]
    expected = torch.stack([0.6 * mixed + 0.4 * expected[1], torch.zeros_like(mixed), 0.3 * mixed])
    torch.testing.assert_close(actual, expected)
    variables = (slots, logits, *proj.parameters())
    actual_grad = torch.autograd.grad(actual.square().sum(), variables)
    expected_grad = torch.autograd.grad(expected.square().sum(), variables)
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b)


def test_bridge_uses_all_candidates_in_frozen_sampled_and_full_modes(toy_world):
    args = (toy_world["bags"][:2], toy_world["ms"], toy_world["packed"])
    n_adducts = len(toy_world["adducts"])
    reference = None
    for frozen, k_grad in ((False, 2), (False, 6), (True, 2)):
        model = joint_fixture._make_joint_model(n_adducts, k_grad=k_grad, freeze_forward=frozen)
        out = model(*args, return_debug=True)
        if reference is None:
            # Only candidates with no Forward gradient in the hybrid pass.
            held = out["cand_valid"] & ~out["is_in_k_grad"]
            assert held.any()
        out["frag_post"][held].square().sum().backward()
        if frozen:
            assert all(p.grad is None for p in model.forward_model.parameters())
        values = [out["ll_total"], out["frag_post"]]
        for p in model.frag_post_proj.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            values.append(p.grad)
        if reference is None:
            reference = [v.detach() for v in values]
        else:
            for x, y in zip(reference, values, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_context_gradient_cannot_reach_live_forward_via_unexplained_summary(toy_world):
    model = joint_fixture._make_joint_model(len(toy_world["adducts"]), k_grad=6)
    out = model(toy_world["bags"][:2], toy_world["ms"], toy_world["packed"])
    out["ll_total_stream_b"].square().sum().backward()
    assert model.pairformer.stream_b.ctx_fc2.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.forward_model.parameters())
    assert all(p.grad is None for p in model.frag_post_proj.parameters())
