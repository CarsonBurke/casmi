"""Independent reciprocal comparisons for the structural evidence objective."""

import math

import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import exchange, isomer, pair_objective


def reference(logits, bits, groups, live, prior):
    """Enumerate measured positive-negative pairs for each changing coordinate."""
    evidence = logits - prior
    result = evidence.new_zeros(())
    for group in groups[live].unique():
        members = torch.where(live & (groups == group))[0]
        per_feature = []
        for k in range(bits.shape[1]):
            labels = bits[members, k].bool()
            pos, neg = members[labels], members[~labels]
            if len(pos) and len(neg):
                terms = [
                    (F.softplus(-evidence[i, k]) + F.softplus(evidence[j, k])) / 2 for i in pos for j in neg
                ]
                per_feature.append(torch.stack(terms).mean())
        if per_feature:
            result = result + len(members) * torch.stack(per_feature).mean()
    return result


def test_all_pairs_value_and_gradients_with_padding_and_unequal_counts():
    groups = torch.tensor([1, 1, 1, 2, 3, 1, 2, 1])
    live = torch.arange(8) < 7
    bits = torch.tensor(
        [[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 1], [0, 1, 0], [0, 0, 0]],
        dtype=torch.double,
    )
    prior = torch.tensor([-5, 2, 0], dtype=torch.double)
    logits = torch.arange(24, dtype=torch.double).cos().reshape_as(bits).requires_grad_()
    args = bits, groups, live, prior
    actual = exchange.penalty(logits, *args)
    expected = reference(logits, *args)
    torch.testing.assert_close(actual, expected)
    (grad,) = torch.autograd.grad(actual, logits)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, logits)[0])
    assert not grad[[4, 7]].any()
    assert not grad[:, 2].any()
    shift = torch.tensor([5.0, -3, 11])
    torch.testing.assert_close(exchange.penalty(logits + shift, bits, groups, live, prior + shift), expected)


def test_same_winner_on_both_queries_costs_more_at_fixed_exchange():
    bits = torch.tensor([[1.0], [0.0]])
    args = bits, torch.ones(2), torch.ones(2, dtype=torch.bool), torch.zeros(1)
    evidence = torch.tensor([[2.0], [-2.0]])
    offset = torch.tensor(3.0, requires_grad=True)
    cost = exchange.penalty(evidence + offset, *args)
    assert cost > exchange.penalty(evidence, *args)
    assert torch.autograd.grad(cost, offset)[0] > 0
    center = torch.tensor(0.0, requires_grad=True)
    assert torch.autograd.grad(exchange.penalty(evidence + center, *args), center)[0].abs() < 1e-6


def test_model_can_hide_local_errors_in_an_identical_normalized_score_matrix():
    bits = torch.tensor([[1.0, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]])
    balanced = torch.tensor([[2.0, 2, -2, -2, 2, -2], [-2, -2, 2, 2, 2, -2]])
    hidden = balanced.clone()
    hidden[0] = torch.tensor([4, 0, -2, -2, 0, 0])
    columns = F.normalize(bits).T
    torch.testing.assert_close(F.normalize(balanced) @ columns, F.normalize(hidden) @ columns)
    args = bits, torch.ones(2), torch.ones(2, dtype=torch.bool), torch.zeros(6)
    assert exchange.penalty(hidden, *args) > exchange.penalty(balanced, *args)


def test_no_feature_contrast_has_zero_loss_and_gradient():
    bits = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 0]])
    evidence = torch.tensor([[1000.0, -1000]] * 4, requires_grad=True)
    for active in (3, 0):
        value = exchange.penalty(
            evidence, bits, torch.tensor([2, 2, 1, 2]), torch.arange(4) < active, torch.zeros(2)
        )
        assert value == 0
        assert not torch.autograd.grad(value, evidence)[0].any()


def test_rare_endpoint_balances_256_opponents_under_autocast():
    # BF16 round-to-even would make the last contrast disappear.
    bits = torch.ones(257, 1)
    bits[0] = 0
    evidence = torch.zeros_like(bits, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = exchange.penalty(
            evidence, bits, torch.ones(257), torch.ones(257, dtype=torch.bool), torch.zeros(1)
        )
    torch.testing.assert_close(loss, torch.tensor(257 * math.log(2)))
    (gradient,) = torch.autograd.grad(loss, evidence)
    torch.testing.assert_close(gradient[0], torch.tensor([257 / 4]))
    torch.testing.assert_close(gradient[1:], torch.full((256, 1), -257 / (4 * 256)))


@pytest.mark.parametrize("amp", [False, True])
def test_joint_objective_matches_paired_control_plus_bit_reference(amp):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38232)
        model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
        model.prior.copy_(torch.linspace(-4, 0, 16))
    indices = torch.tensor([[0, 1], [1, 2], [5, 6], [7, 2], [0, 1]])
    weights = torch.tensor([[0.4, 0.6], [0.5, 0.5], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    bits = torch.eye(16)[[3, 9, 5, 12, 3]]
    groups = torch.tensor([1, 2, 1, 1, -1])
    live = groups != -1
    args = (indices, weights, bits, groups, live, torch.eye(16)[:3], torch.tensor([1, 2, -1]), torch.zeros(3))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        paired = pair_objective.objective(model, *args)
        _, logits = model.spectrum(indices, weights)
        expected = paired[0] + reference(logits, bits, groups, live, model.prior)
        values = exchange.objective(model, *args)
    assert values.shape == (5,)
    torch.testing.assert_close(values[1:], paired[1:], rtol=0, atol=0)
    torch.testing.assert_close(values[0], expected)
    gradients = torch.autograd.grad(values[0], tuple(model.parameters()))
    assert all(torch.isfinite(grad).all() for grad in gradients)
    if not amp:
        direct = torch.autograd.grad(expected, tuple(model.parameters()))
        for actual, target in zip(gradients, direct, strict=True):
            torch.testing.assert_close(actual, target, rtol=2e-5, atol=2e-5)
