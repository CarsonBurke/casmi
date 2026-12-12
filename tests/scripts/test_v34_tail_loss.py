"""Synthetic full-slate checks independent of the race integral."""

import itertools
import math

import pytest
import torch

from scripts.v34.tail_loss import expected_rr25, tail_loss


def _enumerate(scores, target):
    # Sequential sampling without replacement, including all suffix orders.
    orders = list(itertools.permutations(range(len(scores))))
    ordered = scores[torch.tensor(orders)]
    remaining = ordered.flip(1).logcumsumexp(1).flip(1)
    probability = (ordered - remaining).sum(1).exp()
    rewards = scores.new_tensor([1 / (order.index(target) + 1) for order in orders])
    return probability @ rewards


@pytest.mark.parametrize("row", [[0.0, 0.0], [2.1, -0.7, 1.3, -2.5, 1.3], [-6.0, 7.0, 0.0]])
def test_permutations_and_gradients(row):
    scores = torch.tensor(row, dtype=torch.double, requires_grad=True)
    actual = expected_rr25(scores.expand(len(row), -1), torch.arange(len(row)))
    for i, rr in enumerate(actual):
        exact = _enumerate(scores, i)
        torch.testing.assert_close(rr, exact, atol=1e-11, rtol=0)
        grad = torch.autograd.grad(rr, scores, retain_graph=True)[0]
        reference = torch.autograd.grad(exact, scores)[0]
        torch.testing.assert_close(grad, reference, atol=1e-11, rtol=0)


def test_tie_straddling_cutoff_and_swap_gradient():
    # 24 certain winners, then truth races one rival for the last paid rank.
    scores = torch.tensor([[1000.0] * 24 + [0.0, 0.0, -1000.0]], requires_grad=True)
    rr = expected_rr25(scores, torch.tensor([25]))
    torch.testing.assert_close(rr, torch.tensor([0.5 / 25]))
    rr.sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[0.0] * 24 + [-0.01, 0.01, 0.0]]))


def test_complete_tied_slate_includes_tail():
    scores = torch.zeros((1, 64), dtype=torch.double)
    rr = expected_rr25(scores, torch.tensor([63]))
    assert rr.item() == pytest.approx(sum(1 / r for r in range(1, 26)) / 64, abs=1e-10)


def test_miss_is_supervised_but_never_occupies_a_slot():
    pad = -torch.inf
    scores = torch.tensor([[pad, 2.0], [3.0, 4.0], [pad, pad]], requires_grad=True)
    absence = torch.zeros(3, requires_grad=True)
    loss = tail_loss(scores, torch.tensor([1, -1, -1]), absence)
    torch.testing.assert_close(loss, torch.tensor([0.0, 1.0, 1.0]) + math.log(2))
    loss.sum().backward()
    torch.testing.assert_close(scores.grad, torch.zeros_like(scores))
    torch.testing.assert_close(absence.grad, torch.tensor([0.5, -0.5, -0.5]))


def test_empty_and_invalid_truth():
    assert expected_rr25(torch.empty(1, 0), torch.tensor([-1])).item() == 0
    with pytest.raises(ValueError, match="finite truth"):
        expected_rr25(torch.tensor([[1.0, -torch.inf]]), torch.tensor([1]))


def test_padded_training_precision_against_double():
    scores = torch.linspace(-4, 4, 96).reshape(2, 48).requires_grad_()
    target = torch.tensor([20, 46])
    padded = torch.nn.functional.pad(scores, (0, 3), value=-torch.inf)
    actual = expected_rr25(padded, target)
    reference = expected_rr25(scores.double(), target)
    torch.testing.assert_close(actual, reference.float(), atol=1e-7, rtol=1e-6)
    grad = torch.autograd.grad(actual.sum(), scores)[0]
    exact = torch.autograd.grad(reference.sum(), scores)[0]
    torch.testing.assert_close(grad, exact, atol=1e-7, rtol=1e-6)
