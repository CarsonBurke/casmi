"""Independent tests for reciprocal measured isomer competition."""

import math

import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective


def reference(scores, groups, live):
    """Explicit 2×2 exchange and shared preference in each local contest."""
    rows = []
    for i, active in enumerate(live):
        terms = [scores.new_zeros(())]
        if active:
            for j in range(len(live)):
                if i == j or not live[j] or groups[j] != groups[i]:
                    continue
                u = scores[i, i] - scores[i, j]
                v = scores[j, j] - scores[j, i]
                terms.append(((u - v).abs() - (u + v)) / 2)
        rows.append(torch.logsumexp(torch.stack(terms), dim=0))
    return torch.stack(rows)


def test_correct_assignment_still_pushes_the_losing_spectrum():
    # A wins twice. The assignment margin is positive. Only B needs a correction.
    scores = torch.tensor([[3.0, 0.0], [1.0, 0.0]], requires_grad=True)
    loss = pair_objective.paired_loss(scores, torch.tensor([2, 2]), torch.tensor([True, True]))
    torch.testing.assert_close(loss, F.softplus(torch.ones(2)))
    (grad,) = torch.autograd.grad(loss.sum(), scores)
    torch.testing.assert_close(grad[0], torch.zeros(2))
    torch.testing.assert_close(grad[1], 2 * torch.sigmoid(torch.ones(2)) * torch.tensor([1.0, -1.0]))
    # The same exchange with no common preference already solves both rows.
    balanced = pair_objective.paired_loss(torch.eye(2), torch.tensor([2, 2]), torch.tensor([True, True]))
    assert (balanced < loss).all()


def test_ties_split_gradient_without_index_preference():
    scores = torch.zeros((2, 2), requires_grad=True)
    total = pair_objective.paired_loss(scores, torch.tensor([7, 7]), torch.tensor([True, True])).sum()
    torch.testing.assert_close(total, torch.tensor(2 * math.log(2)))
    (grad,) = torch.autograd.grad(total, scores)
    torch.testing.assert_close(grad, torch.tensor([[-0.5, 0.5], [0.5, -0.5]]))


def test_mixed_groups_padding_and_unequal_contests_match_reference_derivative():
    groups = torch.tensor([2, 2, 5, 2, 5, 6, 2, -1])
    live = torch.arange(len(groups)) < 6
    scores = torch.sin(torch.arange(64, dtype=torch.double)).reshape(8, 8).requires_grad_()
    actual = pair_objective.paired_loss(scores, groups, live)
    expected = reference(scores, groups, live)
    torch.testing.assert_close(actual, expected)
    coeff = torch.arange(8, dtype=scores.dtype) + 1
    (grad,) = torch.autograd.grad(actual @ coeff, scores)
    torch.testing.assert_close(grad, torch.autograd.grad(expected @ coeff, scores)[0])
    assert not grad[5:].any() and not grad[:, 5:].any()
    assert not grad[groups[:, None] != groups[None, :]].any()
    torch.testing.assert_close(grad.sum(1), torch.zeros(8, dtype=grad.dtype))


def test_relabeling_rows_together_and_adding_row_offsets_leave_the_loss_unchanged():
    g = torch.tensor([1, 2, 1, 1, 2])
    live = torch.tensor([True, True, True, False, True])
    perm = torch.tensor([4, 3, 2, 0, 1])
    x = torch.arange(25, dtype=torch.double).reshape(5, 5).cos()
    offsets = torch.tensor([0, -100, 7, 40, 10])[:, None]
    expected = pair_objective.paired_loss(x, g, live)[perm]
    actual = pair_objective.paired_loss((x + offsets)[perm][:, perm], g[perm], live[perm])
    torch.testing.assert_close(actual, expected)


def test_no_measured_rival_has_exact_zero_loss_and_gradient():
    x = torch.eye(4, requires_grad=True)
    for active in (True, False):
        value = pair_objective.paired_loss(x, torch.arange(4), torch.full((4,), active))
        assert not value.any()
        assert not torch.autograd.grad(value.sum(), x)[0].any()


@pytest.mark.parametrize("amp", [False, True])
def test_complete_objective_adds_only_the_measured_term(amp):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38151)
        model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
    indices = torch.tensor([[1, 2], [5, 0], [1, 4], [6, 7], [1, 2]])
    weights = torch.tensor([[0.7, 0.1], [0.2, 0.4], [0.2, 0.9], [0.5, 0.6], [0.7, 0.1]])
    bits = torch.eye(16)[[2, 4, 1, 0, 2]]
    composition = torch.tensor([1, 1, 1, 3, -1])
    live = composition >= 0
    bank = torch.eye(16)[5:10]
    groups = torch.tensor([1, 3, 5, -1, 1])
    correction = torch.tensor([1.3, 2.2, 1.1, 0.0, 1.3])
    args = (indices, weights, bits, composition, live, bank, groups, correction)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        original = isomer.objective(model, *args)
        query, _ = model.spectrum(indices, weights)
        scores = (query @ model.candidate(bits).T).float()
        expected = original[0] + reference(scores, composition, live).sum()
        result = pair_objective.objective(model, *args)
    assert result.shape == (5,)
    torch.testing.assert_close(result[1:], original[1:], rtol=0, atol=0)
    torch.testing.assert_close(result[0], expected)
    # Both terms share a matmul in the new loss. Separate references can
    # round their gradients separately in BF16, so compare full gradients
    # against the FP32 reference and check finiteness for both dtypes.
    gradients = torch.autograd.grad(result[0], tuple(model.parameters()))
    assert all(torch.isfinite(grad).all() for grad in gradients)
    if not amp:
        exact = torch.autograd.grad(expected, tuple(model.parameters()))
        for grad, target in zip(gradients, exact, strict=True):
            torch.testing.assert_close(grad, target, atol=2e-5, rtol=2e-5)
