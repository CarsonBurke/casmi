"""CPU training kernel checks against the independent Torch implementation."""

import numpy as np
import torch

from scripts.v34.nomination_fit import Choice, choice_loss
from scripts.v34.tail_fit import compare, grade, rr_cost
from scripts.v34.tail_loss import expected_rr25


def test_ragged_rr_gradient_matches_torch():
    sizes = np.array([2, 4, 8, 42, 6, 2])
    starts = np.r_[0, sizes.cumsum()]
    local = np.array([1, 0, 2, 30, 5, 0])
    values = np.sin(np.arange(starts[-1])) * 2
    loss, grad = rr_cost(values, starts, starts[:-1] + local)
    scores = torch.tensor(values, requires_grad=True)
    padded = torch.nn.utils.rnn.pad_sequence(
        scores.split(sizes.tolist()), batch_first=True, padding_value=-torch.inf
    )
    ref = (1 - expected_rr25(padded, torch.tensor(local))).sum()
    ref.backward()
    np.testing.assert_allclose(loss, ref.item(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(grad, scores.grad.numpy(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.add.reduceat(grad, starts[:-1]), 0, atol=1e-14)


def test_pair_slope_and_tie_grade():
    z = np.zeros(4)
    start = np.array([0, 2, 4])
    target = np.array([1, 2])
    slate = Choice.make(start, target)
    np.testing.assert_allclose(4 * rr_cost(z, start, target)[1], choice_loss(z, slate, None)[1])
    rr, info = grade(slate, z)
    np.testing.assert_allclose(rr, 0.75)
    assert info["top1"] == 0.5


def test_paired_component_aggregation():
    result = compare(np.array([1, 0.5, 1, 0.5]), np.array([0.5, 1, 0.5, 1]), np.array(["a", "a", "b", "b"]))
    assert result["ci"] == [0, 0]
    assert result["gain"] == result["damage"] == 0.25
