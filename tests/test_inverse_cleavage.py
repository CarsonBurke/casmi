"""Local invariants of the conditional bond-break point process."""

import pytest
import torch

from casmi.inverse import cleavage
from casmi.inverse.cleavage_pack import Batch


def example():
    # Two candidates, three real cuts. Two events share a peak on the
    # first candidate and one more supports the opposite direction of cut 1.
    torch.manual_seed(19)
    cut = torch.zeros(4, 24, dtype=torch.uint8)
    hit = torch.zeros(6, 8, dtype=torch.uint8)
    hit[:, :3] = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 1, 1], [0, 0, 0], [2, 0, 0], [0, 0, 0]])
    b = Batch(
        cut,
        cut,
        cut.new_zeros(4, 2, 4),
        torch.tensor([0, 0, 1, 0], dtype=torch.int32),
        torch.arange(4) < 3,
        hit,
        torch.tensor([0, 1, 1, 2, 2, 0], dtype=torch.int32),
        torch.arange(6) < 5,
        torch.tensor(False),
    )
    return b, torch.randn(4, 2, 32), torch.randn(6, 32), torch.ones(1), 2, 3


@pytest.mark.parametrize("paired", [False, True])
def test_orientation_padding_and_backprop(paired):
    b, x, events, *args = example()
    net = cleavage.Reader(paired=paired)
    x.requires_grad_()
    events.requires_grad_()
    z = net(b, x, events, *args)
    z.sum().backward()
    assert z.shape == (1, 2)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert not x.grad[-1].any() and not events.grad[-1].any()
    assert events.grad[0].abs().sum() > 0
    hit = b.hit.clone()
    hit[:, 2] = 1 - hit[:, 2]
    reversed_score = net(b._replace(hit=hit), x.flip(1), events, *args)
    torch.testing.assert_close(z, reversed_score)
    rewired = net(b, x, events, *args, rewire=True)
    assert not torch.isclose(z[0, 0], rewired[0, 0])
    torch.testing.assert_close(z[0, 1], rewired[0, 1])
    assert cleavage.redirect(b, 2).tolist() == [1, 0, 0, 2, 2, 0]


def test_exact_marginal_likelihood_and_absence():
    b, x, events, *args = example()
    net = cleavage.Reader(paired=True)
    for p in net.parameters():
        p.data.zero_()
    score = net(b, x, events, *args)
    rate = 0.035
    # Candidate 0 offers two explanations of one peak, then one of another.
    masses = torch.tensor([[2, 1], [1, 1]]) * rate * 8
    exact = masses.log1p().sum(1) - torch.tensor([4, 2]) * rate
    torch.testing.assert_close(score[0], exact)
    absent = net(b._replace(hit_live=torch.zeros_like(b.hit_live)), x, events, *args)
    torch.testing.assert_close(absent[0], -torch.tensor([4, 2]) * rate)
    blank = net(b._replace(hit_live=~b.hit_live & False, cut_live=~b.cut_live & False), x, events, *args)
    assert not blank.any()


def test_feedback_excludes_self_and_all_other_cuts():
    addr = torch.tensor([1, 1, 0, 2], dtype=torch.int32)
    msg = torch.tensor([[2.0], [3.0], [5.0], [7.0]], requires_grad=True)
    same, other = cleavage.neighbours(addr, msg, 4)
    assert same.tolist() == [[3.0], [2.0], [0.0], [0.0]]
    assert other.tolist() == [[5.0], [5.0], [5.0], [0.0]]
    (same[0] + other[0]).sum().backward()
    assert msg.grad.tolist() == [[0.0], [1.0], [1.0], [0.0]]
