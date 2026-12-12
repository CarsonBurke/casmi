"""Adversarial checks on the boundary between single-query scores and paired supervision."""

import pytest
import torch

from casmi.v34.response import ResponseReader, paired_loss


@pytest.fixture
def scans():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        model = ResponseReader(7, width=16)
        x = torch.randn(4, 5, 2, 7)
        q = torch.randn(4, 5, 8)
    valid = torch.tensor([
        [True, False, True, True, False],
        [False, True, True, False, True],
        [True, False, False, False, False],
        [False, False, False, False, False],
    ])
    x[~valid] = torch.nan
    q[~valid] = torch.nan
    return model, x, q, valid


@pytest.mark.parametrize("precision", [torch.float32, torch.bfloat16])
def test_no_side_channel_from_acquisition_slot_or_partner(scans, precision):
    model, x, q, valid = scans
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == torch.bfloat16):
        reference = model(x, q, valid)
        # Issue an odd number of unrelated requests. The same measurement
        # appears on both sides of a putative pair, then after another scan.
        ids = torch.tensor([0, 0, 2, 1, 0])
        evidence, context, keep = x[ids], q[ids], valid[ids]
        evidence[4] = evidence[4].flip(1)
        prediction = model(evidence, context, keep)
        evidence[1:4].fill_(1234)
        context[1:4].fill_(-4321)
        keep[1:4] = True
        attacked = model(evidence, context, keep)
    for before, after, poisoned in zip(reference, prediction, attacked, strict=True):
        torch.testing.assert_close(before[0], after[1])
        torch.testing.assert_close(before[0], -after[4])
        torch.testing.assert_close(after[[0, 4]], poisoned[[0, 4]], atol=0, rtol=0)
    assert prediction.margin[0].abs() > 0


@pytest.mark.parametrize("layers", [0, 2])
def test_information_can_move_between_ions_but_never_between_scans(scans, layers):
    _, x, q, valid = scans
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        model = ResponseReader(7, width=16, layers=layers)
    # Make every measured ion in scan 0 equally plausible except ion 2.
    # A signal at the common ion 0 must have arrived through attention.
    x[0, :, 1] = x[0, :, 0]
    x[0, 2, 1, 0] += 1
    x.requires_grad_()
    q.requires_grad_()
    out = model(x, q, valid)
    dx, dq = torch.autograd.grad(out.contributions[0, 0], (x, q))
    for gradient in (dx, dq):
        assert torch.isfinite(gradient).all()
        assert not gradient[~valid].any()
        assert not gradient[1:].any()
    if layers:
        assert dx[0, 2].abs().sum() > 0
        assert dq[0, 2].abs().sum() > 0
    else:
        assert not dx[0, 2].any()
        assert not dq[0, 2].any()
        assert out.contributions[0, 0] == 0


def test_relabeling_a_pair_preserves_weighted_loss_and_parameter_gradient(scans):
    model, x, q, valid = scans
    side = torch.tensor([0, 1, 0, 1])[:, None]
    shared = valid & torch.tensor([True, True, False, False, False])
    labels = torch.where(shared, 2, side)
    # Labels describe the current scan over its partner, even after relabeling.
    ratio = torch.tensor([0.8, -0.8, 1.1, 0.])[:, None].expand_as(valid)
    weight = torch.tensor([1.75, 0.6])

    def evaluate(order, swapped):
        evidence = x[order]
        evidence[swapped] = evidence[swapped].flip(2)
        presence = labels[order]
        flip = swapped[:, None] & (presence < 2)
        presence = torch.where(flip, 1 - presence, presence)
        out = model(evidence, q[order], valid[order])
        cost = paired_loss(out, valid[order], presence, ratio[order], shared[order], weight[order[::2] // 2])
        return cost, torch.autograd.grad(cost.sum(), tuple(model.parameters()))

    costs, grads = evaluate(torch.arange(4), torch.zeros(4, dtype=torch.bool))
    # Move pair 1 before pair 0 and reverse only pair 0's graphs and scans.
    relabeled, new_grads = evaluate(torch.tensor([2, 3, 1, 0]), torch.tensor([False, False, True, True]))
    torch.testing.assert_close(costs, relabeled.flip(0))
    for grad, new in zip(grads, new_grads, strict=True):
        torch.testing.assert_close(grad, new)
