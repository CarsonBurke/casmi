"""Checks of a gradient estimator against conditional finite-population sums."""

import itertools
import math

import pytest
import torch

from casmi.inverse import isomer, pair_objective, risk


def gradients(x, y, g, live, ng, lw, *, fn=risk.expanded):
    x = x.detach().requires_grad_()
    y = y.detach().requires_grad_()
    z = fn(x, y, g, live, ng, lw)
    coeff = torch.arange(len(z), dtype=z.dtype) + 1
    return z.detach(), *torch.autograd.grad(z @ coeff, (x, y))


def test_condition_on_each_included_candidate_against_exhaustive_subsets():
    # Each two-row sample has a different normalization. Explicitly compute
    # the denominator under known inclusion of one candidate, measuring the
    # other two identity masses exactly and expanding the remaining draw.
    x = torch.tensor([[1.1, -1.0], [0.8, -0.1]], dtype=torch.double)
    mass = torch.tensor([[1, 2, 4, 20, 300], [6, 3, 17, 1, 3]], dtype=x.dtype)
    g = torch.tensor([2, 2])
    live = torch.ones_like(g, dtype=torch.bool)
    w = 5 / 2
    correction = torch.full((2,), math.log(w), dtype=x.dtype)
    for subset in itertools.combinations(range(5), 2):
        selected = mass[:, subset]
        loss, measured, sampled = gradients(x, selected.log(), g, live, g, correction)
        for i in range(2):
            a = x[i].exp().sum().item()
            z = a + w * selected[i].sum().item()
            assert loss[i] == pytest.approx(math.log(z) - x[i, i].item())
            assert measured[i, 1 - i] == pytest.approx((i + 1) * x[i, 1 - i].exp().item() / z)
            for j in range(2):
                t = selected[i, j].item()
                d = a + t + 4 * selected[i, 1 - j].item()
                assert sampled[i, j] == pytest.approx((i + 1) * w * t / math.sqrt(z * d))
        torch.testing.assert_close(measured.sum(1), -sampled.sum(1))


@pytest.mark.parametrize("size", [0, 1, 31, 32])
def test_complete_draw_matches_the_ordinary_loss_and_gradients_even_with_inactive_owners(size):
    n = 6
    g = torch.tensor([2, 3, 2, 7, 3, -1])
    live = torch.arange(n) < 4
    ng = torch.arange(size * 3) % 3 + 1
    ng = torch.cat((ng, torch.full((50,), -1)))
    x = torch.sin(torch.arange(n * n, dtype=torch.double)).reshape(n, n)
    y = torch.cos(torch.arange(n * len(ng), dtype=torch.double)).reshape(n, len(ng))
    args = (x, y, g, live, ng, torch.zeros(len(ng), dtype=x.dtype))
    out = gradients(*args)
    ref = gradients(*args, fn=isomer._expanded)
    for u, v in zip(out, ref, strict=True):
        torch.testing.assert_close(u, v)
    assert not out[0][3:].any()
    assert not out[2][:, ng < 0].any()
    assert not out[1][:, ~live].any()


def test_empty_catalogue_arbitrary_query_offsets_and_no_gradient_to_wrong_compositions():
    groups = torch.tensor([3, 7, 3])
    ng = torch.empty(0, dtype=torch.long)
    rows = torch.ones(3, dtype=torch.bool)
    x = torch.arange(9, dtype=torch.double).reshape(3, 3)
    y = torch.empty((3, 0), dtype=torch.double)
    empty = gradients(x, y, groups, rows, ng, y.new_empty(0))
    assert not empty[1][groups[:, None] != groups[None, :]].any()
    assert not empty[0][1]
    ng = torch.tensor([7, 3, -1, 3, 7, 4])
    y = torch.linspace(-4, 6, 18, dtype=x.dtype).reshape(3, 6)
    offsets = torch.tensor([1000, -300, 40], dtype=x.dtype)[:, None]
    lw = torch.log(torch.tensor([83, 11, 1, 11, 83, 1], dtype=x.dtype))
    out = gradients(x, y, groups, rows, ng, lw)
    shifted = gradients(x + offsets, y + offsets, groups, rows, ng, lw)
    for a, b in zip(out, shifted, strict=True):
        torch.testing.assert_close(a, b)
    assert not out[2][groups[:, None] != ng[None, :]].any()


def test_dominant_rival_correction_preserves_bounded_second_moment():
    g = torch.zeros(1, dtype=torch.long)
    live = torch.tensor([True])
    ng = torch.zeros(32, dtype=torch.long)
    w = 10000 / 32
    lw = torch.full((32,), math.log(w))
    for value in (0.0, 100.0):
        y = torch.full((1, 32), -200.0, dtype=torch.bfloat16)
        y[0, 0] = value
        args = (torch.zeros((1, 1), dtype=y.dtype), y, g, live, ng, lw)
        loss, positive, sampled = gradients(*args)
        assert loss.isfinite().all() and sampled.isfinite().all()
        assert not sampled[0, 1:].any()
        assert sampled[0, 0] == -positive[0, 0]
        z = math.exp(-value)
        assert sampled[0, 0].item() / w == pytest.approx(1 / math.sqrt((z + w) * (z + 1)), rel=0.004)
        assert sampled.square().sum() / w <= 1.01


def test_group_width_limit_fails_closed():
    with pytest.raises(RuntimeError, match="32"):
        risk.expanded(
            torch.ones(1, 1),
            torch.ones(1, 33),
            torch.tensor([2]),
            torch.tensor([True]),
            torch.full((33,), 2),
            torch.zeros(33),
        )


@pytest.mark.parametrize("amp", [False, True])
def test_no_change_to_paired_diagnostics_and_finite_model_gradient(amp):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38232)
        model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
    args = (
        torch.tensor([[0, 3], [6, 1], [3, 5], [2, 6]]),
        torch.full((4, 2), 0.5),
        torch.eye(16)[:4],
        torch.tensor([3, 4, 3, -1]),
        torch.tensor([True, True, True, False]),
        torch.eye(16)[4:10],
        torch.tensor([4, 3, 4, 3, 8, -1]),
        torch.tensor([2.0, 3.0, 2.0, 3.0, 0.0, 0.0]),
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        old = pair_objective.objective(model, *args)
        current = risk.objective(model, *args)
    torch.testing.assert_close(current, old)
    grads = torch.autograd.grad(current[0], tuple(model.parameters()))
    assert all(torch.isfinite(x).all() for x in grads)
