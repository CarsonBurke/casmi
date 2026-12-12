"""Test probabilities, realized scores and the implicit utility gradient independently."""

import math

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.special import betainc, expit

from casmi.inverse import odds_allocation as oa


def truth(z, y, r, cutoff):
    q = z[np.isfinite(z)]
    if y >= len(z) or y < 0 or not np.isfinite(z[y]):
        return 0.0
    val = 0.0
    for k in range(1, cutoff + 1):
        if k < len(q):
            root = brentq(lambda t, k=k: expit((q - t) * r).sum() - k, q.min() - 50, q.max() + 50)
            x = expit((z[y] - root) * r)
            score = betainc(1 - 1 / r, 1 + 1 / r, x)
        else:
            score = 1.0
        val += score * (1.0 / k - (1.0 / (k + 1) if k < cutoff else 0))
    return val


@pytest.mark.parametrize("r", [2, 4])
def test_beta_utility_integral_and_derivative(r):
    d = torch.linspace(-5, 5, 81, dtype=torch.double, requires_grad=True)
    y = oa.reward(d, r)
    x = torch.sigmoid(r * d)
    reference = betainc(1 - 1 / r, 1 + 1 / r, x.detach().numpy())
    np.testing.assert_allclose(y.detach().numpy(), reference, atol=1e-12, rtol=2e-13)
    grad = torch.autograd.grad(y.sum(), d)[0]
    active = d != 0
    expected = r / oa.integral(r) * x * (1 - x) * (-d).exp()
    torch.testing.assert_close(grad[active], expected[active], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("r,cutoff", [(2, 1), (2, 25), (4, 25)])
def test_unordered_competitors_and_padding(r, cutoff):
    rng = np.random.default_rng(765)
    z = rng.normal(size=(8, 31))
    y = np.array([1, 0, 17, 0, 31, 31, 3, 18])
    z[0, :] = -np.inf
    z[1, 1:] = -np.inf
    z[2, ::2] = -np.inf
    z[3, :] = 0
    z[4, :] = -np.inf
    z[6, 3] = -np.inf
    q = torch.from_numpy(z).requires_grad_()
    result = oa.award(q, torch.from_numpy(y), r=r, cutoff=cutoff)
    ref = [truth(s, j, r, cutoff) for s, j in zip(z, y, strict=True)]
    np.testing.assert_allclose(result.detach().numpy(), ref, atol=1e-11, rtol=1e-12)
    result.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert q.grad[~q.isfinite()].count_nonzero() == 0
    assert q.grad[[0, 1, 4, 5, 6]].count_nonzero() == 0
    torch.testing.assert_close(q.grad.sum(-1), torch.zeros_like(q[:, 0]))


@pytest.mark.parametrize("r", [2, 4])
def test_implicit_gradient_and_tie_scale(r):
    q = torch.tensor([[0.2, -1.3, 0.6, 1.1], [1.0, 1.0, -0.5, 0]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([1, 0])
    assert torch.autograd.gradcheck(lambda z: oa.award(z, y, r=r), (q,), fast_mode=True)
    for cutoff in (1, 25):
        x = torch.zeros((1, 2), dtype=torch.double, requires_grad=True)
        scale = (4 if cutoff == 1 else 8) * oa.integral(r) / r
        (-scale * oa.award(x, torch.tensor([0]), r=r, cutoff=cutoff)).sum().backward()
        torch.testing.assert_close(x.grad, x.new_tensor([[-0.5, 0.5]]))


@pytest.mark.parametrize("r", [2, 4])
def test_posterior_report_is_optimal(r):
    # Exhaustive lattice of alternative reports. Check every posterior against all reports.
    p = torch.tensor([(i, j, 11 - i - j) for i in range(1, 10) for j in range(1, 11 - i)], dtype=torch.double)
    p /= p.sum(-1, keepdim=True)
    scores = torch.stack([oa.award(p.log(), torch.full((len(p),), i), r=r) for i in range(3)], 1)
    expected = p @ scores.T
    torch.testing.assert_close(expected.diagonal(), expected.amax(1))
    assert (expected.argmax(1) == torch.arange(len(p))).all()


@pytest.mark.parametrize("r", [2, 4])
def test_extreme_and_binary_ties_are_finite(r):
    z = torch.tensor([[300.0, -300.0, -float("inf")], [-1.0, -1.0, -1.0]], requires_grad=True)
    first = oa.award(z, torch.tensor([0, 2]), r=r)
    last = oa.award(z, torch.tensor([1, 0]), r=r)
    assert math.isclose(first[0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(last[0].item(), 0.5, abs_tol=1e-6)
    assert first[1] == last[1]
    first.sum().backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("arm", ["rank", "winner", "sharp"])
def test_award_composite_no_gradient_on_unreached_or_inactive(arm):
    from scripts.discovery.odds_allocation_fit import objective

    z = torch.tensor([[3.0, 3.0], [0, 0], [3, 1], [0.5, 0.2]], requires_grad=True)
    out = objective(z, torch.tensor([1, 2, 0, 2]), torch.tensor([True, True, False, False]), arm)
    assert out[4] == 1
    out[0].backward()
    torch.testing.assert_close(z.grad[0], torch.tensor([0.5, -0.5]))
    assert not z.grad[1:].any()
