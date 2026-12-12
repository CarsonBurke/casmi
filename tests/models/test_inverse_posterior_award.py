import math

import numpy as np
import pytest
import torch

from casmi.inverse.posterior_award import award_loss, posterior_loss


def oracle(p, y, tau, cutoff, valid, *, jacobian=False):
    """Independent dense bisection over all capacities."""
    k = np.arange(1, cutoff + 1)
    p = p[:, None, :]
    valid = valid[:, None, :]
    lo = np.full((len(p), cutoff, 1), -2.0)
    hi = np.ones_like(lo)
    for _ in range(55):
        center = 0.5 * (lo + hi)
        a = np.clip((p - center) / tau, 0, 1) * valid
        high = a.sum(-1, keepdims=True) > np.minimum(k[None, :, None], valid.sum(-1, keepdims=True))
        lo, hi = np.where(high, center, lo), np.where(high, hi, center)
    pred = np.take_along_axis(np.pad(a, ((0, 0), (0, 0), (0, 1))), y[:, None, None], axis=2)[:, :, 0]
    gaps = 1 / k - np.r_[1 / k[1:], 0]
    loss = 1 + (0.5 * tau * (a * a).sum(-1) - pred) @ gaps
    if not jacobian:
        return loss
    # On a fixed face da/dp is the centering map on active positions
    # divided by tau. All saturated or unavailable coordinates have zero
    # derivative. Compute it independently of the sorted implementation.
    indicator = np.arange(p.shape[-1])[None, None, :] == y[:, None, None]
    active = (a > 1e-9) & (a < 1 - 1e-9)
    residual = (a - indicator / tau) * active
    average = residual.sum(-1, keepdims=True) / np.maximum(1, active.sum(-1, keepdims=True))
    derivative = (residual - average) * active
    return loss, np.einsum("bkn,k->bn", derivative, gaps)


@pytest.mark.parametrize("tau,cutoff", [(0.02, 25), (0.45, 6), (0.01, 43), (1.0, 28)])
def test_independent_projection(tau, cutoff):
    gen = np.random.default_rng(333)
    p = gen.random((40, 32)) ** 3
    valid = np.arange(32) < (np.arange(40)[:, None] % 33)
    p *= valid
    p = p / (p.sum(1, keepdims=True) + 0.03)
    p[32] = 1 / 32
    p[29, :29] = 0
    p[30, 0] = 1
    p[30, 1:] = 0
    y = np.where(valid.any(1), np.arange(40) % np.maximum(1, valid.sum(1)), 32)
    y[::7] = 32
    expected = oracle(p, y, tau, cutoff, valid)
    for dtype, atol in [(torch.double, 1e-10), (torch.float32, 2e-5)]:
        out = award_loss(
            torch.tensor(p, dtype=dtype),
            torch.from_numpy(y),
            tau=tau,
            cutoff=cutoff,
            available=torch.tensor(valid),
        )
        np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=atol)


def test_gradients_with_misses_and_constant_shift():
    z = torch.tensor(
        [[1.0, 2.0, 4.0, -3.0, 4.01], [-1.0, 0.2, -4.0, 0.25, 3.0]], dtype=torch.double, requires_grad=True
    )
    miss = torch.tensor([0.2, -3.0], dtype=z.dtype, requires_grad=True)
    valid = torch.tensor([[1, 1, 1, 0, 1], [0, 0, 1, 1, 1]], dtype=torch.bool)
    y = torch.tensor([2, 5])

    def f(z, miss):
        return posterior_loss(z, y, miss_logit=miss, available=valid, tau=0.13)

    # A directional finite difference with an independent projection oracle.
    dz = torch.tensor([[1.0, 0.4, 0.1, 1.0, -0.7], [-3.0, 1.0, -0.4, 0.2, 1.0]], dtype=z.dtype)
    dm = torch.tensor([-0.1, -0.5], dtype=z.dtype)
    g, h = torch.autograd.grad(f(z, miss).sum(), (z, miss))
    assert not g[~valid].count_nonzero()
    torch.testing.assert_close(g.sum(1) + h, torch.zeros_like(h))

    def observed(e):
        logits = torch.cat([(z + e * dz).masked_fill(~valid, -torch.inf), (miss + e * dm)[:, None]], 1)
        prob = logits.detach().softmax(1).numpy()
        nll = -np.log(prob[np.arange(2), y.numpy()])
        return (nll + oracle(prob[:, :-1], y.numpy(), 0.13, 25, valid.numpy())).sum()

    np.testing.assert_allclose(
        ((g * dz).sum() + (h * dm).sum()).item(), (observed(1e-6) - observed(-1e-6)) / 2e-6, atol=2e-8
    )


def test_strictly_informative_near_tie_and_weak_symmetric_example():
    true = torch.tensor([0.506, 0.494], dtype=torch.double)
    targets = torch.arange(2)
    p = torch.tensor([[0.5, 0.5], [0.506, 0.494], [0.494, 0.506]], dtype=torch.double)
    risk = award_loss(p.repeat_interleave(2, 0), targets.repeat(3)).reshape(-1, 2) @ true
    assert risk[1] < risk[0] < risk[2]
    assert (risk[0] - risk[1]).item() == pytest.approx(0.0009)
    total = posterior_loss(p.log().repeat_interleave(2, 0), targets.repeat(3)).reshape(-1, 2) @ true
    assert total[1] < total[0] < total[2]


def test_confidently_wrong_flat_award_needs_cross_entropy():
    z = torch.tensor([[50.0, -50.0], [4.0, -4.0]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([1, 1])
    (grad,) = torch.autograd.grad(award_loss(z.softmax(1), y).sum(), z)
    torch.testing.assert_close(grad, torch.zeros_like(grad))
    (supervised,) = torch.autograd.grad(posterior_loss(z, y).sum(), z)
    assert (supervised[:, 1] < -0.99).all()


def test_cutoff_and_empty_menu():
    p = torch.tensor([0.1, 0.06] + [0.034] * 22 + [0.030, 0.029], dtype=torch.double)
    p = p / p.sum()
    action25 = award_loss(p.repeat(2, 1), torch.tensor([24, 25]), tau=0.002)
    action24 = award_loss(p.repeat(2, 1), torch.tensor([24, 25]), tau=0.002, cutoff=24)
    assert action25[1] > action25[0]
    assert action24[1] == action24[0]
    z = torch.randn(3, 12, requires_grad=True)
    loss = posterior_loss(z, torch.full((3,), 12), miss_logit=torch.zeros(3), available=z < -1000)
    assert torch.equal(loss, torch.ones_like(loss))
    loss.sum().backward()
    assert z.grad.count_nonzero() == 0


def test_sampling_correction_is_not_a_posterior():
    # One true score 0 and a unique dangerous rival at log 9, drawn with
    # probability .01. Other rivals have vanishing mass. Multiplying the
    # drawn mass by 100 is unbiased for the denominator but not its inverse.
    full = torch.tensor([[0.0, math.log(9.0), *([-100.0] * 99)]], dtype=torch.double)
    drawn = torch.tensor([[0.0, math.log(900.0)], [0.0, -100.0 + math.log(100.0)]], dtype=torch.double)
    target = torch.zeros(2, dtype=torch.long)
    exact = posterior_loss(full, target[:1])
    induced = posterior_loss(drawn, target) @ torch.tensor([0.01, 0.99], dtype=torch.double)
    # The target is second. For k >= 2 allocate one unit each to the
    # two leaders and spread the residual across the 99 equal tiny rivals.
    k = np.arange(1, 26)
    squared = np.where(k == 1, 1.0, 2.0 + (k - 2) ** 2 / 99)
    fee = 0.01 * squared @ (1 / k - np.r_[1 / k[1:], 0.0])
    assert exact.item() == pytest.approx(math.log(10.0) + 0.5 + fee, abs=1e-10)
    assert induced < 0.1
    assert full.softmax(1)[0, 0].item() == pytest.approx(0.1)


def test_already_separated_leader_has_zero_gradient_despite_ambiguous_tail():
    # Saturated top-1 must be insensitive to a tie far below the boundary.
    x = torch.tensor([[v, (1 - v) / 2, (1 - v) / 2] for v in (0.8, 0.55, 0.41, 0.999)], requires_grad=True)
    y = torch.ones(len(x), dtype=torch.long)
    pred = award_loss(x, y, cutoff=1)
    (g,) = torch.autograd.grad(pred.sum(), x)
    torch.testing.assert_close(pred, torch.full_like(pred, 1.01))
    torch.testing.assert_close(g, torch.zeros_like(g))


def test_tied_uniform_gradient_is_permutation_equivariant():
    z = torch.tensor([[0.0] * 128, [-1.0] * 128], dtype=torch.bfloat16, requires_grad=True)
    y = torch.tensor([2, 9])
    (g,) = torch.autograd.grad(posterior_loss(z, y).sum(), z)
    assert g.isfinite().all()
    torch.testing.assert_close(g[0], g[1].roll(-7))


def test_numerical_alignment_wide_menu():
    lengths = (31, 1024, 43744)
    for n in lengths:
        x = np.linspace(-4.0, 4.0, n)
        y = np.array([n - 1, n // 2])
        p = np.stack((np.exp(x), np.ones_like(x)))
        p /= p.sum(1, keepdims=True)
        # FP64 test intentionally uses the same count as the maximal FIT menu.
        a = award_loss(torch.tensor(p, dtype=torch.float32), torch.from_numpy(y))
        b = award_loss(torch.tensor(p), torch.from_numpy(y))
        torch.testing.assert_close(a.double(), b, rtol=0, atol=1e-5)


def test_scattered_padding_and_valid_zero_probability_jacobian():
    gen = np.random.default_rng(863)
    valid = gen.random((19, 35)) > 0.47
    valid[:, [2, 17, 32]] = True
    valid[0] = False
    p = gen.random(valid.shape) * valid
    p[:, [2, 32]] = 0
    p /= p.sum(1, keepdims=True) + 0.7
    y = np.where(np.arange(len(valid)) % 2, 2, 17)
    y[0] = 35
    expected, g = oracle(p, y, 0.17, 25, valid, jacobian=True)
    # The valid zero is deliberately inside a fractional allocation.
    assert abs(g[:, 2]).max() > 1e-4
    for dtype, atol in ((torch.double, 2e-10), (torch.float32, 1e-5)):
        x = torch.tensor(np.where(valid, p, np.nan), dtype=dtype, requires_grad=True)
        out = award_loss(x, torch.tensor(y), available=torch.tensor(valid), tau=0.17)
        out.sum().backward()
        np.testing.assert_allclose(out.detach(), expected, atol=atol, rtol=0)
        np.testing.assert_allclose(x.grad, g, atol=atol, rtol=0)
        assert not x.grad[~torch.tensor(valid)].count_nonzero()


def test_nearly_equal_heads_and_large_common_means():
    gen = np.random.default_rng(492)
    n = 128
    z = np.full((n, 32), -24.0)
    for i in range(n):
        k = 2 + i % 9
        z[i, :k] = gen.uniform(-1, 1, k) * 10.0 ** (-(i % 8))
    p = torch.from_numpy(z).softmax(1).float().numpy().astype(np.float64)
    y = np.zeros(n, dtype=np.int64)
    for tau in (0.02, 0.002):
        ref, d = oracle(p, y, tau, 25, np.ones_like(p, bool), jacobian=True)
        x = torch.tensor(p, dtype=torch.float32, requires_grad=True)
        out = award_loss(x, torch.tensor(y), tau=tau)
        out.sum().backward()
        print(
            "tau, worst value / absolute probability gradient error",
            tau,
            np.max(abs(out.detach().numpy() - ref)),
            np.max(abs(x.grad.numpy() - d)),
        )
        np.testing.assert_allclose(out.detach(), ref, atol=3e-5, rtol=0)
        np.testing.assert_allclose(x.grad, d, atol=2e-4, rtol=0)
