"""Independent threshold and physical-logit derivatives against the fitted loss."""

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_innovation as scalar
from scripts.discovery import odds_allocation_fit as train
from scripts.discovery import odds_pressure as pressure


@pytest.mark.slow(reason="First call compiles the independent threshold solver.")
def test_pressure_against_signed_autograd():
    rng = np.random.default_rng(40593)
    n, k = 11, 128
    group = rng.integers(-1, 14, (n, k))
    y = rng.integers(0, k, n)
    group[0] = -1
    group[1, :] = 6
    group[np.arange(n), y] = 1
    u, p, d = rng.normal(size=(3, n, k)) * 6
    p[1] = u[1] = d[1] = 0
    d[3, y[3]] = -500
    d[4, y[4]] = 500
    d[5] = np.linspace(-150, 150, k)
    fp = pressure.Formula(group)
    diff = fp.correction(p, d, u, 0.56, 0.39)
    assert not fp.correction(p, d, u, 0.5, 0.5).any()
    x = torch.from_numpy(d).requires_grad_()
    z = scalar.adjust(torch.from_numpy(p), torch.from_numpy(u), x, torch.from_numpy(group), 0.56, 0.39, None)
    _, grads = pressure.gradients(z.detach().numpy(), y)
    for name in train.ARMS:
        mix = 0.3 * grads["ce"] + 0.7 * grads[name]
        loss = train.objective(z, torch.from_numpy(y), torch.ones(n, dtype=torch.bool), name)[0]
        g, h = torch.autograd.grad(loss, (z, x), retain_graph=True)
        np.testing.assert_allclose(g.numpy(), mix, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(h.numpy(), fp.physical_gradient(mix, diff), rtol=1e-10, atol=1e-11)
        assert np.all(mix[~fp.valid] == 0)


def test_negative_physical_in_wrong_group():
    z = np.array([[0.0, 0.0, -3.0]])
    fp = pressure.Formula(np.array([[1, 2, 2]]))
    u = np.array([[0.0, 8.0, 0.0]])
    diff = fp.correction(z + 0.56 * u, z * 0, u, 0.56, 0.39)
    _, gradients = pressure.gradients(z, np.array([0]))
    ce = gradients["ce"]
    g = 0.3 * ce + 0.7 * gradients["rank"]
    h = fp.physical_gradient(g, diff)
    assert fp.physical_gradient(ce, diff)[0, 2] > 0
    assert g[0, 2] > 0 > h[0, 2]
    np.testing.assert_allclose(fp.total(g), fp.total(h), atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        pressure.gradients(z, np.array([3]))


def test_equal_logit_scales_and_ratios():
    z = np.zeros((1, 128))
    _, g = pressure.gradients(z, np.array([0]))
    for k, value in zip(pressure.NAMES[1:], [1.0552, 0.6223, 0.5446], strict=True):
        assert 0.3 + 0.7 * g[k][0, 0] / g["ce"][0, 0] == pytest.approx(value, abs=5e-5)
    ratio = pressure.ratio(np.array([1, 1, 2, 2]), np.array([1, 1, 0, 0]), 1.0)
    assert ratio["value"] == ratio["se"] == 0.5
    assert pressure.ratio(np.array([0, 1]), np.zeros(2), 0)["value"] is None
