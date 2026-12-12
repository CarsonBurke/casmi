"""Numerical and structural tests for the same formula normalization."""

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_innovation as ci
from casmi.inverse.conditional_innovation_price import price


def values(width=11):
    rng = np.random.default_rng(128)
    g = rng.choice([-1, 9, 19, 41], (5, width))
    g[0] = -1
    g[2] = 9
    native, prior, physical = rng.normal(size=(3, *g.shape)) * np.array([5, 2, 2])[:, None, None]
    prior += native
    return g, native, prior, physical


def explicit(g, u, p, effect, abc):
    a, b, sigma = abc
    out = np.zeros_like(p)
    for n in range(len(g)):
        for f in np.unique(g[n, g[n] >= 0]):
            idx = g[n] == f
            v, r, d = u[n, idx], p[n, idx], effect[n, idx]
            z = r + d
            if sigma:
                weight = np.exp(-0.5 * np.square((d[:, None] - d[None]) / sigma))
                red = np.log((weight @ np.exp(r)) / (weight @ np.exp(r - v)))
            else:
                red = v
            raw = np.exp(z - a * red)
            out[n, idx] = np.log(raw / raw.sum() * np.exp(z - b * v).sum())
    return out


@pytest.mark.parametrize("abc", [(0, 0, 0), (0.5, 0.5, 0), (0.6, 0.4, 0), (0.52, 0.95, 1.22)])
def test_dense_ragged_and_explicit_probabilities_match(abc):
    g, u, p, e = values(128)
    a, b, sigma = abc
    tab = price(g, u, p, e, abc)
    ref = explicit(g, u, p, e, abc)
    t = ci.adjust(*(torch.tensor(v) for v in (p, u, e, g)), a, b, sigma or None)
    assert torch.isneginf(t[torch.tensor(g < 0)]).all()
    np.testing.assert_allclose(t.numpy()[g >= 0], ref[g >= 0], rtol=0, atol=2e-12)
    np.testing.assert_allclose(tab, ref, rtol=0, atol=2e-12)
    reverse = [np.flip(x, axis=1) for x in (g, u, p, e)]
    np.testing.assert_allclose(price(*reverse, abc), tab[:, ::-1], rtol=0, atol=2e-12)


def test_tied_path_preserves_native_odds_even_with_competitors():
    g, u, p, e = values()
    e[2, 0] = e[2, 2]
    out = price(g, u, p, e, (0.99, 0.23, 2))
    assert out[2, 0] - out[2, 2] == pytest.approx(p[2, 0] - p[2, 2], abs=2e-13)
    e[2, :] = np.arange(e.shape[1]) * 15
    separated = price(g, u, p, e, (0.6, 0.8, 1.0))
    scalar = price(g, u, p, e, (0.6, 0.8, 0))
    np.testing.assert_allclose(separated[2], scalar[2], rtol=0, atol=2e-12)


def test_padding_misses_and_derivatives():
    g, u, p, e = map(torch.from_numpy, values(5))
    p[g < 0] = -torch.inf
    e[g < 0] = torch.nan
    labels = (g >= 0).to(torch.long).argmax(1)

    def nll(delta, ab, sigma):
        out = ci.adjust(p, u, delta, g, ab[0], ab[1], sigma)
        return torch.nn.functional.cross_entropy(out[1:], labels[1:])

    x = [t.requires_grad_() for t in (e, torch.tensor([0.7, 0.8], dtype=e.dtype), e.new_tensor(1.2))]
    assert torch.autograd.gradcheck(nll, x, fast_mode=True)
    nll(*x).backward()
    for t in x:
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 1e-10
    assert not torch.any(e.grad[g < 0])


def test_numerical_range_and_group_translation():
    g, u, p, e = values()
    g[3] = -1
    g[3, 0] = 99
    abc = (0.7, 0.3, 0.1)
    u *= 10
    p *= 20
    e *= 50
    out = price(g, u, p, e, abc)
    assert np.isfinite(out).all()
    shifted = price(g, u + 100, p + 100, e - 12, abc)
    np.testing.assert_allclose(shifted[g >= 0] - out[g >= 0], 58, rtol=0, atol=1e-11)
    assert out[3, 0] == p[3, 0] + e[3, 0] - 0.3 * u[3, 0]
    with pytest.raises(ValueError):
        price(g, u, p, e, (0.7, 1.1, 1.0))
    with pytest.raises(ValueError):
        price(g, u[:, 1:], p, e, abc)


def test_unchanged_physics_and_initial_calibration():
    states = []
    for arm in ci.ARMS:
        torch.manual_seed(37883)
        reader = ci.Reader(arm)
        states.append({k: v for k, v in reader.state_dict().items() if k not in {"overlap", "log_bandwidth"}})
        a, b, s = reader.calibration()
        assert a == b == (0 if arm == "angular" else 0.5)
        assert s == (1 if arm == "conditional" else 0)
    for current in states[1:]:
        for k in states[0]:
            assert torch.equal(states[0][k], current[k])
