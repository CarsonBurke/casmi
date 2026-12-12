from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_support_innovation as trial


@pytest.mark.parametrize("matched", [False, True])
def test_singleton_scalar_and_grouped_slope_guarantees(matched):
    rng = np.random.default_rng(59)
    g = rng.integers(0, 3, (16, 14), dtype=np.int32)
    g[0] = -1
    g[:, 1] = -1
    c = rng.integers(0, 4, g.shape)
    c[g < 0] = -1
    axis = trial.kernel.Support(g, c)
    live = g >= 0
    p, u, d = (x * live for x in rng.normal(size=(3, *g.shape)))

    def price(x):
        return axis.price(p, u, x, 0.73, 0.12, matched=matched)

    z = price(p + d)
    assert not z[~live].any()
    scalar = trial.issued.correction.price(g, u, p, d, (0.73, 0.12, 0))
    coarse = axis.price(p, u, p + d, 0.73, 0.12)
    locked = axis.price(p, u, p + d, 0.73, 0.12, matched=True)
    trial.audit(axis, SimpleNamespace(valid=live, weighted=u), p + d, scalar, coarse, locked, 0.73, 0.12)
    for col in range(g.shape[1]):
        x = p + d
        x[:, col] += 1e-5
        delta = price(x) - z
        ok = live[:, col]
        assert (delta[ok, col] > 0).all()
        assert ((delta[ok, col, None] - delta[ok]) >= -1.0e-12).all()
    singleton = trial.kernel.Support(g, np.where(live, np.arange(g.shape[1]), -1))
    np.testing.assert_allclose(singleton.price(p, u, p + d, 0.73, 0.12, matched=matched), scalar, atol=1e-12)


def test_repeated_support_and_malformed_inputs():
    g = np.array([[3, 3], [3, 3]])
    u = np.array([[4.0, 0.0], [4.0, 0.0]])
    d = np.array([[0.5, 0.0], [1.5, 0.0]])
    prior = np.zeros_like(u)
    common = trial.kernel.Support(g, g)
    for matched in (True, False):
        price = common.price(prior, u, d, 0.5, 0.5, matched=matched)
        np.testing.assert_allclose(price[:, 0] - price[:, 1], [0.5, 1.5], atol=1e-12)
        blank = trial.kernel.Support(-np.ones_like(g), -np.ones_like(g))
        assert not blank.price(prior, u, d, 0.5, 0.5, matched=matched).any()
    with pytest.raises(ValueError):
        trial.kernel.Support(g, np.full_like(g, -1))
    with pytest.raises(ValueError):
        common.price(prior, u, d, 0.5, -0.1)
