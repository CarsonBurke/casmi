import numpy as np
import pytest

from scripts.discovery import prospective_calibrated_mle as p


def test_conditional_mle_gradients_and_censored_groups():
    rng = np.random.default_rng(27)
    n = 350
    x = rng.normal(size=(3, n, 5))
    family = np.arange(n) // 2
    g = np.broadcast_to([0, 1, 1, 1, -1], (n, 5))
    t = rng.integers(1, 4, n)
    t[::4] = 0
    t[1::5] = 5
    X, off, j, kept = p.prepare(g, t, x)
    v = np.array([0.4, 0.8, 1.2])
    objective, gradient, _ = p.cost(X, off, j, v)
    raw = np.tensordot(v, x, 1)
    vals = np.logaddexp.reduce(np.where(g[kept] == g[kept, t[kept], None], raw[kept], -np.inf), axis=1)
    assert objective == pytest.approx((vals - raw[kept, t[kept]]).mean())
    for i, unit in enumerate(np.eye(3) * 0.00001):
        left, right = (p.cost(X, off, j, z)[0] for z in (v - unit, v + unit))
        assert (right - left) / 0.00002 == pytest.approx(gradient[i])
    fit = p.estimate(family, (X, off, j, kept), 3)
    assert max(fit["settings"].values()) < 0.5
    assert fit["nll"] <= objective
    assert set(fit["se"]) == set(p.TERMS)
    raw[:, 4] = 100.0
    t[30] = 4
    with pytest.raises(ValueError, match="positive"):
        p.prepare(g, t, x)
