import numpy as np
import pytest
from scipy.special import logsumexp

from casmi.models.inverse import analog_memory_scalar as policy
from casmi.models.inverse.analog_memory_writer import Writer


def query(groups=None, alias=None):
    g = np.array([groups if groups is not None else [4, 5, 4, 5, 4, 6]], np.int32)
    key = np.array([alias if alias is not None else [1, 2, 3, 4]], np.int32)
    effect = np.array([[0.1, 1, -1, 0.3, 0.4, -0.5]], np.float32)
    native = np.array([[0.2, 1, 0.8, -0.5, 0.6, 0.3]], np.float32)
    base = np.log([[0.7, 0.3, 0.15, 0.03, 0.1, 0.06]])
    return g, native, base, effect, key, np.array([[0.0, 0.25]])


def test_without_innovation_prior_is_recovered():
    args = query()
    _, _, p, e, key, g = args
    earlier = Writer(p[:, :2], p[:, :2] + e[:, :2], p[:, 2:], e[:, 2:], key, g, np.array([[True, False]]))
    y = policy.Posterior(*args, (0, 0, 0))
    for name in ("db", "c", "cw", "free", "raw", "paths", "missing", "external"):
        assert np.allclose(y.price(name), earlier.prices(name), rtol=0, atol=1e-12)


def test_joint_within_formula_and_total():
    groups, native, p, e, key, g = query()
    y = policy.Posterior(groups, native, p, e, key, g, (0.61, 0.21, 0))
    z = y.price("free")[0]
    price = p[0] + e[0]
    price[4:] += g[0]
    u = native[0].astype(float) * policy.conditional_native.NATIVE
    for code in np.unique(groups):
        same = groups[0] == code
        assert logsumexp(z[same]) == pytest.approx(logsumexp((price - 0.21 * u)[same]))
        assert np.diff(z[same]) == pytest.approx(np.diff((price - 0.61 * u)[same]))


def test_early_removal_does_not_let_the_omitted_likelihood_set_prices():
    args = query()
    first = policy.Posterior(*args, (0.5, 0.25, 0)).price("early")
    args[3][0, 4] += 40.0
    after = policy.Posterior(*args, (0.5, 0.25, 0))
    assert np.array_equal(first, after.price("early"))
    assert not np.array_equal(first, after.price("external"))
    assert np.isneginf(first[0, 4])


def test_dynamic_alias_then_formula_mass():
    p = policy.Posterior(*query(alias=[1, 2, 2, 2]), (0.5, 0.25, 0))
    y = p.price("paths")
    assert np.isfinite(y[0, 3:]).sum() == 1
    assert np.isfinite(y).sum() == 4
    with pytest.raises(ValueError):
        p.price(limit=0)
