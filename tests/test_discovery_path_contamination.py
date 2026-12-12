import numpy as np
import pytest

from casmi.inverse.observed_search import Routes
from scripts.discovery import path_contamination as trial


def source():
    groups = np.array([[4, 2, 4, 8], [1, -1, -1, -1], [-1] * 4])
    g = trial.arrangement(groups)
    z = trial.logprob(g, np.array([3.0, -2.0, 1.0, 4.0]))
    q = trial.logprob(g, np.array([-20.0, 1.0, -4.0, 1.0]))
    d = np.array([1000.0, 6.0, -0.3, 1.0])
    return g, z, q, d


@pytest.mark.parametrize("pair", [True, False])
def test_posterior_limits_and_saturation(pair):
    g, z, q, d = source()
    for ea, a in ((0.5, z), (0.0, q)):
        for er, b in ((0.5, 0.0), (0.0, d)):
            post = trial.update(g, z, q, d, ea, er, pair=pair)
            np.testing.assert_allclose(post, trial.logprob(g, a + b), atol=1e-10)
    p = trial.update(g, z, q, d, 0, 0.1, pair=pair)
    assert p[0] < -10 and np.isfinite(p).all()
    np.testing.assert_allclose(trial.update(g, z, q, d + 105, 0, 0.1, pair=pair), p, atol=1e-10)
    np.testing.assert_allclose(
        trial.bound(np.array([-2000.0, 0.0, 2000.0]), 0.1), np.array([-1, 0, 1]) * np.log(9)
    )
    with pytest.raises(ValueError, match="uncertainty"):
        trial.bound(d, 0.75)


def test_hand_pairwise_and_forward_trust():
    g, _, q, d = source()
    actual = trial.increment(g, q, d, 0.1, True)
    expected = np.zeros_like(q)
    for i in range(len(q)):
        for j in np.flatnonzero(g.owner == g.owner[i]):
            expected[i] += np.exp(q[j]) * trial.bound(d[i] - d[j], 0.1)
    np.testing.assert_allclose(actual, expected)
    p = trial.trust(g, q, d)
    assert abs(np.sum(np.exp(p) * (p - q)) - np.log(2)) < 1e-9


def test_transport_preserves_conditionals_and_padding():
    g, _, q, _ = source()
    x = np.zeros_like(g.slot, dtype=float)
    x[0] = [-12.0, 5.0, 9.0, 41.0]
    p = trial.pg.probabilities(g, x)
    y = trial.lift(g, x, p, q)
    assert not y[g.slot < 0].any()
    np.testing.assert_allclose(y[0, 0] - y[0, 2], -21)
    ypost = trial.pg.probabilities(g, y)
    np.testing.assert_allclose(ypost.formula - ypost.total[g.owner], q, atol=1e-10)


def test_route_geometry_preserves_unknown_and_outside():
    g, _, q, _ = source()
    rows = np.array([0, 0, 0, 0, 0, 1])
    group = np.array([2, 4, 5, 7, 8, 1])
    n = np.array([1, 2, 0, 1, 1, 1])
    initial = np.array([0.2, 0.4, 0.0, 0.2, 0.2, 1.0])
    z = np.zeros_like(initial)
    routes = Routes(rows, group, n, n + 1, n, z, initial, z, z, z, z, np.array([False, False, True]))
    pos, refs, _ = trial.chemical(g, routes, z)
    np.testing.assert_array_equal(pos, [0, 1, 4, 5])
    np.testing.assert_allclose(np.exp(refs["mass"].z), [1 / 3, 1 / 3, 1 / 3, 1])
    np.testing.assert_allclose(np.exp(refs["raw"].z), [0.25, 0.5, 0.25, 1])
    full = trial.restore(g, refs["raw"], routes, pos, q)
    np.testing.assert_allclose(full[[2, 3, 5]], [0.0, 0.2, 1.0])
    bad = trial.arrangement(np.array([[5], [-1], [-1]]))
    with pytest.raises(ValueError, match="inactive"):
        trial.coordinates(bad, routes)
    absent = trial.arrangement(np.array([[1], [1], [-1]]))
    with pytest.raises(ValueError, match="physical"):
        trial.coordinates(absent, routes)
