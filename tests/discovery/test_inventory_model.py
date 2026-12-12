import numpy as np

from scripts.discovery import inventory_model as model
from scripts.discovery import inventory_sim as sim


def test_same_formula_holdout_and_absent():
    x = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [0.5, 1.0, 0.1, 0.1, 0.1], [0.5, 0.2, 0.2, 0.2, 0.2]])
    fold = np.array([0, 1, 1])
    p, b = model.estimate(x, fold, np.full((2, 5), 0.5))
    x[0, 0] = 1000.0
    q, _ = model.estimate(x, fold, np.full((2, 5), 0.5))
    assert np.array_equal(p[0], q[0])
    np.testing.assert_allclose(p[1], b)
    q, f = model.estimate(x, fold, np.full((2, 5), 0.5), 0)
    assert (q[:, 0] == 0).all() and f[0] == 0
    np.testing.assert_allclose(q.sum(1), 1.0)


def test_balancing_ties():
    v = model.frequencies(np.array([[1, 1], [1, 0], [1, 1]]), np.array([False, False, True]))
    np.testing.assert_allclose(v, [[0.25, 0.5], [0.25, 0], [0.5, 0.5]])
    prices = np.array([[3.0, 2.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    rr = sim.tie_rr(prices, np.array([0, 0, 0, 1, 1]), np.array([1, 4]), np.array([0, 3]))
    np.testing.assert_allclose(rr, [[(1 + 0.5 + 1 / 3) / 3, 1 / 3], [1, 1]])
