import numpy as np

from scripts.discovery import rank_interaction as test_model


def test_symmetric_lift_matches_explicit_basis():
    x = np.arange(523 * 3, dtype=float).reshape(523, 3)
    z, u, v = test_model._products(x)
    np.testing.assert_array_equal(z[:, :3], x)
    np.testing.assert_array_equal(z[:, 3:], x[:, u] * x[:, v] / np.sqrt(3))
    assert len(u) == 6


def test_competition_abstention_and_formula_mask():
    value = np.array([[1.0, 2.0, -4.0, 1.0, 1.0], [2.0, 1.0, 1.0, 1.0, 1.0], [-1.0, -2.0, -3.0, 0.0, 1.0]])
    seen = np.ones_like(value, dtype=bool)
    seen[:, 1] = False
    seen[1, 3] = False
    formula = np.array([[2, 0], [2, 0], [0, 0]])
    a, b = test_model._contests(value, seen, formula)
    np.testing.assert_allclose(b[0], -b[1])
    assert not b[2].any() and not a[:, 1].any() and b[0, 3] == 0.0
    value[~seen] = 50.0
    p = np.array([1, 2, 0])
    c, d = test_model._contests(value[p], seen[p], formula[p])
    np.testing.assert_allclose(a[p], c, atol=1.0e-14)
    np.testing.assert_allclose(b[p], d, atol=1.0e-14)


def test_competition_is_same_opponent_sensitive():
    seen = np.ones((3, 5), bool)
    formula = np.ones((3, 1))
    a = np.array([[1.0, 0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0, 0.0]])
    z = test_model._contests(a, seen, formula)[0]
    a[[1, 2], 3] = a[[2, 1], 3]
    after = test_model._contests(a, seen, formula)[0]
    assert z[0, 9] == 0.0 and after[0, 9] > 0.0
