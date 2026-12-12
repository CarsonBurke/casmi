import numpy as np
import pytest
from test_inverse_charge_tree import words

from casmi.inverse import charge_tree
from scripts.discovery import charge_resolution as op


def test_ragged_tree_jacobian_matches_literal_surviving_sets():
    edges = np.array([[1, 4], [0, 1], [1, 2], [2, 3], [3, 0]])
    tree, _ = charge_tree.drawing(words(edges))
    ids, arms, change = op.jacobian(
        np.array([0, 0]),
        np.array([5, 5]),
        tree,
        np.array([5, 5]),
        np.array([0, 0, 0, 1, 1]),
        np.array([0, 0, 1, 0, 2]),
        np.array([3, 2, 0, 13, 11]),
        np.array([6, 7, -1, 16, -1]),
        4,
    )
    # First product has two opposite assignments with equal weight.
    desired = np.zeros((10, 4))
    desired[:4, 1] = 1
    desired[[6, 7, 9], 0] = 1
    desired[9, 2] = 1
    atoms = edges.ravel()[arms % 10] + ids * 5
    direct = desired[atoms].reshape(2, 5, -1)
    exact = (direct - direct.mean(1, keepdims=True)) / 5
    assert np.allclose(change, exact.reshape(10, 4))
    any_site = np.arange(10)[:, None].astype(float)
    expected = np.einsum("ijk,ijx->ikx", exact, any_site.reshape(2, 5, 1))
    assert np.allclose(op.projected([5, 5], any_site, change), expected[:1] - expected[1:])


def test_symbolic_collision_and_l1_contrast():
    ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    grad = np.array([0.25, -0.25, -0.25, 0.25] * 2)[:, None]
    exact = op.discrete(ids, np.array([3, 4, 4, 3, 3, 4, 3, 4]), grad, 2)
    assert np.allclose(exact, [0, 1])
    x = np.array([1.0, -2.0, 0.5])[:, None]
    assert op.agreement(x)["cosine"] == pytest.approx(-1 / 3)
    with pytest.raises(ValueError, match="unauthorized"):
        op.run("hidden")


def test_rms_does_not_compare_across_scans():
    x = np.array([1, 4, -1, -100.0])[None, :, None]
    y = np.zeros((1, 4, 16))
    y[0, :, 5] = [0, 0, 0, 1]
    ans = op.pair_rms(x, np.ones((1, 4), bool), y)
    assert np.isclose(ans[0], np.sqrt((3 * 3 + 2 * 2 + 5 * 5) * 2 / 9))
