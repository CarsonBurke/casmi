import itertools

import numpy as np
import pytest

from scripts.discovery import prefix_coverage as c


def requests(*words):
    return np.array([np.cumsum([int(x == "g") for x in row.ljust(c.K, "d")]) for row in words])


def test_joint_ties_collisions_and_depleted_paths():
    sizes = np.array([[2, 2], [0, 2], [1, 0], [0, 0]])
    counts = np.array([[[0, 1], [0, 1]], [[25, 0], [1, 0]], [[0, 0], [25, 0]], [[25, 0], [25, 0]]])
    result = c.credit(c.coverage(counts, sizes), requests("dg", "dd", "g", ""))
    # Two independent half hits by the second slot, certainty by the third.
    np.testing.assert_allclose(
        result, [[0.5 + 0.25 / 2 + 0.25 / 3, 0.5, 1], [0.5, 0, 1], [1, 1, 1], [0, 0, 0]]
    )


def test_exact_25_boundary_and_empty_cells_prefer_db():
    counts = np.array([[[24, 0], [25, 0]], [[25, 0], [24, 0]], [[25, 0], [25, 0]]])
    coverage = c.coverage(counts, np.full((3, 2), 26))
    routes, value = c.path(coverage)
    np.testing.assert_array_equal(routes[:, -1], [0, 25, 0])
    np.testing.assert_allclose(value, [1 / 25, 1 / 25, 0])
    np.testing.assert_allclose(c.credit(coverage, routes)[:, 0], value)
    with pytest.raises(ValueError, match="invalid route"):
        c.credit(coverage, 2 * routes)


def test_path_matches_exhaustive_orders_for_heterogeneous_lengths():
    truth = np.array([[[0, 0], [25, 0]], [[2, 0], [25, 0]], [[25, 0], [0, 0]], [[1, 0], [1, 1]]])
    costs = c.coverage(truth, np.array([[1, 3], [3, 2], [3, 2], [2, 3]]))
    mean = np.array([0.06, 0.36, 0.31, 0.27]) @ costs
    rows = requests(*map("".join, itertools.product("dg", repeat=5)))
    scores = c.credit(np.repeat(mean[None, :], len(rows), axis=0), rows)
    routes, value = c.path(mean[None, :])
    assert abs(scores[:, 0].max() - value[0]) < 1e-12
    assert abs(c.credit(mean[None, :], routes)[0, 0] - value[0]) < 1e-12


def test_cutpoints_cannot_depend_on_held_or_empty_heads():
    active = np.ones(12, bool)
    active[0] = False
    train = np.arange(12) < 8
    x = np.arange(24, dtype=float).reshape(-1, 2)
    a = c.cells(x, active, train)
    x[~(active & train)] = -1000
    b = c.cells(x, active, train)
    np.testing.assert_array_equal(a[1:8], b[1:8])


def test_revealed_recipients_do_not_affect_library_paths():
    counts = np.tile([[[0, 0], [25, 0]], [[25, 0], [0, 0]]], (12, 1, 1))
    size = np.full((24, 2), 30)
    x = np.arange(48).reshape(24, 2)
    missing = np.arange(24) % 2 == 1
    family = np.arange(24) // 2
    libs = [("gnps",)] * 12 + [("enveda",)] * 12

    def learn():
        return c.learn(c.coverage(counts, size), x, size, missing, family, libs)[0]["library"][:12]

    before = learn()
    counts[:12] = 25
    np.testing.assert_array_equal(before, learn())
