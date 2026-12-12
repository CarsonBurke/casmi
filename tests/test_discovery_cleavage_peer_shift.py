from itertools import combinations, product

import numpy as np
import pytest

from scripts.discovery import cleavage_peer_shift as peer


def test_hypergeometric():
    # Different chemistry groups. Freeze the same three foreground peaks.
    groups = [np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]]), np.array([[1, 0, 1], [0, 0, 1]])]
    draw = [2, 1]
    hits = np.array([[g.sum(0) for g in groups]])
    actual = peer.support(
        np.array([[4, 2]]), hits, np.array([draw]), np.ones((1, 3), bool), np.array([[True, False, False]])
    )
    rows = []
    for a, b in product(*(combinations(c, r) for c, r in zip(groups, draw, strict=True))):
        x = np.vstack((*a, *b)).sum(0)
        rows.append([(x == 0).sum(), (x >= 2).sum(), (x == 0).sum(), x[0] == 0, x[0] == 0])
    np.testing.assert_allclose(actual[0], np.mean(rows, axis=0))


def test_boundary_and_empty():
    n = np.array([[20, 0], [0, 0]])
    x = np.array([[[2, 3, 9, 10], [0] * 4], [[0] * 4] * 2])
    keep = np.ones((2, 4), bool)
    np.testing.assert_allclose(peer.support(n, x, n, keep, keep), [[1, 1, 0, 1, 0], [0] * 5])
    with pytest.raises(ValueError, match="invalid draw"):
        peer.support(n, x, n + 1, keep, keep)


def test_overlapping_assignments():
    hit = np.array([[10], [12], [12], [10], [10]])
    cov = peer.occupancy(np.array([0, 3, 3, 5, 5]), hit, (2, 2))
    np.testing.assert_array_equal(cov.sum(-1), [[2, 0], [1, 0]])
    v = np.zeros((1, 6, 7))
    v[0, :, 0] = [100, 100, 100.001, 300, 300, 0]
    v[0, :, 5] = [1, 1, 2, 1, 2, 3]
    v[0, :, 6] = [1, 1, 1, 1, 2, 3]
    np.testing.assert_array_equal(peer.repeats(v), [[True, True, True, False, False, False]])
