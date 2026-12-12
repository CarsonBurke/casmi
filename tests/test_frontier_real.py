"""Small independent drawing checks. No TRAIN cache or physical role."""

import itertools

import numpy as np
import pytest

from casmi.chem import ELEMENTS
from scripts.discovery import frontier_real as real
from scripts.discovery import frontier_real_search as search


def graph(n, edges):
    g = np.zeros((n, n), np.int8)
    for a, b, d in edges:
        g[a, b] = g[b, a] = d
    return g


def test_inventory_census():
    f = np.zeros((5, len(ELEMENTS)), np.int16)
    f[:, :4] = [[1, 4, 1, 1], [7, 16, 0, 0], [7, 13, 2, 6], [5, 10, 2, 7], [2, 6, 1, 0]]
    f[-1, 4] = 1
    assert real.eligible(f, 14).tolist() == [True, True, False, True, False]
    assert real.eligible(f).tolist() == [True, True, False, False, False]


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_cycle_length_and_hidden_order(n):
    z = np.zeros(n, np.int32)
    g = graph(n, [(i, (i + 1) % n, 1) for i in range(n)])
    idx = search.indices(z, g)
    ring = idx[idx >= search._RING]
    np.testing.assert_array_equal((ring - search._RING) % 5, np.full(n, n - 2 if n < 7 else 0))
    assert len(idx) == 4 * n
    if n < 7:
        for p in itertools.islice(itertools.permutations(range(n)), 0, 12):
            np.testing.assert_array_equal(np.sort(idx), np.sort(search.indices(z[list(p)], g[np.ix_(p, p)])))


def test_conditional_factor_equivariance_and_neutral_budgets():
    z = np.array([0, 0, 2, 1, 0], np.int32)
    g = graph(5, [(0, 2, 2), (0, 3, 1), (0, 1, 1), (3, 4, 1)])
    expected = np.sort(search.indices(z, g))
    for p in itertools.permutations(range(5)):
        np.testing.assert_array_equal(expected, np.sort(search.indices(z[list(p)], g[np.ix_(p, p)])))
    invalid = g.copy()
    invalid[2, 3] = invalid[3, 2] = 1
    with pytest.raises(ValueError):
        search.indices(z, invalid)
    with pytest.raises(ValueError):
        search.indices(np.zeros(4, np.int32), graph(4, [(0, 1, 1), (2, 3, 2)]))


@pytest.mark.parametrize("f", [(4, 10, 0, 0), (5, 5, 1, 1), (4, 0, 4, 0), (8, 12, 2, 4)])
def test_proposal_preserves_inventory_and_optimum(f):
    w = np.sin(np.arange(search.WIDTH))
    z, start, best, accepted, attempts = search.draw(f, w, trajectories=12, steps=50, seed=3)
    assert len(start) == 12 and attempts >= 12 and accepted > 0
    for a, b in zip(start, best, strict=True):
        assert (4 - z - b.sum(1)).sum() == f[1]
        assert w[search.indices(z, b)].sum() >= w[search.indices(z, a)].sum() - 1e-9
    states = search._perturb(z, start[0], 14)
    assert len(states) == 7
    np.testing.assert_array_equal(states[0], start[0])
    for a in states:
        assert (4 - z - a.sum(1)).sum() == f[1]
        search.indices(z, a)


def test_unreachable_and_refused():
    w = np.zeros(search.WIDTH)
    for f in ((3, 9, 0, 0), (3, 3, 0, 0)):
        assert not len(search.draw(f, w, trajectories=8, steps=16, seed=5)[1])
    with pytest.raises(ValueError):
        search.draw((4, 10, 0, 0), w * np.nan, trajectories=2, steps=2, seed=1)
