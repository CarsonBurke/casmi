from itertools import combinations

import numpy as np
import pytest

from casmi.inverse.analog_memory_quartets import conditioned, disjoint, gains


def sample(groups, stride=16):
    edges = [list(combinations(g, 2)) for g in groups]
    key = np.array([a * stride + b for lst in edges for a, b in lst], np.int64)
    ptr = np.r_[0, np.cumsum(list(map(len, edges)))]
    freq = np.bincount(key)[key]
    current = np.bincount(
        np.repeat(np.arange(len(edges)), np.diff(ptr)), weights=1.0 / freq, minlength=len(edges)
    )
    return ptr, key, stride, np.array(list(map(len, groups))), current


def test_unique_matching_reduces_to_binomial_coefficients():
    x = sample([range(7), range(7, 11), range(11, 13), [2], []])
    q4, q6 = disjoint(*x)
    np.testing.assert_allclose(q4, [35, 1, 0, 0, 0])
    np.testing.assert_allclose(q6, [7, 0, 0, 0, 0])
    f = gains(np.ones(5), x[-1], q4, q6)
    np.testing.assert_allclose(f[0], f[2])


def test_shared_pairs_against_brute_force():
    groups = [range(7), [0, 1, 4], [4, 5], [1, 2, 3, 5], [0, 1, 4, 5, 6, 7]]
    args = sample(groups)
    a, b = disjoint(*args)
    for i, group in enumerate(groups):
        edges = list(combinations(group, 2))
        weights = {e: 1 / sum(set(e) <= set(g) for g in groups) for e in edges}
        for endpoint, k, normalizer in ((a, 2, 3), (b, 3, 15)):
            expected = sum(
                np.prod([weights[e] for e in matching])
                for matching in combinations(edges, k)
                if len(set().union(*matching)) == 2 * k
            )
            np.testing.assert_allclose(endpoint[i], expected / normalizer)
    args[-1][0] += 0.1
    with pytest.raises(ValueError, match="changed parent support"):
        disjoint(*args)


def test_foreign_owner_or_formula_does_not_dilute():
    x = np.array([[1.0, 3.0, 7.0, 6.0, 2.0, 0.0], [4.0, 1.0, 5.0, 7.0, 8.0, 0.0]])
    ptr = np.array([0, 4, 4, 6])
    listed = np.array([True, False, True, False, False, True])
    formula = np.array([3, 3, 4, 4, 3, -1])
    np.testing.assert_array_equal(
        conditioned(x, ptr, listed, formula), [[0, 2, 0, 0, 2, 0], [0, 0, 0, 2, 8, 0]]
    )
    formula[4] = -1
    with pytest.raises(ValueError, match="unknown active formula"):
        conditioned(x, ptr, listed, formula)
