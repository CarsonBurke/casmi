"""Fixture checks for physical owner and shift isolation."""

import numpy as np
import pytest

from scripts.discovery import novel_full_context as alternative
from scripts.discovery import novel_full_spans as grid


def test_grouped_repeats_preserve_best_product_and_count():
    ptr = np.array([0, 0, 3, 3, 7, 7], np.int64)
    source = np.array([1, 2, 2, 2, 2, 2, 3], np.int32)
    branch = np.array([0, 0, 1, 2, 3, 4, 3], np.int32)
    prices = np.array([3.1, -0.7, 0.2, 1.0, 0.9], np.float32)
    widths = np.array([4, 5, 3, 2], np.int32)
    u, g, e, a, b = grid.reduce_routes(ptr, source, branch, prices, 7, widths)
    np.testing.assert_array_equal(u, [8, 8, 10, 10])
    np.testing.assert_array_equal(g, [1, 2, 2, 3])
    np.testing.assert_array_equal(e, prices[[0, 0, 3, 3]])
    h = dict(eq_off=ptr, parent=source, branch=branch)
    np.testing.assert_array_equal(e, alternative.max_price(h, prices))
    assert a == 22 and b == 13
    p, span, counts = grid.tiles.spans(u, g, np.r_[0, widths.cumsum()], 5)
    assert counts[:, 1].sum() == b
    for tile in range(len(p) - 1):
        rows = span[slice(*p[tile : tile + 2])]
        np.testing.assert_array_equal(rows[:, 0], u[rows[:, 1]])
        assert np.all(rows[:, 2] < rows[:, 3]) and np.all(rows[:, 3] <= 5)
    source[1:3] = [2, 1]
    with pytest.raises(ValueError, match="misordered"):
        grid.reduce_routes(ptr, source, branch, prices, 7, widths)


def test_role_veto_and_radicals_exclude_representatives_only():
    flags = np.zeros(8, np.uint8)
    flags[[2, 5]] = grid.origin.kernel.isomers.RADICAL
    off = np.array([0, 2, 5], np.int64)
    allowed = grid.compact(np.array([0, 4, 8], np.int64), off, flags)
    np.testing.assert_array_equal(allowed, [7, 7, 7, 0, 7])
    allowed[1] = 5
    grid.verify(off, allowed, 1, np.array([2, 2]))
    grid.verify(off, allowed, 2, np.array([1, 2]))
    with pytest.raises(ValueError, match="coverage"):
        grid.verify(off, allowed, 2, np.array([2, 2]))
