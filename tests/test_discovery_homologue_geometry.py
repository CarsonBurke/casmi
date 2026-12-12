from types import SimpleNamespace

import numpy as np

from scripts.discovery import homologue_geometry as audit


def test_nearest_unexposed_formula_and_spanning_positions(monkeypatch):
    grid = np.zeros((7, 16), np.int16)
    grid[:, 0] = np.arange(17, 24)
    grid[:, 1] = grid[:, 0] * 2
    grid[:, 3] = 4
    widths = np.array([3, 4097, 28, 20, 6, 18, 1])
    source = SimpleNamespace(formula=grid, reps=widths, off=np.r_[0, widths.cumsum()])

    def lookup(f, g):
        return np.array([next((i for i, y in enumerate(g.formula) if (x == y).all()), -1) for x in f])

    monkeypatch.setattr(audit.source, "lookup", lookup)
    result, distances = audit.support(grid[[3]], grid[[2, 3]], source)
    assert result.tolist() == [0, 4, 5]
    assert distances.tolist() == [3, 1, 2]
    sid, logical, groups = audit.positions(source, result)
    np.testing.assert_array_equal(sid, logical)
    assert np.array_equal(np.unique(groups), result)


def test_strict_65_percent_threshold_and_formula_cap():
    # Three fragments of a 20-bit pattern, including an exact 13/20 match.
    fp = np.array([[2**20 - 1], [2**13 - 1], [2**12 - 1], [0]], np.uint64)
    pairs = audit.close_pairs(fp)
    assert pairs.tolist() == [[0, 1], [1, 2]]
    take = audit.capped(np.array([0, 1, 0, 0, 1, 1, 1]), np.array([2, 2, 2, 2, 3, 3, 3]), 2)
    assert take.tolist() == [0, 3, 1, 4, 6]
