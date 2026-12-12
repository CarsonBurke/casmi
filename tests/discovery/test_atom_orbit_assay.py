import numpy as np

from scripts.discovery.atom_orbit_assay import HEADS, foreign, metrics


def test_tied_placements():
    valid = np.array([[1, 1, 0], [1, 1, 1]], bool)
    scores = np.broadcast_to(np.array([[1, 1, 100], [1, 2, 0]]), (len(HEADS), 2, 3))
    m = metrics(scores, valid)
    assert m["2"]["scores"]["graph"] == dict(first=0.5, rr=0.75)
    assert m["0"]["scores"]["graph"] == dict(first=0.25, rr=0.625)


def test_derangement():
    a = np.array([47.0, 12.0, 47.0, 77.0])
    j = foreign(a, np.array([1, 1, 1, -1]))
    assert np.array_equal(np.sort(j), np.arange(4))
    assert (np.arange(4) != j).all()
