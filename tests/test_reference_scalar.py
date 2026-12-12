from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery.reference_scalar import price, union


def example():
    m = SimpleNamespace(
        sid=np.array([[7, 8], [9, -1], [-1, -1]]),
        positions=np.array([[1, 2], [8, -1], [-1, -1]]),
        groups=np.array([[0, 0], [2, -1], [-1, -1]]),
    )
    e = SimpleNamespace(
        sid=np.array([6, 8, 10, 11, 11]),
        positions=np.array([0, 2, 5, 4, 9]),
        groups=np.array([0, 0, 1, 1, 3]),
        owner=np.array([0, 0, 0, 0, 1]),
        link=np.array([0, 0, 1, 1, 2]),
    )
    return m, np.array([[3.0, 2.0], [0.0, 0.0], [0.0, 0.0]]), e


def test_one_mass_per_identity_and_best_available_drawing():
    merged = union(*example())
    np.testing.assert_array_equal(merged.sid, [[7, 8, 11], [9, -1, 11], [-1, -1, -1]])
    z = price(merged, np.log([2.0, 3.0, 5.0]), 0.2)
    w = np.exp(z[:2] - merged.partition[:2, None])
    np.testing.assert_allclose(w.sum(axis=1), [2.25, 2.25])
    np.testing.assert_allclose(w[:, 2], [0.75, 1.25])
    assert np.isneginf(z[2]).all()


def test_normalization_includes_generated_competitors():
    m, z, e = example()
    merged = union(m, z, e, partition=np.array([5.0, 1.0, -np.inf]))
    corrected = price(merged, np.zeros(3), 0.5)
    np.testing.assert_allclose(corrected[:2, 2], [5.0, 1.0])
    with pytest.raises(ValueError, match="normalizer"):
        union(m, z, e, partition=np.zeros(3))


def test_alias_owner_and_row_drift():
    m, z, e = example()
    e.owner[2] = 1
    with pytest.raises(ValueError, match="crossed"):
        union(m, z, e)
    e.owner[2] = 0
    e.sid[1] = 7
    with pytest.raises(ValueError, match="drawing"):
        union(m, z, e)


def test_no_matching_references():
    m, z, e = example()
    empty = SimpleNamespace(**{k: v[:0] for k, v in vars(e).items()})
    merged = union(m, z, empty)
    np.testing.assert_array_equal(price(merged, np.empty(0), 0.2), np.where(m.sid >= 0, z, -np.inf))
