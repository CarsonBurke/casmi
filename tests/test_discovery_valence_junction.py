import numpy as np
import pytest

from scripts.discovery import valence_junction as j


def test_root_permutation_and_missing_port():
    raw = np.array([2, j.io.PORT + 6, 8, 9, 2, 8, j.io.PORT + 6, 9, 2, 6, 8, 9], np.int32)
    off = np.array([0, 4, 8, 12])
    x = j.signatures(raw, off, np.array([0, 1]))
    np.testing.assert_array_equal(x[0], x[1])
    with pytest.raises(ValueError, match="missing attachment"):
        j.signatures(raw, off, np.array([2]))


def test_orientation_and_whole_side():
    shape = np.column_stack(([0, 1, 0], [0, 1, 0], [0, 1, 2], np.arange(3)))
    donor = np.array([[0, 1], [1, 0]])
    q = np.array([[0, 1], [1, 0], [2, 1]])
    marks = j.pair_features(shape, donor, q).reshape(len(q), -1, 3)
    np.testing.assert_array_equal(marks[0], marks[1])
    assert marks[2, 0, 0] == pytest.approx(np.log(3))
    assert marks[2, 2, 0] == 0
    assert marks[2, 5, 2] == 0.5
    assert marks[2, 7, 2] == 0


def test_ion_shifts_and_product_overlap():
    ions = np.zeros((1, 3, 16), np.float32)
    ions[0, 0, :4] = [101, 60, 161, 0.25]
    ions[0, 1, :4] = [103, 61, 164, 0.16]
    p = j.marks(ions, np.array([0]), np.array([[100.0, 60.0]]), 1.0, 0.0)
    np.testing.assert_allclose(p[0], [np.log1p(0.5), 0, np.log(2), 0.5, np.log1p(0.9), 0, np.log(3), 0.5])
