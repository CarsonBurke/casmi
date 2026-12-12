import numpy as np
import pytest

from scripts.discovery import prospective_contrast as selector
from scripts.discovery import prospective_precision as p


def test_precise_evidence_uses_joint_physical_assignment_and_opposite_mass_controls():
    table = np.zeros((2, 3, 1, 2, 2, 12), np.uint8)
    profile = np.array([[7, 0]], np.int32)
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :4, 0] = 140
    values[0, :4, 2] = 330
    assert p.complete(values) > 0
    hits = np.zeros((4, 8), np.uint8)
    hits[:, 0] = np.arange(4)
    hits[:, 4:] = np.array([[0, 0], [0, 2000], [1123, -1123], [-1123, 1123]], "<i2").view(np.uint8)
    out = p.record(
        table,
        1,
        profile,
        np.array([0]),
        np.array([0]),
        np.array([[1, -1]]),
        values,
        np.array([0, 4, 4]),
        hits,
    )
    assert out.tolist() == [[2, 1, 1], [1, 1, 1]]
    assert table[:, :, 0, 1, 1, 0].tolist() == [[3, 8, 4], [1, 8, 4]]
    assert not table[:, :, 0, 0].any()
    assert not table[:, :, :, :, 0].any()
    values[0, 0, 0] = 2200
    with pytest.raises(ValueError, match="truncated"):
        p.complete(values)


def test_density_mask_symmetric_with_inclusive_relative_bound_and_positive_support():
    z = np.zeros((3, 31, 4), np.uint8)
    for col, widths in enumerate([(3, 3, 2), (20, 19, 18), (29, 26, 29), (0, 1, 1)]):
        for row, width in enumerate(widths):
            z[row, :width, col] = 2
    assert p.balanced(z).tolist() == p.balanced(z[[1, 2, 0]]).tolist() == [True, True, False, False]


def test_held_slot_symmetry_on_complete_table():
    g = np.ones(3, int)
    m = selector.Slate(g, np.zeros((3, 0), np.uint8), np.array([0.1, 0.6, 0.3]))
    inputs = np.zeros((3, 3, 25), np.uint8)
    inputs[0, 0, :10] = 3
    inputs[1, 1, 1:10] = 1
    inputs[2, 2, -10:] = 2
    a = p.controls_at(m, np.arange(25), inputs)
    b = p.controls_at(m, np.arange(25), inputs[[0, 2, 1]])
    assert np.allclose(a[1, 2][0][[2, 5]], -b[1, 2][0][[2, 5]])
    assert np.array_equal(a[0, 1][1], b[0, 2][1])
