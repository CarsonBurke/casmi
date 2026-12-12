import numpy as np
import pytest

from scripts.discovery import exchange_read as read


def test_correct_assignment_can_hide_winner_bias():
    bits = np.eye(2, dtype=np.uint8)
    rows = np.array([[0, 1]])
    z = np.array([[5.0, -5.0], [1.0, -1.0]])
    m = read.feature_metrics(z, bits, rows, rows)
    centered = read.feature_metrics(z - z.mean(0), bits, rows, rows)
    assert m["assigned"] == centered["assigned"] == 1
    assert m["both"] == m["pooled_both"] == 0
    assert centered["both"] == centered["pooled_both"] == 1
    assert m["directional"] == 0.5
    np.testing.assert_allclose(m["midpoint_cost"], m["bce"] - centered["bce"])
    np.testing.assert_allclose(centered["midpoint_cost"], 0)


def test_permuted_drawing_axis_and_unchanged_bits():
    bits = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 1]])
    z = np.array([[5.0, -2.0, 3.0], [-5.0, 1.0, -2.0], [0.0, 0.0, 0.0]])
    rows = np.array([[0, 1], [0, 2]])
    cols = np.array([[1, 0], [1, 2]])
    m = read.feature_metrics(z, bits, rows, cols)
    np.testing.assert_array_equal(m["empty"], [0, 1])
    np.testing.assert_array_equal(m["assigned"], [1, 0])
    np.testing.assert_array_equal(m["both"], [1, 0])
    np.testing.assert_array_equal(m["pooled_both"], [1, 0])
    target = np.mean(np.logaddexp(0.0, -np.array([2.0, 3.0, 1.0, 2.0])))
    np.testing.assert_allclose(m["bce"], [target, 0])


def test_residual_overrides_explicit_and_issued_values_are_bound():
    bits = np.eye(2, dtype=np.uint8)
    rows = np.array([[0, 1]])
    cols = np.array([[1, 0]])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    y = np.array([[2.0, 0.0], [0.0, 0.0]])
    inputs = {"evidence": x, "explicit": x, "residual": y, "native": x + y}
    ref = np.array([[1.0], [2.0], [1.0], [0.0]])
    values, err = read.compare(inputs, bits, rows, cols, ref)
    assert values["lost"] == 1 and values["rescued"] == 0
    assert values["explicit_both"] == 1 and values["native_both"] == 0
    assert not any(err.values())
    with pytest.raises(ValueError, match="reproduced"):
        read.compare(inputs, bits, rows, cols, ref + 1)
