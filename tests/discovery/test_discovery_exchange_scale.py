import numpy as np
import pytest

from scripts.discovery.exchange_scale import dissect


def test_scale_direction_and_swap_decomposition():
    bits = np.eye(2)
    rows = np.array([[0, 1]])
    initial = np.array([[1.0, -2.0], [-1.0, 1.0]])
    same_scale = dissect(-initial, initial, bits, rows, rows)
    assert same_scale["scale"] == 0 and same_scale["direction"] > 0
    changed = dissect(2 * initial, initial, bits, rows, rows)
    assert changed["scale"] < 0 and changed["direction"] == 0
    other = np.array([[-4.0, 0.0], [-1.0, 1.0]])
    forward = dissect(other, initial, bits, rows, rows)
    reverse = dissect(initial, other, bits, rows, rows)
    for name in ("scale", "direction"):
        np.testing.assert_allclose(forward[name], -reverse[name])
    with pytest.raises(ValueError, match="query"):
        dissect(initial * 0, initial, bits, rows, rows)
