import numpy as np
import pytest

from scripts.discovery import observed_overlay_grade as overlay


def test_affected_and_ordinary_change_are_independent():
    mask = np.array([[True, False], [False, True]])
    a = np.zeros((2, 2))
    b = np.array([[3.0, 0.0], [1e-8, -2.0]])
    audit = overlay.classification(mask, a, b)
    assert audit["affected"]["changed"] == 2 and audit["affected"]["over_one"] == 2
    assert audit["ordinary"]["changed"] == 1 and audit["ordinary"]["maximum"] == 1e-8
    with pytest.raises(ValueError):
        overlay.classification(mask, a, b[:1])


def test_no_test():
    with pytest.raises(ValueError):
        overlay.report("test", "bad", "bad")
