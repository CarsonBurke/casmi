import numpy as np
import pytest

from scripts.discovery.recurrence_audit import retained


def test_check_every_original_value_even_after_interleaving_and_at_owner_boundaries():
    old = (np.array([0, 2, 3]), np.array([2, 3, 5]), np.array([1.0, 3.0, 2.0]))
    new = (
        np.array([0, 4, 7]),
        np.array([1, 2, 3, 4, 1, 5, 7]),
        np.array([0.0, 1.0, 3.0, 0.0, 1.0, 2.0, 3.0]),
    )
    assert retained(old, new) == 3
    with pytest.raises(ValueError):
        retained(old, (np.array([0, 6, 7]), *new[1:]))
    new[2][2] += 1
    with pytest.raises(ValueError):
        retained(old, new)
