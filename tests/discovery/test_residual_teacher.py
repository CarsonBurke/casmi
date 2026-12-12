import numpy as np
import pytest

from scripts.discovery.residual_teacher import split


def test_family_split():
    family = np.arange(32).repeat(2)
    owners = np.tile(np.arange(len(family)), 3)
    held = family[owners] < 4
    a, b = (split(family, owners, held, i) for i in range(2))
    assert np.array_equal(a[1], ~b[1])
    assert np.array_equal(a[0], b[1] & ~held)
    assert np.array_equal(b[0], a[1] & ~held)
    assert all(train.any() for train, _ in [a, b])
    j = np.flatnonzero(a[0])[0]
    held[j] = True
    with pytest.raises(ValueError, match="family"):
        split(family, owners, held, 0)
