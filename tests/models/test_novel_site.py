"""Small exact mixtures in the presence of repeated drawings and hidden positions."""

import numpy as np
import pytest

from casmi.inverse.novel_site import marginal


def fixture():
    # Three operators on one owner. Two produce the same first product.
    # The second has one operator. Slots 2 and 6 aren't in this parent roster.
    args = [
        np.array([0, 3, 4]),
        np.array([0, 2, 3, 5, 6]),
        np.array([0, 1, 0, 1, 2, 3], np.int32),
        np.array([0, 3, 4]),
        np.array([0, 3, 4, 7]),
        0,
        2,
        np.log([[2.0, 1.0], [1.0, 2.0], [1.0, 1.0], [3.0, 5.0]]) + 1000.0,
        np.log(
            np.array(
                [
                    [0.25, 0.5],
                    [0.75, 0.5],
                    [0.2, 0.9],
                    [1, 1],
                    [0.5, 0.2],
                    [0.5, 0.8],
                    [0.1, 0.5],
                    [1.0, 1.0],
                ],
                np.float32,
            )
        ),
        np.array([[0, 0], [0, 1], [1, 1]]),
    ]
    return args


def test_alias_and_normalizer():
    args = fixture()
    actual, error = marginal(*args)
    np.testing.assert_allclose(
        np.exp(actual),
        [[0.375, 0.5, 0.625], [0.50, 0.30, 0.175], [0.125, 0.20, 0.20], [1.0, 1.0, 1.0]],
        atol=1e-7,
    )
    assert error < 1e-6
    args[5] = 1
    part, _ = marginal(*args)
    np.testing.assert_array_equal(part, actual[-1:])


def test_bad_projection():
    args = fixture()
    args[2][1] = 3
    with pytest.raises(ValueError, match="another owner"):
        marginal(*args)
    args = fixture()
    args[8][7] = np.log(0.4)
    with pytest.raises(ValueError, match="leakage"):
        marginal(*args)
