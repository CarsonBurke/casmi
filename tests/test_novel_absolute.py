import numpy as np
import pytest

from casmi.inverse import novel_absolute as absolute


def cases():
    # Three ways to draw graph zero, from two parents. Graph one is specific to one source.
    carry = np.log(3.0)
    return [
        np.array([0, 2, 4]),
        np.array([0, 2, 3, 4]),
        np.array([0, 1, 0, 0], np.int32),
        np.array([2, 1], np.int16),
        np.array([np.log(2.0 / 3), -carry, 0.0, 0.0, 0.0], np.float32),
        np.array([carry, np.log(2.0), np.log(2.0)], np.float32),
        np.log([2.0, 2.0, 4.0]),
        np.array([3, 3, 8], np.int32),
        np.array([65, 65, 1], np.int16),
        np.array([9, 9, 9], np.int32),
        np.array([5.0, 5.0, 8.0], np.float32),
        np.array([2, 2, 1], np.int32),
    ]


def test_absolute_shared_graph_and_singleton():
    args = cases()
    native, chosen, address, support, residual = absolute.project(*args)
    np.testing.assert_allclose(native, np.log([2.0, 1.0]), atol=1e-6)
    assert chosen.tolist() == [2, 0] and address.tolist() == [0] and residual < 1e-6
    expected = np.array(
        [np.log(3.0), np.log(2.0), np.log(1.75), np.log(7.0), 11.75 / 1.75, 8.0, 0.0, np.log(2.0)]
    )
    np.testing.assert_allclose(support[0], expected, atol=1e-6)
    x = np.zeros((3, 7), float)
    x[0, 5] = np.log(2)
    x[:2, 6] = np.log(2)
    data = dict(native=native, chosen=chosen, address=address, support=support)
    result = absolute.direct(data, x, args[3], args[6], 0, 2)
    np.testing.assert_allclose(
        result, np.log([[2.0, 2.0, 4.0, 3.5, 7.0], [1.0, 1.0, 1.0, 0.25, 1.0]]), atol=1e-6
    )
    np.testing.assert_allclose(result[1:], absolute.direct(data, x, args[3], args[6], 1, 2))


def test_absolute_reject_mismatch():
    args = cases()
    args[5][1] += 1.0
    with pytest.raises(ValueError, match="score conflict"):
        absolute.project(*args)
    args = cases()
    args[9][2] = 5
    with pytest.raises(ValueError, match="composition"):
        absolute.project(*args)
