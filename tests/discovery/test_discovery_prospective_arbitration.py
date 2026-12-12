import numpy as np
import pytest

from casmi.inverse.analog_memory_scalar import Posterior
from scripts.discovery.prospective_arbitration_issue import changes, recover


def roster(duplicate=False):
    groups = np.array([[0, 0, 1, 1, 2, 2], [0, -1, -1, -1, 3, -1], [-1, -1, 2, 2, 1, 1]])
    absolute = np.array(
        [[1.0, 1.0, 3.0, 3.0, -1.0, -1.0], [2.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 2.0, 2.0, 4.0, 4.0]],
        np.float32,
    )
    alias = np.array([[0, 1, 2, 2 if duplicate else 3], [-1, -1, 4, -1], [1, 2, 3, 4]])
    gain = np.array([[0.0, np.log(2.0)], [0.0, 0.0], [0.0, 0.0]])
    p = Posterior(
        groups,
        np.zeros_like(absolute),
        np.zeros_like(absolute, dtype=float),
        absolute,
        alias,
        gain,
        (0.5, 0.5, 0.0),
    )
    return p, alias


def test_recovery():
    p, alias = roster()
    delta = changes(p, alias)
    np.testing.assert_allclose(delta, [[2.0, -2.0], [0.0, -1.0], [0.0, 0.0]])
    a = p.price()
    full = recover(p, delta, 3, w=1.0)
    zero = recover(p, delta, 3, c=0.0)
    half = recover(p, delta, 3, c=0.5, w=0.5)
    np.testing.assert_array_equal(a, recover(p, delta, 3))
    np.testing.assert_allclose(full[:2], p.price("free")[:2], atol=1e-14)
    np.testing.assert_allclose(full[0, :2], a[0, :2])
    np.testing.assert_allclose(full[0, 2:4] - zero[0, 2:4], 2.0)
    np.testing.assert_allclose(half[0, 2:5] - a[0, 2:5], -1.0)
    np.testing.assert_allclose(full[0, 5] - a[0, 5], np.log(2.0) - np.logaddexp(2.0, 0.0))
    arith = recover(p, delta, 3, arithmetic=True)
    np.testing.assert_allclose(arith[0, 4:], np.logaddexp(a[0, 4:], full[0, 4:]) - np.log(2.0))
    np.testing.assert_array_equal(full[-1], a[-1])
    np.testing.assert_array_equal(a, p.price())


def test_duplicate_support_and_unoffered_formula():
    p, alias = roster(duplicate=True)
    delta = changes(p, alias)
    np.testing.assert_allclose(delta[0], [2.0, -2.0])
    free = recover(p, delta, 3, w=1.0)
    assert np.isfinite(free[0, 4:]).sum() == 1
    strict = recover(p, delta, 3, strict=True, no_gain=True)
    assert not np.isfinite(strict[0, 4]) and np.isfinite(strict[0, 5]) and np.isfinite(strict[1, 4])
    with pytest.raises(ValueError):
        recover(p, delta, 3, w=1.0, arithmetic=True)
