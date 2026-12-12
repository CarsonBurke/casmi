import numpy as np
import pytest

from casmi.models.inverse import conditional_native as c


def menu():
    group = np.array([[3, 8, 3, 8, -1], [8, 3, -1, -1, -1], [-1] * 5])
    z = np.array([[1000.0, -3, 1001.0, -4, 0], [7, -2, 0, 0, 0], [0] * 5])
    native = np.array([[8.0, 1, 3.0, 4, 0], [-3, 2, 0, 0, 0], [0] * 5], np.float32)
    raw = np.array([[1.0, 2, 1, 0, 0], [1, 2, 0, 0, 0], [0] * 5], np.float32)
    return group, native, z, raw


def test_unchanged_cross_and_half_formula_control_exact_and_no_mutation():
    g, n, z, x = menu()
    raw = z + x
    assert np.array_equal(c.price(g, n, z, x), raw)
    assert np.array_equal(c.price(g, n, z, x, "cross"), raw - 0.5 * c.NATIVE * n.astype(float))
    y = c.price(g, n, z, x, "half")
    assert y.dtype == np.float64 and np.array_equal(y[1:], raw[1:])
    assert np.array_equal(c.price(g, n, z, x, c.Weights(0.5)), y)
    for j in (3, 8):
        selected = g[0] == j
        np.testing.assert_allclose(np.logaddexp.reduce(raw[0, selected]), np.logaddexp.reduce(y[0, selected]))
        target = raw[0, selected] - 0.5 * c.NATIVE * n[0, selected].astype(float)
        assert np.isclose(np.diff(y[0, selected]), np.diff(target)).all()
    assert all(np.array_equal(a, b) for a, b in zip((g, n, z, x), menu(), strict=True))


def test_three_powers_match_direct_conditional_and_reordering():
    g, n, z, x = menu()
    w = c.Weights(0.7, 1.4, 1.2)
    y = c.price(g, n, z, x, w._asdict())
    assert np.array_equal(y[:, ::-1], c.price(g[:, ::-1], n[:, ::-1], z[:, ::-1], x[:, ::-1], w))
    for i in range(len(g)):
        for j in np.unique(g[i]):
            if j < 0:
                continue
            here = g[i] == j
            a = n[i, here].astype(float) * c.NATIVE
            b = w.native * a + w.attributes * (z[i, here] - a) + w.physical * x[i, here].astype(float)
            expected = b - np.logaddexp.reduce(b) + np.logaddexp.reduce(z[i, here] + x[i, here])
            np.testing.assert_allclose(y[i, here], expected, atol=1e-12, rtol=0)
    assert not c.price(g[2:], n[2:], z[2:], x[2:], "half").any()


def test_invalid_prices_or_settings_are_rejected():
    g, n, z, x = menu()
    for w in ("zero", "wrong", None, {}, c.Weights(-1), c.Weights(np.nan)):
        with pytest.raises(ValueError):
            c.price(g, n, z, x, w)
    x[-1, -1] = 1
    with pytest.raises(ValueError, match="padding"):
        c.price(g, n, z, x, "half")
    with pytest.raises(ValueError, match="axes"):
        c.price(g, n, z[:1], x, "half")
