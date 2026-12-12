import numpy as np
import pytest
from scipy.integrate import quad

from casmi.inverse import analog_memory_odds as evidence


def test_excess_integrals():
    for m in [0.003, 1.0, 105.0]:
        for t in [0.0, 0.25, 1.0, 5.0]:
            expected = quad(lambda x, m=m, t=t: np.exp(-2 * x) * (1 + x / m) ** t, 0, np.inf)[0]
            np.testing.assert_allclose(np.exp(evidence.poisson(t, m)), expected, rtol=1e-8)
            q = m / (1 + m)
            average = quad(lambda x, t=t: (1 - x) * x**t, q, 1)[0] / (1 - q)
            np.testing.assert_allclose(
                np.exp(evidence.geometric(t, m)), average / ((1 - q) * q**t), rtol=1e-8
            )


def test_source_centering_never_crosses_formulas():
    rates = np.log([[[2.0, 4.0, 8.0, 5.0, 10.0], [11.0, 17.0, 9.0, 8.0, 2.0]]])
    db = np.array([[0.0, 0.0, 0.0], [0.0, -np.inf, -np.inf]])
    live = np.array([[1, 1], [1, 0]], bool)
    group = np.array([[1, 1, 2, 2, 1], [1, -1, -1, 1, -1]])
    result = evidence.centered(rates, db, live, group)
    np.testing.assert_allclose(np.exp(result), [[[5 / 8, 10 / 3], [8 / 11, 1]]])
    group[1, 3] = 2
    with pytest.raises(ValueError):
        evidence.centered(rates, db, live, group)


def test_redistribution_conserves_mass():
    v = np.array([[0.0, 1.0], [-np.inf, -np.inf]])
    y = v + np.array([[1.0, 0.0], [0.0, 0.0]])
    z = evidence.preserve(v, y)
    np.testing.assert_allclose(np.exp(z).sum(1), np.exp(v).sum(1))
