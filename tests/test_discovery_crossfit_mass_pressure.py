from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import crossfit_mass_pressure as pressure


def test_log_loss_chain_rule_and_logit_gradients():
    x = np.array([-8.0, 11.0, -3.0, 10.0, 9.0])
    g = np.array([0, 1, 2, 1, 3])
    truth = 3
    nll, group, within, slope, *q = pressure.row(x, truth, g)
    expected = np.exp(x) / np.exp(x).sum()
    assert nll == pytest.approx(-np.log(expected[truth])) and group + within == pytest.approx(nll)
    assert within == pytest.approx(np.log1p(np.exp(1)))
    np.testing.assert_allclose(pressure.row(x + 1000, truth, g), pressure.row(x, truth, g))
    eps = 1.0e-5

    def loss(t):
        return pressure.row(t, truth, g)[0]

    assert (loss(x * (1 + eps)) - loss(x * (1 - eps))) / (2 * eps) == pytest.approx(slope)
    for k, score in enumerate(q):
        d = (g == k) * eps
        assert (loss(x + d) - loss(x - d)) / (2 * eps) == pytest.approx(score - int(k == g[truth]), abs=1e-8)


def test_ordered_exposure_precedence_and_wrapped_intervals():
    native = SimpleNamespace(
        bits=np.arange(40), off=np.array([0, 40]), rep_start=np.array([100]), formula=np.array([[1]])
    )
    bank = SimpleNamespace(
        off=np.array([0, 1, 41, 44]), rep_start=np.array([50, 100, 200]), formula=np.array([[2], [1], [3]])
    )
    table = SimpleNamespace(
        slots=np.arange(35),
        maps=np.array([[1, 9, 32, 35]]),
        prefix=np.arange(31)[None],
        population=np.array([39]),
        groups=np.array([0]),
    )
    expected = np.r_[0, np.repeat(3, 8), np.repeat(2, 23), 0, 1, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]
    actual = pressure.partition(native, np.array([39]), table, bank)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="measured"):
        pressure.partition(native, np.array([7]), table, bank)
