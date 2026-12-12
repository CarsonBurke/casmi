"""Compare histogram diagnostics to direct enumeration on a tiny physical role."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import mass_allocation as audit


def test_fine_exposure_ignores_fixed_channels_and_weights_owners_equally():
    data = SimpleNamespace(
        owners=np.arange(3),
        indptr=np.array([0, 2, 5, 8]),
        indices=np.array([0, 32768, 0, 1, 37777, 1, 2, 65535]),
        values=np.array([0.1, 0.9, 0.3, 0.4, 0.5, 0.5, 0.5, 0.7]),
    )
    hist = audit.histogram(data, block=2)
    np.testing.assert_array_equal(hist.count[:3], [2, 2, 1])
    np.testing.assert_allclose(hist.power[:3], [0.1, 0.41, 0.25])
    np.testing.assert_allclose(hist.square[:3], [0.0082, 0.0881, 0.0625])
    draws = np.array([[1, 0, 0], [0.36, 0.64, 0], [0, 0.5, 0.5]])
    np.testing.assert_allclose(hist.probability[:3], draws.mean(axis=0))
    report = audit.summarize(hist, hist)
    assert report["never"] == 0 and report["one_four"] == pytest.approx(1)
    assert report["collision"] == pytest.approx((draws @ draws.T).mean())


def test_rare_and_untrained_mass_are_separate():
    fit = audit.Exposure(
        np.array([0, 1, 4, 6]), np.array([0, 1, 4, 6]), np.array([0, 1, 4, 6]), np.array([0, 0, 0.5, 0.5])
    )
    receiver = audit.Exposure(np.ones(4), None, None, np.array([0.3, 0.1, 0.4, 0.2]))
    report = audit.summarize(fit, receiver)
    assert report["receiver_only"] == 1 and report["never"] == 0.3
    assert report["one_four"] == 0.5 and report["five_sixteen"] == 0.2
    assert report["effective_le4"] == 0.8 and report["effective_le16"] == 1


def test_paired_differences_are_denominator_weighted_and_include_tails():
    from scripts.discovery import mass_allocation_grade as grade

    n = 128
    ramp = np.arange(n) / n
    family = np.arange(n) // 2
    rare = np.stack((ramp, 1 - ramp))
    scores = np.stack((0 * ramp, ramp, ramp, 0 * ramp), axis=1)
    result = grade.summarize(rare, scores, family, draws=150)
    values = np.array(result["result"])
    assert values.shape == (3, 3, 2, 3)
    lo, hi = ramp[: n // 4].mean(), ramp[-n // 4 :].mean()
    expected = np.array([[lo, hi, hi - lo], [hi, lo, lo - hi], [lo, hi, hi - lo]])
    np.testing.assert_allclose(values[:, :, 0, 0], expected)
    np.testing.assert_allclose(values[:, :, 1, 0], -expected)
    assert np.all(values[..., 1] <= values[..., 0]) and np.all(values[..., 2] >= values[..., 0])
