import numpy as np
import pytest
from scipy.optimize import check_grad

from scripts.v35 import replicate_noise as r


def observations():
    # Three peaks, two scans, one duplicated shape at a different scale.
    a = np.zeros((6, 2, 16), np.float32)
    a[:, :, 0] = 1
    a[:, :, 1] = 0.8
    a[:, :, 4] = np.tile([[0.2, 0.4], [0.3, 0.3], [0.5, 0.3]], (2, 1))
    a[:, :, 5] = np.log(a[:, :, 4])
    a[:, :, 7] = np.tile([[0.2], [0.2], [0.6]], (2, 2))
    return a, np.array([0, 3, 6])


def variance():
    return {k: dict(intercept=0.0, coefficients=[0.0] * 6, constant=1.0) for k in ("total", "within")}


def test_centered_shape_matches_independent_likelihood():
    a, off = observations()
    residual, _ = r.moments(a)
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    i = np.repeat([0, 1], 3)
    s, z, c = r.shape(i, residual, v, 2)
    for j in range(2):
        h = 1 / v[i == j]
        y = residual[i == j]
        cost = h @ ((y - np.average(y, axis=0, weights=h)) ** 2)
        assert s[j] == pytest.approx((cost[1] - cost[0]) * 0.5)
        assert s[j] > 0 and z[j] > 0 and 0 < c[j] < 1
    same = r.shape(i, residual + [7, 12], v, 2)
    np.testing.assert_allclose(same, (s, z, c), atol=1e-13)


def test_reversal_never_changes_confidence():
    a, off = observations()
    x = r.scores(a, off, variance())
    y = r.scores(a[:, ::-1], off, variance())
    for k in r.ARMS:
        np.testing.assert_allclose(np.stack(x[k])[:2], -np.stack(y[k])[:2])
        np.testing.assert_array_equal(x[k][2], y[k][2])


def test_zero_information_and_empty_cells_abstain():
    a, _ = observations()
    a[1:3, 0, 0] = 0
    a[3:, 1, :] = a[3:, 0, :]
    result = r.scores(a, np.array([0, 0, 3, 6, 6]), variance())
    for s, z, c in result.values():
        assert not np.any([s, z, c])


def test_linked_variation_exact_covariance_and_support():
    a, _ = observations()
    scan = np.repeat([0, 1], 3)
    links = np.array([[0, 0, 3], [0, 1, 4], [0, 2, 5]])
    x, v = r.recurrence(a, scan, np.array([0]), links)
    assert v[:, 2].sum() == pytest.approx(1)
    assert not v[:, 0].any()
    measured = r.report(x, v, variance())
    assert measured["persistent"] == measured["total"]["observed"] > 0
    a[3:, 0, 5] += np.array([0.2, -0.3, 0.5])
    x, v = r.recurrence(a, scan, np.array([0]), links)
    assert np.mean(v[:, 0]) > 0
    a[[3, 4], 1, 0] = 0
    assert len(r.recurrence(a, scan, np.array([0]), links)[0]) == 0


def test_balanced_variance_risk_gradient_and_constant():
    t = np.arange(1.0, 9.0)
    phi = np.c_[np.ones(8), t]
    w = 1 / t
    error = check_grad(
        lambda b: r.objective(b, phi, t, w)[0], lambda b: r.objective(b, phi, t, w)[1], np.array([0.2, 0.1])
    )
    assert error < 1e-5
    x = np.zeros((8, 6))
    out = np.c_[t, 2 * t, w]
    fit = r.fit(x, out)
    for name, v in r.variances(x, fit).items():
        np.testing.assert_allclose(v, fit[name]["constant"])


def test_no_missing_prediction_is_counted_as_a_zero():
    a, _ = observations()
    a[0, 0, 4] = 0
    with pytest.raises(ValueError, match="unmatched"):
        r.moments(a)


def test_calibration_splits_respect_acquisition_axis():
    from types import SimpleNamespace

    from scripts.v35 import replicate_noise_fit as fit

    series = SimpleNamespace(off=np.array([0, 2, 4, 5, 6]), index=np.array([0, 2, 1, 3, 4, 5]))
    idx, off = fit.rows(series, np.array([0, 3]))
    np.testing.assert_array_equal(idx, [0, 1, 5])
    np.testing.assert_array_equal(off, [0, 2, 3])
    series.index[5] = 4
    with pytest.raises(ValueError, match="changed side"):
        fit.rows(series, np.array([0, 3]))


def test_full_design_and_reliability_reject_invalid_confidence():
    from scripts.v35 import replicate_noise_issue as issue

    a, off = observations()
    g = np.zeros((2, 2, 4), np.float32)
    anchor = {"names": ["raw"], "beta": [0.0], "scale": [1.0]}
    x = issue.fit.evidence(a, g, off, anchor, variance())
    reverse = issue.fit.evidence(a[:, ::-1], g[:, ::-1], off, anchor, variance())
    reverse[:, 3::3] *= -1
    np.testing.assert_allclose(x, -reverse)
    design = issue.fit.designs(x)
    assert list(design) == ["scaled", "flat", "within", "total"]
    r = issue.reliability(np.array([1.0, 0.0, -1.0]), np.array([0.5, 0.0, 1.0]), np.array([1, 1, -1]))
    assert r["unresolved"] == 1
    assert r["observed"] == pytest.approx(5 / 6)
    assert r["bins"][-1]["predicted"] == 1.0
    with pytest.raises(ValueError, match="reliability"):
        issue.reliability(x[:, 1], np.full(len(x), -1.0), np.ones(len(x)))


def test_directional_nuisance_and_cross_terms():
    from scripts.v35 import replicate_noise_audit as audit

    a, off = observations()
    residual, _ = r.moments(a)
    index = np.repeat([0, 1], np.diff(off))
    variance = np.arange(1.0, 7.0)
    side = np.array([0, 1])
    out = audit.projection(index, residual, variance, side)
    change = audit.projection(index, residual[:, ::-1], variance, 1 - side)
    np.testing.assert_allclose(out[:, 1:], change[:, 1:], atol=1e-12)
    np.testing.assert_allclose(out[:, 2] ** 2, out[:, 3] + out[:, 4])
    np.testing.assert_allclose(
        out[:, 1:], audit.projection(index, residual + [2.0, 3.0], variance, side)[:, 1:], atol=1e-12
    )
    equal = audit.projection(index, residual, np.ones(len(index)), side)
    np.testing.assert_allclose(equal[:, -1], 1 / 3)


def test_directional_slope_fit_and_irrelevant_rows():
    from scripts.v35 import replicate_noise_slope as slope

    d = np.tile([1.0, 2.0, 0.0], 4)
    # Symmetric series-level deviations with within-series residual variation.
    signed = np.array([[1.5, 3.2, 0.0], [1.5, 2.8, 0.0], [-0.5, -0.8, 0.0], [-0.5, -1.2, 0.0]]).ravel()
    bounds = np.arange(0, 13, 3)
    result = slope.estimate(d, signed, bounds)
    m = result["joint"]
    assert m["beta"] == pytest.approx(0.5)
    assert m["tau2"] > 0 and m["sigma2"] > 0
    assert m["risk"] < result["independent"]["risk"]
    a, c = slope.predict(m, d, signed, bounds)
    b, k = slope.predict(m, d, -signed, bounds)
    np.testing.assert_array_equal(a, -b)
    np.testing.assert_array_equal(c, k)
    expected = slope.predict(
        m, d.reshape(-1, 3)[:, :2].ravel(), signed.reshape(-1, 3)[:, :2].ravel(), np.arange(0, 9, 2)
    )
    np.testing.assert_allclose((a, c), expected)


def test_directional_scale_retained_at_zero_evidence():
    from scripts.v35 import replicate_noise_slope as slope

    a, off = observations()
    # Symmetric log predictions around observed weights.
    a[:, :, 7] = 1
    a[:, :, 5] = np.array([[-1, 1], [0, 0], [1, -1]] * 2)
    a[:, :, 4] = np.exp(a[:, :, 5])
    params = {"variance": variance()}
    d, z, _ = slope.physical(a, np.zeros((2, 2, 4), np.float32), off, params, False).T
    np.testing.assert_allclose(d, np.sqrt(2))
    np.testing.assert_array_equal(z, 0)


@pytest.mark.parametrize(
    "bounds",
    [np.array([0, 2, 1, 3], dtype=np.uint8), np.array([0, 2, 1, 3]), np.array([0, 1, 3], dtype=np.uint64)],
)
def test_reject_wrapping_or_decreasing_offsets(bounds):
    from scripts.v35 import replicate_noise_slope as slope

    d = np.ones(3)
    with pytest.raises(ValueError, match="signed"):
        slope.estimate(d, d, bounds)
    with pytest.raises(ValueError, match="directional"):
        slope.predict(dict(beta=1.0, sigma2=1.0, tau2=0.0), d, d, bounds)
