"""Independent tiny Gaussian checks of the shared acquisition-slope model."""

import math

import numpy as np
import pytest

from scripts.v35 import replicate_noise_slope as slope


def dense(model, d, z):
    """Marginalize one Gaussian slope as a full covariance and whiten literally."""
    mean = model["beta"] * d
    covariance = model["sigma2"] * np.eye(len(d)) + model["tau2"] * np.outer(d, d)
    chol = np.linalg.cholesky(covariance)
    positive, negative, signal = np.linalg.solve(chol, np.column_stack([z - mean, z + mean, mean])).T
    # Like the fitted objective, omit the fixed n log(2 pi)/2.
    logdet_term = np.log(np.diag(chol)).sum()
    loss = 0.5 * (positive @ positive) + logdet_term
    other = 0.5 * (negative @ negative) + logdet_term
    confidence = math.erf(np.linalg.norm(signal) / math.sqrt(2))
    return other - loss, confidence, loss


def dense_risk(model, d, z, bounds):
    total = 0.0
    for i, j in zip(bounds[:-1], bounds[1:], strict=True):
        live = d[i:j] > 0
        if live.any():
            total += dense(model, d[i:j][live], z[i:j][live])[2]
    return total / np.count_nonzero(d)


@pytest.mark.parametrize("tau2", [0.0, 0.29])
def test_literal_marginal_likelihood_at_mixed_widths(tau2):
    model = dict(beta=0.64, sigma2=1.73, tau2=tau2)
    d = np.array([0.0, 0.0, 0.31, 0.75, 2.0, 1.0, 3.0, 0.7, 0.7])
    z = np.array([0.0, 0.0, -1.0, 0.0, 1.5, 1.1, -0.8, 2.0, -2.0])
    bounds = np.array([0, 2, 3, 4, 7, 9])
    oracle = np.array([dense(model, d[i:j], z[i:j]) for i, j in zip(bounds[:-1], bounds[1:], strict=True)])
    scores, c = slope.predict(model, d, z, bounds)
    np.testing.assert_allclose([scores, c], oracle[:, :2].T, atol=2e-14, rtol=1e-13)
    assert scores[0] == c[0] == 0.0
    assert scores[2] == scores[4] == 0.0 and c[2] > 0 and c[4] > 0
    single = np.array([dense(model, d[i : i + 1], z[i : i + 1]) for i in range(len(d))])
    np.testing.assert_allclose(slope.predict(model, d, z), single[:, :2].T, atol=2e-14)
    ix = np.array([8, 7, 3, 5, 6, 4, 1, 0, 2])
    order = np.array([4, 2, 3, 0, 1])
    rev = slope.predict(model, d[ix], -z[ix], np.r_[0, np.diff(bounds)[order].cumsum()])
    np.testing.assert_allclose(rev, [-scores[order], c[order]], atol=2e-14)


def test_physical_recovers_separation_after_normal_cdf_saturates():
    # Equal measurements imply z=0 despite strong disagreement between predictions.
    obs = np.zeros((2, 2, 16))
    obs[:, :, 0] = 1
    obs[:, :, 5] = [[-1.0, -21.0], [-21.0, -1.0]]
    obs[:, :, 4] = np.exp(obs[:, :, 5])
    obs[:, :, 7] = 0.5
    law = dict(intercept=0.0, coefficients=[0.0] * 6)
    params = {"variance": {"within": law, "total": law}}
    g = np.zeros((1, 2, 4))
    d, z, _ = slope.physical(obs, g, np.array([0, 2]), params, baseline=False).T
    assert d[0] == pytest.approx(math.sqrt(200.0))
    assert z[0] == 0
    assert slope.predict(dict(beta=1.0, sigma2=1.0, tau2=0.0), d, z)[1][0] == 1.0
    model = dict(beta=0.57, sigma2=1.17, tau2=0.4)
    predicted = slope.predict(model, d, z)
    np.testing.assert_allclose(np.ravel(predicted), dense(model, d, z)[:2], atol=1e-13)
    # For repeated evidence, the shared random slope bounds achievable discrimination.
    _, c = slope.predict(model, 1e5 * d, z)
    limit = math.erf(model["beta"] / math.sqrt(2 * model["tau2"]))
    assert 0 < predicted[1][0] < c[0] < 1
    assert c[0] == pytest.approx(limit, abs=2e-12)


def test_positive_derivative_at_zero_does_not_prove_zero_random_slope():
    # One high-leverage group stabilizes the pooled mean. The others disagree
    # along the slope direction, with small within-group measurement errors.
    d = np.array([10.0, 10.0, 1.0, 1.0, 1.0, 1.0])
    z = 0.55 * d + np.array([0.1, -0.1, 1.1, 0.9, -0.9, -1.1])
    bounds = np.array([0, 2, 4, 6])
    models = slope.estimate(d, z, bounds)
    for key in ("independent", "joint"):
        fitted = models[key]
        assert fitted["risk"] == pytest.approx(dense_risk(fitted, d, z, bounds), abs=2e-11)
    candidate = dict(beta=0.55, sigma2=0.02, tau2=0.5)
    assert models["joint"]["risk"] <= dense_risk(candidate, d, z, bounds) + 1e-10


@pytest.mark.parametrize(
    "change",
    [dict(beta=-0.1), dict(beta=np.inf), dict(sigma2=0.0), dict(sigma2=np.nan), dict(tau2=-0.01)],
)
def test_invalid_laws_rejected_even_when_aggregate_variance_looks_positive(change):
    model = dict(beta=0.5, sigma2=2.0, tau2=0.1)
    with pytest.raises(ValueError):
        slope.predict(model | change, np.array([1.0, 2.0]), np.array([1.0, 2.0]))
