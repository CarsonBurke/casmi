"""Calibrate disjoint catalogue, generated, and outside candidate mass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, log_expit, logsumexp


def log_distribution(scores: np.ndarray, inverse_temperature: float = 1.) -> np.ndarray:
    """Normalize each finite score list. Empty lists carry no candidate mass."""
    live = np.isfinite(scores)
    x = np.where(live, scores, -np.inf)
    maximum = x.max(axis=1, initial=-np.inf, keepdims=True)
    centered = (x - np.where(np.isfinite(maximum), maximum, 0.)) * inverse_temperature
    norm = logsumexp(centered, axis=1, keepdims=True)
    return centered - np.where(np.isfinite(norm), norm, 0.)


def absence_features(scores: np.ndarray, absent_logit: np.ndarray) -> np.ndarray:
    """Use gauge-invariant raw absence odds, top margin, and normalized entropy."""
    live = np.isfinite(scores)
    scores = np.where(live, scores, -np.inf)
    n = live.sum(axis=1)
    if scores.shape[1] < 2:
        gap = np.zeros(len(scores))
    else:
        top = np.partition(scores, -2, axis=1)[:, -2:]
        gap = np.diff(np.where(n[:, None] >= 2, top, 0.), axis=1)[:, 0]
    logp = log_distribution(scores)
    entropy = -(np.exp(logp) * np.where(live, logp, 0.)).sum(axis=1) / np.log(np.maximum(n, 2))
    log_odds = np.full(len(scores), np.inf)
    supported = n > 0
    log_odds[supported] = absent_logit[supported] - logsumexp(scores[supported], axis=1)
    return np.column_stack((log_odds, np.log1p(gap), entropy))


@dataclass(frozen=True)
class AbsenceCalibration:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def log_odds(self, x: np.ndarray) -> np.ndarray:
        return self.coefficients[0] + ((x - self.mean) / self.scale) @ self.coefficients[1:]


def fit_absence(x: np.ndarray, absent: np.ndarray, penalty: float = .01) -> AbsenceCalibration:
    """Fit regularized Bernoulli log loss and standardize on fit queries."""
    if not np.isfinite(x).all() or not (absent.any() and (~absent).any()):
        raise ValueError("absence calibration needs finite features and both outcomes")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0., scale, 1.)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))

    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        logits = design @ weights
        gradient = design.T @ (expit(logits) - absent) / len(absent)
        gradient[1:] += penalty * weights[1:]
        nll = np.mean(np.logaddexp(0., logits) - absent * logits)
        return float(nll + .5 * penalty * (weights[1:] @ weights[1:])), gradient

    result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"absence calibration failed: {result.message}")
    return AbsenceCalibration(mean, scale, result.x)


def fit_inverse_temperature(scores: np.ndarray, truth: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Fit one conditional ranking scale on lists containing a finite truth."""
    informative = (truth & np.isfinite(scores)).any(axis=1) & (np.isfinite(scores).sum(axis=1) > 1)
    if weights is not None:
        informative &= weights > 0.
    if not informative.any():
        return 1.
    scores, truth = scores[informative], truth[informative]
    w = weights[informative] if weights is not None else None

    def loss(log_beta: float) -> float:
        logp = log_distribution(scores, np.exp(log_beta))
        truth_logp = logsumexp(np.where(truth, logp, -np.inf), axis=1)
        return float(-np.average(truth_logp, weights=w) + .005 * log_beta**2)

    result = minimize_scalar(loss, bounds=(-4., 4.), method="bounded")
    if not result.success:
        raise ValueError("conditional temperature fit failed")
    return float(np.exp(result.x))


def candidate_log_mass(
    catalogue: np.ndarray,
    generated: np.ndarray,
    absence_log_odds: np.ndarray,
    conditional_hit: np.ndarray,
    beta_catalogue: float = 1.,
    beta_generated: float = 1.,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate posterior mass with disjoint lists and an explicit outside outcome."""
    live_db = np.isfinite(catalogue).any(axis=1)
    live_gen = np.isfinite(generated).any(axis=1)
    absence_log_odds = np.where(live_db, absence_log_odds, np.inf)
    conditional_hit = np.where(live_gen, conditional_hit, 0.)
    with np.errstate(divide="ignore"):
        db_mass = log_expit(-absence_log_odds)
        gen_mass = log_expit(absence_log_odds) + np.log(conditional_hit)
        outside = log_expit(absence_log_odds) + np.log1p(-conditional_hit)
    return (
        log_distribution(catalogue, beta_catalogue) + db_mass[:, None],
        log_distribution(generated, beta_generated) + gen_mass[:, None],
        outside,
    )


def fit_catalogue_prior(
    spectral: np.ndarray,
    truth: np.ndarray,
    prior_features: np.ndarray,
    weights: np.ndarray,
    *,
    budget: float = 1.,
    ridge: float = .05,
) -> np.ndarray:
    """Fit monotone bounded log-prior weights by conditional list likelihood."""
    included = (truth & np.isfinite(spectral)).any(axis=1) & (weights > 0)
    if not included.any():
        raise ValueError("catalogue prior needs eligible scoreable truths")
    score, labels, x = spectral[included], truth[included], prior_features[included]
    w = weights[included]
    w = w / w.sum()
    if not np.isfinite(x).all() or ((x < 0.) | (x > 1.)).any():
        raise ValueError("catalogue prior features must be finite and in [0, 1]")

    def loss(coefs: np.ndarray) -> tuple[float, np.ndarray]:
        logp = log_distribution(score + x @ coefs)
        target_logp = np.where(labels, logp, -np.inf)
        nll = -logsumexp(target_logp, axis=1)
        derivative = np.exp(logp) - np.exp(target_logp + nll[:, None])
        grad = np.einsum("q,qc,qcf->f", w, derivative, x, optimize=True)
        return float(w @ nll + .5 * ridge * (coefs @ coefs)), grad + ridge * coefs

    size = x.shape[2]
    result = minimize(
        loss, np.zeros(size), jac=True, method="SLSQP", bounds=[(0., budget)] * size,
        constraints=[{"type": "ineq", "fun": lambda x: budget - x.sum(), "jac": lambda x: -np.ones_like(x)}],
        options={"ftol": 1e-9},
    )
    if not result.success:
        raise ValueError(f"catalogue prior fit failed: {result.message}")
    return result.x


def in_catalogue_gauge(
    raw_catalogue: np.ndarray,
    catalogue_log_mass: np.ndarray,
    generated_log_mass: np.ndarray,
    beta_catalogue: float,
) -> np.ndarray:
    """Map generated scores into unchanged catalogue units for rank decisions."""
    positive = np.isfinite(catalogue_log_mass).any(axis=1)
    raw = np.where(np.isfinite(raw_catalogue), raw_catalogue, -np.inf)
    original_top = raw.max(axis=1, initial=-np.inf)
    posterior_top = catalogue_log_mass.max(axis=1, initial=-np.inf)
    result = generated_log_mass.copy()
    result[positive] = original_top[positive, None] + (
        generated_log_mass[positive] - posterior_top[positive, None]
    ) / beta_catalogue
    return result
