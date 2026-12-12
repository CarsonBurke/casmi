"""Calibrate mutually exclusive source and reach events for a frozen inverse."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

FIELDS = (
    "partition_difference",
    "peak_difference",
    "db_peak",
    "new_peak_gap",
    "db_peak_gap",
    "entropy_difference",
    "log_count_ratio",
    "log_db_count",
    "fresh_exposure",
    "decomposition_surplus",
    "indexed_exposure",
    "best_splice",
    "best_route_support",
)
TREATMENTS = ("fixed", "partition", "comparative", "retained")


def describe(logits):
    """Return normalized distribution and descriptive evidence, independent of correctness."""
    x = np.asarray(logits, np.float64)
    if not len(x) or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("an exclusive list must contain finite scores")
    z = logsumexp(x)
    q = x - z
    top = int(x.argmax())
    gap = x[top] - np.partition(x, -2)[-2] if len(x) > 1 else 0.0
    return q, z, x[top], gap, -np.exp(q) @ q


def observations(indexed, raw, splice, mass, duplicate):
    """Caller supplies one row per distinct structure, with aliases already consolidated."""
    if not (
        raw.shape == splice.shape == duplicate.shape
        and duplicate.dtype == bool
        and mass.shape == (len(raw), 3)
        and np.isfinite(splice).all()
        and np.isfinite(mass).all()
        and (mass[:, 0] > 0).all()
        and (mass[:, 1] >= mass[:, 0]).all()
        and mass[:, 1].sum() <= 1 + 1e-9
    ):
        raise ValueError("inconsistent generated support")
    live = ~duplicate
    db, z, peak, gap, entropy = describe(indexed)
    m = int(live.sum())
    if m:
        scores = raw[live].astype(np.float64) + splice[live]
        q, _, _, new_gap, new_entropy = describe(scores)
        # Preserve the partition of raw search. Splice only changes conditional odds.
        best = int(q.argmax())
        gen_z = logsumexp(raw[live].astype(np.float64))
        delta = gen_z - z
        diff = q[best] + gen_z - peak
        contact = splice[live][best]
        strongest = mass[live, 0][best]
    else:
        q = np.empty(0, np.float64)
        delta = diff = contact = strongest = new_gap = new_entropy = 0.0
    coverage = min(1.0, mass[live, 0].sum())
    x = np.array(
        [
            delta,
            diff,
            peak,
            new_gap,
            gap,
            new_entropy - entropy,
            np.log1p(m) - np.log1p(len(db)),
            np.log1p(len(db)),
            coverage,
            mass[live, 1].sum() - coverage,
            mass[duplicate, 1].sum(),
            contact,
            strongest,
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("invalid evidence")
    return x, db, q


@dataclass(frozen=True)
class Likelihood:
    """A training-only standardized linear decision and its stored preprocessing."""

    low: np.ndarray
    high: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray

    def logits(self, x):
        z = (np.clip(x, self.low, self.high) - self.mean) / self.scale
        return self.weight[0] + z @ self.weight[1:]

    @classmethod
    def fit(cls, x, y, *, balanced):
        """Under equal class mass the Bernoulli logit estimates a log likelihood ratio."""
        if (
            x.ndim != 2
            or y.shape != (len(x),)
            or y.dtype != bool
            or not np.isfinite(x).all()
            or not y.any()
            or y.all()
        ):
            raise ValueError("likelihood requires both events on the fit complement")
        center = x.mean(0)
        scale = x.std(0)
        scale[scale == 0] = 1
        design = np.column_stack((np.ones(len(x)), (x - center) / scale))
        weight = np.ones(len(y))
        if balanced:
            weight[y] = 0.5 * len(y) / y.sum()
            weight[~y] = 0.5 * len(y) / (~y).sum()

        def loss(beta):
            value = design @ beta
            nll = weight @ np.logaddexp(0.0, np.where(y, -value, value))
            return nll + 0.5 * beta @ beta, design.T @ (weight * (expit(value) - y)) + beta

        solution = minimize(
            loss,
            np.zeros(design.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options=dict(gtol=1e-8, ftol=1e-13, maxiter=250),
        )
        if not (solution.success and np.isfinite(solution.x).all()):
            raise ArithmeticError(solution.message)
        return cls(x.min(0), x.max(0), center, scale, solution.x)


def held_logits(x, missing, retained, fit, test):
    """Fit each event only on its own complement. Never read held labels."""
    if (
        fit.shape != test.shape
        or len(fit) != len(x)
        or fit.dtype != bool
        or test.dtype != bool
        or (fit & test).any()
        or not test.any()
    ):
        raise ValueError("overlap or invalid held set")
    train_idx = np.flatnonzero(fit)
    if len(train_idx) and train_idx.max() >= min(len(missing), len(retained)):
        raise ValueError("unlabelled owner in calibration")
    y = missing[train_idx]
    actual = train_idx[y]
    target = retained[actual]
    predictions = np.zeros((test.sum(), len(TREATMENTS), 2), np.float64)
    predictions[:, :, 1] = x[test, 8, None]
    models = {}
    for j, columns in ((1, 1), (2, len(FIELDS))):
        if y.any() and not y.all():
            model = Likelihood.fit(x[train_idx, :columns], y, balanced=True)
            predictions[:, j, 0] = model.logits(x[test, :columns])
            models[TREATMENTS[j]] = model
    predictions[:, 3, 0] = predictions[:, 2, 0]
    if target.any() and not target.all():
        model = Likelihood.fit(x[actual], target, balanced=False)
        predictions[:, 3, 1] = np.where(x[test, 8] > 0, expit(model.logits(x[test])), 0)
        models["reach"] = model
    return predictions, models


def events(prediction, prior):
    """Log probabilities of indexed, retained novel and unavailable outcomes."""
    if (
        not 0 < prior < 1
        or prediction.shape[-1] != 2
        or not np.isfinite(prediction).all()
        or (prediction[..., 1] < 0).any()
        or (prediction[..., 1] > 1).any()
    ):
        raise ValueError("invalid prior or predictive likelihood")
    odds = prediction[..., 0] + np.log(prior) - np.log1p(-prior)
    r = prediction[..., 1]
    missing = -np.logaddexp(0.0, -odds)
    with np.errstate(divide="ignore"):
        return np.stack((-np.logaddexp(0.0, odds), missing + np.log(r), missing + np.log1p(-r)), axis=-1)
