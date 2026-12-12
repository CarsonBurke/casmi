"""Numerical sensitivity of one fixed slate, with one row per metric key."""

from dataclasses import dataclass

import numpy as np

from casmi.metric import MAX_RANK, grouped_rr


@dataclass(frozen=True)
class Bounds:
    """Reference value and inclusive extrema. Deltas are perturbed minus reference."""

    reference: float
    lower: float
    upper: float

    @classmethod
    def from_cases(cls, values: np.ndarray):
        return cls(values[0].item(), values.min().item(), values.max().item())

    @property
    def delta(self):
        return self.lower - self.reference, self.upper - self.reference


@dataclass(frozen=True)
class Sensitivity:
    rank: Bounds | None
    rr25: Bounds
    expected_rr25: Bounds


def _endpoint(x, step):
    # TwoSum recovers the exact residual. A rounded sum outside the closed
    # envelope would admit an impossible tie or crossing. Move it one ULP in.
    with np.errstate(over="raise"):
        total = x + step
        part = total - x
        residual = (x - (total - part)) + (step - part)
    outside = np.where(step > 0, residual < 0, residual > 0)
    return np.where(outside, np.nextafter(total, x), total)


def rank_bounds(logits, error, truth: int | None) -> Sensitivity:
    """Bound changes for independent finite float64 logits within absolute errors.

    Higher wins. Supply rows in tie priority order (e.g. incumbent order, then
    canonical key). Truth is a zero-based row or None. NaNs stay unscored.
    Error is a nonnegative scalar or one radius per row. A missing or unscored
    truth has no rank and always earns zero.

    Rank is one-based and uncapped. rr25 grades that stable order. expected_rr25
    instead grades the logits directly with casmi.metric's tolerance. For a slot
    exchange, use the rank interval to look up the range of frozen slot grades
    over all those positions, including both ends.

    Raising the truth and lowering every rival simultaneously minimizes the
    number ahead. Both edges of the metric tie band also increase with the
    truth, so each rival can only move from ahead to tied to behind. Reversing
    the perturbations gives the other extreme. O(n) time and space.
    """
    x = np.asarray(logits, dtype=np.float64)
    radius = np.asarray(error, dtype=np.float64)
    if x.ndim != 1 or np.isinf(x).any():
        raise ValueError("expected a vector of finite logits or NaN")
    if radius.shape not in ((), x.shape) or not np.isfinite(radius).all() or (radius < 0).any():
        raise ValueError("expected finite nonnegative scalar or per-logit errors")
    if truth is not None and (
        isinstance(truth, bool) or not isinstance(truth, (int, np.integer)) or not 0 <= truth < len(x)
    ):
        raise ValueError("invalid truth index")
    if truth is None or np.isnan(x[truth]):
        zero = Bounds(0.0, 0.0, 0.0)
        return Sensitivity(None, zero, zero)

    rows = np.arange(len(x))
    is_true = rows == truth
    step = np.where(is_true, radius, -radius)
    try:
        scores = np.stack([x, _endpoint(x, step), _endpoint(x, -step)])
    except FloatingPointError as exc:
        raise ValueError("logit envelope exceeds float64 range") from exc
    target = scores[:, truth, None]
    ahead = (scores > target) | ((scores == target) & (rows < truth))
    rank = 1 + ahead.sum(axis=1)
    rr = np.where(rank <= MAX_RANK, 1.0 / rank, 0.0)
    expected = grouped_rr(np.arange(3) * len(x), np.tile(is_true, 3), scores.ravel())
    return Sensitivity(Bounds.from_cases(rank), Bounds.from_cases(rr), Bounds.from_cases(expected))
