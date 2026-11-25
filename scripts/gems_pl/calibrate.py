"""Exact finite-sample precision bounds when candidate windows can omit the truth."""

from dataclasses import dataclass

from scipy.stats import beta


@dataclass(frozen=True)
class Counts:
    closed: int
    correct: int
    wrong: int
    opened: int
    open_accepted: int

    def __post_init__(self):
        if (self.closed <= 0 or self.opened <= 0 or min(self.correct, self.wrong, self.open_accepted) < 0
                or self.correct + self.wrong > self.closed or self.open_accepted > self.opened):
            raise ValueError("invalid open/closed calibration counts")


def precision(prevalence: float, correct: float, wrong: float, open_accepted: float) -> float | None:
    if not 0 <= prevalence <= 1:
        raise ValueError("prevalence is a probability")
    selected = prevalence * (correct + wrong) + (1 - prevalence) * open_accepted
    return prevalence * correct / selected if selected else None


def confidence(counts: Counts, confidence_level: float = .95) -> tuple[float, float, float]:
    """Joint one-sided bounds for correct yield, wrong yield and open false acceptance."""
    if not 0 < confidence_level < 1:
        raise ValueError("confidence level must be in (0,1)")
    alpha = (1 - confidence_level) / 3
    y, w, n = counts.correct, counts.wrong, counts.closed
    f, m = counts.open_accepted, counts.opened
    return (float(beta.ppf(alpha, y, n - y + 1)) if y else 0.0,
            float(beta.isf(alpha, w + 1, n - w)) if w < n else 1.0,
            float(beta.isf(alpha, f + 1, m - f)) if f < m else 1.0)


def minimum_prevalence(target: float, correct: float, wrong: float, open_accepted: float) -> float | None:
    """The smallest truth-in-window share compatible with the requested precision."""
    if not 0 < target < 1:
        raise ValueError("precision target must be in (0,1)")
    surplus = (1 - target) * correct - target * wrong
    if correct <= 0 or surplus < 0:
        return None
    return target * open_accepted / (surplus + target * open_accepted) if open_accepted else 0.0
