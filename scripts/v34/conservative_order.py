from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isclose, lcm

from casmi.metric import MAX_RANK

_SCALE = lcm(*range(1, MAX_RANK + 1))
_CREDIT = tuple(_SCALE // rank for rank in range(1, MAX_RANK + 1))


@dataclass(frozen=True)
class Posterior:
    mass: Mapping[str, float]
    outside: float


@dataclass(frozen=True)
class Comparison:
    gains: tuple[float, ...]

    @property
    def worst_gain(self) -> float:
        return min(self.gains)

    @property
    def accepted(self) -> bool:
        return self.worst_gain > 0


@dataclass(frozen=True)
class Decision:
    order: tuple[str, ...]
    steps: tuple[Comparison, ...]
    worst_gain_vs_baseline: float


def _weights(row: Posterior, keys: set[str]) -> tuple[dict[str, int], int]:
    if row.mass.keys() != keys:
        raise ValueError("posterior must cover exactly the baseline metric keys")
    labels = tuple(row.mass)
    values = [float(row.mass[key]) for key in labels] + [float(row.outside)]
    if not all(0 <= p <= 1 for p in values):
        raise ValueError("probabilities must be finite and in [0, 1]")
    ratios = [p.as_integer_ratio() for p in values]
    scale = max(d for _, d in ratios)
    units = [n * (scale // d) for n, d in ratios]
    total = sum(units)
    if not isclose(total / scale, 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("posterior including outside must sum to one")
    return dict(zip(labels, units[:-1], strict=True)), total * _SCALE


def conservative_order(
    baseline: Sequence[str],
    proposals: Iterable[Sequence[str]],
    ensemble: Iterable[Posterior],
) -> Decision:
    incumbent = tuple(baseline)
    keys = set(incumbent)
    if len(keys) != len(incumbent) or any(not isinstance(k, str) or not k.strip() for k in keys):
        raise ValueError("expected distinct nonblank metric keys")
    members = [_weights(row, keys) for row in ensemble]
    if not members:
        raise ValueError("empty posterior ensemble")

    def scores(order):
        ranked = tuple(zip(order[:MAX_RANK], _CREDIT, strict=False))
        return [sum(mass[k] * credit for k, credit in ranked) for mass, _ in members]

    def gains(new, old):
        return tuple((a - b) / denom for a, b, (_, denom) in zip(new, old, members, strict=True))

    original = current = scores(incumbent)
    steps = []
    for proposal in proposals:
        order = tuple(proposal)
        if len(order) != len(keys) or set(order) != keys:
            raise ValueError("proposal must permute the baseline metric keys")
        trial = scores(order)
        step = Comparison(gains(trial, current))
        steps.append(step)
        if step.accepted:
            incumbent, current = order, trial
    return Decision(incumbent, tuple(steps), min(gains(current, original)))
