"""Metered direction disclosures for prospective paired family draws.

casmi.eval.cumulative estimates simultaneous uncertainty for a fixed development
menu. Retrospective reuse of a fixed panel is invalid here, even if repartitioned.
Use one trusted, serial, in-memory monitor for the whole search. Never restart or
fork its budget. Only return the verdict to the proposer. This limits feedback
but offers no formal privacy guarantee.

Before drawing, freeze the sampling law, family closure, scoring and comparison
budget. Pass the full set of previously exposed family IDs as exposed. Freeze
the trial/control receipt before sampling, then register ordered batches before
scoring. Never select or reorder batches using outcomes or family attributes.
Supply one trial minus control delta per family (e.g. mean paired expected RR@25
including misses). The target is the equal-family mean under that draw law.
Require independent fresh families with common conditional mean given all earlier
feedback. A new receipt may depend on past verdicts. Within a receipt neither arm
may adapt. Check fit, selection and disclosure ancestry upstream (holdout_budget).
Canonical IDs detect repeats only, they cannot prove independence or provenance.

For X in [-1,1], m in (-1,1) and each stake b in (0,1), the product of
1 + b*(X-m)/(1+m) starts at one and is a nonnegative supermartingale
under mean <= m.
Mixing stakes preserves this. Inverting the tests gives a confidence sequence.
We need only its test at m=0 and the reflected test on -X. By Ville's inequality
and a union bound over both directions and all slots, probability of any false
direction at any stopping time is at most alpha. Zero changes cost no wealth.
"""

import math
from collections import deque
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Literal

_STAKES = (0.9, 0.5, 0.25, 0.125, 0.0625, 0.03125)


def _ids(values: Iterable[str]) -> set[str]:
    if isinstance(values, str):
        raise ValueError("expected a collection of family IDs")
    unique = set()
    for key in values:
        if not isinstance(key, str) or not key or key.strip() != key or key in unique:
            raise ValueError("invalid or repeated family ID")
        unique.add(key)
    return unique


class FamilyMonitor:
    def __init__(self, *, comparisons: int, exposed: Iterable[str], alpha: float = 0.05):
        if type(comparisons) is not int or comparisons < 1:
            raise ValueError("invalid comparison budget")
        if not isinstance(alpha, Real) or not 0 < alpha < 1:
            raise ValueError("invalid alpha")
        self._remaining = comparisons
        self._boundary = math.log(2 * comparisons) - math.log(alpha)
        self._used = _ids(exposed)
        self._receipts: set[str] = set()
        self._active: str | None = None

    def register(self, receipt: str, batches: Iterable[Iterable[str]]) -> None:
        """Spend a slot and reserve every declared family, even on early stop.

        Registering the next comparison abandons the previous one permanently.
        """
        if not self._remaining:
            raise ValueError("comparison budget exhausted")
        if not isinstance(receipt, str) or not receipt or receipt.strip() != receipt:
            raise ValueError("invalid receipt")
        if receipt in self._receipts:
            raise ValueError("repeated receipt")
        reserved = set()
        plan = deque()
        for batch in batches:
            ids = _ids(batch)
            if len(ids) < 2 or not ids.isdisjoint(self._used) or not ids.isdisjoint(reserved):
                raise ValueError("each batch requires at least two fresh disjoint families")
            reserved.update(ids)
            plan.append(ids)
        if not plan:
            raise ValueError("empty plan")
        self._remaining -= 1
        self._used.update(reserved)
        self._receipts.add(receipt)
        self._active = receipt
        self._plan = plan
        self._logs = [[0.0] * len(_STAKES) for _ in range(2)]

    def disclose(self, receipt: str, deltas: Mapping[str, float]) -> Literal["gain", "loss", "abstain"]:
        """Consume the next whole batch. Invalid grades close the comparison."""
        if self._active is None or receipt != self._active:
            raise ValueError("inactive comparison")
        self._active = None
        ids = self._plan.popleft()
        if not isinstance(deltas, Mapping) or deltas.keys() != ids:
            raise ValueError("batch does not match registered families")
        values = tuple(deltas.values())
        if any(isinstance(x, bool) or not isinstance(x, Real) or not -1 <= x <= 1 for x in values):
            raise ValueError("expected finite family changes in [-1, 1]")

        for sign, logs in zip((1, -1), self._logs, strict=True):
            for i, stake in enumerate(_STAKES):
                logs[i] += math.fsum(math.log1p(sign * stake * x) for x in values)
            # Log of the uniform mixture, stable even after many losses.
            peak = max(logs)
            log_wealth = peak + math.log(math.fsum(math.exp(v - peak) for v in logs) / len(logs))
            if log_wealth >= self._boundary:
                return "gain" if sign == 1 else "loss"

        if self._plan:
            self._active = receipt
        return "abstain"
