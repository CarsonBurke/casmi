"""Expected RR@25 for strict orders of distinct, already canonical metric keys.

Pass ordered mappings of unconditional answer probabilities for one query.
Direct stays fixed. Its missing mass includes all new keys and any answer
outside both lists (zero RR). If Direct is conditional on a hit, multiply
by hit probability first. Assembly scores and votes need separate calibration.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import lcm

from casmi.metric import MAX_RANK


@dataclass(frozen=True)
class Insertion:
    rank: int
    cost: float
    break_even: float
    outside: float
    delta: float


@dataclass(frozen=True)
class Plan:
    keys: tuple[str, ...]
    baseline: float
    delta: float


def _masses(values):
    # Preserve decimal ties even when the same mass is split across many ranks.
    masses = tuple(Fraction(str(value)) for value in values)
    if len(masses) > MAX_RANK or any(p < 0 for p in masses):
        raise ValueError("expected at most 25 nonnegative probabilities")
    return masses


def insertion_curve(direct: Mapping[str, float], p: float = 0) -> tuple[Insertion, ...]:
    """Each possible rank for one fresh key. Strict gain iff break_even < p <= outside.

    P(answer is new key | Direct misses) must exceed break_even / outside
    when outside is positive. A short list has a free append position.
    """
    q = _masses(direct.values())
    outside = 1 - sum(q)
    (offer,) = _masses([p])
    if offer > outside:
        raise ValueError("new mass exceeds probability outside Direct")

    rows = []
    cost = Fraction(0)
    for r in range(min(len(q) + 1, MAX_RANK), 0, -1):
        if r <= len(q):
            # Moving from 25 to 26 loses the entire reward.
            cost += q[r - 1] / (r if r == MAX_RANK else r * (r + 1))
        rows.append(Insertion(r, float(cost), float(r * cost), float(outside), float(offer / r - cost)))
    return tuple(reversed(rows))


def optimal_merge(direct: Mapping[str, float], menu: Mapping[str, float]) -> Plan:
    """Best Direct-prefix interleaving with any ordered subsequence of menu.

    Menu masses may also be simultaneous lower bounds. With fixed Direct
    and unrestricted residual outside both lists, setting every menu mass
    to its floor is feasible and minimizes every plan's RR simultaneously.
    Thus this same DP maximizes worst-case gain for that uncertainty set.
    Equal rewards prefer fewer insertions.
    """
    if direct.keys() & menu.keys():
        raise ValueError("menu must contain only new metric keys")
    keys = (*direct, *menu)
    n = len(direct)
    masses = _masses(direct.values()) + _masses(menu.values())
    if sum(masses) > 1:
        raise ValueError("total probability exceeds one")

    # Integer rewards keep comparisons exact without rational arithmetic per state.
    unit = lcm(*(p.denominator for p in masses)) * lcm(*range(1, MAX_RANK + 1))
    weights = tuple(int(p * unit) for p in masses)

    @cache
    def solve(i, j, rank):
        # Next Direct index, next menu index, next output slot. Skips consume no slot.
        if rank > MAX_RANK or (i == n and j == len(keys)):
            return 0, 0, ()

        def emit(index, tail):
            reward, count, order = tail
            return reward + weights[index] // rank, count - (index >= n), (keys[index], *order)

        choices = []
        if i < n:
            choices.append(emit(i, solve(i + 1, j, rank + 1)))
        if j < len(keys):
            choices.append(solve(i, j + 1, rank))
            choices.append(emit(j, solve(i, j + 1, rank + 1)))
        return max(choices, key=lambda choice: choice[:2])

    reward, _, order = solve(0, n, 1)
    solve.cache_clear()
    baseline = sum(weights[i] // (i + 1) for i in range(n))
    return Plan(order, baseline / unit, (reward - baseline) / unit)
