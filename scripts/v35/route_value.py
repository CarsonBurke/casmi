"""Choose predicted search actions before expansion under a hard integer cost limit.

Forecasts name anonymous, unique metric keys. A new key's name is a local
placeholder in one hypothesized outcome. The policy never consumes the realized
outcome, answer indices or graded ranks. Calibration and provenance of supplied
beliefs must be established separately on comparable searches.

Masses are rational or decimal probabilities. Float literals use their shortest
decimal representation. Exact normalization and marginal consistency are required.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from casmi.metric import MAX_RANK, TIE_RTOL

type Mass = Fraction | int | float
ZERO = Fraction(0)
H = tuple(accumulate((Fraction(1, i) for i in range(1, MAX_RANK + 1)), initial=ZERO))


@dataclass(frozen=True, slots=True)
class Candidate:
    key: str
    score: float | None  # None only for an old key deliberately dropped after the search.
    probability: Mass


@dataclass(frozen=True, slots=True)
class Slate:
    candidates: tuple[Candidate, ...]
    missing: Mass  # The answer is absent from the named union. A dropped key keeps its own mass.


@dataclass(frozen=True, slots=True)
class Event:
    probability: Mass
    after: Slate  # Answer probabilities conditional on this forecasted search outcome.


@dataclass(frozen=True, slots=True)
class Action:
    cost: int
    events: tuple[Event, ...]


@dataclass(frozen=True, slots=True)
class Query:
    visible: Slate
    actions: tuple[Action, ...]


@dataclass(frozen=True, slots=True)
class Value:
    cost: int
    recovered_mass: Fraction
    residual_mass: Fraction
    recovered_rr: Fraction
    promotion: Fraction
    displacement: Fraction

    @property
    def delta(self):
        return self.recovered_rr + self.promotion - self.displacement


@dataclass(frozen=True, slots=True)
class Selection:
    actions: tuple[int, ...]  # 0 keeps the visible list, j > 0 selects actions[j-1].
    spend: int
    expected_rr: Fraction
    gain: Fraction  # Change in the all-query mean, including every missed answer.


def _mass(value):
    if type(value) not in (int, float, Fraction) or not 0 <= value <= 1:
        raise ValueError("expected probability in [0,1]")
    return (
        Fraction(str(value)) if type(value) is float else (Fraction(value) if type(value) is int else value)
    )


def _cost(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer compute units")
    return value


def _credit(scores):
    """Uniform tie credit per possible answer, matching casmi.metric.place.

    The tolerance depends on the answer's score. Near ties need not be transitive.
    Bisect on the actual difference, avoiding rounding of a shifted threshold.
    """
    ordered = sorted(s for s in scores.values() if s is not None)
    result = {}
    for key, s in scores.items():
        if s is None:
            result[key] = ZERO
            continue
        tol = TIE_RTOL * max(1.0, abs(s))
        lo = bisect_left(ordered, -tol, key=lambda x, s=s: x - s)
        hi = bisect_right(ordered, tol, key=lambda x, s=s: x - s)
        above = len(ordered) - hi
        result[key] = (H[min(MAX_RANK, above + hi - lo)] - H[min(MAX_RANK, above)]) / (hi - lo)
    return result


def _slate(slate, known=frozenset()):
    if type(slate) is not Slate or type(slate.candidates) is not tuple:
        raise ValueError("expected only a forecast slate")
    scores, p = {}, {}
    for c in slate.candidates:
        if type(c) is not Candidate or type(c.key) is not str or not c.key.strip() or c.key in p:
            raise ValueError("expected one forecast per distinct key")
        if c.score is None and c.key in known:
            scores[c.key] = None
        elif type(c.score) in (int, float) and math.isfinite(c.score):
            scores[c.key] = float(c.score)
        else:
            raise ValueError("invalid candidate score")
        p[c.key] = _mass(c.probability)
    missing = _mass(slate.missing)
    if sum(p.values(), missing) != 1 or not p.keys() >= known:
        raise ValueError("incomplete slate or invalid total mass")
    return p, missing, _credit(scores)


def values(query: Query) -> tuple[Fraction, tuple[Value, ...]]:
    """Return baseline RR and action values, including the zero-cost no-op at index zero."""
    if type(query) is not Query or type(query.actions) is not tuple:
        raise ValueError("expected prediction-only query")
    prior, missing, seen = _slate(query.visible)
    baseline = sum((p * seen[k] for k, p in prior.items()), ZERO)
    options = [Value(0, ZERO, missing, ZERO, ZERO, ZERO)]
    for a in query.actions:
        if type(a) is not Action or type(a.events) is not tuple or not a.events:
            raise ValueError("expected action with a distribution of possible outcomes")
        cost = _cost(a.cost)
        marginal = dict.fromkeys(prior, ZERO)
        chance = recovered = residual = new_rr = promotion = displacement = ZERO
        for event in a.events:
            if type(event) is not Event or not (weight := _mass(event.probability)):
                raise ValueError("expected a positive-probability forecast")
            chance += weight
            post, escape, credit = _slate(event.after, prior.keys())
            residual += weight * escape
            for key, probability in post.items():
                joint = weight * probability
                if key not in prior:
                    recovered += joint
                    new_rr += joint * credit[key]
                else:
                    marginal[key] += joint
                    change = joint * (credit[key] - seen[key])
                    if change > 0:
                        promotion += change
                    else:
                        displacement -= change
        if chance != 1 or marginal != prior or recovered + residual != missing:
            raise ValueError("forecast alters a prior marginal or is not normalized")
        options.append(Value(cost, recovered, residual, new_rr, promotion, displacement))
    return baseline, tuple(options)


def _optimize(menus, budgets):
    """Exact multiple-choice knapsack. Keep only nondominated cost/reward states.

    Use a common integer unit for reward. Packed action indices allow recovery
    without a dense question × budget table. Never combine two actions for one
    question. Equal reward favors lower spend, then lower actions from the end.
    """
    # Avoid constructing a high-cost frontier when the independently best
    # options already fit. The second component breaks spend ties at source.
    free = tuple(max(range(len(m)), key=lambda j, m=m: (m[j].delta, -m[j].cost)) for m in menus)
    free_cost = sum(m[j].cost for m, j in zip(menus, free, strict=True))
    free_gain = sum(m[j].delta for m, j in zip(menus, free, strict=True))
    limit = max((b for b in budgets if b < free_cost), default=-1)
    if limit < 0:
        for _ in budgets:
            yield free, free_cost, free_gain
        return
    bits = max(1, (max(map(len, menus)) - 1).bit_length())
    unit = math.lcm(*(v.delta.denominator for menu in menus for v in menu if v.cost <= limit and v.delta > 0))
    states = {0: (0, 0)}
    for i, menu in enumerate(menus):
        if not any(v.cost <= limit and v.delta > 0 for v in menu[1:]):
            continue
        updated = states.copy()
        for j, v in enumerate(menu[1:], 1):
            if v.cost > limit or v.delta <= 0:
                continue
            gain = int(v.delta * unit)
            code = j << (bits * i)
            for spend, (reward, path) in states.items():
                cost = spend + v.cost
                if cost > limit:
                    break
                candidate = reward + gain
                if cost not in updated or candidate > updated[cost][0]:
                    updated[cost] = candidate, path | code
        states = {}
        best = -1
        for cost in sorted(updated):
            if updated[cost][0] > best:
                states[cost] = updated[cost]
                best = updated[cost][0]
    costs = tuple(states)
    for budget in budgets:
        if budget >= free_cost:
            yield free, free_cost, free_gain
            continue
        spend = costs[bisect_right(costs, budget) - 1]
        reward, path = states[spend]
        indices = tuple((path >> (bits * i)) & ((1 << bits) - 1) for i in range(len(menus)))
        yield indices, spend, Fraction(reward, unit)


def allocate(queries: tuple[Query, ...], budgets: tuple[int, ...]) -> tuple[Selection, ...]:
    """Return one optimal hard-budget selection per requested cap, in caller order.

    One question contributes one unit of evaluation weight. Actions in a menu
    are exclusive. Costs must be fixed, additive and known before expansion.
    An action must not change another question's expected ranking.
    """
    if type(queries) is not tuple or not queries or type(budgets) is not tuple or not budgets:
        raise ValueError("expected nonempty tuples of queries and budgets")
    caps = tuple(map(_cost, budgets))
    before, menus = zip(*(values(q) for q in queries), strict=True)
    base = sum(before)
    return tuple(
        Selection(ids, spent, (base + gain) / len(queries), gain / len(queries))
        for ids, spent, gain in _optimize(menus, caps)
    )


def _example(i, size):
    """Two invented outcomes with different quality and conditional answer probabilities."""
    missing = Fraction(1 + i % 9, 10)
    success = Fraction(1 + (i // 9) % 9, 10)
    known = 1 - missing

    def original(first):
        p = (first, known - first) + (ZERO,) * (size - 2)
        return tuple(Candidate(f"v{j}", 2 - j, mass) for j, mass in enumerate(p))

    leader = known * Fraction(3, 4)
    visible = Slate(original(leader), missing)

    def possible(chance, shift, recovered, score):
        new = tuple(
            Candidate(f"n{j}", score if j == 0 else -j, recovered if j == 0 else ZERO) for j in range(size)
        )
        after = Slate(original(leader + shift) + new, missing - recovered)
        return Event(chance, after)

    good = possible(success, -(1 - success) * known / 8, missing * 4 / 5, 3)
    bad = possible(1 - success, success * known / 8, missing / 10, 1 + i % 3)
    return Query(visible, (Action(size, (good, bad)),))


def demonstration():
    """Synthetic size and cost comparison. No asset access or labels."""
    widths = [2] * 1200 + [4] * 1000 + [6] * 672 + [7] * 126
    queries = tuple(_example(i, widths[241 * i % len(widths)]) for i in range(len(widths)))
    limit = 2828
    before, menus = zip(*(values(q) for q in queries), strict=True)
    count = len(queries)
    base = sum(before) / count
    _, spend, gain = next(_optimize(menus, (limit,)))
    remaining = limit
    risk_gain = ZERO
    for i in sorted(range(count), key=lambda i: -queries[i].visible.missing):
        action = menus[i][1]
        if action.cost <= remaining:
            remaining -= action.cost
            risk_gain += action.delta
    return dict(
        synthetic=True,
        n=count,
        slots=sum(m[1].cost for m in menus),
        budget=limit,
        baseline=float(base),
        expected_rr=float(base + gain / count),
        risk_rr=float(base + risk_gain / count),
        advantage=float((gain - risk_gain) / count),
        spend=spend,
        risk_spend=limit - remaining,
    )


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope(interval=0.1) as scope:
        report = demonstration()
    print(json.dumps(dict(**report, scope=scope.report(), process=usage.process())))
