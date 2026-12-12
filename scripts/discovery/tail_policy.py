"""Price exposure of already scored Direct tail keys under a shared hard cap.

The upstream caller authenticates a receipt covering acquisition, full pre-cut
support, score provenance, calibration weights and training exclusions. Bind that
receipt's SHA-256 to this decision's exact forecast, prices and caps at issuance.
Recomputing the expected digest at decision time defeats the integrity check.

One price buys eligibility for the whole primary tail. No evidence changes.
This controls ranking support only and cannot price discovery of unknown keys.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from casmi.metric import MAX_RANK, TIE_RTOL
from scripts.discovery import decision_calibration as dc
from scripts.discovery import direct_issue as direct
from scripts.v35 import route_value as rv

TICKS = 1 << 40


@dataclass(frozen=True, slots=True)
class Plan:
    """Owner-aligned decisions in ascending owner order. Errors are mean RR units."""

    owners: tuple[str, ...]
    budget: int
    selection: rv.Selection
    emitted: tuple[tuple[str, ...], ...]
    value_error: Fraction
    conversion_regret: Fraction


def _unit(logp):
    with np.errstate(under="ignore"):
        return (logp <= 0).all() and abs(math.fsum(np.exp(logp)) - 1) <= 1e-12


def _snapshot(f):
    if (
        type(f) is not dc.Forecast
        or type(f.keys) is not tuple
        or type(f.widths) is not tuple
        or len(f.widths) != 3
        or any(type(w) is not int or w < 0 for w in f.widths)
        or sum(f.widths) != len(f.keys)
        or f.widths[dc.WRITER] > direct.WRITER_DEPTH
        or (f.widths[dc.PRUNED] and f.widths[dc.SEARCH] < direct.DEPTH)
        or any(type(a) is not np.ndarray or a.dtype != np.float64 for a in (f.log_event, f.log_given))
        or f.log_event.shape != (4,)
        or f.log_given.shape != (len(f.keys),)
    ):
        raise ValueError("Invalid Direct forecast or widths")
    keys = tuple(str(direct._key(k)) for k in f.keys)
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated canonical key")
    events, given = f.log_event.copy(), f.log_given.copy()
    possible = np.array((*f.widths, 1), dtype=bool)
    if (
        not np.isfinite(events[possible]).all()
        or not np.isneginf(events[~possible]).all()
        or not _unit(events)
        or not np.isfinite(given).all()
    ):
        raise ValueError("Invalid event support or mass")
    start = 0
    for width in f.widths:
        if width and not _unit(given[start : start + width]):
            raise ValueError("Invalid conditional mass")
        start += width
    return dc.Forecast(keys, f.widths, events, given)


def _bind(forecasts, costs, budgets, source_sha256):
    if (
        type(source_sha256) is not str
        or not re.fullmatch("[0-9a-f]{64}", source_sha256)
        or not isinstance(forecasts, Mapping)
        or not forecasts
        or any(type(k) is not str or not k.strip() for k in forecasts)
        or not isinstance(costs, Mapping)
        or costs.keys() != forecasts.keys()
        or type(budgets) is not tuple
        or not budgets
        or any(type(b) is not int or b < 0 for b in budgets)
    ):
        raise ValueError("Expected source digest, complete owner prices and integer budgets")
    owners = tuple(sorted(forecasts))
    header = ("direct-tail-v1", source_sha256, MAX_RANK, TIE_RTOL, TICKS, budgets, len(owners))
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())
    rows = []
    for owner in owners:
        f, price = _snapshot(forecasts[owner]), costs[owner]
        if type(price) is not int or price < 0 or (not f.widths[dc.PRUNED] and price):
            raise ValueError("Expected nonnegative integer cost, zero for no tail")
        # The header and key array determine the lengths of both binary vectors.
        digest.update(json.dumps((owner, price, f.keys, f.widths), separators=(",", ":")).encode())
        digest.update(f.log_event.astype("<f8", copy=False).tobytes())
        digest.update(f.log_given.astype("<f8", copy=False).tobytes())
        rows.append((f, price))
    return digest.hexdigest(), owners, rows


def fingerprint(
    forecasts: Mapping[str, dc.Forecast],
    costs: Mapping[str, int],
    budgets: tuple[int, ...],
    *,
    source_sha256: str,
) -> str:
    """Commit this forecast and resource decision alongside its upstream receipt."""
    return _bind(forecasts, costs, budgets, source_sha256)[0]


def _apportion(probabilities):
    """Normalize once. Round joint probabilities by largest exact remainder.

    All binary64 denominators divide their maximum. Only temporary integers
    need to accommodate subnormals. Equal remainders follow committed key order.
    Bound TV to the normalized law and absolute normalization correction,
    rounding both bounds *up* to whole ticks.
    """
    ratios = [float(p).as_integer_ratio() for p in probabilities]
    denominator = max(d for _, d in ratios)
    numerators = [n * (denominator // d) for n, d in ratios]
    total = sum(numerators)
    scaled = [n * TICKS for n in numerators]
    counts = [n // total for n in scaled]
    shortfall = TICKS - sum(counts)
    if shortfall:
        for i in sorted(range(len(counts)), key=lambda i: scaled[i] % total, reverse=True)[:shortfall]:
            counts[i] += 1
    l1 = sum(abs(c * total - n) for c, n in zip(counts, scaled, strict=True))
    tv = -(-l1 // (2 * total))
    normalization = -(-(abs(total - denominator) * TICKS) // denominator)
    return counts, tv, normalization


def _query(f, price):
    with np.errstate(over="ignore", under="ignore"):
        scores = f.log_key
        p = np.exp(np.r_[scores, f.log_event[dc.ABSENT]])
    if not np.isfinite(scores).all() or abs(math.fsum(p) - 1) > 1e-12:
        raise ValueError("Invalid joint forecast")
    counts, tv, normalization = _apportion(p)
    kept = sum(f.widths[:2])
    candidates = tuple(
        rv.Candidate(k, float(scores[i]), Fraction(counts[i], TICKS)) for i, k in enumerate(f.keys)
    )
    before = rv.Slate(candidates[:kept], Fraction(sum(counts[kept:]), TICKS))
    actions = ()
    if f.widths[dc.PRUNED]:
        after = rv.Slate(candidates, Fraction(counts[-1], TICKS))
        actions = (rv.Action(price, (rv.Event(1, after),)),)
    return rv.Query(before, actions), tv + normalization, 2 * tv + normalization


def allocate(
    forecasts: Mapping[str, dc.Forecast],
    costs: Mapping[str, int],
    budgets: tuple[int, ...],
    *,
    source_sha256: str,
    expected_sha256: str,
) -> tuple[Plan, ...]:
    """One optimum per requested cap using repository expected ties on log scores.

    Costs are fixed additive integers, including an explicit zero when there
    is no tail. Unchanged slates always remain available for free. No realized
    answers, rescored keys or post-action changes are inputs.

    Error bounds compare to the binary64 exponential probabilities. For any
    fixed action the RR lies in [0,1], so rounding costs at most total variation.
    Comparing two actions doubles that term, plus one normalization error
    since their RR difference has magnitude at most one. The optimum under
    the rounded probabilities has zero regret there. Only owners with an
    affordable second action can contribute to regret. These guarantees do
    not address forecast error or literal tie breaking in the issued lists.
    """
    digest, owners, rows = _bind(forecasts, costs, budgets, source_sha256)
    if type(expected_sha256) is not str or digest != expected_sha256:
        raise ValueError("Different tail decision digest")
    queries, errors, regrets = zip(*(_query(f, cost) for f, cost in rows), strict=True)
    scale = TICKS * len(rows)
    value_error = Fraction(sum(errors), scale)
    results = []
    for budget, selection in zip(budgets, rv.allocate(queries, budgets), strict=True):
        regret = sum(
            bound
            for q, bound in zip(queries, regrets, strict=True)
            if q.actions and q.actions[0].cost <= budget
        )
        emitted = tuple(
            f.rank(wide=bool(j), limit=MAX_RANK) for (f, _), j in zip(rows, selection.actions, strict=True)
        )
        results.append(Plan(owners, budget, selection, emitted, value_error, Fraction(regret, scale)))
    return tuple(results)
