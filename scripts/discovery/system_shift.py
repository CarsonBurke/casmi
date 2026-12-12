"""Compare only the published 37485 and 37178 aggregate readouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SYSTEM_POLICY = "dee0fa4d0497753febba4977177fad46e74d021b06cc0f2c07aee16ab0423ef9"
SYSTEM_SHA = "a735770f14e9cef327608cc9a678dc3a77e29fc15755be71862bbaa020d7d9ad"
RANK_SHA = "e424b96e29a7ffa49352c0405d33647933fd0058a87c1f888c4fa928c84fec5d"
SYSTEM = Path("data/tmp/discovery_system_grade_20261211") / f"grade_{SYSTEM_POLICY}.json"
RANK = Path("data/tmp/discovery_assembly_rank_20261211/grade.json")
MEMBERS = "v13_C1C2"
MASKED = "c3"
CONTRAST = "assembly - direct"


def _snapshot(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed aggregate {path.name}")
    return raw


def load() -> tuple[dict, dict]:
    """Return the authenticated historical and source-excluded JSON summaries, in that order."""
    system = _snapshot(SYSTEM, SYSTEM_SHA)
    rank = _snapshot(RANK, RANK_SHA)
    return json.loads(system), json.loads(rank)


def _states(n, credit, charged, heads, others, known=None):
    """Conservative integer constraints. Every non-head hit contributes between 1/25 and 1/2."""
    eps = 1e-9
    if not (n >= 0 and -eps <= charged <= credit + eps and credit <= n + eps):
        raise ValueError("impossible charged or compact reciprocal-rank credit")
    return {
        (first, rest)
        for first in range(min(heads, n) + 1)
        for rest in range(min(others, n - first) + 1)
        if first + rest / 25 <= credit + eps
        and credit <= first + rest / 2 + eps
        and (first + rest) / 25 <= charged + eps
        and (known is None or (known["head"] == first and known["hits"] == first + rest))
    }


def _compatible(options, heads, others):
    """Marginal bounds respecting the sums of heads and later hits over a partition."""

    def totals(sequence):
        values = {(0, 0)}
        for possible in sequence:
            values = {
                (x + a, y + b) for x, y in values for a, b in possible if x + a <= heads and y + b <= others
            }
        return values

    if (heads, others) not in totals(options.values()):
        raise ValueError("infeasible aggregate partition")
    bounds = {}
    for key, possible in options.items():
        rest = totals(v for k, v in options.items() if k != key)
        counts = [x + y for x, y in possible if (heads - x, others - y) in rest]
        bounds[key] = (min(counts), max(counts))
    return bounds


def hit_bounds(system: dict, axis: str, stratum: str = MEMBERS) -> dict[str, tuple[int, int]]:
    """Conservative hit@25 count ranges on one published historical partition."""
    if axis not in ("scans", "instrument", "library", "polarity") or stratum not in (MEMBERS, MASKED):
        raise ValueError("unknown partition")
    detail = system["changes"][CONTRAST]
    parent = detail[stratum]
    heads = parent["head"]
    others = parent["hits"] - heads
    counts = system["paired"]["counts"]
    scores = system["paired"]["scores"]
    keys = [k for k in counts if k.startswith(axis + "/") and k.count("/") == 1]
    options = {}
    n = 0
    sums = [0.0, 0.0]
    for key in keys:
        child = key + "/" + stratum
        if child not in counts:
            options[key] = {(0, 0)}
            continue
        m = counts[child]["n"]
        n += m
        credit = m * scores[child]["assembly"]
        charged = m * scores[child]["assembly_charged"]
        sums[0] += credit
        sums[1] += charged
        options[key] = _states(m, credit, charged, heads, others, detail.get(child))
    if n != parent["n"] or any(
        abs(s - n * scores[stratum][arm]) > 1e-9
        for s, arm in zip(sums, ("assembly", "assembly_charged"), strict=True)
    ):
        raise ValueError("margins do not partition population")
    return _compatible(options, heads, others)


def historical(system):
    """Summarize each axis separately. Do not assume a joint distribution of the axes."""
    counts = system["paired"]["counts"]
    scores = system["paired"]["scores"]
    out = {}
    for axis in ("library", "instrument", "scans", "polarity"):
        a, b = (hit_bounds(system, axis, k) for k in (MEMBERS, MASKED))
        for key in a:
            for role, bounds in (
                ("", tuple(x + y for x, y in zip(a[key], b[key], strict=True))),
                ("/" + MEMBERS, a[key]),
                ("/" + MASKED, b[key]),
            ):
                label = key + role
                if label not in counts:
                    continue
                n = counts[label]["n"]
                out[label] = dict(
                    n=n,
                    hit_bounds=bounds,
                    hit_rate_bounds=[v / n for v in bounds],
                    assembly_rr=scores[label]["assembly"],
                    charged_rr=scores[label]["assembly_charged"],
                    direct_rr=scores[label]["direct"],
                )
    return out
