"""Aggregate window and polarity checks for the two locked four-ballot releases."""

from __future__ import annotations

import json
from itertools import product
from math import ceil, isclose, isfinite

from scripts.discovery import system_shift

# From 36313 (far-panel). Match any reported acquisition centre within
# max(15 ppm, 5 mDa). Neither grade includes this field for the other panel.
FAR_IN_WINDOW = {"all": 733, "natural": 156, "deleted": 323, "controls": 254}
HISTORICAL_GROUPS = {
    "mass": ("mass_lt300", "mass_300_550", "mass_ge550"),
    "polarity": ("polarity/negative", "polarity/positive", "polarity/negative+positive"),
}
PPM = ("within_10ppm", "abs_ppm_gt10")
ACCESS = (system_shift.MEMBERS, system_shift.MASKED)


def possible(n, mean, hits, heads):
    """Necessary bounds on (hit count, rank-one count) given an aggregate RR@25."""
    if not (0 <= mean <= 1 and isfinite(mean) and n > 0 and 0 <= heads <= hits):
        raise ValueError("invalid aggregate")
    rr = n * mean
    # Any non-head hit contributes between 1/25 and 1/2 inclusive.
    return {
        (h, b)
        for h in range(min(hits, n) + 1)
        for b in range(min(heads, h) + 1)
        if b + (h - b) / 25 - 1e-9 <= rr <= b + (h - b) / 2 + 1e-9
    }


def partition(cells, total):
    """Possible marginal hit ranges after enforcing the complete partition totals."""
    if sum(n for n, _ in cells.values()) != total["n"]:
        raise ValueError("partition count mismatch")
    hits, heads = total["hits"], total["head"]
    feasible = {}
    for state in product(*(possible(n, m, hits, heads) for n, m in cells.values())):
        if tuple(map(sum, zip(*state, strict=True))) != (hits, heads):
            continue
        for name, (h, _) in zip(cells, state, strict=True):
            feasible.setdefault(name, set()).add(h)
    if feasible.keys() != cells.keys():
        raise ValueError("no compatible partition")
    return {k: (min(h), max(h)) for k, h in feasible.items()}


def span(n, hits, selected):
    """No cross-table is assumed. All out-of-window owners might be hits."""
    if not (0 < selected <= n and 0 <= hits <= n):
        raise ValueError("invalid support")
    return max(0, hits - (n - selected)), min(hits, selected)


def compare(system, rank):
    historical = system["changes"][system_shift.CONTRAST]
    total = historical["exact"]
    n, hits = total["n"], total["hits"]
    joint = rank["scores"]["query"]["joint"]
    nf, hf = joint["all"]["n"], joint["all"]["hit"]
    if (n, hits, nf, hf) != (845, 27, 739, 84):
        raise ValueError("wrong comparison")
    paired = system["paired"]

    def table(names):
        return {k: (paired["counts"][k]["n"], paired["scores"][k]["assembly"]) for k in names}

    def report(cells, bounds):
        return {
            k: dict(n=size, mrr25=mean, hits=bounds[k], rates=tuple(x / size for x in bounds[k]))
            for k, (size, mean) in cells.items()
        }

    ppm = table(PPM)
    limits = partition(ppm, total)
    groups = {"ppm": report(ppm, limits)}
    for label, names in HISTORICAL_GROUPS.items():
        cells = table(names)
        margins = partition(cells, total)
        access_tables = {}
        by_name = {name: [] for name in names}
        for access in ACCESS:
            # A cell absent from the released tables has no owners on this axis.
            sub = table([k + "/" + access for k in names if k + "/" + access in paired["counts"]])
            splits = partition(sub, historical[access])
            access_tables.update(report(sub, splits))
            for k in names:
                by_name[k].append(splits.get(k + "/" + access, (0, 0)))
        for name, ranges in by_name.items():
            lo, hi = map(sum, zip(*ranges, strict=True))
            low, high = margins[name]
            margins[name] = (max(low, lo), min(high, hi))
            if margins[name][0] > margins[name][1]:
                raise ValueError("incompatible margins")
            parts = [v for k, v in access_tables.items() if k.startswith(name + "/")]
            if not isclose(
                sum(v["mrr25"] * v["n"] for v in parts), cells[name][0] * cells[name][1], abs_tol=1e-9
            ):
                raise ValueError("inconsistent reciprocal ranks")
        groups[label] = {**report(cells, margins), **access_tables}
    far = {}
    for k, s in FAR_IN_WINDOW.items():
        arm = joint[k]
        in_hits = span(arm["n"], arm["hit"], s)
        far[k] = dict(
            n=arm["n"], hits=arm["hit"], supported=s, in_hits=in_hits, rates=tuple(x / s for x in in_hits)
        )

    window = FAR_IN_WINDOW["all"]
    # Conditional arithmetic for a window-only explanation. Hold all other
    # nominations and paid decisions fixed, and credit each new owner once.
    required = ceil(n * hf / nf)
    potential = ppm[PPM[1]][0] - limits[PPM[1]][0]
    return dict(
        groups=groups,
        far=far,
        thresholds=dict(
            total_needed=required,
            additional=required - hits,
            proxy_upper=hits + potential,
            proxy_rate_upper=(hits + potential) / n,
            still_needed=required - hits - potential,
            excess_over_proxy=(n * hf / nf - hits) - potential,
            gap_fraction_upper=potential / (n * hf / nf - hits),
            equal_covered_rate_if_all_hits_covered=hits * window / hf,
            equal_covered_rate_ceiling=hits * window / far["all"]["in_hits"][0],
        ),
    )


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as usage:
        results = compare(*system_shift.load())
    print(json.dumps(results, allow_nan=False))
    print(json.dumps(dict(scope=usage.report(), process=process())))
