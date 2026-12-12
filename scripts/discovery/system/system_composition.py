"""Exact hit-rate composition bounds for the two published assembly populations.

Use only aggregate owner and top-25 hit counts. Standardized hit masses use
fractional weights. Source successes and target sizes are integers throughout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

# Multi-scan owners per source stratum, in the frozen far-panel record.
MULTI = {"natural": 40, "deleted": 167, "controls": 139}
NEW_MASKS = 502  # 37395, system-donors. An alternative to the instrument split.


@dataclass(frozen=True)
class Count:
    n: int
    hits: int

    def __post_init__(self):
        if type(self.n) is not int or type(self.hits) is not int or not 0 <= self.hits <= self.n:
            raise ValueError("invalid owner or hit count")

    @property
    def rate(self):
        return Fraction(self.hits, self.n)


def total(cells):
    return Count(sum(c.n for c in cells), sum(c.hits for c in cells))


def unrestricted(cell, low, high):
    """Minimum mass with a free rate in [0,1] plus arbitrary source-class mixing."""
    if not 0 <= low <= high <= 1:
        raise ValueError("invalid source interval")
    if cell.rate < low:
        return cell.n - cell.hits / low
    if cell.rate > high:
        return cell.n - (cell.n - cell.hits) / (1 - high)
    return Fraction(0)


def decompose(source, target, bounds):
    """Signed counterfactual minus source, then observed minus counterfactual."""
    lo, hi = bounds
    return {
        "reach": (lo, hi),
        "composition": (lo - source.rate, hi - source.rate),
        "residual": (target.rate - hi, target.rate - lo),
    }


@dataclass(frozen=True)
class ScanTotals:
    single: int
    multiple: int
    hits: int
    feasible: tuple[int, int]

    @classmethod
    def from_cells(cls, cells, multi):
        """Frechet bounds on source hits with a single scan, pooled after conditioning."""
        low = high = singles = many = 0
        for k, c in cells.items():
            m = multi[k]
            if type(m) is not int or not 0 <= m <= c.n:
                raise ValueError("invalid scan margins")
            singles += c.n - m
            many += m
            low += max(0, c.hits - m)
            high += min(c.hits, c.n - m)
        if not singles or not many:
            raise ValueError("missing source scan group")
        return cls(singles, many, total(cells.values()).hits, (low, high))

    def rates(self, single_hits):
        return Fraction(single_hits, self.single), Fraction(self.hits - single_hits, self.multiple)

    def standardize(self, single, n):
        """An affine objective on a contiguous integer interval has endpoint extrema."""
        if not 0 <= single <= n or not n:
            raise ValueError("invalid target scan margins")
        endpoints = []
        for h in self.feasible:
            a, b = self.rates(h)
            endpoints.append(((a * single + b * (n - single)) / n, h))
        return sorted(endpoints)


def reverse(source, later):
    """Standardize later rates to earlier weights and minimize the largest cell drop."""
    n = source.single + source.multiple
    size = later.single + later.multiple
    envelope = later.standardize(source.single, n)
    # At fixed later rates the single-scan decline increases with h while
    # the multi-scan decline decreases. Only the crossing's neighbors matter.
    lo, hi = source.feasible
    best = None
    for z in range(later.feasible[0], later.feasible[1] + 1):
        a, b = later.rates(z)
        crossing = (source.single * source.hits + source.single * source.multiple * (a - b)) / n
        for guess in (floor(crossing), ceil(crossing)):
            h = max(lo, min(hi, guess))
            x, y = source.rates(h)
            candidate = (max(x - a, y - b), h, z)
            if best is None or candidate < best:
                best = candidate
    low, high = [rate for rate, _ in envelope]
    original, target = Fraction(source.hits, n), Fraction(later.hits, size)
    return dict(
        earlier_mix_later_rates=(low, high),
        composition=(target - high, target - low),
        residual=(low - original, high - original),
        smallest_maximum_decline=best[0],
        witness_single_hits=best[1:],
    )


def overlap_interval(cell, single, new, rates, *, new_hits=None, single_hits=None):
    """Feasible count of single acquisitions outside the new instrument.

    The new instrument has free rates. For x singletons on old instruments,
    their standardized hits a and the old multiple-scan hits b are known.
    The total singleton hits must fit both residual new-instrument cells.
    Every constraint is affine in x. Intersect the integer intervals exactly.
    """
    if not 0 <= single <= cell.n or not 0 <= new <= cell.n or not all(0 <= r <= 1 for r in rates):
        raise ValueError("invalid target margins or rates")
    n, hits, old = cell.n, cell.hits, cell.n - new
    lo, hi = max(0, single - new), min(single, old)
    t0, t1 = new_hits if new_hits is not None else (0, min(new, hits))
    s0, s1 = single_hits if single_hits is not None else (0, min(single, hits))

    def slack(x):
        a, b = rates[0] * x, rates[1] * (old - x)
        extra = hits - a - b
        lower = (s0, a, hits - b - (n - single - old + x))
        upper = (s1, a + single - x, hits - b)
        return (extra - t0, t1 - extra, *(top - bottom for bottom in lower for top in upper))

    for start, next_value in zip(slack(0), slack(1), strict=True):
        slope = next_value - start
        if slope > 0:
            lo = max(lo, ceil(Fraction(-start, slope)))
        elif slope < 0:
            hi = min(hi, floor(Fraction(-start, slope)))
        elif start < 0:
            return None
    return (lo, hi) if lo <= hi else None


def compatible(source, members, single, new, **constraints):
    """Enumerate possible aggregate source hit totals, never owners or assignments."""
    possible = {}
    for h in range(source.feasible[0], source.feasible[1] + 1):
        span = overlap_interval(members, single, new, source.rates(h), **constraints)
        if span is not None:
            possible[h] = span
    if not possible:
        return None
    return {
        "by_source_single_hits": possible,
        "target_old_single": (min(lo for lo, _ in possible.values()), max(hi for _, hi in possible.values())),
    }


def analyze(system, rank):
    q = rank["scores"]["query"]["joint"]
    t = system["changes"]["assembly - direct"]
    counts = system["paired"]["counts"]
    src = {k: Count(q[k]["n"], q[k]["hit"]) for k in MULTI}
    dst = {
        k: Count(t[k]["n"], t[k]["hits"])
        for k in ("v13_C1C2", "library/enveda-np-examples/c3", "library/enveda-180/c3")
    }
    source, target = total(src.values()), total(dst.values())
    members = dst["v13_C1C2"]
    masked = Count(t["c3"]["n"], t["c3"]["hits"])
    if (
        source != Count(q["all"]["n"], q["all"]["hit"])
        or target != Count(t["exact"]["n"], t["exact"]["hits"])
        or target != total((members, masked))
        or [c.n for c in src.values()] != [159, 324, 256]
        or target.n != 845
    ):
        raise ValueError("unmatched populations")
    single = counts["scans/single"]["n"]
    member_single = counts["scans/single/v13_C1C2"]["n"]
    tims = counts["instrument/timstof"]["n"]
    member_tims = counts["instrument/timstof/v13_C1C2"]["n"]
    if (
        single + counts["scans/multiple"]["n"] != target.n
        or single != member_single + counts["scans/single/c3"]["n"]
        or counts["instrument/timstof/c3"]["n"] != masked.n
        or tims != masked.n + member_tims
        or (single, tims) != (225, 496)
    ):
        raise ValueError("incompatible acquisition margins")

    low, high = min(c.rate for c in src.values()), max(c.rate for c in src.values())

    def with_free(n, fixed=None):
        fixed = fixed or Count(0, 0)
        # If using the known masked result, count those owners inside the free group.
        return decompose(
            source,
            target,
            (
                ((target.n - n) * low + fixed.hits) / target.n,
                ((target.n - n) * high + fixed.hits + n - fixed.n) / target.n,
            ),
        )

    scan = ScanTotals.from_cells(src, MULTI)
    endpoints = scan.standardize(single, target.n)
    return dict(
        source=source.rate,
        target=target.rate,
        target_minus_source=target.rate - source.rate,
        source_rates={k: c.rate for k, c in src.items()},
        target_rates={k: c.rate for k, c in dst.items()},
        arbitrary_source_mix=with_free(0),
        minimum_unrestricted=unrestricted(target, low, high) / target.n,
        minimum_unrestricted_by_cell={k: unrestricted(c, low, high) for k, c in dst.items()},
        minimum_unrestricted_stratified=sum(unrestricted(c, low, high) for c in dst.values()) / target.n,
        free_instrument=with_free(tims),
        free_new_deployments=with_free(NEW_MASKS),
        free_instrument_masked_fixed=with_free(tims, masked),
        scan=decompose(source, target, tuple(r for r, _ in endpoints)),
        reverse=reverse(scan, ScanTotals(single, target.n - single, target.hits, (0, target.hits))),
        # Member and masked singleton hit ranges [3,7] and [4,9] in 37517.
        reverse_37517=reverse(scan, ScanTotals(single, target.n - single, target.hits, (7, 16))),
        source_single_hits_at_scan_endpoints=[h for _, h in endpoints],
        member_single=member_single,
        member_tims=member_tims,
        old_single_before_hits=(
            max(0, member_single - member_tims),
            min(member_single, members.n - member_tims),
        ),
        joint=compatible(scan, members, member_single, member_tims),
        # 37517 published marginal count bounds only. They are necessary conditions.
        joint_37517=compatible(
            scan, members, member_single, member_tims, new_hits=(8, 11), single_hits=(3, 7)
        ),
    )


def main():
    from casmi.usage import Scope, process
    from scripts.discovery import system_shift

    with Scope() as scope:
        result = analyze(*system_shift.load())
    print(json.dumps(result, default=float, allow_nan=False, indent=2))
    print(process(), scope.report())


if __name__ == "__main__":
    main()
