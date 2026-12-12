from __future__ import annotations

import math
from fractions import Fraction

MEMBER, MASKED = "v13_C1C2", "c3"
BOUNDARIES = ("issued_25", "retained", "union")


def _value(x, low=-1):
    if type(x) not in (int, float) or not low <= x <= 1:
        raise ValueError(f"expected a finite number between {low} and 1")
    return Fraction(str(x))


def _reach(row):
    fields = (
        "n",
        "baseline_misses",
        "outside_retained",
        "outside_union",
        "new_hits",
        "new_from_retained",
        "new_pruned",
        "new_unproposed",
    )
    counts = [row[k] for k in fields]
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("expected nonnegative integer counts")
    n, old, retained, union, hits, promoted, pruned, novel = counts
    if not n:
        raise ValueError("empty class has no mean RR or reach rate")
    if not (
        n >= old >= retained >= union
        and hits == promoted + pruned + novel
        and promoted <= old - retained
        and pruned <= retained - union
        and novel <= union
    ):
        raise ValueError("inconsistent nested misses and recoveries")
    result = {"n": n, "delta": float(_value(row["delta"]))}
    for name, misses, count in zip(
        BOUNDARIES, (old, retained, union), (hits, pruned + novel, novel), strict=True
    ):
        result[name] = {
            "baseline_misses": misses,
            "new_hits": count,
            "recovery_fraction": count / misses if misses else None,
            "rank1_ceiling": count / n,
        }
    return result


def _positive(masked, member):
    if min(masked, member) > 0:
        return "all"
    if max(masked, member) <= 0:
        return None
    return {"above" if member > 0 else "below": float(masked / (masked - member))}


def _regions(masked, member):
    a, b = masked[0], member[0]
    c, d = -masked[1], -member[1]
    lo, hi = 0, 1
    for start, end in ((a, b), (c, d)):
        if min(start, end) > 0:
            lo, hi = 1, 0
            break
        if start > 0:
            lo = max(lo, start / (start - end))
        if end > 0:
            hi = min(hi, start / (start - end))
    return {
        "gain": _positive(a, b),
        "loss": _positive(c, d),
        "break_even": [float(lo), float(hi)] if lo <= hi else None,
    }


def frontier(change, *, member_share=0.85, bounds=None):
    w = _value(member_share, 0)
    m, a = (_value(change[k]["delta"]) for k in (MEMBER, MASKED))
    if "exact" in change and not math.isclose(
        0.85 * float(m) + 0.15 * float(a), _value(change["exact"]["delta"]), rel_tol=0, abs_tol=1e-11
    ):
        raise ValueError("inconsistent .85/.15 aggregate")

    def mix(member, masked):
        return float(w * member + (1 - w) * masked)

    rows = {k: _reach(change[k]) for k in (MEMBER, MASKED)}
    result = {
        "member_share": float(w),
        "delta": mix(m, a),
        "point": _regions((a, a), (m, m)),
        "classes": rows,
        "rank1_ceiling": {
            name: mix(*(Fraction(row[name]["new_hits"], row["n"]) for row in rows.values()))
            for name in BOUNDARIES
        },
    }
    if bounds is not None:
        member, masked = [tuple(_value(x) for x in bounds[k]) for k in (MEMBER, MASKED)]
        if any(len(v) != 2 or v[0] > v[1] for v in (member, masked)):
            raise ValueError("expected ordered class bounds")
        result["stress"] = {
            "delta": [mix(mb, ab) for mb, ab in zip(member, masked, strict=True)],
            **_regions(masked, member),
        }
    return result
