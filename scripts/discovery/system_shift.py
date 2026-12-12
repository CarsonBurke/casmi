"""Compare only the published 37485 and 37178 aggregate readouts."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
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


def _extreme(segments, hits, *, maximize=False):
    """A mask with n original and m target recipients contributes m/n per old hit."""
    value = Fraction(0)
    if not 0 <= hits <= sum(n for ratio, n in segments):
        raise ValueError("infeasible old hit count")
    for ratio, n in sorted(segments, reverse=maximize):
        take = min(n, hits)
        value += ratio * take
        hits -= take
    return value


def _most_shared(segments, budget):
    """Pack the most integer old hits into an upper bound on target expected hits."""
    if budget < 0 or any(ratio <= 0 for ratio, n in segments):
        raise ValueError("invalid shared deployment")
    hits = 0
    for ratio, n in sorted(segments):
        take = min(n, budget // ratio)
        budget -= take * ratio
        hits += take
    return hits


def transport(old, new, old_hits, new_hits, natural_hits, axes, *, associated_gnps):
    """Conditional mean transport. Outer bounds allow fractional target means per library."""
    # 37395 source table. The released grade merges MassBank with MS-DIAL as 'other'.
    labels = {27: "pluskal_ms2", 0: "gnps", 18: "mona", 29: "riken", 31: "spectraverse"}

    def library(name):
        return axes["library/" + name]

    envelope = sum(library(name)["n"] for name in ("enveda-180", "enveda-np-examples"))
    if (
        set(new) != {*labels, 9, "new_1", "new_7"}
        or old.keys() & new.keys() != {*labels, 9}
        or new["new_1"] != envelope
        or new[9] + new["new_7"] != library("other")["n"]
        or any(library(label)["n"] != new[i] for i, label in labels.items())
    ):
        raise ValueError("changed source mapping")
    bounds = {i: library(name)["hit_bounds"] for i, name in labels.items()}
    other_low, other_high = library("other")["hit_bounds"]
    if other_low != other_high or any(bounds[i][1] for i in labels if i != 0):
        raise ValueError("changed returning source constraints")
    # Joint complement of the named returning families. MS-DIAL shares the 'other' count.
    gnps_low, gnps_high = bounds[0]
    enveda_min = new_hits - other_high - gnps_high
    enveda_max = new_hits - other_low - gnps_low
    unseen_min = enveda_min + max(0, other_low - new[9])
    unseen_max = enveda_max + min(new["new_7"], other_high)
    omitted = sum(old[i] for i in old.keys() - new.keys())
    unseen = sum(new[i] for i in new.keys() - old.keys())
    ratio = {i: Fraction(new[i], old[i]) for i in old.keys() & new.keys()}
    parts = [(r, old[i]) for i, r in ratio.items()]
    shared_min = _extreme(parts, max(0, old_hits - omitted))
    shared_max = _extreme(parts, min(sum(old.values()) - omitted, old_hits), maximize=True)
    # GNPS overlap is known only through 36548. At most 384 minus the GNPS-only
    # recipients can carry GNPS on a vanished deployment.
    mixed_gnps = associated_gnps - old[0]
    if not (0 <= mixed_gnps <= omitted and natural_hits <= mixed_gnps):
        raise ValueError("additional fixed GNPS lower bound needed")
    max_returning = _most_shared(parts, new_hits - unseen_min)
    # Every other reused mask has zero target hits. Spend the two remaining
    # per-library allowances. Verify that this upper bound admits a witness.
    gnps = min(old[0], gnps_high // ratio[0])
    massbank = min(old[9], other_high // ratio[9])
    absent = old_hits - gnps - massbank
    msdial = other_low - massbank * ratio[9]
    enveda = new_hits - other_low - gnps * ratio[0]
    if not (
        0 <= absent <= omitted
        and gnps_low <= gnps * ratio[0] <= gnps_high
        and 0 <= msdial <= new["new_7"]
        and 0 <= enveda_min <= enveda <= enveda_max <= envelope
        and natural_hits <= gnps + min(absent, mixed_gnps)
    ):
        raise ValueError("no witness at count bound")
    return dict(
        omitted=omitted,
        unseen=unseen,
        unseen_hit_bounds=[unseen_min, unseen_max],
        unrestricted_range=[float(shared_min), float(shared_max + unseen)],
        unseen_constrained_range=[float(shared_min + unseen_min), float(shared_max + unseen_max)],
        min_omitted_hits=max(0, old_hits - max_returning),
        min_omitted_hits_library_constraints=absent,
        min_mixed_gnps_natural_hits=max(0, natural_hits - gnps),
        library_witness=dict(
            old_gnps=gnps,
            old_massbank=massbank,
            old_omitted=absent,
            target_gnps=float(gnps * ratio[0]),
            target_massbank=float(massbank * ratio[9]),
            target_enveda=float(enveda),
            target_msdial=float(msdial),
        ),
        min_if_omitted_half=float(unseen_min + _extreme(parts, max(0, old_hits - omitted // 2))),
        min_if_natural_gnps_only=float(
            unseen_min
            + natural_hits * ratio[0]
            + _extreme(
                [(r, old[i] - (natural_hits if i == 0 else 0)) for i, r in ratio.items()],
                max(0, old_hits - natural_hits - omitted),
            )
        ),
    )


def analyze():
    from scripts.discovery import system_supply

    system, assembly = load()
    if (
        assembly["issue"] != system_supply.PINS["issue"][2]
        or system["assembly"]["receipt"] != system_supply.PINS["system_top"][2]
    ):
        raise ValueError("deployment and grade receipts differ")
    old, new = (
        {i: row["n"] for i, row in groups.items()}
        for groups in system_supply.deployments(system_supply.published())
    )
    earlier = assembly["scores"]["query"]["joint"]
    changes = system["changes"][CONTRAST]
    total = changes["exact"]
    if sum(old.values()) != earlier["all"]["n"] or sum(new.values()) != total["n"]:
        raise ValueError("grade and source totals differ")
    scores = system["paired"]["scores"]
    rr_sum = sum(changes[k]["n"] * scores[k]["assembly"] for k in (MEMBERS, MASKED))
    axes = historical(system)
    return dict(
        owner_rr=rr_sum / total["n"],
        weighted_rr=scores["exact"]["assembly"],
        rr_per_hit=rr_sum / total["hits"],
        earlier_rr_per_hit=earlier["all"]["mrr25"] * earlier["all"]["n"] / earlier["all"]["hit"],
        earlier={k: {f: row[f] for f in ("n", "hit", "mrr25")} for k, row in earlier.items()},
        overlap={
            k: {f: row[f] for f in ("n", "hits", "head", "baseline_misses", "both_hit", "new_hits")}
            for k, row in changes.items()
        },
        axes=axes,
        transport=transport(
            old,
            new,
            earlier["all"]["hit"],
            total["hits"],
            earlier["natural"]["hit"],
            axes,
            associated_gnps=384,
        ),
    )


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as scope:
        result = analyze()
    print(json.dumps(result, indent=2))
    print(process(), scope.report())
