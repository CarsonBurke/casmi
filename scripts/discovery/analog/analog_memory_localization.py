"""Exposed-set conditioning on the actual pre-issued parent edits. No inference API."""

from __future__ import annotations

import json
from math import comb

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    analog_memory_all_child as completed,
)
from scripts.discovery import (
    analog_memory_counterfactual as inherited,
)
from scripts.discovery import (
    analog_memory_retention as retained,
)
from scripts.discovery import (
    novel_parent_grade as grade,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

GRADE = "14796c7df144d50f3b36dd323cae58387f108c642bb54d20bd6f1890db2e351c"
NAMES = (
    "flat",
    "reversed",
    "inherited",
    "specific",
    "child",
    "new",
    "structure",
    "local",
    "pooled",
    "opportunity",
)
METRICS = ("pair", "rr", "first", "tied", "slope")
FACTORS = ("distinct", "repeated", "sibling")
CONTRASTS = (
    ("child", "flat"),
    ("child", "reversed"),
    ("child", "inherited"),
    ("child", "structure"),
    ("local", "structure"),
    ("pooled", "structure"),
    ("pooled", "local"),
    ("opportunity", "structure"),
)


def attribution(scores):
    """Permutation average of marginal changes across every subset, one row per owner."""
    count = len(FACTORS)
    require(scores.shape[1] == 2**count, "incomplete lattice")
    effect = np.zeros((len(scores), count))
    for j in range(count):
        for k in range(1 << count):
            if k & (1 << j):
                continue
            weight = 1.0 / (count * comb(count - 1, k.bit_count()))
            effect[:, j] += weight * (scores[:, k | (1 << j)] - scores[:, k])
    require(np.allclose(effect.sum(1), scores[:, -1] - scores[:, 0]), "nonconserved contribution")
    return effect


def ingredients(assignment, request, parent, rank, expected):
    """Distinct parents, repeat source taps, and inverse harmonic sibling count."""
    n = len(expected)
    require(assignment.min() >= 0 and assignment.max() < n and parent.min() >= 0, "bad parent addresses")
    paths = np.bincount(assignment, minlength=n)
    k = np.bincount(request, minlength=len(parent))[request]
    total = np.bincount(assignment, weights=1 / k, minlength=n)
    require(np.allclose(total, expected, atol=1e-12, rtol=1e-12), "changed opportunity price")
    distinct = paths.copy()
    multi = paths[assignment] > 1
    if multi.any():
        pair = assignment[multi].astype(np.int64) * (int(parent.max()) + 1) + parent[request[multi]]
        first = np.unique(pair, return_index=True)[1]
        distinct[paths > 1] = np.bincount(assignment[multi][first], minlength=n)[paths > 1]
    require(np.all((distinct > 0) & (distinct <= paths)), "invalid parent multiplicity")
    part = np.log(np.column_stack((distinct, paths / distinct, total / paths)))
    require(np.allclose(part.sum(1), np.log(expected), atol=1e-12, rtol=1e-12), "nonconserved log price")
    spectral = rank[request] < 0
    best = np.full(n, 128, np.int16)
    np.minimum.at(best, assignment[~spectral], rank[request[~spectral]])
    return part, best, np.bincount(assignment[spectral], minlength=n) > 0


def credit(signal, target):
    """Conditional drawing competition. Gradient around the frozen Structure likelihood."""
    prices = signal[:, NAMES.index("structure")]
    weight = np.exp(prices - prices.max())
    mean = weight @ signal / weight.sum()
    above, tied = metric.place(signal, signal[target])
    a, t = above.sum(0), tied.sum(0) - 1
    require(np.all(t >= 0) and len(signal) > 1, "ineligible competition")
    return np.column_stack(
        (
            1.0 - (a + 0.5 * t) / (len(signal) - 1),
            metric.expected_rr(a, t),
            (a == 0) / (1 + t),
            t / (len(signal) - 1),
            signal[target] - mean,
        )
    )


def summary(rows, family):
    if not rows:
        return dict(sets=0, owners=0)
    owners, sizes, stats = zip(*rows, strict=True)
    uni, index, count = np.unique(owners, return_inverse=True, return_counts=True)
    merged = np.zeros((len(uni), len(NAMES), len(METRICS)))
    np.add.at(merged, index, stats)
    merged /= count[:, None, None]
    f = family[uni]
    result = dict(
        sets=len(rows),
        owners=len(uni),
        families=len(np.unique(f)),
        size=float(np.mean(sizes)),
        stats=dict(zip(NAMES, merged.mean(0).tolist(), strict=True)),
    )
    if result["families"] > 1:
        diff = np.stack([merged[:, NAMES.index(a)] - merged[:, NAMES.index(b)] for a, b in CONTRASTS], axis=1)
        _, joint = round_grade.intervals(f, diff)
        result["delta"] = {
            a + "-" + b: dict(mean=x.mean(0).tolist(), joint=band.tolist())
            for (a, b), x, band in zip(CONTRASTS, diff.transpose(1, 0, 2), joint, strict=True)
        }
    return result


def fixed_parent(prefix, evidence, family, cohort, fresh):
    x, y, slots, model, choices, table, positive, starts, offset, pooled = evidence
    rows = []
    counts = dict(no_competitor=0, ambiguous=0, repeated=0, measured=0, eligible=0)
    closed = set()
    for group in prefix:
        start, end = starts[group], starts[group + 1]
        request = x.request[start]
        q = int(choices["owner"][request])
        if not cohort[q]:
            continue
        key = (q, int(choices["sid"][request]), int(choices["shift"][request]))
        if key in closed:
            counts["repeated"] += 1
            continue
        closed.add(key)
        private = np.arange(start, end)
        if fresh:
            private = private[~table["duplicate"][slots[private]]]
        loc = slots[private]
        hits = np.flatnonzero(positive[loc])
        if len(hits) == 0:
            continue
        counts["eligible"] += 1
        if len(hits) > 1:
            counts["ambiguous"] += 1
            continue
        if len(loc) == 1:
            counts["no_competitor"] += 1
            continue
        require(len(np.unique(loc)) == len(loc), "repeated drawing within a parent")
        counts["measured"] += int(choices["anchor"][request] >= 0)
        p = model[loc].astype(np.float64)
        values = np.column_stack(
            (
                np.zeros(len(loc)),
                x.values[private, x.names.index("reversed")],
                x.values[private, x.names.index("coverage")],
                x.values[private, x.names.index("specific")],
                y.values[private, y.names.index("coverage")],
                y.values[private, y.names.index("coverage")]
                - x.values[private, x.names.index("coverage_max")],
                p,
                p + 8 * y.values[private, y.names.index("site")],
                p + 8 * pooled[loc],
                p + offset[loc],
            )
        )
        rows.append((q, len(loc), credit(values, hits.item())))
    result = summary(rows, family)
    result["counts"] = counts
    return result


def drawing_rr(score, truth):
    """Best positive drawing, before alias removal. Do not treat as exported credit."""
    high = score[truth].max(axis=0)
    above, tied = metric.place(score[~truth], high)
    return metric.expected_rr(above.sum(0), tied.sum(0))


def split(ptr, base, live, positive, part, rank, spectral):
    n = len(ptr) - 1
    value = np.zeros((n, 1 << len(FACTORS)))
    margins = np.full((n, len(FACTORS)), np.nan)
    stats = np.full((n, 10), np.nan)
    active = np.unique(np.searchsorted(ptr[1:], np.flatnonzero(live & positive), side="right"))
    switches = ((np.arange(value.shape[1])[:, None] >> np.arange(len(FACTORS))) & 1).T
    for q in active:
        idx = np.arange(ptr[q], ptr[q + 1])[live[ptr[q] : ptr[q + 1]]]
        hit = positive[idx]
        score = base[idx, None] + part[idx] @ switches
        value[q] = drawing_rr(score, hit)
        a = idx[np.argmax(np.where(hit, score[:, 0], -np.inf))]
        stats[q, :5] = (np.exp(part[a, 0]), np.exp(part[a, 1]), np.exp(-part[a, 2]), rank[a], spectral[a])
        if not (~hit).any():
            continue
        b = idx[np.argmax(np.where(~hit, score[:, 0], -np.inf))]
        margins[q] = part[a] - part[b]
        stats[q, 5:] = (np.exp(part[b, 0]), np.exp(part[b, 1]), np.exp(-part[b, 2]), rank[b], spectral[b])
    return value, attribution(value), margins, stats


def opportunity(item, family, cohort, writer):
    value, effect, margins, stats = item
    actual = writer[:, [grade.ARMS.index(k) for k in ("precursor", "opportunity")], 0]
    error = value[:, [0, -1]] - actual
    active = np.isfinite(stats[:, 0])
    changes = value[:, -1] - value[:, 0]
    summary = dict(
        population=int(cohort.sum()),
        active=int((cohort & active).sum()),
        expected=actual[cohort].mean(0).tolist(),
        observed=value[cohort].mean(0).tolist(),
        mismatches=int((np.abs(error[cohort]) > 1e-7).any(1).sum()),
        max_diff=float(np.max(np.abs(error[cohort]))),
        delta=effect[cohort].mean(0).tolist(),
    )
    if len(np.unique(family[cohort])) >= 2:
        _, shared = round_grade.intervals(family[cohort], effect[cohort, :, None])
        summary["joint"] = shared[:, 0].tolist()
    for name, include in dict(all=active, gain=changes > 1e-7, loss=changes < -1e-7).items():
        group = include & cohort
        competing = group & np.isfinite(margins[:, 0])
        out = dict(
            n=int(group.sum()),
            competing=int(competing.sum()),
            rr=float(changes[group].sum()),
            contribution=effect[group].sum(0).tolist(),
        )
        if competing.any():
            values = stats[competing]
            out.update(
                margin=margins[competing].mean(0).tolist(),
                target_distinct=float(values[:, 0].mean()),
                rival_distinct=float(values[:, 5].mean()),
                target_k=float(np.median(values[:, 2])),
                rival_k=float(np.median(values[:, 7])),
                target_repeated=int((values[:, 1] > 1.001).sum()),
                rival_repeated=int((values[:, 6] > 1.001).sum()),
                target_rank=[int(v) for v in np.histogram(values[:, 3], [0, 1, 4, 16, 24, 129])[0]],
                rival_rank=[int(v) for v in np.histogram(values[:, 8], [0, 1, 4, 16, 24, 129])[0]],
                target_spectral=int(values[:, 4].sum()),
                rival_spectral=int(values[:, 9].sum()),
            )
        summary[name] = out
    return summary


def evaluate():
    policy = grade.emit.policy
    _, targets = grade.load(GRADE)
    x, y = inherited.load(), completed.load()
    _, choices = inherited.novel_parent_select.load(inherited.novel_parent_graphs.PIN)
    _, links, model = grade.emit.base.model.load(grade.emit.base.PIN)
    _, table = grade.emit.base.load(policy.density.PIN)
    slots = links["incidence"]
    ptr = links["ptr"]
    require(
        x.sha256 == policy.SITE
        and y.sha256 == policy.CHILD
        and np.array_equal(x.request, y.request)
        and np.array_equal(x.graph, y.graph)
        and np.array_equal(x.graph, links["slots"][slots])
        and np.array_equal(choices["owner"][x.request], np.searchsorted(ptr[1:], slots, side="right")),
        "different signed axes",
    )
    positive = np.zeros(len(model), bool)
    positive[targets["hits"]] = True
    live = ~table["duplicate"]
    require(np.array_equal(np.flatnonzero(positive & live), targets["fresh"]), "changed controls")
    starts = np.r_[0, np.flatnonzero(np.diff(x.request)) + 1, len(slots)]
    require(len(np.unique(x.request)) == len(starts) - 1, "interleaved parent requests")
    relevant = np.flatnonzero(np.logical_or.reduceat(positive[slots], starts[:-1]))
    pooled = policy.local_rank.powers(y, links, "site")
    offset = np.log(table["chance"])
    evidence = (x, y, slots, model, choices, table, positive, starts, offset, pooled)
    part, rank, spectral = ingredients(slots, x.request, choices["sid"], choices["rank"], table["chance"])
    decomposition = split(ptr, table["score"][1], live, positive, part, rank, spectral)
    result = {}
    for role, names in (
        ("history", ("c3", "masked_np", "masked_e180", "v13_C1C2")),
        ("prospective", ("unindexed", "all")),
    ):
        owner = targets[role + "_owner"]
        family = np.zeros(len(ptr) - 1, np.int64)
        family[owner] = np.unique(targets[role + "_family"], return_inverse=True)[1]
        for name in names:
            cohort = np.zeros(len(family), bool)
            cohort[owner] = targets[role + "_subset_" + name]
            if role == "prospective" and name == "all":
                cohort[owner] &= ~targets["prospective_subset_unindexed"]
                name = "indexed"
            item = dict(
                fresh=fixed_parent(relevant, evidence, family, cohort, True),
                raw=fixed_parent(relevant, evidence, family, cohort, False),
                opportunity=opportunity(decomposition, family, cohort, targets["writer"]),
            )
            result[role + "_" + name] = item
            print(
                role,
                name,
                item["fresh"]["owners"],
                item["raw"]["owners"],
                item["opportunity"]["mismatches"],
                item["opportunity"]["delta"],
                flush=True,
            )
    return result


def run(scope):
    payload = dict(
        grade=GRADE,
        source=data.digest(__file__),
        metrics=METRICS,
        conditions=NAMES,
        factors=FACTORS,
        rank_bins=[0, 1, 4, 16, 24, 129],
        output=evaluate(),
        promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    path = retained.ROOT / "localization.json"
    with path.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
    print(usage.process(), scope.report())
