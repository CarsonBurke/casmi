"""Exposed-set diagnostic of the frozen H incidence and density controls."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import analog_memory_convergence_release as source
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_shift_witness as judge
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

SIGNALS = (
    "count",
    "skeleton",
    "opportunity",
    "effective",
    "excess",
    "density_adjusted",
    "nonclique",
    "price",
)
METRICS = ("pair", "rr", "ties", "margin", "slope")


def field(x, key):
    return x[..., source.NAMES.index(key)]


def channels(value, price):
    return np.column_stack(
        (
            np.log(field(value, "parents")),
            np.log(field(value, "skeletons")),
            np.log(field(value, "opportunity")),
            np.log(field(value, "effective")),
            field(value, "excess"),
            field(value, "density_adjusted"),
            np.log1p(field(value, "remote_pair")),
            price,
        )
    ).astype(np.float64)


def count_report(values):
    pairs = field(values, "pairs").sum()
    k = field(values, "parents")
    out = dict(
        n=len(k),
        raw=float(k.sum()),
        multi=int((k >= 2).sum()),
        five=int((k >= 5).sum()),
        pairs=int(pairs),
        remote=int(field(values, "remote_pair").sum()),
        unique=int(field(values, "distinct_pair").sum()),
    )
    if len(k):
        out.update(
            median=float(np.median(k)),
            mean=dict(zip(source.NAMES, values.mean(0, dtype=np.float64).tolist(), strict=True)),
        )
    return out


def comparisons(value, prices, truth, groups):
    n = len(value)
    active = np.isfinite(prices)
    require(
        np.array_equal(active, field(value, "parents") > 0) and (truth.sum(1) <= 1).all(),
        "unconfirmed offer or mistaken role",
    )
    u = np.arange(n)
    slot = truth.argmax(1)
    seen = truth.any(1)
    same = active & (groups == groups[u, slot, None])
    competitive = seen & (same.sum(1) > 1)
    top = prices.argmax(1)
    first = seen & (top == slot)
    wrong = np.where(same & ~truth, prices, -np.inf).argmax(1)
    stats = np.zeros((n, len(SIGNALS), len(METRICS)))
    for i in np.flatnonzero(competitive):
        y = channels(value[i, same[i]], prices[i, same[i]])
        index = np.flatnonzero(same[i])
        t = np.searchsorted(index, slot[i])
        c = np.searchsorted(index, wrong[i])
        above, tied = metric.place(y, y[t])
        better = above.sum(0)
        level = tied.sum(0) - 1
        stats[i] = np.column_stack(
            (
                1 - (better + 0.5 * level) / (len(y) - 1),
                metric.expected_rr(better, level),
                level / (len(y) - 1),
                y[t] - y[c],
                y[t] - softmax(y[:, -1]) @ y,
            )
        )
    require(np.isfinite(stats).all(), "nonfinite comparisons")
    return dict(
        competitive=competitive,
        first=first,
        right=slot,
        seen=seen,
        wrong=wrong,
        stats=stats,
        top=top,
        offered=active.any(1),
        winner=value[u, top],
        correct=value[u, slot],
        rival=value[u, wrong],
    )


def credit(rows, family):
    if not len(rows):
        return {}
    mean = rows.mean(0)
    result = dict(mean=dict(zip(SIGNALS, mean.tolist(), strict=True)))
    if len(np.unique(family)) >= 2:
        # Absolute pair skill, reciprocal rank, mean direction of best-wrong
        # margin and held slope. Include the key adjusted-vs-raw contrasts.
        extra = np.stack(
            [rows[:, SIGNALS.index(k)] - rows[:, 0] for k in ("effective", "excess", "density_adjusted")],
            axis=1,
        )
        tests = np.concatenate((rows, extra), axis=1)
        _, band = round_grade.intervals(family, tests)
        keys = (*SIGNALS, "effective-count", "excess-count", "density_adjusted-count")
        result["joint"] = dict(zip(keys, band.tolist(), strict=True))
        result["differences"] = dict(zip(keys[-3:], extra.mean(0).tolist(), strict=True))
    return result


def severity(cases, controls):
    if not len(cases) or not len(controls):
        return {}
    x = channels(cases, np.zeros(len(cases)))[:, :-1]
    y = channels(controls, np.zeros(len(controls)))[:, :-1]
    above, tied = metric.place(x[:, None, :], y[None, :, :])
    auc = (above + 0.5 * tied).mean((0, 1))
    return dict(
        auc=dict(zip(SIGNALS[:-1], auc.tolist(), strict=True)), cases=len(cases), controls=len(controls)
    )


def deletion(values, incidence, offer, marks, group):
    idx = marks["target"]
    listed = marks["cell_clear_indexed"] & (idx < 128)
    q = np.flatnonzero(listed)
    selected = idx[q]
    retained = field(values[q, selected], "parents")
    active = field(values[q, 128:], "parents") > 0
    matched = active & (group[q, selected, None] == group[q, 128:])
    winner = np.where(matched, offer[q], -np.inf).argmax(1) + 128
    hit = incidence[q, winner, selected]
    control = field(values[q, winner], "parents") - hit
    eligible = matched.any(1)
    out = dict(
        clear=len(q),
        recoverable=int((retained > 0).sum()),
        opposite=int(eligible.sum()),
        donor_to_top=int((eligible & hit).sum()),
        erased=int((eligible & (control == 0)).sum()),
    )
    for label, part in (
        ("all", eligible),
        ("reachable", eligible & (retained > 0)),
        ("still_supported", eligible & (retained > 0) & (control > 0)),
    ):
        x, y = retained[part], control[part]
        if len(x):
            out[label] = dict(
                n=len(x),
                true=float(x.mean()),
                false=float(y.mean()),
                pair=float(np.mean((x > y) + 0.5 * (x == y))),
                ties=float(np.mean(x == y)),
            )
    return out


def read(role, s, scores, archive, before):
    def subset(x):
        return {k.removeprefix(role + "_"): v for k, v in x.items() if k.startswith(role + "_")}

    d, labels, marks = map(subset, (scores, archive, before))
    values = s.values[source.ROLES[role]]
    incidence = s.parents(role)
    k = judge.order.ARMS.index("contact")
    price = d["logits"][k, :, 128:]
    live = np.isfinite(price)
    right = labels["correct"] & live
    require(
        (right.sum(1) <= 1).all()
        and len(values) == len(price)
        and np.array_equal(labels["distinct"].any(1), right.any(1)),
        "changed answer coverage",
    )
    summary = comparisons(values[:, 128:], price, right, d["groups"][:, 128:])
    # The catalogue formula rows are already signed on the previous 39334 release.
    from scripts.discovery import analog_memory_exchange as old

    opening = old.control.load(role, old.PREVIOUS[role])
    require(
        np.array_equal(opening["owners"], labels["owners"])
        and np.array_equal(opening["logits"][:, :128], d["db"]),
        "different counterpart",
    )
    dbgroup = opening["group"][:, :128]
    fullgroup = np.column_stack((dbgroup, d["groups"][:, 128:]))
    listed = marks["cell_clear_indexed"] & (marks["target"] < 128) & (d["db"].argmax(1) == marks["target"])
    available = listed & summary["offered"]
    results = dict(
        deletion=deletion(values, incidence, price, marks, fullgroup),
        controls=count_report(summary["winner"][available]),
    )
    key = "c3" if role == "history" else "unindexed"
    scope = marks["cell_" + key]
    clean = marks["cell_" + ("outside" if role == "history" else "train_and_v13_clear")]
    groups = {key: scope, "strict": scope & clean, "increment": scope & ~labels["completion"].any(1)}
    if role == "history":
        np_mask = marks["cell_np"]
        groups.update(
            np=np_mask,
            np_clear=np_mask & clean,
            enveda=marks["cell_enveda"],
            np_increment=np_mask & ~labels["completion"].any(1),
            np_clear_increment=np_mask & ~labels["completion"].any(1) & clean,
        )
    else:
        groups["natural_enveda"] = marks["cell_natural_enveda"]
    for label, mask in groups.items():
        reached = mask & summary["seen"]
        eligible = mask & summary["competitive"]
        first = mask & summary["first"]
        q = np.flatnonzero(reached)
        support = incidence[q, 128 + summary["right"][q]]
        item = dict(
            population=int(mask.sum()),
            reach=int(reached.sum()),
            first=int(first.sum()),
            competitive=int(eligible.sum()),
            families=len(np.unique(marks["family"][eligible])),
            top_parent=int(support[:, 0].sum()),
            outside_top16=int((~support[:, :16].any(1)).sum()),
            last16_support=int(support[:, 16:].any(1).sum()),
            right=count_report(summary["correct"][reached]),
            rival=count_report(summary["rival"][eligible]),
            when_first=count_report(summary["winner"][first]),
            vs_listed=severity(summary["winner"][first], summary["winner"][available]),
            skill=credit(summary["stats"][eligible], marks["family"][eligible]),
        )
        results[label] = item
        print(
            role,
            label,
            item["reach"],
            item["first"],
            item["right"].get("median"),
            [round(v[3], 3) for v in item["skill"].get("mean", {}).values()],
            flush=True,
        )
    return results


def run(scope):
    s = source.load()
    require(s.order == judge.ORDER, "inconsistent sealed assignment")
    scores = judge.order.load(judge.ORDER)
    grades, _ = judge.openings()
    original, _ = judge.grade.frozen.openings()
    output = {r: read(r, s, scores, grades, original) for r in source.ROLES}
    doc = dict(
        prefix=source.PREFIX,
        receipt=source.PIN,
        grade=judge.GRADE,
        metrics=METRICS,
        fields=SIGNALS,
        output=output,
        code=data.digest(__file__),
        promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    path = source.issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
    print(usage.process(), scope.report())
