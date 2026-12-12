"""Compare nested Direct pair offsets and prior removal with the fixed 37842 controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    canonical,
    choice_attribution,
    free_pricing,
    origin_density_parts,
    rival_order,
    rival_order_grade,
    system_grade,
)
from scripts.discovery import generated_order_grade as slots
from scripts.discovery import rival_order_offset as model

OUT = Path("data/tmp/discovery_rival_offset_20261211/receipt.json")
PREVIOUS = "69a9b0d0f85d679849ac2e470e0e7a1d56f50506e0ea6114b67855ecbdcd6889"
PAIRS = [
    *(("offset", k) for k in ("direct", "slots", "no_prior", "gen", "native", "free")),
    ("no_prior", "rival"),
    *((k, "direct") for k in ("no_prior", "native", "free", "gen")),
]
PRIMARY = "libraries/offset - libraries/direct"


def prepare():
    previous = rival_order_grade.authenticated(rival_order_grade.OUT, PREVIOUS)
    source = previous["source"]
    checked(Path(rival_order_grade.__file__), source["judge"]["sha256"])
    for name, entry in source["code"].items():
        checked(
            Path(("src/" if name.startswith("casmi.") else "") + name.replace(".", "/") + ".py"),
            entry["sha256"],
        )
    require(
        source["canonical"] == rival_order_grade.CANONICAL and source["slots"] == system_grade.SLOTS,
        "wrong grade",
    )
    ids, keys, menu, d, edges, native, support, _, locked, _ = rival_order_grade.prepare()
    tape = canonical.load(source["canonical"])[2]
    require(
        np.array_equal(native, tape["native"], equal_nan=True)
        and len(edges.left) == previous["support"]["pairs"],
        "changed canonical alignment",
    )
    rivals = model.build(menu, tape)
    route = edges.generated
    gen = rivals.take(route[rivals.left] & route[rivals.right])
    require(
        np.array_equal(gen.left, edges.left) and np.array_equal(gen.right, edges.right),
        "generated competition mismatch",
    )
    live = np.isnan(menu.fallback[gen.left])
    require(np.array_equal(gen.x[live], edges.x[live, 16:20]), "N/F transform drift")
    missing = (tape["length"] == 0) | np.isfinite(menu.fallback)
    support.update(pairs=len(rivals.left), generated_pairs=len(gen.left), abstain=int(missing.sum()))
    return ids, keys, menu, d, edges, rivals, gen, missing, support, previous["reports"], locked["reports"]


def no_prior(edges, truth, family, axis, active, direct, fixed):
    """Reconstruct archived R, then change only its two prior columns and refit once."""
    left, right, owner = edges.left, edges.right, edges.owner
    rows = owner[left]
    arm = rival_order.MODELS["rival"]
    cols = rival_order.COLUMNS[arm]
    result = dict(rival=direct.copy(), no_prior=direct.copy())
    weights = {}
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        old = fixed[str(label)]
        require(old["train"] == train.sum() and old["test"] == held.sum(), "R split changed")
        take = np.flatnonzero(train[rows] & (truth[left] | truth[right]))
        x = edges.x[take]
        x[truth[right[take]]] *= -1
        x[:, 20:22] = 0.0
        first = np.flatnonzero(np.r_[True, np.diff(rows[take]) != 0])
        require(
            len(take) == old["comparisons"] and len(first) == old["fitted"] and len(take),
            "R contests changed",
        )
        fitted = rival_order.fit(x, first, "rival")
        require(not fitted[4:6].any(), "P active")
        weights[str(label)] = dict(zip(cols, fitted.tolist(), strict=True))
        before = np.asarray([old["weights"]["rival"][k] for k in cols])
        use = held[rows]
        delivered = held[owner] & edges.generated
        for name, beta in (("rival", before), ("no_prior", fitted)):
            z = rival_order.log_strength(len(owner), left[use], right[use], edges.x[use, arm] @ beta)
            result[name][delivered] = z[delivered]
    return result, weights


def evaluate(
    menu,
    d,
    edges,
    rivals,
    gen,
    missing,
    keys,
    truth,
    target,
    family,
    inner,
    axis,
    active,
    views,
    archive,
    frozen,
    old,
):
    route = edges.generated
    direct = choice_attribution.reconstruct(menu, axis, archive, "direct")
    prev = origin_density_parts.project(menu, d, axis, family, active, direct, frozen)["both"]
    control, control_fit = no_prior(edges, truth, family, axis, active, direct, old["fits"])
    z, strengths, fit = model.crossfit(menu, rivals, gen, direct, truth, family, inner, axis, active, frozen)
    require(
        all(np.array_equal(s[missing], direct[missing]) for s in z.values()), "updated unsupported evidence"
    )
    rr, rank, audit, hashes = {}, {}, {}, {}
    for name, score in dict(direct=direct, slots=prev, **control, **z).items():
        p, issued, audit[name] = slots.positions(menu, keys, route, direct, score, active)
        hashes[name] = system_grade.sha(issued[active].astype("S14").tobytes())
        if name in ("direct", "rival", "slots"):
            require(hashes[name] == old["orders"][name], "historical order drift")
        rr[name] = np.nan_to_num(metric.grouped_rr(menu.start, truth, p.logits), nan=0.0)[active]
        rank[name] = rival_order_grade.paid_rank(issued, target)[active]
        unchanged = ~views["generated_answer"]
        require(
            np.array_equal(rr["direct"][unchanged], rr[name][unchanged])
            and np.array_equal(rank["direct"][unchanged], rank[name][unchanged]),
            "catalogue change",
        )
    # These losses precede slot assignment. Compare only models with identical competitor support.
    changes = free_pricing.summary(family[active], views, rr, rank)
    answers = active[menu.owner] & route & truth
    for cell, mask in views.items():
        use = mask[views["generated_answer"]]
        changes[cell]["generated_answers"] = int(use.sum())
        if use.any():
            changes[cell]["conditional_nll"] = {
                k: float(-v[answers][use].mean()) for k, v in strengths.items()
            }
    return rr, dict(changes=changes, fits=fit, no_prior=control_fit, audit=audit, orders=hashes)


def judge(
    menu,
    d,
    edges,
    rivals,
    gen,
    missing,
    keys,
    truth,
    target,
    family,
    axes,
    active,
    cells,
    archive,
    frozen,
    old,
):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    scores, details, contrasts = {}, {}, []
    for split, axis in axes.items():
        rr, details[split] = evaluate(
            menu,
            d,
            edges,
            rivals,
            gen,
            missing,
            keys,
            truth,
            target,
            family,
            axes["panel"],
            axis,
            active,
            views,
            archive["fits"][split],
            frozen["splits"][split]["fits"],
            old["splits"][split],
        )
        scores.update({f"{split}/{k}": v for k, v in rr.items()})
        contrasts.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
    paired = system_grade.intervals(family[active], views, scores, contrasts)
    for key, values in paired["scores"].items():
        for split in axes:
            for arm in ("direct", "rival", "slots"):
                k = f"{split}/{arm}"
                require(abs(values[k] - old["paired"]["scores"][key][k]) < 1.0e-12, "37842 score drift")
    return dict(paired=paired, splits=details)


def run():
    ids, keys, menu, d, edges, rivals, gen, missing, support, previous, locked = prepare()
    archive, _ = anchor.controls()
    target, truth, family, axes, population, cells = free_pricing.population(ids, keys, menu)
    positives = np.logical_or.reduceat(truth & edges.generated, menu.start)
    cells.update(
        generated_answer=positives,
        generated_members=positives & cells["v13_C1C2"],
        missing_answer=~np.logical_or.reduceat(truth, menu.start),
    )
    reports = {
        k: judge(
            menu,
            d,
            edges,
            rivals,
            gen,
            missing,
            keys,
            truth,
            target,
            family,
            axes,
            active,
            cells,
            archive[k],
            locked[k],
            previous[k],
        )
        for k, active in population.items()
    }
    return dict(
        schema="casmi.discovery.rival-offset.v1",
        allow_promotion=False,
        scope="Post-37842 diagnostic on exposed development. No protected set.",
        support=support,
        reports=reports,
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        source=dict(
            rival_order=PREVIOUS,
            canonical=rival_order_grade.CANONICAL,
            model=receipt.file_digest(Path(model.__file__)),
            judge=receipt.file_digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    require(not OUT.parent.exists() and not OUT.parent.is_symlink(), "refuse replacement")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        result = run()
    result["usage"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=False)
    receipt.write(OUT, result)
    print(json.dumps(dict(digest=receipt.file_digest(OUT), usage=result["usage"], primary=result["primary"])))
