"""One exposed grade for the signed admission and sensitivity comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_event_grade as judge
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery import selection_stability as issued
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "8b103eaa3e2422483e8e86638104bf138e0d8817a7d9bbf4a4553a14011353d0"
ANCHOR = {
    "history": "abf87713ddbd928caae020d67969caffed7ce3f2fd91f573a615bacd1ccba503",
    "prospective": "d3a8ad67b24433cc897592c44de5a626b3fe57ebf0b648e0e8eb100769baeb5e",
}


def slots(role, owner, before, after, signed):
    """Only ordered slots may leave the established judge after full issue closure."""
    require(role in ANCHOR, "unapproved role")
    bank, layout, z, raw = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(sha(bank.ids) == owner, "foreign roster")
    del z
    labels = judge.judge.labels(bank, layout, raw)
    del bank, layout, raw
    left = judge.grade.target_slots(before, labels)
    right = judge.grade.target_slots(after, labels)
    require(
        np.array_equal(signed["target"], left) and np.array_equal(signed["family"], labels.family),
        "foreign grade",
    )
    return left, right


def detail(rows, weight, losses, cell):
    w = weight * cell
    w = w / w.sum()
    result = {}
    for k, v in rows.items():
        n, composition, isomer = w @ losses[k]
        result[k] = dict(
            rr=float(v["rr"] @ w),
            first=float(v["first"] @ w),
            paid=float(v["paid"] @ w),
            within=float(v["within"] @ w),
            reach=float(n),
            formula=float(composition / n) if n else None,
            isomer=float(isomer / n) if n else None,
            one=int(((v["rank"] == 1) & cell).sum()),
            correct_group=int((v["correct_group"] & cell).sum()),
        )
    gained = ~rows["native"]["match"] & rows["admitted"]["match"]
    lost = ~rows["admitted"]["match"] & rows["native"]["match"]
    changes = {}
    for a, b in issued.COMPARISONS:
        left, right = rows[a], rows[b]
        delta = left["rr"] - right["rr"]
        plus = (left["rank"] == 1) & (right["rank"] != 1)
        minus = (left["rank"] != 1) & (right["rank"] == 1)
        changes[f"{a} - {b}"] = dict(
            delta=float(delta @ w),
            gained=float(np.maximum(delta, 0) @ w),
            lost=float(np.minimum(delta, 0) @ w),
            win=int((cell & (delta > 0)).sum()),
            loss=int((cell & (delta < 0)).sum()),
            rescued=int((cell & plus).sum()),
            spoiled=int((cell & minus).sum()),
            reach_delta=float((delta * (left["match"] != right["match"])) @ w),
        )
    activity = rows["activity"]["rank"] == 1
    density = rows["density"]["rank"] == 1
    native = rows["native"]["rank"] == 1
    both = rows["both"]["rank"] == 1
    overlap = {}
    for label, m in (("rescue", True), ("spoil", False)):
        selected = cell & (native != m)
        u, v, joint = (x == m for x in (density, activity, both))
        overlap[label] = dict(
            shared=int((selected & u & v).sum()),
            density_only=int((selected & u & ~v).sum()),
            activity_only=int((selected & v & ~u).sum()),
            interaction=int((selected & ~u & ~v & joint).sum()),
            cancelled=int((selected & (u | v) & ~joint).sum()),
        )
    return dict(
        n=int(cell.sum()),
        gained=int((gained & cell).sum()),
        lost=int((lost & cell).sum()),
        overlap=overlap,
        scores=result,
        changes=changes,
    )


def stress(fresh, after, scores, channels, take, rows, weight):
    result = {}
    altered = fresh.valid & (take < 0)
    for name, native in (
        ("support", None),
        ("new_density", None),
        ("support_activity", "support"),
        ("new_both", "new_density"),
    ):
        arms = {}
        params = {} if native is None else dict(nominal=scores[native], mix=channels[1])
        actual = np.column_stack([rows[name][k] for k in ("rr", "first", "paid")])
        for width in issued.BOXES:
            lower, upper = issued.bounds(fresh.groups, scores[name], after, altered, width, **params)
            require((lower <= actual + 1e-14).all() and (actual <= upper + 1e-14).all(), "bad stress region")
            arms[str(width)] = dict(
                lower=(weight @ lower).tolist(),
                upper=(weight @ upper).tolist(),
                affected=(lower != upper).sum(0).tolist(),
            )
        result[name] = arms
    return result


def assess(role, bundle, owner, exposed):
    old, fresh, stable, new, channels, take = bundle
    left, right = slots(role, owner, old, fresh, exposed)
    family = exposed["family"]
    masks = {k.removeprefix("cell_"): v for k, v in exposed.items() if k.startswith("cell_")}
    n = len(family)
    require(masks["all"].all() and len(left) == len(right) == n, "changed owner census")
    masks["positions_changed"] = (fresh.valid & (take < 0)).any(1)
    masks["retained_both"] = (left < 128) & (right < 128)
    if "tims" in masks:
        masks["other"] = ~masks["tims"]
    uniform = np.full(n, 1.0 / n)
    if role == "history":
        members = masks["v13_C1C2"]
        weights = 0.85 * members / members.sum() + 0.15 * ~members / (~members).sum()
    else:
        weights = uniform
    rows, losses = {}, {}
    for menu, scores, target in ((old, stable, left), (fresh, new, right)):
        rows.update(judge.common.outcomes(scores, menu, target))
        hit = target[:, None] == np.arange(128)
        for k, z in scores.items():
            losses[k] = auth.losses(np.where(menu.valid, z, -np.inf), hit, menu.groups)
            require(np.allclose(losses[k][:, 1:].sum(1), rows[k]["nll"]), "wrong decomposition")
    prices, contrasts = judge.common.intervals(
        role, family, masks, {k: v["rr"] for k, v in rows.items()}, issued.COMPARISONS
    )
    anchor = Path("data/tmp/discovery_path_contamination_20261212") / role / "report.json"
    require(digest(anchor) == ANCHOR[role], "wrong physical release")
    prior = json.loads(anchor.read_bytes())["prices"]
    primary = detail(rows, weights, losses, masks["all"])
    require(
        abs(prices["native"] - prior["products.independent"]) < 1e-12
        and abs(prices["activity"] - prior["products.marginal"]) < 1e-12
        and all(abs(price - primary["scores"][k]["rr"]) < 1e-12 for k, price in prices.items()),
        "control prices moved",
    )
    evidence = {k: detail(rows, uniform, losses, m) for k, m in masks.items() if m.any()}
    boxes = stress(fresh, right, new, channels, take, rows, weights)
    print(
        role,
        prices,
        primary["overlap"],
        primary["gained"],
        primary["lost"],
        contrasts["both - activity"],
        boxes["new_both"],
        flush=True,
    )
    return dict(
        prices=prices,
        contrasts=contrasts,
        primary=primary,
        stress=boxes,
        cells=evidence,
        families=len(np.unique(family)),
    )


def evaluate():
    released, doc = issued.load(PIN)
    require(tuple(released) == tuple(ANCHOR), "incomplete closure")
    exposed = auth.grade_keys()
    reports = {r: assess(r, x, doc["roles"][r]["owners"], exposed[r][0]) for r, x in released.items()}
    return dict(
        results=reports,
        issue=PIN,
        graded=auth.JUDGE,
        references=ANCHOR,
        draws=8192,
        program=digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = evaluate()
    path = issued.ROOT / "grade.json"
    report.update(scope=scope.report(), usage=usage.process())
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["scope"], report["usage"])
