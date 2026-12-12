"""Separate the donor-assignment effect from neighborhood resemblance."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_direction as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "ec6816c74cffe829770f974eaec9def22842015436d4c26372a6e04ab18d0e64"
ORIGINAL = "13e85bce4b705b6f9b16cb812ad298f719bf79eae8c43477206a5c8e3c45c470"


def restore():
    path = issue.ROOT / "orders.json"
    require(digest(path) == PIN, "unrecognized order")
    doc = json.loads(path.read_bytes())
    require(
        doc["issuer"] == digest(issue.__file__)
        and doc["previous"] == issue.previous.PIN
        and doc["previous_grade"] == digest(issue.previous.__file__)
        and doc["contrasts"] == [list(k) for k in issue.PAIRS]
        and doc["sha"] == digest(path.with_suffix(".npz")),
        "changed offers",
    )
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        data = dict(f)
    path = issue.fit.ROOT / "grade.json"
    require(digest(path) == ORIGINAL, "unrecognized geometry comparison")
    reference = json.loads(path.read_bytes())["reports"]
    offset = 0
    panels = {}
    for r, (m, old, owners, strong) in issue.previous.restore().items():
        s = slice(offset, offset + len(strong))
        arms = {k: data[k][s] for k in issue.ARMS}
        require(
            all(np.array_equal(arms[k], old[k]) for k in ("base", "conditional"))
            and reference[r]["owners"] == owners,
            "wrong control",
        )
        panels[r] = (reference[r], m, arms, data["contact"][s], strong)
        offset += len(strong)
    require(offset == len(data["contact"]), "extra owner")
    return panels


def grade(role, reference, m, arms, contact, strong):
    first = issue.fit.kernel.scalar.first
    bank, layout, _, menus = first.rank.open_all(role, *first.census.PINS[role])
    require(sha(bank.ids) == reference["owners"], "wrong owners")
    control = issue.previous.control
    labels = control.prior.judge.labels(bank, layout, menus)
    require(
        reference["family"] == sha(labels.family) and reference["truth"] == sha(labels.truth_key),
        "changed grade",
    )
    rows = common.outcomes(arms, m, control.metric.target_slots(m, labels))
    points, ci = common.intervals(
        role, labels.family, labels.cells, {k: v["rr"] for k, v in rows.items()}, issue.PAIRS
    )
    require(
        all(abs(points[k] - reference["points"][k]) < 1.0e-12 for k in ("base", "conditional")),
        "changed control grade",
    )
    masks = {k: v for k, v in labels.cells.items() if k in reference["details"]}
    near = contact >= issue.THRESHOLD
    masks.update(strong=strong, weak=~strong, exact=contact == 1.0, near=near, far=~near)
    if "enveda-180" in masks:
        masks.update(enveda_near=masks["enveda-180"] & near, enveda_far=masks["enveda-180"] & ~near)
    paired = {"paired" if k == "base" else k: v for k, v in rows.items()}
    details = {k: common.summarize(paired, v) for k, v in masks.items() if v.any()}
    for panel in details.values():
        panel["scores"]["base"] = panel["scores"].pop("paired")
    print(role, points, flush=True)
    return dict(points=points, intervals=ci, details=details)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = {k: grade(k, *v) for k, v in restore().items()}
    doc = dict(
        issue=PIN,
        reference=ORIGINAL,
        reports=result,
        scope=scope.report(),
        process=usage.process(),
        grader=digest(__file__),
        allow_promotion=False,
    )
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["scope"], doc["process"])
