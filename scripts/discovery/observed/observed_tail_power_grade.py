"""Predeclared paired full-scan interventions, conditional on all numerical gates."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_event_grade as original
from scripts.discovery import observed_tail_power_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_tail_power_issue import direct, event, require, trial

REFERENCE = {
    "history": "1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
    "prospective": "28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
}


def contrasts():
    return tuple(
        [(a, "zero") for a in trial.ARMS if a != "zero"]
        + [(trial.PRIMARY, a) for a in trial.ARMS if a not in ("zero", trial.PRIMARY)]
    )


def assess(pin, role):
    outputs, report = issue.load(pin, role)
    require(
        all(issue.controls_ok(report[k]["replay"]) for k in ("plain", "split", "extra")),
        "unverified identity",
    )
    run = event.trial(issue.RUN)
    refs, doc = direct.load(run, issue.FIT, issue.BASELINE)
    order, proof = event.products.menus()
    m = order[role][issue.POLICY]
    require(
        role in REFERENCE
        and report["owners"] == doc["reports"][role]["owners"] == proof["reports"][role]["owners"]
        and data.sha(m.sid) == report["rows"]
        and np.array_equal(
            outputs[trial.ZERO], refs[role][issue.POLICY][event.arms(run).index("independent")]
        ),
        "changed roster or anchor",
    )
    event.physical.validate(outputs, m.sid >= 0)
    anchor = run.root / f"{role}_grade.json"
    require(data.digest(anchor) == REFERENCE[role], "wrong reference")
    bank, layout, z, native = original.rank.open_all(role, *original.judge.closure()[role])
    require(data.sha(bank.ids) == report["owners"], "different raw owner order")
    labels = original.judge.labels(bank, layout, native)
    del bank, layout, native, z
    target = original.grade.target_slots(m, labels)
    rows = original.common.outcomes(dict(zip(trial.ARMS, m.scores[None] + outputs, strict=True)), m, target)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = original.common.intervals(role, labels.family, labels.cells, rr, contrasts())
    baseline = json.loads(anchor.read_bytes())
    require(
        baseline["pin"] == issue.BASELINE
        and baseline["family"] == data.sha(labels.family)
        and baseline["truth"] == data.sha(labels.truth_key)
        and baseline["owners"] == report["owners"]
        and abs(points["zero"] - baseline["prices"]["products.independent"]) < 1e-12,
        "changed original grade",
    )
    cells = {}
    for name, mask in labels.cells.items():
        if mask.any():
            cells[name] = original.common.summarize(dict(paired=rows["zero"], **rows), mask)
            del cells[name]["scores"]["paired"]
    return dict(
        role=role,
        pin=pin,
        grader=data.digest(__file__),
        protocol=data.digest(original.common.__file__),
        baseline=REFERENCE[role],
        owners=report["owners"],
        family=baseline["family"],
        truth=baseline["truth"],
        draws=8192,
        prices=points,
        contrasts=ci,
        details=cells,
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin")
    p.add_argument("role", choices=event.ROLES)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = assess(args.pin, args.role)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / f"{args.role}_grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(args.role, data.digest(path), result["usage"], result["scope"])
    print(result["prices"])
    print(result["contrasts"][trial.PRIMARY + " - zero"])
