"""Open only exposed signed outcomes for all shifted-chemistry prices together."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_bridge, path_archive
from scripts.discovery import observed_innovation_grade as previous
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import trajectory_shift_prices as issued
from scripts.discovery import trajectory_shift_probe_grade as probe
from scripts.discovery.refit_model_data import digest, require

PREVIOUS = {
    "history": "c49aee7184b4815d8867f06c87d3e609ed6135ed437e3ca3d72500608e245363",
    "prospective": "042b3df856c79a0840557faa31a223a2ac46cb1f6da7bd4393d8b772a647d64d",
}


def drawing_ids(fit):
    """Anonymous roster of distinct drawings ever offered, including all negatives."""
    trial = issued.issue.TRAIN
    desc = issued.event_fit.verify(trial, fit)["inputs"]
    doc, cols = fit_routes_bridge._manifest(desc["bridges"])
    require(doc["binding"]["menu"] == desc["menu"], "different FIT deployment")
    group, dtype, shape = cols["sid"]
    col = path_archive.Column(group, fit_routes_bridge.ISSUE / "sid", doc["files"]["sid"], dtype, shape)
    axis, _, identity = col.read()
    require(
        path_archive._identity(col.path.lstat()) == identity and axis[0] == -1 and np.all(np.diff(axis) > 0),
        "different FIT drawing axis",
    )
    return axis[1:], dict(menu=desc["menu"], bridges=desc["bridges"], sid=col.pin, n=len(axis) - 1)


def assess(role, pin):
    require(role in PREVIOUS, "unavailable role")
    material, proof = issued.load(pin)
    active = material.pop(role)
    del material
    sid, exposure = drawing_ids(proof["fit"])
    path = issued.prior.ROOT / (role + "_grade.json")
    require(path.absolute() == path.resolve() and digest(path) == PREVIOUS[role], "changed earlier result")
    earlier = json.loads(path.read_bytes())
    menus, scores, owners = active
    require(
        earlier["owner"] == owners
        and earlier["grade_pin"] == issued.ANCHOR
        and earlier["raw"] == issued.CONTROL,
        "different earlier population",
    )
    signature, labels, heavy, _ = previous.orders(role, active)
    slots, rows, losses = {}, {}, {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, labels)
        rows[p] = matched.common.outcomes(scores[p], m, slots[p])
        losses[p] = matched.audit.costs(m, scores[p], slots[p], rows[p])
    rr = {p + "." + k: v["rr"] for p, r in rows.items() for k, v in r.items()}
    points, ci = matched.common.intervals(role, labels.family, labels.cells, rr, issued.COMPARISONS)
    require(
        all(abs(points[p + ".scalar"] - earlier["prices"][p + ".scalar"]) < 1e-12 for p in menus),
        "different historical support or credit",
    )
    clear = labels.cells["outside" if role == "history" else "train_and_v13_clear"]
    m = menus["products"]
    mask = probe.questions(m, slots["products"], signature, sid, clear, heavy)
    transfer = probe.grade(m, scores["products"], mask, slots["products"], labels.family)
    # All same-formula contests reconstitute the corresponding part of the
    # conditional NLL when the answer lacks competitors exactly at zero.
    for key, z in transfer["group"]["formula"]["scores"].items():
        require(
            abs(z["nll"] * transfer["group"]["formula"]["n"] - losses["products"][key][0].sum()) < 1e-8,
            "inconsistent conditional likelihood",
        )
    cells = dict(labels.cells, heavy_pmz=heavy, other=~labels.cells["tims"])
    details = {}
    for k, use in cells.items():
        if not use.any():
            continue
        report = {}
        for p in menus:
            r = rows[p]
            per = matched.common.summarize({**r, "paired": r["scalar"]}, use)
            del per["scores"]["paired"]
            hit = use & r["scalar"]["match"]
            if hit.any():
                for name, (s, f) in losses[p].items():
                    per["scores"][name].update(structure=float(s[hit].mean()), formula=float(f[hit].mean()))
            report[p] = per
        details[k] = report
    intervals = {
        p: matched.objective.intervals(labels.family, rows[p]["scalar"]["match"], losses[p], issued.PAIRS)
        for p in menus
    }
    return dict(
        pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        reference=PREVIOUS[role],
        role=role,
        owners=owners,
        primary=issued.issue.PRIMARY,
        draws=8192,
        signature=previous.support.PINS,
        calibration=proof["coefficients"],
        prices=points,
        contrasts=ci,
        details=details,
        conditional=intervals,
        exposure=exposure,
        transfer=transfer,
        program=digest(__file__),
        allow_promotion=False,
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                probe,
                issued,
                fit_routes_bridge,
                path_archive,
                previous,
                previous.support,
                matched,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.round_grade,
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(PREVIOUS))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = assess(args.role, args.pin)
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(digest(path), report["prices"], report["scope"], report["usage"])
