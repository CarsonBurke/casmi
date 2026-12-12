"""Paired intervention contrasts on sealed endpoint tapes, with full denominator."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require


def compare(primary, controls):
    menu, original, valid = primary
    tape, scores, mask = controls
    require(
        menu.identity() == tape.identity()
        and np.array_equal(mask, valid)
        and np.array_equal(mask, menu.valid),
        "intervention and primary differ",
    )
    role = menu.role
    ref = grade.historical(menu) if role == "w1" else grade.product(menu)
    groups = menu.groups if ref.member is None else 2 * menu.groups + ref.member
    rows = {}
    pairs = []
    for name, score in (
        ("intact", original["joint"]),
        ("count", scores["joint"]),
        ("swapped", scores["ion"]),
        ("erased", scores["atom"]),
    ):
        fused = grade.reprice(groups, ref.scores, 0.25 * score.astype(np.float64), valid)
        rows[name] = grade.outcomes(ref, menu.groups, score, valid)
        rows[name + "_added"] = grade.outcomes(ref, menu.groups, fused, valid)
        if name != "intact":
            pairs.extend([("intact", name), ("intact_added", name + "_added")])
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = common.intervals("history" if role == "w1" else role, ref.family, ref.cells, rr, pairs)
    return dict(points=points, ci=ci, nll={k: v["nll"] for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("main")
    parser.add_argument("controls")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    run = "grounded" if args.production else "endpoint"
    with usage.Scope() as scope, threadpool_limits(limits=1):
        arms = issue.load(run, args.main)
        tests = issue.load(run + "_controls", args.controls)
        primary = json.loads((issue.directory(run) / "receipt.json").read_bytes())["proof"]
        proof = json.loads((issue.directory(run + "_controls") / "receipt.json").read_bytes())["proof"]
        require(
            proof == dict(primary, main=args.main, arms=dict(atom="erased", ion="swapped", joint="count")),
            "different assignment or checkpoint",
        )
        result = {role: compare(arms[role], tests[role]) for role in arms}
    issue.inputs.archive.publish(
        issue.directory(run + "_controls") / "grade.json",
        scope,
        pins=vars(args),
        reports=result,
        code=digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )
