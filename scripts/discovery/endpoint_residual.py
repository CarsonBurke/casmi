"""Hold established scores fixed and add only the endpoint association."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def compare(primary, controls):
    menu, original, valid = primary
    tape, scores, mask = controls
    require(
        menu.identity() == tape.identity()
        and np.array_equal(mask, valid)
        and np.array_equal(mask, menu.valid),
        "unmatched decision axes",
    )
    role = menu.role
    ref = grade.historical(menu) if role == "w1" else grade.product(menu)
    groups = menu.groups if ref.member is None else 2 * menu.groups + ref.member
    rows = {"base": grade.outcomes(ref, menu.groups, ref.scores, valid)}
    alternatives = dict(
        count=scores["joint"], swapped=scores["ion"], erased=scores["atom"], global_match=original["ion"]
    )
    for name, control in alternatives.items():
        change = 0.25 * (original["joint"].astype(np.float64) - control)
        fused = grade.reprice(groups, ref.scores, change, valid)
        rows[name] = grade.outcomes(ref, menu.groups, fused, valid)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = common.intervals(
        "history" if role == "w1" else role,
        ref.family,
        ref.cells,
        rr,
        [(name, "base") for name in alternatives],
    )
    require(abs(points["base"] - ref.expected) < 1e-12, "changed control")
    return dict(points=points, ci=ci, nll={k: v["nll"] for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=("endpoint", "grounded"))
    parser.add_argument("main")
    parser.add_argument("controls")
    args = parser.parse_args()
    run = args.run
    with usage.Scope() as scope, threadpool_limits(limits=1):
        path = issue.directory(run + "_controls")
        primary = read_receipt(issue.directory(run) / "receipt.json", args.main)["proof"]
        proof = read_receipt(path / "receipt.json", args.controls)["proof"]
        require(
            proof == dict(primary, main=args.main, arms=dict(atom="erased", ion="swapped", joint="count")),
            "unmatched model",
        )
        arms = issue.load(run, args.main)
        tests = issue.load(run + "_controls", args.controls)
        result = {role: compare(arms[role], tests[role]) for role in arms}
    print(json.dumps({r: t["ci"]["count - base"] for r, t in result.items()}))
    issue.inputs.archive.publish(
        path / "residual.json",
        scope,
        pins=vars(args),
        reports=result,
        code=digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )
