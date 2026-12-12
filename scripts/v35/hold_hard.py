"""Seal five anonymous hard-nominee fits, then grade by a fixed label-free ambiguity rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold_grid as grid
from scripts.v35 import hold, hold_controls, hold_judge
from scripts.v35 import hold_hard_checks as checks

ROOT = Path("data/tmp/v35_hold_hard_20261211")
FIT = Path("data/tmp/v35_hard_nominees_20261211/fit.json")
ISSUED = ROOT / "issued.json"
TAPE = ROOT / "issued.npz"
GRADE = ROOT / "grade.json"
ARMS = ("uniform", "gap", "stable", "placebo", "censored")
GRID_SHA = "c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698"
CONTROL_SHA = "a89468edd1aba3c098e38358feccab5c002212e90c24c6388f89f35212d84f8f"


def sources():
    from scripts.v33 import physical_correction_judge
    from scripts.v35 import hard_nominees

    return {
        p.name: digest(p)
        for p in (
            Path(__file__),
            Path(hold.__file__),
            Path(checks.__file__),
            Path(hold_judge.__file__),
            Path(hold_judge.comparison.__file__),
            Path(physical_correction_judge.__file__),
            Path(grid.__file__),
            Path(grid.grid.__file__),
            Path(hold.anonymous.__file__),
            Path(hard_nominees.__file__),
        )
    }


def issue(fit_sha):
    from scripts.v35 import hard_nominees

    require(not ISSUED.exists() and not TAPE.exists(), "scores already issued")
    binding = sources()
    model = hard_nominees.load(FIT, fit_sha)
    scores, proof = checks.apply(lambda *args: hard_nominees.predict(model, *args), ARMS, GRID_SHA)
    require(binding == sources() and digest(FIT) == fit_sha, "fit or scorer changed during issuance")
    ROOT.mkdir(exist_ok=True)
    with TAPE.open("xb") as out:
        np.savez(out, **{k: scores[k] for k in ARMS})
    return dict(
        fit=fit_sha,
        grid=GRID_SHA,
        controls=CONTROL_SHA,
        proof=proof,
        arms=ARMS,
        sources=binding,
        order="canonical",
        allow_promotion=False,
        tape=digest(TAPE),
    )


def cohort(start, pairs, raw):
    component, base = hold_judge.masks(start, pairs)
    gap = checks.gap(start, raw)
    hard = gap <= 1.0
    groups = dict(
        ambiguous=base["multi"] & hard,
        clear=base["multi"] & ~hard,
        clean_ambiguous=base["clean_multi"] & hard,
        **base,
    )
    require(
        groups["ambiguous"].any()
        and groups["clear"].any()
        and np.array_equal(groups["ambiguous"] | groups["clear"], groups["multi"]),
        "empty or missing severity",
    )
    return component, groups


def summarize(start, component, truth, partner, scores, groups):
    # Preserve the exact 37246 grader under a local treatment name.
    controls = {k: v for k, v in scores.items() if k != "stable"}
    require("full" not in controls, "reserved treatment label")
    cells = hold_judge.summarize(
        start, component, truth, partner, dict(controls, full=scores["stable"]), groups
    )
    for row in cells.values():
        row["scores"]["stable"] = row["scores"].pop("full")
        row["stable_minus"] = row.pop("full_minus")
    return cells


def grade(sha):
    require(not GRADE.exists(), "already graded")
    r = json.loads(checked(ISSUED, sha).read_bytes())
    require(
        r["grid"] == GRID_SHA
        and r["controls"] == CONTROL_SHA
        and digest(FIT) == r["fit"]
        and r["sources"] == sources()
        and r["order"] == "canonical"
        and not r["allow_promotion"]
        and tuple(r["arms"]) == ARMS,
        "wrong prediction lineage",
    )
    with np.load(checked(TAPE, r["tape"]), allow_pickle=False) as tape:
        require(tuple(tape.files) == ARMS, "wrong signed score columns")
        scores = {k: tape[k] for k in ARMS}
    checks.validate(scores, ARMS, 29448)
    reference = hold_controls.load(CONTROL_SHA, GRID_SHA)
    scores.update(raw=reference["raw"], complete_uniform_grid=reference["complete"])
    p, d = grid.plan()
    layout = hold._verified()
    require(
        all(grid.digest(d[k]) == layout[k] for k in ("start", "candidate", "ion_off"))
        and np.array_equal(d["owner"], np.repeat(np.arange(6408), np.diff(d["start"]))),
        "held scan, candidate or peak order changed",
    )
    component, groups = cohort(d["start"], p, reference["raw"])
    truth = np.flatnonzero(d["owner"] == d["candidate"])
    partner = np.flatnonzero((d["owner"] ^ 1) == d["candidate"])
    cells = summarize(d["start"], component, truth, partner, scores, groups)
    return dict(
        issued=sha,
        audit=hold_judge.comparison.AUDIT,
        metric="within-scan higher wins",
        states=["correct", "original_partner", "another", "tie"],
        transition_order="control row, stable column",
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("issue", "grade"))
    parser.add_argument("sha")
    args = parser.parse_args()
    run, path = (issue, ISSUED) if args.action == "issue" else (grade, GRADE)
    with Scope() as scope:
        result = run(args.sha)
    result.update(usage=process(), scope=scope.report())
    print(
        json.dumps(
            dict(
                sha=publish(path, result),
                proof=result.get("proof"),
                usage=result["usage"],
                scope=result["scope"],
            )
        )
    )
