"""Frozen endpoint tests for the two new ion transfer inputs at fixed competitors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    challenge_grade,
    join_grade,
    join_issue,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import round_grade as lab
from scripts.discovery import trajectory_grade as previous
from scripts.discovery import trajectory_tied_issue as issuer
from scripts.discovery.refit_model_data import require

ARMS = ("structure", *issuer.NAMES)
SLOTS = (challenge_grade.CONTROL, *issuer.NAMES)
PRIOR = "7cbaf2512838c05522bc443dce46335416b8e54e85675416f261cdab4a8a8ffc"


def release(pin, fit):
    require(
        lab.data.digest(previous.__file__) == PRIOR
        and lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and lab.data.digest(join_grade.__file__)
        == "81c9769eb2c94ea4832036819b0ca87014b0561f4082c81ae3632a107084f82b"
        and lab.data.digest(previous.rel_reader_grade.__file__)
        == "4cee1ab7a6e2d27c8ffcf45e6e6a42ca77e06629647ce9a2378e522e44398735"
        and lab.data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER,
        "changed comparison protocol",
    )
    current, proof = issuer.tape(pin, fit)
    baseline, old = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        ref["fit"] == proof["adaptive_fit"]
        and ref["issued"] == proof["adaptive_issue"]
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["catalogue"] == proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and ref["evaluator"] == join_grade.GRADER
        and ref["verifier"] == join_grade.VERIFIER
        and ref["allow_promotion"] is False
        and all(proof[k] == old[k] for k in challenge_grade.AXES)
        and tuple(old["arms"]) == adaptive_grade.NEW
        and proof["adaptive_contract"] == old["contract"]
        and tuple(proof["arms"]) == issuer.NAMES
        and tuple(ref["arms"]) == adaptive_grade.ARMS
        and proof["shape"] == [3, 88171434]
        and proof["allow_promotion"] is False
        and proof["fit"] != proof["adaptive_fit"],
        "different role or comparator",
    )
    return rotation_grade_issue.Rows(baseline, current, (adaptive_grade.NEW.index("structure"),)), proof, ref


def factors(scores):
    """Published numerical helper has fixed positional labels. Rebind exactly those seven contrasts."""
    require(tuple(scores) == tuple(previous.DELTA), "wrong set of factorial contrasts")
    translate = dict(zip(previous.ARMS, ARMS, strict=True))
    return {
        key if key == "interaction" else " - ".join(translate[x] for x in key.split(" - ")): item
        for key, item in scores.items()
    }


def align(cells, ref, slots=SLOTS):
    for item in cells.values():
        for k in ("scores", "ties"):
            if k in item:
                require(tuple(item[k]) == slots, "different comparison order")
                item[k] = dict(zip(ARMS, item[k].values(), strict=True))
        pairs = tuple(f"{k} - {slots[0]}" for k in slots[1:])
        require(tuple(item["matched"]) == pairs, "different matched positions")
        item["matched"] = {
            f"{k} - structure": item["matched"][tag] for k, tag in zip(issuer.NAMES, pairs, strict=True)
        }
    rotation_grade.verify_cells(ref, cells, ("structure",))
    rotation_grade.check_matches(tuple((n, "structure") for n in issuer.NAMES), cells)
    return cells


def run(pin, fit):
    rows, proof, ref = release(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "wrong receiver")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    support = previous.support(c, credit)
    for values in support.values():
        require(tuple(values["scores"]) == previous.ARMS, "changed contact order")
        values["scores"] = dict(zip(ARMS, values["scores"].values(), strict=True))
        values["effects"] = factors(values["effects"])
    report = dict(
        fit=fit,
        issued=pin,
        control=join_grade.REFERENCE,
        binding=proof,
        arms=ARMS,
        bootstrap=lab.judge.DRAWS,
        answers=catalogue_replay.ANSWER_SHA,
        effects={k: factors(values) for k, values in previous.primary(c.family, credit).items()},
        cells=align(cells, ref["cells"]),
        exchange=dict(
            cells=align(exchange, ref["exchange"]["cells"]),
            stages=align(stages, ref["exchange"]["stages"]),
        ),
        objective=align(join_grade.support(c, credit), ref["objective"], slots=join_grade.SLOTS),
        support=support,
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=list(order.shape), counts=list(counts.shape)),
        evaluator=lab.data.digest(__file__),
        verifier=join_grade.VERIFIER,
        parent=PRIOR,
        allow_promotion=False,
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, rows, report)
    return order, counts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    target = issuer.ROOT / "grade"
    require(not target.exists() and not target.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
        with TemporaryDirectory(dir=issuer.ROOT) as tmp:
            stage = Path(tmp) / "grade"
            stage.mkdir()
            for key, payload in (("order", order), ("counts", counts)):
                path = stage / f"{key}.i32"
                payload.tofile(path)
                require(lab.data.digest(path) == report[key], "changed payload")
            report.update(process=usage.process(), scope=scope.report())
            (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stage.rename(target)
    print("Grade", lab.data.digest(target / "grade.json"), report["process"], scope.report())
    print(report["cells"]["all"]["scores"], report["effects"]["rr25"])


if __name__ == "__main__":
    main()
