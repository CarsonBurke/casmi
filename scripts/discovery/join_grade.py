"""Matched changes to Structure supervision on the complete TRAIN development catalogue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    challenge_grade,
    isomer_support,
    panel_nested,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import join_issue as issuer
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

REFERENCE = "7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755"
GRADER = "85fe68c60e52295da782570aad47754042d32888bd5dd89e1211b6f48d18b5e0"
VERIFIER = "74b9ddbdfc02638a7eff01d75616f19e85c836eb6fba56f56ecb8ab4f9267582"
CONTROL = "structure"
NEW = ("decoy", "transfer", "both")
ARMS = (CONTROL, *NEW)
# These frozen numerical helpers require a fixed name for column zero. They
# consume only arrays. Keep that internal argument separate from the tape roster.
SLOTS = (challenge_grade.CONTROL, *NEW)


def check_issue(fit, current, previous, counterjoin):
    require(
        current["fit"] == fit != previous["fit"]
        and current["adaptive_fit"] == previous["fit"] == issuer.ADAPTIVE_FIT
        and current["adaptive_issue"] == issuer.ADAPTIVE_ISSUE
        and current["adaptive_contract"] == previous["contract"]
        and current["counterjoin"] == counterjoin
        and current["catalogue"] == catalogue_replay.RECEIPT_SHA
        and current["allow_promotion"] is previous["allow_promotion"] is False
        and tuple(previous["arms"]) == adaptive_grade.NEW
        and previous["shape"] == [5, 88171434]
        and previous["projections"][CONTROL] == current["observations"] == "original"
        and previous["latent"][CONTROL] == 1024
        and tuple(current["arms"]) == NEW
        and current["shape"] == [len(NEW), 88171434]
        and current["projections"] == dict.fromkeys(NEW, "original")
        and current["latent"] == dict.fromkeys(NEW, 1024)
        and all(current[k] == previous[k] for k in challenge_grade.AXES),
        "changed training, scoring or comparison axes",
    )


def scores(pin, fit):
    from scripts.discovery import counterjoin

    require(
        lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == GRADER
        and lab.data.digest(verify_pair_decisions.__file__) == VERIFIER,
        "changed grade contract",
    )
    current, proof = issuer.tape(pin, fit)
    previous = rotation_grade_issue.read_receipt(adaptive_issue.ISSUE / "scores.json", issuer.ADAPTIVE_ISSUE)[
        "binding"
    ]
    check_issue(fit, proof, previous, counterjoin.RECEIPT_SHA)
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", REFERENCE)
    require(
        ref["fit"] == issuer.ADAPTIVE_FIT
        and ref["issued"] == issuer.ADAPTIVE_ISSUE
        and tuple(ref["arms"]) == adaptive_grade.ARMS
        and ref["evaluator"] == GRADER
        and ref["verifier"] == VERIFIER
        and ref["catalogue"] == catalogue_replay.RECEIPT_SHA
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["allow_promotion"] is False,
        "wrong Structure control",
    )
    old = rotation_grade_issue.fixed.open_prices(adaptive_issue.ISSUE, issuer.ADAPTIVE_ISSUE, previous)
    return rotation_grade_issue.Rows(old, current, (previous["arms"].index(CONTROL),)), proof, ref


def verify_control(root, reference, order, counts):
    """The prior compact grade also contains tower, shifting Structure one slot."""
    column = reference["arms"].index(CONTROL)
    for name, actual, axis in (("order", order, 0), ("counts", counts, 2)):
        shape = list(actual.shape)
        shape[axis] = len(reference["arms"])
        path = root / f"{name}.i32"
        require(
            reference["payload_shapes"][name] == shape
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == 4 * np.prod(shape)
            and lab.data.digest(path) == reference[name],
            "bad Structure payload",
        )
        archived = np.memmap(path, mode="r", dtype="<i4", shape=tuple(shape))
        require(np.array_equal(actual.take(0, axis), archived.take(column, axis)), "changed Structure ranks")


def bind(cells, reference):
    """Translate positional output keys only, then verify every control value."""
    for row in cells.values():
        for field in ("scores", "ties"):
            if field in row:
                require(tuple(row[field]) == SLOTS, "unknown slot")
                row[field] = dict(zip(ARMS, row[field].values(), strict=True))
        contrasts = row["matched"]
        require(tuple(contrasts) == tuple(f"{k} - {SLOTS[0]}" for k in NEW), "different contrasts")
        row["matched"] = {f"{k} - {CONTROL}": contrasts[f"{k} - {SLOTS[0]}"] for k in NEW}
    rotation_grade.verify_cells(reference, cells, (CONTROL,))
    rotation_grade.check_matches(tuple((k, CONTROL) for k in NEW), cells)
    return cells


def support(c, credit):
    plan = panel_nested.Plan()
    owners, scans = np.unique(plan.rows(0)[:, 1], return_counts=True)
    require(plan.sha256 == lab.data.PLAN and np.array_equal(owners, c.bank.owners), "changed scan axis")
    meta = lab.prior.entry(isomer_support.RELEASE, isomer_support.RECEIPT_SHA)
    path = isomer_support.ROOT / "layout.npz"
    require(meta["layout"] == lab.data.digest(path) and meta["teacher"] == [0], "changed fit support")
    with np.load(path, allow_pickle=False) as source:
        masks = challenge_grade.training_slices(
            c.bank.formula[c.bank.group],
            source["formula"],
            np.bincount(source["group"]),
            scans,
        )
    return {
        name: challenge_grade.summarize(
            SLOTS, c.family[use], {k: credit[use, :, j] for j, k in enumerate(lab.judge.METRICS)}
        )
        for name, use in masks.items()
    }


def run(pin, fit):
    rows, proof, ref = scores(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "changed roster")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    opportunity = {
        str(cut): challenge_grade.summarize(
            SLOTS, c.family, challenge_grade.opportunity(c.answers, counts[0], restricted[:, i], credit)
        )
        for i, cut in enumerate(lab.prior.THRESHOLDS)
    }
    objective = support(c, credit)
    report = dict(
        issued=pin,
        fit=fit,
        reference=REFERENCE,
        control=CONTROL,
        arms=ARMS,
        catalogue=c.bank.sha256,
        answers=catalogue_replay.ANSWER_SHA,
        controls=lab.judge.CONTROL,
        exchange_reference=lab.EXCHANGE,
        rotation=proof["rotation"],
        counterjoin=proof["counterjoin"],
        projections=proof["projections"],
        latent=proof["latent"],
        bootstrap_draws=lab.judge.DRAWS,
        simultaneous="max absolute standardized change across treatments per metric and subset",
        cells=bind(cells, ref["cells"]),
        opportunity=bind(opportunity, ref["opportunity"]),
        objective=bind(objective, ref["objective"]),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        exchange=dict(
            cells=bind(exchange, ref["exchange"]["cells"]), stages=bind(stages, ref["exchange"]["stages"])
        ),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=lab.data.digest(__file__),
        verifier=VERIFIER,
        allow_promotion=False,
        scope_note="Adaptively chosen on TRAIN with supplied formulas, 446 catalogue misses.",
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, rows, report)
    issuer.open_bank()
    return order, counts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    root = issuer.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "already judged")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
    report.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=root.parent, prefix=".grade-") as tmp:
        stage = Path(tmp)
        for key, value in (("order", order), ("counts", counts)):
            path = stage / f"{key}.i32"
            value.tofile(path)
            require(lab.data.digest(path) == report[key], "grade payload drift")
        (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])
    for name, metrics in report["cells"]["all"]["matched"].items():
        print(name, metrics["rr25"])


if __name__ == "__main__":
    main()
