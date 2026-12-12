"""Independent paired grade on every signed TRAIN catalogue position."""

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
    join_grade,
    join_issue,
    rel_bank,
    rel_issue,
    rel_reader_grade,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import round_grade as lab
from scripts.discovery import trajectory_issue as issue
from scripts.discovery.refit_model_data import require

ARMS = ("structure", *issue.NAMES)
SLOTS = (challenge_grade.CONTROL, *issue.NAMES)
DELTA = {
    "support - structure": (-1, 1, 0, 0),
    "polar - structure": (-1, 0, 1, 0),
    "joint - structure": (-1, 0, 0, 1),
    "polar - support": (0, -1, 1, 0),
    "joint - support": (0, -1, 0, 1),
    "joint - polar": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def release(pin, fit):
    require(
        lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and lab.data.digest(join_grade.__file__)
        == "b18862665ded42672c8d7ac5c607506b84997312953ce7f72bde44e7c81deca4"
        and lab.data.digest(rel_reader_grade.__file__)
        == "4cee1ab7a6e2d27c8ffcf45e6e6a42ca77e06629647ce9a2378e522e44398735"
        and lab.data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER,
        "changed comparison protocol",
    )
    current, proof = issue.tape(pin, fit)
    baseline, previous = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        ref["fit"] == proof["adaptive_fit"]
        and ref["issued"] == proof["adaptive_issue"]
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["catalogue"] == proof["catalogue"]
        and proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and ref["evaluator"] == join_grade.GRADER
        and ref["verifier"] == join_grade.VERIFIER
        and ref["allow_promotion"] is False
        and all(proof[k] == previous[k] for k in challenge_grade.AXES)
        and tuple(previous["arms"]) == adaptive_grade.NEW
        and proof["adaptive_contract"] == previous["contract"]
        and tuple(proof["arms"]) == issue.NAMES
        and tuple(ref["arms"]) == adaptive_grade.ARMS
        and proof["shape"] == [3, 88171434]
        and proof["allow_promotion"] is False
        and proof["fit"] != proof["adaptive_fit"],
        "wrong role or comparator",
    )
    return rotation_grade_issue.Rows(baseline, current, (adaptive_grade.NEW.index("structure"),)), proof, ref


def named(cells, reference):
    """The comparison helper has a fixed internal placeholder for column zero."""
    for item in cells.values():
        for key in ("scores", "ties"):
            if key in item:
                require(tuple(item[key]) == SLOTS, "changed arm order")
                item[key] = dict(zip(ARMS, item[key].values(), strict=True))
        item["matched"] = {
            f"{name} - structure": item["matched"][f"{name} - {SLOTS[0]}"] for name in issue.NAMES
        }
    rotation_grade.verify_cells(reference, cells, ("structure",))
    rotation_grade.check_matches(tuple((n, "structure") for n in issue.NAMES), cells)
    return cells


def primary(family, values, *, draws=lab.judge.DRAWS):
    require(
        ARMS == ("structure", "support", "polar", "joint")
        and values.shape == (len(family), 4, 3)
        and np.isfinite(values).all(),
        "wrong credit axes",
    )
    changes = np.asarray(list(DELTA.values()), float) @ values
    point, bands = lab.intervals(family, changes, draws=draws)
    estimates = changes.mean(0)
    return {
        key: {
            effect: dict(
                delta=float(estimates[i, j]),
                bootstrap95=point[i, j].tolist(),
                simultaneous95=bands[i, j].tolist(),
            )
            for i, effect in enumerate(DELTA)
        }
        for j, key in enumerate(lab.judge.METRICS)
    }


def support(c, credit):
    fit = rel_issue.load_fit()
    addresses = rel_bank.sids(c.bank, c.answers)
    fixed, extra = rel_reader_grade.rotation_rows(fit)
    neg = (rel_reader_grade.contacts(addresses, fixed) > 0) | (
        rel_reader_grade.contacts(addresses, extra) > 0
    )
    require(neg.sum() == 5003 and (c.answers[neg] >= 0).all(), "changed rotation exposure")
    strata = {"rotation": neg, "never": (c.answers >= 0) & ~neg}
    return {
        key: dict(
            n=int(use.sum()),
            scores=dict(zip(ARMS, credit[use, :, 0].mean(0).tolist(), strict=True)),
            effects=primary(c.family[use], credit[use])["rr25"],
        )
        for key, use in strata.items()
    }


def run(pin, fit):
    rows, proof, ref = release(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "wrong development population")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    results = dict(
        fit=fit,
        issued=pin,
        control=join_grade.REFERENCE,
        binding=proof,
        arms=ARMS,
        bootstrap=lab.judge.DRAWS,
        answers=catalogue_replay.ANSWER_SHA,
        effects=primary(c.family, credit),
        cells=named(cells, ref["cells"]),
        exchange=dict(
            cells=named(exchange, ref["exchange"]["cells"]), stages=named(stages, ref["exchange"]["stages"])
        ),
        objective=join_grade.support(c, credit),
        support=support(c, credit),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=list(order.shape), counts=list(counts.shape)),
        evaluator=lab.data.digest(__file__),
        verifier=join_grade.VERIFIER,
        rotation_reader=lab.data.digest(rel_reader_grade.__file__),
        allow_promotion=False,
    )
    # join_grade uses its own slot labels in this one repeated objective read.
    for item in results["objective"].values():
        item["scores"] = dict(zip(SLOTS, item["scores"].values(), strict=True))
        item["matched"] = dict(
            zip((f"{k} - {SLOTS[0]}" for k in SLOTS[1:]), item["matched"].values(), strict=True)
        )
    named(results["objective"], ref["objective"])
    results["verification"] = verify_pair_decisions.verify(c, ARMS, rows, results)
    return order, counts, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    target = issue.ROOT / "grade"
    require(not target.exists() and not target.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
        with TemporaryDirectory(dir=issue.ROOT) as tmp:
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
