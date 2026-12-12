"""Frozen, paired receiver audit with explicit unlabeled contact and chemistry controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.chem import ELEMENT_INDEX
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    challenge_grade,
    join_grade,
    join_issue,
    motif_lock,
    rel_bank,
    rel_issue,
    rel_reader_grade,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import motif_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

ARMS = ("structure", *issue.NAMES)
SLOTS = (challenge_grade.CONTROL, *issue.NAMES)
PAIRS = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]))


def release(pin, fit, ordered):
    lock = rotation_grade_issue.read_receipt(motif_lock.ROOT / "receipt.json", ordered)
    require(
        lock["issuer"] == lab.data.digest(motif_lock.__file__)
        and lock["fit"] == fit
        and lock["issue"] == pin
        and lock["shape"] == [2, 18038, 25]
        and lock["order"] == lab.data.digest(motif_lock.ROOT / "order.i32")
        and lock["allow_promotion"] is False
        and lock["evaluator"] == lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and lab.data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER,
        "changed exposure or evaluator",
    )
    current, proof = issue.tape(pin, fit)
    baseline, original = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        ref["fit"] == proof["adaptive_fit"]
        and ref["issued"] == proof["adaptive_issue"]
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["catalogue"] == proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and ref["evaluator"] == join_grade.GRADER
        and ref["verifier"] == join_grade.VERIFIER
        and ref["allow_promotion"] is proof["allow_promotion"] is False
        and all(proof[k] == original[k] for k in challenge_grade.AXES)
        and tuple(original["arms"]) == adaptive_grade.NEW
        and proof["adaptive_contract"] == original["contract"]
        and tuple(proof["arms"]) == issue.NAMES
        and tuple(ref["arms"]) == adaptive_grade.ARMS
        and proof["shape"] == [2, 88171434]
        and proof["fit"] != proof["adaptive_fit"],
        "different treatment or control",
    )
    return (
        rotation_grade_issue.Rows(baseline, current, (adaptive_grade.NEW.index("structure"),)),
        proof,
        ref,
        lock,
    )


def named(cells, reference):
    for row in cells.values():
        for field in ("scores", "ties"):
            if field in row:
                require(tuple(row[field]) == SLOTS, "changed slot labels")
                row[field] = dict(zip(ARMS, row[field].values(), strict=True))
        row["matched"] = {
            f"{name} - structure": row["matched"][f"{name} - {SLOTS[0]}"] for name in issue.NAMES
        }
    rotation_grade.verify_cells(reference, cells, ("structure",))
    rotation_grade.check_matches(PAIRS[:2], cells)
    return cells


def chemistry(comp):
    rich = comp[:, ELEMENT_INDEX["O"]] >= 4
    absent = comp[:, ELEMENT_INDEX["N"]] == 0
    return dict(oxygen_rich=rich, no_nitrogen=absent, both=rich & absent)


def summarize(family, values):
    require(len(family) == len(values) > 0 and values.shape[1:] == (3, 3), "wrong contrast")
    metrics = {k: values[:, :, j] for j, k in enumerate(lab.judge.METRICS)}
    effects = rotation_grade.contrast(ARMS, PAIRS, family, metrics, bootstrap=len(np.unique(family)) >= 2)
    means = {
        name: dict(zip(lab.judge.METRICS, values[:, j].mean(0).tolist(), strict=True))
        for j, name in enumerate(ARMS)
    }
    return dict(
        owners=len(values),
        families=len(np.unique(family)),
        scores=means,
        matched=effects,
        first=(values[:, :, 1] == 1).sum(0).tolist(),
        paid=(values[:, :, 0] > 0).sum(0).tolist(),
    )


def support(c, credit):
    fit = rel_issue.load_fit()
    source = fit.bits.bank
    ids, scans = np.unique(challenge_grade.panel_nested.Plan().rows(0)[:, 1], return_counts=True)
    require(np.array_equal(ids, c.bank.owners) and scans.sum() == 106004, "changed acquisition axis")
    formula = c.bank.formula[c.bank.group]
    slices = challenge_grade.training_slices(formula, source.formula, np.bincount(source.group), scans)
    fixed, extra = rel_reader_grade.rotation_rows(fit)
    addresses = rel_bank.sids(c.bank, c.answers)
    touched = (rel_reader_grade.contacts(addresses, fixed) > 0) | (
        rel_reader_grade.contacts(addresses, extra) > 0
    )
    found = addresses >= 0
    require(
        touched.sum() == 5003 and slices["unseen"].sum() == 2931 and not (touched & slices["unseen"]).any(),
        "changed rotation exposure or formula coverage",
    )
    sampled = found & ~slices["unseen"]
    masks = dict(
        all=np.ones(len(credit), bool),
        rotation=touched,
        no_rotation=~touched,
        moments_no_rotation=sampled & ~touched,
        moments=sampled,
        no_moments=found & slices["unseen"],
        **slices,
        **chemistry(formula),
    )
    return {k: summarize(c.family[m], credit[m]) for k, m in masks.items() if m.any()}


def run(pin, fit, ordered):
    rows, proof, ref, lock = release(pin, fit, ordered)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "different receiver")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    require(lab.data.sha(order[1:]) == lock["order"], "changed ordered identities")
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    out = dict(
        fit=fit,
        issued=pin,
        ordered=ordered,
        control=join_grade.REFERENCE,
        binding=proof,
        arms=ARMS,
        bootstrap=lab.judge.DRAWS,
        answers=catalogue_replay.ANSWER_SHA,
        cells=named(cells, ref["cells"]),
        exchange=dict(
            cells=named(exchange, ref["exchange"]["cells"]), stages=named(stages, ref["exchange"]["stages"])
        ),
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
    out["verification"] = verify_pair_decisions.verify(c, ARMS, rows, out)
    return order, counts, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("issue", "fit", "order"):
        parser.add_argument("--" + name, required=True)
    opts = parser.parse_args()
    root = issue.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, doc = run(opts.issue, opts.fit, opts.order)
        with TemporaryDirectory(dir=issue.ROOT) as tmp:
            stage = Path(tmp) / "grade"
            stage.mkdir()
            for name, arr in (("order", order), ("counts", counts)):
                path = stage / (name + ".i32")
                arr.tofile(path)
                require(lab.data.digest(path) == doc[name], "inconsistent grade")
            doc.update(process=usage.process(), scope=scope.report())
            (stage / "grade.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), usage.process(), scope.report())
    print(doc["support"]["all"])


if __name__ == "__main__":
    main()
