"""Paired TRAIN comparisons against the separately issued tower control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    challenge_grade,
    challenge_issue,
    isomer_support,
    panel_nested,
    rotation_grade,
    rotation_grade_issue,
    rotation_support,
    verify_pair_decisions,
)
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

CONTROL = "tower"
NEW = ("recurrence", "replay", "wide", "structure", "adaptive")
ARMS = (CONTROL, *NEW)
PAIRS = tuple((name, CONTROL) for name in NEW)
PROJECTIONS = {k: "recurrence" if k in ("recurrence", "adaptive") else "original" for k in NEW}
LATENT = {k: 1024 if k in ("structure", "adaptive") else 256 for k in NEW}
REFERENCE = "138cfb968b4b0a8c81efad0b43373eab776f394aa2980e1fa96436f577a97f28"
GRADER = "4e4607d2bd33a1c1380e265e449ef3c02d89a68bcbdecdee7359a07d4ca14a94"


def check_issue(fit, current, previous, inputs):
    require(
        current["fit"] == fit
        and fit not in (verify_pair_decisions.FIT, challenge_grade.FIT)
        and current["challenge_fit"] == previous["fit"] == verify_pair_decisions.FIT
        and current["challenge_issue"] == verify_pair_decisions.ISSUE
        and current["rotation_fit"] == previous["rotation_fit"] == challenge_grade.FIT
        and current["rotation_issue"] == previous["rotation_issue"] == challenge_grade.ISSUE
        and current["catalogue"] == catalogue_replay.RECEIPT_SHA
        and current["support"] == isomer_support.RECEIPT_SHA
        and current["rotation"] == rotation_support.RECEIPT_SHA
        and current["allow_promotion"] is previous["allow_promotion"] is False
        and current["shape"] == previous["shape"] == [5, 88171434]
        and tuple(previous["arms"]) == challenge_grade.NEW
        and previous["observations"] == "original"
        and tuple(current["arms"]) == NEW
        and current["observations"] == inputs
        and current["projections"] == PROJECTIONS
        and current["latent"] == LATENT
        and all(current[k] == previous[k] for k in challenge_grade.AXES),
        "changed challenge control, projection or treatment axes",
    )


def scores(pin, fit):
    from scripts.discovery import adaptive_issue as issuer
    from scripts.discovery import recurrence_spectra as recurrent

    require(
        tuple(issuer.arms()) == NEW
        and lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == GRADER,
        "different grade contract",
    )
    current, proof = issuer.tape(pin, fit)
    parent = rotation_grade_issue.read_receipt(
        challenge_issue.ISSUE / "scores.json", verify_pair_decisions.ISSUE
    )["binding"]
    inputs = dict(
        fit=recurrent.FIT,
        receiver=recurrent.RECEIVER,
        width=recurrent.WIDTH,
        reader=lab.data.digest(recurrent.__file__),
    )
    check_issue(fit, proof, parent, inputs)
    control = rotation_grade_issue.fixed.open_prices(
        challenge_issue.ISSUE, verify_pair_decisions.ISSUE, parent
    )
    reference = lab.prior.entry(challenge_issue.ROOT / "grade/grade.json", REFERENCE)
    require(
        reference["issued"] == verify_pair_decisions.ISSUE
        and reference["fit"] == verify_pair_decisions.FIT
        and reference["reference"] == challenge_grade.REFERENCE
        and reference["arms"] == list(challenge_grade.ARMS)
        and reference["evaluator"] == GRADER
        and reference["answers"] == catalogue_replay.ANSWER_SHA
        and reference["catalogue"] == catalogue_replay.RECEIPT_SHA
        and reference["allow_promotion"] is False,
        "different parent grade",
    )
    idx = tuple(parent["arms"]).index(CONTROL)
    return rotation_grade_issue.Rows(control, current, (idx,)), reference, inputs


def verify_control(root, reference, order, counts):
    # The control has a different row number in the issuer and the prior judge.
    column = tuple(reference["arms"]).index(CONTROL)
    for name, block, axis in (("order", order, 0), ("counts", counts, 2)):
        path = root / f"{name}.i32"
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == block.nbytes
            and lab.data.digest(path) == reference[name]
            and reference["payload_shapes"][name] == list(block.shape),
            "wrong parent payload",
        )
        archived = np.memmap(path, mode="r", dtype="<i4", shape=block.shape)
        require(
            np.array_equal(archived.take(column, axis=axis), block.take(0, axis=axis)),
            "changed tower control",
        )


def summarize(family, metrics, previous, *, bootstrap=True):
    require(
        metrics.keys() == previous["scores"][CONTROL].keys()
        and all(v.shape == (len(family), len(ARMS)) and np.isfinite(v).all() for v in metrics.values()),
        "changed metric support",
    )
    means = {
        arm: {k: float(v[:, i].mean(dtype=np.float64)) for k, v in metrics.items()}
        for i, arm in enumerate(ARMS)
    }
    baseline = previous["scores"][CONTROL]
    require(all(abs(means[CONTROL][k] - baseline[k]) < 1e-12 for k in metrics), "different tower outcome")
    old = previous["scores"][challenge_grade.CONTROL]
    result = dict(
        owners=len(family),
        families=len(np.unique(family)),
        scores=means,
        matched=rotation_grade.contrast(ARMS, PAIRS, family, metrics, bootstrap=bootstrap),
        delta_vs_rot_pair={arm: {k: v - old[k] for k, v in row.items()} for arm, row in means.items()},
    )
    rotation_grade.check_matches(PAIRS, {"cell": result})
    return result


def owners(c, counts, uniform, nearest, restricted, reference):
    credit, placebo = (lab.frozen.credit(*arr.reshape(-1, 2).T).reshape(*arr.shape[:2], 3) for arr in counts)
    found = c.answers >= 0
    require(
        (credit[~found] == 0).all() and (~found).sum() == 446 and len(found) == 18038, "wrong miss credit"
    )
    width = np.diff(c.layout.scores)
    group = c.bank.group
    cells = {}
    for key, use in {
        "all": width > 0,
        "covered": found,
        "trial_population": np.bincount(group)[group] > 1,
        "close": c.edges.best >= lab.prior.THRESHOLDS[0],
        "very_close": c.edges.best >= lab.prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }.items():
        measures = {k: credit[use, :, i] for i, k in enumerate(lab.judge.METRICS)}
        if key in ("close", "very_close"):
            pieces = lab.prior.near.parts(
                nearest[use], counts[0, use], restricted[use, int(key == "very_close")]
            )
            require(np.array_equal(pieces.pop("all"), measures["rr25"]), "inconsistent nearest loss")
            measures.update(pieces)
        if key == "trial_population":
            measures.update(
                rotated=placebo[use, :, 0], uniform=uniform[use], excess=measures["rr25"] - uniform[use]
            )
        row = summarize(c.family[use], measures, reference[key])
        row.update(
            matches=int(found[use].sum()),
            ties=dict(zip(ARMS, (counts[0, use, :, 1] > 0).sum(0).tolist(), strict=True)),
        )
        cells[key] = row
    rotation_grade.verify_cells(reference, cells, (CONTROL,))
    return cells, credit


def objective_slices(c, credit, reference):
    plan = panel_nested.Plan()
    ids, scans = np.unique(plan.rows(0)[:, 1], return_counts=True)
    require(plan.sha256 == lab.data.PLAN and np.array_equal(ids, c.bank.owners), "changed acquisition axis")
    meta = lab.prior.entry(isomer_support.RELEASE, isomer_support.RECEIPT_SHA)
    path = isomer_support.ROOT / "layout.npz"
    require(meta["layout"] == lab.data.digest(path) and meta["teacher"] == [0], "changed fit inventory")
    with np.load(path, allow_pickle=False) as source:
        masks = challenge_grade.training_slices(
            c.bank.formula[c.bank.group], source["formula"], np.bincount(source["group"]), scans
        )
    cells = {
        name: summarize(
            c.family[use], {k: credit[use, :, i] for i, k in enumerate(lab.judge.METRICS)}, reference[name]
        )
        for name, use in masks.items()
    }
    rotation_grade.verify_cells(reference, cells, (CONTROL,))
    return cells


def reciprocal(measurements, family, endpoints, subsets, credit, reference):
    aa, ab, bb, ba = measurements.astype(float, copy=False)
    u, v = aa - ab, bb - ba
    both, same = (u > 0) & (v > 0), u * v < 0
    full = (credit[endpoints, :, 1] == 1).all(1)
    require((~full | both).all(), "wrong sole first")
    assigned = lab.exchange.credit(u, v)
    metrics = dict(
        assigned=assigned,
        both=both.astype(float),
        same=same.astype(float),
        positive_same=(same & (u + v > 0)).astype(float),
        directional=0.5 * ((u > 0).astype(float) + (v > 0)),
    )
    extra = dict(
        full_both=full.astype(float),
        blocked=(both & ~full).astype(float),
        pair_shortfall=assigned - both,
        endpoint_rr=credit[endpoints, :, 0].mean(axis=1),
    )
    state = np.select([full, both, assigned == 1, assigned == 0.5], [4, 3, 2, 1], default=0)
    cells, stages = {}, {}
    for name, use in subsets.items():
        group = lab.exchange.component_labels(family[use])
        eff = len(group) ** 2 / float(np.square(np.bincount(group)).sum())
        row = summarize(
            group, {k: v[use] for k, v in metrics.items()}, reference["cells"][name], bootstrap=eff >= 20
        )
        row.update(pairs=row.pop("owners"), components=row.pop("families"))
        row.update(owners=len(np.unique(endpoints[use])), effective=eff)
        cells[name] = row
        prior = reference["stages"][name]
        detail = summarize(group, {k: v[use] for k, v in extra.items()}, prior, bootstrap=eff >= 20)
        detail["transitions"] = challenge_grade.transitions(
            state[use], prior["transitions"]["labels"], full[use].astype(float), ARMS
        )
        stages[name] = detail
    rotation_grade.verify_cells(reference["cells"], cells, (CONTROL,))
    rotation_grade.verify_cells(reference["stages"], stages, (CONTROL,))
    return dict(cells=cells, stages=stages)


def run(pin, fit):
    from scripts.discovery import adaptive_issue as issuer

    tape, reference, projection = scores(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    slots, family, endpoints, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, measurements = lab.reduce_rows(c, ARMS, tape, slots)
    verify_control(challenge_issue.ROOT / "grade", reference, order, counts)
    cells, credit = owners(c, counts, uniform, nearest, restricted, reference["cells"])
    bounds = {
        str(cut): summarize(
            c.family,
            challenge_grade.opportunity(c.answers, counts[0], restricted[:, i], credit),
            reference["opportunity"][str(cut)],
        )
        for i, cut in enumerate(lab.prior.THRESHOLDS)
    }
    rotation_grade.verify_cells(reference["opportunity"], bounds, (CONTROL,))
    report = dict(
        issued=pin,
        fit=fit,
        reference=REFERENCE,
        control=CONTROL,
        arms=ARMS,
        comparison="All five changes vs tower. Differences vs rot_pair are descriptive only.",
        catalogue=c.bank.sha256,
        answers=catalogue_replay.ANSWER_SHA,
        rotation=rotation_support.RECEIPT_SHA,
        controls=lab.judge.CONTROL,
        exchange_reference=lab.EXCHANGE,
        inputs=projection,
        projections=PROJECTIONS,
        latent=LATENT,
        bootstrap_draws=lab.judge.DRAWS,
        simultaneous="max absolute standardized change across arms per metric and subset",
        cells=cells,
        opportunity=bounds,
        objective=objective_slices(c, credit, reference["objective"]),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        exchange=reciprocal(measurements, family, endpoints, subsets, credit, reference["exchange"]),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=lab.data.digest(__file__),
        verifier=lab.data.digest(verify_pair_decisions.__file__),
        allow_promotion=False,
        scope_note="Adaptively chosen on TRAIN with supplied formulas, 446 catalogue misses.",
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, tape, report)
    issuer.open_bank()
    return order, counts, report


def main():
    from scripts.discovery import adaptive_issue as issuer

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
            path = stage / (key + ".i32")
            value.tofile(path)
            require(lab.data.digest(path) == report[key], "compact grade drift")
        (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])
    for key, result in report["cells"]["all"]["matched"].items():
        print(key, result["rr25"])


if __name__ == "__main__":
    main()
