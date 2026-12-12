"""A paired 2x2 TRAIN comparison of fragment resolution and Morgan-2 supervision."""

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
    join_grade,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import mass_issue as issuer
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

JUDGE = "b18862665ded42672c8d7ac5c607506b84997312953ce7f72bde44e7c81deca4"
CONTROL = "structure"
NEW = ("mass", "anchor", "joint")
ARMS = (CONTROL, *NEW)
SLOTS = (challenge_grade.CONTROL, *NEW)
PROJECTIONS = dict(mass="mass", anchor="original", joint="mass")
# Linear contrasts of already-judged owner credit in ARMS order, never prices.
EFFECTS = {
    "mass - structure": (-1, 1, 0, 0),
    "anchor - structure": (-1, 0, 1, 0),
    "joint - structure": (-1, 0, 0, 1),
    "joint - anchor": (0, 0, -1, 1),
    "joint - mass": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def check_issue(fit, proof, previous, releases):
    require(
        proof["fit"] == fit != previous["fit"]
        and proof["adaptive_fit"] == previous["fit"] == issuer.ADAPTIVE_FIT
        and proof["adaptive_issue"] == issuer.ADAPTIVE_ISSUE
        and proof["adaptive_contract"] == previous["contract"]
        and proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and proof["allow_promotion"] is previous["allow_promotion"] is False
        and tuple(previous["arms"]) == adaptive_grade.NEW
        and previous["shape"] == [5, 88171434]
        and previous["projections"][CONTROL] == "original"
        and previous["latent"][CONTROL] == 1024
        and tuple(proof["arms"]) == NEW
        and proof["shape"] == [3, 88171434]
        and proof["projections"] == PROJECTIONS
        and proof["latent"] == dict.fromkeys(NEW, 1024)
        and proof["observations"] == "original+mass"
        and proof["anchor_weight"] == 64 * (1 - 2048 / 9216)
        and (proof["mass_fit"], proof["mass_receiver"], proof["grid"]) == releases
        and len(set(releases)) == 3
        and all(proof[key] == previous[key] for key in challenge_grade.AXES),
        "changed factorial support, projection or objective",
    )


def scores(pin, fit):
    from scripts.discovery import mass_grid, mass_spectra

    require(
        lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and lab.data.digest(join_grade.__file__) == JUDGE
        and lab.data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER,
        "changed grade contract",
    )
    current, proof = issuer.tape(pin, fit)
    previous = rotation_grade_issue.read_receipt(adaptive_issue.ISSUE / "scores.json", issuer.ADAPTIVE_ISSUE)[
        "binding"
    ]
    check_issue(fit, proof, previous, (mass_spectra.FIT, mass_spectra.RECEIVER, mass_grid.PIN))
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        ref["fit"] == issuer.ADAPTIVE_FIT
        and ref["issued"] == issuer.ADAPTIVE_ISSUE
        and tuple(ref["arms"]) == adaptive_grade.ARMS
        and ref["evaluator"] == join_grade.GRADER
        and ref["verifier"] == join_grade.VERIFIER
        and ref["catalogue"] == catalogue_replay.RECEIPT_SHA
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["allow_promotion"] is False,
        "wrong Structure control",
    )
    old = rotation_grade_issue.fixed.open_prices(adaptive_issue.ISSUE, issuer.ADAPTIVE_ISSUE, previous)
    rows = rotation_grade_issue.Rows(old, current, (previous["arms"].index(CONTROL),))
    return rows, proof, ref


def bind(cells, reference, slots=SLOTS):
    """Translate frozen helpers' positional labels and verify the comparator in every stratum."""
    for row in cells.values():
        for field in ("scores", "ties"):
            if field in row:
                require(tuple(row[field]) == slots, "wrong columns")
                row[field] = dict(zip(ARMS, row[field].values(), strict=True))
        matched = row["matched"]
        require(tuple(matched) == tuple(f"{k} - {slots[0]}" for k in slots[1:]), "wrong contrasts")
        row["matched"] = dict(zip((f"{k} - {CONTROL}" for k in NEW), matched.values(), strict=True))
        if "transitions" in row:
            require(tuple(row["transitions"]["changes"]) == NEW, "wrong transition labels")
    rotation_grade.verify_cells(reference, cells, (CONTROL,))
    rotation_grade.check_matches(tuple((k, CONTROL) for k in NEW), cells)
    return cells


def factorial(family, metrics, *, draws=lab.judge.DRAWS):
    """Resample all effects jointly over families and correct separately per metric."""
    values = np.stack(tuple(metrics.values()), axis=2).astype(np.float64, copy=False)
    require(
        values.shape == (len(family), len(ARMS), len(metrics))
        and np.isfinite(values).all()
        and values.min() >= -1e-12
        and values.max() <= 1 + 1e-12,
        "expected one credit per owner and fitted checkpoint",
    )
    weights = np.asarray(tuple(EFFECTS.values()), dtype=float)
    delta = weights @ values
    point, simultaneous = lab.intervals(family, delta, draws=draws)
    means = values.mean(0)
    differences = delta.mean(0)
    require(np.allclose(weights @ means, differences, rtol=0, atol=1e-12), "unpaired effect")
    return {
        key: dict(
            scores=dict(zip(ARMS, means[:, j].tolist(), strict=True)),
            effects={
                name: dict(
                    delta=float(differences[i, j]),
                    bootstrap95=point[i, j].tolist(),
                    simultaneous95=simultaneous[i, j].tolist(),
                )
                for i, name in enumerate(EFFECTS)
            },
        )
        for j, key in enumerate(metrics)
    }


def expand_primary(primary, effects):
    """Keep downstream readers of cells.all on the same six-contrast family."""
    for name, metrics in primary["matched"].items():
        for key, result in metrics.items():
            row = effects[key]["effects"][name]
            require(
                abs(result["delta"] - row["delta"]) < 1e-12
                and np.allclose(result["bootstrap95"], row["bootstrap95"], atol=1e-12, rtol=0),
                "different paired primary draw",
            )
            result["simultaneous95"] = row["simultaneous95"]


def run(pin, fit):
    rows, proof, ref = scores(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "changed roster")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    bind(cells, ref["cells"])
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    metrics = {k: credit[..., j] for j, k in enumerate(lab.judge.METRICS)}
    opportunity = {}
    for i, cut in enumerate(lab.prior.THRESHOLDS):
        pieces = challenge_grade.opportunity(c.answers, counts[0], restricted[:, i], credit)
        opportunity[str(cut)] = challenge_grade.summarize(SLOTS, c.family, pieces)
        for side in ("near", "far"):
            metrics[f"beat_{side}_{cut}"] = metrics["rr25"] + pieces[f"beat_{side}_rr25"]
    effects = factorial(c.family, metrics)
    expand_primary(cells["all"], effects)
    report = dict(
        issued=pin,
        fit=fit,
        reference=join_grade.REFERENCE,
        control=CONTROL,
        arms=ARMS,
        catalogue=c.bank.sha256,
        answers=catalogue_replay.ANSWER_SHA,
        controls=lab.judge.CONTROL,
        exchange_reference=lab.EXCHANGE,
        inputs={k: proof[k] for k in ("mass_fit", "mass_receiver", "grid", "anchor_weight")},
        rotation=proof["rotation"],
        projections=PROJECTIONS,
        latent=proof["latent"],
        bootstrap_draws=lab.judge.DRAWS,
        simultaneous="Six effects per factorial endpoint, including cells.all. Three contrasts per other metric and subset.",
        cells=cells,
        factorial=effects,
        coefficients=EFFECTS,
        opportunity=bind(opportunity, ref["opportunity"]),
        objective=bind(join_grade.support(c, credit), ref["objective"], join_grade.SLOTS),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        exchange=dict(
            cells=bind(exchange, ref["exchange"]["cells"]), stages=bind(stages, ref["exchange"]["stages"])
        ),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=lab.data.digest(__file__),
        verifier=join_grade.VERIFIER,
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
    print(report["factorial"]["rr25"])


if __name__ == "__main__":
    main()
