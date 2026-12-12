"""One paired TRAIN contrast per independently fitted network on the complete catalogue."""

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
    isomer_support,
    panel_nested,
    rotation_grade,
    rotation_grade_issue,
    rotation_support,
)
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

CONTROL = "rot_pair"
NEW = ("risk", "exchange", "acquisition", "tower", "joint")
ARMS = (CONTROL, *NEW)
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
ISSUE = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
REFERENCE = "9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae"
GRADER = "8b58829a04cb5f5f60c3800f8167f3489476272ecd24a540c5fb3c2d9866e622"
AXES = (
    "catalogue",
    "original",
    "owners",
    "groups",
    "offsets",
    "representatives",
    "formula",
    "candidates",
    "n_candidates",
    "support",
    "rotation",
)


def check_issue(fit, binding, previous):
    require(
        fit != FIT
        and binding["fit"] == fit
        and binding["rotation_fit"] == previous["fit"] == FIT
        and binding["rotation_issue"] == ISSUE
        and binding["catalogue"] == catalogue_replay.RECEIPT_SHA
        and binding["rotation"] == rotation_support.RECEIPT_SHA
        and binding["allow_promotion"] is previous["allow_promotion"] is False
        and tuple(previous["arms"]) == ("rot_catalogue", CONTROL)
        and tuple(binding["arms"]) == NEW
        and previous["shape"] == [2, 88171434]
        and binding["shape"] == [len(NEW), 88171434]
        and all(binding[k] == previous[k] for k in AXES),
        "changed grade population, checkpoint or score policy",
    )


def scores(pin, fit):
    from scripts.discovery import challenge_issue as issuer

    require(
        lab.data.digest(rotation_grade.__file__) == GRADER
        and lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and tuple(issuer.arms()) == NEW,
        "changed judge or unregistered treatments",
    )
    current, binding = issuer.tape(pin, fit)
    root = rotation_grade_issue.ROOT
    previous = rotation_grade_issue.read_receipt(root / "issue/scores.json", ISSUE)["binding"]
    check_issue(fit, binding, previous)
    control = rotation_grade_issue.fixed.open_prices(root / "issue", ISSUE, previous)
    reference = lab.prior.entry(root / "grade/grade.json", REFERENCE)
    require(
        reference["issued"] == ISSUE
        and reference["fit"] == FIT
        and reference["catalogue"] == catalogue_replay.RECEIPT_SHA
        and reference["answers"] == catalogue_replay.ANSWER_SHA
        and reference["rotation"] == rotation_support.RECEIPT_SHA
        and reference["controls"] == lab.judge.CONTROL
        and reference["exchange_reference"] == lab.EXCHANGE
        and reference["evaluator"] == GRADER
        and reference["allow_promotion"] is False,
        "invalid control grade",
    )
    return rotation_grade_issue.Rows(control, current, (1,)), reference


def check_payload(root, reference, order, counts):
    """Authenticate every control byte, including ties, lower ranks and displaced queries."""
    old = tuple(reference["arms"])
    require(old == ("catalogue", "pair", "rot_catalogue", CONTROL), "changed control order")
    for name, block, axis in (("order", order, 0), ("counts", counts, 2)):
        expected = list(block.shape)
        expected[axis] = len(old)
        path = root / (name + ".i32")
        require(
            reference["payload_shapes"][name] == expected
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == 4 * np.prod(expected)
            and lab.data.digest(path) == reference[name],
            "corrupt control payload",
        )
        archive = np.memmap(path, mode="r", dtype="<i4", shape=tuple(expected))
        require(np.array_equal(block.take(0, axis=axis), archive.take(-1, axis=axis)), "control drift")


def summarize(arms, family, metrics, *, bootstrap=True):
    """Run each cluster draw once, preserving dependence across all contrasts."""
    require(arms[0] == CONTROL and len(arms) > 1 and len(set(arms)) == len(arms), "unexpected arms")
    pairs = tuple((arm, CONTROL) for arm in arms[1:])
    deltas = rotation_grade.contrast(arms, pairs, family, metrics, bootstrap=bootstrap)
    means = {
        arm: {name: float(np.mean(x[:, i], dtype=np.float64)) for name, x in metrics.items()}
        for i, arm in enumerate(arms)
    }
    result = dict(owners=len(family), families=len(np.unique(family)), scores=means, matched=deltas)
    rotation_grade.check_matches(pairs, {"cell": result})
    return result


def transitions(states, labels, value, arms):
    """Fixed-denominator changes, rows control, columns treatment, including unchanged states."""
    n = len(labels)
    require(
        states.shape == value.shape == (len(value), len(arms))
        and len(value) > 0
        and np.isfinite(value).all()
        and states.dtype.kind in "iu"
        and (states >= 0).all()
        and (states < n).all(),
        "invalid state matrix",
    )
    changes = {}
    for j, arm in enumerate(arms[1:], 1):
        index = n * states[:, 0].astype(np.int64) + states[:, j]
        difference = value[:, j] - value[:, 0]
        count = np.bincount(index, minlength=n * n).reshape(n, n)
        share = np.bincount(index, weights=difference, minlength=n * n).reshape(n, n) / len(value)
        require(
            count.sum() == len(value) and abs(share.sum() - difference.mean()) < 1e-12,
            "transition accounting failure",
        )
        changes[arm] = dict(count=count.tolist(), contribution=share.tolist())
    return dict(labels=labels, changes=changes)


def owner_grade(c, arms, counts, uniform, nearest, restricted):
    credit, placebo = (lab.frozen.credit(*arr.reshape(-1, 2).T).reshape(*arr.shape[:2], 3) for arr in counts)
    covered = c.answers >= 0
    require((credit[~covered] == 0).all(), "unexpected credit for missing structure")
    width = np.diff(c.layout.scores)
    group = c.bank.group
    cells = {}
    for key, use in {
        "all": width > 0,
        "covered": covered,
        "trial_population": np.bincount(group)[group] > 1,
        "close": c.edges.best >= lab.prior.THRESHOLDS[0],
        "very_close": c.edges.best >= lab.prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }.items():
        if not use.any():
            continue
        metrics = {name: credit[use, :, i] for i, name in enumerate(lab.judge.METRICS)}
        if key in ("close", "very_close"):
            detail = lab.prior.near.parts(
                nearest[use], counts[0, use], restricted[use, int(key == "very_close")]
            )
            require(np.array_equal(detail.pop("all"), metrics["rr25"]), "inconsistent closest control")
            metrics.update(detail)
        if key == "trial_population":
            metrics.update(
                rotated=placebo[use, :, 0], uniform=uniform[use], excess=metrics["rr25"] - uniform[use]
            )
        row = summarize(arms, c.family[use], metrics)
        row.update(
            matches=int(covered[use].sum()),
            ties=dict(zip(arms, (counts[0, use, :, 1] > 0).sum(0).tolist(), strict=True)),
        )
        cells[key] = row
    return cells, credit


def rank_transitions(arms, answers, credit):
    states = np.select(
        [answers[:, None] < 0, credit[..., 1] == 1, credit[..., 0] > 0],
        [0, 3, 2],
        default=1,
    )
    return transitions(
        states, ["absent", "unpaid", "other_positive_credit", "sole_first"], credit[..., 0], arms
    )


def training_slices(receiver, fitted, sizes, scans):
    """Group only on full elemental inventory identity, with multiplicities preserved."""
    require(
        len(fitted) == len(sizes) and (sizes > 0).all() and (scans > 0).all() and len(scans) == len(receiver),
        "wrong training support",
    )
    _, keys = np.unique(np.vstack((fitted, receiver)), axis=0, return_inverse=True)
    fit, query = np.split(keys.ravel(), [len(fitted)])
    require(len(np.unique(fit)) == len(fit), "duplicate fit inventory")
    count = np.zeros(int(keys.max()) + 1, dtype=np.int64)
    count[fit] = sizes
    n = count[query]
    return dict(singleton=scans == 1, multi=scans > 1, unseen=n == 0, one_fit=n == 1, multiple_fit=n > 1)


def objective_slices(c, credit):
    plan = panel_nested.Plan()
    owners, scans = np.unique(plan.rows(0)[:, 1], return_counts=True)
    require(plan.sha256 == lab.data.PLAN and np.array_equal(owners, c.bank.owners), "wrong scans")
    source = lab.prior.entry(isomer_support.RELEASE, isomer_support.RECEIPT_SHA)
    path = isomer_support.ROOT / "layout.npz"
    require(lab.data.digest(path) == source["layout"] and source["teacher"] == [0], "wrong fit axes")
    with np.load(path, allow_pickle=False) as data:
        masks = training_slices(
            c.bank.formula[c.bank.group], data["formula"], np.bincount(data["group"]), scans
        )
    require(masks["unseen"].sum() == 2931 and scans.sum() == 106004, "changed held-out population")
    return {
        name: summarize(
            ARMS, c.family[mask], {key: credit[mask, :, j] for j, key in enumerate(lab.judge.METRICS)}
        )
        for name, mask in masks.items()
    }


def opportunity(answers, counts, near, credit):
    """Isolate the effect of correcting one similarity class while holding all other ranks fixed."""
    missing = answers < 0
    require((near[missing] == 0).all() and (near >= 0).all() and (near <= counts).all(), "wrong rivals")
    far = counts - near
    close_blocker = near.any(axis=2)
    far_blocker = far.any(axis=2) & ~missing[:, None]
    loss = 1 - credit[..., 0]
    result = dict(
        absent=loss * missing[:, None],
        only_near=loss * (close_blocker & ~far_blocker),
        only_far=loss * (far_blocker & ~close_blocker),
        mixed=loss * (far_blocker & close_blocker),
    )
    require(np.array_equal(sum(result.values()), loss), "unexplained loss")
    for name, keep in (("beat_near", far), ("beat_far", near)):
        oracle = lab.frozen.credit(*keep.reshape(-1, 2).T).reshape(credit.shape)
        oracle[missing] = 0
        gain = oracle - credit
        require(gain.min() >= -1e-13, "negative oracle gain")
        for j, metric in enumerate(lab.judge.METRICS):
            result[f"{name}_{metric}"] = gain[..., j]
    return result


def pair_grade(arms, measurements, family, owners, subsets, credit):
    aa, ab, bb, ba = measurements.astype(np.float64, copy=False)
    u, v = aa - ab, bb - ba
    assigned = lab.exchange.credit(u, v)
    both, same = (u > 0) & (v > 0), u * v < 0
    first = (credit[owners, :, 1] == 1).all(axis=1)
    require((~first | both).all(), "catalogue double win without measured win")
    metrics = dict(
        assigned=assigned,
        both=both.astype(float),
        same=same.astype(float),
        directional=0.5 * ((u > 0).astype(float) + (v > 0)),
        positive_same=(same & (u + v > 0)).astype(float),
    )
    # Keep one fixed pair denominator through the four nested checkpoints.
    states = np.select([first, both, assigned == 1, assigned == 0.5], [4, 3, 2, 1], default=0)
    outputs, stages = {}, {}
    for key, use in subsets.items():
        groups = lab.exchange.component_labels(family[use])
        effective = len(groups) ** 2 / float(np.square(np.bincount(groups)).sum())
        cell = summarize(arms, groups, {k: v[use] for k, v in metrics.items()}, bootstrap=effective >= 20)
        cell["pairs"] = cell.pop("owners")
        cell["components"] = cell.pop("families")
        cell.update(owners=len(np.unique(owners[use])), effective=effective)
        outputs[key] = cell
        detail = summarize(
            arms,
            groups,
            {
                "full_both": first[use].astype(float),
                "blocked": (both[use] & ~first[use]).astype(float),
                "pair_shortfall": assigned[use] - both[use],
                "endpoint_rr": credit[owners[use], :, 0].mean(axis=1),
            },
            bootstrap=effective >= 20,
        )
        detail["transitions"] = transitions(
            states[use],
            ["wrong_assignment", "tied_assignment", "assignment_only", "pair_wins_only", "catalogue_wins"],
            first[use].astype(float),
            arms,
        )
        stages[key] = detail
    return outputs, stages


def run(pin, fit):
    from scripts.discovery import challenge_issue as issuer

    tape, reference = scores(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(
        len(np.unique(c.keys)) == len(c.answers) == 18038
        and (c.answers < 0).sum() == 446
        and np.array_equal(c.edges.best >= 0, c.answers >= 0),
        "different TRAIN census",
    )
    slots, families, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, measurements = lab.reduce_rows(c, ARMS, tape, slots)
    check_payload(rotation_grade_issue.ROOT / "grade", reference, order, counts)
    owner_cells, credit = owner_grade(c, ARMS, counts, uniform, nearest, restricted)
    pairs, stages = pair_grade(ARMS, measurements, families, owners, subsets, credit)
    rotation_grade.verify_cells(reference["cells"], owner_cells, (CONTROL,))
    rotation_grade.verify_cells(reference["exchange"]["cells"], pairs, (CONTROL,))
    bounds = {
        str(cut): summarize(ARMS, c.family, opportunity(c.answers, counts[0], restricted[:, i], credit))
        for i, cut in enumerate(lab.prior.THRESHOLDS)
    }
    issuer.open_bank()
    report = dict(
        evaluator=lab.data.digest(__file__),
        issued=pin,
        fit=fit,
        reference=REFERENCE,
        control_fit=FIT,
        control_issue=ISSUE,
        control=CONTROL,
        catalogue=c.bank.sha256,
        answers=catalogue_replay.ANSWER_SHA,
        controls=lab.judge.CONTROL,
        exchange_reference=lab.EXCHANGE,
        rotation=rotation_support.RECEIPT_SHA,
        arms=ARMS,
        bootstrap_draws=lab.judge.DRAWS,
        simultaneous="max absolute standardized change against rot_pair across five arms per metric and subset",
        cells=owner_cells,
        objective=objective_slices(c, credit),
        opportunity=bounds,
        transitions=rank_transitions(ARMS, c.answers, credit),
        exchange=dict(cells=pairs, stages=stages),
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        allow_promotion=False,
        scope_note="Repeated TRAIN development with supplied true formula and 446 missing representatives.",
    )
    return order, counts, report


def main():
    from scripts.discovery import challenge_issue as issuer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    root = issuer.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "already judged")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
    report.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=root.parent, prefix=".challenge-grade-") as tmp:
        stage = Path(tmp)
        for name, value in (("order", order), ("counts", counts)):
            path = stage / (name + ".i32")
            value.tofile(path)
            require(lab.data.digest(path) == report[name], "changed compact grades")
        (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), report["usage"], report["scope"])
    print(report["cells"]["all"]["scores"])
    for key, metrics in report["cells"]["all"]["matched"].items():
        print(key, metrics["rr25"])


if __name__ == "__main__":
    main()
