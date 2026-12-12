"""Frozen full-inventory grades and paired controls on identical offers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    challenge_grade,
    cleavage_grade,
    ion_bridge,
    join_grade,
    join_issue,
    rel_issue,
    rel_issue_grade,
    rotation_grade,
    rotation_grade_issue,
    trajectory_grade,
    trajectory_tied_depth,
    verify_pair_decisions,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade as lab
from scripts.discovery import trajectory_ladder_issue as issue
from scripts.discovery.refit_model_data import require

ARMS = ("structure", *issue.NAMES)
SLOTS = (challenge_grade.CONTROL, *issue.NAMES)
CUTS = (1, 25, 64, 128, 256)
COMPARE = ((1, 0), (2, 0), (3, 0), (2, 1), (2, 3), (3, 1))


def release(issued, fit):
    require(
        data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and data.digest(join_grade.__file__)
        == "81c9769eb2c94ea4832036819b0ca87014b0561f4082c81ae3632a107084f82b"
        and data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER,
        "changed judge or arithmetic",
    )
    current, proof = issue.tape(issued, fit)
    baseline, previous = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    ref = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        ref["fit"] == proof["adaptive_fit"]
        and ref["issued"] == proof["adaptive_issue"]
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and ref["catalogue"] == proof["catalogue"] == catalogue_replay.RECEIPT_SHA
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
        "incompatible exposure or control",
    )
    return rotation_grade_issue.Rows(baseline, current, (adaptive_grade.NEW.index("structure"),)), proof, ref


def named(cells, ref, slots=SLOTS):
    for item in cells.values():
        for key in ("scores", "ties"):
            if key in item:
                require(tuple(item[key]) == slots, "wrong arm order")
                item[key] = dict(zip(ARMS, item[key].values(), strict=True))
        item["matched"] = {
            f"{name} - structure": item["matched"][f"{label} - {slots[0]}"]
            for name, label in zip(issue.NAMES, slots[1:], strict=True)
        }
    rotation_grade.verify_cells(ref, cells, ("structure",))
    rotation_grade.check_matches(tuple((n, "structure") for n in issue.NAMES), cells)
    return cells


def contrasts(family, values):
    require(values.shape == (len(family), len(ARMS)) and np.isfinite(values).all(), "wrong grade support")
    v = values.astype(np.float64)
    diff = np.column_stack([v[:, i] - v[:, j] for i, j in COMPARE])
    point, bands = lab.intervals(family, diff[:, :, None])
    return dict(
        n=len(family),
        families=len(np.unique(family)),
        scores=dict(zip(ARMS, v.mean(0).tolist(), strict=True)),
        paired={
            f"{ARMS[i]} - {ARMS[j]}": dict(
                delta=float(diff[:, a].mean()),
                improved=int((diff[:, a] > 0).sum()),
                lost=int((diff[:, a] < 0).sum()),
                point=point[a, 0].tolist(),
                simultaneous=bands[a, 0].tolist(),
            )
            for a, (i, j) in enumerate(COMPARE)
        },
    )


def late_credit(scores, target, valid):
    """Each arm applied to precisely the original 128 positions. All other offers are zero."""
    n, k = valid.shape
    row = np.arange(n)
    select = target < k
    col = np.where(select, target, 0)
    require(
        scores.shape[:2] == valid.shape
        and (target >= 0).all()
        and (target <= k).all()
        and valid[row[select], col[select]].all(),
        "bad late support",
    )
    y = scores[row, col][:, None]
    higher, equal = metric.place(scores, y)
    above = (higher & valid[..., None]).sum(1)
    tie = (equal & valid[..., None]).sum(1) - 1
    above[~select] = 25
    tie[~select] = 0
    return lab.frozen.credit(above.ravel(), tie.ravel()).reshape(n, scores.shape[2], 3)


def late(c, rows, full):
    """Compare activation before/after pruning and isolate exact direct-peak aliases."""
    menu = rel_issue.load_receiver()
    label = rel_issue_grade.attach(menu)
    require(
        np.array_equal(label.family, c.family) and np.array_equal(menu.owners, c.bank.owners),
        "different grade population",
    )
    target = label.target
    valid = menu.valid
    flat = c.layout.scores[:-1, None] + menu.sid - c.bank.rep_start[c.bank.group, None]
    flat[~valid] = 0
    scores = np.stack([row[flat] for row in rows], -1)
    require(np.array_equal(scores[:, :, 0][valid], menu.scores[valid]), "wrong reference menu")
    rr = late_credit(scores, target, valid)[:, :, 0]
    require(np.array_equal(full[:, 0], rr[:, 0]), "original gate credit changed")
    seen = target < valid.shape[1]
    v = full - rr
    require((v[seen] < 1e-12).all() and (v[~seen] >= 0).all(), "reach vs dilution accounting")
    out = dict(late=contrasts(c.family, rr), early_minus_late={})
    point, bands = lab.intervals(c.family, v[:, 1:, None])
    for i, name in enumerate(issue.NAMES, 1):
        out["early_minus_late"][name] = dict(
            delta=float(v[:, i].mean()),
            point=point[i - 1, 0].tolist(),
            simultaneous=bands[i - 1, 0].tolist(),
            rescued=int((v[:, i] > 0).sum()),
            diluted=int((v[:, i] < 0).sum()),
            gain=float(v[~seen, i].sum() / len(v)),
            loss=float(v[seen, i].sum() / len(v)),
        )
    b = ion_bridge.load("receiver")
    words, flags = cleavage_grade.signatures(b, valid)
    same, masks = cleavage_grade.support(words, flags, valid, target)
    row = np.arange(len(valid))
    col = np.where(seen, target, 0)
    truth = scores[row, col]
    rival = valid & seen[:, None] & (col[:, None] != np.arange(valid.shape[1]))
    higher, equal = metric.place(scores, truth[:, None])
    for tag, use in (("same_direct", same), ("different_direct", rival & ~same)):
        eligible = use.any(1)
        correct = (~(higher | equal) & use[..., None]).sum(1)
        tied = (equal & use[..., None]).sum(1)
        auc = (correct[eligible] + 0.5 * tied[eligible]) / use.sum(1)[eligible, None]
        out[tag] = dict(pairs=int(use.sum()), **contrasts(c.family[eligible], auc))
    for tag, use in masks.items():
        if tag in ("equal", "equal_empty", "equal_nonempty", "private", "unique") and use.sum() >= 2:
            out[tag] = contrasts(c.family[use], full[use])
    return out


def run(pin, fit):
    rows, proof, ref = release(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "wrong receiver")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    support = trajectory_grade.support(c, credit)
    for values in support.values():
        require(tuple(values["scores"]) == trajectory_grade.ARMS, "changed negative contacts")
        values["scores"] = dict(zip(ARMS, values["scores"].values(), strict=True))
        effects = values["effects"]
        remap = dict(zip(trajectory_grade.ARMS, ARMS, strict=True))
        values["effects"] = {
            " - ".join(remap[k] for k in key.split(" - ")): d
            for key, d in effects.items()
            if key != "interaction"
        }
    ordinal = c.answers - c.bank.off[c.bank.group]
    ranks = np.column_stack(
        [trajectory_tied_depth.stable(prices, c.layout.scores, ordinal) for prices in rows]
    )
    labels = rel_issue_grade.attach(rel_issue.load_receiver())
    require(np.array_equal(np.minimum(ranks[:, 0], 128), labels.target), "different 128 addresses")
    report = dict(
        fit=fit,
        issued=pin,
        control=join_grade.REFERENCE,
        binding=proof,
        arms=ARMS,
        bootstrap=lab.judge.DRAWS,
        answers=catalogue_replay.ANSWER_SHA,
        effects={k: contrasts(c.family, credit[..., j]) for j, k in enumerate(lab.judge.METRICS)},
        depth={str(k): contrasts(c.family, ranks < k) for k in CUTS},
        cells=named(cells, ref["cells"]),
        exchange=dict(
            cells=named(exchange, ref["exchange"]["cells"]), stages=named(stages, ref["exchange"]["stages"])
        ),
        objective=named(join_grade.support(c, credit), ref["objective"], slots=join_grade.SLOTS),
        support=support,
        late=late(c, rows, credit[..., 0]),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        order=data.sha(order),
        counts=data.sha(counts),
        evaluator=data.digest(__file__),
        verifier=join_grade.VERIFIER,
        allow_promotion=False,
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, rows, report)
    return order, counts, report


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
                require(data.digest(path) == report[key], "changed payload")
            report.update(process=usage.process(), scope=scope.report())
            (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stage.rename(target)
    print("Grade", data.digest(target / "grade.json"), report["process"], scope.report())
    print(report["effects"]["rr25"], report["depth"]["128"], report["late"]["early_minus_late"])


if __name__ == "__main__":
    main()
