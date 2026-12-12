"""Paired evaluation of frozen valence shifts on previously exposed chemistry only."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import valence_indexed_price as issue
from scripts.discovery import writer_balanced_grade as judge
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.discovery.valence_global_grade import GRADES

stage = issue.stage


def offers(p, x):
    yield "db", p.db
    yield "external", p.external
    for arm, row in zip(issue.ARMS[2:], x.price, strict=True):
        scores = p.external.copy()
        scores[:, :128] = row
        yield arm, scores


def run(system, role, pin):
    key = system + "_" + role
    folder = issue.fit.ROOT
    seal = read_receipt(folder / "prices.json", pin)
    require(
        seal["program"] == digest(issue.__file__)
        and seal["controls"] == issue.fit.PIN
        and seal["arms"] == list(issue.ARMS),
        "changed intervention",
    )
    receipt = seal["reports"][key]
    x = stage.io.load(folder / (key + ".npz"), receipt["payload"])
    db, support, p = stage.exposure(system, role)
    require(
        receipt["owners"] == sha(db.owners) and receipt["control"] == sha(p.external),
        "changed scope",
    )
    root = (stage.duplex.ROOT if system == "duplex" else stage.io.ROOT) / role
    prefix = "joint_" if system == "duplex" else ""
    ref = read_receipt(root / (prefix + "grade.json"), GRADES[system][role])
    prior = stage.io.load(root / (prefix + "grades.npz"), ref["payload"])
    y, _ = judge.judge.prev.openings(role, db)
    family, keys, known, _, sk = judge.labels.receivers(role)
    require(
        ref["pin"] == stage.SETS[system]
        and ref["owners"] == sha(db.owners)
        and ref["family"] == sha(family)
        and ref["truth"] == sha(keys)
        and np.array_equal(family, y["family"])
        and np.array_equal(known, y["known"]),
        "wrong roster",
    )
    hit, audit = judge.target(db, support, sk, keys)
    require(audit == ref["match"], "changed metric keys")
    keep = ref["summary"]["detail"]
    masks = {k: v for k, v in judge.judge.prev.judge.split(y, "mask_").items() if k in keep}
    masks.update(db_retained=hit[:, :128].any(1), db_miss=~hit[:, :128].any(1))
    require(set(masks) == set(keep), "changed strata")
    axes = dict(
        family=family, known=judge.composition(known, p.formula), **{"mask_" + k: v for k, v in masks.items()}
    )
    outcomes = offers(p, x)
    summary, arrays = judge.judge.summarize(role, axes, p.group, hit, outcomes, issue.PAIRS)
    require(
        all(summary["points"][a] == ref["summary"]["points"][a] for a in ("db", "external"))
        and np.array_equal(arrays["credits"][1], prior.credits[judge.issue.ARMS.index("external")]),
        "control mismatch",
    )
    changes = {}
    for cell, mask in masks.items():
        delta = arrays["credits"][:, mask] - arrays["credits"][1:2, mask]
        changes[cell] = dict(
            n=int(mask.sum()),
            first_gains=(delta[:, :, 1] > 0).sum(1).tolist(),
            first_losses=(delta[:, :, 1] < 0).sum(1).tolist(),
            rr_up=(delta[:, :, 0] > 0).sum(1).tolist(),
            rr_down=(delta[:, :, 0] < 0).sum(1).tolist(),
        )
    print(key, summary["points"], summary["confidence"]["residual - external"], changes["all"], flush=True)
    return dict(
        key=key,
        pin=pin,
        grade=GRADES[system][role],
        summary=summary,
        changes=changes,
        program=digest(__file__),
        payload=stage.io.save(issue.fit.ROOT / (key + "_grade.npz"), **arrays),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("system", choices=stage.SETS)
    p.add_argument("role", choices=stage.io.ROLES)
    p.add_argument("pin")
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(args.system, args.role, args.pin)
        stage.io.publish(issue.fit.ROOT / (doc["key"] + "_grade.json"), scope, **doc)
