"""Grade sealed conditional chemistry on the two exposed physical rosters."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_innovation_grade as roster
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import selection_cross_grade as anchor
from scripts.discovery import trajectory_contrast_prices as issued
from scripts.discovery import trajectory_shift_probe_grade as probe
from scripts.discovery.refit_model_data import digest, require, sha

REFERENCE = {
    "history": "628fa3abea4d449fa2ba247dcc53b5688013bdeb061877b9fec8ce257f3fde79",
    "prospective": "fffae4714b9e1eea567d319382d46fc8286fda891199fd2d3f37e8fa7bdea549",
}


def peers(m, z, partition):
    """Count only active queries and never count padding as a common signature."""
    issued.exposure.verify(m, partition)
    require(z.shape == m.valid.shape and np.isfinite(z).all(), "invalid leader scores")
    active = m.valid.any(1)
    best = np.where(m.valid, z, -np.inf).argmax(1)
    i = np.arange(len(active))
    counts = {}
    for k, v in partition.items():
        support = (v == v[i, best, None]) & m.valid
        counts[k] = int((support.sum(1) > 1).sum())
    return dict(active=int(active.sum()), **counts)


def leader_audit(role, m, owners, partition):
    parent = anchor.issued
    tape = parent.ROOT / "receipt.json"
    require(tape.absolute() == tape.resolve() and digest(tape) == anchor.PIN, "changed cross prices")
    locked = json.loads(tape.read_bytes())["release"]["reports"][role]
    channel = parent.cross
    trial = channel.event.trial(channel.TRIAL)
    effects, doc = channel.direct.load(trial, parent.sealed.FIT, parent.sealed.PIN)
    require(
        doc["reports"][role]["owners"] == locked["owners"] == owners
        and sha(m.sid) == locked["menu"]["sid"]
        and channel.event.arms(trial) == channel.MODELS,
        "different cross menu",
    )
    score = m.scores + effects[role]["products"][channel.MODELS.index("cross")]
    require(sha(score) == locked["prices"]["cross"], "wrong 39845 leaders")
    return peers(m, score, partition)


def assess(role, pin):
    require(role in REFERENCE, "unavailable role")
    material, proof = issued.load(pin)
    menus, scores, owners = material.pop(role)
    del material
    path = issued.previous.ROOT / (role + "_grade.json")
    require(path.absolute() == path.resolve() and digest(path) == REFERENCE[role], "changed prior grade")
    ref = json.loads(path.read_bytes())
    require(
        ref["owners"] == owners and ref["pin"] == issued.ANCHOR and ref["raw"] == issued.PREVIOUS,
        "different control exposure",
    )
    axes, _ = issued.axes(role, menus, owners, issued.OUTPUT, proof["reports"][role]["partition"])
    products = menus["products"]
    partition = axes["products"]
    leaders = leader_audit(role, products, owners, partition)
    signature, labels, heavy, _ = roster.orders(role, (menus, scores, owners))
    require(issued.exposure.compare(signature, partition["exact"]), "different occupancy")
    slots, rows, losses = {}, {}, {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, labels)
        rows[p] = matched.common.outcomes(scores[p], m, slots[p])
        losses[p] = matched.audit.costs(m, scores[p], slots[p], rows[p])
    rr = {p + "." + k: v["rr"] for p, r in rows.items() for k, v in r.items()}
    points, ci = matched.common.intervals(role, labels.family, labels.cells, rr, issued.COMPARISONS)
    for p in menus:
        for k in ("scalar", "six"):
            key = p + "." + k
            require(abs(points[key] - ref["prices"][key]) < 1e-12, "changed control result")
    clear = labels.cells["outside" if role == "history" else "train_and_v13_clear"]
    mask = {}
    t = slots["products"]
    for name, sig in partition.items():
        # Only use the unfiltered masks. No FIT drawing exposure claim.
        groups = probe.questions(products, t, sig, np.empty(0, dtype=np.int64), clear, heavy)
        mask[name] = groups["same"]
        mask[name + "_clear"] = groups["same_clear"]
        mask[name + "_heavy"] = groups["same_heavy"]
        mask["formula"] = groups["formula"]
    require(not (mask["exact"] & ~mask["direct"]).any(), "non-nested support")
    mask["direct_only"] = mask["direct"] & ~mask["exact"]
    transfer = probe.grade(products, scores["products"], mask, t, labels.family, pairs=issued.PAIRS)
    for k, z in transfer["group"]["formula"]["scores"].items():
        require(
            abs(z["nll"] * transfer["group"]["formula"]["n"] - losses["products"][k][0].sum()) < 1e-8,
            "inconsistent structure NLL",
        )
    details = {}
    for name, cell in dict(labels.cells, heavy_pmz=heavy, other=~labels.cells["tims"]).items():
        if cell.any():
            details[name] = {}
            for p, r in rows.items():
                report = matched.common.summarize({**r, "paired": r["six"]}, cell)
                del report["scores"]["paired"]
                details[name][p] = report
    conditional = {
        p: matched.objective.intervals(labels.family, rows[p]["six"]["match"], losses[p], issued.PAIRS)
        for p in menus
    }
    return dict(
        pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        role=role,
        owners=owners,
        reference=REFERENCE[role],
        cross=anchor.PIN,
        leaders=leaders,
        primary=issued.PRIMARY,
        draws=8192,
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        prices=points,
        contrasts=ci,
        details=details,
        conditional=conditional,
        transfer=transfer,
        allow_promotion=False,
        program=digest(__file__),
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                probe,
                issued,
                issued.exposure,
                anchor,
                anchor.issued,
                roster,
                matched,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.round_grade,
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(REFERENCE))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = assess(args.role, args.pin)
    report.update(scope=scope.report(), usage=usage.process())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["prices"], report["scope"], report["usage"])
