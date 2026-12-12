"""Compare registered isolation witnesses inside the signed natural-product shelf."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import peak_reprice
from scripts.discovery import isolation_resolution as issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "9a92a18446289d97bc8489e922c7f16005c5df028e76c335d6bfc984b45ac466"
ROOT, io, prior = issue.ROOT, issue.io, issue.baseline
PAIRS = [(k, "v13") for k in issue.ARMS] + list(issue.CHECKS)


def tapes(panel):
    doc = json.loads(checked(ROOT / "issue.json", PIN).read_bytes())
    require(
        not doc["promotion"]
        and doc["program"] == digest(issue.__file__)
        and doc["archive"] == digest(prior.__file__)
        and doc["earlier"] == prior.PIN
        and doc["pricing"] == digest(issue.source.__file__)
        and tuple(doc["arms"]) == issue.ARMS
        and doc["checks"] == [list(p) for p in issue.CHECKS],
        "changed resolution",
    )
    old, binding = prior.release(panel)
    row = doc["reports"][panel]
    x = io.load(ROOT / (panel + ".npz"), row["payload"])
    require(
        row["axis"] == binding["reports"][panel]["binding"]
        and not (x.active & ~old.active).any()
        and np.array_equal((old.natural > 0) & x.active, x.supplier),
        "unauthorized evidence",
    )
    scores = {k: np.log(2.0) * getattr(x, k) for k in issue.ARMS}
    require(all(not v[~x.active].any() for v in scores.values()), "unregistered candidates moved")
    return x.active, scores, binding


def v13(panel, active, scores, doc):
    replay = prior.replay
    tapes = replay.issue.read(panel, prior.GENERATION, prior.REPLAY)
    slots, z, outcome, family, masks, member = replay.panel(panel, tapes)
    require(
        not (active & ~member).any() and issue.source.data.binding(slots) == doc["axes"][panel],
        "candidate drift",
    )
    masked = prior.controls(panel, active, slots)
    positions = replay.source_positions(slots, z, active)
    baseline = outcome(z)
    values = dict(v13=baseline)
    for k, effect in scores.items():
        rank = positions.adjust(effect, 1)
        require(np.array_equal(rank[~active], -positions.rank[~active]), "changed ineligible rank")
        values[k] = outcome(rank)
    if panel == "w1":
        report = replay.system_grade.intervals(family, masks, values, PAIRS)
        primary = report["scores"]["exact"]
    else:
        effects = np.column_stack([values[a] - values[b] for a, b in PAIRS])
        point, band = replay.round_grade.intervals(family, effects[:, :, None])
        report = dict(
            scores={cell: {k: float(v[m].mean()) for k, v in values.items()} for cell, m in masks.items()},
            counts={
                cell: dict(n=int(m.sum()), families=len(np.unique(family[m]))) for cell, m in masks.items()
            },
            contrasts={
                f"{a} - {b}": dict(
                    all=dict(
                        delta=float(effects[:, i].mean()),
                        ci95=point[i, 0].tolist(),
                        simultaneous95=band[i, 0].tolist(),
                    )
                )
                for i, (a, b) in enumerate(PAIRS)
            },
        )
        primary = report["scores"]["all"]
    print(panel, primary, flush=True)
    return dict(summary=report, masked=masked, payload=io.save(ROOT / (panel + "_credits.npz"), **values))


def prospective(active, scores, doc):
    name = "prospective"
    raw = prior.raw
    b = raw.benchmark
    db, x, p = issue.source.data.joint.sealed(name, doc["controls"])
    require(sha(db.sid) == doc["axes"][name], "different raw support")
    base = p.external
    selected = np.where(active, base[:, :128], -np.inf)
    adjusted = dict(db=base)
    for k, effect in scores.items():
        changes = peak_reprice.reprice(selected, p.group[:, :128], effect)
        trial = base.copy()
        trial[:, :128][active] = changes[active]
        adjusted[k] = trial
    ref = b.ROOT / name
    control = json.loads(checked(ref / "joint_grade.json", raw.peak_duplex_grade.CONTROL[name]).read_bytes())
    old = io.load(ref / "joint_grades.npz", control["payload"])
    _, y, sk, keys = b.dbgrade.benchmark(name, db)
    hits, match = b.previous.target(db, x, sk, keys)
    require(
        sha(y["family"]) == control["family"]
        and sha(keys) == control["truth"]
        and sha(db.owners) == control["owners"]
        and control["pin"] == doc["controls"]
        and match == control["match"],
        "different authority",
    )
    y.update(known=b.previous.composition(y["known"], p.formula), mask_db_retained=hits[:, :128].any(1))
    pairs = [(a, "db" if b == "v13" else b) for a, b in PAIRS]
    summary, arrays = b.judge.summarize(name, y, p.group, hits, adjusted.items(), pairs)
    require(
        np.array_equal(arrays["credits"][0], old.credits[control["summary"]["arms"].index("external")]),
        "different control",
    )
    print(name, summary["points"], flush=True)
    return dict(summary=summary, payload=io.save(ROOT / (name + "_credits.npz"), **arrays))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=issue.source.PANELS)
    panel = parser.parse_args().panel
    with usage.Scope() as scope, threadpool_limits(limits=1):
        args = tapes(panel)
        report = prospective(*args) if panel == "prospective" else v13(panel, *args)
        io.publish(ROOT / (panel + "_grade.json"), scope, issue=PIN, program=digest(__file__), **report)
