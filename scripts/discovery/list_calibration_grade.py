"""Only the exposed Duplex development receipts may be opened after this score lock."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import list_calibration_issue as issue
from scripts.discovery import observed_objective_grade, peak_duplex_grade
from scripts.discovery.refit_model_data import digest, require, sha

benchmark = peak_duplex_grade.benchmark
ROOT = issue.ROOT
io = issue.io


def costs(scores, truth, groups):
    target = np.isfinite(scores) & truth
    require((target.sum(1) <= 1).all(), "ambiguous grade")
    hit = target.any(1)
    i = np.flatnonzero(hit)
    j = target[i].argmax(1)
    same = groups[i] == groups[i, j, None]
    right = scores[i, j]
    sibling = np.logaddexp.reduce(np.where(same, scores[i], -np.inf), axis=1)
    total = np.logaddexp.reduce(scores[i], axis=1)
    gaps = np.zeros((2, len(scores)))
    gaps[0, i] = sibling - right
    gaps[1, i] = total - sibling
    return hit, gaps


def grade(role, pin):
    manifest = json.loads(checked(ROOT / "issue.json", pin).read_bytes())
    db, x, p, prices = issue.restore(role, manifest)
    previous = benchmark.ROOT / role
    reference = json.loads(
        checked(previous / "joint_grade.json", peak_duplex_grade.CONTROL[role]).read_bytes()
    )
    old = io.load(previous / "joint_grades.npz", reference["payload"])
    _, y, sk, keys = benchmark.dbgrade.benchmark(role, db)
    require(
        sha(y["family"]) == reference["family"]
        and sha(db.owners) == reference["owners"]
        and sha(keys) == reference["truth"]
        and reference["pin"] == manifest["control"],
        "changed exposure",
    )
    hits, match = benchmark.previous.target(db, x, sk, keys)
    require(match == reference["match"], "changed witness")
    y["mask_oxygen_rich"] = peak_duplex_grade.cells.chemistry(
        y["known"], benchmark.previous.rank.catalogue._read("group_formula")
    )["oxygen_rich"]
    if role == "prospective":
        source, _ = benchmark.judge.prev.openings(role, db)
        y["mask_enveda-np-examples"] = source["mask_enveda-np-examples"]
    y.update(
        known=benchmark.previous.composition(y["known"], p.formula),
        mask_db_retained=hits[:, :128].any(1),
        mask_db_miss=~hits[:, :128].any(1),
    )
    masks = benchmark.judge.prev.judge.split(y, "mask_")
    summary, arrays = benchmark.judge.summarize(role, y, p.group, hits, prices.items(), issue.PAIRS)
    likelihood = {}
    raw = {}
    proofs = {}
    for ref in ("db", "external"):
        a = summary["arms"].index(ref)
        b = reference["summary"]["arms"].index(ref)
        require(np.array_equal(arrays["credits"][a], old.credits[b]), "control drift")
        selected, control = costs(prices[ref], hits, p.group)
        losses = {}
        for k, z in prices.items():
            if k.endswith("external") != (ref == "external"):
                continue
            u, v = costs(z, hits, p.group)
            require(np.array_equal(u, selected), "changed reach")
            if ref == "external" or k.endswith("conditional"):
                require(
                    np.allclose(v[1], control[1], atol=1e-10, rtol=0)
                    and np.array_equal(z[:, 128:], prices[ref][:, 128:]),
                    "altered formula or writer",
                )
            losses[k] = v
            raw[k] = {
                name: dict(n=int((mask & u).sum()), mean=v[:, mask & u].mean(1).tolist())
                for name, mask in masks.items()
                if (mask & u).any()
            }
        pairs = [(k, r) for k, r in issue.PAIRS if k in losses and r in losses]
        likelihood[ref] = observed_objective_grade.intervals(y["family"], selected, losses, pairs)
        proofs[ref] = sha(selected)
    print(role, summary["points"], summary["confidence"]["full_external - external"], flush=True)
    return dict(
        role=role,
        pin=pin,
        control=peak_duplex_grade.CONTROL[role],
        program=digest(__file__),
        family=sha(y["family"]),
        match=match,
        receivers=proofs,
        summary=summary,
        likelihood=likelihood,
        nll=raw,
        payload=io.save(ROOT / (role + "_credits.npz"), **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / (args.role + "_grade.json"), scope, **grade(args.role, args.pin))
