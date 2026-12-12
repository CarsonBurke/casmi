"""Evaluate only sealed direct-factor predictions, on 41217/18's exact two exposures."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import list_calibration_grade as previous
from scripts.discovery import predictive_ion_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

CONTROL = dict(
    history="8a016eecda31f680127a5e5c81185cca9299226988ebb092677fca08ffeb7684",
    prospective="b550d29cd5efa2ff6fa53e306b21c61f36d89cc49518d7fc671886e580338fa1",
)
ROOT, io = issue.ROOT, issue.io
benchmark = previous.benchmark


def likelihood(y, prices, hits, groups, reference, role):
    masks = benchmark.judge.prev.judge.split(y, "mask_")
    selected, control = previous.costs(prices[role], hits, groups)
    require(sha(selected) == reference["receivers"][role], "different retained answers")
    losses, means = {}, {}
    for k, z in prices.items():
        if k.endswith("external") != (role == "external"):
            continue
        keep, v = previous.costs(z, hits, groups)
        require(np.array_equal(keep, selected), "changed reach")
        if role == "external" or k.endswith("conditional"):
            require(
                np.allclose(v[1], control[1], rtol=0, atol=1e-10)
                and np.array_equal(z[:, 128:], prices[role][:, 128:]),
                "changed formula or writer",
            )
        losses[k] = v
        means[k] = {
            cell: dict(n=int((mask & keep).sum()), mean=v[:, mask & keep].mean(1).tolist())
            for cell, mask in masks.items()
            if (mask & keep).any()
        }
    pairs = [(a, b) for a, b in issue.PAIRS if a in losses and b in losses]
    return means, previous.observed_objective_grade.intervals(y["family"], selected, losses, pairs)


def grade(role, pin):
    manifest = json.loads(checked(ROOT / "issue.json", pin).read_bytes())
    db, x, p, prices = issue.restore(role, manifest)
    base = json.loads(checked(previous.ROOT / (role + "_grade.json"), CONTROL[role]).read_bytes())
    prior = io.load(previous.ROOT / (role + "_credits.npz"), base["payload"])
    control = json.loads(checked(benchmark.ROOT / role / "joint_grade.json", base["control"]).read_bytes())
    _, y, sk, keys = benchmark.dbgrade.benchmark(role, db)
    hits, match = benchmark.previous.target(db, x, sk, keys)
    require(
        sha(y["family"]) == control["family"] == base["family"]
        and match == base["match"]
        and sha(db.owners) == control["owners"]
        and sha(keys) == control["truth"]
        and control["pin"] == manifest["control"],
        "changed panel",
    )
    y["mask_oxygen_rich"] = previous.peak_duplex_grade.cells.chemistry(
        y["known"], benchmark.previous.rank.catalogue._read("group_formula")
    )["oxygen_rich"]
    if role == "prospective":
        source, _ = benchmark.judge.prev.openings(role, db)
        y["mask_enveda-np-examples"] = source["mask_enveda-np-examples"]
    retained = hits[:, :128].any(1)
    y.update(
        known=benchmark.previous.composition(y["known"], p.formula),
        mask_db_retained=retained,
        mask_db_miss=~retained,
    )
    summary, arrays = benchmark.judge.summarize(role, y, p.group, hits, prices.items(), issue.PAIRS)
    means, effects = {}, {}
    for ref in ("db", "external"):
        idx = summary["arms"].index(ref)
        old = base["summary"]["arms"].index(ref)
        require(np.array_equal(arrays["credits"][idx], prior.credits[old]), "changed control")
        raw, effects[ref] = likelihood(y, prices, hits, p.group, base, ref)
        means.update(raw)
    print(role, summary["points"], summary["confidence"]["predictive_external - external"], flush=True)
    return dict(
        role=role,
        pin=pin,
        control=CONTROL[role],
        program=digest(__file__),
        previous=digest(previous.__file__),
        summary=summary,
        nll=means,
        likelihood=effects,
        payload=io.save(ROOT / (role + "_credits.npz"), **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / (args.role + "_grade.json"), scope, **grade(args.role, args.pin))
