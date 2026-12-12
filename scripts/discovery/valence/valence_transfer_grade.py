"""Paired, per-owner transfer read. Only after both role releases are sealed."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import valence_transfer_price as issue
from scripts.discovery import writer_balanced_grade as incumbent
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = issue.source.ROOT
PIN = "b6d06af2aeca18e32772bb0a8e311d187c1b5a7fcc1ba52ac7496ddf63a332d4"
PRIOR = dict(
    history="f5a382b143d3a4a437633703fe3c8615733cf703de8ff33a98a378c59a52bb89",
    prospective="bb03e6a484078c77e4f27de618455577a15139298d31fdc9c74f08ffbfecf310",
)


def outputs(prices, values):
    yield "db", prices.db
    yield "external", prices.external
    for k, changed in zip(issue.ARMS[2:], values, strict=True):
        z = prices.external.copy()
        z[:, 128:256] = changed
        yield k, z


def run(role):
    db, x, prices, values = issue.load(role, PIN)
    previous = read_receipt(incumbent.io.ROOT / role / "grade.json", PRIOR[role])
    y, _ = incumbent.judge.prev.openings(role, db)
    family, keys, known, _, sk = incumbent.labels.receivers(role)
    require(
        previous["pin"] == issue.source.PRICES
        and previous["owners"] == sha(db.owners)
        and previous["family"] == sha(family)
        and previous["truth"] == sha(keys)
        and np.array_equal(family, y["family"])
        and np.array_equal(known, y["known"]),
        "different benchmark",
    )
    hits, audit = incumbent.target(db, x, sk, keys)
    require(audit == previous["match"], "changed projected hits")
    keep = previous["summary"]["detail"]
    masks = {k: v for k, v in incumbent.judge.prev.judge.split(y, "mask_").items() if k in keep}
    masks.update(db_retained=hits[:, :128].any(1), db_miss=~hits[:, :128].any(1))
    require(set(masks) == set(keep), "incomplete strata")
    axes = dict(
        family=family,
        known=incumbent.composition(known, prices.formula),
        **{"mask_" + k: v for k, v in masks.items()},
    )
    summary, arrays = incumbent.judge.summarize(
        role, axes, prices.group, hits, outputs(prices, values), issue.PAIRS
    )
    require(
        all(summary["points"][k] == previous["summary"]["points"][k] for k in ("db", "external")),
        "changed control",
    )
    prior = incumbent.io.load(incumbent.io.ROOT / role / "grades.npz", previous["payload"])
    require(
        np.array_equal(prior.credits[incumbent.issue.ARMS.index("external")], arrays["credits"][1]),
        "wrong control credit",
    )
    delta = arrays["credits"] - arrays["credits"][1:2]
    details = {}
    for k, mask in masks.items():
        block = delta[:, mask]
        details[k] = dict(
            n=int(mask.sum()),
            first_gains=(block[:, :, 1] > 0).sum(1).tolist(),
            first_losses=(block[:, :, 1] < 0).sum(1).tolist(),
            rr_up=(block[:, :, 0] > 0).sum(1).tolist(),
            rr_down=(block[:, :, 0] < 0).sum(1).tolist(),
        )
    print(role, summary["points"], summary["confidence"]["both - external"], details["all"])
    payload = incumbent.io.save(ROOT / (role + "_grade.npz"), **arrays)
    return dict(
        role=role,
        prior=PRIOR[role],
        pin=PIN,
        payload=payload,
        judge=digest(__file__),
        promotion=False,
        scores=summary,
        changes=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=incumbent.io.ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    result.update(scope=scope.report(), process=usage.process())
    print(result["process"])
    issue.source.IO.stamp(ROOT / (args.role + "_grade.json"), result)
