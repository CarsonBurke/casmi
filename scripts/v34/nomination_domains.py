"""Reissue only changed instrument positions of frozen nomination scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33.response_tree import publish
from scripts.v34 import nomination, slate_model, slate_model_issue, slate_physics
from scripts.v34 import nomination_issue as original
from scripts.v34 import nomination_model as scorer
from scripts.v34 import slate_physics_domains as domains

GRID = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
PAIRS = "38cf4d55239d5543f18601734e0833817b2d0b1ee8c3e1ec95c0d4a8dc3c772f"
PARENT = {
    "slate": "1b261d141bf535e7e7b47eda776f5c9d5d11649b4e54b14938873cbe598b0dc9",
    "transfer": "387c9f2171ac51609209c7796ddc1b3a73ea4db1ddf4e5822a473e69cd5fd60f",
}
PAIR_ROOT = nomination.OUT.parent / "v34_physics_domains_20261211"


def subset(off, use):
    n = np.diff(off)[use]
    starts = np.r_[0, n.cumsum()]
    ions = np.arange(starts[-1]) + np.repeat(off[:-1][use] - starts[:-1], n)
    return starts, ions


def slate(model, changed, prior, parent):
    d, slots = slate_model_issue.axes()
    require(
        parent["slots"] == slots and parent["projection"] == slate_model_issue.PROJECTION, "changed slots"
    )
    phys = domains.load(GRID)
    ids = d["scan_ids"]
    require((np.diff(ids) >= 0).all(), "ungrouped scans")
    w = d["slot_instance"]
    mask = slate_model.aggregate(changed[ids].astype(float), d["slot_off"], w) > 0
    # Include every measurement for a corrected slot so that mixed-domain
    # owners retain the original all-acquisition arithmetic mean.
    slot_off, positions = subset(d["slot_off"], mask)
    use = np.isin(ids, np.unique(ids[w[positions]]))
    index = np.cumsum(use) - 1
    sid = ids[use]
    start = np.r_[0, np.flatnonzero(np.diff(sid)) + 1, len(sid)]
    off, ions = subset(d["off"], use)
    scores = scorer.predict(model, start, off, phys["obs"][ions], phys["global"][use])
    result = {}
    for key in scorer.ARMS[1:]:
        a = prior["nom_" + key].copy()
        a[mask] = slate_model.aggregate(scores[key], slot_off, index[w[positions]])
        require(np.isfinite(a).all(), "missing scores")
        result["nomd_" + key] = a
    return result, dict(physics=GRID, slots=slots, changed_slots=int(mask.sum()), evaluated=int(use.sum()))


def transfer(model, changed, prior, parent):
    old = slate_physics.archive()
    meta = slate_physics.receipt(PAIR_ROOT, PAIRS)
    require(
        meta["corrected_grid"] == GRID
        and meta["legacy"] == parent["physics"]
        and meta["transfer"] == parent["projection"],
        "wrong domain archive",
    )
    new = slate_physics._physics(PAIR_ROOT, meta)
    use = changed[old["scan_ids"]]
    off, ions = subset(old["off"], use)
    steady = ~np.repeat(use, np.diff(old["off"]))
    require(
        use.sum() == 1857
        and len(ions) == 31736
        and np.array_equal(old["obs"][steady], new["obs"][steady])
        and np.array_equal(old["global"][~use], new["global"][~use]),
        "unexpected domain changes",
    )
    values = original.nominees(model, off, new["obs"][ions], new["global"][use])
    for key, a in prior.items():
        a[use] = values[key]
    require(
        np.array_equal(prior["raw"], new["global"][:, 0, 0].astype(float) - new["global"][:, 1, 0]),
        "bad raw scatter",
    )
    return prior, dict(physics=PAIRS, reversed_exact=True, evaluated=int(use.sum()))


def run(role):
    target = nomination.OUT / (role + "_domains")
    target.mkdir(exist_ok=True)
    require(not any(target.iterdir()), "already issued")
    root = nomination.OUT / role
    parent = slate_physics.receipt(root, PARENT[role])
    require(
        parent["model"] == original.FIT and parent["code"] == scorer.sha(original.__file__),
        "wrong frozen scorer",
    )
    model = scorer.load(nomination.OUT / "fit.json", original.FIT)
    domain = np.array(slate_physics.receipt(domains.ROOT, GRID)["domain_id"])
    require(np.bincount(domain).tolist() == [1315, 330, 408], "wrong acquisition map")
    with np.load(checked(root / "scores.npz", parent["predictions"]), allow_pickle=False) as f:
        prior = dict(f)
    result, details = {"slate": slate, "transfer": transfer}[role](model, domain != 0, prior, parent)
    out = target / "scores.npz"
    with out.open("xb") as f:
        np.savez(f, **result)
    report = dict(
        **details,
        schema=parent["schema"],
        projection=parent["projection"],
        direction=parent["direction"],
        parent=PARENT[role],
        model=original.FIT,
        corrected=GRID,
        forward=slate_physics.FORWARD,
        predictions=scorer.sha(out),
        arms=list(result),
        allow_promotion=False,
        code=scorer.sha(Path(__file__)),
        usage=process(),
    )
    print("receipt", publish(target / "receipt.json", report), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=tuple(PARENT))
    run(p.parse_args().role)
