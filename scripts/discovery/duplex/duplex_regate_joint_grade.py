"""Compare both complete pipelines on the same query and family axes after issue."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_grade as dbgrade
from scripts.discovery import duplex_regate_writer as writer
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_grade as previous
from scripts.discovery.refit_model_data import digest, require, sha

CONTROL = {
    "history": "f5a382b143d3a4a437633703fe3c8615733cf703de8ff33a98a378c59a52bb89",
    "prospective": "bb03e6a484078c77e4f27de618455577a15139298d31fdc9c74f08ffbfecf310",
}
CATALOGUE = {
    "history": "53a3dd5c8ddfb33a5694a4ab67788eecb1257781a198a84875ea040fb0a468f5",
    "prospective": "283fae28d7a9ffd9477ba9387d17c3961aa99e423a69b2c7eab00d90472c14d6",
}
ROOT = writer.ROOT
judge = previous.judge


def measure(role, pin):
    db, x, prices = writer.sealed(role, pin)
    _, y, sk, keys = dbgrade.benchmark(role, db)
    baseline = json.loads(checked(io.ROOT / role / "grade.json", CONTROL[role]).read_bytes())
    control = io.load(io.ROOT / role / "grades.npz", baseline["payload"])
    require(
        sha(db.owners) == baseline["owners"]
        and sha(y["family"]) == baseline["family"]
        and sha(keys) == baseline["truth"],
        "different owners or truth",
    )
    hits, match = previous.target(db, x, sk, keys)
    y.update(
        known=previous.composition(y["known"], prices.formula),
        mask_db_retained=hits[:, :128].any(1),
        mask_db_miss=~hits[:, :128].any(1),
    )
    masks = judge.prev.judge.split(y, "mask_")
    rows = ((key, getattr(prices, key)) for key in writer.prior.ARMS)
    summary, arrays = judge.summarize(role, y, prices.group, hits, rows, writer.prior.PAIRS)
    d = json.loads(checked(ROOT / role / "grade.json", CATALOGUE[role]).read_bytes())
    direct = io.load(ROOT / role / "grades.npz", d["payload"])
    require(
        np.array_equal(arrays["credits"][0], direct.credits[d["summary"]["arms"].index("fresh")]),
        "different DB grade",
    )
    active = hits & np.isfinite(prices.external)
    source = np.where(active.any(1), active.argmax(1) // 128, -1)
    moves = previous.movements(arrays["credits"], arrays["top"], masks, source)
    j = writer.prior.ARMS.index("external")
    data = {"balanced": dict(rr=control.credits[j, :, 0]), "duplex": dict(rr=arrays["credits"][j, :, 0])}
    points, ci = judge.prev.base.control.compare(role, y["family"], masks, data, [("duplex", "balanced")])
    require(
        abs(points["balanced"] - baseline["summary"]["points"]["external"]) < 1e-12
        and abs(points["duplex"] - summary["points"]["external"]) < 1e-12,
        "changed final outcome",
    )
    strata = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        a, b = control.credits[j, mask], arrays["credits"][j, mask]
        strata[name] = dict(
            n=int(mask.sum()),
            old=a.mean(0).tolist(),
            new=b.mean(0).tolist(),
            won=int(((a[:, 1] == 0) & (b[:, 1] == 1)).sum()),
            lost=int(((a[:, 1] == 1) & (b[:, 1] == 0)).sum()),
            delta=float((b[:, 0] - a[:, 0]).mean()),
        )
    print(role, summary["points"], summary["confidence"]["external - db"], ci, moves["all"], flush=True)
    return dict(
        role=role,
        pin=pin,
        control=CONTROL[role],
        catalogue=CATALOGUE[role],
        strata=strata,
        owners=sha(db.owners),
        family=sha(y["family"]),
        truth=sha(keys),
        match=match,
        summary=summary,
        moves=moves,
        points=points,
        ci=ci,
        program=digest(__file__),
        payload=io.save(ROOT / role / "joint_grades.npz", **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / args.role / "joint_grade.json", scope, **measure(args.role, args.pin))
