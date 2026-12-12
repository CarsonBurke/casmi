"""Paired grade of full regenerated proposals vs matched fixed C/W and original incumbent."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_race_generated as writer
from scripts.discovery import retrieval_race_physical_grade as old
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = writer.ROOT
PINS = {
    "history": "eff1c4ca06477630f97aa07971d58af716425c888cd0b99451f9480091c52488",
    "prospective": "8c36bc2137e82b1a21e60e6c35bab305b695257d08c8dfce7492d96f5204da2f",
}
PAIRS = (
    ("fresh", "duplex"),
    ("fresh", "fixed"),
    ("fresh", "db"),
    ("fresh_c", "fixed_c"),
    ("fresh", "fresh_c"),
)


def run(role, pin):
    db, x, prices = writer.sealed(role, pin)
    fixed = json.loads(checked(ROOT / role / "grade.json", PINS[role]).read_bytes())
    require(fixed["pin"] == writer.CATALOGUE and fixed["program"] == digest(old.__file__), "changed control")
    baseline = io.load(ROOT / role / "grades.npz", fixed["payload"])
    _, y, sk, keys = old.standard.benchmark(role, db)
    require(
        sha(y["family"]) == fixed["family"]
        and sha(db.owners) == fixed["owners"]
        and sha(keys) == fixed["truth"],
        "changed axis",
    )
    masks = old.masks_for(role, db, y)
    hits, match = old.standard.previous.target(db, x, sk, keys)
    known = old.standard.previous.composition(y["known"], prices.formula)
    active = hits & np.isfinite(prices.external)
    source = np.where(active.any(1), active.argmax(1) // 128, -1)
    credits = {}
    losses = {}
    for k in writer.prior.ARMS:
        credits[k], losses[k] = old.base.decompose(getattr(prices, k), hits, prices.group, known)
    require(np.array_equal(credits["db"], baseline.three_db), "different three-way reader")
    data = dict(
        duplex=baseline.duplex_external,
        fixed=baseline.three_external,
        db=credits["db"],
        fixed_c=baseline.three_c,
        fresh_c=credits["c"],
        fresh=credits["external"],
    )
    summary = old.summary(role, y, masks, data, PAIRS)
    checks = {}
    for key, m in masks.items():
        if not m.any():
            continue
        checks[key] = dict(
            activated=[int((m & (source == j)).sum()) for j in range(3)],
            paid=[int((m & (source == j) & (credits["external"][:, 0] > 0)).sum()) for j in range(3)],
            first=[int((m & (source == j) & (credits["external"][:, 1] == 1)).sum()) for j in range(3)],
            restored=int((m & (data["fixed"][:, 0] == 0) & (data["fresh"][:, 0] > 0)).sum()),
            dropped=int((m & (data["fixed"][:, 0] > 0) & (data["fresh"][:, 0] == 0)).sum()),
            loss=losses["external"][m].mean(0).tolist(),
        )
    extras = old.summary(role, y, masks, credits, writer.prior.PAIRS)
    print(role, summary["points"], summary["confidence"]["fresh - duplex"], checks["all"], flush=True)
    return dict(
        pin=pin,
        role=role,
        control=PINS[role],
        summary=summary,
        alternatives=extras,
        checks=checks,
        match=match,
        program=digest(__file__),
        owners=sha(db.owners),
        truth=sha(keys),
        family=sha(y["family"]),
        payload=io.save(ROOT / role / "fresh_grades.npz", source=source, **credits),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=io.ROLES)
    p.add_argument("pin")
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / args.role / "fresh_grade.json", scope, **run(args.role, args.pin))
