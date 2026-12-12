"""Paired evaluation of locked reader deltas at both Duplex operating points."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import deployment_repeat_grade as cells
from scripts.discovery import duplex_regate_joint_grade as benchmark
from scripts.discovery import peak_duplex_issue as issue
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

CONTROL = dict(
    history="93f4e877f0b724fed8e112563f63495a14b58f026cf13ef2adef2f96df765b2d",
    prospective="c51630d947e07b10df7aa8590f3c4755bee04c81105454a0aec4b96d16748390",
)
ROOT = issue.ROOT


def open_all(pin):
    doc = json.loads(checked(ROOT / "issue.json", pin).read_bytes())
    require(
        doc["program"] == digest(issue.__file__)
        and doc["pricing"] == digest(issue.peak_reprice.__file__)
        and doc["pairs"] == [list(x) for x in issue.PAIRS]
        and doc["base"] == issue.layout.PIN
        and doc["fits"] == issue.FITS
        and not doc["promotion"],
        "price drift",
    )
    panels = {}
    for role in io.ROLES:
        r = doc["reports"][role]
        db, x, p = issue.writer.sealed(role, doc["base"])
        require(
            r["group"] == sha(p.group)
            and r["index"] == sha(x.index)
            and r["owners"] == sha(db.owners)
            and r["sid"] == sha(db.sid),
            "support mismatch",
        )
        fresh = io.load(ROOT / role / "readers.npz", r["payload"])
        out = issue.prices(p, fresh.delta)
        require(all(np.array_equal(z, getattr(fresh, k)) for k, z in out.items()), "changed issued order")
        panels[role] = (db, x, p, out)
    return panels


def grade(role, panel):
    db, x, p, out = panel
    root = benchmark.ROOT / role
    old = json.loads(checked(root / "joint_grade.json", CONTROL[role]).read_bytes())
    base = io.load(root / "joint_grades.npz", old["payload"])
    _, y, sk, keys = benchmark.dbgrade.benchmark(role, db)
    require(
        sha(y["family"]) == old["family"]
        and sha(db.owners) == old["owners"]
        and sha(keys) == old["truth"]
        and old["pin"] == issue.layout.PIN,
        "changed baseline labels",
    )
    hits, match = benchmark.previous.target(db, x, sk, keys)
    y["mask_oxygen_rich"] = cells.chemistry(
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
    summary, arrays = benchmark.judge.summarize(role, y, p.group, hits, out.items(), issue.PAIRS)
    for arm in ("db", "external"):
        idx = summary["arms"].index(arm)
        ref = old["summary"]["arms"].index(arm)
        require(np.array_equal(arrays["credits"][idx], base.credits[ref]), "control drift")
    print(role, summary["points"], summary["confidence"], flush=True)
    return dict(
        owners=sha(db.owners),
        family=sha(y["family"]),
        targets=sha(hits),
        match=match,
        summary=summary,
        payload=io.save(ROOT / role / "credits.npz", **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    pin = parser.parse_args().pin
    with usage.Scope() as scope, threadpool_limits(limits=1):
        panels = open_all(pin)
        results = {r: grade(r, x) for r, x in panels.items()}
    io.publish(ROOT / "grade.json", scope, results=results, base=CONTROL, issue=pin, program=digest(__file__))
