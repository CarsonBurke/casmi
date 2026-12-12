"""Paired incumbent audit after blind series-to-slot matching."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import series_v13 as issue
from scripts.discovery import system_grade
from scripts.discovery import v13_scalar_audit as audit

io = issue.io
PIN = "c92cd29a18d43e57619af17c9d8d2a2f44859008ffdbe80de63f06c42fe98e47"


def run(scope):
    doc = json.loads(checked(issue.ROOT / "v13.json", PIN).read_bytes())
    io.require(doc["program"] == io.digest(issue.__file__) and doc["issuer"] == issue.PIN, "issuer mismatch")
    out = io.load(issue.ROOT / "v13.npz", doc["payload"])
    owners, rows, _, loc, _ = issue.matching.menu.literal(("mk", "score", "member", "written"))
    owner = loc[0]
    io.require(
        doc["owner"] == io.sha(owner)
        and doc["owners"] == io.sha(owners)
        and doc["tie"] == io.sha(rows["ik14"].to_numpy().astype("S14"))
        and doc["score"] == io.sha(rows["score"].to_numpy().astype(float))
        and np.array_equal(out.hyp, ~(rows["member"] & ~rows["written"]).to_numpy()),
        "order mismatch",
    )
    panel = audit.align(owners)
    hit = rows["mk"].to_numpy().astype("S14") == panel["truth_key"].to_numpy().astype("S14")[owner]
    io.require(hit.sum() == 792 and np.bincount(owner[hit]).max() == 1, "different incumbent")
    start = np.r_[0, np.bincount(owner).cumsum()]
    masks = {
        k: v
        for k, v in audit.cells(panel).items()
        if k in ("all", "c3", "C3_np", "C3_e180", "v13_C1C2", "C2_np", "C2_e180", "C1")
    }
    scores = {}
    moves = {}
    for name in doc["order"]:
        idx = getattr(out, name)
        match = np.flatnonzero(hit[idx])
        i = owner[idx[match]]
        rank = match - start[i] + 1
        z = np.zeros(len(owners))
        z[i] = np.where(rank <= 25, 1 / rank, 0)
        scores[name] = z
        delta = z - scores["v13"]
        moves[name] = dict(
            more=int((delta > 0).sum()),
            less=int((delta < 0).sum()),
            first_added=int(((delta > 0) & (z == 1)).sum()),
            first_lost=int(((delta < 0) & (scores["v13"] == 1)).sum()),
        )
    io.require(
        np.allclose(scores["v13"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-8), "prior mismatch"
    )
    stats = system_grade.intervals(
        panel["merged_family"].to_numpy(), masks, scores, [(k, "v13") for k in doc["order"][1:]]
    )
    stats_contact = {}
    for key, m in masks.items():
        active = m[owner] & (out.votes[:, 0] > 0)
        stats_contact[key] = dict(
            overlap=int(active.sum()),
            correct=int((hit & active).sum()),
            multiple=int((hit & active & (out.votes[:, 0] >= 2)).sum()),
            hypothesis=int((hit & active & out.hyp).sum()),
        )
    print(stats_contact, flush=True)
    print(stats["contrasts"]["fixed_0.75 - v13"]["exact"], flush=True)
    io.publish(
        issue.ROOT / "v13_grade.json",
        scope,
        program=io.digest(__file__),
        stage=PIN,
        contact=stats_contact,
        movement=moves,
        stats=stats,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
