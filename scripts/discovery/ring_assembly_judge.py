"""Grade only the frozen ring outputs. No answer or panel routines belong to the writer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.far_panel_replay import (
    RELEASE,
    aggregates,
    bound,
    check_binding,
    grade_rows,
    inputs,
    load,
)
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_judge import lock as bridge_lock
from scripts.discovery.ring_assembly_bound import RingBound, summary
from scripts.discovery.ring_assembly_run import ARMS, DEST, ISSUER, SIGNAL
from scripts.discovery.ring_assembly_search import SIGNAL_SHA

ISSUED = "6f12fdf340b698c8187ba84f6abd66e3bbd753fda0ca8a57f5be37c58eee2951"


def lock(folder):
    path = folder / "issue.json"
    require(sha(path) == ISSUED, "unsigned ring issue")
    doc = json.loads(path.read_bytes())
    require(doc["release"] == RELEASE, "different projection")
    require(doc["runner"] == sha(Path(__file__).with_name("ring_assembly_run.py")), "runner drift")
    require(sha(BASE / "issued" / SIGNAL[1]) == SIGNAL_SHA, "signal drift")
    proposals = {}
    for arm in ARMS:
        report = doc["arms"][arm]
        path = folder / f"{arm}.parquet"
        require(report["proposal"] == sha(path), "changed proposal")
        require(report["issuer"] == sha(ISSUER), "issuer drift")
        require(report["chemistry"] == sha(ISSUER.with_name("ring_assembly.py")), "chemistry drift")
        require(report["signal"] == SIGNAL_SHA and report["index"] == INDEX_SHA, "changed fit")
        proposals[arm] = path
    require(doc["arms"]["query"]["pairs"] == doc["arms"]["placebo"]["pairs"], "mass drift")
    return proposals


def grade():
    scope = usage.Scope()
    rings = lock(DEST)
    bridges, _ = bridge_lock()
    release = bound(RELEASE)
    for arm in ARMS:
        check_binding(rings[arm], arm, release["outputs"])
        check_binding(bridges[arm], arm, release["outputs"])
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(targets["truth_key"].equals(panel["truth_key"]), "answer order")
    family = targets["family"].to_numpy()
    query = load("query/test.parquet")
    require(query["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "query order")
    data = load_index(BASE, INDEX_SHA)
    bounder = RingBound(data)
    stats, matches, counts = bounder.audit(
        [None] * len(panel), panel, query.partition_by("molecule_id", maintain_order=True)
    )
    old, new = matches
    require(old.sum() == 234 and old[stats[1] == 1].sum() == 101, "bridge closure drift")
    print("closure", summary(stats, matches, slice(None)), flush=True)
    rr = {k: grade_rows(pl.read_parquet(v), panel) for k, v in rings.items()}
    base_rr = grade_rows(pl.read_parquet(bridges["query"]), panel)
    require((base_rr > 0).sum() == 122, "bridge proposal drift")
    for arm in ARMS:
        require(np.all((rr[arm] == 0) | new | (stats[0] == 0)), "unexplained ring hit")
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    coverage = {}
    for label, mask in {
        "all": np.ones(len(panel), bool),
        "cyclic": stats[1] == 1,
        "acyclic": (stats[0] == 1) & (stats[1] == 0),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }.items():
        counts_here = summary(stats, matches, mask)
        hit = (rr["query"] > 0) & mask
        counts_here.update(
            ring_hits=int(hit.sum()),
            placebo_hits=int(((rr["placebo"] > 0) & mask).sum()),
            ring_hits_outside_bridge_closure=int((hit & ~old).sum()),
            extra_hits_vs_bridge_list=int((hit & (base_rr == 0)).sum()),
            extra_families=len(np.unique(family[mask & new & ~old])),
        )
        coverage[label] = counts_here
    graded = {k: aggregates(panel, family, values) for k, values in rr.items()}
    graded["paired"] = aggregates(panel, family, rr["query"] - rr["placebo"])
    graded["added_closure"] = aggregates(panel, family, (new & ~old).astype(np.float64))
    report = {
        "issuer": ISSUED,
        "judge": sha(Path(__file__)),
        "bound": sha(Path(__file__).with_name("ring_assembly_bound.py")),
        "coverage": coverage,
        "graded": graded,
        "counts": counts,
        "process": usage.process(),
        "usage": scope.report(),
    }
    destination = DEST.parent / "grade.json"
    receipt.write(destination, report)
    print(coverage, graded["paired"]["all"], report["usage"], report["process"], sha(destination))


if __name__ == "__main__":
    grade()
