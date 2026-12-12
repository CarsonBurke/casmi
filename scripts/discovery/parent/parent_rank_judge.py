"""Frozen comparison of source-disjoint parent ranking. No feedback to training or issue."""

from __future__ import annotations

import hashlib
import io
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
from scripts.discovery.far_proposer_source_judge import sealed
from scripts.discovery.far_proposer_stress import DOMAINS, eligible
from scripts.discovery.parent_rank import OUTPUTS
from scripts.discovery.parent_rank_run import ARMS, DEST, FITTED, ISSUER, model_index, models
from scripts.discovery.ring_assembly_source import audit

ISSUED = "5c5fb4324aab4100d36f495f120f22de1a37e2a39a0736c095482163421fe8df"


def lock(folder):
    proof = folder / "issue.json"
    require(sha(proof) == ISSUED, "unlocked paired issue")
    doc = json.loads(proof.read_bytes())
    require(doc["models"] == FITTED and doc["masks"] == DOMAINS and doc["release"] == RELEASE, "role drift")
    require(doc["runner"] == sha(Path(__file__).with_name("parent_rank_run.py")), "controller drift")
    require(doc["issuer"] == sha(ISSUER), "issuer drift")
    release = bound(RELEASE)
    paths = {}
    for arm in ARMS:
        for output in OUTPUTS:
            key = arm + "-" + output
            path = folder / f"{key}.parquet"
            require(sha(path) == doc["proofs"][key], "changed list")
            check_binding(path, arm, release["outputs"])
            metadata = pl.read_parquet_metadata(path)
            require(metadata["name"] == key and metadata["projected_fit"] == DOMAINS, "wrong projection")
            require(metadata["fitted"] == FITTED and metadata["issuer"] == sha(ISSUER), "wrong model")
            paths[key] = path
    old, _ = sealed()
    for arm in ARMS:
        expected = pl.read_parquet(old["matched"][arm])
        require(expected.equals(pl.read_parquet(paths[arm + "-old_bridge"])), "bridge replay drift")
    weights, masks = models()
    raw = load("query/test.parquet")
    roster = raw["molecule_id"].unique(maintain_order=True)
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    groups, counts = np.unique(roles["matched"], axis=0, return_counts=True)
    for log, keep, n in zip(doc["groups"], groups, counts, strict=True):
        idx = model_index(masks, keep)
        buf = io.BytesIO()
        np.save(buf, weights[idx])
        require(
            log["fit"]["weights.npy"] == hashlib.sha256(buf.getvalue()).hexdigest(), "wrong deployed weights"
        )
        require(
            log["index"] == idx and log["owners"] == int(keep.sum()) and log["queries"] == n, "group drift"
        )
    return paths, release, raw, roles


def grade():
    scope = usage.Scope()
    paths, release, raw, masks = lock(DEST)
    _, panel, _ = inputs(release["population"])
    target = load("judge/targets.parquet")
    require(target["truth_key"].equals(panel["truth_key"]), "target axes")
    families = target["family"].to_numpy()
    table = load_index(BASE, INDEX_SHA)
    matches, counts = audit(panel, raw.partition_by("molecule_id", maintain_order=True), table, masks)
    bridge, ring = matches[1]
    closure = {"bridge": bridge, "ring": ring, "joint": bridge | ring}
    require([int(v.sum()) for v in closure.values()] == [89, 31, 114], "support drift")
    rr, report = {}, {}
    for key, path in paths.items():
        values = grade_rows(pl.read_parquet(path), panel)
        support = closure[key.split("_")[-1]]
        require(np.all((values == 0) | support), "impossible issued hit")
        rr[key] = values
        report[key] = aggregates(panel, families, values)
    contrasts = {}
    for route, reached in closure.items():
        a, b = (rr["query-" + mode + "_" + route] for mode in ("old", "fit"))
        placebo = rr["placebo-fit_" + route]
        contrasts[route] = {
            "support": int(reached.sum()),
            "removed": int(((a > 0) & (b == 0)).sum()),
            "added": int(((b > 0) & (a == 0)).sum()),
            "old_only_rr_wins": int((a > b).sum()),
            "fit_only_rr_wins": int((b > a).sum()),
            "fit_minus_old": aggregates(panel, families, b - a),
            "fit_minus_placebo": aggregates(panel, families, b - placebo),
            "hit_change": aggregates(panel, families, (b > 0).astype(float) - (a > 0).astype(float)),
        }
        print(
            route,
            "hits",
            int((a > 0).sum()),
            int((b > 0).sum()),
            int((placebo > 0).sum()),
            "delta",
            contrasts[route]["fit_minus_old"]["all"],
            flush=True,
        )
    doc = {
        "issued": ISSUED,
        "judge": sha(Path(__file__)),
        "scores": report,
        "contrasts": contrasts,
        "crosscheck": counts,
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = DEST.parent / "grade.json"
    receipt.write(path, doc)
    print(sha(path), doc["usage"], doc["process"])


if __name__ == "__main__":
    grade()
