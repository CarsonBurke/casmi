"""Compact reach audit, only after the paired lists, scoring and disposition are locked."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.complement_allocation import OUTPUTS
from scripts.discovery.complement_allocation_judge import LOCK
from scripts.discovery.complement_allocation_run import ROOT, partition
from scripts.discovery.complement_judge import audit_links
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.far_panel_replay import grade_rows
from scripts.discovery.far_proposer_grammar import require, sha

GRADE = "2d03d32b187149c5a01dc82dcf85d55d2bdfc530b9d6e34fcc713d34c36ee9dd"


def main():
    scope = usage.Scope()
    grade = ROOT / "grade.json"
    path = ROOT / "issue.json"
    require(sha(grade) == GRADE and sha(path) == LOCK, "unsigned compact results")
    results = json.loads(grade.read_bytes())
    signature = json.loads(path.read_bytes())
    data = ROOT / "offers.parquet"
    require(sha(data) == signature["offers"] and not results["meets_guard"], "decision changed")
    offers = pl.read_parquet(data)
    owners, scans, held, projection = partition()
    panel = owners[held].rename({"molecule_id": "opaque"})
    raw = scans.partition_by("molecule_id", maintain_order=True)
    roles = {q: keep for questions, keep, _ in projection.values() for q in questions}
    masks = np.stack([roles[q] for q in held])
    require(not masks[:, held].any(), "reserved contributor")
    _, tables = policy()
    rows, counts = audit_links(*expanded(), tables, {"control": masks}, panel, [raw[q] for q in held])
    possible = np.array([v.full_key for v in rows["control"]])
    hits = {}
    for name in OUTPUTS:
        scores = grade_rows(offers.select("molecule_id", pl.col(name).alias("smiles")), panel)
        hits[name] = scores > 0
        require(
            hits[name].sum() == results["summary"][name]["hits"] and not (hits[name] & ~possible).any(),
            "coverage drift",
        )
    any_arm = np.logical_or.reduce(list(hits.values()))
    native = hits["fixed_native"] | hits["full_native"]
    support = dict(
        owners=len(panel),
        eligible=int(possible.sum()),
        all_lists=int(any_arm.sum()),
        native=int(native.sum()),
        missing=int((possible & ~any_arm).sum()),
    )
    out = ROOT / "bound.json"
    require(not out.exists(), "fresh report")
    doc = {
        "label": GRADE,
        "code": sha(Path(__file__)),
        "support": support,
        "witness": counts,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(out, doc)
    print(sha(out), support, counts, doc["usage"], doc["process"])


if __name__ == "__main__":
    main()
