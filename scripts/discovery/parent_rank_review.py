"""Post-lock sensitivity of the frozen primary comparison to arm and route allocation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.far_panel_replay import aggregates, grade_rows, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import eligible
from scripts.discovery.parent_rank_judge import ISSUED, lock
from scripts.discovery.parent_rank_run import DEST, ROOT

GRADE = "81636c8b18c3a41db1e92a54ebac90c28c4a67df68c0be9289abb8035d17bbe6"


def main():
    scope = usage.Scope()
    grade = ROOT / "grade.json"
    require(sha(grade) == GRADE, "unbound primary read")
    doc = json.loads(grade.read_bytes())
    paths, release, raw, _ = lock(DEST)
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(targets["truth_key"].equals(panel["truth_key"]), "target axes")
    family = targets["family"].to_numpy()
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(roster.equals(panel["opaque"]), "owner order")
    _, domains = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    sources = domains["source"].head(len(roster)).to_list()

    def read(key):
        values = grade_rows(pl.read_parquet(paths[key]), panel)
        require(values.mean() == doc["scores"][key]["all"]["mrr25"], "changed grade")
        return values

    fitted = read("query-fit_joint")
    old = read("query-old_joint")
    delta = fitted - old
    shuffled = read("placebo-fit_joint") - read("placebo-old_joint")
    contrasts = {
        "intensity_interaction": delta - shuffled,
        "vs_fitted_bridge": fitted - read("query-fit_bridge"),
        "vs_original_bridge": fitted - read("query-old_bridge"),
    }
    report = {k: aggregates(panel, family, v) for k, v in contrasts.items()}
    deleted = {}
    for source in sorted(set().union(*sources)):
        remaining = np.array([source not in roles for roles in sources])
        if remaining.any():
            deleted[source] = {"n": int(remaining.sum()), "rr_change": float(delta[remaining].mean())}
    family_changes = np.asarray([delta[family != k].mean() for k in np.unique(family)])
    result = {
        "grade": GRADE,
        "issue": ISSUED,
        "script": sha(Path(__file__)),
        "contrasts": report,
        "omit_source": deleted,
        "omit_family_range": [float(family_changes.min()), float(family_changes.max())],
        "usage": scope.report(),
        "process": usage.process(),
    }
    out = ROOT / "review.json"
    receipt.write(out, result)
    print(
        {k: v["all"] for k, v in report.items()},
        deleted,
        result["omit_family_range"],
        result["usage"],
        result["process"],
        sha(out),
    )


if __name__ == "__main__":
    main()
