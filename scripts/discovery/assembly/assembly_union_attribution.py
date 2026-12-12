"""Post-lock decomposition of paid reciprocal rank over the observed proposal support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from scripts.discovery.assembly_union import ROLES
from scripts.discovery.assembly_union_judge import ISSUED, lock, matches, paid
from scripts.discovery.assembly_union_run import DEST, ROOT
from scripts.discovery.far_panel_replay import inputs, load
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_stress import eligible
from scripts.discovery.ring_assembly_source import audit

GRADE = "07814f8662c9506b4b53cfe5b6d5df4d3d5e382a07a658f96e4aaced7b1c79af"


def summarize(difference, cases, selected):
    membership = np.stack(list(cases.values()))
    require(np.all(membership.sum(axis=0) == 1), "overlapping or missing owners")
    return {
        label: {"n": int((active & selected).sum()), "rr": float((difference * active)[selected].mean())}
        for label, active in cases.items()
    }


def measure(arms, measured, selected):
    query, placebo = arms["query"], arms["placebo"]
    fitted, baseline = query["union"], query["parent"]
    new, old = fitted > 0, baseline > 0
    require(not (old & ~measured).any(), "parent outside source support")
    delta = summarize(
        fitted - baseline,
        {
            "outside": new & ~measured,
            "missed": new & ~old & measured,
            "shared": new & old,
            "lost": old & ~new,
            "neither": ~(new | old),
        },
        selected,
    )
    q, p = (np.logical_or.reduce([v[role] > 0 for role in ROLES]) for v in (query, placebo))
    intensity = summarize(
        fitted - placebo["union"],
        {
            "shared": q & p,
            "factual_only": q & ~p,
            "placebo_only": p & ~q,
            "neither": ~(q | p),
        },
        selected,
    )
    return {"vs_parent": delta, "intensity": intensity}


def main():
    scope = usage.Scope()
    grade = ROOT / "grade.json"
    require(sha(grade) == GRADE, "primary grade drift")
    metadata = json.loads(grade.read_bytes())
    original, lists, release = lock(DEST)
    _, panel, _ = inputs(release["population"])
    roster = original["query"]["molecule_id"]
    require(roster.equals(panel["opaque"]), "axis drift")
    raw = load("query/test.parquet")
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    measured, _ = audit(
        panel,
        raw.partition_by("molecule_id", maintain_order=True),
        load_index(BASE, INDEX_SHA),
        {"matched": roles["matched"]},
    )
    available = np.logical_or.reduce(measured[1])
    require(available.sum() == 114, "support drift")
    answers = matches(panel, lists)
    arms = {
        arm: {name: paid(rows, answers)[0] for name, rows in values.items()} for arm, values in lists.items()
    }
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    masks = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }
    results = {}
    for label, mask in masks.items():
        values = measure(arms, available, mask)
        for key, reference in {
            "vs_parent": metadata["contrasts"]["query"]["parent"],
            "intensity": metadata["sensitivity"]["intensity"],
        }.items():
            total = sum(row["rr"] for row in values[key].values())
            require(abs(total - reference[label]["mrr25"]) < 1e-12, "paired contrast mismatch")
        results[label] = values
    report = {
        "issue": ISSUED,
        "grade": GRADE,
        "script": sha(Path(__file__)),
        "results": results,
        "process": usage.process(),
        "usage": scope.report(),
    }
    path = ROOT / "attribution.json"
    receipt.write(path, report)
    print(sha(path), results["all"], results["natural"], report["process"], report["usage"])


if __name__ == "__main__":
    main()
