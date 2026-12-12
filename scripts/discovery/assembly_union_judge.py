"""Exact paid-slot scoring and support diagnostics on the frozen matched candidate logs."""

from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from scripts.discovery.assembly_union import LIMIT, OUTPUTS, ROLES, pad
from scripts.discovery.assembly_union_run import ARMS, DEST, ISSUER, LOCKS, ROOT, signed_inputs
from scripts.discovery.cross_source_judge import exact, locked, policy, read
from scripts.discovery.cross_source_mixed_judge import audit as mixed_audit
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.far_panel_replay import RELEASE, aggregates, check_binding, grade_rows, inputs, load
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_source_judge import sealed
from scripts.discovery.far_proposer_stress import eligible
from scripts.discovery.ring_assembly_source import audit as measured_audit

ISSUED = "43246165442f435abdf3053f6dd1e74e3300ee314b682377f58e3120efb4a56b"


def lock(root):
    path = root / "issue.json"
    require(sha(path) == ISSUED, "unlocked union")
    doc = json.loads(path.read_bytes())
    require(doc["runner"] == sha(Path(__file__).with_name("assembly_union_run.py")), "runner drift")
    require(
        doc["release"] == RELEASE and doc["locks"] == LOCKS and doc["ranker"] == sha(ISSUER), "role drift"
    )
    originals, release = signed_inputs()
    result = {}
    for arm in ARMS:
        path = root / f"{arm}.parquet"
        proof = doc["arms"][arm]
        require(sha(path) == proof["output"], "changed proposal")
        require(pl.read_parquet_metadata(path)["source"] == proof["input"], "input drift")
        full = pl.read_parquet(path)
        require(full["molecule_id"].equals(originals[arm]["molecule_id"]), "roster mismatch")
        result[arm] = {k: full[k].to_list() for k in OUTPUTS}
        for k in ROLES:
            require(result[arm][k] == [pad(v) for v in originals[arm][k].to_list()], "policy drift")
    return originals, result, release


def matches(panel, lists):
    """One grouped key lookup for distinct logged spellings on both arms."""
    spells = []
    for q in range(len(panel)):
        drawn = {s for arm in ARMS for role in ROLES for s in lists[arm][role][q] if s}
        for arm in ARMS:
            visible = {s for role in ROLES for s in lists[arm][role][q] if s}
            for key in OUTPUTS:
                row = lists[arm][key][q]
                require(
                    len(row) == LIMIT and all(v is None or v in visible for v in row), "off-policy candidate"
                )
        spells.append(sorted(drawn))
    owners = np.repeat(np.arange(len(panel)), list(map(len, spells)))
    values = list(chain.from_iterable(spells))
    labels = keys_sharing(
        values, panel["smiles"].to_list(), workers=grant(), groups=owners, target_groups=np.arange(len(panel))
    )
    truth = panel["truth_key"].to_numpy().astype("S14")
    correct = [set() for _ in panel["smiles"]]
    for i, s, key in zip(owners, values, labels, strict=True):
        if key and key == truth[i]:
            correct[i].add(s)
    return correct


def paid(rows, correct):
    """Charge every position, including internal abstentions and repeated keys."""
    rr = np.zeros(len(rows))
    count = np.zeros(len(rows), int)
    empty = np.zeros(len(rows), int)
    for q, (offers, hits) in enumerate(zip(rows, correct, strict=True)):
        require(len(offers) == LIMIT, "incorrect position budget")
        for rank, name in enumerate(offers, 1):
            if name is None:
                empty[q] += 1
            elif name in hits:
                if not count[q]:
                    rr[q] = 1 / rank
                count[q] += 1
    return rr, count, empty


def closure(raw, panel):
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(roster.equals(panel["opaque"]), "query order")
    masks, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    groups = raw.partition_by("molecule_id", maintain_order=True)
    arms = locked()
    spec, tables = policy()
    winners, _ = exact(groups, panel, spec, tables, arms["query"]["legal"], read(arms, len(panel)))
    pure = np.array([bool(codes) for codes in winners])
    subset = {"matched": masks["matched"]}
    _, combined, _, _ = mixed_audit(*expanded(), tables, subset, panel, groups)
    raw_hits, _ = measured_audit(panel, groups, load_index(BASE, INDEX_SHA), subset)
    bridge, ring = raw_hits[1]
    require(pure.sum() == 36 and bridge.sum() == 89 and ring.sum() == 31, "closure drift")
    return bridge | ring, pure, combined["matched"]


def support_summary(panel, rr, closures, counts):
    measured, pure, mixed = closures
    available = measured | pure | mixed
    base = rr["parent"] > 0
    issued = rr["union"] > 0
    logs = np.logical_or.reduce([rr[k] > 0 for k in ROLES])
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    summary = {}
    for name, sel in {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }.items():

        def n(mask, sel=sel):
            return int((mask & sel).sum())

        summary[name] = {
            "n": int(sel.sum()),
            "measured": n(measured),
            "pure": n(pure),
            "mixed": n(mixed),
            "available": n(available),
            "logged_any": n(logs),
            "issued": n(issued),
            "outside_measured": n(issued & ~measured),
            "outside_measured_pure": n(issued & ~measured & ~pure),
            "new_support": n(available & ~measured),
            "introduced": n(issued & ~base),
            "lost": n(base & ~issued),
            "missed_upstream": n(available & ~logs),
            "crowded": n(logs & ~issued),
            "empty": n(counts[2] == LIMIT),
            "null_slots": int(counts[2][sel].sum()),
            "repeat_hits": n(counts[1] > 1),
            "missed_by_all_measured_offers": n(issued & ~base & (rr["site"] == 0)),
            "only_in_role": {
                k: n(issued & (rr[k] > 0) & np.logical_and.reduce([rr[r] == 0 for r in ROLES if r != k]))
                for k in ROLES
            },
            "lost_from_role": {k: n(~issued & (rr[k] > 0)) for k in ROLES},
        }
    return summary


def main():
    scope = usage.Scope()
    originals, lists, release = lock(DEST)
    prior, _ = sealed()
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(targets["truth_key"].equals(panel["truth_key"]), "answer order")
    families = targets["family"].to_numpy()
    correct = matches(panel, lists)
    closures = closure(load("query/test.parquet"), panel)
    scores, contrasts, coverage, both = {}, {}, {}, {}
    for arm in ARMS:
        require(originals[arm]["molecule_id"].equals(panel["opaque"]), "axis drift")
        metrics = {k: paid(rows, correct) for k, rows in lists[arm].items()}
        rr = both[arm] = {k: values[0] for k, values in metrics.items()}
        for role, allowed in zip(ROLES, (closures[0], *closures), strict=True):
            require(not ((rr[role] > 0) & ~allowed).any(), "unsupported key")
            frozen = originals[arm].select("molecule_id", pl.col(role).alias("smiles"))
            require(np.array_equal(rr[role], grade_rows(frozen, panel)), "component grading mismatch")
        coverage[arm] = support_summary(panel, rr, closures, metrics["union"])
        scores[arm] = {k: aggregates(panel, families, value) for k, value in rr.items()}
        contrasts[arm] = {
            k: aggregates(panel, families, rr["union"] - value) for k, value in rr.items() if k != "union"
        }
    q, p = both["query"], both["placebo"]
    check_binding(prior["original"]["query"], "query", release["outputs"])
    historical = grade_rows(pl.read_parquet(prior["original"]["query"]), panel)
    comparisons = {
        "intensity": q["union"] - p["union"],
        "intensity_interaction": q["union"] - q["parent"] - p["union"] + p["parent"],
        "unrestricted_bridge": q["union"] - historical,
        "hit_vs_parent": (q["union"] > 0).astype(float) - (q["parent"] > 0),
    }
    report = {
        "issued": ISSUED,
        "script": sha(Path(__file__)),
        "scores": scores,
        "coverage": coverage,
        "contrasts": contrasts,
        "sensitivity": {k: aggregates(panel, families, v) for k, v in comparisons.items()},
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = ROOT / "grade.json"
    receipt.write(path, report)
    print(
        sha(path),
        coverage["query"]["all"],
        scores["query"]["union"]["all"],
        contrasts["query"]["parent"]["all"],
        report["usage"],
        report["process"],
    )


if __name__ == "__main__":
    main()
