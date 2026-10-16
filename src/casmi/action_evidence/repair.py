"""Budgeted mapped proposals followed by mandatory independent-scoring accounting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.action_evidence.chemistry import relocate
from casmi.action_evidence.data import load_groups, sha256, write_json
from casmi.action_evidence.runtime import FrozenStore, cell_metrics, ranking_metrics
from casmi.chem import metric_key


def propose(packet: Path, scored: Path, out: Path, parents: int = 3, budget: int = 32):
    """No truth enters proposal enumeration, localization, priority or deduplication.

    Priority allocates edits to low signed local-evidence regions. It is a feedback
    heuristic, not a trained prediction that an edit improves correctness. Products
    still need actual action-model scoring and an independent final scorer.
    """
    if parents < 1 or budget < 1:
        raise ValueError("positive parent and proposal budgets required")
    if out.exists():
        raise FileExistsError(out)
    source = json.loads((scored / "receipt.json").read_text())
    if source["packet_sha256"] != sha256(packet / "manifest.json"):
        raise ValueError("parent scores belong to another population")
    for name, field in (("scores.parquet", "scores_sha256"), ("local.npy", "local_sha256")):
        if sha256(scored / name) != source[field]:
            raise ValueError(f"parent score bytes changed: {name}")
    queries, _ = load_groups(packet)
    store = FrozenStore(packet)
    scored_rows = pl.read_parquet(scored / "scores.parquet").with_row_index("local_row")
    local = np.load(scored / "local.npy", mmap_mode="r")
    groups = {}
    for row in scored_rows.iter_rows(named=True):
        if row["supported"]:
            groups.setdefault(row["query_id"], []).append(row)
    witnesses, additions, diagnostics = [], [], []
    for query_id, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: (-row["action_score"], row["metric_key"]))
        already = {row["metric_key"] for row in rows}
        proposals = {}
        attempted = 0
        for row in rows[:parents]:
            molecule = store.molecule(row["smiles"])
            member = molecule["member"]
            contribution = local[row["local_row"], :len(member)]
            for action in relocate(row["smiles"]):
                attempted += 1
                key = metric_key(action.product_smiles)
                if key in already:
                    continue
                u, v = (i - 1 for i in action.removed_bond)
                x, y = (i - 1 for i in action.added_bond)
                changed = (member[:, u] != member[:, v]) | (member[:, x] != member[:, y])
                priority = -float(contribution[changed].mean()) if changed.any() else 0.
                witness = {"query_id": query_id, "parent_metric_key": row["metric_key"],
                           "product_metric_key": key, "priority": priority,
                           "changed_retained_fragments": int(changed.sum()), **action.record()}
                if key not in proposals or priority > proposals[key]["priority"]:
                    proposals[key] = witness
        selected = sorted(proposals.values(), key=lambda p: (-p["priority"], p["product_smiles"]))[:budget]
        witnesses.extend(selected)
        additions.extend({"query_id": query_id, "smiles": witness["product_smiles"],
                          "metric_key": witness["product_metric_key"], "origin": "mapped_evidence_relocation"}
                         for witness in selected)
        diagnostics.append({"query_id": query_id, "enumerated_actions": attempted,
                            "novel_metric_keys": len(proposals), "retained_proposals": len(selected)})
    out.mkdir(parents=True)
    base_candidates = pl.read_parquet(packet / "candidates.parquet").filter(
        pl.col("query_id").str.starts_with("eval:"))
    combined = base_candidates
    if additions:
        combined = pl.concat([base_candidates, pl.DataFrame(additions).select(base_candidates.columns)])
    combined.write_parquet(out / "candidates.parquet")
    pl.DataFrame([q for q in queries if q["split"] != "train"]).write_parquet(out / "queries.parquet")
    # Only new chemistry is exported. Immutable parent arrays stay in place and are
    # bound by digest; this avoids re-encoding/re-copying the entire original pool.
    new_smiles = sorted({a["smiles"] for a in additions if not store.contains(a["smiles"])})
    pl.DataFrame({"smiles": new_smiles}, schema={"smiles": pl.String}).write_parquet(out / "molecules.parquet")
    write_json(out / "actions.json", witnesses)
    write_json(out / "diagnostics.json", diagnostics)
    manifest = json.loads((packet / "manifest.json").read_text())
    manifest.update({"schema": "action-evidence-repair-v1", "base_frozen_packet": str(packet.resolve()),
                     "base_frozen_sha256": sha256(packet / "frozen/manifest.json"),
                     "proposer_checkpoint_sha256": source["checkpoint_sha256"],
                     "parent_scores_sha256": source["scores_sha256"],
                     "evaluation_truth_inserted": False, "repair_budget": budget, "repair_parents": parents,
                     "train_queries": 0, "candidate_rows": combined.height,
                     "actions_sha256": sha256(out / "actions.json"),
                     "outputs": {name: sha256(out / name) for name in
                                 ("queries.parquet", "candidates.parquet", "molecules.parquet")}})
    write_json(out / "manifest.json", manifest)


def independent_evaluate(packet: Path, scores: Path, scorer_receipt: Path, out: Path):
    """Independent scorer supplies exact full-pool rows, including explicit failures.

    Receipt must bind candidate bytes, score bytes, and a separately trained final
    checkpoint. This validates accounting, not eligibility of upstream training;
    scorer provenance remains part of the experiment protocol.
    """
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((packet / "manifest.json").read_text())
    receipt = json.loads(scorer_receipt.read_text())
    if receipt["candidate_sha256"] != sha256(packet / "candidates.parquet"):
        raise ValueError("independent scorer used another candidate pool")
    if receipt["scores_sha256"] != sha256(scores):
        raise ValueError("independent score bytes changed")
    if receipt["checkpoint_sha256"] == manifest["proposer_checkpoint_sha256"]:
        raise ValueError("the proposer cannot serve as its independent final scorer")
    if not receipt.get("training_provenance"):
        raise ValueError("independent training provenance is required")
    queries, groups = load_groups(packet)
    scored = pl.read_parquet(scores)
    required = {"query_id", "metric_key", "score", "supported"}
    if not required <= set(scored.columns):
        raise ValueError(f"independent scores require {sorted(required)}")
    expected = {(q, row["metric_key"]) for q, rows in groups.items() for row in rows if row["metric_key"] is not None}
    actual_rows = scored.select("query_id", "metric_key").rows()
    if len(actual_rows) != len(set(actual_rows)) or set(actual_rows) != expected:
        raise ValueError("independent scorer must account exactly once for every candidate identity")
    rows = [{**row, "supported": bool(row["supported"] and np.isfinite(row["score"])),
             "action_score": row["score"] if row["supported"] and np.isfinite(row["score"]) else -np.inf}
            for row in scored.iter_rows(named=True)]
    metrics = ranking_metrics(queries, rows)
    out.mkdir(parents=True)
    pl.DataFrame(metrics).write_parquet(out / "per_query.parquet")
    write_json(out / "receipt.json", {"independent_scorer_receipt_sha256": sha256(scorer_receipt),
                                      "packet_sha256": sha256(packet / "manifest.json"),
                                      "query_count": len(metrics),
                                      "unweighted_mrr": float(np.mean([r["rr"] for r in metrics])),
                                      "unweighted_mrr25": float(np.mean([r["rr25"] for r in metrics])),
                                      "cells": cell_metrics(metrics),
                                      "pool_recall": float(np.mean([r["pool_recall"] for r in metrics]))})
