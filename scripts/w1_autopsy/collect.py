"""Aggregate authenticated W1 family subsets and paired leave-one-group-out effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.inputs import FOLDS_SHA
from scripts.w1_autopsy.report import V3, rank, role

BASE = ("full", "nopop", "noprov", "v2_norag", "v2_rag")
# This exact runner recorded the worker grant in params but used one thread per booster.
FIRST_SINGLE_THREAD_SOURCE = "16e2b8c73df1912566b55f30351bffea29b3c17b587272465784f20c0461208f"


def _load_fit(fit_dir: Path, plan_digest: dict, candidate_digest: dict, expected_recipes: list[dict],
              arm: str, features: list[str]) -> tuple[Path, dict]:
    doc = fit_dir / "fit.json"
    r = json.loads(doc.read_text())
    cfg, lineage = r["config"], r["inputs"]
    threads = cfg.get("fit_threads_per_fold")
    if threads is None and r["source"].get("scripts.w1_autopsy.refit") == FIRST_SINGLE_THREAD_SOURCE:
        threads = 1
    if (cfg["arm"] != arm or cfg["features"] != features or cfg["rounds"] != 300
            or cfg["folds_sha256"] != FOLDS_SHA or cfg["source"] != "refit_oof"
            or threads != 1
            or lineage["plan"] != plan_digest or lineage["candidates"] != candidate_digest
            or lineage["reference_recipes"] != expected_recipes
            or len(cfg["fold_fits"]) != 5 or {f["trees"] for f in cfg["fold_fits"]} != {300}):
        raise ValueError(f"{arm} score does not bind the complete exact 300-round refit")
    scored = require_digest(fit_dir / "scores.parquet", r["outputs"]["scores.parquet"])
    return doc, cfg | {"scored_path": scored}


def _effects(rows: pl.DataFrame, groups: dict, names: set[str]) -> dict:
    if rows.is_empty():
        return {"queries": 0}
    families = rows["family"].to_numpy()
    base = {a: rows[a].to_numpy() for a in ("full", "nopop")}
    out = {"queries": len(rows), "supported": int(rows["supported"].sum()), "groups": {}}
    for group, arms in groups.items():
        rel = {}
        for root in ("full", "nopop"):
            stand, excluded = arms[f"standalone_{root}"], arms[f"drop_{root}"]
            if stand in names:
                rel[f"only_{root}"] = {"mrr_at_25": rows[stand].mean(),
                                      "delta_vs_v2_norag": paired((rows[stand] - rows["v2_norag"]).to_numpy(), families)}
            if excluded in names:
                rel[f"drop_{root}"] = {"mrr_at_25": rows[excluded].mean(),
                                       "lost_on_removal": paired(base[root] - rows[excluded].to_numpy(), families),
                                       "whole_group_gap_fraction": None}
                full_gap = (base[root] - rows["v2_norag"].to_numpy()).mean()
                if full_gap > 0.:
                    rel[f"drop_{root}"]["whole_group_gap_fraction"] = rel[f"drop_{root}"]["lost_on_removal"]["delta"] / full_gap
        out["groups"][group] = rel
    out["baselines"] = {b: rows[b].mean() for b in BASE + V3 if b in rows.columns}
    return out


def _crossed(rows: pl.DataFrame, groups: dict, names: set[str]) -> list[dict]:
    return [
        {"pool": pool, "member": member, "role": case, **_effects(q, groups, names)}
        for (pool, member, case), q in rows.with_columns(role()).partition_by(
            "pool", "member", "role", as_dict=True, maintain_order=True,
        ).items()
    ]


def run(stage: Path, fits: Path, out: Path, *, evaluation_stage: Path | None = None,
        partial: bool = False) -> None:
    with usage.Scope() as scope:
        plan = stage / "plan.json"
        seal = json.loads(plan.read_text())
        input_refs = seal["inputs"]
        plan_digest = receipt.file_digest(plan)
        candidate_path = require_digest(stage / "candidates.parquet", input_refs["candidates"])
        query_path = require_digest(stage / "queries.parquet", input_refs["queries"])
        per_path = require_digest(stage / "baselines.parquet", input_refs["baseline_ranks"])
        candidate, queries, baselines = map(pl.read_parquet, (candidate_path, query_path, per_path))
        selectors = seal["config"]["subsets"]
        archive = tuple(seal["config"]["archived"])
        refs = [input_refs[f"{n}_archive_fit"] for n in archive]
        sources = {"plan": plan}
        if evaluation_stage is not None:
            fresh = evaluation_stage / "read.json"
            recorded = json.loads(fresh.read_text())["outputs"]

            def verified_table(name: str) -> pl.DataFrame:
                return pl.read_parquet(require_digest(evaluation_stage / name, recorded[name]))

            new_baselines = verified_table("baselines.parquet")
            # The old flag was derived from exact-branch authorization, not actual donor identity.
            old_columns = [name for name in baselines.columns if name != "rag_eligible"]
            if (not candidate.equals(verified_table("candidates.parquet"))
                    or not queries.equals(verified_table("queries.parquet").select(queries.columns))
                    or not baselines.select(old_columns).equals(new_baselines.select(old_columns))):
                raise ValueError("evaluation extension changes the authenticated W1 slates or baseline ranks")
            baselines = new_baselines
            sources["evaluation_read"] = fresh
        names, columns, resources, missing, matrices = set(archive), {}, {}, [], None
        for arm, feature_names in selectors.items():
            if arm in archive:
                continue
            folder = fits / arm
            if not folder.exists():
                missing.append(arm)
                continue
            doc, cfg = _load_fit(folder, plan_digest, input_refs["candidates"], refs, arm, feature_names)
            scores = pl.read_parquet(cfg.pop("scored_path"))
            if (not scores.select(candidate.columns).equals(candidate)
                    or not scores["score"].is_finite().fill_null(False).all()):
                raise ValueError(f"{arm} changes the physical W1 row order or omits finite scores")
            if matrices is not None and matrices != cfg["matrix_identities"]:
                raise ValueError("feature-family fits span distinct prepared matrix generations")
            matrices = cfg["matrix_identities"]
            names.add(arm)
            columns[arm] = scores["score"].alias(arm)
            resources[arm] = {k: cfg[k] for k in ("threads", "usage", "fold_fits")}
            sources[f"{arm}_fit"] = doc
        if missing and not partial:
            raise ValueError("required feature refits missing: " + ", ".join(missing))
        k = ("bag_id", "qid")
        per = baselines
        if columns:
            values = rank(queries, candidate.with_columns(columns.values()), tuple(columns))
            per = baselines.join(values.select(*k, *columns), on=k, validate="1:1", maintain_order="left")
        if len(per) != 2750:
            raise ValueError("a feature read lost W1 queries")
        strict = per.filter("guarded")
        historical = per.filter("guarded_original")
        scopes = {
            "strict": strict,
            "strict_historical": historical,
            "np_nonmember": strict.filter((pl.col("pool") == "np") & ~pl.col("member")),
            "pub_nonmember": strict.filter((pl.col("pool") == "pub") & ~pl.col("member")),
            "exact_channel_free": strict.filter(~pl.col("any_candidate_exact")),
            "c1": strict.filter(pl.col("cls") == "C1"),
            "c2_no_truth_exact": strict.filter((pl.col("cls") == "C2") & ~pl.col("truth_same_key")),
            "c3": strict.filter(pl.col("cls") == "C3"),
        }
        if "any_candidate_identity_donor" in strict.columns:
            scopes["pure_analog"] = strict.filter(~pl.col("any_candidate_identity_donor"))
        groups = seal["config"]["logical"]
        data = {n: _effects(q, groups, names) for n, q in scopes.items()}
        out.mkdir(parents=True, exist_ok=True)
        queries = out / "per-query.parquet"
        per.write_parquet(queries)
        result = receipt.receipt(sources, {
            "scopes": data, "cells": _crossed(strict, groups, names),
            "historical_cells": _crossed(historical, groups, names), "missing": missing, "resources": resources,
            "fits": sorted(names), "usage": scope.report(),
        })
        result["outputs"] = {queries.name: receipt.file_digest(queries)}
        receipt.write(out / "read.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation-stage", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.fits, args.out, evaluation_stage=args.evaluation_stage, partial=args.partial)


if __name__ == "__main__":
    main()
