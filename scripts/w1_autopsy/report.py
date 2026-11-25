"""Read W1 fixed-slate expected reciprocal-rank gaps by exact evidence role."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.w1_autopsy.arms import family_plan

ID = ("bag_id", "qid", "ik14", "key", "formula")
BASE = ("full", "nopop", "noprov", "full_2q", "nopop_2q", "noprov_2q", "v2_norag", "v2_rag")
V3 = ("v3_norag", "v3_rag")
EXPOSURE = ("truth_same_key", "any_candidate_exact", "truth_identity_donor", "any_candidate_identity_donor")


def rank(queries: pl.DataFrame, rows: pl.DataFrame, arms: tuple[str, ...]) -> pl.DataFrame:
    keyed = rows.join(queries.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
    keyed = keyed.with_columns(is_true=pl.col("truth_key") == pl.col("key"))
    q = queries.join(
        keyed.filter("is_true").select("bag_id").unique().with_columns(supported=pl.lit(True)),
        on="bag_id", how="left", validate="1:1",
    ).with_columns(pl.col("supported").fill_null(False))
    return expected_rr(q, keyed, arms)


def role() -> pl.Expr:
    return pl.when(pl.col("cls") == "C2").then(
        pl.when("truth_same_key").then(pl.lit("C2/sk=T")).otherwise(pl.lit("C2/sk=F"))
    ).otherwise(pl.col("cls")).alias("role")


def section(rows: pl.DataFrame, arms: tuple[str, ...], contrasts: tuple[tuple[str, str], ...]) -> dict:
    if not len(rows):
        return {"queries": 0}
    family = rows["family"].to_numpy()
    return {
        "queries": len(rows), "supported": int(rows["supported"].sum()),
        "truth_exact": int(rows["truth_same_key"].sum()), "any_candidate_exact": int(rows["any_candidate_exact"].sum()),
        "truth_identity_donor": int(rows["truth_identity_donor"].sum()),
        "any_candidate_identity_donor": int(rows["any_candidate_identity_donor"].sum()),
        "mrr_at_25": {arm: rows[arm].mean() for arm in arms},
        "top25": {arm: int((rows[arm] > 0.).sum()) for arm in arms},
        "paired": {f"{a}-{b}": paired((rows[a] - rows[b]).to_numpy(), family) for a, b in contrasts},
    }


def crossed(
    strict: pl.DataFrame, arms: tuple[str, ...], contrasts: tuple[tuple[str, str], ...],
) -> list[dict]:
    """Every observed pool/member/role cell contributes to the exact overall gap."""
    cells = []
    den = len(strict)
    for (pool, member, case), group in strict.with_columns(role()).partition_by(
            "pool", "member", "role", as_dict=True, maintain_order=True).items():
        read = section(group, arms, contrasts)
        shares = {label: v["delta"] * len(group) / den for label, v in read["paired"].items()}
        cells.append({"pool": pool, "member": member, "role": case, **read, "whole_panel_contribution": shares})
    for a, b in contrasts:
        label = f"{a}-{b}"
        if not np.isclose(sum(c["whole_panel_contribution"][label] for c in cells),
                          (strict[a] - strict[b]).mean(), rtol=0., atol=1e-12):
            raise ValueError(f"the partition does not reconstruct the {label} overall gap")
    return cells


def matched(per: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    contrasts = (
        ("full", "v2_norag"), ("nopop", "v2_norag"), ("full_2q", "v2_norag"),
        ("nopop_2q", "v2_norag"), ("noprov", "v2_norag"), ("full_2q", "full"), ("full", "nopop"),
        ("v2_rag", "v2_norag"), ("full", "v2_rag"), ("nopop", "v2_rag"),
    )
    if "v3_rag" in arms:
        contrasts += (
            ("v3_rag", "v3_norag"), ("v3_rag", "v2_rag"), ("v3_norag", "v2_norag"),
            ("full", "v3_norag"), ("nopop", "v3_norag"), ("full", "v3_rag"), ("nopop", "v3_rag"),
        )
    strict = per.filter("guarded")
    scopes = {
        "strict_latest": strict,
        "strict_historical": per.filter("guarded_original"),
        "np_nonmember": strict.filter((pl.col("pool") == "np") & ~pl.col("member")),
        "pub_nonmember": strict.filter((pl.col("pool") == "pub") & ~pl.col("member")),
        "exact_channel_free": strict.filter(~pl.col("any_candidate_exact")),
        "pure_analog_queries": strict.filter(~pl.col("any_candidate_identity_donor")),
        "role_authorized_rag": strict.filter((pl.col("cls") == "C1") | ~pl.col("any_candidate_identity_donor")),
        "diagnostic_role_violation": strict.filter((pl.col("cls") != "C1") & pl.col("truth_identity_donor")),
    }
    return {
        "scopes": {name: section(q, arms, contrasts) for name, q in scopes.items()},
        "cells": crossed(strict, arms, contrasts),
        "pure_analog_cells": crossed(scopes["pure_analog_queries"], arms, contrasts),
        "notes": {
            "strict_latest": "common acquisition-copy screen; raw RAG scores are a diagnostic outside their stated role",
            "exact_channel_free": "no candidate authorized for the exact branch; an analog slot can still share its key",
            "role_authorized_rag": "C1 or every candidate key differs from all donor keys; evaluation-only subset",
            "native_slate": "fixed candidate scoring rows; ranker archive relative features use the original wider list",
            "historical_ancestry": "combiner OOF, with archived upstream guided shortlist and readout dependencies",
        },
    }


def run(data: Path, out: Path, include_v3: bool) -> None:
    from scripts.w1_autopsy.inputs import load

    with usage.Scope() as scope:
        pack = load(data, include_v3=include_v3)
        arms = BASE + (V3 if all(a in pack.rows.columns for a in V3) else ())
        per = rank(pack.queries, pack.rows, arms)
        result = matched(per, arms)
        out.mkdir(parents=True, exist_ok=True)
        packed_rows = out / "candidates.parquet"
        pack.rows.select(ID).with_columns(full_row=pl.Series(pack.row_index)).write_parquet(packed_rows)
        packed_queries = out / "queries.parquet"
        per.select("bag_id", "qid", "truth_key", "pool", "member", "cls", "family", "guarded", "guarded_original",
                   *EXPOSURE).write_parquet(packed_queries)
        rank_file = out / "baselines.parquet"
        per.drop("truth_key").write_parquet(rank_file)
        plan, archive_sources = family_plan(data / "tmp/ranker_20261121")
        plan_sources = archive_sources | {"candidates": packed_rows, "queries": packed_queries,
                                          "baseline_ranks": rank_file}
        receipt.write(out / "plan.json", receipt.receipt(plan_sources, plan | {"panels": pack.eligibility}))
        result = receipt.receipt(pack.sources | {"plan": out / "plan.json"}, {
            **result, "eligibility": pack.eligibility, "usage": scope.report(),
        })
        result["outputs"] = {p.name: receipt.file_digest(p) for p in (rank_file, packed_rows, packed_queries)}
        receipt.write(out / "read.json", result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-v3", action="store_true")
    args = p.parse_args()
    run(args.data, args.out, args.include_v3)


if __name__ == "__main__":
    main()
