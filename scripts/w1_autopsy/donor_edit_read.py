"""Separate repeated edit routes from distinct measured-donor confirmation."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.report import rank

BASE = "morgan_flash"
MEAN = "morgan_mean"
SINGLE = "morgan_plus_edit"
CONFIRMED = "morgan_plus_confirmed_edit"
CONFIRMED_MEAN = "mean_plus_confirmed_edit"


def run(root: Path, out: Path) -> None:
    with usage.Scope() as scope:
        first = root / "donor-edit-alignment/read.json"
        proof = read_json(first)
        stage = require_digest(root / "stage-v3/read.json", proof["inputs"]["w1_stage"])
        queries = require_digest(stage.with_name("queries.parquet"), read_json(stage)["outputs"]["queries.parquet"])
        candidates, witness = [require_digest(first.with_name(name), proof["outputs"][name])
                               for name in ("candidates.parquet", "witnesses.parquet")]
        old = require_digest(first.with_name("per-query.parquet"), proof["outputs"]["per-query.parquet"])
        q = pl.read_parquet(queries).filter(pl.col("guarded") & (pl.col("pool") == "np") & ~pl.col("member"))
        if len(q) != 97:
            raise ValueError("candidate-owner consensus lost the target query panels")
        rows, witness_rows = map(pl.read_parquet, (candidates, witness))
        ident = ["bag_id", "row"]
        stronger = (witness_rows.group_by(*ident, "donor_key").agg(pl.col("flash").max())
                    .group_by(ident).agg(second_flash=pl.col("flash").sort(descending=True).slice(1, 1).first(),
                                         owners=pl.len()))
        rows = (rows.join(stronger, on=ident, how="left", validate="1:1", maintain_order="left")
                .with_columns(pl.col("second_flash", "owners").fill_null(0)))
        if not rows["owners"].equals(rows["edit_owner_count"].alias("owners")):
            raise ValueError("owner consensus differs from the signed direct-witness counts")
        rows = rows.with_columns((pl.col(BASE) + .5 * pl.col("second_flash")).alias(CONFIRMED),
                                 (pl.col(MEAN) + .5 * pl.col("second_flash")).alias(CONFIRMED_MEAN))
        arms = (BASE, MEAN, SINGLE, CONFIRMED, CONFIRMED_MEAN)
        per = rank(q, rows, arms)
        common = ("bag_id", "qid", "supported", BASE, MEAN, SINGLE)
        if not per.select(common).equals(pl.read_parquet(old, columns=common).select(common)):
            raise ValueError("owner consensus changed the original ranking or support")

        truth_rows = rows.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1").filter(
            pl.col("key") == pl.col("truth_key"),
        )
        family = per["family"].to_numpy()
        mrr = {arm: per[arm].mean() for arm in arms}
        confirmed_truths = truth_rows.filter(pl.col("edit_owner_count") >= 2).select("bag_id").unique()
        intervention = {}
        for combo, baseline in ((CONFIRMED, BASE), (CONFIRMED_MEAN, MEAN)):
            delta = per[combo] - per[baseline]
            subtotal = per.filter(pl.col("bag_id").is_in(confirmed_truths["bag_id"].implode()))
            intervention[combo] = {"improved_queries": int((delta > 0).sum()), "worsened_queries": int((delta < 0).sum()),
                                   "confirmed_truth_contribution": (subtotal[combo] - subtotal[baseline]).sum() / len(q)}
        stats = {name: {field: r.filter(pl.col(field) >= 2).height for field in ("raw_route_rows", "edit_owner_count")}
                 for name, r in (("physical_rows", rows), ("truth_rows", truth_rows))}
        record = receipt.receipt({"direct_witness_read": first, "w1_stage": stage}, {
            "mrr_at_25": mrr, "paired_vs_morgan": paired((per[CONFIRMED] - per[BASE]).to_numpy(), family),
            "paired_vs_morgan_mean": paired((per[CONFIRMED_MEAN] - per[MEAN]).to_numpy(), family),
            "paired_vs_any_witness": paired((per[CONFIRMED] - per[SINGLE]).to_numpy(), family),
            "operation_rows": dict(witness_rows.group_by("edit").len().iter_rows()),
            "counts_ge_2": stats, "intervention": intervention, "queries": len(q), "usage": scope.report(),
        })
        receipt.write(out, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.out)


if __name__ == "__main__":
    main()
