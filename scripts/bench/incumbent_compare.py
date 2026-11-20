"""Read stage outcomes from a finished fresh shortlist replay without model calls."""

from __future__ import annotations

import numpy as np
import polars as pl


def issued_rr(bags: pl.DataFrame, issued: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    from casmi.metric import MAX_RANK, rank_of_key

    guesses = issued.explode("smiles", empty_as_null=False).join(
        keys, on="smiles", how="left", validate="m:1", maintain_order="left",
    )
    guesses = guesses.group_by("qid").agg(pl.col("key").head(MAX_RANK).alias("guesses"))
    rows = bags.join(guesses, on="qid", how="left", validate="1:1", maintain_order="left")
    ranks = [rank_of_key(guesses or [], key) for key, guesses in rows.select("key", "guesses").iter_rows()]
    return pl.DataFrame({"qid": rows["qid"], "rank": pl.Series(ranks, dtype=pl.UInt8)})


def compare(args, out) -> dict:
    from casmi.eval.candidates import metric_keys
    from casmi.metric import grouped_rr
    from casmi.submit import top_answers

    root = args.work
    bags = pl.read_parquet(args.test.parent / "answers.parquet").sort("qid").slice(args.start, args.stop - args.start)
    stage1 = pl.read_parquet(root / "shortlist/stage1.parquet", columns=["qid", "ik14", "smiles", "score"])
    stage2 = pl.read_parquet(root / "rank-stage2/stage2.parquet", columns=stage1.columns)
    shortlist = pl.read_parquet(root / "shortlist/shortlist.parquet", columns=["qid", "ik14", "formula", "smiles"])
    forward = pl.read_parquet(root / "readout/forward-readout.parquet")
    writer = pl.read_parquet(root / "writer/rows.parquet")
    keys = ["qid", "ik14"]
    fused = stage2.update(pl.read_parquet(root / "writer/fused-shortlist.parquet"), on=keys)
    scope = shortlist.join(bags.select("qid", "formula", pl.col("key").alias("truth")), on=["qid", "formula"], how="inner")
    scope = scope.join(forward.select(*keys, "fwd_readout"), on=keys, how="left", validate="1:1")
    scope = scope.join(writer.select(*keys, "writer"), on=keys, how="left", validate="1:1")
    stages = {"stage1": top_answers(stage1, "score", args.workers), "stage2": top_answers(stage2, "score", args.workers),
              "fused": top_answers(fused, "score", args.workers),
              "issued": pl.read_parquet(root / "issue/issued.parquet")}
    smiles = pl.concat([scope["smiles"], *(rows["smiles"].explode(empty_as_null=False) for rows in stages.values())])
    smiles = smiles.drop_nulls().unique()
    metric = metric_keys(smiles.to_list(), args.workers)
    per_query = bags.select("qid")
    for name, table in stages.items():
        per_query = per_query.join(issued_rr(bags, table, metric).rename({"rank": f"{name}_rank"}), on="qid", validate="1:1")
    conditional = scope.join(metric, on="smiles", how="left", validate="m:1").filter(pl.col("key").is_not_null()).sort("qid")
    for name, field in (("F", "fwd_readout"), ("c2_q", "writer")):
        if conditional.height:
            groups = conditional["qid"].to_numpy()
            starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
            targets = conditional.select(pl.col("key") == pl.col("truth")).to_series().to_numpy()
            values = grouped_rr(starts, targets, conditional[field].to_numpy(), keys=conditional["key"].to_list())
            rows = pl.DataFrame({"qid": conditional["qid"][starts], f"{name}_rr": pl.Series(values).fill_nan(None)})
            per_query = per_query.join(rows, on="qid", how="left", validate="1:1")
        else:
            per_query = per_query.with_columns(pl.lit(None, pl.Float64).alias(f"{name}_rr"))
    per_query = per_query.with_columns(
        *[(1.0 / pl.col(f"{name}_rank")).fill_null(0).alias(f"{name}_rr") for name in stages],
    ).sort("qid")
    per_query.write_parquet(out / "per-query.parquet")
    rr_columns = [f"{name}_rr" for name in stages] + ["F_rr", "c2_q_rr"]
    return {
        "queries": len(per_query),
        "rr": per_query.select(pl.col(rr_columns).mean()).row(0, named=True),
        "conditional_truth_retrieved": int(per_query["F_rr"].is_not_null().sum()),
        "conditional_rows": len(conditional),
        "correct_stage1_heads": int((per_query["stage1_rank"] == 1).sum()),
        "correct_stage1_heads_retained": int(((per_query["stage1_rank"] == 1) & (per_query["stage2_rank"] == 1)).sum()),
    }
