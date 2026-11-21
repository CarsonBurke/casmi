"""Metric-key drawing selection and frozen-rival diagnostics."""

import polars as pl


def one_drawing_per_key(rows):
    """Choose the drawing with most source CIDs, breaking remaining ties by the frozen row order."""
    priority = pl.col("pc_n_cids").fill_null(0).alias("cid_priority")
    keyed = (
        rows.filter(pl.col("metric_key").is_not_null())
        .with_columns(priority)
        .sort("qid", "metric_key", "cid_priority", "ordinal",
              descending=[False, False, True, False])
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .drop("cid_priority")
    )
    return pl.concat([keyed, rows.filter(pl.col("metric_key").is_null())]).sort("qid", "ordinal")


def frozen_rival_pairs(frame, per_query, library_keys, heads):
    """Use one rival chosen by evidence, with each prior's best utility on that metric key."""
    keyed = (
        frame.filter(pl.col("metric_key").is_not_null())
        .group_by("qid", "metric_key").agg(
            pl.col("is_true").any(),
            pl.col("guarded_inverse", *heads).fill_nan(None).max(),
        )
    )
    rival = (
        keyed.filter(~pl.col("is_true") & pl.col("guarded_inverse").is_finite())
        .sort("qid", "guarded_inverse", "metric_key", descending=[False, True, False], nulls_last=True)
        .unique("qid", keep="first")
        .select(
            "qid", pl.col("metric_key").is_in(library_keys.implode()).alias("referenced"),
            pl.col(heads).name.suffix("_rival"),
        )
    )
    truth = keyed.filter("is_true").group_by("qid").agg(pl.col(heads).max().name.suffix("_truth"))
    return per_query.join(rival, on="qid", validate="1:1").join(truth, on="qid", validate="1:1")
