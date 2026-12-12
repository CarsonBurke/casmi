"""Negative controls for the two stored v32 C3 interventions.

Compare exact proposal sets and Pass 1 archive features, never a learned replay.
"""

from __future__ import annotations

import json

import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.upstream_loss import ARCHIVE, FINAL, OUT, P2, SOURCES

FEATURES = [
    "log_p_iso",
    "log_p_ppm",
    "s_ret",
    "s_c1",
    "c1_sim_max",
    "c1_frag_max",
    "c1_log_lr",
    "c1_n_matched_peaks",
]


def digest_rows(rows: pl.DataFrame) -> pl.DataFrame:
    """Sorted tuples, compared directly. No hash collisions or dependence on row order."""
    c = pl.col
    route = c("route")
    p1 = ~route.is_in(P2)
    expr = [
        c("metric_key").filter(f).alias(k)
        for k, f in [
            ("p1", p1),
            ("before_iso", route != "isorefine"),
            *((name, route == name) for name in P2),
        ]
    ]
    return (
        rows.sort("metric_key")
        .group_by("query_id", maintain_order=True)
        .agg(*expr, c("metric_key").alias("final"), *(c(k).filter(p1) for k in FEATURES))
    )


def compare(a, b):
    require(a.height == b.height and a.height > 0, "alignment")
    result = {"owners": a.height}
    for name in a.columns:
        if name in ("query_id", "uid", "qid"):
            continue
        result[name] = int((a[name] != b[name]).sum())
    return result


def main():
    q = ARCHIVE / "per_query.parquet"
    panel = pl.read_parquet(checked(q, SOURCES[q]), columns=["uid", "qid", "masked_c3", "v13_cls"])
    paired = panel.filter(pl.col("qid").is_duplicated())
    c3 = panel.filter(pl.col("masked_c3"))
    extra = panel.filter((pl.col("v13_cls") == "C3") & ~pl.col("masked_c3"))
    require(c3.height == 238 and paired.height == 116 and extra.height == 167, "wrong groups")

    def read(split):
        src = FINAL / split / "assembled_candidates.parquet"
        rows = pl.read_parquet(
            checked(src, SOURCES[src]), columns=["query_id", "route", "metric_key", *FEATURES]
        )
        return digest_rows(rows)

    def bind(p, data):
        out = (
            p.select("qid", "uid").join(data, left_on="uid", right_on="query_id", validate="1:1").sort("qid")
        )
        require(out.height == p.height and out["qid"].n_unique() == p.height, "unaligned duplicate")
        return out

    native, condition = read("eval_1012"), read("eval_1012_v13cond")
    left = bind(paired.filter(pl.col("masked_c3")), condition)
    right = bind(paired.filter(~pl.col("masked_c3")), condition)
    require(left["qid"].equals(right["qid"]), "unpaired owners")
    result = {"within_condition_repeats": compare(left, right)}
    for name, part in (("C3", c3), ("extra", extra), ("members", panel.filter(pl.col("v13_cls") != "C3"))):
        result[name] = compare(bind(part, native), bind(part, condition))
    result["usage"] = process()
    OUT.mkdir(exist_ok=True)
    (OUT / "repeats.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
