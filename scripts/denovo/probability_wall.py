"""Split clean-z misses by F rank, training distance and paired writer log margins."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process

KEY = ["qid", "ik14"]


def score_rows(files, wanted, qids, label):
    scored = pl.concat([
        pl.scan_parquet(path).filter(pl.col("qid").is_in(qids.implode()))
        .select(*KEY, pl.col("score").alias(label))
        for path in files
    ])
    return scored.join(wanted, on=KEY, how="semi").collect(engine="streaming").lazy()


def paired_margins(data, runs, basin, targets):
    qids = targets["qid"]
    truth = (
        pl.scan_parquet(data / "aligned/cands_holdout/table.parquet")
        .filter(pl.col("is_true") & pl.col("qid").is_in(qids.implode())).select(*KEY)
        .collect(engine="streaming").lazy()
    )
    written = (
        pl.scan_parquet(basin / "written.parquet")
        .filter(~pl.col("is_true") & pl.col("qid").is_in(qids.implode())).select(*KEY, "w_rank")
        .collect(engine="streaming").lazy()
    )
    roster = pl.concat([truth, written.select(KEY)]).unique()
    f = score_rows(
        [runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet", basin / "fread/scores/f_ll.parquet"],
        roster, qids, "f_score",
    )
    by_f = (
        written.join(f, on=KEY, validate="m:1")
        .filter(pl.col("f_score").is_finite())
        .sort(["qid", "f_score", "ik14"], descending=[False, True, False])
        .unique("qid", keep="first").select(*KEY)
    )
    by_writer = written.sort("qid", "w_rank", "ik14").unique("qid", keep="first").select(*KEY)
    roles = ("truth", "f_best", "writer_first")
    pairs = pl.concat([
        table.with_columns(role=pl.lit(role))
        for table, role in zip((truth, by_f, by_writer), roles, strict=True)
    ]).collect(engine="streaming").lazy()
    for label in ("writer_canon", "writer_prior"):
        score = score_rows(
            [runs / f"aligned/ab/novel-z/holdout_bucket/scores/{label}.parquet",
             basin / f"writerA/scores/{label}.parquet"], pairs.select(KEY), qids, label,
        )
        pairs = pairs.join(score, on=KEY, how="left", validate="m:1")
    stats = pairs.group_by("qid").agg(
        *(pl.col("ik14").filter(pl.col("role") == role).first().alias(f"{role}_key") for role in roles),
        *(
            pl.col(label).filter(pl.col("role") == role).first().alias(f"{role}_{name}")
            for label, name in (("writer_canon", "q"), ("writer_prior", "prior"))
            for role in roles
        ),
    )
    return (
        stats.with_columns(
            *((pl.col(f"truth_{term}") - pl.col(f"{role}_{term}")).alias(f"{role}_{term}_margin")
              for role in roles[1:] for term in ("q", "prior"))
        )
        .with_columns(
            *((pl.col(f"{role}_q_margin") - pl.col(f"{role}_prior_margin")).alias(f"{role}_pmi_margin")
              for role in roles[1:])
        )
        .collect(engine="streaming")
    )


def build(data, runs, area):
    basin = data / "tmp/basin_20261119/l2"
    study = data / "tmp/toys_20261119/astra/challenge_writer/per_query.parquet"
    meta = (
        pl.scan_parquet(data / "tmp/aligned_20261116/agents/novel-read/read_rows.parquet")
        .filter((pl.col("run") == "novel-z") & (pl.col("step") == 15000) & pl.col("clean"))
        .select(pl.col("qid").cast(pl.UInt32), "nn_train", "nn_prior", archive_written="written")
        .collect()
    )
    targets = (
        pl.read_parquet(area / "draw_budget.parquet").filter(~pl.col("found")).drop("found")
        .with_columns(pl.col("qid").cast(pl.UInt32))
        .join(meta, on="qid", validate="1:1")
    )
    if len(targets) != 564 or targets["archive_written"].any():
        raise ValueError("Clean-z archive miss mismatch")
    for panel, label in (("writer", "writer"), ("union", "union")):
        f = (
            pl.scan_parquet(study)
            .filter((pl.col("panel") == panel) & (pl.col("arm") == "F"))
            .select("qid", pl.col("insert_rr").alias(f"f_{label}_rr"),
                    pl.col("any_score").alias(f"f_{label}_scored"))
            .collect()
        )
        targets = targets.join(f, on="qid", how="left", validate="1:1")
        if targets[f"f_{label}_scored"].null_count():
            raise ValueError(f"Missing {label} F query rows")
    old = (
        pl.scan_parquet(basin / "l2_rr.parquet")
        .filter((pl.col("scorer") == "F") & ~pl.col("ties"))
        .select("qid", legacy_f_rr="rr")
        .collect()
    )
    lengths = (
        pl.scan_parquet(data / "tmp/basin_20261119/pertoken/A.parquet")
        .select(*KEY, canonical_length=pl.col("tokens").list.len()).collect()
    )
    return (
        targets.join(old, on="qid", how="left", validate="1:1")
        .join(paired_margins(data, runs, basin, targets), on="qid", how="left", validate="1:1")
        .join(lengths, left_on=["qid", "truth_key"], right_on=KEY, how="left", validate="1:1")
        .with_columns(
            similarity=pl.col("nn_train").cut([.5, .6, .7], labels=["<.5", ".5–.6", ".6–.7", ">=.7"], left_closed=True),
            near=pl.col("nn_train") >= .6,
            f_rank=pl.when(~pl.col("f_writer_scored")).then(pl.lit("unscored"))
            .when(pl.col("f_writer_rr") == 1).then(pl.lit("first"))
            .when(pl.col("f_writer_rr") > 0).then(pl.lit("2–25"))
            .otherwise(pl.lit("outside")),
        )
        .sort("qid")
    )


def summarize(t, *groups):
    return t.group_by(*groups).agg(
        n=pl.len(),
        f_first=(pl.col("f_writer_rr") == 1).sum(),
        f_at25=(pl.col("f_writer_rr") > 0).sum(),
        union_first=(pl.col("f_union_rr") == 1).sum(),
        union_at25=(pl.col("f_union_rr") > 0).sum(),
        legacy_f_first=(pl.col("legacy_f_rr") == 1).sum(),
        legacy_f_at25=(pl.col("legacy_f_rr") > 0).sum(),
        legacy_scored=pl.col("legacy_f_rr").count(),
        known_path_p512=pl.col("known_path_p512").mean(),
        median_draws50=pl.col("known_path_draws50").median(),
        np_like=(pl.col("pool") == "z_np").sum(),
        f_pairs=pl.col("f_best_pmi_margin").count(),
        writer_pairs=pl.col("writer_first_pmi_margin").count(),
        *(pl.col(name).median() for name in ("nn_train", "nn_prior", "canonical_length", "truth_q", "truth_prior")),
        *(pl.col(f"{role}_{term}_margin").median()
          for role in ("f_best", "writer_first") for term in ("q", "prior", "pmi")),
    ).sort(*groups).to_dicts()


def donor_sensitivity(data, targets):
    scores = (
        pl.scan_parquet(data / "tmp/frigid_audit_20261119/tc/result.parquet")
        .select("qid", "level", "pct_own", "pct_donor", "rank_own", "rank_donor")
        .collect()
    )
    supported = targets.select("qid", "pool", "near").join(scores, on="qid", validate="1:1")
    result = {}
    for label, rows in (("all", supported), ("level0", supported.filter(pl.col("level") == 0))):
        stats = [
            pl.len().alias("n"),
            pl.col("pct_own", "pct_donor").mean(),
            (pl.col("pct_own") - pl.col("pct_donor")).mean().alias("mean_change"),
            (pl.col("rank_own") == 1).sum().alias("first_own"),
            (pl.col("rank_donor") == 1).sum().alias("first_donor"),
        ]
        result[label] = {"all": rows.select(*stats).row(0, named=True),
                         "by_cell": rows.group_by("near", "pool").agg(*stats).sort("near", "pool").to_dicts()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "area"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.05, whole=True) as scope:
        t = build(args.data, args.runs, args.area)
        report = {"by_cell": summarize(t, "similarity", "f_rank"),
                  "by_near": summarize(t, "near", "f_rank"),
                  "by_np": summarize(t, "pool", "near", "f_rank"),
                  "by_rank": summarize(t, "f_rank"),
                  "f_wrong_bag": donor_sensitivity(args.data, t)}
        t.write_parquet(args.area / "probability_wall.parquet")
    report.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.area / "probability_wall.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
