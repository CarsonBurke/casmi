"""Verify retained T-D candidates against the archived writes and catalogue under f0."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from scripts.denovo.td_decode import ARMS
from scripts.toys.challenge_writer import candidates

PHYSICAL = ["qid", "graph"]


def cache_scores(sources, comparisons):
    wanted = comparisons.select(*PHYSICAL).unique().lazy()
    qids = comparisons["qid"].unique()
    rows = []
    for archive in sources:
        by_graph = (
            pl.scan_parquet(archive / "rows.parquet")
            .select("qid", "ik14", "graph", "spec_id")
            .filter(pl.col("qid").is_in(qids.implode()))
            .join(wanted, on=PHYSICAL, how="semi")
        )
        scores = pl.scan_parquet(archive / "scores/f_ll.parquet").filter(
            pl.col("qid").is_in(qids.implode()) & pl.col("score").is_finite()
        )
        rows.append(by_graph.join(scores, on=["qid", "ik14"], how="inner"))
    return (
        pl.concat(rows).collect(engine="streaming")
        .join(comparisons.select("qid", "spec_id").unique(), on=["qid", "spec_id"], how="semi")
        .group_by(*PHYSICAL).agg(cached=pl.col("score").first(), n_values=pl.col("score").n_unique())
    )


def prepare(root, out, workers):
    from casmi.one.fread import graph_supported
    from casmi.structure.graph import graph_cache

    proposals = pl.read_parquet(out / "proposals.parquet")
    ids = proposals.filter("is_true")["qid"].unique().cast(pl.UInt32)
    if not len(ids):
        return {"positive_queries": 0, "new_views": 0}
    basin = root / "data/tmp/basin_20261119/l2/fread"
    holdout = root / "runs/one/forward/f0/holdout_bucket"
    targets = (
        pl.scan_parquet(holdout / "rows.parquet").filter(pl.col("is_true") & pl.col("qid").is_in(ids.implode()))
        .select("qid", "spec_id").collect()
    )
    if targets["qid"].n_unique() != len(targets):
        raise ValueError("Ambiguous archived F acquisitions")
    rows = (
        proposals.with_columns(pl.col("qid").cast(pl.UInt32))
        .join(targets, on="qid", how="inner", validate="m:1")
    )
    drawings = rows.select("canonical").unique().sort("canonical")
    store = graph_cache()
    graph = store.rows(drawings["canonical"], workers=workers)
    drawings = drawings.with_columns(
        pl.Series("graph", graph, pl.Int64),
        pl.Series("supported", graph_supported(store.columns(), graph)),
    )
    rows = rows.join(drawings, on="canonical", validate="m:1").with_columns(pl.col("graph").cast(pl.String).alias("ik14"))
    cached = cache_scores([basin, holdout], rows)
    scored = rows.join(cached, on=PHYSICAL, how="left", validate="m:1")
    fresh = (
        scored.filter(pl.col("supported") & pl.col("cached").is_null())
        .select("qid", "ik14", "graph", "spec_id", "supported").unique()
        .with_columns(is_true=pl.lit(False))
    )
    inst = fresh.select("graph", "spec_id").explode("spec_id").unique().sort("graph", "spec_id")
    fdir = out / "f0"
    fdir.mkdir(exist_ok=True)
    if not (fdir / "spectra").exists():
        (fdir / "spectra").symlink_to((holdout / "spectra").resolve(), target_is_directory=True)
    fresh.write_parquet(fdir / "rows.parquet")
    scored.write_parquet(out / "physical_scores.parquet")
    np.savez(fdir / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["spec_id"].to_numpy())
    return {"positive_queries": len(ids), "f_supported_queries": targets.height,
            "scoring_drawings": drawings.height, "new_physical_pairs": fresh.height,
            "new_views": inst.height, "row_spectral_views": fresh["spec_id"].list.len().sum(),
            "ambiguous_cached_pairs": cached.filter(pl.col("n_values") > 1).height, "dropped": []}


def finish(root, out):
    base = pl.read_parquet(out / "reach.parquet")
    ids = base.filter("retained_hit")["qid"].unique().cast(pl.UInt32)
    if len(ids):
        new = pl.read_parquet(out / "physical_scores.parquet")
        path = out / "f0/scores/f_ll.parquet"
        if path.exists():
            scores = pl.read_parquet(path).rename({"score": "new_score"})
            new = new.join(scores, on=["qid", "ik14"], how="left", validate="m:1")
        else:
            new = new.with_columns(new_score=pl.lit(None, dtype=pl.Float64))
        new = new.with_columns(F=pl.coalesce("cached", "new_score")).select("qid", "arm", "key", "is_true", "F")
        old = candidates(root, ids).filter(~pl.col("is_true") & (pl.col("in_db") | pl.col("w_rank").is_not_null()))
        aliases = (
            pl.scan_parquet(root / "data/tmp/toys_20261119/astra/challenge_writer/writer_db_keys.parquet")
            .filter(pl.col("qid").is_in(ids.implode()))
            .select("qid", pl.col("writer_key").alias("ik14"), "db_key").collect()
        )
        old = old.join(aliases, on=["qid", "ik14"], how="left", validate="1:1").select(
            "qid", key=pl.coalesce("db_key", "ik14"), F="F", is_true="is_true",
        )
        fixed, additions = [t.partition_by("qid", as_dict=True) for t in (old, new)]
        records = []
        for qid in ids:
            add = additions.get((qid,), new.head(0))
            for arm in ARMS:
                active = add.filter(pl.col("arm") == arm).drop("arm")
                rr = 0.0
                if active["is_true"].any():
                    contest = pl.concat([fixed.get((qid,), old.head(0)), active], how="diagonal_relaxed")
                    rr = float(grouped_rr(np.array([0]), contest["is_true"].to_numpy(),
                                          contest["F"].to_numpy(), keys=contest["key"].to_list())[0])
                records.append((qid, arm, rr))
        base = base.join(
            pl.DataFrame(records, schema=["qid", "arm", "rr"], orient="row").with_columns(pl.col("qid").cast(pl.Int64)),
            on=["qid", "arm"], how="left", validate="1:1",
        )
    else:
        base = base.with_columns(rr=pl.lit(0.0))
    base = base.with_columns(pl.col("rr").fill_null(0.0))
    base.write_parquet(out / "rr.parquet")
    return base.group_by("pool", "arm").agg(
        pl.len().alias("n"), pl.col("raw_hit", "retained_hit").sum(),
        credited=(pl.col("rr") > 0).sum(), mean_rr=pl.col("rr").mean()
    ).sort("pool", "arm").to_dicts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "finish"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    with Scope(0.1, whole=True) as scope:
        payload = prepare(args.root, args.out, args.workers) if args.stage == "prepare" else {
            "groups": finish(args.root, args.out)
        }
    payload.update(scope=scope.report(), process=process())
    path = args.out / ("f0_prepare.json" if args.stage == "prepare" else "evaluation.json")
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if args.stage == "prepare" and payload["new_views"]:
        (args.out / "f0/prepare.json").write_text(path.read_text())
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
