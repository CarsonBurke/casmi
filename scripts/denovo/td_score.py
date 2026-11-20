"""Verify retained T-D candidates against the archived writes and catalogue under f0."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import ARMS

PHYSICAL = ["qid", "graph"]


def cache_scores(sources, comparisons):
    wanted = comparisons.select(*PHYSICAL).unique().lazy()
    qids = comparisons["qid"].unique()
    rows = []
    for archive in sources:
        info = json.loads((archive / "scores/f.json").read_text())
        if info["step"] != 4737 or info["weights"] != "EMA of last.pt" or not info["recipe_holdout"].endswith("/novel_z.parquet"):
            raise ValueError(f"Unbound forward scores at {archive}")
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
        .with_columns(cached=pl.when(pl.col("n_values") == 1).then("cached"))
    )


def drawings_for_score(out, workers):
    from casmi.structure.graph import graph_cache

    proposals = pl.read_parquet(out / "proposals.parquet")
    eligible = proposals.filter("is_true")["qid"].unique()
    drawings = proposals.filter(pl.col("qid").is_in(eligible.implode())).select("canonical").unique().sort("canonical")
    ids = graph_cache().rows(drawings["canonical"], workers=workers) if len(drawings) else []
    drawings.with_columns(pl.Series("graph", ids, pl.Int64)).write_parquet(out / "drawings.parquet")
    return {"drawings": len(drawings), "queries": len(eligible)}


def prepare(root, out):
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
    if rows.is_empty():
        rows.with_columns(
            pl.lit(None, dtype=pl.String).alias("ik14"), pl.lit(None, dtype=pl.Float64).alias("cached")
        ).write_parquet(out / "physical_scores.parquet")
        return {"positive_queries": len(ids), "f_supported_queries": 0, "new_views": 0}

    drawings = pl.read_parquet(out / "drawings.parquet")
    drawings = drawings.with_columns(
        pl.Series("supported", graph_supported(graph_cache().columns(), drawings["graph"].to_numpy())),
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


def old_competition_keys(root, qids, threshold):
    from scripts.toys.challenge_writer import candidates
    from scripts.toys.challenge_writer_keys import db_metric_keys

    old = candidates(root, qids).filter(~pl.col("is_true") & (pl.col("in_db") | pl.col("w_rank").is_not_null()))
    old = old.join(threshold, on="qid", how="inner").filter(
        pl.col("F") >= pl.col("min_truth")
    ).drop("min_truth")
    # Only rows at or above the lowest eligible truth can affect any arm's RR.
    db_rows = (
        pl.scan_parquet(root / "data/aligned/cands_holdout/table.parquet")
        .filter(pl.col("bucket") & ~pl.col("is_true") & pl.col("qid").is_in(qids.implode()))
        .select("qid", "ik14", pl.col("row").alias("db_row"))
        .join(old.filter("in_db").select("qid", "ik14").lazy(), on=["qid", "ik14"], how="semi")
        .collect(engine="streaming")
    )
    if len(db_rows) != old.filter("in_db").height:
        raise ValueError("Missing a ranked catalogue key from its physical bucket")

    def mmap(name):
        return np.load(root / "data/e2s/isomers" / f"{name}.npy", mmap_mode="r")

    exact = db_metric_keys(mmap, db_rows, {}, db_rows["db_row"].n_unique()) if len(db_rows) else pl.DataFrame(
        schema={"db_row": pl.Int64, "writer_key": pl.String}
    )
    old = old.join(db_rows.join(exact, on="db_row", validate="m:1"), on=["qid", "ik14"], how="left", validate="1:1")
    if old.filter(pl.col("in_db") & pl.col("writer_key").is_null()).height:
        raise ValueError("Unresolved competition key on a scored catalogue rival")
    return old.select("qid", key=pl.coalesce("writer_key", "ik14"), F="F", is_true="is_true")


def contest_credit(contest):
    from casmi.metric import MAX_RANK, expected_rr, key_counts

    scores = contest["F"].to_numpy()
    keys = contest["key"].to_numpy()
    counted = ~np.isnan(scores)
    truth, better, tied, _ = key_counts(
        np.array([0]), contest["is_true"].to_numpy(), np.where(counted, scores, -np.inf),
        lambda rows: keys[rows], counted=counted,
    )
    if not np.isfinite(truth[0]):
        return 0.0, 0.0
    reach = np.clip(MAX_RANK - better[0], 0, tied[0] + 1) / (tied[0] + 1)
    return float(expected_rr(better, tied)[0]), float(reach)


def finish(root, out, arms=ARMS, report_reach25=False):

    base = pl.read_parquet(out / "reach.parquet")
    ids = base.filter("retained_hit")["qid"].unique().cast(pl.UInt32)
    if len(ids):
        new = pl.read_parquet(out / "physical_scores.parquet")
        path = out / "f0/scores/f_ll.parquet"
        if path.exists():
            scores = pl.read_parquet(path).rename({"score": "new_score"})
            new = new.join(scores, on=["qid", "ik14"], how="left", validate="m:1")
        else:
            prep = json.loads((out / "f0_prepare.json").read_text())
            if prep["new_views"]:
                raise ValueError("Forward scoring has not completed")
            new = new.with_columns(new_score=pl.lit(None, dtype=pl.Float64))
        new = new.with_columns(F=pl.coalesce("cached", "new_score")).select("qid", "arm", "key", "is_true", "F")
        threshold = new.filter(pl.col("is_true") & pl.col("F").is_finite()).group_by("qid").agg(
            min_truth=pl.col("F").min()
        )
        old = old_competition_keys(root, ids, threshold)
        fixed, additions = [t.partition_by("qid", as_dict=True) for t in (old, new)]
        records = []
        for qid in ids:
            add = additions.get((qid,), new.head(0))
            for arm in arms:
                active = add.filter(pl.col("arm") == arm).drop("arm")
                rr, reach = 0.0, 0.0
                if active["is_true"].any():
                    contest = pl.concat([fixed.get((qid,), old.head(0)), active], how="diagonal_relaxed")
                    rr, reach = contest_credit(contest)
                records.append((qid, arm, rr, reach))
        base = base.join(
            pl.DataFrame(records, schema=["qid", "arm", "rr", "reach25"], orient="row")
            .with_columns(pl.col("qid").cast(pl.Int64)),
            on=["qid", "arm"], how="left", validate="1:1",
        )
    else:
        base = base.with_columns(rr=pl.lit(0.0), reach25=pl.lit(0.0))
    base = base.with_columns(pl.col("rr", "reach25").fill_null(0.0))
    if not report_reach25:
        base = base.drop("reach25")
    base.write_parquet(out / "rr.parquet")
    return base.group_by("pool", "arm").agg(
        pl.len().alias("n"), pl.col("raw_hit", "retained_hit").sum(),
        credited=(pl.col("rr") > 0).sum(), mean_rr=pl.col("rr").mean()
    ).sort("pool", "arm").to_dicts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("drawings", "prepare", "finish"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    stages = {
        "drawings": (lambda: drawings_for_score(args.out, args.workers), "f0_drawings.json"),
        "prepare": (lambda: prepare(args.root, args.out), "f0_prepare.json"),
        "finish": (lambda: {"groups": finish(args.root, args.out)}, "evaluation.json"),
    }
    run, name = stages[args.stage]
    with Scope(0.1, whole=True) as scope:
        payload = run()
    payload.update(scope=scope.report(), process=process())
    path = args.out / name
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if args.stage == "prepare" and payload["new_views"]:
        (args.out / "f0/prepare.json").write_text(path.read_text())
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
