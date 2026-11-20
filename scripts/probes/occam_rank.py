"""Matched Stage-1 and Stage-2 CPU refits and fixed .510 score exports."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import rank, usage
from casmi.fusion import z
from casmi.receipt import file_digest, receipt, write
from scripts.probes.occam import DATA, EXPLANATION, KEYS, LISTS, PANEL_SHA, admitted, embargo

EVAL = DATA / "eval_v2g"
POOL = EVAL / "pool.parquet"
S1_FROZEN = EVAL / "ranked_v3_frag_hn_nosid.parquet"
ALIGNED = (EVAL / "scores/inv_v3_frag.parquet", EVAL / "scores/analogs_k.parquet")
S1_SPARSE = (DATA / "eval_v2/scores/library_k.parquet",)
S2_SPARSE = (EVAL / "scores/fwd_v2_pk.parquet", EVAL / "scores/fwd_v2_readout.parquet")
ID = ["qid", "drawing_id", "metric_key"]
FOLDS = 5
ROUNDS = 600
PARAMS = {"num_threads": 5}


def bind(out):
    keys = embargo()
    features = pl.read_parquet(out / "features.parquet").sort("prow")
    if admitted(features, "metric_key", "formula", keys).height != features.height:
        raise ValueError("A prohibited candidate reached the ranker binding")
    positions = features["prow"].to_numpy().astype(np.int64)
    if len(np.unique(positions)) != len(positions):
        raise ValueError("One W1 physical row was bound more than once")
    pool = rank.read_pool(POOL, rows=positions)
    expected = features.select(*KEYS, "formula")
    if not pool.select(expected.columns).equals(expected):
        raise ValueError("W1 positional addresses do not match the archived pool")
    for path in ALIGNED:
        table = rank.read_rows(path, rows=positions)
        if not table.select(KEYS).equals(expected.select(KEYS)):
            raise ValueError(f"Score positions changed in {path}")
        pool = rank.aligned(pool, table)
    for path in (*S1_SPARSE, *S2_SPARSE):
        table = (pl.scan_parquet(path).join(features.select(KEYS).lazy(), on=KEYS, how="semi")
                 .collect(engine="streaming"))
        pool = pool.join(table, on=KEYS, how="left", validate="1:1", maintain_order="left")
    pool = (pool.drop("is_true").hstack(features.select("is_true", "drawing_id", "metric_key",
                                                     "old_rank", "weight2_score", *EXPLANATION))
            .sort(*KEYS))
    folds = rank.ranked_folds(S1_FROZEN, FOLDS)
    check = pool.select("qid").unique().join(folds, on="qid", how="anti")
    if check.height:
        raise ValueError("W1 score table lacks a decision query fold")
    queries = admitted(pl.read_parquet(LISTS / "queries.parquet"), "key", "formula", keys)
    order = pool.sort("qid", "old_rank")
    if order.select((pl.col("weight2_score").diff().over("qid") > 1e-12).any()).item():
        raise ValueError("Archived weight-two scores disagree with the signed movable-slot order")
    pool.write_parquet(out / "rank-inputs.parquet")
    folds.write_parquet(out / "folds.parquet")
    queries.select("qid", "pool", "cls", "nn_lib", "formula", "key").write_parquet(out / "queries.parquet")
    source = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in
              (POOL, *ALIGNED, *S1_SPARSE, *S2_SPARSE, S1_FROZEN, LISTS / "rows.parquet")}
    return {"rows": len(pool), "finite_occam": pool["occam_prior"].count(),
            "query_groups": pool["qid"].n_unique(), "source_stamps": source, "embargo_sha256": PANEL_SHA}


def fit(out, stage, arm, folds_to_fit):
    blocked = embargo()
    frame = pl.read_parquet(out / "rank-inputs.parquet")
    queries = pl.read_parquet(out / "queries.parquet")
    if (admitted(frame, "metric_key", "formula", blocked).height != frame.height
            or admitted(queries, "key", "formula", blocked).height != queries.height):
        raise ValueError("An embargoed key or formula reached the fit")
    meta = frame.select(*ID, "formula", "old_rank", "occam_prior", "occam_support")
    frame = frame.drop("drawing_id", "metric_key", "old_rank", "weight2_score")
    if stage == 1:
        frame = frame.drop("fwd_ll", "fwd_explained", "fwd_readout")
    if arm == "base":
        frame = frame.drop(*EXPLANATION)
    folds = pl.read_parquet(out / "folds.parquet")
    names = rank.features(frame.head(0))[1]
    made = receipt({"input": out / "rank-inputs.parquet", "queries": out / "queries.parquet"},
                   {"stage": stage, "arm": arm, "rounds": ROUNDS, "threads": PARAMS["num_threads"],
                    "scope": "fixed movable W1 shortlist", "panel_sha256": PANEL_SHA}, {"folds": folds})
    artifact = rank.RankerArtifact(out / f"s{stage}-{arm}", made, FOLDS, names)
    boosters = rank.fit_boosters(frame, queries, FOLDS, ROUNDS, params=PARAMS, max_neg=None,
                                 non_np_share=0.22, fold_map=folds, artifact=artifact, train_folds=folds_to_fit)
    if folds_to_fit is not None:
        return {"stage": stage, "arm": arm, "folds_fit": folds_to_fit}
    score, _ = rank.score_oof(frame, boosters, fold_map=folds, num_threads=PARAMS["num_threads"])
    meta.with_columns(pl.Series("score", score)).write_parquet(out / f"s{stage}-{arm}-oof.parquet")
    return {"stage": stage, "arm": arm, "rows": frame.height, "features": len(names),
            "finite_oof": int(np.isfinite(score).sum())}


def exports(out):
    arms = []
    for stage in (1, 2):
        prior = pl.read_parquet(out / f"s{stage}-occam-oof.parquet").rename({"score": "prior"})
        ctl = pl.read_parquet(out / f"s{stage}-base-oof.parquet").select(*ID, base=pl.col("score"))
        frame = (prior.join(ctl, on=ID, validate="1:1")
                 .filter(pl.col("occam_prior").is_not_null(), pl.col("prior").is_finite(), pl.col("base").is_finite()))
        # The signed release resolves ties that the archived score cannot reproduce on its own.
        frame = frame.with_columns(incumbent=pl.col("old_rank").rank(descending=True).over("qid"))
        frame = frame.with_columns(residual=z("incumbent") + z("prior") - z("base"))
        for name, expr in (("base_direct", "base"), ("occam_direct", "prior"), ("occam_residual", "residual")):
            arms.append(frame.select(*ID, score=pl.col(expr), arm=pl.lit(f"s{stage}_{name}")))
    standalone = prior.filter(pl.col("occam_prior").is_not_null())
    for col in ("occam_prior", "occam_support"):
        arms.append(standalone.select(*ID, pl.col(col).cast(pl.Float64).alias("score"), arm=pl.lit(col)))
    frame = pl.concat(arms)
    exported = out / "slot-scores.parquet"
    frame.write_parquet(exported)
    return {"scores": file_digest(exported), "arms": dict(frame.group_by("arm").len().iter_rows())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("bind", "fit", "export"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--stage", type=int, choices=(1, 2))
    ap.add_argument("--arm", choices=("base", "occam"))
    ap.add_argument("--fold", type=int, choices=range(FOLDS), action="append")
    args = ap.parse_args()
    if args.phase == "fit" and (args.stage is None or args.arm is None):
        ap.error("fit requires --stage and --arm")
    wall = time.monotonic()
    phase = args.phase
    with usage.Scope() as scope:
        if args.phase == "bind":
            info = bind(args.out)
        elif args.phase == "fit":
            fold = tuple(args.fold) if args.fold is not None else None
            info = fit(args.out, args.stage, args.arm, fold)
            phase += f"-s{args.stage}-{args.arm}" + ("-" + "-".join(map(str, fold)) if fold is not None else "")
        else:
            info = exports(args.out)
    info.update(scope=scope.report(), process=usage.process(), wall_s=time.monotonic() - wall)
    write(args.out / f"rank-{phase}.json", info)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
