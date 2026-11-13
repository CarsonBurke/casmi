"""Prepare and audit full-shortlist fragment-set forward scores for the two PoE protocols.

The raw scorer retains its historical ``fwd_*`` names. This consumer validates complete key
coverage before renaming. Each exported score is centered on its finite query mean, with
unsupported rows filled at zero, so an invalid decoy does not erase the query's valid evidence.
Every exported row is finite and PoE's candidate-dependent missingness indicators stay false.
Standalone results use expected-tie RR@25 within the true formula, with absent truths counted
as zero in the all-query readout; the selected 281-query panel remains a separate diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import expected_rr

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
NOVELTY = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"
HARD = ROOT / "data/tmp/forward_v3_discrimination_futility_20261027/selection-v1/selection.json"
OUT = ROOT / "data/tmp/refactor_20261106"
KEYS = ["qid", "ik14"]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prepare(short: pl.DataFrame, raw: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Validate one raw score per frozen key; return the swap/ensemble tables and coverage."""
    if short.select(KEYS).is_duplicated().any():
        raise ValueError("frozen shortlist has duplicate (qid, ik14) keys")
    raw = raw.select(*KEYS, "fwd_ll", "fwd_explained").with_columns(
        pl.col("qid").cast(short.schema["qid"])
    )
    # The scorer can emit physical duplicates. They may be collapsed only if scores agree.
    duplicate_keys = raw.filter(raw.select(KEYS).is_duplicated())
    if duplicate_keys.height:
        conflict = duplicate_keys.group_by(KEYS).agg(
            pl.col("fwd_ll").n_unique(), pl.col("fwd_explained").n_unique()
        ).filter((pl.col("fwd_ll") > 1) | (pl.col("fwd_explained") > 1))
        if conflict.height:
            raise ValueError("raw duplicate keys carry different forward scores")
    raw = raw.unique(subset=KEYS, maintain_order=True)
    if short.select(KEYS).join(raw.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("raw scores omit frozen shortlist keys")
    if raw.select(KEYS).join(short.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("raw scores contain keys outside frozen shortlist")
    t = short.select(*KEYS, "fwd_ll").join(
        raw.rename({"fwd_ll": "v3_ll", "fwd_explained": "v3_explained"}), on=KEYS, how="left",
        validate="1:1",
    )
    invalid = ~pl.all_horizontal(pl.col(c).is_not_null() & pl.col(c).is_finite()
                                 for c in ("fwd_ll", "v3_ll", "v3_explained"))
    bad = t.filter(invalid)["qid"].unique().sort()
    t = t.with_columns((pl.col("v3_ll") - pl.col("fwd_ll")).alias("v3_ll_diff"))
    columns = ["v3_ll", "v3_explained", "v3_ll_diff"]
    clean = {c: pl.when(pl.col(c).is_finite()).then(pl.col(c)) for c in columns}
    extra = t.select(*KEYS, *[
        (clean[c] - clean[c].mean().over("qid")).fill_null(0.0).alias(c) for c in columns
    ])
    if extra.select(pl.any_horizontal(pl.col(c).is_null() | ~pl.col(c).is_finite()
                                     for c in columns).any()).item():
        raise ValueError("non-finite exported score")
    coverage = {
        "rows": short.height, "queries": short["qid"].n_unique(),
        "raw_duplicate_rows_removed": duplicate_keys.height - duplicate_keys.select(KEYS).unique().height,
        "raw_invalid_rows": t.filter(invalid).height,
        "queries_with_invalid_rows": bad.to_list(),
        "invalid_rows_by_feature": {
            c: t.select((pl.col(c).is_null() | ~pl.col(c).is_finite()).sum()).item() for c in columns
        },
        "all_unsupported_queries_by_feature": {
            c: t.group_by("qid").agg(clean[c].count().alias("n")).filter(pl.col("n") == 0)
                ["qid"].sort().to_list() for c in columns
        },
        "extra_null_fraction": 0.0,
        "neutralization": "center each feature on its finite query mean; fill only unsupported rows with zero",
    }
    return extra.select(*KEYS, "v3_ll", "v3_explained"), extra, coverage


def formula_rr(t: pl.DataFrame, score: str, qids: pl.Series) -> pl.DataFrame:
    """Unweighted per-query expected RR@25/top1 among the truth's same-formula rivals."""
    x = pl.when(pl.col(score).is_finite()).then(pl.col(score))
    ranked = t.select("qid", "formula", "is_true", x.alias("s")).with_columns(
        # Truth support is measured before imputation; false unsupported rows get the query mean.
        pl.col("s").filter(pl.col("is_true")).max().over("qid", "formula").alias("best_true"),
        pl.col("s").fill_null(pl.col("s").mean().over("qid")).fill_null(0.0).alias("s"),
    ).filter(pl.col("best_true").is_not_null()).group_by("qid", "formula").agg(
        ((~pl.col("is_true")) & (pl.col("s") > pl.col("best_true"))).sum().alias("better"),
        ((~pl.col("is_true")) & (pl.col("s") == pl.col("best_true"))).sum().alias("tied"),
    )
    better, tied = ranked["better"].to_numpy(), ranked["tied"].to_numpy()
    ranked = ranked.with_columns(
        pl.Series("rr25", expected_rr(better, tied)),
        pl.Series("top1", np.where(better == 0, 1.0 / (1.0 + tied), 0.0)),
    ).group_by("qid").agg(pl.col("rr25").max(), pl.col("top1").max())
    return pl.DataFrame({"qid": qids}).join(ranked, on="qid", how="left").with_columns(
        pl.col("rr25", "top1").fill_null(0.0)
    )


def standalone(short: pl.DataFrame, raw: pl.DataFrame, query_info: pl.DataFrame,
               hard_qids: list[int]) -> dict:
    t = short.select(*KEYS, "formula", "is_true", "fwd_ll").join(
        raw.select(*KEYS, pl.col("fwd_ll").alias("v3_ll")), on=KEYS, how="left", validate="1:1"
    ).with_columns(((pl.col("v3_ll") + pl.col("fwd_ll")) * 0.5).alias("v2_v3_mean"))
    info = query_info.join(short.group_by("qid").agg(pl.col("is_true").any().alias("truth_present")),
                           on="qid", how="inner").sort("qid")
    invalid = t.filter(~pl.all_horizontal(pl.col(c).is_not_null() & pl.col(c).is_finite()
                                         for c in ("fwd_ll", "v3_ll")))["qid"].unique()
    info = info.with_columns((~pl.col("qid").is_in(invalid.implode())).alias("complete_evidence"))
    result = {"definition": "expected-tie RR@25 and expected top1 within truth formula; unweighted queries; "
                            "false unsupported rows imputed at finite query mean; unsupported/absent truths get zero",
              "hard_panel": "selected A3-lost far-rival queries; full shortlist here, not old partial lists",
              "scores": {}}
    for score in ("fwd_ll", "v3_ll", "v2_v3_mean"):
        rr = info.join(formula_rr(t, score, info["qid"]), on="qid", validate="1:1")
        scopes = {"all": pl.lit(True), "truth_present": pl.col("truth_present"),
                  "complete_evidence_truth_present": pl.col("truth_present") & pl.col("complete_evidence"),
                  "selected_hard": pl.col("qid").is_in(hard_qids)}
        scope_results = {}
        for name, pred in scopes.items():
            selected = rr.filter(pred)
            cell = selected.group_by("pool", "cls").agg(pl.len().alias("n"),
                pl.col("rr25").mean(), pl.col("top1").mean()).sort("pool", "cls")
            scope_results[name] = {"n": selected.height, "rr25": selected["rr25"].mean(),
                                   "top1": selected["top1"].mean(), "cells": cell.to_dicts()}
        finite = pl.col(score).is_finite().fill_null(False)
        support = t.group_by("qid").agg((pl.col("is_true") & finite).any().alias("truth_supported"))
        scope_results["coverage"] = {
            "invalid_false_rows": t.filter(~pl.col("is_true") & ~finite).height,
            "invalid_true_rows": t.filter(pl.col("is_true") & ~finite).height,
            "supported_truth_queries": support.filter(pl.col("truth_supported")).height,
            "truth_present_but_unsupported_queries": info.filter(pl.col("truth_present")).join(
                support.filter(~pl.col("truth_supported")), on="qid", how="inner"
            ).height,
            "complete_evidence_queries": info.filter(pl.col("complete_evidence")).height,
        }
        result["scores"][score] = scope_results
    return result


def shard_candidates(short: pl.DataFrame, shard: int, n_shards: int) -> pl.DataFrame:
    """A deterministic partition by query: every candidate of a query goes into the same shard."""
    if n_shards < 1 or not 0 <= shard < n_shards:
        raise ValueError("require n_shards >= 1 and 0 <= shard < n_shards")
    return short.filter(pl.col("qid") % n_shards == shard)


def merge_shards(short: pl.DataFrame, parts: list[pl.DataFrame]) -> pl.DataFrame:
    """Validate an exhaustive, disjoint raw-score union before permitting downstream evaluation."""
    raw = pl.concat(parts, how="vertical")
    if raw.select(KEYS).is_duplicated().any():
        raise ValueError("score shards overlap on frozen keys")
    if short.select(KEYS).join(raw.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("score shards omit frozen shortlist keys")
    if raw.select(KEYS).join(short.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("score shards contain foreign keys")
    return short.select(KEYS).join(raw, on=KEYS, how="left", validate="1:1", maintain_order="left")


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def score_bindings(args: argparse.Namespace) -> dict[str, str]:
    """Bind the recipe; immutable spectrum arrays use size/mtime identity to avoid repeated GB scans."""
    paths = [args.ckpt, args.shortlist, args.queries, Path(__file__).resolve()]
    paths += [ROOT / "src/casmi" / p for p in (
        "forward/score.py", "forward/model.py", "forward/data.py", "forward/reductions.py",
        "forward/train.py", "cuda_graph.py", "device.py", "config.py", "molstore.py", "fragments.py",
    )]
    paths += [args.spectra / name for name in ("adducts.txt", "meta.parquet")]
    bindings = {str(p.resolve()): file_hash(p) for p in paths}
    for name in ("ce.npy", "intensity.npy", "mz.npy", "peak_off.npy"):
        path = args.spectra / name
        stat = path.stat()
        bindings[f"size_mtime_ns:{path.resolve()}"] = f"{stat.st_size}:{stat.st_mtime_ns}"
    return bindings


def validated_parts(paths: list[Path], bindings: dict[str, str]) -> list[pl.DataFrame]:
    """Refuse incomplete, corrupted or mixed-recipe checkpoints even when their row keys align."""
    parts = []
    for i, path in enumerate(paths):
        receipt = json.loads(path.with_suffix(".json").read_text())
        if receipt.get("state") != "completed" or receipt.get("shard") != i or receipt.get("n_shards") != len(paths):
            raise ValueError(f"incomplete or wrong-index shard receipt: {path}")
        if receipt.get("bindings") != bindings | {str(path.resolve()): file_hash(path)}:
            raise ValueError(f"shard input/source/output bindings differ: {path}")
        raw = pl.read_parquet(path)
        if (receipt.get("rows") != raw.height or receipt.get("completed_rows") != raw.height
                or receipt.get("query_ids") != raw["qid"].unique().sort().to_list()
                or receipt.get("queries") != raw["qid"].n_unique()
                or raw.filter(pl.col("qid") % len(paths) != i).height):
            raise ValueError(f"shard row/query progress disagrees with parquet: {path}")
        parts.append(raw)
    return parts


def score_shard(args: argparse.Namespace) -> None:
    """GPU-only scoring, submitted through mlq; completed shard outputs are atomic checkpoints."""
    cache = args.out / "compiler_cache"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str((cache / "inductor").resolve()))
    os.environ.setdefault("TRITON_CACHE_DIR", str((cache / "triton").resolve()))

    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import forward_scores
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    started = time.monotonic()
    # Query-level partitioning is independent of rank_score, truth labels and candidate provenance.
    cands = (pl.scan_parquet(args.shortlist).filter(pl.col("qid") % args.n_shards == args.score_shard)
             .select(*KEYS, "smiles").collect())
    shard_candidates(cands, args.score_shard, args.n_shards)  # validates arguments even for empty shards
    if cands.is_empty():
        raise ValueError("empty score shard")
    dest = args.out / "v3_set_shards" / f"part_{args.score_shard:03d}_of_{args.n_shards:03d}.parquet"
    if dest.exists():
        raise FileExistsError(f"completed checkpoint already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    progress = dest.with_suffix(".json")
    bindings = score_bindings(args)
    receipt = {"state": "running", "shard": args.score_shard, "n_shards": args.n_shards,
               "rows": cands.height, "queries": cands["qid"].n_unique(), "completed_rows": 0,
               "query_ids": cands["qid"].unique().sort().to_list(), "bindings": bindings}
    atomic_json(progress, receipt)
    print(f"score shard {args.score_shard}/{args.n_shards}: {cands.height} candidates, "
          f"{cands['qid'].n_unique()} complete queries", flush=True)
    use_expandable_segments()
    queries = read_queries(args.queries)
    raw = forward_scores(args.ckpt, cands, dict(queries.select("qid", "spectra").iter_rows()),
                         SpectrumStore(args.spectra), args.workers, pair_lse_backend="scatter")
    if not raw.select(KEYS).equals(cands.select(KEYS)):
        raise ValueError("scorer changed shard keys or order")
    if bindings != score_bindings(args):
        raise RuntimeError("score inputs or source changed during shard scoring")
    temp = dest.with_suffix(".partial.parquet")
    raw.write_parquet(temp)
    temp.replace(dest)
    receipt.update(state="completed", completed_rows=cands.height, seconds=time.monotonic() - started)
    receipt["bindings"][str(dest.resolve())] = file_hash(dest)
    atomic_json(progress, receipt)
    print(json.dumps(receipt), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--raw", type=Path, default=OUT / "v3_set_raw.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--novelty", type=Path, default=NOVELTY)
    ap.add_argument("--hard", type=Path, default=HARD)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/forward/v3_set/best.pt")
    ap.add_argument("--score-shard", type=int, help="GPU score this complete-query shard, through mlq only")
    ap.add_argument("--n-shards", type=int, default=16)
    ap.add_argument("--merge-shards", action="store_true", help="validate and merge all completed score shards")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.score_shard is not None:
        if args.merge_shards:
            ap.error("score-shard and merge-shards are mutually exclusive")
        if args.n_shards < 1 or not 0 <= args.score_shard < args.n_shards:
            ap.error("require n-shards >= 1 and 0 <= score-shard < n-shards")
        score_shard(args)
        return
    start = time.monotonic()
    short = pl.read_parquet(args.shortlist, columns=[*KEYS, "formula", "is_true", "fwd_ll"])
    if args.merge_shards:
        paths = [args.out / "v3_set_shards" / f"part_{i:03d}_of_{args.n_shards:03d}.parquet"
                 for i in range(args.n_shards)]
        parts = validated_parts(paths, score_bindings(args))
        raw = merge_shards(short, parts)
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        temp = args.raw.with_suffix(".partial.parquet")
        raw.write_parquet(temp)
        temp.replace(args.raw)
    else:
        raw = pl.read_parquet(args.raw)
    only, extra, coverage = prepare(short, raw)
    raw = raw.unique(subset=KEYS, maintain_order=True)
    hard_qids = [int(q["qid"]) for q in json.loads(args.hard.read_text())["queries_in_original_order"]]
    result = {"coverage": coverage, "standalone": standalone(short, raw, pl.read_parquet(args.novelty), hard_qids),
              "bindings": {str(p): file_hash(p) for p in (args.shortlist, args.raw, args.hard, args.ckpt,
                                                          Path(__file__).resolve())},
              "prediction": "v3 full-list gain smaller than selected A3-lost panel; ensemble may add evidence"}
    args.out.mkdir(parents=True, exist_ok=True)
    only.write_parquet(args.out / "v3_set_only.parquet")
    extra.write_parquet(args.out / "v3_set_extra.parquet")
    result["seconds_before_report_write"] = time.monotonic() - start
    (args.out / "v3_set_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
