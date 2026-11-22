"""Confirm the frozen likelihood ratio on held near-isomers with matched reference acquisitions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from likelihood import ACQUISITION, CONDITION, SPECTRAL, design, pair_features  # noqa: E402
from opportunities import FIELDS, ROW_FIELDS, metadata, opportunity_rows, structures  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.bench.__main__ import paired_intervals  # noqa: E402
from casmi.receipt import file_digest  # noqa: E402

DRAWS = 2000


def offsets(sizes: pl.Series) -> np.ndarray:
    return np.r_[0, np.cumsum(sizes.to_numpy(), dtype=np.int64)]


def matched(queries: pl.DataFrame, refs: pl.DataFrame, keys: pl.DataFrame, attrs: dict) -> pl.DataFrame:
    """Pack the published candidate/reference pairs without any new retrieval or spectral selection."""
    q = queries.select("qid", qkey="key", qrow="row").sort("qid").with_row_index("li")
    candidates = (
        refs.join(q.select("qid", "li", "qkey"), on="qid", validate="m:1")
        .with_columns(truth=pl.col("side") == "truth")
        .group_by("li", "key", "truth").agg(pl.col("row").unique().sort().alias("refs"), pl.col("qkey").first())
        .join(keys.select("key", "key_id"), on="key", validate="m:1", how="left")
        .sort("li", pl.col("truth").not_(), "key_id")
    )
    if candidates["key_id"].null_count() or candidates.select(
        (pl.col("truth") != (pl.col("key") == pl.col("qkey"))).any()
    ).item():
        raise ValueError("panel identity labels or library keys differ from their frozen binding")
    per_query = candidates.group_by("li").agg(pl.len(), positives=pl.col("truth").sum()).sort("li")
    if not per_query["li"].equals(q["li"]) or (per_query["positives"] != 1).any():
        raise ValueError("every panel query needs exactly one same-identity candidate")
    c_off = offsets(per_query["len"])
    c_key = candidates["key_id"].to_numpy().astype(np.int32)
    formula = keys["formula"].cast(pl.Categorical).to_physical().fill_null(2**32 - 1).to_numpy()
    ce_lo, ce_hi = attrs["ce_lo"], attrs["ce_hi"]
    ce_mid = np.full_like(ce_lo, np.nan)
    np.add(ce_lo, ce_hi, out=ce_mid, where=np.isfinite(ce_lo) & np.isfinite(ce_hi))
    ce_mid *= 0.5
    n_libraries = int(attrs["lib"].max()) + 1
    args = (
        np.arange(len(q) + 1, dtype=np.int64), q["qrow"].to_numpy().astype(np.int32),
        c_off, c_key, offsets(candidates["refs"].list.len()),
        candidates["refs"].explode(empty_as_null=False).to_numpy().astype(np.int32), np.zeros(len(q), np.int64),
        c_key[c_off[:-1]], formula, attrs["lib"], attrs["domain"], attrs["adduct"], attrs["ce_unit"],
        ce_mid, attrs["n"], attrs["accurate"], attrs["mirrors"], keys["formula"].is_null().to_numpy(),
        np.zeros(len(attrs["lib"]), bool), n_libraries, True,
    )
    n, n_positive = opportunity_rows(np.empty((0, len(FIELDS)), np.int32), *args)
    if n == 0 or n_positive == 0:
        raise ValueError("panel has no acquisition-matched identity contrasts")
    rows = np.empty((n, len(FIELDS)), np.int32)
    if opportunity_rows(rows, *args) != (n, n_positive):
        raise ValueError("non-deterministic opportunity selection")
    raw = pl.DataFrame(rows, schema=list(FIELDS), orient="row")
    return (
        raw.with_columns(
            **{column: pl.Series(attrs[attr][raw[index].to_numpy()]) for column, (attr, index) in ROW_FIELDS.items()},
            truth=pl.col("ci") == 0,
        )
        .with_columns(
            *[((pl.col(f"{side}_n") >= 16).cast(pl.Int8) + (pl.col(f"{side}_n") >= 64).cast(pl.Int8))
              .alias(f"{side}_peak_bin") for side in ("q", "r")],
        )
        .join(q.select(pl.col("li").cast(pl.Int32), "qid", "qkey"), on="li", validate="m:1")
        .join(keys.select(pl.col("key_id").cast(pl.Int32), "key"), on="key_id", validate="m:1")
    )


def check_holdout(model_report: dict, queries: pl.DataFrame, refs: pl.DataFrame, keys: pl.DataFrame, attrs: dict) -> dict:
    """Audit the actual fitting data bound to the model receipt against every frozen panel row/key."""
    [(source, digest)] = [(Path(p), d) for p, d in model_report["inputs"].items()
                          if Path(p).name == "train_opportunities.parquet"]
    if file_digest(source) != digest:
        raise ValueError("fitting opportunities differ from the frozen LR receipt")
    columns = ["qrow", "rrow", "anchor_id", "key_id"]
    training = pl.read_parquet(source, columns=columns)
    panel_rows = np.union1d(queries["row"].to_numpy(), refs["row"].to_numpy())
    train_rows = np.union1d(training["qrow"].to_numpy(), training["rrow"].to_numpy())
    train_keys = np.union1d(training["anchor_id"].to_numpy(), training["key_id"].to_numpy())
    panel_keys = pl.concat([queries["key"], refs["key"]]).unique()
    panel_ids = keys.filter(pl.col("key").is_in(panel_keys.implode()))["key_id"].to_numpy()
    overlap = {
        "keys": int(np.intersect1d(train_keys, panel_ids).size),
        "physical_rows": int(np.intersect1d(train_rows, panel_rows, assume_unique=True).size),
        "mirror_groups": int(np.intersect1d(attrs["mirrors"][train_rows], attrs["mirrors"][panel_rows]).size),
    }
    if any(overlap.values()):
        raise ValueError(f"held xpanel exposures in the frozen fitting input: {overlap}")
    return {"train_opportunities": str(source), "overlap": overlap}


def pair_errors(frame: pl.DataFrame, model: lgb.Booster, scale: float, support: pl.DataFrame, threads: int) -> pl.DataFrame:
    names = [*SPECTRAL, *ACQUISITION]
    if model.feature_name() != names:
        raise ValueError("frozen model feature names differ from the likelihood reader")
    t = frame.join(support, on=list(CONDITION), how="left", validate="m:1", maintain_order="left")
    logits = model.predict(design(t), raw_score=True, num_threads=threads) * scale
    t = t.with_columns(
        supported=pl.col("n_formula").is_not_null(),
        lr=pl.when(pl.col("n_formula").is_not_null()).then(pl.Series(logits)).otherwise(0.0),
    )
    comparisons = t.with_columns(
        lr_delta=pl.col("lr").filter("truth").first().over("contrast") - pl.col("lr"),
        entropy_delta=pl.col("fragment_entropy").filter("truth").first().over("contrast") - pl.col("fragment_entropy"),
    ).filter(~pl.col("truth"))
    return comparisons.with_columns(
        *[(
            (pl.col(f"{name}_delta") < 0).cast(pl.Float64)
            + 0.5 * (pl.col(f"{name}_delta") == 0).cast(pl.Float64)
        ).alias(f"{name}_error") for name in ("lr", "entropy")],
    )


def summarize(block: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    cols = ("lr_error", "entropy_error")
    if not len(block):
        return {"collection_comparisons": 0, "query_rival_pairs": 0, "query_acquisitions": 0, "query_keys": 0}, pl.DataFrame()
    per_rival = block.group_by("qkey", "qid", "key").agg(pl.col(*cols).mean())
    per_query = per_rival.group_by("qkey", "qid").agg(pl.col(*cols).mean())
    per_key = per_query.group_by("qkey").agg(pl.col(*cols).mean(), pl.len().alias("query_acquisitions")).sort("qkey")
    err = per_key.select(*cols).to_numpy()
    values = np.column_stack((err, err[:, 0] - err[:, 1]))
    ci = paired_intervals(values, np.zeros(len(values)), DRAWS)
    names = (*cols, "lr_minus_entropy_error")
    return {
        "collection_comparisons": len(block), "query_rival_pairs": len(per_rival),
        "query_acquisitions": len(per_query), "query_keys": len(per_key),
        **{name: {"mean": float(values[:, j].mean()), "ci95": ci[j].tolist()} for j, name in enumerate(names)},
    }, per_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be 1–8")
    panel = args.data / "libmatch/xpanel/v1"
    model_path = args.model_dir / "likelihood.txt"
    support_path = args.model_dir / "support.parquet"
    model_report_path = args.model_dir / "lr.json"
    qpath, rpath = panel / "queries.parquet", panel / "refs.parquet"
    with usage.Scope(whole=True) as scope:
        attrs = metadata(args.data)
        _, keys = structures(args.data)
        queries, refs = pl.read_parquet(qpath), pl.read_parquet(rpath)
        model_report = json.loads(model_report_path.read_text())
        holdout = check_holdout(model_report, queries, refs, keys, attrs)
        selected = matched(queries, refs, keys, attrs)
        frame, costs = pair_features(selected, args.data / "library/spectra_store")
        model = lgb.Booster(model_file=str(model_path))
        scale = float(model_report["validation"]["scale"])
        comparison = pair_errors(frame, model, scale, pl.read_parquet(support_path), args.threads)
        available = {
            "query_rival_pairs": refs.filter(pl.col("side") == "rival").select("qid", "key").n_unique(),
            "query_acquisitions": len(queries), "query_keys": queries["key"].n_unique(),
        }
        matched_result, per_matched = summarize(comparison)
        supported_result, per_supported = summarize(comparison.filter("supported"))
        report = {
            "panel": "libmatch/xpanel/v1",
            "available": available,
            "matched": matched_result,
            "common_supported": supported_result,
            "holdout": holdout,
            "score_read": costs,
            "inputs": {str(path): file_digest(path) for path in (qpath, rpath, model_path, support_path, model_report_path,
                                                                 Path(__file__))},
        }
        args.out.mkdir(parents=True, exist_ok=True)
        per_matched.write_parquet(args.out / "xpanel_per_key_matched.parquet")
        if len(per_supported):
            per_supported.write_parquet(args.out / "xpanel_per_key_supported.parquet")
    report["usage"] = scope.report()
    report["process"] = usage.process()
    if scope.path is not None:
        report["io_stat"] = (scope.path / "io.stat").read_text()
    (args.out / "xpanel_lr.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
