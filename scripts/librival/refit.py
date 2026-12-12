"""Fit one of three LR replacement controls on omni-full's fixed stage-2 roster.

Pass the candidate-level LR scores as (qid UInt32, key String, lib_lr Float32).
The held-negative filter changes fitting only. Scores retain the full shortlist
and its original row order for omni-full's formula-fold and late-fusion reader.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import polars as pl

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE.parent / "omni-full/scripts/omni"))
import readout as ro  # noqa: E402

from casmi import rank, receipt, usage  # noqa: E402
from casmi.ranker_artifact import RankerArtifact  # noqa: E402

ARMS = ("lib", "masked", "lr")
NETWORK = "omni-kin2"
SCORE_COLUMNS = {"qid": pl.UInt32, "key": pl.String, "lib_lr": pl.Float32}
FIT = {"folds": ro.FOLDS, "rounds": 600, "seed": 0, "max_neg": 2000, "hard_neg": 500,
       "hard_by": "joint_mean", "non_np_share": 0.22}


def clean_guard():
    """Read the active guard with this worktree's source-aware loader."""
    # omni-full's rank implementation supplies the frozen OMNI and ANB features.
    # Its held_panels module predates the whole-source overlay.
    path = WORKTREE / "src/casmi/core/data/held_panels.py"
    name = "casmi._librival_held_panels"
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    guard = module_from_spec(spec)
    sys.modules[name] = guard
    spec.loader.exec_module(guard)
    return guard.exclusion(guard.CLEAN_SERIES, corpus=ro.DATA / "corpus", bench=ro.DATA / "bench")


def banned_queries(bench, held, confirmation: pl.DataFrame) -> pl.Series:
    """Queries with held owners, truth keys, scans or explicit outer embargo formulas."""
    q = bench.queries
    keys = pl.concat([held.keys, confirmation["key"]]).drop_nulls().unique()
    scan_rows = bench.scan_meta["spectrum_row"].to_numpy()
    scan_owners = np.repeat(np.arange(len(q)), np.diff(bench.scan_off))
    has_held_scan = np.bincount(scan_owners[held.spectra[scan_rows]], minlength=len(q)) > 0
    return q["qid"].filter(
        q["truth_key"].is_in(keys.implode()).fill_null(False)
        | q["truth_formula"].is_in(confirmation["formula"].drop_nulls().unique().implode()).fill_null(False)
        | pl.Series(np.isin(q["mol_id"].to_numpy(), held.mols) | has_held_scan)
    )


def training_mask(rows: pl.DataFrame, banned_qids: pl.Series, held_keys: pl.Series,
                  confirmation: pl.DataFrame) -> pl.Series:
    """Only eligible canonical drawings enter training lists and within-query feature aggregates."""
    keys = pl.concat([held_keys, confirmation["key"]]).drop_nulls().unique()
    formulas = confirmation["formula"].drop_nulls().unique()
    return rows.select(
        (~pl.col("qid").is_in(banned_qids.implode())
         & pl.col("key").ne("")
         & ~pl.col("key").is_in(keys.implode())
         & ~pl.col("formula").is_in(formulas.implode())).fill_null(False)
    ).to_series()


def shortlist_keys(bench, candidates: pl.DataFrame) -> pl.Series:
    """Bind packed metric keys to the physical shortlist ordinals consumed by rank.fit_boosters."""
    listed, idx = ro.shortlist_index(bench)
    order = np.argsort(idx)
    if not np.array_equal(idx[order], np.arange(len(candidates))):
        raise ValueError("the packed bench is missing shortlist positions")
    rows = listed[order]
    owners = np.searchsorted(bench.query_off[1:], rows, side="right")
    if not np.array_equal(candidates["qid"].to_numpy(), bench.queries["qid"].to_numpy()[owners]):
        raise ValueError("packed metric keys address a different shortlist query order")
    return pl.Series("key", bench.rows["key"][rows].astype(str))


def attach_lr(candidates: pl.DataFrame, keys: pl.Series, lr: pl.DataFrame) -> pl.DataFrame:
    """Overwrite the archived LM channel. Keep unsupported rows neutral via null."""
    if lr.schema != SCORE_COLUMNS:
        raise ValueError(f"expected LR columns {SCORE_COLUMNS}, got {lr.schema}")
    if (lr["qid"].null_count() or lr["key"].null_count() or (lr["key"] == "").any()
            or (~lr["lib_lr"].is_finite()).any()):
        raise ValueError("invalid LR key or nonfinite evidence")
    evidence = (candidates.select("qid").with_columns(keys)
                .join(lr, on=["qid", "key"], how="left", validate="m:1", maintain_order="left")["lib_lr"])
    return candidates.with_columns(lm_llr=evidence)


def fit(arm_name: str, output: Path, lr_path: Path | None, lr_fit_path: Path | None, threads: int) -> dict:
    """Persist the checked five-fold weights and one raw OOF score per shortlist row."""
    with usage.Scope(whole=True) as scope:
        bench = ro.bench()
        table = ro.OUT / f"cands_{NETWORK}.parquet"
        if not table.is_file():
            raise FileNotFoundError(f"missing frozen omni candidate scores: {table}")
        candidates = ro.candidates(NETWORK)
        keys = shortlist_keys(bench, candidates)
        held = clean_guard()
        confirmation = pl.read_parquet(ro.CONFIRMATION, columns=["key", "formula"])
        excluded = banned_queries(bench, held, confirmation)
        queries_path = ro.DATA / "splits/queries.parquet"
        arm = ro.ARMS["S2o-nbL"]
        queries = (ro.read_queries(queries_path)
                   .filter(~pl.col("qid").is_in(excluded.implode()), pl.col("pool").is_in(list(arm.pools))))
        common = candidates.select("qid", "formula").with_columns(keys)
        mask = training_mask(common, excluded, held.keys, confirmation) & common["qid"].is_in(queries["qid"].implode())
        positives = candidates["is_true"]
        if arm_name != "lib":
            keep = tuple(family for family in arm.keep if family != "LIB")
            arm = replace(arm, keep=(*keep, "LM") if arm_name == "lr" else keep)
        if lr_path is not None:
            candidates = attach_lr(candidates, keys, pl.read_parquet(lr_path))
        lr_fit = None
        if lr_fit_path is not None:
            lr_fit = pl.read_parquet(lr_fit_path)
        folds = ro.fold_map(bench)
        _, names = rank.features(candidates.head(0))
        drop, params = ro.arm_features(arm, names)
        params["num_threads"] = threads
        features = [feature for feature in names if feature not in drop]
        popularity_path = ro.S2 / "popularity.parquet"
        inputs = {
            "candidates": table,
            "neighbor_analogues": ro.NEIGHBOUR_ANALOGS,
            "popularity": popularity_path,
            "queries": queries_path,
            "bench": bench.path / "binding.json",
            "shortlist_index": ro.S2 / "pool_row.npy",
            "confirmation": ro.CONFIRMATION,
            "readout": Path(ro.__file__),
        }
        if lr_path is not None:
            inputs["continuous_lr"] = lr_path
        if lr_fit_path is not None:
            inputs["continuous_lr_fit"] = lr_fit_path
        row_selection = pl.DataFrame({"row": np.flatnonzero(mask.to_numpy())})
        made = receipt.receipt(
            inputs,
            {"arm": arm_name, "network": NETWORK, "keep": arm.keep, "fit": FIT, "params": params,
             "guard": ("series-guard-v2", "wfsr-tuebingen-v2", "confirmation key and formula"),
             "pools": arm.pools, "class_mix": arm.class_mix, "upstream_exposed": True},
            {"fold_map": folds, "fit_rows": row_selection},
        )
        output.mkdir(parents=True, exist_ok=True)
        artifact = RankerArtifact(output / "model", made, ro.FOLDS, features)
        scores_path = output / "oof.npy"
        stats = {
            "arm": arm_name,
            "evaluation_rows": len(candidates),
            "fit_rows_before_rank_sampling": int(mask.sum()),
            "fit_positive_rows": int((mask & positives).sum()),
            "fit_labeled_queries": int(common.filter(mask & positives)["qid"].n_unique()),
            "excluded_queries": len(excluded),
            "features": len(features),
        }
        print(stats, flush=True)
        manifest = output / "scores.json"
        if manifest.is_file():
            complete = json.loads(manifest.read_text())
            if complete.get("oof") != receipt.file_digest(scores_path):
                raise ValueError(f"completed OOF scores changed: {scores_path}")
            return complete
        training = candidates.filter(mask)
        if lr_fit is not None:
            training = attach_lr(training, keys.filter(mask), lr_fit)
        boosters = rank.fit_boosters(
            training, queries, **FIT, drop=tuple(drop), pools=arm.pools, params=params, fold_map=folds,
            artifact=artifact, popularity=pl.read_parquet(popularity_path), class_mix=arm.class_mix,
        )
        del training
        oof, _ = rank.score_oof(candidates, boosters, fold_map=folds, num_threads=threads)
        if not np.isfinite(oof).all():
            raise ValueError("nonfinite S2o-nbL out-of-fold scores")
        with tempfile.NamedTemporaryFile(dir=output, prefix=".oof.", suffix=".npy", delete=False) as staging:
            temporary = Path(staging.name)
            np.save(staging, oof)
        temporary.replace(scores_path)
        stats["oof"] = receipt.file_digest(scores_path)
    stats["usage"] = scope.report()
    stats["process"] = usage.process()
    receipt.write(manifest, stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory for this one arm")
    parser.add_argument("--lr", type=Path, help="required for --arm lr")
    parser.add_argument("--lr-fit", type=Path, help="guarded copy of LR scores for fitting only")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if (args.arm == "lr" and (args.lr is None or args.lr_fit is None)
            or args.arm != "lr" and (args.lr is not None or args.lr_fit is not None)):
        parser.error("--lr and --lr-fit are required only for --arm lr")
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be 1–8")
    print(fit(args.arm, args.out, args.lr, args.lr_fit, args.threads), flush=True)


if __name__ == "__main__":
    main()
