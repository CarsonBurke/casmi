"""Read candidate scores and compare paired, query-stratified RR@25 on identical rows."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench import Bench, Query, peak_strata
from casmi.metric import grouped_rr

Scorer = Callable[[Query], np.ndarray]


def read_scores(bench: Bench, scorer: Scorer, roster: str) -> np.ndarray:
    scores = np.full(bench.query_off[-1], np.nan)
    for rows, bag in bench.items(roster):
        if not len(rows):
            continue
        selected = np.asarray(scorer(bag), dtype=np.float64)
        if selected.shape != rows.shape or np.isinf(selected).any():
            raise ValueError(f"{bag.query_id}: scorer must return one finite score or NaN per candidate")
        scores[rows] = selected
    return scores


def query_rr(bench: Bench, scores: dict[str, np.ndarray], roster: str) -> pl.DataFrame:
    """All declared query rows, including empty rosters and unscored/absent truths."""
    mask = bench.row_mask(roster)
    n = len(bench.queries)
    truth_keys = np.asarray(bench.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    present = np.zeros(n, dtype=bool)
    result_rr = {name: np.zeros(n) for name in scores}
    result_scored = {name: np.zeros(n, dtype=bool) for name in scores}
    for name, values in scores.items():
        if values.shape != mask.shape:
            raise ValueError(f"{name}: score array does not match the packed rows")
    # Bound the transient key objects even when this is the full, pre-shortlist archive.
    for first in range(0, n, 64):
        last = min(first + 64, n)
        start, stop = bench.query_off[[first, last]]
        keep = mask[start:stop]
        group = np.repeat(np.arange(last - first), np.diff(bench.query_off[first:last + 1]))[keep]
        starts = np.searchsorted(group, np.arange(last - first + 1))
        nonempty = np.diff(starts) != 0
        query_index = first + np.flatnonzero(nonempty)
        keys = bench.rows["key"][start:stop][keep]
        true = (keys != b"") & (keys == truth_keys[first + group])
        present[first:last] = np.bincount(group, weights=true, minlength=last - first) > 0
        keys = keys.astype(object)
        keys[keys == b""] = None
        for name, values in scores.items():
            selected = values[start:stop][keep]
            result_rr[name][query_index] = np.nan_to_num(
                grouped_rr(starts[:-1][nonempty], true, selected, keys=keys), nan=0)
            result_scored[name][first:last] = (
                np.bincount(group, weights=true & np.isfinite(selected), minlength=last - first) > 0)
    labels = ["query_id", "panel", "stratum"]
    if "np_member" in bench.queries.columns:
        labels.append("np_member")
    return bench.queries.select(labels).with_columns(
        truth_retrieved=pl.Series(present),
        **{name: pl.Series(rr) for name, rr in result_rr.items()},
        **{f"{name}_truth_scored": pl.Series(scored) for name, scored in result_scored.items()},
    )


def projected_rr(
    row_to_key: np.ndarray, key_off: np.ndarray, truth: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse aliases to their best finite score, then use the canonical grouped metric."""
    best = np.full(len(truth), -np.inf)
    np.maximum.at(best, row_to_key, np.where(np.isfinite(scores), scores, -np.inf))
    finite = np.isfinite(best)
    rrs = np.zeros(len(key_off) - 1)
    has_scored_truth = np.zeros(len(rrs), dtype=bool)
    nonempty = np.diff(key_off) > 0
    starts = key_off[:-1][nonempty]
    rrs[nonempty] = np.nan_to_num(grouped_rr(starts, truth, np.where(finite, best, np.nan)), nan=0)
    has_scored_truth[nonempty] = np.logical_or.reduceat(truth & finite, starts)
    return rrs, has_scored_truth


def paired_intervals(delta: np.ndarray, strata: np.ndarray, draws: int) -> np.ndarray:
    """95% percentile intervals from common resampled query IDs and preserved cell sizes."""
    rng = np.random.default_rng(0)
    samples = np.zeros((draws, delta.shape[1]))
    for stratum in np.unique(strata):
        cell = delta[strata == stratum]
        for start in range(0, draws, 128):
            block = samples[start:start + 128]
            ids = rng.integers(len(cell), size=(len(block), len(cell)))
            block += cell[ids].sum(axis=1)
    return np.quantile(samples / len(delta), (.025, .975), axis=0).T


def summarize(per_query: pl.DataFrame, names: tuple[str, ...], draws: int) -> list[dict]:
    """Per panel: the whole panel, each stratum, and (with a `peaks` column) each peak stratum across the panel's
    strata, its interval still resampled within them. Peak strata are reported beside the rest, never filtered out.
    With an `np_member` column the whole panel is not pooled: each stratum is reported whole and split by membership
    (cells carry `np_member`, None for the whole stratum)."""
    result = []
    has_membership = "np_member" in per_query.columns
    for (panel,), rows in per_query.group_by("panel", maintain_order=True):
        blocks = [({"stratum": k[0]}, v) for k, v in rows.group_by("stratum", maintain_order=True)]
        if has_membership:
            blocks += [({"stratum": k[0], "np_member": k[1]}, v)
                       for k, v in rows.group_by("stratum", "np_member", maintain_order=True)]
        else:
            blocks.insert(0, ({}, rows))
        if "peaks" in rows.columns:
            blocks += [({"peaks": k[0]}, v) for k, v in rows.group_by("peaks", maintain_order=True)]
        for label, block in blocks:
            values = block.select(names).to_numpy()
            delta = values[:, :1] - values[:, 1:]
            pairs = paired_intervals(delta, block["stratum"].to_numpy(), draws)
            items = []
            for j, name in enumerate(names[1:]):
                d = delta[:, j]
                se = np.sqrt(sum(
                    len(cell) * np.var(cell, ddof=1) for (_,), grp in block.group_by("stratum")
                    if len(cell := (grp[names[0]] - grp[name]).to_numpy()) > 1
                )) / len(block)
                items.append({
                    "incumbent": name, "rr": float(np.mean(values[:, j + 1])),
                    "truth_scored": int(block[f"{name}_truth_scored"].sum()),
                    "delta": float(d.mean()), "ci95": pairs[j].tolist(),
                    "paired_mde80": float(2.8 * se) if len(block) > 1 else None,
                })
            cell = {
                "panel": panel, "stratum": label.get("stratum"), **({"peaks": label["peaks"]} if "peaks" in label else {}),
                "queries": len(block),
                "truth_retrieved": int(block["truth_retrieved"].sum()),
                "rr": float(values[:, 0].mean()), "truth_scored": int(block[f"{names[0]}_truth_scored"].sum()),
                "comparisons": items,
            }
            if has_membership:
                cell["np_member"] = label.get("np_member")
            result.append(cell)
    return result


def evaluate(bench: Bench, score: np.ndarray, roster: str, draws: int) -> tuple[pl.DataFrame, list[dict]]:
    if bench.path.name != "dev":
        raise ValueError("archived incumbent comparisons are available on the development split")
    names = ("scorer", *bench.incumbents)
    if bench.read_cache is None:
        conditions = {name: bench.rows[name] for name in bench.incumbents}
        per_query = query_rr(bench, {"scorer": score, **conditions}, roster)
    else:
        projection = [
            np.load(bench.read_cache / f"{roster}_{name}.npy", mmap_mode="r")
            for name in ("row_to_key", "key_off", "key_truth")
        ]
        rrs, scored = projected_rr(*projection, score[bench.row_mask(roster)])
        baseline = pl.read_parquet(bench.read_cache / f"incumbents_{roster}.parquet")
        if not baseline["query_id"].equals(bench.queries["query_id"]):
            raise ValueError("incumbent query order differs from the bench")
        per_query = baseline.with_columns(scorer=pl.Series(rrs), scorer_truth_scored=pl.Series(scored))
    if "np_member" in bench.queries.columns:
        per_query = per_query.with_columns(bench.queries["np_member"])
    peaks = bench.cleaned_peaks()
    per_query = per_query.with_columns(cleaned_peaks=pl.Series(peaks), peaks=pl.Series(peak_strata(peaks)))
    return per_query, summarize(per_query, names, draws)


def load_scorer(spec: str) -> tuple[Callable, dict | None]:
    module_name, name = spec.rsplit(":", 1)
    module = import_module(module_name)
    source = getattr(module, "__file__", None)
    return getattr(module, name), receipt.file_digest(Path(source)) if source is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="bench directory holding dev/")
    parser.add_argument("scorer", help="module:function, or a module:loader for --checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="loader(checkpoint, bench) returns the scorer")
    parser.add_argument("--batch", action="store_true", help="scorer(bench, roster) returns all packed row scores")
    parser.add_argument("--roster", choices=("predicted", "all", "truth"), default="predicted")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", type=Path, help="optional JSON report and per-query Parquet directory")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    with usage.Scope(whole=True) as scope:
        start = time.perf_counter()
        root = json.loads((args.pack / "binding.json").read_text())
        bench = Bench(args.pack / "dev", Path(root["request"]["data"]))
        if args.roster not in bench.rosters:
            parser.error(f"{bench.roster_scope} supports {', '.join(bench.rosters)} rosters")
        scorer, scorer_source = load_scorer(args.scorer)
        if args.checkpoint:
            scorer = scorer(args.checkpoint, bench)
        opened = time.perf_counter()
        scores = np.asarray(scorer(bench, args.roster)) if args.batch else read_scores(bench, scorer, args.roster)
        if scores.shape != bench.rows["key"].shape or np.isinf(scores).any():
            raise ValueError("scorer must return one finite score or NaN per packed candidate")
        scored = time.perf_counter()
        per_query, cells = evaluate(bench, scores, args.roster, args.bootstrap)
        result = {
            "metric": "expected grouped RR@25, unscored or unretrieved truths score zero",
            "roster": args.roster, "roster_scope": bench.roster_scope,
            "incumbents": bench.incumbents, "scorer": args.scorer, "scorer_file": scorer_source,
            "checkpoint": receipt.file_digest(args.checkpoint) if args.checkpoint else None,
            "pack": receipt.file_digest(args.pack / "binding.json"),
            "bootstrap": args.bootstrap, "cells": cells,
            "wall_s": {"open": opened - start, "scoring": scored - opened, "report": time.perf_counter() - scored},
            "usage": scope.report(), "process": usage.process(),
        }
        if "release" in bench.incumbents:
            result["release_order"] = "exact_archive" if args.roster == "all" else "formula_projection"
        if bench.np_membership is not None:
            result["np_membership"] = bench.np_membership
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        receipt.write(args.out / "result.json", result)
        per_query.write_parquet(args.out / "queries.parquet")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
