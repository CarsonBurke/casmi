"""Audit blind exact-key reference opportunities on frozen native Stage 3 slates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.data import mirrors
from casmi.forward.refit import require_reference_prefix
from casmi.queries import read_queries
from scripts.bench.series_copies import Reference, audit
from scripts.iso_rag.reference_guard import ACQUISITION, c1_pairs, copy_components, eligible_reference_rows
from scripts.mirror.eval_copies import full_lists

UNIFIED = Path("tmp/iso_unified_20261124")
POPULATION = Path("tmp/spec2fp_20261124/population")
OMNI_FIT = Path("tmp/omni_np_20261124/fit-v3")
GUARD = Path("tmp/simdata_20261124/guard-v2")
C3 = Path("tmp/c3_search_20261124/inputs")
ANALOG = Path("tmp/analog_ctx_20261124/coverage/coverage.json")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
W1 = Path("splits/queries.parquet")
H1 = Path("splits/panel_policy_fresh.parquet")
NP500 = Path("tmp/verifier_20261122/np500/query_list.parquet")
META = Path("corpus/spectra_store/meta.parquet")
LIBRARY = Path("library/spectra_store")
LIBRARY_STRUCTURES = Path("library/structures.parquet")
HISTORICAL_PROCESSED = Path("tmp/mirror_20261120/c1_rows.parquet")
SERIES = ("enveda", "np")
PAIR_KEY = ("bag_id", "row", "key")


def checked(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != {field: expected[field] for field in ("sha256", "bytes")}:
        raise ValueError(f"registered input changed: {path}")
    return path


def output(root: Path, manifest: dict, name: str) -> Path:
    return checked(root / name, manifest["outputs"][name])


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def _rows(frame: pl.DataFrame, name: str) -> np.ndarray:
    return frame[name].unique().sort().to_numpy().astype(np.int64, copy=False)


def source_snapshots(data: Path, meta: pl.DataFrame, mirror: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    root = Path(mirror["generation"])
    expected = (data / LIBRARY / "mz.npy").resolve()
    if mirror["n_min"] != 1 or Path((root / "source.txt").read_text()) != expected:
        raise ValueError("the copy map does not bind the native library peaks")
    pairs = {name: np.load(checked(root / f"{name}.npy", digest), mmap_mode="r", allow_pickle=False)
             for name, digest in mirror["arrays"].items()}
    keep = mirrors.is_copy(pairs, n_min=1)
    exact = mirrors.groups(meta.height, pairs["a"][keep], pairs["b"][keep])

    witnesses, inputs = [], {}
    for name in SERIES:
        directory = data / "bench" / f"{name}-series" / "processed-guard-v2"
        manifest = read(directory / "manifest.json")
        if manifest["reference"]["meta.parquet"] != mirror["serving_meta"]:
            raise ValueError("a processed-copy witness belongs to a different physical library")
        path = output(directory, manifest, "witnesses.parquet")
        inputs[name] = receipt.file_digest(directory / "manifest.json")
        rows = pl.read_parquet(path)
        for side in ("query", "reference"):
            cols = [f"{side}_{field}" for field in ("row", "spec_id", "mol_id")]
            row = rows[cols[0]].to_numpy()
            if (len(row) and (min(row) < 0 or max(row) >= meta.height)
                    or not rows.select(cols[1:]).rename(dict(zip(cols[1:], ("spec_id", "mol_id"), strict=True))).equals(
                        meta[row].select("spec_id", "mol_id"))):
                raise ValueError("a registered copy edge has stale acquisition IDs")
        witnesses.append(rows.select("query_row", "reference_row").to_numpy())
    return exact, np.concatenate(witnesses, axis=0), inputs


def fit_roles(data: Path, slate: dict, guard_path: Path, meta: pl.DataFrame, refs: pl.DataFrame,
              bags: pl.DataFrame) -> tuple[pl.Series, pl.Series, dict]:
    population_path = checked(data / POPULATION / "population.json", slate["inputs"]["scan_population"])
    population = read(population_path)
    checked(guard_path, population["guard"])
    fit = pl.read_parquet(output(population_path.parent, population, "fit.parquet"), columns=["spec_row", "mol_id"])
    selection = pl.read_parquet(output(population_path.parent, population, "selection.parquet"), columns=["spec_row", "mol_id"])
    actual = (bags.select("mol_id", "spectra").explode("spectra", empty_as_null=False)
              .rename({"spectra": "spec_row"}).cast(fit.schema))
    if (actual.join(fit, on=fit.columns, how="anti").height or
            actual.join(meta.select(*fit.columns), on=fit.columns, how="anti").height or
            fit.join(selection, on="mol_id", how="semi").height or
            bags.select(pl.col("mol_id").cast(pl.UInt32), "truth_key").join(
                refs.select("mol_id", truth_key="key"), on=("mol_id", "truth_key"), how="anti").height):
        raise ValueError("native Stage 3 bag owners or acquisitions differ from the signed fit role")
    checkpoint = checked(data / OMNI_FIT / "manifest.json", slate["inputs"]["positive"])
    veto = pl.read_parquet(output(checkpoint.parent, read(checkpoint), "blocked-keys.parquet"))["metric_key"]
    return fit["spec_row"], veto, {"population": receipt.file_digest(population_path),
                                  "positive": receipt.file_digest(checkpoint)}


def w1_roles(data: Path, guard: dict, meta: pl.DataFrame, bags: pl.DataFrame,
             held: pl.Series) -> tuple[np.ndarray, pl.Series, pl.Series, dict]:
    source = checked(data / W1, guard["inputs"][str(W1)])
    queries = read_queries(source)
    ingested = bags.select("qid", "truth_key", "spectra").rename({"truth_key": "key"}).sort("qid")
    if not ingested.equals(queries.select(ingested.columns).sort("qid").cast(ingested.schema)):
        raise ValueError("native W1 identities or acquisition order differ from the signed W1 roster")
    native = (queries.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False)
              .rename({"spectra": "spec_row"}).cast({"spec_row": pl.Int64, "mol_id": pl.UInt32}))
    if native.join(meta.select("spec_row", "mol_id"), on=("spec_row", "mol_id"), how="anti").height:
        raise ValueError("a native W1 scan addresses a differently labelled physical owner")
    full = full_lists(queries, meta.drop("spec_row"))
    if native.rename({"spec_row": "spectrum"}).cast({"spectrum": full.schema["spectrum"]}).join(
            full, on=("qid", "spectrum"), how="anti").height:
        raise ValueError("an active W1 scan falls outside the complete query-source acquisitions")

    h1_path = checked(data / H1, guard["inputs"][str(H1)])
    h1 = pl.read_parquet(h1_path, columns=["key", "strict_family"])
    np_path = checked(data / NP500, guard["inputs"][str(NP500)])
    np_keys = pl.read_parquet(np_path, columns=["key"])["key"]
    c3_path = data / C3 / "panels.json"
    c3 = read(c3_path)
    c3_keys = pl.read_parquet(output(c3_path.parent, c3, "guard_keys.parquet"))["mkey"]
    prohib = pl.concat([h1["key"], h1["strict_family"], np_keys, c3_keys]).drop_nulls().unique()
    w1_keys = queries["key"].unique()
    if not w1_keys.is_in(held.implode()).all():
        raise ValueError("a W1 key is missing from the outer guard")
    admitted = w1_keys.filter(~w1_keys.is_in(prohib.implode()))
    c3_rows = np.load(output(c3_path.parent, c3, "guard_rows.npy"), allow_pickle=False)
    return np.union1d(_rows(full, "spectrum"), c3_rows), prohib, admitted, {
        "source_queries": receipt.file_digest(source), "h1": receipt.file_digest(h1_path), "np500": receipt.file_digest(np_path),
        "c3": receipt.file_digest(c3_path), "full_query_acquisitions": _rows(full, "spectrum"),
    }


def metadata(data: Path, guard: dict, mirror: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    lib = pl.read_parquet(checked(data / LIBRARY / "meta.parquet", mirror["serving_meta"]),
                          columns=["spec_id", "mol_id", *ACQUISITION[1:]])
    corpus = pl.read_parquet(checked(data / META, guard["inputs"][str(META)]), columns=["spec_id", "mol_id"])
    require_reference_prefix(corpus, lib)
    lib = lib.with_row_index("spec_row").cast({"spec_row": pl.Int64})
    refs = pl.read_parquet(checked(data / LIBRARY_STRUCTURES, guard["inputs"][str(LIBRARY_STRUCTURES)]),
                           columns=["mol_id", "key", "smiles"])
    atlas = pl.read_parquet(checked(data / ATLAS, guard["inputs"][str(ATLAS)]), columns=["mol_id", "metric_key", "smiles"])
    # Keep the identity namespace shared with the certified corpus. Extra
    # public drawings without that provenance remain outside this census.
    refs = (refs.join(atlas, on=("mol_id", "smiles"), how="inner", validate="1:1")
            .filter(pl.col("key").eq(pl.col("metric_key")))
            .select("mol_id", "key"))
    return lib, refs


def replay_candidates(data: Path, meta: pl.DataFrame, queries: np.ndarray, ref_rows: np.ndarray,
                      limit: int) -> tuple[pl.DataFrame, dict, dict]:
    root = data / LIBRARY
    source = data / "eval/analog_index/index.json"
    signed = read(source)["definition"]["inputs"]
    for part in ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy"):
        checked(root / part, signed[part])
    projected = meta.select("spec_id", "mol_id", "mode", "precursor_mz")
    store = Reference(projected, projected["precursor_mz"].to_numpy(),
                      *[np.load(root / file, mmap_mode="r", allow_pickle=False)
                        for file in ("mz.npy", "intensity.npy", "peak_off.npy")])
    mask = np.zeros(len(store), dtype=bool)
    mask[ref_rows] = True
    numba.set_num_threads(min(grant(), numba.config.NUMBA_NUM_THREADS))
    _, cost = audit(store, queries, mask, count_only=True)
    if cost["window_pairs"] > limit:
        raise ValueError(f"narrowed copy replay requires {cost['window_pairs']:,} windows, exceeding {limit:,}")
    found, counts = audit(store, queries, mask)
    if counts != cost:
        raise ValueError("copy replay geometry changed between census and scoring")
    return found, counts, {"index": receipt.file_digest(source), "raw_arrays": signed}


def summarize(bags: pl.DataFrame, candidates: pl.DataFrame, pairs: pl.DataFrame, lane: str) -> dict:
    support = pairs.select(*PAIR_KEY).unique()
    truths = candidates.filter("is_true").select(*PAIR_KEY).join(support, on=PAIR_KEY, how="semi")
    per_bag = bags.with_columns(
        any_reference=pl.col("bag_id").is_in(pairs["bag_id"].unique().implode()),
        truth_reference=pl.col("bag_id").is_in(truths["bag_id"].unique().implode()),
    )
    cells = ["pool", "cls"] if lane == "w1" else ["bag_has_truth"]
    return {
        "pairs": pairs.height, "candidate_rows": support.height, "unique_reference_scans": pairs["lib_row"].n_unique(),
        "cells": per_bag.group_by(cells).agg(pl.len().alias("bags"), pl.col("any_reference").sum(),
                                           pl.col("truth_reference").sum()).sort(cells).to_dicts(),
    }


def run(data: Path, lane: str, slate: Path, out: Path, replay_limit: int, cross_adduct: bool = False) -> dict:
    name = "manifest.json" if lane == "fit" else "eval.json"
    manifest_path = slate / name
    roster = read(manifest_path)
    bags = pl.read_parquet(output(slate, roster, "bags.parquet"))
    lists = pl.read_parquet(output(slate, roster, "lists_s3.parquet"),
                            columns=[*PAIR_KEY, "rank", "is_true"])
    if lists.select(PAIR_KEY).is_duplicated().any() or bags["bag_id"].n_unique() != bags.height:
        raise ValueError("the native candidate slots changed or are ambiguous")
    guard_path = data / GUARD / "manifest.json"
    analog_path = data / ANALOG
    analog = read(analog_path)["guard"]
    guard = read(checked(guard_path, analog["guard"]))
    held = pl.read_parquet(output(guard_path.parent, guard, "outer-keys.parquet"))["metric_key"]
    meta, keys = metadata(data, guard, analog["mirrors"])
    exact, registered, processed = source_snapshots(data, meta, analog["mirrors"])
    components = copy_components(exact, registered)
    legacy_path = checked(data / HISTORICAL_PROCESSED, analog["processed_copy_input"])
    legacy = _rows(pl.read_parquet(legacy_path, columns=["kind", "row"]).filter(kind="processed"), "row")
    active = _rows(bags.select("spectra").explode("spectra", empty_as_null=False), "spectra")
    exceptions = []
    if lane == "fit":
        role, veto, inputs = fit_roles(data, roster, guard_path, meta, keys, bags)
        synthetic = pl.read_parquet(output(guard_path.parent, guard, "synthetic-excluded-keys.parquet"))["metric_key"]
        held = pl.concat([held, veto, synthetic]).unique()
        blocked = np.union1d(active, legacy)
        replay_queries = active
    else:
        blocked, veto, exceptions, inputs = w1_roles(data, guard, meta, bags, held)
        held = pl.concat([held, veto]).unique()
        blocked = np.union1d(blocked, legacy)
        role = meta["spec_row"]
        replay_queries = inputs.pop("full_query_acquisitions")
    if len(blocked) and (blocked[0] < 0 or blocked[-1] >= meta.height):
        raise ValueError("an acquisition veto points outside the signed library")
    # Restrict the initial join to this lane's available high-resolution
    # public reference rows before resolving owners and candidate keys.
    public = (meta.filter(pl.col("high_res") & ~pl.col("lib").str.starts_with("enveda")
                          & ~pl.col("lib").eq("unknown") & pl.col("spec_row").is_in(pl.Series(role).implode()))
              .select("mol_id", *ACQUISITION).join(keys, on="mol_id", validate="m:1"))
    blocked_mask = np.isin(components, np.unique(components[blocked]))
    eligible = eligible_reference_rows(public, public["spec_row"], held, lane=lane,
                                      blocked_rows=np.flatnonzero(blocked_mask), w1_held_keys=exceptions)
    candidates = lists.select(*PAIR_KEY)
    provisional = c1_pairs(bags, candidates, meta, eligible, components, cross_adduct=cross_adduct)
    final = provisional
    replay, replay_inputs = None, {}
    if replay_limit and provisional.height:
        refs = _rows(provisional, "lib_row")
        witnesses, replay, replay_inputs = replay_candidates(data, meta, replay_queries, refs, replay_limit)
        if witnesses.height:
            combined = np.concatenate([registered, witnesses.select("query_row", "reference_row").to_numpy()])
            closed = copy_components(exact, combined)
            clean = ~np.isin(closed[provisional["lib_row"].to_numpy()], np.unique(closed[replay_queries]))
            final = provisional.filter(pl.Series(clean))
        witnesses.write_parquet(out / "contained-copy-witnesses.parquet")
    final.join(lists.select(*PAIR_KEY, "rank"), on=PAIR_KEY, validate="m:1").sort(
        "bag_id", "rank", "query_row", "lib_row").write_parquet(out / "pairs.parquet")
    return {
        "lane": lane,
        "cross_adduct": cross_adduct,
        "scope": "candidate-key exact-reference opportunity upper bound",
        "replay_scope": ("active query acquisitions against proposed references" if replay is not None else None),
        "production_reference_roster": (
            "Retrieve donors from spectra before reading candidate keys. Keep the same donor slots for a present "
            "bag and its ABSENT twin. Use candidate keys only to qualify identity matches against those slots."
        ),
        "promotion_fit_certified": False,
        "inputs": inputs | {"native": receipt.file_digest(manifest_path), "guard": receipt.file_digest(guard_path),
                            "analog_guard": receipt.file_digest(analog_path), "registered_processed": processed,
                            "legacy_processed": receipt.file_digest(legacy_path), "replay": replay_inputs,
                            "pairing_code": receipt.file_digest(Path(__file__).with_name("reference_guard.py"))},
        "outputs": {file.name: receipt.file_digest(file) for file in out.iterdir()},
        "eligible_reference_rows": eligible.height, "active_query_acquisitions": int(len(active)),
        "independent_key_exceptions": len(exceptions), "registered_processed_edges": len(registered),
        "before_replay": summarize(bags, lists, provisional, lane), "retained": summarize(bags, lists, final, lane),
        "replay": replay, "source": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--slate", type=Path)
    parser.add_argument("--lane", choices=("fit", "w1"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-replay-pairs", type=int, default=8_000_000)
    parser.add_argument("--cross-adduct", action="store_true")
    args = parser.parse_args()
    if args.max_replay_pairs < 0:
        parser.error("--max-replay-pairs must be nonnegative")
    data = args.data.resolve()
    default = "lists-s3-strict" if args.lane == "fit" else "eval/w1"
    slate = args.slate or data / UNIFIED / default
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".c1-census-", dir=args.out.parent) as directory:
        stage = Path(directory) / "census"
        stage.mkdir()
        with usage.Scope() as scope:
            report = run(data, args.lane, slate, stage, args.max_replay_pairs, cross_adduct=args.cross_adduct)
        report["usage"] = scope.report()
        receipt.write(stage / "census.json", report)
        stage.rename(args.out)
    print(json.dumps({key: report[key] for key in ("lane", "before_replay", "retained", "replay", "usage")},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
