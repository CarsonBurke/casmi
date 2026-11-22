"""Read-only, hash-sampled price of exact donor identity filtering."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import polars as pl
import pyarrow as pa

from casmi import receipt, usage
from casmi.structure.digests import DigestStore, _code_digest
from casmi.structure.graph import graph_cache
from scripts.bench.key_price import legacy_key_lookup
from scripts.bench.refit_rank import active_freeze, identity_prefilter, previous_base
from scripts.bench.refit_rank_data import (
    CandidateGuard,
    formulas,
    heavy_formula,
    output,
    read_manifest,
    require_file,
)
from scripts.bench.refit_rank_graph import held_skeletons, legacy_filters, skeleton_lookup, stored_keys

DIVISOR = 256
KEY_SCHEMA = {"smiles": pl.String, "key": pl.String}


def probe(data: Path, work: Path, previous: Path, staging: Path) -> dict:
    started, cputime = perf_counter(), process_time()
    phases = {}

    def phase(name: str) -> None:
        nonlocal started, cputime
        wall, cpu = perf_counter(), process_time()
        phases[name] = {"wall_s": wall - started, "cpu_s": cpu - cputime}
        started, cputime = wall, cpu

    donors, ref = work / "freeze", work.parent / "reference"
    frozen = active_freeze(data, donors)
    require_file(ref / "manifest.json", frozen["reference"])
    archive, parent = previous_base(previous, frozen, ref)
    guard = CandidateGuard.read(data, frozen["inputs"]).whole_source_only()
    q = pl.read_parquet(output(donors, "queries.parquet"), columns=["qid"])
    roster = pl.scan_parquet(archive).select("qid", "smiles", "formula").filter(
        pl.col("qid").is_in(q["qid"].implode()) & (pl.col("smiles").hash(seed=0) % DIVISOR == 0))
    candidates = (identity_prefilter(roster, guard.whole_source).filter("identity_probe")
                  .group_by("smiles", "formula").agg(pl.len().alias("pool_rows")).collect(engine="streaming"))
    rows = formulas(candidates).with_columns(heavy=heavy_formula()).drop("formula")
    if rows["smiles"].n_unique() != rows.height:
        raise ValueError("distinct candidate drawings have conflicting formulas")
    measured = guard.measured.select("smiles", measured_key="key")
    rows = rows.join(measured, on="smiles", how="left", validate="1:1")
    pending = rows.filter(pl.col("measured_key").is_null())
    phase("sample")

    graphs = graph_cache(data / "cache")
    lookup = graphs.found(pl.concat([pending["smiles"], guard.held_drawings["smiles"]]))
    found = lookup.join(pending.select("smiles"), on="smiles", how="semi")
    targets = held_skeletons(graphs, guard.held_drawings, lookup)
    unknown_heavy = targets.filter(pl.col("skeleton").fill_null(0) == 0)["heavy"].unique()
    target_digests = targets["skeleton"].drop_nulls().unique()
    known = skeleton_lookup(graphs, found).rename({"skeleton": "drawn_digest"})
    missing = pending.select("smiles").join(found, on="smiles", how="anti")
    _, legacy = legacy_filters(
        data / "cache", missing.with_columns(core=pl.lit(False), key=pl.lit(True)), np.empty(0, np.uint64), 2,
    )
    rows = (rows.join(known, on="smiles", how="left", validate="1:1")
            .join(legacy.rename({"skeleton": "legacy_digest"}), on="smiles", how="left", validate="1:1")
            .with_columns(digest=pl.coalesce(pl.col("drawn_digest").replace(0, None), "legacy_digest"))
            .with_columns(skeleton_rules_out=(pl.col("digest").is_not_null() & pl.col("heavy").is_not_null() &
                          ~pl.col("heavy").is_in(unknown_heavy.implode()) &
                          ~pl.col("digest").is_in(target_digests.implode())).fill_null(False))
            .with_columns(needs_key=pl.col("measured_key").is_null() & ~pl.col("skeleton_rules_out")))
    phase("skeleton")

    todo = rows.filter("needs_key")
    isomer = data / "e2s/isomers"
    sparse = stored_keys(isomer, graphs, found.join(todo.select("smiles"), on="smiles", how="semi"))
    sparse = sparse.drop_nulls("key")
    parts = sorted((guard.cache / "metric_keys_nostereo").glob("*.parquet"))
    legacy_cache = staging / ".cache-snapshot"
    legacy_cache.mkdir()
    snapshot = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in parts}
    for p in parts:
        (legacy_cache / p.name).symlink_to(p)
    cache_request = todo.join(sparse.select("smiles"), on="smiles", how="anti")
    cached = legacy_key_lookup(legacy_cache, KEY_SCHEMA, "smiles", cache_request["smiles"])
    for p in parts:
        (legacy_cache / p.name).unlink()
    legacy_cache.rmdir()
    phase("key_lookup")

    rows = (rows.join(sparse.rename({"key": "isomer_key"}), on="smiles", how="left", validate="1:1")
            .join(cached.rename({"key": "cached_key"}).with_columns(cache_entry=pl.lit(True)),
                  on="smiles", how="left", validate="1:1")
            .with_columns(metric_key=pl.coalesce("measured_key", "isomer_key", "cached_key"),
                          cache_entry=pl.col("cache_entry").fill_null(False))
            .with_columns(route=pl.when(pl.col("measured_key").is_not_null()).then(pl.lit("measured_literal"))
                          .when("skeleton_rules_out").then(pl.lit("skeleton_rules_out"))
                          .when(pl.col("isomer_key").is_not_null()).then(pl.lit("isomer_index"))
                          .when(pl.col("cached_key").is_not_null()).then(pl.lit("key_cache"))
                          .when("cache_entry").then(pl.lit("cached_null_key"))
                          .otherwise(pl.lit("new_key_required")))
            .with_columns(protected_key=pl.col("metric_key").is_in(guard.whole_source.keys.implode()).fill_null(False))
            .sort("smiles"))
    rows.write_parquet(staging / "coverage.parquet")
    counts = rows.group_by("route").agg(pl.len().alias("drawings"), pl.col("pool_rows").sum()).sort("route")
    digest = DigestStore(graphs.root / f"digests_{_code_digest()}")
    return {"parent": parent, "archive": read_manifest(previous / "base/manifest.json")["outputs"]["pool.parquet"],
            "donors": receipt.file_digest(donors / "manifest.json"),
            "whole_source": frozen["whole_source"], "hash": {"engine": f"polars {pl.__version__}", "seed": 0,
            "divisor": DIVISOR, "remainder": 0}, "nice": os.getpriority(os.PRIO_PROCESS, 0),
            "threads": pl.thread_pool_size(), "coverage": counts.to_dicts(), "sample_drawings": rows.height,
            "sample_pool_rows": int(rows["pool_rows"].sum()), "protected_key_witnesses": int(rows["protected_key"].sum()),
            "drawn_skeletons": int((rows["drawn_digest"].fill_null(0) != 0).sum()),
            "legacy_skeletons": rows["legacy_digest"].len() - rows["legacy_digest"].null_count(),
            "need_fields": rows["hill"].null_count(), "held_drawings": targets.height,
            "unresolved_held_skeletons": targets.filter(pl.col("skeleton").fill_null(0) == 0).height,
            "graph_generation": graphs.generation(), "digest_rows": len(digest),
            "graph_database": receipt.file_digest(graphs.root / "database.json"),
            "isomer_meta": receipt.file_digest(isomer / "meta.json"), "metric_key_parts": snapshot,
            "output": receipt.file_digest(staging / "coverage.parquet"), "phases": phases}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work", "previous", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    nice, threads = os.getpriority(os.PRIO_PROCESS, 0), pl.thread_pool_size()
    if nice != 19 or threads > 2:
        p.error(f"expected absolute nice19 and at most 2 workers; got nice {nice}, {threads} Polars workers")
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        staged = Path(tmp)
        with usage.Scope(whole=True, interval=.05) as meter:
            result = probe(a.data, a.work, a.previous, staged)
        receipt.write(staged / "manifest.json", {"format": 1, **result, "scope": meter.report(),
                                                "source": receipt.file_digest(Path(__file__))})
        staged.rename(a.out)


if __name__ == "__main__":
    main()
