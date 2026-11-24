"""Refit W1's ranks on guarded historical NP/pub donors, with one signed OOF map.

Run as `python -m scripts.bench.refit_rank PHASE --data DATA --work WORK` from the checkout.
The order is freeze, base, fit-base, guide, fit-guided, then either fit-no-f or fit-stage2.
The scoring producer writes base-scores and guided-scores (new rows only) under WORK, then
forward-scores for the signed shortlist. Each directory signs its donor, fold and physical roster inputs.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import rank, receipt, usage
from casmi.cache import FingerprintCache, locked
from casmi.eval.pool import merge_guided
from casmi.eval.report import truth_popularity
from casmi.ranker_artifact import RankerArtifact, load_boosters
from scripts.bench.refit_rank_data import (
    DRAWINGS,
    KEYS,
    REASONS,
    CandidateGuard,
    WholeSourceGuard,
    formulas,
    freeze,
    heavy_formula,
    output,
    read_manifest,
    require_file,
    veto,
    whole_source_signatures,
)

INVERSE = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max")
LIBRARY = ("lib_sim_max", "lib_sim_mean", "lib_frag_max")
ANALOGS = ("ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1")
FORWARD = ("fwd_ll", "fwd_explained")
READOUT = ("fwd_readout",)
BASE_SCORES = {"inverse.parquet": INVERSE, "library.parquet": LIBRARY, "analogs.parquet": ANALOGS}
GUIDE_SCORES = {"inverse.parquet": INVERSE, "analogs.parquet": ANALOGS}
STAGE2_SCORES = {"forward.parquet": FORWARD, "readout.parquet": READOUT}
RECIPE = {"folds": 5, "rounds": 600, "max_neg": 2000, "pools": {"np": 1.0, "pub": 1.0},
          "non_np_share": 0.22, "hard_neg": 500, "hard_by": "joint_mean"}
TOP = 500
ARCHIVE_BATCH = 1 << 16


def signature(path: Path) -> dict:
    return receipt.file_digest(path)


def donor_binding(donors: Path) -> dict:
    return {"donors": signature(donors / "manifest.json"), "folds": signature(output(donors, "fold-map.parquet"))}


def load_scores(directory: Path, roster: Path, rows: pl.DataFrame, donors: Path, expected: dict,
                positions: np.ndarray | None = None, fold_map: pl.DataFrame | None = None) -> pl.DataFrame:
    signed = read_manifest(directory / "manifest.json")
    bindings = donor_binding(donors) | {"roster": signature(roster)}
    if any(signed.get(role) != sha for role, sha in bindings.items()) or not signed.get("provenance"):
        raise ValueError(f"evidence did not sign the exact roster, donors, folds and scoring provenance: {directory}")
    keys = rows.select(DRAWINGS)
    evidence = rows.select(KEYS)
    for name, columns in expected.items():
        file = require_file(directory / name, signed["outputs"][name])
        readout = name == "readout.parquet"
        values = rank.read_rows(file, [*DRAWINGS, *columns, *(["fold"] if readout else [])], rows=positions)
        if not values.select(DRAWINGS).equals(keys):
            raise ValueError(f"evidence is not in the signed physical (qid, ik14, smiles) order: {file}")
        if any(not values.schema[c].is_float() for c in columns):
            raise ValueError(f"nonfloating ranker evidence in {file}")
        if readout:
            if fold_map is None or signed["provenance"].get("readout_oof") is not True:
                raise ValueError("forward readout requires signed OOF provenance")
            heads = rank.folds_of(keys["qid"].to_numpy(), fold_map, RECIPE["folds"])
            if values.schema["fold"] != pl.Int8 or not values["fold"].equals(pl.Series("fold", heads.astype(np.int8))):
                raise ValueError("forward readout did not use the signed held-out heads")
        evidence = evidence.hstack(values.select(columns))
    return evidence


def rows_summary(rows: pl.LazyFrame, queries: pl.DataFrame) -> dict:
    counts = rows.group_by("qid").len().collect(engine="streaming")
    totals = counts.join(queries.select("qid", scans=pl.col("spectra").list.len()), on="qid", validate="1:1")
    if len(totals) != len(counts):
        raise ValueError("candidate roster contains a non-donor query")
    return {"candidate_queries": counts.height, "candidate_rows": counts["len"].sum(),
            "candidate_scan_pairs": (totals["len"].cast(pl.UInt64) * totals["scans"]).sum()}


def mask_summary(rows: pl.LazyFrame) -> dict:
    table = rows.select(*(pl.col(reason).sum() for reason in REASONS),
                        vetoed=veto().sum(), measured=(pl.col("measured") & ~veto()).sum(),
                        morgan_unverified=(~pl.col("measured") & ~veto()).sum()).collect(engine="streaming")
    return table.row(0, named=True)


def base_mask_summary(rows: pl.LazyFrame) -> dict:
    metrics = (*REASONS, "vetoed", "measured", "morgan_unverified")
    totals = (rows.with_columns(vetoed=veto(), measured=pl.col("measured") & ~veto(),
                               morgan_unverified=~pl.col("measured") & ~veto())
              .select(*(pl.col(c).sum() for c in metrics),
                      *(pl.col(c).filter(pl.col("is_true")).sum().alias(f"positive_{c}") for c in metrics))
              .collect(engine="streaming").row(0, named=True))
    return {c: totals[c] for c in metrics} | {"positives": {c: totals[f"positive_{c}"] for c in metrics}}


def remove_library_only(rows: pl.LazyFrame, owners: pl.Series) -> pl.LazyFrame:
    keep_library = pl.col("lib_mol_id").is_in(owners.implode()).fill_null(False)
    private_only = pl.col("in_library") & ~pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "generated")
    return rows.filter(~private_only | keep_library).with_columns(
        in_library=pl.col("in_library") & keep_library, lib_mol_id=pl.when(keep_library).then(pl.col("lib_mol_id")))


def write_incremental_pool(archive: Path, target: Path, qids: pl.Series,
                           denied: pl.Series, owners: pl.Series) -> None:
    """Maintain the old physical row order and bound wide-row decoding and encoding to one batch."""
    schema = pl.DataFrame(schema=pl.read_parquet_schema(archive)).to_arrow().schema
    keep = pl.col("qid").is_in(qids.implode()) & ~pl.col("smiles").is_in(denied.implode())
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for block in pq.ParquetFile(archive).iter_batches(batch_size=ARCHIVE_BATCH, use_threads=False):
            kept = pl.from_arrow(block).lazy().filter(keep)
            cleaned = remove_library_only(kept, owners).collect()
            if not cleaned.is_empty():
                writer.write_table(cleaned.to_arrow())


def check_reference(data: Path, frozen: dict, reference_info: dict) -> None:
    root = data / "bench/series-guard"
    guard_reference = data / "tmp/bench_20261120/incumbent-reference-v1/manifest.json"
    signed = read_manifest(require_file(guard_reference, reference_info["guard"]))
    if (reference_info["queries"] != frozen["historical_queries"]
            or reference_info["split_inputs"]["panel_enveda_ext_frozen.parquet"] != frozen["embargo"]
            or reference_info.get("zenodo") != frozen["embargo"]
            or reference_info.get("whole_source") != whole_source_signatures(data)
            or signed["joint"] != frozen["series_manifest"]):
        raise ValueError("the direct library uses a different donor, series or whole-source protection")
    # The frozen reference used v2. v3 updated audit fields; the three physical identity columns must agree.
    physical = ("spectrum_row", "spec_id", "mol_id")
    scan_name = "held-reference-scans.parquet"
    def scans(version: str, sha: dict) -> pl.DataFrame:
        report = require_file(root / f"weights-{version}/report.json", sha)
        info = json.loads(report.read_text())
        return pl.read_parquet(require_file(report.parent / scan_name, info["outputs"][scan_name]), columns=list(physical))
    if not scans("v2", signed["supplement"]).equals(scans("v3", frozen["series_supplement"])):
        raise ValueError("the direct library's supplemental vetoes differ from the active physical rows")


def active_freeze(data: Path, donors: Path) -> dict:
    frozen = read_manifest(donors / "manifest.json")
    if frozen.get("whole_source") != whole_source_signatures(data):
        raise ValueError("the donor bags do not bind the active whole-source guard")
    return frozen


def previous_base(previous: Path, frozen: dict, reference: Path) -> tuple[Path, dict]:
    manifest = previous / "base/manifest.json"
    old = read_manifest(manifest)
    bound = donor_binding(previous / "freeze")
    if (old["reference"] != read_manifest(reference / "manifest.json")["parent"]
            or old["donors"] != frozen["parent"] or any(old[k] != v for k, v in bound.items())):
        raise ValueError("the previous guarded candidate roster binds a different donor or reference parent")
    return output(previous / "base", "pool.parquet"), signature(manifest)


def identity_prefilter(candidates: pl.LazyFrame, guard: WholeSourceGuard) -> pl.LazyFrame:
    """Limit fresh metric-key lookup to drawings with a possible identity composition."""
    vocab = candidates.select("formula").unique().collect(engine="streaming")
    possible = (formulas(vocab).with_columns(heavy=heavy_formula())
                .filter(pl.col("heavy").is_null() | pl.col("heavy").is_in(guard.drawings["heavy"].unique().implode()))
                ["formula"].drop_nulls())
    literal = pl.col("smiles").is_in(guard.drawings["smiles"].unique().implode())
    return candidates.with_columns(
        whole_literal=literal, identity_probe=~literal & (
            pl.col("formula").is_null() | pl.col("formula").is_in(possible.implode())),
    )


def price_base(data: Path, work: Path, reference: Path, previous: Path) -> dict:
    donors = work / "freeze"
    frozen = active_freeze(data, donors)
    require_file(reference / "manifest.json", frozen["reference"])
    archive, parent = previous_base(previous, frozen, reference)
    selection = pl.read_parquet(output(donors, "queries.parquet"))
    guard = WholeSourceGuard.read(data)
    owners = pl.read_parquet(output(reference, "usable-library-owners.parquet"))["mol_id"]
    columns = ["qid", "smiles", "formula", "lib_mol_id", "in_library", "in_pubchem", "in_lotus", "in_coconut", "generated"]
    stream = pl.scan_parquet(archive).select(columns).filter(pl.col("qid").is_in(selection["qid"].implode()))
    eligible = identity_prefilter(stream, guard)
    unauthenticated_library = pl.col("in_library") & ~pl.col("lib_mol_id").is_in(owners.implode()).fill_null(False)
    private_only = unauthenticated_library & ~pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "generated")
    metrics = eligible.with_columns(library_downgrade=unauthenticated_library, library_only_removed=private_only)
    counts = (metrics.group_by("qid").agg(pl.len().alias("rows"), *(pl.col(c).sum() for c in (
        "whole_literal", "identity_probe", "library_downgrade", "library_only_removed")))
        .collect(engine="streaming").join(selection.select("qid", scans=pl.col("spectra").list.len()), on="qid", validate="1:1"))
    prices = {c: {"rows": counts[c].sum(), "pairs": (counts[c].cast(pl.UInt64) * counts["scans"]).sum()}
              for c in counts.columns if c not in ("qid", "scans")}
    distinct = (metrics.filter(pl.col("identity_probe")).select(pl.col("smiles").approx_n_unique())
                .collect(engine="streaming").item())
    return donor_binding(donors) | {"parent": parent, "archive": signature(archive), "reference": frozen["reference"],
                                   "scope_counts": prices, "possible_alias_drawings_estimate": distinct}


def incremental_base(data: Path, selected: pl.LazyFrame, guard: CandidateGuard,
                     staging: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """Keep each graph working set narrow and look up exact identity keys just once."""
    from casmi.structure.graph import graph_cache
    from scripts.bench.refit_rank_graph import held_topologies, stored_keys

    guard = guard.whole_source_only()
    graphs = graph_cache(data / "cache")
    candidates = identity_prefilter(selected.select("smiles", "formula"), guard.whole_source)
    shortlist = candidates.filter(pl.col("whole_literal") | pl.col("identity_probe")).select("smiles", "formula")
    counts = {"probe_rows": 0, "probe_drawings": 0, "skeleton_exclusions": 0, "sparse_keys": 0}
    pending = []
    with TemporaryDirectory(prefix=".identities-", dir=staging) as tmp:
        parts = Path(tmp)
        partition = (pl.col("smiles").hash(seed=0) % 8).alias("partition")
        shortlist.sink_parquet(pl.PartitionBy(parts, key=partition, include_key=False),
                               engine="streaming")
        topology = held_topologies(graphs, guard.held_drawings)
        for part in sorted(parts.rglob("*.parquet")):
            rows = pl.read_parquet(part)
            counts["probe_rows"] += len(rows)
            prepared = guard.prepare(rows, workers, topology)
            counts["probe_drawings"] += len(prepared)
            counts["skeleton_exclusions"] += int(prepared["different_key"].sum())
            pending.append(prepared.filter(pl.col("need_key") | pl.col("need_fields") | pl.col("key").is_not_null()))
    remaining = pl.concat(pending) if pending else guard.prepare(pl.DataFrame(schema={"smiles": pl.String,
                                                                                    "formula": pl.String}), workers)
    exact = remaining.filter("need_key")["smiles"]
    sparse = stored_keys(data / "e2s/isomers", graphs, graphs.found(exact)).drop_nulls("key")
    counts["sparse_keys"] = len(sparse)
    remaining = remaining.join(sparse.rename({"key": "indexed_key"}), on="smiles", how="left", validate="1:1")
    remaining = remaining.with_columns(key=pl.coalesce("key", "indexed_key")).drop("indexed_key")
    counts["literal_key_requests"] = remaining.filter(pl.col("need_key") & pl.col("key").is_null()).height
    return guard.resolve(remaining, workers), counts


def base(data: Path, work: Path, reference: Path, out: Path, workers: int, previous: Path | None = None) -> dict:
    donors = work / "freeze"
    selection = pl.read_parquet(output(donors, "queries.parquet"))
    library = output(reference, "usable-library-owners.parquet")
    frozen = active_freeze(data, donors)
    require_file(reference / "manifest.json", frozen["reference"])
    guard = CandidateGuard.read(data, frozen["inputs"])
    archive, parent = (previous_base(previous, frozen, reference) if previous is not None else
                       (data / "eval_v2/pool.parquet", None))
    selected = pl.scan_parquet(archive).filter(pl.col("qid").is_in(selection["qid"].implode()))
    lookup = {}
    if previous is not None:
        status, lookup = incremental_base(data, selected, guard, out, workers)
    else:
        status = guard.assess(selected.select("smiles", "formula").unique().collect(engine="streaming"), workers)
    # In the incremental case the antecedent proves unchanged rows and only keys surviving
    # the topology screen are scored here. The final wide stream uses a small deny set.
    reports = selected.select("smiles", "is_true")
    if previous is not None:
        reports = reports.filter(pl.col("smiles").is_in(status["smiles"].implode()))
    reports = reports.join(status.lazy(), on="smiles", how="inner")
    report = base_mask_summary(reports)
    if any(report["positives"][c] for c in ("series_identity", "external", "whole_source")):
        raise ValueError("a positive archived donor identity failed the donor guard")
    report["distinct_drawings"] = mask_summary(status.lazy())
    target = out / "pool.parquet"
    denied = status.filter(veto())["smiles"]
    owners = pl.read_parquet(library)["mol_id"]
    if previous is not None:
        write_incremental_pool(archive, target, selection["qid"], denied, owners)
    else:
        kept = selected.filter(~pl.col("smiles").is_in(denied.implode()))
        remove_library_only(kept, owners).sink_parquet(target, engine="streaming")
    result = rows_summary(pl.scan_parquet(target), selection)
    return donor_binding(donors) | {"archive": signature(archive), "reference": frozen["reference"], "parent": parent,
                                   "mask_scope": "whole_source_key_resolution" if parent is not None else "full",
                                   "identity_lookup": lookup, "masks": report, **result}


@contextmanager
def shared_guided_paths(data: Path):
    """Use the registered caches and catalogue from an isolated worktree."""
    from casmi.cache import CACHE
    from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, MetricKeys, _morgan_bits_chunk
    from casmi.eval import candidates
    from casmi.generate import guided, pipeline
    from casmi.structure import graph

    cache = data / "cache" / CACHE.name
    original_graph = graph.graph_cache

    def shared_graph_cache(cache: Path | None = None):
        """The shared cache by default. A caller's own cache stands: modules first imported here bind this name, and
        they pass their cache positionally."""
        return original_graph(data / "cache" if cache is None else cache)
    metric_keys = partial(candidates.metric_keys, store=cache / MetricKeys.NAME)
    settings = (
        (pipeline, "DB", data / "db/structures.parquet"),
        (pipeline, "EDIT_CACHE", cache / pipeline.EDIT_CACHE.name),
        (pipeline, "IDENTITY_CACHE", cache / pipeline.IDENTITY_CACHE.name),
        (pipeline, "metric_keys", metric_keys),
        (candidates, "metric_keys", metric_keys),
        (guided, "morgan_cache", partial(FingerprintCache, cache / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}",
                                         _morgan_bits_chunk, val_dtype=None)),
        (graph, "graph_cache", shared_graph_cache),
    )
    originals = [(module, name, getattr(module, name)) for module, name, _ in settings]
    try:
        for module, name, value in settings:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in originals:
            setattr(module, name, value)


def write_guided_pool(base: pl.LazyFrame, products: pl.DataFrame, truth: pl.DataFrame, out: Path,
                      workers: int, *, bags_per_batch: int = 24) -> None:
    """Merge complete query spans and resolve all new truth labels in one cache pass."""
    from casmi.eval.candidates import label_truth

    keys = list(KEYS)
    qid_type = base.collect_schema()["qid"]
    products = products.cast({"qid": qid_type})
    truth = truth.cast({"qid": qid_type})
    existing = base.select(keys).join(products.select(keys).lazy(), on=keys, how="semi").collect(engine="streaming")
    additions = products.join(existing, on=keys, how="anti", maintain_order="left")
    hits = additions.filter(label_truth(additions, truth, workers)).select(keys).with_columns(_hit=pl.lit(True))
    ids = truth["qid"].unique().sort()
    if len(ids) == 0 or products.filter(~pl.col("qid").is_in(ids.implode())).height:
        raise ValueError("guided products use a query outside the donor roster")
    base_rows = 0
    with ExitStack() as stack:
        pool_writer = new_writer = None
        for span in ids.to_frame().iter_slices(bags_per_batch):
            low, high = span["qid"][0], span["qid"][-1]
            mask = pl.col("qid").is_between(low, high)
            original = base.filter(mask).collect(engine="streaming")
            base_rows += len(original)
            grown = merge_guided(original, products.filter(mask), None, workers)
            grown = (grown.join(hits.filter(mask), on=keys, how="left", maintain_order="left", validate="m:1")
                     .with_columns(is_true=pl.col("is_true") | pl.col("_hit").fill_null(False)).drop("_hit"))
            new = grown.join(original.select(keys), on=keys, how="anti", maintain_order="left")
            if pool_writer is None:
                pool_writer = stack.enter_context(pq.ParquetWriter(out / "pool.parquet", grown.to_arrow().schema,
                                                                  compression="zstd"))
                new_writer = stack.enter_context(pq.ParquetWriter(out / "new.parquet", new.to_arrow().schema,
                                                                 compression="zstd"))
            pool_writer.write_table(grown.to_arrow())
            new_writer.write_table(new.to_arrow())
    if base_rows != base.select(pl.len()).collect().item():
        raise ValueError("guided query spans did not cover the full base roster")


ASSESS_CHUNK = 200_000


def assess_chunked(guard, candidates: pl.DataFrame, workers: int, chunk: int = ASSESS_CHUNK) -> pl.DataFrame:
    """`guard.assess` with one indexed screen (`prepare`) over the whole roster and the cache-filling resolution in
    chunks. Both decide each drawing alone, so the result is the whole-frame call's. One whole-roster `assess` over
    the donor roster's seeds passed 12G (OOM-killed 2026-11-22 at 2 workers). Chunking all of `assess` re-read the
    graph and molgraph indexes (about 10 GB, beyond a 12G scope's page cache) once per chunk."""
    rows = candidates.unique(maintain_order=True)
    if rows.height <= chunk or rows["smiles"].n_unique() != rows.height:  # a conflict is the whole call's to raise
        return guard.assess(rows, workers)
    prepared = guard.prepare(rows, workers)
    return pl.concat([guard.resolve(prepared.slice(i, chunk), workers) for i in range(0, prepared.height, chunk)])


def guide(data: Path, work: Path, out: Path, workers: int) -> dict:
    from casmi.generate import guided, pipeline

    donors = work / "freeze"
    queries = pl.read_parquet(output(donors, "queries.parquet"))
    fit = work / "fit-base"
    binding = donor_binding(donors)
    fit_info = read_manifest(fit / "manifest.json")
    if any(fit_info[k] != v for k, v in binding.items()):
        raise ValueError("base OOF ranks belong to different donor folds")
    path = require_file(work / "base/pool.parquet", fit_info["inputs"]["pool"])
    ranked = output(fit, "ranked.parquet")
    base_pool = pl.scan_parquet(path)
    refs = guided.reference_smiles(base_pool, pl.scan_parquet(ranked), 5)
    masses = base_pool.group_by("qid").agg(pl.col("query_mass").first()).collect()
    guard = CandidateGuard.read(data, active_freeze(data, donors)["inputs"])
    isomers = data / "e2s/isomers"
    with shared_guided_paths(data):
        seeds = guided.select_seeds(masses, refs, 20 + guided.SPARE, 10.0, workers, isomers=isomers)
        c3 = queries.filter(pl.col("cls") == "C3").select("qid", "key", "smiles")
        seeds = seeds.join(pipeline.c3_seed_exclusions(seeds, c3, workers), on=["qid", "seed_ik14"], how="anti")
        seed_status = assess_chunked(guard, seeds.select(smiles=pl.col("seed_smiles"), formula=pl.lit(None, pl.String)),
                                     workers)
        seeds = seeds.join(seed_status.rename({"smiles": "seed_smiles"}), on="seed_smiles", validate="m:1")
        seed_report = mask_summary(seeds.lazy())
        seeds = (seeds.filter(~veto()).drop(*REASONS, "measured")
                 .sort("qid", "edit", "seed_sim", "seed_literature", "seed_ik14",
                       descending=[False, False, True, True, False])
                 .group_by("qid", "edit", maintain_order=True).head(20))
        products = guided.guided_products(seeds, workers)
        status = assess_chunked(guard, products.select("smiles", "formula"), workers)
        products = products.join(status, on="smiles", validate="m:1")
        product_report = mask_summary(products.lazy())
        truth = queries.select("qid", true_key=pl.col("key"), true_formula=pl.col("formula"), true_smiles=pl.col("smiles"))
        write_guided_pool(base_pool, products.filter(~veto()).drop(*REASONS, "measured"), truth, out, workers)
    return binding | {"base": signature(path), "base_oof": signature(ranked), "catalogue": signature(data / "db/structures.parquet"),
                      "isomers": signature(isomers / "meta.json"), "seed_masks": seed_report, "product_masks": product_report,
                      "seed_limit": 20, "max_spare": guided.SPARE,
                      "new": rows_summary(pl.scan_parquet(out / "new.parquet"), queries),
                      **rows_summary(pl.scan_parquet(out / "pool.parquet"), queries)}


def apply_features(rows: pl.DataFrame, evidence: pl.DataFrame) -> pl.DataFrame:
    if not rows.select(KEYS).equals(evidence.select(KEYS)):
        raise ValueError("candidate and scoring tables disagree on physical keys or order")
    return rows.hstack(evidence.drop(KEYS))


def shortlist(rows: pl.DataFrame, ranked: pl.DataFrame) -> pl.DataFrame:
    if not rows.select(KEYS).equals(ranked.select(KEYS)):
        raise ValueError("stage-1 rankings and physical pool disagree on keys or order")
    return rows.filter(ranked.select(rank.shortlist(TOP)).to_series())


def select_evidence(directory: Path, roster: Path, donors: Path, expected: dict,
                    short: pl.DataFrame | None) -> pl.DataFrame:
    """Map the shortlist onto source physical rows before reading the corresponding score blocks."""
    if short is None:
        rows = pl.read_parquet(roster, columns=list(DRAWINGS))
        return load_scores(directory, roster, rows, donors, expected)
    found = (pl.scan_parquet(roster).with_row_index("_position").select(*DRAWINGS, "_position")
             .join(short.lazy(), on=DRAWINGS, how="semi", maintain_order="left").collect(engine="streaming"))
    return load_scores(directory, roster, found.select(DRAWINGS), donors, expected, found["_position"].to_numpy())


def base_candidate_batches(work: Path, roster: Path, donors: Path):
    """Bound physical identity verification to one row span of the four signed Parquets."""
    directory = work / "base-scores"
    signed = read_manifest(directory / "manifest.json")
    binding = donor_binding(donors) | {"roster": signature(roster)}
    if any(signed.get(name) != value for name, value in binding.items()) or not signed.get("provenance"):
        raise ValueError("base evidence belongs to a different donor roster")
    pool = pq.ParquetFile(roster)
    schema = dict(pl.read_parquet_schema(roster))
    inputs = []
    for name, columns in BASE_SCORES.items():
        path = require_file(directory / name, signed["outputs"][name])
        types = pl.read_parquet_schema(path)
        if any(not types[col].is_float() for col in columns):
            raise ValueError(f"nonfloating ranker evidence in {path}")
        schema.update({col: types[col] for col in columns})
        inputs.append(pq.ParquetFile(path).iter_batches(batch_size=ARCHIVE_BATCH, columns=[*DRAWINGS, *columns],
                                                       use_threads=False))
    _, features = rank.feature_exprs(pl.DataFrame(schema=schema))
    needed = set(rank.prior_score().meta.root_names()) | set(DRAWINGS) | {"is_true", "joint_mean"}
    needed.update(c for expr in features.values() for c in expr.meta.root_names())
    pool_cols = [col for col in pool.schema_arrow.names if col in needed]
    base = pool.iter_batches(batch_size=ARCHIVE_BATCH, columns=pool_cols, use_threads=False)
    for raw, *score_batches in zip(base, *inputs, strict=True):
        rows = pl.from_arrow(raw)
        keys = rows.select(DRAWINGS)
        values = [pl.from_arrow(batch) for batch in score_batches]
        if any(not value.select(DRAWINGS).equals(keys) for value in values):
            raise ValueError("base evidence does not preserve physical drawing order")
        yield rows.drop("smiles").hstack([col for value in values for col in value.drop(DRAWINGS)])


def read_base_candidates(work: Path, roster: Path, donors: Path) -> pl.DataFrame:
    chunks = list(base_candidate_batches(work, roster, donors))
    if not chunks:
        raise ValueError("guarded donor roster has no candidates")
    result = pl.concat(chunks, rechunk=False)
    print(f"aligned base donor candidates: {len(result)} rows, {result.estimated_size('gb'):.2f} GB", flush=True)
    return result


def write_base_oof(args, out, inputs, base_path, donors, fold_map):
    """Publish held-fold ranks a complete query span at a time after the staged fit."""
    model = out / "model"
    contract = json.loads((model / "contract.json").read_text())
    templates = args.data / "kaggle/casmi-overlay-v10-guided/data/models/ranker/fold0.txt"
    made = receipt.receipt(inputs | {"frozen_feature_template": templates},
                           RECIPE | {"phase": args.phase, "num_threads": args.workers}, {"folds": fold_map})
    old = contract["receipt"]
    if any(old[k] != made[k] for k in ("inputs", "tables", "config", "versions")):
        raise ValueError("the completed base ensemble belongs to another donor roster or recipe")
    if old["source"]["casmi.rank"] != made["source"]["casmi.rank"]:
        raise ValueError("ranker feature implementation changed after fitting")
    models = load_boosters(model, allow_legacy=False)
    columns = ("qid", "ik14", "is_true")
    count = 0
    carry = None

    def ranked(frame):
        nonlocal count
        oof, cleared = rank.score_oof(frame, models, fold_map=fold_map, num_threads=args.workers,
                                       device=args.score_device)
        ids = frame["qid"].to_numpy()
        folds = rank.folds_of(ids, fold_map, RECIPE["folds"]).astype(np.int8)
        count += len(frame)
        return frame.select(*columns).with_columns(rank_score=oof, rank_score_non_np=cleared, fold=folds).to_arrow()

    path = out / "ranked.parquet"
    temporary = out / ".ranked.tmp.parquet"
    schema = pl.read_parquet_schema(base_path)
    layout = pl.DataFrame(schema={c: schema[c] for c in columns} | {
        "rank_score": pl.Float64, "rank_score_non_np": pl.Float64, "fold": pl.Int8}).to_arrow().schema
    with pq.ParquetWriter(temporary, layout, compression="zstd") as writer:
        for block in base_candidate_batches(args.work, base_path, donors):
            if carry is not None:
                block = pl.concat([carry, block], rechunk=False)
            if not block["qid"].is_sorted():
                raise ValueError("base roster does not preserve query order")
            ids = block["qid"].to_numpy()
            split = int(np.searchsorted(ids, ids[-1], "left"))
            if split:
                writer.write_table(ranked(block.head(split)))
            carry = block.slice(split)
        if carry is not None:
            writer.write_table(ranked(carry))
    if count != pq.ParquetFile(base_path).metadata.num_rows:
        raise ValueError("staged rank publication lost donor candidate rows")
    temporary.replace(path)
    receipt.write(path.with_suffix(".receipt.json"), made)
    return donor_binding(donors) | {"inputs": made["inputs"], "recipe": made["config"],
                                    "rank_columns": contract["features"], "scored_rows": count}


def read_guided_candidates(work: Path, pool: Path, base: Path, new: Path, donors: Path, queries: pl.DataFrame) -> pl.DataFrame:
    """Assemble the full guided features on complete query spans with signed physical score rows."""
    schema = dict(pl.read_parquet_schema(pool))
    bindings = donor_binding(donors)
    sources = []
    for path, stage, expected in ((base, "base-scores", BASE_SCORES), (new, "guided-scores", GUIDE_SCORES)):
        directory = work / stage
        signed = read_manifest(directory / "manifest.json")
        expected_inputs = bindings | {"roster": signature(path)}
        if any(signed.get(k) != v for k, v in expected_inputs.items()) or not signed.get("provenance"):
            raise ValueError(f"score evidence belongs to a different donor roster: {directory}")
        projections = []
        for name, columns in expected.items():
            file = require_file(directory / name, signed["outputs"][name])
            types = pl.read_parquet_schema(file)
            if any(not types[col].is_float() for col in columns):
                raise ValueError(f"nonfloating ranker evidence in {file}")
            schema.update({col: types[col] for col in columns})
            projections.append(pl.scan_parquet(file).select(*DRAWINGS, *columns))
        sources.append((pl.scan_parquet(path).select(DRAWINGS), projections))
    _, exprs = rank.feature_exprs(pl.DataFrame(schema=schema))
    needed = set(rank.prior_score().meta.root_names()) | set(KEYS) | {"is_true", "joint_mean"}
    needed.update(c for expr in exprs.values() for c in expr.meta.root_names())
    rows = pl.scan_parquet(pool).select([c for c in pl.read_parquet_schema(pool) if c in needed])
    pieces = []
    for ids in queries.select("qid").unique().sort("qid").iter_slices(24):
        mask = pl.col("qid").is_between(ids["qid"][0], ids["qid"][-1])
        channels = []
        for roster, projections in sources:
            keys = roster.filter(mask).collect(engine="streaming")
            tables = [scores.filter(mask).collect(engine="streaming") for scores in projections]
            if any(not t.select(DRAWINGS).equals(keys) for t in tables):
                raise ValueError("guided evidence lost signed physical drawing order")
            channels.append(keys.select(KEYS).hstack([col for t in tables for col in t.drop(DRAWINGS)]))
        evidence = pl.concat(channels, how="diagonal").sort(*KEYS)
        pieces.append(apply_features(rows.filter(mask).collect(engine="streaming"), evidence))
    result = pl.concat(pieces, rechunk=False)
    print(f"aligned guided donor candidates: {len(result)} rows, {result.estimated_size('gb'):.2f} GB", flush=True)
    return result


def refit(args, out: Path) -> dict | None:
    work = args.work
    donors = work / "freeze"
    frozen = active_freeze(args.data, donors)
    q = output(donors, "queries.parquet")
    folds_path = output(donors, "fold-map.parquet")
    queries = pl.read_parquet(q)
    fold_map = rank.read_fold_map(folds_path)
    binding = donor_binding(donors)
    base_info = read_manifest(work / "base/manifest.json")
    if (base_info["reference"] != frozen["reference"]
            or any(base_info[key] != value for key, value in binding.items())):
        raise ValueError("base candidate roster uses different donor bags, folds or references")
    base_path = work / "base/pool.parquet"
    guided_fit = args.phase != "fit-base"
    stage2 = args.phase in ("fit-no-f", "fit-stage2")
    pool, shortlist_physical = base_path, None
    if guided_fit:
        guide_info = read_manifest(work / "guide/manifest.json")
        if (guide_info["base"] != base_info["outputs"]["pool.parquet"]
                or any(guide_info[key] != value for key, value in binding.items())):
            raise ValueError("guided candidates use a different base or donor fold map")
        pool = output(work / "guide", "pool.parquet")
    priors = rank.prior_score().meta.root_names()
    inputs = {"pool": pool, "queries": q, "fold_map": folds_path,
              "base_scores": work / "base-scores/manifest.json",
              "data_adapter": Path(__file__).with_name("refit_rank_data.py")}
    origins = read_manifest(inputs["base_scores"])["provenance"]
    if origins["reference"] != base_info["reference"]:
        raise ValueError("base references changed after binding the candidate roster")
    if args.phase == "fit-base" and not args.prepare_samples and args.train_folds is None and (out / "model/manifest.json").is_file():
        require_file(base_path, base_info["outputs"]["pool.parquet"])
        return write_base_oof(args, out, inputs, base_path, donors, fold_map)
    if stage2:
        # No stage-1 scores as fit features. They determine physical shortlist membership and the final lift only.
        rank_info = read_manifest(work / "fit-guided/manifest.json")
        if (rank_info["inputs"]["pool"] != guide_info["outputs"]["pool.parquet"]
                or any(rank_info[key] != value for key, value in binding.items())):
            raise ValueError("guided ranker used a different pool or donor fold map")
        ranked_path = output(work / "fit-guided", "ranked.parquet")
        request = output(work / "fit-guided", "shortlist.parquet")
        inputs.update(ranked=ranked_path, shortlist=request)
        ranked = pl.read_parquet(ranked_path)
        true_rows = pl.scan_parquet(pool).filter(pl.col("is_true")).select("qid", "is_true", *priors)
        popularity = truth_popularity(true_rows.collect(engine="streaming"))
        short = ranked.select(rank.shortlist(TOP)).to_series().to_numpy()
        shortlist_physical = pl.read_parquet(request, columns=list(DRAWINGS))
        columns = [c for c in pl.read_parquet_schema(pool) if c not in rank.POOL_UNREAD - {"smiles"}]
        rows = rank.read_pool(pool, columns=columns, rows=np.flatnonzero(short))
        if not rows.select(DRAWINGS).equals(shortlist_physical) or not ranked.filter(pl.Series(short)).select(KEYS).equals(rows.select(KEYS)):
            raise ValueError("guided ranks, stage-2 request and scored roster disagree")
        rows = rows.drop("smiles")
    elif not guided_fit:
        require_file(base_path, base_info["outputs"]["pool.parquet"])
        cands = read_base_candidates(work, base_path, donors)
        popularity = truth_popularity(cands)

    # Reuse base evidence on physically unchanged candidates only. Every guided addition has a new signed row.
    if guided_fit:
        require_file(base_path, base_info["outputs"]["pool.parquet"])
        new_path = output(work / "guide", "new.parquet")
        inputs["new_scores"] = work / "guided-scores/manifest.json"
        new_origins = read_manifest(inputs["new_scores"])["provenance"]
        if any(new_origins.get(role) != origins.get(role) for role in ("checkpoint", "reference", "scorer", "runtime")):
            raise ValueError("base and guided evidence use different inverse or reference artifacts")
        if stage2:
            evidence = select_evidence(work / "base-scores", base_path, donors, BASE_SCORES, shortlist_physical)
            added = select_evidence(work / "guided-scores", new_path, donors, GUIDE_SCORES, shortlist_physical)
            evidence = pl.concat([evidence, added], how="diagonal").sort(*KEYS)
        else:
            cands = read_guided_candidates(work, pool, base_path, new_path, donors, queries)
            popularity = truth_popularity(cands)
    if stage2:
        if args.phase == "fit-stage2":
            inputs["forward_scores"] = work / "forward-scores/manifest.json"
            forward = load_scores(work / "forward-scores", request, shortlist_physical, donors, STAGE2_SCORES,
                                  fold_map=fold_map)
            evidence = apply_features(evidence, forward)
        for role in ("base_scores", "new_scores"):
            if signature(inputs[role]) != rank_info["inputs"][role]:
                raise ValueError("shortlist selection and stage-2 fit use different cheap evidence")
    if stage2:
        cands = apply_features(rows, evidence)
        del rows, evidence
    expected = args.data / "kaggle/casmi-overlay-v10-guided/data/models" / (
        "ranker_s2" if args.phase == "fit-stage2" else "ranker_g" if guided_fit else "ranker") / "fold0.txt"
    with expected.open() as model:
        names = next(line.removeprefix("feature_names=").split() for line in model if line.startswith("feature_names="))
    if rank.features(cands.head(0))[1] != names:
        raise ValueError(f"rank feature order differs from the frozen W1 recipe: {expected}")
    inputs["frozen_feature_template"] = expected
    params = {"num_threads": args.workers}
    made = receipt.receipt(inputs, RECIPE | {"phase": args.phase, "num_threads": args.workers}, {"folds": fold_map})
    samples = work / f"{args.phase}-samples"
    model = out / "model"
    fit_receipt = made
    if (samples / "manifest.json").is_file():
        contract_file = model / "contract.json"
        contract = json.loads(contract_file.read_text())
        staged = json.loads((samples / "manifest.json").read_text())
        fit_receipt = contract["receipt"]
        # The signed sample producer can precede a change to this driver's dispatch.
        # Its input matrices and the numerical rank implementation must still bind the same recipe.
        if (staged["contract"] != signature(contract_file)
                or any(fit_receipt[k] != made[k] for k in ("inputs", "config", "tables", "versions"))
                or {k: v for k, v in fit_receipt["source"].items() if k.startswith("casmi.")}
                != {k: v for k, v in made["source"].items() if k.startswith("casmi.")}):
            raise ValueError("the staged ranker samples belong to another fit")
        if not (model / "manifest.json").is_file() and not args.prepare_samples:
            raise ValueError("train the staged ranker samples before publishing OOF")
    artifact = RankerArtifact(model, fit_receipt, RECIPE["folds"], names)
    models = rank.fit_boosters(cands, queries, **RECIPE, popularity=popularity, fold_map=fold_map,
                               params=params, artifact=artifact, train_folds=args.train_folds, scratch=work,
                               sample_out=samples if args.prepare_samples else None)
    if args.train_folds is not None or args.prepare_samples:
        return None
    oof, non_np = rank.score_oof(cands, models, fold_map=fold_map, num_threads=args.workers,
                                 device=args.score_device)
    if stage2:
        cands = rank.above_stage1(ranked, short, oof, non_np)
    else:
        cands = cands.with_columns(rank_score=pl.Series(oof), rank_score_non_np=pl.Series(non_np))
    rank.write_ranked(cands, fold_map, RECIPE["folds"], out / "ranked.parquet", made)
    if args.phase == "fit-guided":
        kept = cands.select(rank.shortlist(TOP)).to_series()
        drawn = rank.read_rows(pool, [*DRAWINGS, "formula"], np.flatnonzero(kept.to_numpy()))
        if not drawn.select(KEYS).equals(cands.select(KEYS).filter(kept)):
            raise ValueError("guided shortlist lost the signed physical drawing order")
        drawn.write_parquet(out / "shortlist.parquet")
    return donor_binding(donors) | {"inputs": made["inputs"], "recipe": made["config"],
                                   "rank_columns": names, "scored_rows": len(oof)}


def publish(out: Path, result: dict, scope) -> None:
    outputs = {str(p.relative_to(out)): signature(p) for p in out.rglob("*")
               if p.is_file() and not p.name.endswith(".lock") and p.name != "lock"}
    stats = scope.path / "io.stat" if scope.path is not None else None
    io = stats.read_text().splitlines() if stats is not None and stats.exists() else []
    receipt.write(out / "manifest.json", {"format": 1, **result, "outputs": outputs, "scope": scope.report(), "io": io})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "price-base", "base", "fit-base", "guide", "fit-guided", "fit-no-f", "fit-stage2"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="signed direct/analogue reference directory (WORK/../reference)")
    parser.add_argument("--previous-work", type=Path, help="incrementally restrict an existing signed donor work directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-folds", type=int, nargs="+")
    parser.add_argument("--score-device", choices=rank.DEVICES, default="cpu",
                        help="walk the OOF trees on this device (cuda: casmi.forest, LightGBM's scores bit for bit)")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--prepare-samples", action="store_true")
    stages.add_argument("--fit-samples", action="store_true")
    args = parser.parse_args()
    verifiable_folds = set(range(RECIPE["folds"]))
    if not 1 <= args.workers <= 8 or (args.train_folds is not None and (
            not args.phase.startswith("fit-") or not set(args.train_folds) <= verifiable_folds
            or len(set(args.train_folds)) != len(args.train_folds))):
        parser.error("expected 1..8 workers and unique requested fit folds in 0..4")
    if (args.prepare_samples or args.fit_samples) and (not args.phase.startswith("fit-") or args.train_folds):
        parser.error("sample staging requires a fit phase with its complete fold set")
    if args.train_folds is not None:
        args.train_folds = tuple(args.train_folds)
    args.data, args.work = args.data.resolve(), args.work.resolve()
    if args.previous_work is not None:
        args.previous_work = args.previous_work.resolve()
    elif args.phase == "price-base":
        parser.error("price-base requires --previous-work")
    reference = (args.reference or args.work.parent / "reference").resolve()
    if args.phase == "base" and args.previous_work is not None:
        # The host's automatic niceness rule can override the launcher's value during Python startup.
        for entry in Path("/proc/self/task").iterdir():
            with suppress(ProcessLookupError):
                os.setpriority(os.PRIO_PROCESS, int(entry.name), 19)
    args.work.mkdir(parents=True, exist_ok=True)
    out = args.work / args.phase
    with locked(args.work / f".{args.phase}.lock"):
        if (out / "manifest.json").exists():
            raise FileExistsError(out / "manifest.json")
        if args.phase.startswith("fit-"):
            with usage.Scope(whole=True, interval=.05) as meter:
                out.mkdir(exist_ok=True)
                if args.fit_samples:
                    contract = json.loads((out / "model/contract.json").read_text())
                    if contract["receipt"]["source"].get("casmi.rank") != signature(Path(rank.__file__))["sha256"]:
                        raise ValueError("the sampled ranker uses a different numerical implementation")
                    artifact = RankerArtifact(out / "model", contract["receipt"], contract["folds"], contract["features"])
                    rank.fit_sampled(args.work / f"{args.phase}-samples", artifact)
                    result = None
                else:
                    result = refit(args, out)
            if result is None:
                if args.prepare_samples or args.fit_samples:
                    name = "prepare" if args.prepare_samples else "fit"
                    receipt.write(out / f"sample-{name}-usage.json", {"scope": meter.report()})
                print(meter.report())
            else:
                publish(out, result, meter)
            return

        with TemporaryDirectory(prefix=f".{args.phase}-", dir=args.work) as tmp:
            staged = Path(tmp)
            with usage.Scope(whole=True, interval=.05) as meter:
                if args.phase == "freeze":
                    result = freeze(args.data, staged, args.previous_work / "freeze" if args.previous_work else None)
                    check_reference(args.data, result["inputs"], read_manifest(reference / "manifest.json"))
                    result["reference"] = signature(reference / "manifest.json")
                elif args.phase == "price-base":
                    result = price_base(args.data, args.work, reference, args.previous_work)
                elif args.phase == "base":
                    result = base(args.data, args.work, reference, staged, args.workers, args.previous_work)
                else:
                    result = guide(args.data, args.work, staged, args.workers)
            publish(staged, result, meter)
            staged.rename(out)


if __name__ == "__main__":
    main()
