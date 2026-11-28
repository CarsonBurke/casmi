"""Seal complete historical E2E comparator bags with exact clean Writer K16 appends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.census_clean_writer_context import (
    GUARD,
    GUARD_SHA,
    KEY,
    LITERAL,
    _historical_bags,
    _historical_guard,
    _issued,
)
from scripts.specworld.clean_writer_guard_replay import _inputs, _offers
from scripts.specworld.prepare_clean_writer_evidence import FORMAT as TARGET_FORMAT
from scripts.specworld.prepare_clean_writer_evidence import PANELS, ROW
from scripts.specworld.read_union_incumbent import _artifact, _read
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_spectrum_views import open_np500_archive

FORMAT = "casmi-clean-writer-full-e2e-context-v1"
NP_DRAW = "16de9796c19cd27182ff8f49c17facdd115ae4b809139636f2adf85c1520b5d1"


def _merge_contexts(
    old: pl.DataFrame, fresh: pl.DataFrame, literal: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep archived rows byte-addressable and give readable literal appends stable query order."""
    if (old.select(LITERAL).is_duplicated().any() or fresh.select(KEY).is_duplicated().any()
            or fresh.select("qid", "source_rank").is_duplicated().any()
            or literal["smiles"].is_duplicated().any()
            or fresh.join(old.select(KEY), on=KEY, how="semi").height):
        raise ValueError("historical literal and novel metric rosters must be distinct")
    historical = old.select(
        *LITERAL, "metric_key", "formula", "smiles",
        pl.col("rank").cast(pl.UInt32).alias("historical_rank"),
        pl.col("row").cast(pl.Int64).alias("historical_graph_row"),
    ).sort("qid", "historical_rank")
    if (any(historical.null_count().row(0))
            or historical.select("qid", "historical_rank").is_duplicated().any()):
        raise ValueError("historical context lacks a unique order or exact literal drawing")
    joined = fresh.join(literal, on="smiles", how="left", validate="m:1", maintain_order="left")
    joined = joined.sort("qid", "source_rank", "metric_key")
    old_keys = historical.select(LITERAL).with_columns(occupied=pl.lit(True))
    joined = joined.join(old_keys, on=LITERAL, how="left", validate="m:1", maintain_order="left")
    joined = joined.with_columns(unsupported_reason=(
        pl.when(pl.col("ik14").is_null()).then(pl.lit("unreadable_literal_key"))
        .when(pl.col("occupied").fill_null(False)).then(pl.lit("historical_literal_collision"))
        .when(pl.col("source_rank").cum_count().over(LITERAL) > 1).then(pl.lit("append_literal_collision"))
        .otherwise(pl.lit(None, pl.String))
    )).drop("occupied").with_columns(from_clean_writer=pl.lit(True))
    history = historical.with_columns(from_clean_writer=pl.lit(False))
    selected = pl.concat([history, joined.filter(pl.col("unsupported_reason").is_null())], how="diagonal_relaxed")
    selected = selected.with_columns(pl.col("ik14").cum_count().over("qid").cast(pl.UInt32).alias("writer_rank"))
    if selected.select(LITERAL).is_duplicated().any():
        raise ValueError("comparative context must retain one row per literal reader identity")
    return selected.sort("qid", "writer_rank"), joined


def _targets(targets: Path, panel: str, inputs: Inputs):
    root_manifest = _read(inputs, targets / "manifest.json")
    leaf = targets / panel
    spec = _read(inputs, leaf / "manifest.json", root_manifest["panels"][panel]["manifest"])
    expected = PANELS[panel][1:]
    if (spec["format"], spec["panel"], spec["queries"], spec["rows"], spec["pairs"]) != (TARGET_FORMAT, panel, *expected):
        raise ValueError(f"{panel} targets are not the exact clean Writer issue")
    slate = pl.read_parquet(_artifact(inputs, leaf, spec, "slate.parquet"), columns=ROW).sort(KEY)
    queries = pl.read_parquet(_artifact(inputs, leaf, spec, "queries.parquet")).sort("qid")
    return slate, queries, spec


def _source(data: Path, panel: str, queries: pl.DataFrame, inputs: Inputs):
    if panel in ("w1", "h1"):
        archive = PANELS[panel][0]
        source, owners = _issued(data, inputs, archive)
        if not queries.equals(owners.select(queries.columns).sort("qid")):
            raise ValueError(f"{panel} ordered scans changed after the blind issue")
        old, context = _historical_bags(data, inputs, archive, owners)
        return source, old, context

    guard = data / GUARD
    signed = _read(inputs, guard / "guard-replay/swapguard.json", GUARD_SHA)
    perm, proof = open_np500_archive(data / NP500_ARCHIVE)
    arm = "perm" if panel == "np500-perm" else "right"
    roster = perm if arm == "perm" else pl.read_parquet(inputs.bind(
        data / NP500_ARCHIVE / "table/queries.parquet", proof["inputs"]["right"],
    ))
    if not queries.equals(roster.select(queries.columns).cast(queries.schema).sort("qid")):
        raise ValueError(f"{panel} query roster differs from the official raw donor assignment")
    routes, spectra = _inputs(data, guard, inputs)
    source = _offers(data, guard, arm, routes, spectra, queries, inputs)
    witness = pl.read_parquet(_artifact(inputs, guard / "guard-replay", signed, f"{arm}-scores.parquet"))
    old, context = _historical_guard(data, inputs, panel, queries, witness)
    draw = inputs.bind(data / NP500_ARCHIVE / "rows.parquet", NP_DRAW)
    coordinates = (*LITERAL, "formula")
    literal = pl.read_parquet(draw, columns=[*coordinates, "smiles", "isomer_row"]).cast({"qid": old.schema["qid"]})
    old = old.join(literal, on=coordinates, how="left", validate="1:1", maintain_order="left")
    if old["smiles"].null_count() or old["isomer_row"].null_count():
        raise ValueError(f"{panel} historical graph row has no exact literal witness")
    return source, old, context


def seal(data: Path, targets: Path, panel: str, out: Path) -> dict:
    from casmi.roster.build import _ik14

    data, targets, out = map(check_unsealed, (data, targets, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        target, queries, spec = _targets(targets, panel, inputs)
        source, old, context = _source(data, panel, queries, inputs)
        fresh = target.join(source.select(*ROW, "source_rank"), on=ROW, how="left", validate="1:1")
        if fresh["source_rank"].null_count():
            raise ValueError(f"{panel} an append does not match its exact issued drawing and formula")
        unique_smiles = fresh["smiles"].unique(maintain_order=True)
        literal = pl.DataFrame({"smiles": unique_smiles, "ik14": pl.Series(_ik14(unique_smiles.to_list()), dtype=pl.String)})
        selected, ledger = _merge_contexts(old, fresh, literal)
        # Current frozen original contexts have no duplicated metric key. Never collapse an old
        # literal drawing if a future archived context does; the native wrapper must reject such a pack.
        support = not selected.select(KEY).is_duplicated().any()
        parts = {
            "pool.parquet": selected.with_columns(panel=pl.lit(panel), key=pl.col("metric_key")),
            "queries.parquet": queries.with_columns(panel=pl.lit(panel)),
            "append-ledger.parquet": ledger,
        }
        for name, frame in parts.items():
            frame.write_parquet(stage / name)
        stats = {
            "original_rows": old.height, "clean_issued": target.height,
            "clean_reader_rows": selected.filter("from_clean_writer").height,
            "clean_unsupported": ledger.filter(pl.col("unsupported_reason").is_not_null()).height,
            "total_queries": queries.height, "total_comparative_rows": selected.height,
        }
        report = {
            "format": FORMAT, "panel": panel, "target": receipt.file_digest(targets / panel / "manifest.json"),
            "scope": scope.report(), "inputs": inputs.digests, "historical_context": context,
            "raw_store": spec["store"], "counts": stats,
            "source": receipt.file_digest(Path(__file__)),
            "config": {"format": "frozen-c3-proposals-v1", "native_width": selected["writer_rank"].max(),
                       "native_wrapper_safe": support},
            "outputs": {name: receipt.file_digest(stage / name) for name in parts},
        }
        receipt.write(stage / "pool.json", report)
    return report


def pack(pool: Path, out: Path, workers: int = 4) -> dict:
    from casmi.isoformer.fp_sidecar import build_fp_sidecar
    from scripts.c3_rerank.native import pack as stage_native
    from scripts.editsearch.c3_feedback_verify import snapshot

    pool, out = map(check_unsealed, (pool, out))
    stamp = json.loads((pool / "pool.json").read_text())
    if (stamp["format"] != FORMAT or not stamp["config"]["native_wrapper_safe"]):
        raise ValueError("the comparative E2E native wrapper cannot remove duplicate original metric drawings")
    if stamp["panel"].startswith("np500") and not stamp["historical_context"]["replay"]["library_ablated"]:
        raise ValueError("historical NP500 comparative guard must retain its no-RAG input law")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as staged:
        native = Path(staged) / "native"
        config = stage_native(
            pool, stamp["panel"], check_unsealed(Path(stamp["raw_store"])), native, fp=False, workers=workers,
        )
        table = pl.read_parquet(native / "table.parquet")
        source = pl.read_parquet(pool / "pool.parquet", columns=[*LITERAL, "smiles", "from_clean_writer"])
        joined = table.join(source, on=LITERAL, how="left", validate="1:1", maintain_order="left")
        if joined["smiles"].null_count() or table.height != source.height:
            raise ValueError("packed comparative rows lost a literal drawing")
        if joined.filter(~pl.col("from_clean_writer") & ~pl.col("ok")).height:
            raise ValueError("packing withdrew a previously scored historical comparator")
        header = native / "packed/packed.json"
        build = native / "build.json"
        row_id = receipt.file_digest(native / "table.parquet")["sha256"]
        receipt.write(header, json.loads(header.read_text()) | {"rows_id": row_id})
        receipt.write(build, json.loads(build.read_text()) | {"rows_id": row_id})
        readable = joined.filter("ok")
        drawings = joined.select("row", "smiles").unique().sort("row")
        if drawings["row"].is_duplicated().any():
            raise ValueError("an E2E packed row names different literal drawings")
        scorable = readable.select("row", "smiles").unique().sort("row")
        fp = build_fp_sidecar(native / "fp", config["packed_rows"], scorable["row"].to_numpy(),
                              scorable["smiles"].to_list(), compute_missing=True, workers=workers,
                              packed_header=header)
        if fp["n_missing"]:
            raise ValueError("a readable counted row lacks its packed-graph-bound fingerprint")
        for name, frame in (
            ("drawings.parquet", drawings), ("slate.parquet", readable.select(LITERAL)),
            ("pack-unsupported.parquet", table.filter(~pl.col("ok")).select(*LITERAL, "key", "formula")),
        ):
            frame.write_parquet(native / name)
        proof = json.loads((native / "native.json").read_text())
        config = proof["config"] | {"fp": True, "packed": snapshot(native / "packed"),
                                    "pool_binding": receipt.file_digest(pool / "pool.json"),
                                    "library_ablated": stamp["historical_context"]["replay"]["library_ablated"]}
        proof["config"] = config
        proof["outputs"].update({name: receipt.file_digest(native / name) for name in (
            "drawings.parquet", "slate.parquet", "pack-unsupported.parquet", "fp/manifest.json", "build.json",
        )})
        receipt.write(native / "native.json", proof)
        native.rename(out)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="phase")
    build = subs.add_parser("seal")
    build.add_argument("--data", type=Path, default=Path("data"))
    build.add_argument("--targets", type=Path, required=True)
    build.add_argument("--panel", choices=PANELS, required=True)
    build.add_argument("--out", type=Path, required=True)
    native = subs.add_parser("pack")
    native.add_argument("--pool", type=Path, required=True)
    native.add_argument("--out", type=Path, required=True)
    native.add_argument("--workers", type=int, default=4)
    args = vars(parser.parse_args())
    phase = args.pop("phase")
    result = seal(**args)["counts"] if phase == "seal" else pack(**args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
