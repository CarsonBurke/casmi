"""Prepare a fixed generated-only slate for the native Omni and IsoFormer readers."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory

FORMAT = "c3-rerank-native-v1"
PANELS = ("np500", "clean_z", "w1")
WIDTH = 48
DRAW = ("qid", "ik14")
ROWS = (*DRAW, "key", "smiles", "formula", "writer_rank")


def panel_inputs(pool: pl.DataFrame, queries: pl.DataFrame, panel: str, width: int = WIDTH) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select one panel without importing any truth labels into the scorer."""
    rows = pool.filter(panel=panel).select(*ROWS).sort("qid", "writer_rank")
    q = queries.filter(panel=panel).select("qid", "spectra").sort("qid")
    if rows.is_empty() or q.is_empty():
        raise ValueError(f"{panel} has no generated pool or acquisition roster")
    if (any(rows.null_count().row(0)) or q["qid"].null_count() or q["spectra"].null_count()
            or q["qid"].is_duplicated().any() or rows.select(*DRAW).is_duplicated().any()
            or rows.select("qid", "key").is_duplicated().any()
            or rows.select("qid", "writer_rank").is_duplicated().any()
            or not rows["key"].str.contains(r"^[A-Z]{14}$").all()
            or not rows["writer_rank"].is_between(1, width).all()):
        raise ValueError(f"{panel} repeats a query, drawing, metric key or rank, or has an invalid identity")
    if rows.join(q.select("qid"), on="qid", how="anti").height:
        raise ValueError(f"{panel} c3 drawing has no acquisition roster")
    return rows, q


def native_queries(q: pl.DataFrame, spectra, high_res_only: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Preserve physical store IDs and record every unsupported acquisition explicitly."""
    from casmi.omni.evaluate import readable_spectra

    source = q["spectra"].to_list()
    n_spectra = len(spectra)
    if any(any(s is None or not 0 <= s < n_spectra for s in scans) or len(set(scans)) != len(scans)
           for scans in source):
        raise ValueError("acquisition roster has a missing, repeated or out-of-store physical row")
    usable = readable_spectra(spectra, high_res_only)
    kept = [[s for s in scans if usable[s]] for scans in source]
    failed = [[s for s in scans if not usable[s]] for scans in source]
    coverage = q.rename({"spectra": "source_spectra"}).with_columns(
        pl.Series("unsupported_spectra", failed, dtype=pl.List(pl.Int64)),
    )
    return q.with_columns(pl.Series("spectra", kept, dtype=pl.List(pl.Int64))), coverage


def physical_pairs(table: pl.DataFrame, q: pl.DataFrame) -> np.ndarray:
    """Dense graph rows against every admitted acquisition, unique in native key order."""
    from casmi.e2s.ktrain import keys_of

    terms = (table.filter("ok").select("qid", "row").join(q, on="qid", validate="m:1")
             .explode("spectra", empty_as_null=False))
    return np.unique(keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()))


def pack(pool: Path, panel: str, spectrum_store: Path, out: Path, *, fp: bool = False,
         stage_count: bool = True, workers: int = 4) -> dict:
    from casmi.e2s.kpack import PackedStore, pack_store, rows_id
    from casmi.e2s.ktrain import KConfig
    from casmi.omni.evaluate import prepare
    from casmi.omni.serve import FWD_V2_PACKING
    from casmi.omni.startup import file_identity
    from casmi.spectra import SpectrumStore
    from scripts.editsearch.c3_feedback_verify import snapshot
    from scripts.omni_np.edges import stage_missing

    manifests = {"pool": pool / "pool.parquet", "queries": pool / "queries.parquet",
                 "pool_manifest": pool / "pool.json"}
    paths = manifests | {"spectrum_meta": spectrum_store / "meta.parquet",
                         "adducts": spectrum_store / "adducts.txt"}
    source_id = {k: file_identity(p) for k, p in manifests.items()}
    signed = json.loads(manifests["pool_manifest"].read_text())
    if signed["config"]["format"] != "frozen-c3-proposals-v1":
        raise ValueError("the native reader requires the signed generated proposal roster")
    for name in ("pool", "queries"):
        path = manifests[name]
        if signed["outputs"][path.name] != receipt.file_digest(path):
            raise ValueError(f"frozen proposal roster changed: {path.name}")
    width = signed["config"].get("native_width", WIDTH)
    if type(width) is not int or width < 1:
        raise ValueError("invalid frozen native width")
    rows, raw_q = panel_inputs(*(pl.read_parquet(manifests[k]) for k in ("pool", "queries")), panel, width)
    if workers < 1:
        raise ValueError("native packing needs at least one worker")
    workers = min(grant(), workers)
    cfg = SimpleNamespace(**FWD_V2_PACKING)

    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        source_spectra = snapshot(spectrum_store)
        spectra = SpectrumStore(spectrum_store)
        q, coverage = native_queries(raw_q, spectra, cfg.high_res_only)
        prepared = prepare(rows, q, spectra, cfg, workers)
        pack_store([(prepared.mols, int(i)) for i in prepared.rows], dest / "packed", chunk=1024, threads=workers)
        prepared.spectra.save(dest / "spectra")
        np.save(dest / "raw_peaks.npy", np.diff(spectra.peak_off), allow_pickle=False)
        table = prepared.t
        table.write_parquet(dest / "table.parquet")
        q.write_parquet(dest / "queries.parquet")
        q.with_columns(bag_id=pl.col("qid").cast(pl.Int64)).write_parquet(dest / "bags.parquet")
        table.with_columns(
            bag_id=pl.col("qid").cast(pl.Int64),
            rank=pl.col("writer_rank"),
        ).select("bag_id", *DRAW, "formula", "key", "rank", "row", "ok").write_parquet(dest / "lists_s3.parquet")
        coverage.join(q, on="qid", validate="1:1").write_parquet(dest / "acquisitions.parquet")
        receipt.write(dest / "build.json", prepared.summary | {
            "rows_id": rows_id(dest / "packed"), "store": str(spectrum_store.resolve()),
            "inputs": {k: receipt.file_digest(p) for k, p in paths.items()},
        })

        keys = physical_pairs(table, q)
        if not len(keys):
            raise ValueError(f"{panel} has no readable physical candidate/acquisition pairs")
        np.save(dest / "pair_keys.npy", keys, allow_pickle=False)
        plan = stage_missing(dest, keys, PackedStore(dest / "packed"), prepared.spectra,
                             KConfig(count_pairs=1_500_000)) if stage_count else None
        if fp:
            from casmi.isoformer.fp_sidecar import build_fp_sidecar

            indexed = table.select(*DRAW, "row", "ok").filter("ok").join(
                rows.select(*DRAW, "smiles"), on=DRAW, validate="1:1",
            )
            sidecar = build_fp_sidecar(dest / "fp", len(prepared.rows), indexed["row"].to_numpy(),
                                       indexed["smiles"].to_list(), workers=workers, compute_missing=True)
            if sidecar["n_missing"]:
                raise ValueError(f"{panel} CountFP sidecar does not cover the scorable drawings")
        if source_spectra != snapshot(spectrum_store) or any(file_identity(p) != source_id[k] for k, p in manifests.items()):
            raise ValueError("a physical acquisition or input slate changed during the native build")

        small = ("table.parquet", "queries.parquet", "bags.parquet", "lists_s3.parquet", "acquisitions.parquet",
                 "build.json", "pair_keys.npy", "raw_peaks.npy")
        buffers = ("count-ends.npy", "count-batches.npy") if stage_count else ()
        configs = {
            "format": FORMAT, "panel": panel, "adducts": list(spectra.adducts.names),
            "source_spectra": source_spectra, "packed": snapshot(dest / "packed"),
            "packed_spectra": snapshot(dest / "spectra"), "count": plan, "pairs": len(keys), "fp": fp,
            "unsupported_scans": int(coverage["unsupported_spectra"].list.len().sum()),
            "packed_rows": len(prepared.rows), "wall_s": time.monotonic() - started,
        } | prepared.summary
        seal = receipt.receipt(paths, configs)
        seal["outputs"] = {n: receipt.file_digest(dest / n) for n in small}
        seal["file_identity"] = {n: file_identity(dest / n) for n in buffers}
        if fp:
            seal["outputs"]["fp/manifest.json"] = receipt.file_digest(dest / "fp/manifest.json")
        receipt.write(dest / "native.json", seal | {"usage": scope.report()})
    return configs


def count(out: Path, omni: Path) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import CountShape, RaggedShape
    from casmi.e2s.ktrain import count_pass
    from casmi.omni.evaluate import COUNT_HITS, count_basis
    from casmi.omni.train import isotope_counter
    from scripts.editsearch.c3_feedback_verify import snapshot
    from scripts.iso_unified.geometry import verify_vectors
    from scripts.omni_np.edges import CountInputs

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("native isotope counting requires a scheduled CUDA lease")
    stamp = out / "native.json"
    meta = json.loads(stamp.read_text())
    cfg = meta["config"]
    if (cfg["format"] != FORMAT or cfg["count"] is None or cfg["packed"] != snapshot(out / "packed")
            or cfg["packed_spectra"] != snapshot(out / "spectra")):
        raise ValueError("native geometry changed or lacks a staged isotope count")
    for name, digest in meta["outputs"].items():
        if receipt.file_digest(out / name) != digest:
            raise ValueError(f"native input changed after staging: {name}")
    saved = torch.load(omni, map_location="cpu", mmap=True, weights_only=True)
    adducts = tuple(saved["omni"]["adducts"])
    if list(adducts) != cfg["adducts"]:
        raise ValueError("native geometry and Omni checkpoint have different physical adduct orders")
    basis = count_basis(out, adducts)
    edge_path, result_path = out / "edges.npz", out / "count.json"
    checkpoint, geometry = receipt.file_digest(omni), receipt.file_digest(stamp)
    if result_path.exists():
        done = json.loads(result_path.read_text())
        if (done["basis"] != basis or done["geometry"] != geometry or done["checkpoint"] != checkpoint
                or done["output"] != receipt.file_digest(edge_path)):
            raise ValueError("existing count does not bind this exact prepared slate")
        return done

    keys = np.load(out / "pair_keys.npy", allow_pickle=False)
    use_expandable_segments()
    use_blocking_sync()
    shape = CountShape(RaggedShape(**cfg["count"]["shape"]))
    loader = CountInputs(out, meta, workers=1)
    if (len(keys) != cfg["pairs"] or len(keys) != int(loader.ends[-1])
            or np.any(np.diff(np.r_[0, loader.ends]) <= 0)
            or loader.buffers.shape != (len(loader.ends), shape.layout()[1])):
        raise ValueError("staged count batches address another set of physical pairs")

    isotope = isotope_counter(torch.device("cuda"), adducts)
    with usage.Scope() as scope:
        edges, widest = count_pass(shape, loader, len(keys), print, cfg["panel"], lambda _: isotope)
    verify_vectors(keys, edges)
    if not 0 <= widest <= COUNT_HITS:
        raise ValueError(f"native geometry needs a wider than {COUNT_HITS} window: {widest}")
    with TemporaryDirectory(dir=out, prefix=".edge-") as stage:
        path = Path(stage) / "edges.npz"
        np.savez(path, keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(COUNT_HITS))
        done = {"instances": len(keys), "widest": widest, "basis": basis, "checkpoint": checkpoint,
                "geometry": geometry, "output": receipt.file_digest(path), "usage": scope.report()}
        path.replace(edge_path)
        receipt.write(result_path, done)
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    phases = p.add_subparsers(dest="phase", required=True)
    prep = phases.add_parser("pack")
    prep.add_argument("--pool", type=Path, required=True)
    prep.add_argument("--panel", choices=PANELS, required=True)
    prep.add_argument("--spectrum-store", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--fp", action="store_true")
    prep.add_argument("--stage-count", action=argparse.BooleanOptionalAction, default=True)
    prep.add_argument("--workers", type=int, default=4)
    counter = phases.add_parser("count")
    counter.add_argument("--out", type=Path, required=True)
    counter.add_argument("--omni", type=Path, required=True)
    args = p.parse_args()
    if args.phase == "pack":
        result = pack(args.pool, args.panel, args.spectrum_store, args.out, fp=args.fp,
                      stage_count=args.stage_count, workers=args.workers)
    else:
        result = count(args.out, args.omni)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
