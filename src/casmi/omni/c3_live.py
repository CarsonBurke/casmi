"""Read the deployed C3 K16 prefix through an independent Omni FP16 process."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt

FORMAT = "casmi-c3-live-omni-v1"
WIDTH = 16
ALLOCATOR_GIB = 13.5
IDENTITY = ("qid", "key", "rank")
STORE_FILES = ("adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy")


def checked_nominees(rows: pl.DataFrame, max_width: int = WIDTH) -> pl.DataFrame:
    rows = rows.select(*IDENTITY, "smiles", "formula")
    if (rows.is_empty() or not rows.schema["qid"].is_integer() or not rows.schema["rank"].is_integer()
            or any(rows.null_count().row(0)) or (rows["qid"] < 0).any()
            or not rows["key"].str.contains(r"^[A-Z]{14}$").all()
            or (rows["smiles"] == "").any() or (rows["formula"] == "").any()
            or rows.select("qid", "key").is_duplicated().any()
            or rows.select("qid", "rank").is_duplicated().any()):
        raise ValueError("the C3 K16 roster has invalid or duplicate candidate identities")
    if rows.group_by("qid").agg(first=pl.min("rank"), last=pl.max("rank"), n=pl.len()).filter(
        (pl.col("first") != 1) | (pl.col("last") != pl.col("n")) | (pl.col("n") > max_width)
    ).height:
        raise ValueError(f"each C3 verifier query needs a contiguous prefix of at most {max_width} candidates")
    return rows


def physical_queries(rows: pl.DataFrame, queries: pl.DataFrame, store_size: int) -> pl.DataFrame:
    """Join qids by identity. The scan numbers are ordinals of the passed raw SpectrumStore."""
    scans_dtype = queries.schema["spectra"]
    if (not queries.schema["qid"].is_integer() or not isinstance(scans_dtype, pl.List)
            or not scans_dtype.inner.is_integer()):
        raise ValueError("C3 verifier acquisitions must use integer query and scan ordinals")
    qids = rows.select("qid").unique(maintain_order=True)
    ids = queries.select(pl.col("qid").cast(qids.schema["qid"]), pl.col("spectra").cast(pl.List(pl.Int64)))
    selected = qids.join(ids, on="qid", how="left", validate="1:1", maintain_order="left")
    if any(not scans or len(set(scans)) != len(scans) or any(s is None or not 0 <= s < store_size for s in scans)
           for scans in selected["spectra"].to_list()):
        raise ValueError("a C3 verifier query has missing, duplicate or out-of-store acquisitions")
    return selected


def checked_scores(rows: pl.DataFrame, native: pl.DataFrame) -> pl.DataFrame:
    expected = rows.select("qid", ik14=pl.col("key"))
    if not expected.equals(native.select("qid", "ik14")) or not native["score"].is_finite().fill_null(False).all():
        raise ValueError("Omni must score every C3 K16 drawing in its signed input order")
    return rows.select(*IDENTITY).with_columns(omni_score=native["score"])


def run(nominees: Path, queries: Path, spectra: Path, checkpoint: Path, sha256: str, out: Path, workers: int,
        route: Path | None = None, max_width: int = WIDTH) -> dict:
    import torch

    from casmi.chem import metric_keys
    from casmi.compile_cache import SERVE_WORKERS, pool_size
    from casmi.cuda_graph import use_expandable_segments
    from casmi.omni.serve import OmniServer, readable_queries
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    if workers < 1:
        raise ValueError("the C3 verifier needs at least one worker")
    if out.exists():
        raise FileExistsError(out)
    paths = {"nominees": nominees, "queries": queries, "checkpoint": checkpoint}
    paths.update({f"store/{name}": spectra / name for name in STORE_FILES})
    if route is not None:
        paths["route"] = route
    started = time.monotonic()
    inputs = {name: receipt.file_digest(path) for name, path in paths.items()}
    if inputs["checkpoint"]["sha256"] != sha256:
        raise ValueError("the C3 verifier weights do not match the signed checkpoint")

    rows = checked_nominees(pl.read_parquet(nominees), max_width=max_width)
    sp = SpectrumStore(spectra)
    physical = physical_queries(rows, read_queries(queries), len(sp))
    measured = readable_queries(physical, sp, rows.schema["qid"])
    if (measured["spectra"].list.len() == 0).any():
        raise ValueError("a C3 verifier query has no usable Omni acquisition")
    if route is not None and not measured.equals(physical_queries(rows, read_queries(route), len(sp))):
        raise ValueError("C3 routing and the verifier name different physical acquisitions")
    workers = pool_size(workers, most=SERVE_WORKERS)
    actual_keys = metric_keys(rows["smiles"].to_list(), workers=workers).astype(str)
    if rows["key"].to_list() != actual_keys.tolist():
        raise ValueError("a C3 verifier drawing differs from its signed metric key")

    use_expandable_segments()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, ALLOCATOR_GIB * 2**30 / props.total_memory), device)
    torch.cuda.reset_peak_memory_stats(device)
    table = rows.select("qid", ik14=pl.col("key"), smiles=pl.col("smiles"))
    out.mkdir(parents=True)
    with TemporaryDirectory(dir=out, prefix=".omni-") as scratch:
        # Fit to these novel graphs and physical scans. The incumbent's pack contains different drawings.
        # Keep the verifier's shape family separate from the larger incumbent's process-wide cache.
        server = OmniServer(checkpoint, spectra, amp=torch.float16, shapes=Path(scratch) / "shapes.json",
                            workers=workers, device=device)
        frame = checked_scores(rows, server.score(table, measured, Path(scratch)))
        torch.cuda.synchronize(device)

    config = {
        "format": FORMAT, "width": max_width, "precision": "fp16", "rows": len(rows), "queries": len(measured),
        "acquisitions": int(measured["spectra"].list.len().sum()), "allocator_gib": ALLOCATOR_GIB,
        "gpu": props.name, "capability": [props.major, props.minor],
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        "wall_s": time.monotonic() - started, "read": server.last,
    }
    proof = receipt.receipt(paths, config)
    if proof["inputs"] != inputs:
        raise ValueError("a C3 verifier input changed during scoring")
    score_path = out / "scores.parquet"
    frame.write_parquet(score_path)
    proof["outputs"] = {score_path.name: receipt.file_digest(score_path)}
    receipt.write(out / "scores.json", proof)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nominees", "queries", "spectra", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-width", type=int, default=WIDTH)
    opts = {k: v.resolve() if isinstance(v, Path) else v for k, v in vars(parser.parse_args()).items()}
    print(json.dumps(run(**opts)), flush=True)


if __name__ == "__main__":
    main()
