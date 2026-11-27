"""Price one real K16/K48 C3 workload on the local FP16 SM75 head dispatch."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank.score import checked_packs, read, t4_head_dispatch

DEPTHS = (16, 48)
N_BAGS = 24


def prepare(packed: Path, out: Path) -> None:
    """Choose paired workload quantiles from the immutable blind W1 slate."""
    native = read(packed / "native.json")
    if native["config"]["panel"] != "w1":
        raise ValueError("the latency sample addresses the blind W1 slate")
    paths = {key: packed / key for key in ("bags.parquet", "lists_s3.parquet")}
    for key, path in paths.items():
        if receipt.file_digest(path) != native["outputs"][key]:
            raise ValueError("profile input changed")
    bags = pl.read_parquet(paths["bags.parquet"])
    cands = pl.read_parquet(paths["lists_s3.parquet"])
    ordered = (cands.filter("ok").group_by("bag_id").len()
               .filter(pl.col("len") >= 16).join(bags.select("bag_id", "spectra"), on="bag_id", validate="1:1")
               .filter(pl.col("spectra").list.len() > 0)
               .with_columns(geometry=pl.col("len") * pl.col("spectra").list.len())
               .sort("geometry", "bag_id"))
    if len(ordered) < N_BAGS:
        raise ValueError("insufficient real W1 workloads for profile")
    draws = np.linspace(0, len(ordered) - 1, N_BAGS).round().astype(np.int64)
    selected = ordered[draws].select("bag_id")
    cut_bags = bags.join(selected, on="bag_id", how="semi")
    cut_cands = cands.join(selected, on="bag_id", how="semi")
    out.mkdir(parents=True, exist_ok=False)
    derived = []
    for depth in DEPTHS:
        folder = out / str(depth)
        folder.mkdir()
        cut_bags.write_parquet(folder / "bags.parquet")
        cut_cands.filter(pl.col("rank") <= depth).write_parquet(folder / "lists_s3.parquet")
        derived.extend(folder.glob("*.parquet"))
    note = receipt.receipt(paths | {"w1_native": packed / "native.json"}, {
        "bags": selected["bag_id"].to_list(), "depths": DEPTHS, "geometry": "uniform workload quantiles of valid K × scan count",
    })
    note["outputs"] = {str(p.relative_to(out)): receipt.file_digest(p) for p in derived}
    receipt.write(out / "profile-input.json", note)


def run(pool: Path, packed: Path, admission: Path, checkpoint: Path, stage: Path, out: Path):
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.device import require_fp32_matmul
    from casmi.isoformer.eval import _load_compiled_scoring_bundle, score_bags

    use_expandable_segments()
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("latency read requires a scheduled CUDA lease")
    audit = read(admission)
    if ("w1" not in audit["config"]["qualified"]["e2e"] or
            audit["config"].get("excluded", {}).get("e2e", {}).get("w1") or
            audit["inputs"]["e2e"] != receipt.file_digest(checkpoint) or
            audit["inputs"]["pool"] != receipt.file_digest(pool / "pool.json")):
        raise ValueError("W1 E2E latency sample lacks full exposure admission")
    path = checked_packs(packed, ("w1",), read(pool / "pool.json"), "e2e")["w1"]
    stamp = stage / "profile-input.json"
    profile = read(stamp)
    if profile["inputs"]["w1_native"] != receipt.file_digest(path / "native.json"):
        raise ValueError("latency profile changed the W1 geometry")
    for name, digest in profile["outputs"].items():
        if receipt.file_digest(stage / name) != digest:
            raise ValueError("latency case changed after preregistered sampling")
    t4_head_dispatch()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with usage.Scope() as resource:
        device = torch.device("cuda")
        require_fp32_matmul(device)
        bundle = _load_compiled_scoring_bundle(checkpoint, device)
        timings, outputs = [], {}
        for i, depth in enumerate((16, 48, 16, 48, 48, 16)):
            item = out / f"read-{i}.parquet"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            score_bags(checkpoint, stage / str(depth), {"default": path}, item,
                       cands=depth, ctx_k=min(depth, 32), max_units=1, fp_map={"default": path / "fp"},
                       loaded_models=bundle)
            torch.cuda.synchronize()
            t = time.monotonic() - start
            rows = pl.read_parquet(item, columns=["bag_id", "score"])
            if rows["bag_id"].n_unique() != N_BAGS:
                raise ValueError("latency read lost a predeclared W1 bag")
            props = torch.cuda.get_device_properties(0)
            timings.append({
                "width": depth, "warm": i >= 2, "seconds": t, "bags": N_BAGS, "rows": len(rows),
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            })
            outputs[item.name] = receipt.file_digest(item)
    summary = {
        str(depth): float(np.median([x["seconds"] for x in timings if x["width"] == depth and x["warm"]]))
        for depth in DEPTHS
    }
    result = receipt.receipt({"profile": stamp, "checkpoint": checkpoint, "admission": admission,
                              "count": path / "count.json"}, {
        "hardware": props.name, "device_capability": [props.major, props.minor],
        "head": "FP16 eager axial head, FlexAttention and flash/cuDNN SDPA disabled",
        "wall_s": time.monotonic() - started, "median_warm_batch_seconds": summary,
        "timings": timings, "usage": resource.report(),
    })
    result["outputs"] = outputs
    receipt.write(out / "profile.json", result)
    print(json.dumps(result["config"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("prepare")
    stage.add_argument("--w1-native", type=Path, required=True)
    stage.add_argument("--out", type=Path, required=True)
    score = sub.add_parser("run")
    for name in ("pool", "packed", "admission", "checkpoint", "stage", "out"):
        score.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.w1_native, a.out)
    else:
        run(a.pool, a.packed, a.admission, a.checkpoint, a.stage, a.out)


if __name__ == "__main__":
    main()
