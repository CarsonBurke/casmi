"""Compare staged IsoFormer with native FP16 on the same counted whole-query slate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.isoformer import eval as native
from casmi.isoformer import model, serve
from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.isoformer.kaggle_serve import configure_fp16
from casmi.receipt import file_digest

KEYS = ("qid", "ik14")


def compare(actual: pl.DataFrame, reference: pl.DataFrame) -> dict:
    routing = tuple(name for name in serve.ABSENT_NAMES if name in actual.columns)
    other_routing = tuple(name for name in serve.ABSENT_NAMES if name in reference.columns)
    if not routing and other_routing == serve.ABSENT_NAMES:
        # The native Stage 2 scorer writes NaN placeholders for its absent heads.
        if reference.select(pl.all_horizontal(pl.col(*other_routing).is_nan()).all()).item():
            other_routing = ()
    if routing != other_routing or (routing and routing != serve.ABSENT_NAMES):
        raise ValueError("Stage 3 qualification requires both routing channels")
    names = serve.SCORE_NAMES + routing
    aligned = actual.select(*KEYS, *names).join(reference.select(*KEYS, *names), on=KEYS, how="left",
                                                validate="1:1", maintain_order="left", suffix="_native")
    if aligned.height != reference.height or aligned.height == 0:
        raise ValueError("the two score files must cover exactly the same keys")
    a = np.ascontiguousarray(aligned.select(names).to_numpy(), dtype=np.float32)
    b = np.ascontiguousarray(aligned.select(f"{c}_native" for c in names).to_numpy(), dtype=np.float32)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("both outputs must have finite scores on every candidate")
    actual_rank = aligned.sort(["qid", "score", "ik14"], descending=[False, True, False]).select(KEYS)
    native_rank = aligned.sort(["qid", "score_native", "ik14"], descending=[False, True, False]).select(KEYS)
    different = actual_rank.with_columns(expected=native_rank["ik14"]).filter(pl.col("ik14") != pl.col("expected"))
    return {"bit_mismatches": dict(zip(names, (a.view(np.uint32) != b.view(np.uint32)).sum(0).tolist(), strict=True)),
            "max_abs": dict(zip(names, np.max(np.abs(a - b), axis=0).tolist(), strict=True)),
            "rank_mismatch_queries": different["qid"].n_unique()}


def qualify(release: Path, inputs: Path, table: Path, out: Path, queries: int, allocator_gib: float,
            library_sidecar: Path | None = None, library_sha256: str | None = None,
            library_query_key: str = "qid") -> dict:
    if out.resolve() == inputs.resolve():
        raise ValueError("the qualification output must be separate from its input bags")
    manifest = release / "omni.json"
    header = json.loads(manifest.read_text())
    binding = header["isoformer"]
    if ((library_sidecar is None) != (library_sha256 is None)
            or (binding.get("requires_library") and library_sidecar is None)):
        raise ValueError("this FP16 comparison requires a signed library sidecar and manifest SHA-256")
    witnesses = {"release": file_digest(manifest)}
    if library_sidecar is not None:
        witnesses["library"] = file_digest(library_sidecar / "manifest.json")
        if witnesses["library"]["sha256"] != library_sha256:
            raise ValueError("the library sidecar SHA-256 differs from the qualification binding")
    ckpt, backbone = release / binding["checkpoint"], release / binding.get("backbone", header["ckpt"])
    if (checkpoint_digest(ckpt)["sha256"] != binding["checkpoint_sha256"]
            or file_digest(backbone)["sha256"] != binding["backbone_sha256"]):
        raise ValueError("the profile must use the exact staged weights")
    out.mkdir(parents=True, exist_ok=True)
    lists = pl.read_parquet(inputs / "lists_s3.parquet").filter("ok")
    # Give wider bags priority and break ties by query and bag ID.
    cohorts = lists.group_by("qid", "bag_id").len().sort(["len", "qid", "bag_id"], descending=[True, False, False])
    if library_query_key == "qid":
        cohorts = cohorts.unique("qid", maintain_order=True)
    chosen = cohorts.head(queries)["bag_id"]
    lists = lists.filter(pl.col("bag_id").is_in(chosen.implode())).sort(library_query_key, "rank", "ik14")
    bags = pl.read_parquet(inputs / "bags.parquet").filter(pl.col("bag_id").is_in(chosen.implode()))
    slate = out / "slate.parquet"
    lists.write_parquet(out / "lists_s3.parquet")
    bags.write_parquet(out / "bags.parquet")
    lists.select(pl.col(library_query_key).alias("qid"), "ik14").write_parquet(slate)
    configure_fp16()
    torch.cuda.set_per_process_memory_fraction(allocator_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    model._can_flex = lambda _: False  # exercise the T4 dispatch even when profiling on SM120
    native.device_amp_dtype = lambda _: torch.float16
    model.IsoFormer.compile_hot_blocks = lambda _: None  # T4 serves eagerly

    joint, expected = out / "shared.parquet", out / "native.parquet"
    shared_library = (dict(library_sidecar=library_sidecar, library_inputs=inputs, library_sha=library_sha256,
                           library_query_key=library_query_key, library_bag_ids=chosen.to_list())
                      if library_sidecar is not None else {})
    profile = serve.score_packed(ckpt, table, joint, slate=slate, backbone=backbone,
                                 backbone_sha=binding["backbone_sha256"], max_units=1, compile_iso=False,
                                 **shared_library)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    hits = int(json.loads((table / "count.json").read_text())["widest"])
    native_library = (dict(library_map={"default": library_sidecar}, bag_ids=chosen.to_list())
                      if library_sidecar is not None else {})
    native.score_bags(ckpt, inputs if native_library else out, {"default": table}, expected,
                      cands=profile["max_candidates"], max_units=1, hits=hits, backbone_ckpt=backbone,
                      backbone_sha256=binding["backbone_sha256"], **native_library)
    native_scores = pl.read_parquet(expected)
    if native_library:
        native_scores = native_scores.join(lists.select("bag_id", "ik14"), on=["bag_id", "ik14"], how="semi")
    if library_query_key == "bag_id":
        native_scores = native_scores.with_columns(qid=pl.col("bag_id"))
    return {"shared": profile, "native_s": time.monotonic() - started,
            "native_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "inputs": dict(witnesses, lists=file_digest(out / "lists_s3.parquet"),
                           bags=file_digest(out / "bags.parquet")),
            "outputs": {"shared": file_digest(joint), "native": file_digest(expected)},
            **compare(pl.read_parquet(joint), native_scores)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("release", "inputs", "table", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--allocator-gib", type=float, default=13.5)
    parser.add_argument("--library-sidecar", type=Path)
    parser.add_argument("--library-sha256")
    parser.add_argument("--library-query-key", choices=("qid", "bag_id"), default="qid")
    options = parser.parse_args()
    result = qualify(**vars(options))
    data = json.dumps(result, indent=2) + "\n"
    (options.out / "parity.json").write_text(data)
    print(data, flush=True)
    if any(result["bit_mismatches"].values()) or result["rank_mismatch_queries"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
