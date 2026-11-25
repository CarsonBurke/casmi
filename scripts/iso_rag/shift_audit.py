"""Measure direct and shifted coverage in signed native library evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs

from casmi import receipt, usage
from casmi.isoformer.library import PEAK_FIELDS
from scripts.iso_rag.c1_census import checked, output, read

MIN_PEAKS = 6


def summarize_bags(ids, keys, peak, valid, direct):
    columns = {name: PEAK_FIELDS.index(name) for name in
               ("query_sqrt_i", "direct_sqrt_i", "shifted_sqrt_i", "neutral_loss_sqrt_i")}
    if peak.shape != (*valid.shape, len(PEAK_FIELDS)) or valid.shape != direct.shape or len(keys) != len(peak):
        raise ValueError("signed sparse peak arrays have inconsistent shapes")
    channels = {
        name: peak[..., columns[name]].astype(np.float32)
        for name in ("direct_sqrt_i", "shifted_sqrt_i", "neutral_loss_sqrt_i")
    }
    invariant = (channels["direct_sqrt_i"] > 0) & valid
    if not np.array_equal(invariant, direct):
        raise ValueError("direct channel disagrees with its measured mask")
    carrier = (channels["shifted_sqrt_i"] > 0) & valid
    loss = (channels["neutral_loss_sqrt_i"] > 0) & valid
    shifted = carrier | loss
    shifted_only = shifted & ~invariant
    invariant_only = invariant & ~shifted
    if not np.array_equal(invariant | shifted, valid):
        raise ValueError("a measured peak has no active alignment channel")
    starts = np.flatnonzero(np.r_[True, np.any(keys[1:, :2] != keys[:-1, :2], axis=1)]) if len(keys) else []
    mixed = (np.logical_or.reduceat(invariant_only, starts, axis=0)
             & np.logical_or.reduceat(shifted_only, starts, axis=0))
    mixed_six = mixed & (np.add.reduceat(valid.astype(np.int32), starts, axis=0) >= MIN_PEAKS)
    best_weight = np.maximum.reduce(list(channels.values()))
    product = peak[..., columns["query_sqrt_i"]].astype(np.float32) * best_weight
    peaks = pl.DataFrame({
        "bag_id": keys[:, 0],
        "direct": invariant.any(axis=1),
        "shift_only": shifted_only.any(axis=1),
        "ambiguous_direct_shift": (invariant & shifted).any(axis=1),
        "carrier_only": (carrier & ~invariant & ~loss).any(axis=1),
        "loss_only": (loss & ~invariant & ~carrier).any(axis=1),
        "shift_only_weight": (product * shifted_only).sum(axis=1, dtype=np.float64),
        "weight": product.sum(axis=1, dtype=np.float64),
    }).group_by("bag_id").agg(pl.exclude("bag_id").sum())
    scans = pl.DataFrame({
        "bag_id": keys[starts, 0],
        "mixed": mixed.any(axis=1),
        "mixed_six": mixed_six.any(axis=1),
    }).group_by("bag_id").agg(pl.exclude("bag_id").any())
    return (pl.DataFrame({"bag_id": ids}).join(peaks, on="bag_id", how="left", validate="1:1")
            .join(scans, on="bag_id", how="left", validate="1:1")
            .with_columns(cs.numeric().fill_null(0), cs.boolean().fill_null(False)))


def project(path: Path) -> pl.DataFrame:
    manifest = read(path / "manifest.json")
    if manifest["format"] != "iso-rag-sidecar-v1":
        raise ValueError("shift audit requires the seven measured peak fields")
    arrays = [np.load(output(path, manifest, f"{name}.npy"), mmap_mode="r", allow_pickle=False)
              for name in ("bag_ids", "peak_keys", "peak", "peak_valid", "direct")]
    return summarize_bags(*arrays)


def by_stratum(frame: pl.DataFrame) -> list[dict]:
    return (frame.group_by("panel", "stratum").agg(
        n=pl.len(),
        with_direct=(pl.col("direct").fill_null(0) > 0).sum(),
        with_shift_only=(pl.col("shift_only").fill_null(0) > 0).sum(),
        with_both_interpretations=(pl.col("ambiguous_direct_shift").fill_null(0) > 0).sum(),
        with_carrier_only=(pl.col("carrier_only").fill_null(0) > 0).sum(),
        with_loss_only=(pl.col("loss_only").fill_null(0) > 0).sum(),
        mixed=pl.col("mixed").fill_null(False).sum(),
        mixed_six=pl.col("mixed_six").fill_null(False).sum(),
        shifted_weight_share=(pl.when(pl.col("weight").sum() > 0)
                              .then(pl.col("shift_only_weight").sum() / pl.col("weight").sum())),
    ).sort("panel", "stratum").to_dicts())


def archived_bags(data: Path, root: Path, lane: str) -> Path:
    evidence = data / "tmp/iso_unified_20261124/scorer-input-v2" / lane / "evidence.json"
    input_manifest = read(root / f"eval-{lane}-input" / "input.json")
    sidecar = read(root / f"eval-{lane}-sidecar" / "manifest.json")
    if sidecar["inputs"]["bags.parquet"] != input_manifest["tables"]["bags"]["digest"]:
        raise ValueError("sidecar addresses another frozen bag ledger")
    slate = data / "tmp/iso_unified_20261124/eval" / lane / "eval.json"
    signed = read(checked(evidence, input_manifest["native_evidence"]))
    return output(slate.parent, read(checked(slate, signed["slate"])), "bags.parquet")


def audit(data: Path, root: Path) -> dict:
    parts, sources = [], {}
    for lane in ("w1", "h1-k128", "np500-k128"):
        labels = archived_bags(data, root, lane)
        view = pl.read_parquet(labels).filter(variant="primary")
        if lane == "w1":
            view = (view.filter(pl.col("cls").is_in(["C2", "C3"]))
                    .with_columns(stratum=pl.concat_str("pool", "cls", separator="/")))
        elif lane == "h1-k128":
            view = view.with_columns(stratum=pl.when(pl.col("mass") >= 550).then(pl.lit(">=550 Da"))
                                     .otherwise(pl.lit("<550 Da")))
        else:
            view = view.with_columns(stratum=pl.lit("all"))
        side = root / f"eval-{lane}-sidecar"
        parts.append(view.select(pl.col("bag_id").cast(pl.Int64), "stratum").join(
            project(side), on="bag_id", how="left", validate="1:1",
        ).with_columns(panel=pl.lit(lane)))
        sources[lane] = {"bags": receipt.file_digest(labels), "sidecar": receipt.file_digest(side / "manifest.json")}
    clean = root / "clean-z-stage"
    meta = read(clean / "clean-z.json")
    coverage = output(clean, meta, "coverage.parquet")
    clean_parts = []
    sources["clean-z"] = {"coverage": receipt.file_digest(coverage), "sidecars": {}}
    for shard, signature in sorted(meta["outputs"]["shards"].items()):
        side = root / "clean-z-sidecars" / shard
        stage = clean / shard
        input_manifest = read(checked(stage / "input.json", signature))
        if read(side / "manifest.json")["inputs"]["bags.parquet"] != input_manifest["tables"]["bags"]["digest"]:
            raise ValueError("clean-z sidecar addresses another frozen bag ledger")
        clean_parts.append(project(side))
        sources["clean-z"]["sidecars"][shard] = receipt.file_digest(side / "manifest.json")
    view = pl.read_parquet(coverage).select(bag_id="qid", stratum="pool")
    parts.append(view.join(pl.concat(clean_parts), on="bag_id", how="left", validate="1:1")
                 .with_columns(panel=pl.lit("clean-z")))
    return {"format": "iso-rag-shift-audit-v1", "counts": by_stratum(pl.concat(parts)), "inputs": sources,
            "source": receipt.source_digests()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sidecars", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = audit(args.data, args.sidecars)
    result["usage"] = scope.report()
    receipt.write(args.out, result)


if __name__ == "__main__":
    main()
