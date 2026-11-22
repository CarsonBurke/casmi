"""Replay both c2 peak grafts through Astra's signed .510 slot issuer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest
from scripts.c2rank.discriminative_read import LISTS, MANIFEST, PLACEMENT, SLOT_KEYS
from scripts.c2rank.discriminative_report import metrics
from scripts.physics.c2_peak_inventory import OFFSETS

FULL = "c2-peak-full"
RELEASE = "c2-peak-release"
ARMS = (FULL, RELEASE)
QUERY = LISTS / "queries.parquet"
EXTENT_COLUMNS = ["qid", "full_peaks", "released_peaks"]
BASELINE = ["qid", "key", "formula", "cls", "pool", "judge_weight", "old_rank", "baseline"]


def stored_extents(queries: pl.DataFrame, offsets: np.ndarray) -> pl.DataFrame:
    """The exact ordered first-nine views, with the released two-stage cap."""
    full, released = [], []
    for rows in queries["q_spectra"]:
        ids = np.asarray(rows, dtype=np.int64)
        if len(ids) > 9 or (ids < 0).any() or (ids >= len(offsets) - 1).any():
            raise ValueError("Query lacks a valid native scan binding")
        extents = offsets[ids + 1] - offsets[ids]
        full.append(int(extents.sum()))
        quota = min(64, 118 // len(ids)) if len(ids) else 0
        released.append(int(np.minimum(extents, quota).sum()))
    return queries.select("qid").with_columns(full_peaks=pl.Series(full), released_peaks=pl.Series(released))


def stratum(extents: pl.DataFrame) -> pl.DataFrame:
    if any(extents[name].null_count() for name in EXTENT_COLUMNS) or extents["qid"].is_duplicated().any():
        raise ValueError("Peak extents must uniquely cover native query IDs")
    if extents.select(((pl.col("released_peaks") < 0) | (pl.col("full_peaks") < pl.col("released_peaks")))
                      .any()).item():
        raise ValueError("Full-peak extent cannot be smaller than released extent")
    return extents.with_columns(
        peak_loss=pl.when(2 * pl.col("released_peaks") < pl.col("full_peaks"))
        .then(pl.lit(">50%"))
        .otherwise(pl.lit("≤50%"))
    )


def read_exports(root: Path):
    native = json.loads(MANIFEST.read_text())
    slot_path = PLACEMENT / "slot_inputs.parquet"
    expected = json.loads((PLACEMENT / "binding.json").read_text())
    if file_digest(slot_path)["sha256"] != expected["slot_inputs_sha256"]:
        raise ValueError("Astra signed slot bytes have changed")
    candidates = (pl.scan_parquet(slot_path)
                  .filter(pl.col("eligible") & pl.col("compatible")).select(*SLOT_KEYS).sort(SLOT_KEYS).collect())
    if len(candidates) != native["exact_slot_replay"] or candidates.is_duplicated().any():
        raise ValueError("Astra compatible slot roster differs from the signed reader")

    frames, receipts, bindings = [], {}, {}
    for arm in ARMS:
        path = root / f"{arm}_slots.parquet"
        read_path = root / f"{arm}_read.json"
        receipt = json.loads(read_path.read_text())
        digest = file_digest(path)
        if receipt.get("arm") != arm or receipt["files"].get(path.name) != digest:
            raise ValueError(f"Unsigned or stale slot export for {arm}")
        frame = pl.read_parquet(path, columns=[*SLOT_KEYS, "arm", "score"])
        if (len(frame) != len(candidates) or not frame.select(*SLOT_KEYS).sort(SLOT_KEYS).equals(candidates)
                or frame["arm"].null_count() or frame["arm"].unique().to_list() != [arm]
                or not frame["score"].is_finite().fill_null(False).all()):
            raise ValueError(f"Slot export changed exact ordered finite support for {arm}")
        frames.append(frame)
        receipts[arm] = receipt
        bindings[arm] = {"scores": digest, "read_receipt": file_digest(read_path)}

    if receipts[FULL]["peak_policy"] not in ("all_stored", "all_clean") or receipts[RELEASE]["peak_policy"] != "released":
        raise ValueError("Expected one full-peak graft and one independently fitted released-support graft")
    return pl.concat(frames, rechunk=False), receipts, bindings


def read_extents(queries, receipts, path):
    offsets = np.load(OFFSETS, mmap_mode="r")
    stored = stored_extents(queries, offsets)
    if path is None:
        if receipts[FULL]["peak_policy"] != "all_stored":
            raise ValueError("Clean-source peak arms require their signed native eval extent table")
        return stratum(stored), {"offsets": file_digest(OFFSETS)}

    digest = file_digest(path)
    if any(receipt.get("extents") != digest for receipt in receipts.values()):
        raise ValueError("Peak extent table was not signed by both scoring arms")
    bound = (pl.read_parquet(path, columns=["qid", "all_peaks", "released_peaks", "lost_gt_half"])
             .rename({"all_peaks": "full_peaks"}).sort("qid"))
    if not (bound["lost_gt_half"] == (2 * bound["released_peaks"] < bound["full_peaks"])).fill_null(False).all():
        raise ValueError("Signed peak-loss strata do not match the exact count ratio")
    bound = bound.select(*EXTENT_COLUMNS)
    if not bound.select("qid", "released_peaks").equals(stored.select("qid", "released_peaks")):
        raise ValueError("Extent table changed native query IDs or released counts")
    if receipts[FULL]["peak_policy"] == "all_clean":
        if (bound["full_peaks"] < stored["full_peaks"]).any():
            raise ValueError("Raw peak recovery removed stored peaks")
    elif not bound.equals(stored):
        raise ValueError("Extent table changed stored peak counts")
    return stratum(bound), {"offsets": file_digest(OFFSETS), "extents": digest}


def cells(frame, arm, reference, field):
    """Formula-cluster uncertainty and signed firsts, under the native judge weights."""
    body = frame.filter(pl.col("judge_weight") > 0).with_columns(weight=pl.col("judge_weight"))
    report = []
    for label in ("all", "C2", "C3"):
        group = body if label == "all" else body.filter(pl.col("cls") == label)
        for loss in ("all", ">50%", "≤50%"):
            region = group if loss == "all" else group.filter(pl.col("peak_loss") == loss)
            report.append({"arm": arm, "reference": reference, "class": label, "peak_loss": loss}
                          | metrics(region, field))
    return report


def summarize(frame: pl.DataFrame, extents: pl.DataFrame):
    primary = {}
    for arm in ARMS:
        result = frame.filter(pl.col("arm") == arm).sort("qid")
        if not result["qid"].equals(extents["qid"]):
            raise ValueError(f"Astra issuer did not retain every native query in {arm}")
        primary[arm] = result.join(extents, on="qid", validate="1:1", maintain_order="left")
    full, release = (primary[arm] for arm in ARMS)
    if not full.select(*BASELINE).equals(release.select(*BASELINE)):
        raise ValueError("Astra issuer did not preserve the same .510 baseline across arms")

    baseline_rows = [entry for arm in ARMS for entry in cells(primary[arm], arm, ".510", "delta")]
    paired = full.with_columns(old_rank=release["new_rank"], paired_delta=full["rr"] - release["rr"])
    paired_rows = cells(paired, FULL, RELEASE, "paired_delta")
    native = {row["class"]: row for row in baseline_rows
              if row["arm"] == FULL and row["peak_loss"] == "all"}
    if any(row["delta"] is None for row in native.values()):
        raise ValueError("Native judge, C2 and C3 must all have judge weight")
    gates = {"judge": native["all"]["delta"] > 0, "C2": native["C2"]["delta"] > 0,
             "C3": native["C3"]["delta"] >= -.005}
    return {"gate": "pass" if all(gates.values()) else "miss", "gates": gates,
            "native_full": native, "cells": baseline_rows + paired_rows}


def replay(root: Path, extent_path: Path | None):
    frame, receipts, inputs = read_exports(root)
    query = pl.read_parquet(QUERY, columns=["qid", "q_spectra"]).sort("qid")
    if not np.array_equal(query["qid"].to_numpy(), np.arange(len(query))):
        raise ValueError("Native queries do not cover their original IDs")
    extents, extent_inputs = read_extents(query, receipts, extent_path)
    out = root / "placement"
    out.mkdir(exist_ok=False)
    combined = out / "paired_slots.parquet"
    frame.write_parquet(combined)
    del frame

    issuer = PLACEMENT / "run.py"
    subprocess.run([sys.executable, str(issuer), "--scores", str(combined), "--out", str(out)], check=True)
    issuance = json.loads((out / "receipt.json").read_text())
    if (issuance["binding"] != file_digest(PLACEMENT / "binding.json")["sha256"]
            or issuance["scores_sha256"] != file_digest(combined)["sha256"]):
        raise ValueError("Astra issuer receipt does not match the paired score inputs")
    report = summarize(pl.read_parquet(out / "per_query.parquet"), extents)
    pl.DataFrame(report["cells"], infer_schema_length=None).write_csv(out / "paired_summary.tsv", separator="\t")
    return report | {"inputs": inputs | extent_inputs | {"queries": file_digest(QUERY), "issuer": file_digest(issuer)},
                     "issuance": issuance, "per_query": file_digest(out / "per_query.parquet"),
                     "queries": len(query), "peak_policy": receipts[FULL]["peak_policy"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extents", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = replay(args.out, args.extents)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "placement" / "paired_report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("gate", "gates", "native_full", "scope")}))


if __name__ == "__main__":
    main()
