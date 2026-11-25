"""Profile the live reference adapter over the sealed H1 Stage 3 candidate slate."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.isoformer.library_live import build_live_library, hybrid_binding
from casmi.omni.evaluate import count_basis
from casmi.queries import read_queries

STAGED = Path("tmp/iso_rag_20261124/eval-h1-k128-input")
ARCHIVE = Path("tmp/lead/h1e2e/run/tree/data")
COUNT = Path("tmp/omni_np_20261124/eval/h1/count.json")
KEYS = ("qid", "ik14")


def prepare(data: Path, out: Path, donor_width: int = 4, compare: Path | None = None) -> dict:
    source, archive = data / STAGED, data / ARCHIVE
    frozen = json.loads((source / "input.json").read_text())["tables"]
    for name in ("candidates", "drawings"):
        item = frozen[name]
        if receipt.file_digest(source / item["path"]) != item["digest"]:
            raise ValueError("H1 candidate selection differs from the registered physical slate")
    original = source / "read-table"
    query_path = archive / "test/spectra_store"
    reference_root = archive / "corpus"
    hits = archive / "test/work/analogs.parquet"
    qpath = out / "analog-queries.parquet"
    with usage.Scope() as scope:
        table = out / "native"
        table.mkdir(parents=True)
        for name in ("build.json", "queries.parquet", "edges.npz", "packed", "spectra"):
            (table / name).symlink_to((original / name).resolve(strict=True))
        count = json.loads((data / COUNT).read_text())
        receipt.write(table / "count.json", count | {"basis": count_basis(table, count["basis"]["adducts"])})
        queries = read_queries(archive / "test/queries.parquet").select("qid", "spectra")
        queries.write_parquet(qpath)
        rows = pl.read_parquet(source / "lists_s3.parquet", columns=[*KEYS, "bag_id", "rank", "ok", "row", "formula"])
        # Retain one physical bag per acquisition without reading held labels.
        rows = rows.filter((pl.col("bag_id") == pl.col("bag_id").min().over("qid")) & pl.col("ok"))
        rows = rows.sort("qid", "rank")
        if rows["qid"].n_unique() != 154 or int(rows.group_by("qid").len()["len"].max()) > 128:
            raise ValueError("H1 K128 profile changed its registered query count or candidate width")
        slate = out / "slate.parquet"
        rows.select(KEYS).write_parquet(slate)
        physical = pl.read_parquet(original / "table.parquet", columns=[*KEYS, "row", "ok"])
        if rows.join(physical, on=[*KEYS, "row", "ok"], how="anti").height:
            raise ValueError("H1 staged nominees do not address the original counted graph rows")
        rows.select(*KEYS, "row", "ok", "formula").write_parquet(table / "table.parquet")
        hybrid = out / "analog-input.json"
        receipt.write(hybrid, hybrid_binding(query_path, reference_root / "spectra_store", hits, qpath))
        proposals = rows.select(*KEYS, "row").join(
            pl.read_parquet(source / "drawings.parquet"), on="row", how="left", validate="m:1",
        ).drop("row")
        started = time.monotonic()
        options, report = build_live_library(
            table, slate, proposals, query_path, reference_root, hits, qpath, out / "live", grant(),
            hybrid_manifest=hybrid, donor_width=donor_width,
        )
        elapsed = time.monotonic() - started
        sidecar = options["library_sidecar"]
        aligned = np.load(sidecar / "peak.npy", mmap_mode="r")
        valid = np.load(sidecar / "peak_valid.npy", mmap_mode="r")
        peak_keys = np.load(sidecar / "peak_keys.npy", mmap_mode="r")
        shift = (aligned[..., 3] > 0) | (aligned[..., 5] > 0)
        evidence = {"aligned_slots": int(valid.sum()), "shifted_slots": int(shift.sum()),
                    "shifted_bags": len(np.unique(peak_keys[shift.any(axis=1), 0])),
                    "sidecar_bytes": sum(path.stat().st_size for path in sidecar.glob("*.npy"))}
        if donor_width > 4:
            present = np.load(sidecar / "donor_present.npy", mmap_mode="r")[:, 4:]
            evidence.update(measured_tail_slots=int(present.sum()), measured_tail_bags=int(present.any(1).sum()),
                            measured_tail_histogram=np.bincount(present.sum(1), minlength=donor_width - 3).tolist())
        if compare is not None:
            base = compare / "live/sidecar"
            fields = ("bag_ids", "candidate_keys", "scan_keys", "scan_sizes", "peak_keys",
                      "peak", "peak_valid", "direct", "donor", "pair", "same_key")
            for name in fields:
                baseline = np.load(base / f"{name}.npy", mmap_mode="r")
                current = np.load(sidecar / f"{name}.npy", mmap_mode="r")
                if name in ("donor", "pair", "same_key"):
                    current = current[:, :4]
                if not np.array_equal(current, baseline):
                    raise ValueError(f"widening changed the four-donor {name} prefix")
            evidence["four_donor_prefix_equal"] = True
    result = report | evidence | {"queries": 154, "candidates": rows.height, "seconds": elapsed,
                                  "usage": scope.report(), "library_sha": options["library_sha"]}
    receipt.write(out / "profile.json", result)
    return result


def score(out: Path, ckpt: Path, backbone: Path, backbone_sha: str) -> dict:
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.serve import score_packed

    profile = json.loads((out / "profile.json").read_text())
    output = out / "scores.parquet"
    configure_fp16()
    with usage.Scope() as scope:
        report = score_packed(
            ckpt, out / "native", output, slate=out / "slate.parquet", backbone=backbone, backbone_sha=backbone_sha,
            max_units=1, workers=max(1, grant() - 1), compile_iso=False, native_parity=True,
            library_sidecar=out / "live/sidecar", library_inputs=out / "live/input", library_sha=profile["library_sha"],
        )
        scores = pl.read_parquet(output, columns=[*KEYS, "score", "z_absent"])
        nominated = pl.read_parquet(out / "slate.parquet").cast(scores.select(KEYS).schema)
        if not nominated.equals(scores.select(KEYS)) or not scores.select(
            pl.all_horizontal(pl.col("score", "z_absent").is_finite().fill_null(False)).all(),
        ).item():
            raise ValueError("the live-qualified FP16 reader did not cover every selected physical candidate")
    summary = {"rows": scores.height, "queries": scores["qid"].n_unique(),
               "read": report, "usage": scope.report(), "scores": receipt.file_digest(output)}
    receipt.write(out / "qualification.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    stages = ap.add_subparsers(dest="stage", required=True)
    prepare_args = stages.add_parser("prepare")
    prepare_args.add_argument("--data", type=Path, required=True)
    prepare_args.add_argument("--donor-width", type=int, choices=range(4, 26), default=4)
    prepare_args.add_argument("--compare-four", type=Path)
    score_args = stages.add_parser("score")
    score_args.add_argument("--ckpt", type=Path, required=True)
    score_args.add_argument("--backbone", type=Path, required=True)
    score_args.add_argument("--backbone-sha", required=True)
    for args in (prepare_args, score_args):
        args.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "prepare":
        result = prepare(args.data.resolve(), args.out.resolve(), args.donor_width, args.compare_four)
    else:
        result = score(args.out.resolve(), args.ckpt.resolve(), args.backbone.resolve(), args.backbone_sha)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
