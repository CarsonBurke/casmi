"""Measure all 32 signed parity cases in restartable groups on their full-shard shapes."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from casmi import receipt
from scripts.kaggle import c3_router_recovery as recovery

PARTS = 4
KEY = list(recovery.KEY)


def _inputs(out: Path):
    g = recovery._stage_proof(out)
    f = out / "reference.parquet"
    expected = pl.read_parquet(recovery._require(f, g["outputs"][f.name]))
    complete = {}
    for shard in range(recovery.N_SHARDS):
        mapping, shapes = recovery._shape_plan(out, shard, g)
        mapping = mapping.join(expected.select("qid").unique().cast({"qid": mapping.schema["qid"]}), on="qid", how="semi")
        complete.update(recovery._shape_dictionary(mapping, shapes))
    ordered = sorted(complete, key=lambda q: (complete[q].edges + 2 * complete[q].pairs, q))
    if len(ordered) != 32:
        raise ValueError("incomplete geometry on original FP16 parity cohort")
    return expected, complete, [ordered[i::PARTS] for i in range(PARTS)]


def parity_part(out: Path, part: int) -> dict:
    expected, shapes, groups = _inputs(out)
    binding = out / "geometry.json"
    root = out / "parity-parts" / f"part-{part}"
    root.mkdir(parents=True, exist_ok=True)
    done = root / "receipt.json"
    raw, slate = root / "scores.parquet", root / "slate.parquet"
    if done.exists():
        record = recovery._read(done)
        for path, key in ((raw, "raw"), (binding, "geometry"), (Path(__file__), "code")):
            recovery._require(path, record["inputs"][key])
        return record
    picked = expected.filter(pl.col("qid").is_in(groups[part]))
    picked.select(KEY).write_parquet(slate)
    recovery._configure()
    from casmi.isoformer import serve

    native_head = serve.iso_head
    started = time.perf_counter()
    queued = 0

    def head(*args, **kwargs):
        nonlocal queued
        scores = native_head(*args, **kwargs)
        queued += 1
        print({"part": part, "submitted_head_batches": queued, "wall_s": time.perf_counter() - started}, flush=True)
        return scores

    with patch.object(serve, "iso_head", head):
        observed, report = recovery._run(slate, raw, shapes)
    actual_p = recovery.probabilities(observed)["p_absent"].to_numpy()
    expected_p = recovery.probabilities(picked)["p_absent"].to_numpy()
    report |= {"part": part, "exact": bool(np.array_equal(actual_p.view(np.uint64), expected_p.view(np.uint64))),
               "max_probability_delta": float(np.abs(actual_p - expected_p).max()),
               "max_candidate_score_delta": float((observed["score"] - picked["score"]).abs().max()),
               "max_absent_logit_delta": float((observed["z_absent"] - picked["z_absent"]).abs().max())}
    record = receipt.receipt({"geometry": binding, "raw": raw, "code": Path(__file__), "slate": slate},
                              report)
    receipt.write(done, record)
    print(report, flush=True)
    return record


def combine(out: Path) -> dict:
    expected, _, groups = _inputs(out)
    binding = out / "geometry.json"
    pieces, parts, inputs = [], [], {}
    for n, ids in enumerate(groups):
        root = out / "parity-parts" / f"part-{n}"
        done = root / "receipt.json"
        audit = recovery._read(done)
        recovery._require(binding, audit["inputs"]["geometry"])
        recovery._require(Path(__file__), audit["inputs"]["code"])
        observed = pl.read_parquet(recovery._require(root / "scores.parquet", audit["inputs"]["raw"]))
        if set(observed["qid"].unique()) != set(ids) or audit["config"]["part"] != n:
            raise ValueError("part does not contain its assigned signed parity cases")
        pieces.append(observed)
        parts.append(audit["config"])
        inputs[f"part_{n}"] = done
    combined = pl.concat(pieces)
    if len(combined) != len(expected) or combined.select(KEY).is_duplicated().any():
        raise ValueError("invalid coverage of completed parity parts")
    scores = expected.select(KEY).join(combined, on=KEY, how="left", validate="1:1", maintain_order="left")
    actual_p = recovery.probabilities(scores)["p_absent"].to_numpy()
    expected_p = recovery.probabilities(expected)["p_absent"].to_numpy()
    dst = out / "parity-scores.parquet"
    scores.write_parquet(dst)
    report = {
        "units": len(actual_p), "parts": parts,
        "exact_float64_probabilities": bool(np.array_equal(actual_p.view(np.uint64), expected_p.view(np.uint64))),
        "max_probability_delta": float(np.abs(actual_p - expected_p).max()),
        "wall_s": sum(p["wall_s"] for p in parts), "omni_event_s": sum(p["omni_event_s"] for p in parts),
        "iso_event_s": sum(p["iso_event_s"] for p in parts),
        "reserved_bytes": max(p["reserved_bytes"] for p in parts),
    }
    info = receipt.receipt({"geometry": binding, "reference": out / "reference.parquet", "score": dst,
                            "code": Path(__file__)} | inputs, report)
    receipt.write(out / "parity.json", info)
    print({k: v for k, v in report.items() if k != "parts"}, flush=True)
    if not report["exact_float64_probabilities"]:
        raise ValueError("actual shard caps change at least one signed FP16 parity probability")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--part", type=int, choices=range(PARTS))
    args = p.parse_args()
    if args.part is None:
        combine(args.out)
    else:
        parity_part(args.out, args.part)


if __name__ == "__main__":
    main()
