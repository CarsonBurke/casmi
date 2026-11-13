"""Prospective 96-row inverse/XE producer qualification; no model training.

The approved six-column gates use raw offsets and full-original-query SD(ddof=1).
Current production uses score_joint(capture=True); archived scoring is conditional
on a failed current qualification. All neural inference requires compiled native
CUDA BF16. A passing probe qualifies this measured scope, not arbitrary batchings.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.chimera_legacy_forward import LEGACY, checked_report
from casmi.studies.chimera_readout import (
    BASE_MANIFEST,
    ROOT,
    atomic_json,
    atomic_parquet,
    bind,
    digest,
    unique,
    verify,
)
from casmi.studies.chimera_readout_parity import correlation, tails
from casmi.studies.poe import SHORT

BASE = ROOT / "data/tmp/refactor_20261106"
OUT = BASE / "chimera_inverse_parity"
REFERENCE = BASE / "chimera_readout/calibration/reference.parquet"
PRIMARY = BASE / "chimera_stage2/inverse_00of01.json"
COLS = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max"]
KEYS = ["qid", "ik14"]
LIMITS = {"pearson_min": .99999, "normalized_median_max": .001, "normalized_p95_max": .01,
          "normalized_max_max": .05, "meaningful_old_gap_SD": .01, "meaningful_strict_reversals_max": 0}

CHILD = r'''
import json,sys
from pathlib import Path
import torch
import polars as pl
import casmi.inverse.score as score
from casmi.device import amp_dtype
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore, LIBS
job=json.loads(Path(sys.argv[1]).read_text())
assert Path(score.__file__).resolve().is_relative_to(Path(job["source"]).resolve())
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
assert amp_dtype() is torch.bfloat16
torch._dynamo.config.suppress_errors=False
torch.set_num_threads(8)
device=torch.device("cuda")
model,cfg=score.load_inverse(Path(job["checkpoint"]),device,unseen_lib="unknown",own_library=False)
assert model.cfg.mol_tower=="graph" and model.cross is not None
candidates=pl.read_parquet(job["candidates"]).sort("qid","ik14")
queries=read_queries(Path(job["queries"])).filter(pl.col("qid").is_in(candidates["qid"].unique().implode()))
spectra=SpectrumStore(Path(job["spectra"]))
if job["producer"]=="current":
    result=score.score_joint(model,cfg,candidates,queries,spectra,device,job["workers"],capture=True)
else:
    # W1 compiles molecule/pair functions but its spectrum encode was eager.
    # Compile that method explicitly to obey the execution policy; calibration
    # measures this declared operational adaptation rather than assuming parity.
    model.spec.encode=torch.compile(model.spec.encode,dynamic=False,fullgraph=True)
    result=score.score_candidates(model,cfg,candidates,queries,spectra,device,workers=job["workers"],compiled=True)
graphs=int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
assert graphs>0,"compiled graph execution required; no eager fallback"
result.write_parquet(job["scores"])
runtime={"complete":True,"producer":job["producer"],"precision":"cuda_bfloat16","compiled":True,
    "compiled_graphs":graphs,"source":str(Path(score.__file__).resolve()),
    "torch":torch.__version__,"cuda":torch.version.cuda,"device":torch.cuda.get_device_name(),
    "float32_matmul_precision":torch.get_float32_matmul_precision(),"allow_tf32":torch.backends.cuda.matmul.allow_tf32,
    "unseen_lib":"unknown","own_library":False,"libraries":list(LIBS),"workers":job["workers"],
    "archived_spec_encode_compiled_by_adapter":job["producer"]=="archived"}
path=Path(job["runtime"]);tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(runtime,indent=2));tmp.replace(path)
'''


def reference_table(sample, short):
    if len(sample) != 96 or sample["qid"].n_unique() != 24:
        raise ValueError("exact frozen 96 candidates/24 queries required; no resampling")
    unique(sample, "inverse reference")
    t = sample.select(*KEYS, "smiles", "formula").join(
        short.select(*KEYS, pl.col("smiles").alias("short_smiles"), *COLS), on=KEYS, how="left", validate="1:1")
    if t.filter(pl.col("smiles") != pl.col("short_smiles")).height or t["short_smiles"].null_count():
        raise ValueError("frozen inverse/forward candidate spelling differs")
    sd = short.group_by("qid").agg([
        pl.col(c).filter(pl.col(c).is_finite()).cast(pl.Float64).std(ddof=1).alias(f"sd_{c}") for c in COLS])
    t = t.drop("short_smiles").rename({c: f"old_{c}" for c in COLS}).join(sd, on="qid", how="left")
    for c in COLS:
        if t.filter(pl.col(f"old_{c}").is_null() | ~pl.col(f"old_{c}").is_finite()
                    | pl.col(f"sd_{c}").is_null() | ~pl.col(f"sd_{c}").is_finite() | (pl.col(f"sd_{c}") <= 0)).height:
            raise ValueError(f"reference unavailable or zero full-query SD for {c}; no reselection")
    return t.sort(KEYS)


def prepare(args):
    forward_prepared = checked_report(REFERENCE.parent / "prepare.json")
    if str(REFERENCE.resolve()) not in forward_prepared["outputs"]:
        raise ValueError("original reference is not bound by the forward preparation")
    primary = json.loads(PRIMARY.read_text())
    if primary.get("mode") != "inverse" or primary.get("dtype") != "torch.bfloat16" or not primary.get("compiled"):
        raise ValueError("primary new-row inverse receipt is not compiled BF16")
    verify(primary["references"])
    verify(primary["outputs"])
    expected = json.loads(BASE_MANIFEST.read_text())["inputs"]["inverse_mined8x"]["sha256"]
    if digest(args.ckpt) != expected or primary["references"].get(str(args.ckpt.resolve())) != expected:
        raise ValueError("inverse checkpoint differs from frozen baseline/primary scorer")
    source = ROOT / "src/casmi"
    sources = [p for p in source.rglob("*.py") if "studies" not in p.relative_to(source).parts]
    inputs = [SHORT, REFERENCE, REFERENCE.parent / "prepare.json", PRIMARY, BASE_MANIFEST, args.ckpt,
              args.queries, Path(__file__), Path(__file__).with_name("chimera_readout_parity.py"),
              Path(__file__).with_name("chimera_readout.py"), Path(__file__).with_name("chimera_legacy_forward.py"),
              *sources, *sorted(LEGACY.rglob("*.py")), *sorted(args.spectra.iterdir()),
              *(Path(p) for p in primary["references"]), *(Path(p) for p in primary["outputs"])]
    bindings = bind(inputs)
    sample = pl.read_parquet(REFERENCE)
    short = (pl.scan_parquet(SHORT).filter(pl.col("qid").is_in(sample["qid"].unique().implode()))
             .select(*KEYS, "smiles", *COLS).collect())
    reference = reference_table(sample, short)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_parquet(args.out / "reference.parquet", reference)
    atomic_parquet(args.out / "candidates.parquet", reference.select(*KEYS, "smiles", "formula"))
    verify(bindings)
    atomic_json(args.out / "prepare.json", {"complete": True, "limits": LIMITS, "columns": COLS,
        "bindings": bindings, "outputs": bind([args.out / "reference.parquet", args.out / "candidates.parquet"]),
        "rows": 96, "queries": 24, "normalization": "full original finite query rows; SD ddof=1; raw offsets retained",
        "checkpoint_sha256": expected, "primary_inverse_receipt": str(PRIMARY.resolve()),
        "workers": args.workers, "library_policy": {"unseen_lib": "unknown", "own_library": False}})
    print("prepared original 96 inverse/XE references; no candidate reselection", flush=True)


def feature_metrics(t, col):
    old, current, sd = (t[name].to_numpy().astype(np.float64) for name in (f"old_{col}", col, f"sd_{col}"))
    finite = np.isfinite(current)
    normalized = np.abs(current - old) / sd
    order = {"pairs": 0, "meaningful_pairs": 0, "strict_reversals": 0, "meaningful_strict_reversals": 0,
             "changes_including_ties": 0, "old_ties": 0}
    for group in t.partition_by("qid", "formula"):
        for a, b in itertools.combinations(group.to_dicts(), 2):
            left, right = a[f"old_{col}"] - b[f"old_{col}"], a[col] - b[col]
            meaningful = abs(left) >= LIMITS["meaningful_old_gap_SD"] * a[f"sd_{col}"]
            order["pairs"] += 1
            order["meaningful_pairs"] += int(meaningful)
            order["strict_reversals"] += int(left * right < 0)
            order["meaningful_strict_reversals"] += int(meaningful and left * right < 0)
            order["changes_including_ties"] += int(np.sign(left) != np.sign(right))
            order["old_ties"] += int(left == 0)
    return {"rows": len(t), "finite_current": int(finite.sum()), "pearson": correlation(old, current),
            "absolute_error": tails(np.abs(current[finite] - old[finite])),
            "normalized_error": tails(normalized[finite]), "order": order}


def passes(metrics):
    n = metrics["normalized_error"]
    return (metrics["finite_current"] == metrics["rows"] and metrics["pearson"] is not None
            and metrics["pearson"] >= LIMITS["pearson_min"] and n is not None
            and n["median"] <= LIMITS["normalized_median_max"] and n["p95"] <= LIMITS["normalized_p95_max"]
            and n["max"] <= LIMITS["normalized_max_max"]
            and metrics["order"]["meaningful_strict_reversals"] <= LIMITS["meaningful_strict_reversals_max"])


def compare(args):
    prepared = checked_report(args.out / "prepare.json")
    target = args.out / args.producer
    scored = checked_report(target / "score.json")
    if prepared["limits"] != LIMITS or prepared["columns"] != COLS or scored["limits"] != LIMITS:
        raise ValueError("frozen six-column inverse gates changed")
    if scored.get("producer") != args.producer or scored.get("columns") != COLS:
        raise ValueError("inverse score receipt names another producer or feature set")
    reference = pl.read_parquet(args.out / "reference.parquet")
    scores = pl.read_parquet(target / "scores.parquet")
    unique(scores, "inverse probe scores")
    if not reference.select(KEYS).sort(KEYS).equals(scores.select(KEYS).sort(KEYS)):
        raise ValueError("inverse probe candidate membership changed")
    t = reference.join(scores, on=KEYS, validate="1:1")
    if any(t[c].null_count() for c in COLS):
        raise ValueError("inverse probe has null current scores")
    metrics = {c: feature_metrics(t, c) for c in COLS}
    passed = all(passes(m) for m in metrics.values())
    atomic_parquet(target / "compared_rows.parquet", t)
    atomic_json(target / "comparison.json", {"complete": True, "producer": args.producer,
        "status": "pass" if passed else "fail-precision-or-order-envelope", "passed": passed,
        "limits": LIMITS, "columns": COLS, "metrics": metrics,
        "by_query": {str(key[0]): {c: feature_metrics(g, c) for c in COLS}
                     for key, g in t.partition_by("qid", as_dict=True).items()},
        "bindings": prepared["bindings"] | bind([args.out / "prepare.json", args.out / "reference.parquet", target / "score.json"])
                    | scored["outputs"], "outputs": bind([target / "compared_rows.parquet"]),
        "primary_inverse_receipt": str(PRIMARY.resolve()), "reference": str(REFERENCE.resolve())})
    print(json.dumps({"producer": args.producer, "passed": passed, "metrics": metrics}, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


def score(args):
    prepared = checked_report(args.out / "prepare.json")
    if prepared["limits"] != LIMITS or prepared["columns"] != COLS:
        raise ValueError("prospective inverse gate or feature set changed")
    for path in (args.ckpt, args.queries, *sorted(args.spectra.iterdir())):
        if prepared["bindings"].get(str(path.resolve())) != digest(path):
            raise ValueError(f"inverse scoring input differs from preparation: {path}")
    if args.workers != prepared["workers"]:
        raise ValueError("inverse scorer worker setting differs from preparation")
    if args.producer == "archived":
        current = checked_report(args.out / "current/comparison.json")
        if current.get("passed") or current.get("limits") != LIMITS:
            raise ValueError("archived probe is only needed after current producer fails these gates")
    target = args.out / args.producer
    target.mkdir(exist_ok=True)
    bindings = prepared["bindings"] | bind([args.out / "prepare.json", args.out / "candidates.parquet"])
    receipt = target / "score.json"
    if receipt.exists():
        previous = checked_report(receipt)
        if previous["bindings"] != bindings:
            raise ValueError("inverse probe cache belongs to different sources")
        compare(args)
        return
    source = ROOT / "src" if args.producer == "current" else LEGACY
    command = {"producer": args.producer, "source": str(source.resolve()), "checkpoint": str(args.ckpt.resolve()),
        "candidates": str((args.out / "candidates.parquet").resolve()), "queries": str(args.queries.resolve()),
        "spectra": str(args.spectra.resolve()), "workers": args.workers,
        "scores": str((target / "scores.parquet").resolve()), "runtime": str((target / "runtime.json").resolve())}
    atomic_json(target / "command.json", command)
    started = time.monotonic()
    subprocess.run([sys.executable, "-c", CHILD, str((target / "command.json").resolve())], cwd=ROOT,
                   env=os.environ | {"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}, check=True)
    runtime = json.loads((target / "runtime.json").read_text())
    if not runtime.get("compiled") or runtime.get("precision") != "cuda_bfloat16" or runtime["compiled_graphs"] <= 0:
        raise ValueError("compiled native CUDA BF16 inference required")
    verify(bindings)
    atomic_json(receipt, {"complete": True, "producer": args.producer, "limits": LIMITS, "columns": COLS,
        "bindings": bindings, "outputs": bind([target / "scores.parquet", target / "runtime.json", target / "command.json"]),
        "precision": "cuda_bfloat16", "compiled": True, "runtime": runtime, "seconds": time.monotonic() - started})
    compare(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "score", "compare"])
    ap.add_argument("--producer", choices=["current", "archived"], default="current")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/inverse/v3_mined8x/best.pt")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"prepare": prepare, "score": score, "compare": compare}[args.stage](args)


if __name__ == "__main__":
    main()
