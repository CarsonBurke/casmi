"""Archived W1 BF16/compiled forward recovery, with a mandatory 96-row probe.

This adapter never changes the archived source or Phase-1 main-scorer artifacts.
``prepare-probe`` makes the original label-blind reference the entire probe input.
``dump --probe-run`` runs that input and the frozen comparator. Its pass is needed
before a full ``dump`` scores the complete augmented input separately.
The comparator also gates the completed full dump, catching batch-shape changes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.chimera_readout import (
    BASE_MANIFEST,
    BASE_PEAKS,
    PEAK_FILES,
    ROOT,
    atomic_json,
    atomic_parquet,
    baseline_checkpoint,
    bind,
    unique,
    verify,
)
from casmi.studies.chimera_readout_parity import LIMITS
from casmi.studies.poe import SHORT

BASE = ROOT / "data/tmp/refactor_20261106"
LEGACY = ROOT / "data/tmp/fcp_transfer_v3/w1_source/src"
ORIGINAL_PREPARATION = BASE / "chimera_readout/calibration/prepare.json"
PROBE = BASE / "chimera_readout_legacy_probe"
FULL = BASE / "chimera_readout_legacy"
KEYS = ["qid", "ik14"]

# Executed in a fresh interpreter whose only PYTHONPATH is the archived tree.
# Assert precision/compilation without monkeypatching any mathematical operation.
CHILD = r'''
import json, sys
from pathlib import Path
from casmi.cuda_graph import use_expandable_segments
use_expandable_segments()
import torch
torch._dynamo.config.suppress_errors = False
import polars as pl
import casmi.forward.score as score
from casmi.device import amp_dtype
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
job = json.loads(Path(sys.argv[1]).read_text())
assert Path(score.__file__).resolve().is_relative_to(Path(job["legacy"]).resolve())
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
assert amp_dtype() is torch.bfloat16
actual_runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(), "source": str(Path(score.__file__).resolve()),
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "allow_tf32": torch.backends.cuda.matmul.allow_tf32}
for key, value in job.get("expected_runtime", {}).items():
    assert actual_runtime[key] == value, (key, actual_runtime[key], value)
compile_calls = []
original_compile = score.compile_static
original_load = score.load_model
def checked_compile(model, mode):
    assert mode in ("default", "max-autotune-no-cudagraphs")
    compiled = original_compile(model, mode)
    assert hasattr(compiled, "_orig_mod")
    compile_calls.append(mode)
    return compiled
def checked_load(*args, **kwargs):
    model, config = original_load(*args, **kwargs)
    assert config.compile_mode in ("default", "max-autotune-no-cudagraphs")
    return model, config
score.compile_static = checked_compile
score.load_model = checked_load
candidates = pl.read_parquet(job["candidates"], columns=["qid", "ik14", "smiles"])
queries = read_queries(Path(job["queries"]))
result = score.forward_scores(Path(job["checkpoint"]), candidates,
    dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(Path(job["spectra"])),
    workers=job["workers"], peaks=Path(job["peaks"]))
assert compile_calls
result.write_parquet(job["scores"])
runtime = {"complete": True, "precision": "cuda_bfloat16", "compiled": True,
    "compile_modes": compile_calls, **actual_runtime}
path = Path(job["runtime"])
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps(runtime, indent=2)); tmp.replace(path)
'''


def checked_report(path):
    record = json.loads(Path(path).read_text())
    if not record.get("complete"):
        raise ValueError(f"incomplete receipt: {path}")
    verify(record["bindings"])
    verify(record["outputs"])
    return record


def prepare_probe(args):
    original = checked_report(ORIGINAL_PREPARATION)
    if original["limits"] != LIMITS:
        raise ValueError("prospective calibration limits differ")
    reference = pl.read_parquet(ORIGINAL_PREPARATION.parent / "reference.parquet")
    if reference.height != 96 or reference["qid"].n_unique() != 24:
        raise ValueError("the frozen 96-candidate, 24-query reference is required")
    probe_only = args.stage == "prepare-probe"
    candidates = (reference.select(*KEYS, "smiles") if probe_only else
                  pl.read_parquet(ORIGINAL_PREPARATION.parent / "augmented_candidates.parquet")).sort(KEYS)
    unique(candidates, "legacy probe")
    target = args.out / "calibration"
    target.mkdir(parents=True, exist_ok=True)
    atomic_parquet(target / "reference.parquet", reference)
    atomic_parquet(target / "augmented_candidates.parquet", candidates)
    bindings = original["bindings"] | bind([ORIGINAL_PREPARATION, Path(__file__)])
    atomic_json(target / "prepare.json", {
        **{k: v for k, v in original.items() if k not in ("bindings", "outputs", "new_rows", "seconds")},
        "bindings": bindings, "outputs": bind([target / "reference.parquet", target / "augmented_candidates.parquet"]),
        "new_rows": 0 if probe_only else original["new_rows"],
        "subset_policy": ("unchanged frozen 96 old references only; no generated candidates" if probe_only
                          else "unchanged full augmented input, including all 96 old calibration references"),
    })
    print(f"prepared {len(candidates)} archived-source probe candidates", flush=True)


def require_probe(path):
    comparison = checked_report(path)
    if comparison.get("status") != "pass" or not comparison.get("passed") or comparison.get("limits") != LIMITS:
        raise ValueError("the unmodified prospective parity gate must pass before full legacy scoring")
    if comparison["pooled"]["rows"] != 96:
        raise ValueError("full scoring requires the complete frozen 96-row probe")
    checked_report(Path(path).parent.parent / "dump.json")
    return comparison


def match_probe_producer(probe_dump, bindings, producer_inputs, workers):
    for path in producer_inputs:
        key = str(path.resolve())
        if probe_dump["bindings"].get(key) != bindings[key]:
            raise ValueError(f"full producer differs from passing probe: {path}")
    if workers != probe_dump["workers"]:
        raise ValueError("full producer worker setting differs from passing probe")


def compare_dump(out, peaks):
    subprocess.run([sys.executable, "-m", "casmi.studies.chimera_readout_parity", "compare",
                    "--out", str(out / "calibration"), "--dump", str(out), "--peaks", str(peaks)],
                   env=os.environ | {"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
                   cwd=ROOT, check=True)


def query_parity(old_peaks, new_peaks):
    old = pl.read_parquet(old_peaks / "queries.parquet")
    new = pl.read_parquet(new_peaks / "queries.parquet")
    for table in (old, new):
        if table["qid"].null_count() or table["qid"].is_duplicated().any():
            raise ValueError("null or duplicate query peak layouts")
    joined = new.join(old.rename({"peak_off": "old_off", "n_peaks": "old_n"}), on="qid", how="left")
    if joined["old_n"].null_count() or not (joined["n_peaks"] == joined["old_n"]).all():
        raise ValueError("legacy query peak counts disagree with archived cache")
    for filename in ("w.npy", "desc.npy"):
        a, b = np.load(old_peaks / filename, mmap_mode="r"), np.load(new_peaks / filename, mmap_mode="r")
        if a.dtype != b.dtype:
            raise ValueError(f"archived-source query {filename} dtype differs")
        for row in joined.to_dicts():
            n, off, old_off = row["n_peaks"], row["peak_off"], row["old_off"]
            if not np.array_equal(a[old_off:old_off+n], b[off:off+n]):
                raise ValueError(f"archived-source query {filename} differs for qid={row['qid']}")
    return new.height


def dump(args):
    started = time.monotonic()
    checkpoint_hash = baseline_checkpoint(args.ckpt, BASE_MANIFEST)
    prepared = checked_report(args.out / "calibration/prepare.json")
    expected = str((args.out / "calibration/augmented_candidates.parquet").resolve())
    if str(args.candidates.resolve()) != expected or expected not in prepared["outputs"]:
        raise ValueError("legacy scoring may consume only its bound prepared input")
    probe_inputs = [args.out / "calibration/prepare.json"]
    probe_dump = None
    if not args.probe_run:
        comparison = require_probe(args.probe)
        probe_dump = checked_report(args.probe.parent.parent / "dump.json")
        probe_inputs += [args.probe, *(Path(p) for p in comparison["bindings"])]
    elif prepared["new_rows"] != 0 or prepared["old_rows"] != 96:
        raise ValueError("probe-only execution requires exactly the original 96 old references")
    inputs = [args.candidates, args.ckpt, args.queries, SHORT, BASE_MANIFEST, Path(__file__),
              ROOT / "src/casmi/studies/chimera_readout.py",
              ROOT / "src/casmi/studies/chimera_readout_parity.py", *probe_inputs,
              *(args.peaks / n for n in PEAK_FILES), *sorted(args.spectra.iterdir()),
              *sorted(args.legacy.rglob("*.py"))]
    bindings = bind(inputs)
    if probe_dump is not None:
        producer_inputs = [args.ckpt, args.queries, BASE_MANIFEST,
                           *(args.peaks / n for n in PEAK_FILES), *sorted(args.spectra.iterdir()),
                           *sorted(args.legacy.rglob("*.py"))]
        match_probe_producer(probe_dump, bindings, producer_inputs, args.workers)
    receipt = args.out / "dump.json"
    if receipt.exists():
        prior = checked_report(receipt)
        if prior["bindings"] != bindings:
            raise ValueError("legacy dump belongs to different bound inputs")
        print("reuse complete bound archived-source dump", flush=True)
        compare_dump(args.out, args.peaks)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    peaks = args.out / "peaks"
    peaks.mkdir(exist_ok=True)
    command = {"legacy": str(args.legacy.resolve()), "candidates": str(args.candidates.resolve()),
               "checkpoint": str(args.ckpt.resolve()), "queries": str(args.queries.resolve()),
               "spectra": str(args.spectra.resolve()), "workers": args.workers,
               "peaks": str(peaks.resolve()), "scores": str((peaks / "scores.parquet").resolve()),
               "runtime": str((args.out / "runtime.json").resolve())}
    if probe_dump is not None:
        command["expected_runtime"] = {k: probe_dump["runtime"][k] for k in
            ("torch", "cuda", "device", "source", "float32_matmul_precision", "allow_tf32")}
    atomic_json(args.out / "legacy_command.json", command)
    environment = os.environ | {"PYTHONPATH": str(args.legacy.resolve()), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "-c", CHILD, str((args.out / "legacy_command.json").resolve())],
                   env=environment, cwd=ROOT, check=True)
    runtime = json.loads((args.out / "runtime.json").read_text())
    if not runtime.get("compiled") or runtime.get("precision") != "cuda_bfloat16":
        raise ValueError("archived-source producer must be compiled native BF16 on GPU")
    candidates = pl.read_parquet(args.candidates, columns=KEYS)
    scores = pl.read_parquet(peaks / "scores.parquet")
    layout = pl.read_parquet(peaks / "cands.parquet")
    for name, table in (("input", candidates), ("scores", scores), ("layout", layout)):
        unique(table, f"legacy {name}")
    if not candidates.sort(KEYS).equals(scores.select(KEYS).sort(KEYS)) \
            or not candidates.sort(KEYS).equals(layout.select(KEYS).sort(KEYS)):
        raise ValueError("archived scorer changed candidate membership")
    if not scores["fwd_ll"].is_null().equals(layout["peak_off"].is_null()):
        raise ValueError("physical LL/null support differs from density layout")
    if not scores["fwd_explained"].is_null().equals(scores["fwd_ll"].is_null()) \
            or scores.filter(pl.col("fwd_ll").is_not_null() & ~pl.col("fwd_ll").is_finite()).height \
            or scores.filter(pl.col("fwd_explained").is_not_null() & ~pl.col("fwd_explained").is_finite()).height:
        raise ValueError("archived physical scores must be finite or genuinely unavailable")
    query_count = query_parity(args.peaks, peaks)
    new_scores = scores.join(pl.read_parquet(SHORT, columns=KEYS), on=KEYS, how="anti").sort(KEYS)
    atomic_parquet(args.out / "new_forward.parquet", new_scores)
    density = np.load(peaks / "dens.npy", mmap_mode="r")
    if density.dtype != np.float16:
        raise ValueError("archived density dump must preserve F16 storage")
    verify(bindings)
    atomic_json(receipt, {"complete": True, "bindings": bindings,
        "outputs": bind([*(peaks / n for n in PEAK_FILES), peaks / "scores.parquet",
                         args.out / "new_forward.parquet", args.out / "runtime.json", args.out / "legacy_command.json"]),
        "dtype": "cuda_bfloat16", "compiled": True, "producer": "archived_W1_forward_score",
        "rows": candidates.height, "supported_rows": layout["peak_off"].len() - layout["peak_off"].null_count(),
        "peak_pairs": len(density), "query_layouts_bitwise_equal": query_count,
        "new_rows": new_scores.height, "workers": args.workers,
        "forward_checkpoint_sha256": checkpoint_hash, "runtime": runtime,
        "seconds": time.monotonic() - started})
    print(json.dumps({"complete": True, "rows": candidates.height, "new_rows": new_scores.height,
                      "seconds": time.monotonic() - started}), flush=True)
    compare_dump(args.out, args.peaks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare-probe", "prepare-full", "dump"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--candidates", type=Path)
    ap.add_argument("--probe", type=Path, default=PROBE / "calibration/comparison.json")
    ap.add_argument("--probe-run", action="store_true")
    ap.add_argument("--legacy", type=Path, default=LEGACY)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/forward/v2/best.pt")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--peaks", type=Path, default=BASE_PEAKS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.out is None:
        args.out = PROBE if args.stage == "prepare-probe" or args.probe_run else FULL
    if args.candidates is None:
        args.candidates = args.out / "calibration/augmented_candidates.parquet"
    {"prepare-probe": prepare_probe, "prepare-full": prepare_probe, "dump": dump}[args.stage](args)


if __name__ == "__main__":
    main()
