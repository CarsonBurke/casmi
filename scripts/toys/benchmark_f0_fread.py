"""Build and verify the frozen EMA's raw fread executables on a prepared table sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.f0_runtime import F0_SHA256, load_ema
from casmi.one import fdata, fread
from casmi.one.fread_runtime import EXACT_READ_ATOMS, build_exact_package, build_raw_package, raw_package_path
from casmi.one.ftrain import cap_compile_pool
from casmi.structure.graph import graph_cache

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/one/forward/f0/step4737"
CACHE = ROOT / "data/cache/torchinductor_f0_step4737"
DEFAULT = ROOT / "data/tmp/f0_fread_integration_20261120"


def sample(source, dest, per_bucket):
    """Keep uniformly spaced chunks in each static shape and reuse the input spectra."""
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(source / "instances.npz") as data:
        rows, specs = data["row"], data["spec"]
    chunks = fread.chunks(rows, graph_cache().columns()["atom_off"])
    selected = []
    for k in range(len(fdata.SHAPES)):
        jobs = [inst for bucket, inst in chunks if bucket == k]
        if jobs:
            selected.extend(
                jobs[i] for i in np.linspace(0, len(jobs) - 1, min(per_bucket, len(jobs)), dtype=int)
            )
    keep = np.sort(np.concatenate(selected))
    np.savez(dest / "instances.npz", row=rows[keep], spec=specs[keep])
    spectra = dest / "spectra"
    if not spectra.exists():
        spectra.symlink_to((source / "spectra").resolve())


@torch.no_grad()
def build(staging, buckets):
    with (RUN / "last.pt").open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != F0_SHA256:
            raise ValueError("checkpoint does not match the frozen f0 binding")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cap_compile_pool()
    device = torch.device("cuda")
    model = load_ema(RUN, device)
    for k in buckets:
        shape = fdata.SHAPES[k]
        target = raw_package_path(staging, shape, model.f.config.d_cond, device)
        start = time.monotonic()
        if shape.atoms in EXACT_READ_ATOMS:
            build_exact_package(target, model, shape, device)
        else:
            build_raw_package(target, model.requires_grad_(False), shape, device)
        print(f"{target.name} {target.stat().st_size} bytes in {time.monotonic() - start:.3f} s", flush=True)


def compare(out, baseline):
    with (
        np.load(out / "ll_0.npz") as result,
        np.load(baseline) as ref,
        np.load(out / "instances.npz") as data,
    ):
        np.testing.assert_array_equal(result["mine"], ref["mine"])
        rows, a, b = data["row"], result["ll"], ref["ll"]
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    atom_off = graph_cache().columns()["atom_off"]
    bucket = np.searchsorted([sh.atoms for sh in fdata.SHAPES], atom_off[rows + 1] - atom_off[rows])
    report = {}
    for k in np.unique(bucket):
        selected = (bucket == k) & np.isfinite(b)
        count = int(selected.sum())
        if count:
            error = np.abs(a[selected] - b[selected])
            report[int(k)] = {
                "pairs": count,
                "median_abs": float(np.median(error)),
                "max_abs": float(error.max()),
                "unequal": int(np.count_nonzero(error)),
            }
    return report


def verify(out, baseline, staging, workers, publish):
    if not (out / "spectra").samefile(baseline.parent / "spectra"):
        raise ValueError("the baseline and treatment must use the same packed spectra")
    with np.load(out / "instances.npz") as data, np.load(baseline.parent / "instances.npz") as ref:
        for name in ("row", "spec"):
            np.testing.assert_array_equal(data[name], ref[name], strict=True)
    fread._read(RUN, out, 0, 1, workers, True, package_root=staging)
    checks = compare(out, baseline)
    receipt = json.loads((out / "read_0.json").read_text())
    accepted = []
    for name, filename in receipt["packaged_files"].items():
        k = int(name)
        check = checks.get(k)
        if check and check["median_abs"] <= 0.001 and check["max_abs"] <= 0.006:
            accepted.append(k)
            if publish:
                path = staging / filename
                dest = CACHE / "aoti" / path.name
                dest.parent.mkdir(exist_ok=True)
                os.replace(path, dest)
    report = {"checks": checks, "accepted_buckets": accepted, "published": publish, "read": receipt}
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not accepted or any(p["median_abs"] > 0.001 or p["max_abs"] > 0.006 for p in checks.values()):
        raise ValueError("the reader did not pass the paired fread comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("sample", "build", "verify"))
    parser.add_argument("--source", type=Path, default=RUN.parent / "holdout_bucket")
    parser.add_argument("--out", type=Path, default=DEFAULT / "treatment")
    parser.add_argument("--staging", type=Path, default=DEFAULT / "raw_packages")
    parser.add_argument("--baseline", type=Path, default=DEFAULT / "baseline/ll_0.npz")
    parser.add_argument("--per-bucket", type=int, default=48)
    parser.add_argument("--bucket", type=int, action="append", choices=range(len(fdata.SHAPES)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--publish", action="store_true", help="publish each executable that passes paired parity"
    )
    args = parser.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    with usage.Scope(whole=True) as scope:
        if args.operation == "sample":
            sample(args.source, args.out, args.per_bucket)
        elif args.operation == "build":
            build(args.staging, args.bucket or range(len(fdata.SHAPES)))
        else:
            verify(args.out, args.baseline, args.staging, args.workers, args.publish)
    print(json.dumps(scope.report()))


if __name__ == "__main__":
    main()
