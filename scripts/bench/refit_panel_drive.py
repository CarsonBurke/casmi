"""Drive one guard-clean held-panel tranche through the staged W1 replay."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_evidence_run import (
    FORWARD_SCORE,
    GPU_PARALLEL,
    REFIT_PRIORITY,
    ROOT,
    read_part,
    scoped,
    stage,
)


def panel_cpu(a, work: Path, phase: str, *extra) -> None:
    signed = work / phase / "complete.json"
    if signed.is_file():
        previous = json.loads(signed.read_text())
        if (previous["phase"] != phase or previous["query_range"] != [a.start, a.stop] or
                ("development" in previous) != a.development):
            raise ValueError(f"{signed} addresses a different query selection")
        return
    runtime = a.data / "tmp/bench_20261120/incumbent/runtime-w1/src"
    command = scoped("scripts.bench.refit_panel_cpu")
    command[command.index(f"PYTHONPATH={ROOT / 'src'}:{ROOT}")] = f"PYTHONPATH={runtime}:{ROOT}"
    command[-2:] = [str(ROOT / "scripts/bench/refit_panel_cpu.py")]
    argv = [phase, "--data", a.data, "--work", work, "--arm", a.arm, "--start", a.start, "--stop", a.stop,
            "--workers", a.workers, "--rankers", a.rankers, "--reference", a.reference, "--hits", a.hits, *extra]
    if a.development:
        argv.append("--development")
    subprocess.run([*command, *map(str, argv)], cwd=ROOT, check=True)


def inverse(a, phase: str, roster: Path) -> float:
    work = a.work / "inverse-work" / phase
    out = a.work / phase
    if (out / "complete.json").is_file():
        panel_cpu(a, a.work, phase)
        charges = json.loads((work / "cost.json").read_text())
        return charges["leased_gpu_s"]
    queries = a.work / "prepare/queries.parquet"
    spectra = a.data / "bench" / a.arm / "input-v1/input/spectra_store"
    extra = ["--data", a.data, "--roster", roster, "--donors", queries, "--spectra", spectra]
    plan_path = work / "plan"
    (work / "leases").mkdir(parents=True, exist_ok=True)
    stage(scoped("scripts.bench.refit_inverse_scores", "plan", *extra, "--out", plan_path), plan_path)
    spec = json.loads((plan_path / "manifest.json").read_text())
    total = 0.0
    for i, part in enumerate(spec["parts"]):
        serial = f"{i:04d}"
        pack, target = work / "packs" / serial, work / "inverse-scores" / serial
        if not (target / "manifest.json").is_file():
            settings = {"source": a.prepared_fit / "runtime/src", "memory_max": "4G"} if a.prepared_fit else {}
            stage(scoped("scripts.bench.refit_inverse_scores", "pack", *extra, "--plan", plan_path, "--part", i,
                         "--recipe", a.inverse_recipe, "--workers", 1, "--out", pack,
                         "--compact-cache-reads", **settings), pack)
        label = f"{a.arm}-{a.start:05d}-{phase.removeprefix('inverse-')}"
        measured = read_part(a.data, work, part, i, pack, target, a.inverse_weights, spectra, label,
                             prepared_fit=a.prepared_fit)
        total += measured["leased_gpu_s"]
    receipt.write(work / "cost.json", {"leased_gpu_s": total, "parts": len(spec["parts"])})
    panel_cpu(a, a.work, phase, "--plan", plan_path, "--inverse-parts", work / "inverse-scores")
    return total


def ready(a) -> float:
    panel_cpu(a, a.work, "prepare")
    panel_cpu(a, a.work, "base-cpu")
    total = inverse(a, "inverse-base", a.work / "prepare/pool.parquet")
    panel_cpu(a, a.work, "guide")
    total += inverse(a, "inverse-guided", a.work / "guide/new.parquet")
    panel_cpu(a, a.work, "shortlist")
    return total


def view(a, read_forward: bool) -> Path:
    target = a.work / ("with-f" if read_forward else "no-f")
    target.mkdir(exist_ok=True)
    for phase in ("prepare", "base-cpu", "guide", "inverse-base", "inverse-guided", "shortlist"):
        destination = target / phase
        if not destination.is_symlink():
            destination.symlink_to(a.work / phase, target_is_directory=True)
    return target


def outputs(a, read_forward: bool) -> None:
    target = view(a, read_forward)
    if read_forward:
        binding = {
            "checkpoint": receipt.file_digest(a.forward_weights),
            "forward_scores": receipt.file_digest(a.rankers / "forward-scores/manifest.json"),
            "stage2_fit": receipt.file_digest(a.rankers / "fit-stage2/manifest.json"),
        }
        manifest = target / "forward-inputs.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != binding:
                raise ValueError("the forward replay belongs to different scored weights or fitted rankers")
        else:
            receipt.write(manifest, binding)
        forward(a, target)
    panel_cpu(a, target, "rank-stage2", *(("--forward",) if read_forward else ()))
    panel_cpu(a, target, "issue")
    panel_cpu(a, target, "compare")


def forward(a, work: Path) -> None:
    opts = ["--data", a.data, "--arm", a.arm, "--work", work, "--rankers", a.rankers,
            "--checkpoint", a.forward_weights, "--workers", a.workers]
    packed = work / "pack-forward/complete.json"
    if not packed.is_file():
        subprocess.run(scoped("scripts.bench.refit_panel_forward", "pack-forward", *opts), cwd=ROOT, check=True)
    staged = json.loads(packed.read_text())["native"]
    forecast = {"stage2": round(45 + 1.55 * staged["blocks"]),
                "readout": round(45 + 80e-6 * staged["packed_acquisitions"])}
    uid = os.getuid()
    origins = receipt.file_digest(a.rankers / "forward-scores/manifest.json")["sha256"]
    shortlist = receipt.file_digest(work / "shortlist/complete.json")["sha256"]
    for phase, limit in forecast.items():
        if limit > 900:
            raise ValueError(f"{phase} requires smaller held-panel tranches")
        output = work / phase / "complete.json"
        booked = work / f"{phase}-gpu.json"
        if output.is_file() and not booked.is_file():
            raise ValueError(f"{phase} output lacks a corresponding held-panel GPU lease receipt")
        if output.is_file() and booked.is_file() and "leased_gpu_s" in json.loads(booked.read_text()):
            continue
        command = scoped("scripts.bench.refit_panel_forward", phase, *opts, gpu=True, **FORWARD_SCORE)
        if booked.exists():
            job = json.loads(booked.read_text())["job"]
        else:
            label = f"casmi-bench-clean-{a.arm}-{a.start:05d}-{phase}"
            call = ["mlq", "--idempotency-key", f"{label}-{shortlist[:16]}-{origins[:16]}", "submit", "--json",
                    "--name", label, "--priority", str(REFIT_PRIORITY), "--max-parallel-runs", str(GPU_PARALLEL), "--cwd", str(ROOT),
                    "--time-limit", f"{limit}s", "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                    "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", "--", *command]
            job = int(json.loads(subprocess.check_output(call, text=True))["id"])
            receipt.write(booked, {"job": job, "limit_s": limit})
        if not output.is_file():
            finished = subprocess.run(["mlq", "follow", str(job)], check=False)
            raw = work / "stage2/peaks/complete.json"
            if not output.is_file() and phase == "stage2" and raw.is_file():
                recovery = scoped("scripts.bench.refit_panel_forward", phase, *opts)
                subprocess.run(["env", "CUDA_VISIBLE_DEVICES=", *recovery], cwd=ROOT, check=True)
            if not output.is_file():
                finished.check_returncode()
                raise RuntimeError(f"held-panel lease {job} did not publish {phase}")
        receipt.write(booked, {"limit_s": limit, **lease_receipt(job)})
        if phase == "stage2":
            shutil.rmtree(work / "pack-forward/native/blocks", ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=("enveda-series", "np-series"))
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--stop", required=True, type=int)
    p.add_argument("--mode", default="no-f", choices=("no-f", "shortlist", "with-f"))
    for name in ("data", "work", "rankers", "inverse-weights", "inverse-recipe", "reference", "hits"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--forward-weights", type=Path)
    p.add_argument("--prepared-fit", type=Path, help="score with the fit’s sealed source")
    p.add_argument("--development", action="store_true", help="read only signed development bags within the native range")
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 2000:
        p.error("give a native range in 0..2000")
    if a.mode == "with-f" and a.forward_weights is None:
        p.error("give the selected forward checkpoint for the full panel read")
    for name, path in vars(a).items():
        if isinstance(path, Path):
            setattr(a, name, path.resolve())
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    a.work.mkdir(parents=True, exist_ok=True, mode=0o700)
    if a.work.stat().st_mode & 0o077:
        p.error("the raw held-panel work directory must be private to the evaluator")
    confirmation = a.data / "bench/series-guard/confirmation-v1/manifest.json"
    with locked(a.work / "controller.lock"):
        binding = {"arm": a.arm, "range": [a.start, a.stop], "inverse": receipt.file_digest(a.inverse_weights),
                   "recipe": receipt.file_digest(a.inverse_recipe), "models": str(a.rankers),
                   "reference": receipt.file_digest(a.reference / "manifest.json"),
                   "analog_hits": receipt.file_digest(a.hits / "manifest.json"),
                   "confirmation": receipt.file_digest(confirmation),
                   "donor_freeze": receipt.file_digest(a.rankers / "freeze/manifest.json"),
                   "base_fit": receipt.file_digest(a.rankers / "fit-base/manifest.json"),
                   "guided_fit": receipt.file_digest(a.rankers / "fit-guided/manifest.json")}
        if a.prepared_fit is not None:
            binding["inverse_runtime"] = receipt.file_digest(a.prepared_fit / "manifest.json")
        if a.development:
            binding["development"] = True
        manifest = a.work / "controller-inputs.json"
        if manifest.exists() and json.loads(manifest.read_text()) != binding:
            raise ValueError("this held-panel work directory belongs to different weights or bags")
        if not manifest.exists():
            receipt.write(manifest, binding)
        charge = ready(a)
        if a.mode == "shortlist":
            view(a, True)
        else:
            outputs(a, a.mode == "with-f")
        receipt.write(a.work / f"{a.mode}-cost.json", {"inverse_gpu_s": charge, "native_range": [a.start, a.stop]})


if __name__ == "__main__":
    main()
