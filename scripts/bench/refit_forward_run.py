"""Fit the guarded forward stack and refit the full W1 stage-two ensemble."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from casmi.forward.refit import lease_command
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_evidence_run import (
    FORWARD_JOB,
    FORWARD_SCORE,
    REFIT_PRIORITY,
    ROOT,
    follow,
    scoped,
    stage,
    submission,
)

TERMINAL = {"completed", "culled"}


def booked(path: Path, argv: list[str]) -> int:
    if path.exists():
        return json.loads(path.read_text())["job"]
    job = int(json.loads(subprocess.check_output(argv, cwd=ROOT, text=True))["id"])
    receipt.write(path, {"job": job})
    return job


def fit_forward(a, history: Path) -> float:
    status = a.run / "run_state.json"
    total = 0.0
    number = 0
    while True:
        number += 1
        record = history / f"fit-{number:03d}.json"
        state = json.loads(status.read_text()) if status.exists() else {"status": "new", "step": 0}
        if record.exists():
            saved = json.loads(record.read_text())
            if "leased_gpu_s" in saved:
                if not saved["valid"]:
                    raise RuntimeError(f"forward lease {saved['job']} requires diagnosis")
                total += saved["leased_gpu_s"]
                continue
        elif state["status"] in TERMINAL:
            break
        elif total >= a.fit_budget * 60:
            raise RuntimeError(f"forward fitting reached its review threshold at {total / 60:.2f} GPU-min")
        job = booked(record, lease_command(a.prepared, a.run, number, REFIT_PRIORITY, a.resident))
        follow(job)
        resource = a.run / "leases" / f"{number:03d}.json"
        after = json.loads(status.read_text()) if status.exists() else {}
        valid = resource.is_file() and after.get("status") in (TERMINAL | {"paused"})
        measured = lease_receipt(job)
        receipt.write(record, measured | {"valid": valid, "state": after})
        total += measured["leased_gpu_s"]
        if not valid:
            raise RuntimeError(f"forward lease {job} has no durable pause or terminal checkpoint receipt")
    if not (a.run / "best.pt").is_file():
        raise ValueError("the forward outcome did not select a best checkpoint")
    return total


def donor_phase(a, history: Path, phase: str, output: Path, limit: int, common: list) -> float:
    record = history / f"{phase}.json"
    if output.exists() and record.exists():
        previous = json.loads(record.read_text())
        if "leased_gpu_s" in previous:
            return previous["leased_gpu_s"]
    if output.exists() and not record.exists():
        raise ValueError("the signed donor forward phase has no lease receipt")
    if limit > 900:
        raise ValueError(f"{phase} needs a bounded forward stage smaller than its current plan")
    name = f"casmi-bench-clean-forward-{phase}"
    shortlist = receipt.file_digest(a.work / "fit-guided/shortlist.parquet")["sha256"]
    model = receipt.file_digest(a.run / "best.pt")["sha256"]
    command = scoped("scripts.bench.refit_forward_scores", phase, *common, gpu=True, **FORWARD_SCORE)
    args = submission(f"{name}-{shortlist[:16]}-{model[:16]}", name, limit, command, **FORWARD_JOB)
    job = booked(record, args)
    if not output.exists():
        result = follow(job)
        raw = a.work / "forward-peaks/peaks/complete.json"
        if phase == "peaks" and not output.exists() and raw.is_file():
            recovery = scoped("scripts.bench.refit_forward_scores", phase, *common)
            subprocess.run(["env", "CUDA_VISIBLE_DEVICES=", *recovery], cwd=ROOT, check=True)
        if not output.exists():
            result.check_returncode()
            raise RuntimeError(f"{phase} exited without its signed output")
    measured = lease_receipt(job)
    receipt.write(record, measured)
    return measured["leased_gpu_s"]


def run(a, history: Path) -> None:
    budget = json.loads((a.work / "inverse-driven-cost.json").read_text())
    if budget["total_gpu_s"] > 73 * 60 * 1.25 or budget["total_cpu_s"] > 15 * 3600 * 1.25:
        raise ValueError("the inverse-driven refit exceeded the approved band by more than 25%")
    history.mkdir(exist_ok=True)
    common = ["--work", a.work, "--data", a.data, "--prepared", a.prepared, "--model-run", a.run, "--workers", a.workers]
    warm = a.work / "forward-warm"
    pack = ["--max-pack-gib", a.max_pack_gib, "--min-free-gb", a.min_free_gb]
    stage(scoped("scripts.bench.refit_forward_scores", "warm", *common, *pack), warm)
    # The staged pack (warm/native/blocks) is scratch of about 100 GB: it is removed once peaks has read it, and on
    # any failure before that the whole warm stage goes with it (a rerun stages it again).
    try:
        packed = json.loads((warm / "manifest.json").read_text())["native"]
        cap = round(48 + 1.4 * packed["blocks"])
        if cap > 900:
            raise ValueError("the forward donor export needs more than a 15-minute lease at current pack rates")
        costs = {"fit": fit_forward(a, history)}
        costs["peaks"] = donor_phase(a, history, "peaks", a.work / "forward-peaks/manifest.json", cap, common)
    except BaseException:
        if not (a.work / "forward-peaks/manifest.json").exists():
            shutil.rmtree(warm, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(warm / "native/blocks", ignore_errors=True)
    costs["readout"] = donor_phase(a, history, "readout", a.work / "forward-scores/manifest.json", 180, common)
    stage(scoped("scripts.bench.refit_rank", "fit-stage2", "--data", a.data, "--work", a.work, "--workers", 4,
                 memory_max="12G"),
          a.work / "fit-stage2")
    receipt.write(a.work / "full-w1-cost.json", {"inverse_driven": budget, "forward_gpu_s": costs,
                                                "total_gpu_s": budget["total_gpu_s"] + sum(costs.values())})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work", "prepared", "run"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    p.add_argument("--fit-budget", type=float, default=32.5, help="forward fit review threshold in leased GPU-minutes")
    p.add_argument("--fit-only", action="store_true", help="prepare the selected guarded forward checkpoint")
    p.add_argument("--fit-history", type=Path, help="reuse the existing guarded forward lease receipts")
    p.add_argument("--resident", type=Path, help="signed compact forward inputs for on-device expansion")
    p.add_argument("--max-pack-gib", type=int, default=96, help="the warm stage's scratch pack budget")
    p.add_argument("--min-free-gb", type=int, default=150, help="disk the scratch pack must leave free")
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    history = a.fit_history or a.work / ("forward-resident-leases" if a.resident is not None else "forward-leases")
    with locked(history / "controller.lock"):
        if a.fit_only:
            history.mkdir(parents=True, exist_ok=True)
            leased = fit_forward(a, history)
            receipt.write(history / "complete.json", {
                "inputs": receipt.file_digest(a.prepared / "manifest.json"),
                "checkpoint": receipt.file_digest(a.run / "best.pt"),
                "run": str(a.run),
                "status": json.loads((a.run / "run_state.json").read_text()),
                "leased_gpu_s": leased,
            })
        else:
            run(a, history)


if __name__ == "__main__":
    main()
