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
    LIVE,
    REFIT_PRIORITY,
    ROOT,
    exit_on_sigterm,
    follow,
    scoped,
    stage,
    submission,
)

TERMINAL = {"completed", "culled"}
# Streamed peaks run in PEAK_LEASES GPU leases of at most 15 minutes, each a contiguous slice of the shuffled blocks.
# A lease's limit is its setup (checkpoint, stores, the live plan) plus its blocks at the measured rate.
PEAK_LEASES = 2
PEAK_SETUP_S, PEAK_BLOCK_S = 48, 1.4
# A recovery lease re-signs a complete export (reuse, the host binding's hashes): no scoring.
RECOVER_S = 300
# A streamed lease's host side: the scorer and LOADER_WORKERS collation workers. MEASURED BELOW (measure.py).
LOADER_WORKERS = 4
STREAM_SCORE = {"memory_max": "4G", "vram": FORWARD_SCORE["vram"]}
STREAM_JOB = FORWARD_JOB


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


def donor_phase(a, history: Path, phase: str, done, limit: int, common: list, *, key: str | None = None,
                extra: tuple = (), job: dict = FORWARD_JOB, score: dict = FORWARD_SCORE,
                recover: bool = False) -> float:
    """One signed donor phase as an mlq GPU lease, receipted under `history/{key}.json`. `done()` says whether the
    phase's output exists; `recover` re-signs a complete peak export on the CPU when the lease died after it."""
    key = key or phase
    record = history / f"{key}.json"
    if done() and record.exists():
        previous = json.loads(record.read_text())
        if "leased_gpu_s" in previous:
            return previous["leased_gpu_s"]
    if done() and not record.exists():
        raise ValueError("the signed donor forward phase has no lease receipt")
    if limit > 900:
        raise ValueError(f"{key} needs a bounded forward stage smaller than its current plan")
    name = f"casmi-bench-clean-forward-{key}"
    shortlist = receipt.file_digest(a.work / "fit-guided/shortlist.parquet")["sha256"]
    model = receipt.file_digest(a.run / "best.pt")["sha256"]
    attempt = len(list(history.glob(f"{key}.failed-*.json")))
    command = scoped("scripts.bench.refit_forward_scores", phase, *common, *extra, gpu=True, **score)
    args = submission(f"{name}-{shortlist[:16]}-{model[:16]}" + (f"-retry{attempt}" if attempt else ""), name, limit,
                      command, **job)
    number = booked(record, args)
    if not done():
        result = follow(number)
        raw = a.work / "forward-peaks/peaks/complete.json"
        if recover and not done() and raw.is_file():
            # The export is complete and its manifest is not: re-sign it from the reused export. Its bindings name
            # the GPU, so this is a short GPU lease of its own, not a CPU pass.
            again = submission(f"{name}-{shortlist[:16]}-{model[:16]}-recover{attempt}", f"{name}-recover",
                               RECOVER_S, command, **job)
            follow(booked(history / f"{key}-recover{attempt}.json", again))
        if not done():
            result.check_returncode()
            raise RuntimeError(f"{key} exited without its signed output")
    measured = lease_receipt(number)
    receipt.write(record, measured)
    return measured["leased_gpu_s"]


def lease_done(work: Path, k: int) -> bool:
    """Lease k's slice is in the export: the final manifest exists, or the `.partial` export records k as done."""
    if (work / "forward-peaks/manifest.json").is_file():
        return True
    started = work / "forward-peaks/peaks.partial/started.json"
    return started.is_file() and k in json.loads(started.read_text()).get("done", [])


def job_live(record: Path) -> bool:
    """The receipted mlq job may still run (or be admitted): its files are not ours to remove."""
    if not record.is_file():
        return False
    shown = subprocess.run(["mlq", "show", str(json.loads(record.read_text())["job"]), "--json"],
                           capture_output=True, text=True, check=False)
    return shown.returncode != 0 or json.loads(shown.stdout)["state"] in LIVE


def reconcile_leases(work: Path, history: Path) -> None:
    """Before the lease loop, settle what an earlier run left. Nothing is touched while a receipted lease job may
    still run (the loop follows it). A `.partial` whose record is unreadable or marks a lease running was left by a
    lease that died part way: it is removed and every lease receipt set aside, so the export starts again. A lease
    whose job ended without its slice has its receipt (and its successors') set aside, so it is submitted again."""
    records = [history / f"peaks-{k}.json" for k in range(PEAK_LEASES)]
    if (work / "forward-peaks/manifest.json").is_file() or any(map(job_live, records)):
        return
    partial = work / "forward-peaks/peaks.partial"
    try:
        started = json.loads((partial / "started.json").read_text()) if partial.exists() else {"running": None}
    except (FileNotFoundError, json.JSONDecodeError):
        started = {"running": "unknown"}
    if started.get("running") is not None:
        shutil.rmtree(partial)
        first = 0
    else:
        first = next((k for k in range(PEAK_LEASES) if not lease_done(work, k)), PEAK_LEASES)
    for record in records[first:]:
        if record.is_file():
            job = json.loads(record.read_text())["job"]
            record.rename(record.with_name(f"{record.stem}.failed-{job}.json"))


def stream_peaks(a, history: Path, native: dict, common: list) -> float:
    """The streamed export as PEAK_LEASES leases in order, each a slice of the plan's blocks. A lease's limit is
    its setup (PEAK_SETUP_S, plus the warm stage's measured plan, which every lease repeats) and its blocks."""
    reconcile_leases(a.work, history)
    blocks, total = native["blocks"], 0.0
    for k in range(PEAK_LEASES):
        size = (k + 1) * blocks // PEAK_LEASES - k * blocks // PEAK_LEASES
        final = k == PEAK_LEASES - 1
        done = ((lambda: (a.work / "forward-peaks/manifest.json").is_file()) if final
                else (lambda k=k: lease_done(a.work, k)))
        limit = round(PEAK_SETUP_S + native["plan_s"] + PEAK_BLOCK_S * size)
        total += donor_phase(a, history, "peaks", done, limit, common, key=f"peaks-{k}", recover=final,
                             job=STREAM_JOB, score=STREAM_SCORE,
                             extra=("--lease", f"{k}/{PEAK_LEASES}", "--loader-workers", LOADER_WORKERS))
    return total


def run(a, history: Path) -> None:
    budget = json.loads((a.work / "inverse-driven-cost.json").read_text())
    if budget["total_gpu_s"] > 73 * 60 * 1.25 or budget["total_cpu_s"] > 15 * 3600 * 1.25:
        raise ValueError("the inverse-driven refit exceeded the approved band by more than 25%")
    history.mkdir(exist_ok=True)
    common = ["--work", a.work, "--data", a.data, "--prepared", a.prepared, "--model-run", a.run, "--workers", a.workers]
    warm = a.work / "forward-warm"
    pack = ["--stage", "--max-pack-gib", a.max_pack_gib, "--min-free-gb", a.min_free_gb] if a.stage else []
    stage(scoped("scripts.bench.refit_forward_scores", "warm", *common, *pack), warm)
    native = json.loads((warm / "manifest.json").read_text())["native"]
    peaks_done = (a.work / "forward-peaks/manifest.json").is_file
    if native["mode"] == "stream":
        costs = {"fit": fit_forward(a, history), "peaks": stream_peaks(a, history, native, common)}
    else:
        # The staged pack (warm/native/blocks) is scratch of about 100 GB: it is removed once peaks has read it, and
        # on any failure before that the whole warm stage goes with it (a rerun stages it again). Never while the
        # peaks job may still read it: a driver stopped mid-lease leaves the pack for its rerun to follow.
        try:
            cap = round(PEAK_SETUP_S + PEAK_BLOCK_S * native["blocks"])
            if cap > 900:
                raise ValueError("the staged forward export needs more than a 15-minute lease; stream it in leases")
            costs = {"fit": fit_forward(a, history)}
            costs["peaks"] = donor_phase(a, history, "peaks", peaks_done, cap, common, recover=True)
        except BaseException:
            if not peaks_done() and not job_live(history / "peaks.json"):
                shutil.rmtree(warm, ignore_errors=True)
            raise
        finally:
            if not job_live(history / "peaks.json"):
                shutil.rmtree(warm / "native/blocks", ignore_errors=True)
    costs["readout"] = donor_phase(a, history, "readout", (a.work / "forward-scores/manifest.json").is_file, 180, common)
    stage(scoped("scripts.bench.refit_rank", "fit-stage2", "--data", a.data, "--work", a.work, "--workers", 4,
                 memory_max="12G"),
          a.work / "fit-stage2")
    receipt.write(a.work / "full-w1-cost.json", {"inverse_driven": budget, "forward_gpu_s": costs,
                                                "total_gpu_s": budget["total_gpu_s"] + sum(costs.values())})


def main() -> None:
    exit_on_sigterm()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work", "prepared", "run"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    p.add_argument("--fit-budget", type=float, default=32.5, help="forward fit review threshold in leased GPU-minutes")
    p.add_argument("--fit-only", action="store_true", help="prepare the selected guarded forward checkpoint")
    p.add_argument("--fit-history", type=Path, help="reuse the existing guarded forward lease receipts")
    p.add_argument("--resident", type=Path, help="signed compact forward inputs for on-device expansion")
    p.add_argument("--stage", action="store_true", help="stage the packed peaks input on disk (about 100 GB for the "
                   "donor roster) and read it in one lease, instead of streaming it in PEAK_LEASES leases")
    p.add_argument("--max-pack-gib", type=int, default=96, help="--stage: the scratch pack budget")
    p.add_argument("--min-free-gb", type=int, default=150, help="--stage: disk the scratch pack must leave free")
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
