"""Carry a production tranche through CPU/GPU boundaries and record actual leases."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from casmi.queries import read_queries
from casmi.receipt import write

LAUNCH = Path(__file__).with_name("incumbent_run.sh")
PHASES = (
    "prepare", "bind-base", "pack-base", "base-cpu", "inverse-base", "guide", "bind-guided", "pack-guided", "inverse-guided",
    "shortlist", "pack-forward", "stage2", "readout-pack", "readout", "rank-stage2",
    "writer-pack", "writer-read", "writer-read-post", "writer-decode", "writer-written-pack", "writer-written-read",
    "writer-written-post", "writer", "issue", "compare", "catalogue-q",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def pending(arm: str, start: int, stop: int, phase: str, root: Path) -> int | None:
    ledger = root / "gpu-leases.json"
    if not ledger.exists():
        return None
    name = f"casmi-bench-{arm}-{start:05d}-{stop:05d}-{phase}"
    for record in reversed(read(ledger)["jobs"]):
        if record["stage"] != name:
            continue
        job = int(record["job"])
        state = json.loads(subprocess.check_output(["mlq", "show", str(job), "--json"]))["state"]
        if state == "held":
            raise RuntimeError(f"incumbent lease {job} is held by the scheduler")
        if state in ("queued", "running", "succeeded"):
            return job
    return None


def limit(phase: str, work: Path, owners: int, scans: int) -> int | None:
    if phase == "inverse-base":
        pairs = read(work / "prepare/complete.json")["metrics"]["candidate_scan_pairs"]
        return round(75 + 12e-6 * pairs)
    if phase == "inverse-guided":
        pairs = read(work / "guide/complete.json")["metrics"]["new_candidate_scan_pairs"]
        return round(50 + 12e-6 * pairs)
    if phase == "stage2":
        batches = read(work / "pack-forward/complete.json")["metrics"]["blocks"]
        return round(max(65 + 210e-6 * scans * 500, 29 + 1.35 * batches))
    if phase == "readout":
        return round(45 + 80e-6 * scans * 500)
    if phase == "writer-read":
        batches = read(work / "writer-pack/complete.json")["metrics"]["teacher"]["blocks"]
        return round(55 + .7 * batches)
    if phase == "writer-decode":
        eligible = read(work / "writer-pack/complete.json")["metrics"]["generation_queries"]
        return round(60 + .85 * eligible)
    if phase == "writer-written-read":
        rows = read(work / "writer-written-pack/complete.json")["metrics"]["teacher"]["readable"]
        return round(45 + .0015 * rows)
    return None


def clean_payload(work: Path, phase: str) -> None:
    packs = {"inverse-base": ("pack-base", "blocks"), "inverse-guided": ("pack-guided", "blocks"),
             "stage2": ("pack-forward", "blocks"), "writer-read": ("writer-pack", "teacher"),
             "writer-written-read": ("writer-written-pack", "teacher")}
    if phase in packs:
        parent, name = packs[phase]
        payload = work / parent / name
        if payload.is_dir():
            shutil.rmtree(payload)


def lease_receipt(job: int) -> dict:
    saved = json.loads(subprocess.check_output(["mlq", "show", str(job), "--json"]))
    seconds = sum(attempt["finishedAt"] - attempt["createdAt"] for attempt in saved["attempts"] if "finishedAt" in attempt) / 1000
    # mlq's measured peaks over the attempts (absent for jobs from before it measured them)
    used = [attempt.get("resources", {}).get("usage", {}) for attempt in saved["attempts"]]
    peaks = {f"{name}_peak_bytes": max((u[key] for u in used if key in u), default=None)
             for name, key in (("anon", "anonPeak"), ("memory", "memoryPeak"))}
    return {"job": job, "job_state": saved["state"], "leased_gpu_s": seconds, **peaks}


def run(arm: str, start: int, stop: int, data: Path, prepare_scope: str | None) -> None:
    work = data / f"tmp/bench_20261120/incumbent/{arm}/{start:05d}-{stop:05d}"
    test = data / f"bench/{arm}/input-v1/input"
    q = read_queries(test / "queries.parquet").sort("qid").slice(start, stop - start)
    scans = int(q["spectra"].list.len().sum())
    work.mkdir(parents=True, exist_ok=True)
    if prepare_scope:
        while not (work / "prepare/complete.json").is_file():
            active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", prepare_scope], check=False)
            if active.returncode:
                raise RuntimeError("the already active CPU prepare ended without a signed output")
            time.sleep(10)
    receipts = []
    phase_costs = work / "phase-costs.json"
    previous = {row["phase"]: row for row in read(phase_costs)["stages"]} if phase_costs.exists() else {}
    for phase in PHASES:
        if phase == "base-cpu" and (work / "guide/complete.json").is_file() and not (work / phase).exists():
            continue
        current = work / phase / "complete.json"
        if current.exists():
            signed = read(current)
            row = previous.get(phase, {"phase": phase, "metrics": signed["metrics"], "scope": signed["scope"], "existing": True})
            ledger = work.parent.parent / "gpu-leases.json"
            if "job" not in row and ledger.is_file():
                name = f"casmi-bench-{arm}-{start:05d}-{stop:05d}-{phase}"
                job = next((record["job"] for record in reversed(read(ledger)["jobs"]) if record["stage"] == name), None)
                if job is not None:
                    row.update(lease_receipt(job))
            receipts.append(row)
            clean_payload(work, phase)
            continue
        bound = limit(phase, work, stop - start, scans)
        argv = ["bash", str(LAUNCH), arm, str(start), str(stop), phase]
        started = time.monotonic()
        job = None
        if bound is None:
            subprocess.run(argv, check=True)
        else:
            if bound > 900:
                raise ValueError(f"{phase} projects above the 15-minute maximum; use a smaller tranche")
            job = pending(arm, start, stop, phase, work.parent.parent)
            if job is None:
                submitted = subprocess.check_output([*argv, str(bound)], text=True)
                print(submitted, end="", flush=True)
                job = int(re.search(r"submitted job (\d+)", submitted)[1])
            followed = subprocess.run(["mlq", "follow", str(job)], check=False)
            if followed.returncode and not current.is_file():
                followed.check_returncode()
        if not current.exists():
            raise RuntimeError(f"{phase} did not publish its signed receipt")
        signed = read(current)
        row = {"phase": phase, "metrics": signed["metrics"], "scope": signed["scope"], "elapsed_s": time.monotonic() - started}
        if job is not None:
            row.update(lease_receipt(job))
        receipts.append(row)
        write(phase_costs, {"arm": arm, "start": start, "stop": stop, "scans": scans, "stages": receipts})
        clean_payload(work, phase)
    print(json.dumps(receipts, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--arm", choices=("enveda-series", "np-series"), required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--prepare-scope")
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 2000:
        p.error("tranche must lie in the signed population")
    run(a.arm, a.start, a.stop, a.data.resolve(), a.prepare_scope)


if __name__ == "__main__":
    main()
