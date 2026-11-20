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
    "prepare", "bind-base", "pack-base", "inverse-base", "guide", "bind-guided", "pack-guided", "inverse-guided",
    "shortlist", "stage2", "writer", "issue", "compare",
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
            subprocess.run(["mlq", "release", str(job)], check=True)
        if state in ("held", "queued", "running", "succeeded"):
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
        return round(65 + 210e-6 * scans * 500)
    if phase == "writer":
        return round(105 + 1.0 * owners)
    return None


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
    for phase in PHASES:
        current = work / phase / "complete.json"
        if current.exists():
            signed = read(current)
            receipts.append({"phase": phase, "metrics": signed["metrics"], "scope": signed["scope"], "existing": True})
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
            subprocess.run(["mlq", "follow", str(job)], check=True)
        if not current.exists():
            raise RuntimeError(f"{phase} did not publish its signed receipt")
        signed = read(current)
        row = {"phase": phase, "metrics": signed["metrics"], "scope": signed["scope"], "elapsed_s": time.monotonic() - started}
        if job is not None:
            saved = json.loads(subprocess.check_output(["mlq", "show", str(job), "--json"]))
            row["job"] = job
            row["leased_gpu_s"] = sum(
                attempt["finishedAt"] - attempt["createdAt"] for attempt in saved["attempts"] if "finishedAt" in attempt
            ) / 1000
        receipts.append(row)
        write(work / "phase-costs.json", {"arm": arm, "start": start, "stop": stop, "scans": scans, "stages": receipts})
        if phase in ("inverse-base", "inverse-guided"):
            payload = work / phase.replace("inverse-", "pack-") / "blocks"
            if payload.is_dir():
                shutil.rmtree(payload)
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
