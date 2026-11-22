"""Run the guard-bound inverse fit in durable, capped GPU leases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from casmi import receipt, usage
from casmi.cache import locked
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_evidence_run import COMPILER_ENV, REFIT_PRIORITY, scoped
from scripts.bench.refit_inverse import check_prepared

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"completed", "culled"}
STAGED_START = re.compile(r"staged inverse inputs \[(\d+), (\d+)\) ([0-9a-f]{64})")
STAGED_EXTEND = re.compile(r"extended staged inverse inputs to (\d+) ([0-9a-f]{64})")


def status(run: Path) -> dict:
    path = run / "run_state.json"
    return json.loads(path.read_text()) if path.is_file() else {"status": "new", "step": 0}


def run_slice(prepared: Path, out: Path) -> None:
    with usage.Scope(whole=True) as scope:
        code = subprocess.run([sys.executable, "-m", "scripts.bench.refit_inverse", "train",
                               "--prepared", str(prepared)], cwd=ROOT, check=False,
                               env=os.environ | COMPILER_ENV).returncode
    receipt.write(out, {"exit": code, "scope": scope.report()})
    raise SystemExit(code)


def staged_lease_inputs(spool: Path, admitted: dict, log: str, start: int, stop: int) -> dict:
    """Bind the actual trainer prefixes to their immutable producer snapshots."""
    actual = []
    spool_start = None
    for line in log.splitlines():
        if match := STAGED_START.fullmatch(line):
            if actual:
                raise ValueError("multiple staged input starts for one inverse lease")
            first, boundary, digest = match.groups()
            spool_start = int(first)
            if spool_start > start:
                raise ValueError("the staged lease skipped its next durable update")
            actual.append({"stop_step": int(boundary), "sha256": digest})
        elif match := STAGED_EXTEND.fullmatch(line):
            if not actual:
                raise ValueError("staged extension precedes the lease's starting prefix")
            boundary, digest = match.groups()
            actual.append({"stop_step": int(boundary), "sha256": digest})
    if not actual or not start < actual[0]["stop_step"] or not start < stop <= actual[-1]["stop_step"]:
        raise ValueError("recorded staged prefixes do not cover the lease's updates")
    previous = None
    growing = {"outputs", "chunks", "batch_count", "total_bytes", "stop_step"}
    for i, binding in enumerate([admitted, *actual]):
        path = spool / "snapshots" / f"{binding['stop_step']:08d}.json"
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != binding["sha256"]:
            raise ValueError(f"the inverse spool snapshot changed: {path}")
        snapshot = json.loads(encoded)
        if snapshot["stop_step"] != binding["stop_step"] or snapshot["start_step"] != spool_start:
            raise ValueError(f"the inverse snapshot has the wrong update boundary: {path}")
        if previous is not None:
            smallest_stop = previous["stop_step"] + int(i > 1)
            if (snapshot["stop_step"] < smallest_stop
                    or {k: v for k, v in snapshot.items() if k not in growing}
                    != {k: v for k, v in previous.items() if k not in growing}
                    or snapshot["chunks"][:len(previous["chunks"])] != previous["chunks"]
                    or any(snapshot["outputs"].get(k) != v for k, v in previous["outputs"].items())):
                raise ValueError(f"the inverse spool prefix changed: {path}")
        previous = snapshot
    return {"admitted": admitted, "trainer_prefixes": actual, "start_step": start, "stop_step": stop}


def verify_staged_lease(spool: Path, entry: dict, out: Path) -> None:
    log = subprocess.check_output(["mlq", "logs", str(entry["job"])], text=True)
    actual = staged_lease_inputs(spool, entry["staged"], log, entry["first_step"], entry["progress"]["step"])
    receipt.write(out, {"job": entry["job"], **actual})


def fit(prepared: Path, out: Path, budget: float) -> None:
    signature = receipt.file_digest(prepared / "manifest.json")
    info = check_prepared(prepared, require_whole_source=True)
    run_path = Path(info["run"])
    recipe = json.loads((prepared / "config.json").read_text())
    stage = Path(recipe["staged_batches"]) / "manifest.json" if recipe.get("staged_batches") else None
    out.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    total = 0.0
    i = 0
    while True:
        i += 1
        job_log = out / f"{i:02d}.json"
        measured_path = out / f"{i:02d}-resources.json"
        inputs_path = out / f"{i:02d}-inputs.json"
        if job_log.exists():
            entry = json.loads(job_log.read_text())
            if entry["inputs"] != signature:
                raise ValueError("inverse leases bind different guarded inputs")
            job = entry["job"]
        elif status(run_path)["status"] in TERMINAL:
            break
        else:
            if total >= budget:
                raise RuntimeError(f"fit already used {total / 60:.2f} GPU-min; agreed band requires review")
            limit = min(900, int(budget - total))
            if limit < 600:
                raise RuntimeError("remaining approved GPU budget is shorter than a normal inverse slice")
            name = f"casmi-bench-clean-inverse-{i:02d}"
            previous = status(run_path)
            staged = None
            if stage is not None:
                while True:
                    if stage.is_file():
                        encoded = stage.read_bytes()
                        staged_inputs = json.loads(encoded)
                        if (staged_inputs["prepared"] != info["implementation"]["base"]
                                or staged_inputs["start_step"] > previous["step"]
                                or ("total_steps" in previous and staged_inputs["target_stop_step"] != previous["total_steps"])):
                            raise ValueError("the inverse spool belongs to different native inputs")
                        if staged_inputs["stop_step"] > previous["step"]:
                            staged = {"sha256": hashlib.sha256(encoded).hexdigest(),
                                      "stop_step": staged_inputs["stop_step"]}
                            break
                    time.sleep(5)
            launch = scoped("scripts.bench.refit_inverse_run", "slice", "--prepared", prepared, "--out", measured_path, gpu=True,
                            memory_max="4G", vram=28)  # training: unmeasured under gpuscope, so it runs alone
            command_id = hashlib.sha256(json.dumps(launch).encode()).hexdigest()[:12]
            call = ["mlq", "--idempotency-key", f"{name}-{signature['sha256'][:20]}-{command_id}", "submit", "--json",
                    "--name", name, "--priority", str(REFIT_PRIORITY), "--max-parallel-runs", "1", "--cwd", str(ROOT),
                    "--time-limit", f"{limit}s", "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                    "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", "--", *launch]
            job = int(json.loads(subprocess.check_output(call, text=True))["id"])
            entry = {"inputs": signature, "job": job, "first_step": previous["step"], "limit_s": limit}
            if staged is not None:
                entry["staged"] = staged
            receipt.write(job_log, entry)
        if "leased_gpu_s" in entry:
            if not entry["valid"]:
                raise RuntimeError(f"inverse lease {job} needs diagnosis before resuming")
            if stage is not None and not inputs_path.is_file():
                verify_staged_lease(stage.parent, entry, inputs_path)
            total += entry["leased_gpu_s"]
            continue
        if lease_receipt(job)["job_state"] == "held":
            raise RuntimeError(f"inverse lease {job} is held by the scheduler")
        finished = subprocess.run(["mlq", "follow", str(job)], check=False)
        measured = lease_receipt(job)
        if measured["job_state"] in {"queued", "held", "running"}:
            raise RuntimeError(f"inverse lease {job} is still {measured['job_state']}")
        after = status(run_path)
        total += measured["leased_gpu_s"]
        valid = (measured_path.exists() and after["step"] > entry["first_step"]
                 and after["status"] in ({"paused"} | TERMINAL))
        entry |= measured | {"progress": after, "valid": valid}
        receipt.write(job_log, entry)
        if not valid:
            raise RuntimeError(f"inverse lease {job} exited {finished.returncode} without a complete checkpoint receipt")
        if stage is not None:
            verify_staged_lease(stage.parent, entry, inputs_path)
    if not (run_path / "best.pt").is_file():
        raise FileNotFoundError(f"the inverse fit reached terminal state without selected weights: {run_path}")
    scopes = [json.loads(path.read_text())["scope"] for path in sorted(out.glob("*-resources.json"))]
    receipt.write(out / "complete.json", {"inputs": signature, "checkpoint": receipt.file_digest(run_path / "best.pt"),
                                          "status": status(run_path), "leased_gpu_s": total,
                                          "cpu_s": sum(x["cpu_s"] for x in scopes),
                                          "anon_peak_gb": max(x["anon_peak_gb"] for x in scopes)})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "slice", "verify-inputs"))
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=50.0, help="maximum cumulative leased GPU-minutes")
    a = p.parse_args()
    prepared, out = a.prepared.resolve(), a.out.resolve()
    if a.mode == "slice":
        run_slice(prepared, out)
    elif a.mode == "verify-inputs":
        recipe = json.loads((prepared / "config.json").read_text())
        spool = Path(recipe["staged_batches"])
        for lease in sorted(out.glob("[0-9][0-9].json")):
            entry = json.loads(lease.read_text())
            if entry.get("valid") and "staged" in entry:
                verify_staged_lease(spool, entry, lease.with_name(f"{lease.stem}-inputs.json"))
    else:
        with locked(out / "controller.lock"):
            fit(prepared, out, a.budget * 60)


if __name__ == "__main__":
    main()
