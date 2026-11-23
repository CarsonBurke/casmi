"""Run the guard-bound inverse fit in durable, capped GPU leases.

`verify-inputs` (replaying the signed guarded-w1-whole-source-v2 fit's leases against its staged inverse spool,
`inverse-spool-v1`) lives at git tag `inverse-staged-replay`, the last main commit with staged inverse batches; this
tree's trainer collates its batches on the GPU and proves a fit's inputs per epoch instead (`casmi.input_digest`).
Here the mode refuses and says how to run it from the tag:

    git worktree add .worktrees/inverse-staged-replay inverse-staged-replay
    cd .worktrees/inverse-staged-replay && ln -s ../../data data
    python -m scripts.bench.refit_inverse_run verify-inputs --prepared <prepared> --out <leases>

The signed fit's weights do not depend on this: verify-inputs reads only its receipts, spool snapshots and lease logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from casmi import receipt, usage
from casmi.cache import locked
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_evidence_run import (
    COMPILER_ENV,
    INVERSE_TRAIN_JOB,
    follow,
    scoped,
    submission,
)
from scripts.bench.refit_inverse import check_prepared

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"completed", "culled"}
STAGED_REPLAY_TAG = "inverse-staged-replay"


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


def staged_replay_refusal(prepared: Path, out: Path) -> str:
    """Why this tree cannot replay staged inverse inputs, and how to from the tag that can."""
    return (f"verify-inputs replays staged inverse batches, which this tree no longer has: run it from git tag "
            f"{STAGED_REPLAY_TAG}:\n"
            f"  git worktree add .worktrees/{STAGED_REPLAY_TAG} {STAGED_REPLAY_TAG}\n"
            f"  cd .worktrees/{STAGED_REPLAY_TAG} && ln -s ../../data data\n"
            f"  python -m scripts.bench.refit_inverse_run verify-inputs --prepared {prepared} --out {out}")


def fit(prepared: Path, out: Path, budget: float) -> None:
    signature = receipt.file_digest(prepared / "manifest.json")
    info = check_prepared(prepared, require_whole_source=True)
    run_path = Path(info["run"])
    recipe = json.loads((prepared / "config.json").read_text())
    if recipe.get("staged_batches"):
        raise SystemExit(f"{prepared} trains on staged inverse batches; resume it from git tag {STAGED_REPLAY_TAG}")
    out.mkdir(parents=True, exist_ok=True)
    total = 0.0
    i = 0
    while True:
        i += 1
        job_log = out / f"{i:02d}.json"
        measured_path = out / f"{i:02d}-resources.json"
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
            launch = scoped("scripts.bench.refit_inverse_run", "slice", "--prepared", prepared, "--out", measured_path, gpu=True,
                            memory_max="4G", vram=28)  # training: unmeasured under gpuscope, so it runs alone
            command_id = hashlib.sha256(json.dumps(launch).encode()).hexdigest()[:12]
            call = submission(f"{name}-{signature['sha256'][:20]}-{command_id}", name, limit, launch, **INVERSE_TRAIN_JOB)
            job = int(json.loads(subprocess.check_output(call, text=True))["id"])
            entry = {"inputs": signature, "job": job, "first_step": previous["step"], "limit_s": limit}
            receipt.write(job_log, entry)
        if "leased_gpu_s" in entry:
            if not entry["valid"]:
                raise RuntimeError(f"inverse lease {job} needs diagnosis before resuming")
            total += entry["leased_gpu_s"]
            continue
        if lease_receipt(job)["job_state"] == "held":
            raise RuntimeError(f"inverse lease {job} is held by the scheduler")
        finished = follow(job)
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
        raise SystemExit(staged_replay_refusal(prepared, out))
    else:
        with locked(out / "controller.lock"):
            fit(prepared, out, a.budget * 60)


if __name__ == "__main__":
    main()
