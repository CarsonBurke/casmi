"""Stage qualified truth-formula parts and read them under one GPU lease."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_catalogue_inverse import (
    require_canary,
    review_admission,
    strict_regime,
    terminal_fit,
)
from scripts.bench.refit_evidence_run import INVERSE_READ, REFIT_PRIORITY, ROOT, scoped, stage
from scripts.bench.refit_reference import checked


def watched_seconds(result: dict) -> float:
    scope = result["scope"]
    return (datetime.fromisoformat(scope["at"]) - datetime.fromisoformat(scope["since"])).total_seconds()


def driver(a) -> None:
    home = a.work
    plan_file = home / "plan/manifest.json"
    plan_id = receipt.file_digest(plan_file)
    spec = json.loads(plan_file.read_text())
    parts = spec["parts"]
    roster = json.loads(checked(home / "plan/roster.json", spec["roster"]).read_text())
    corpus_meta = roster["inputs"]["corpus/spectra_store/meta.parquet"]
    a.canary = a.canary or home / "canary/manifest.json"
    checkpoint, runtime = terminal_fit(a)
    require_canary(a.canary, checkpoint, runtime, spec.get("canary_plan", plan_id))
    qualified = json.loads(a.canary.read_text())
    pinned = qualified["pinned_inputs"]
    if pinned:
        raise ValueError("the full catalogue read requires the pageable inverse canary")
    strict_regime(a.prepared, roster)
    fit = json.loads((a.prepared / "manifest.json").read_text())
    weights = checked(Path(fit["run"]) / "best.pt", checkpoint)
    fast = json.loads((a.canary.parent / "warm-repeat/manifest.json").read_text())
    second = json.loads((a.canary.parent / "second/manifest.json").read_text())
    reference = a.canary.parent / "single-reference"
    reference_id = qualified["parts"]["single-reference"]
    reference_manifest = checked(reference / "manifest.json", reference_id)
    cold = json.loads(reference_manifest.read_text())
    reference_pack = a.canary.parent.parent / "packs/0000"
    checked(reference_pack / "manifest.json", cold["pack"])
    per_pair = max(x["timing"]["score_s"] / x["part"]["pairs"] for x in (fast, second))
    startup = max(12.0, watched_seconds(cold) - cold["timing"]["score_s"] + 9.0)
    file_write = max(x["timing"]["parquet_s"] for x in (fast, second))
    read_source = a.prepared / "runtime/src"
    scores, leases = home / "scores", home / "leases"
    scores.mkdir(exist_ok=True)
    leases.mkdir(exist_ok=True)
    scorer = fit["files"]["runtime/src/casmi/inverse/score.py"]
    for gate_path in leases.glob("*.admission/manifest.json"):
        passed = json.loads(gate_path.read_text())["qualification"]["passed"]
        prior_gate = {"path": str(gate_path), "manifest": receipt.file_digest(gate_path), "passed": passed}
        review = review_admission(prior_gate, reference, reference_id, checkpoint, runtime, scorer)
        if not review["passed"]:
            raise RuntimeError(f"the existing unqualified score parts are held for review: {gate_path}")
        prior_journal = gate_path.parent.with_suffix(".json")
        old = json.loads(prior_journal.read_text())
        receipt.write(prior_journal, old | {"admission": prior_gate, "review": review})

    def pack_path(i: int) -> Path:
        return home / "packs" / f"{i:04d}"

    def score_path(i: int) -> Path:
        return scores / f"{i:04d}"

    def valid(i: int) -> bool:
        out, pack = score_path(i), pack_path(i)
        if not (out / "manifest.json").is_file():
            return False
        found = json.loads((out / "manifest.json").read_text())
        signature = {"runtime": runtime, "checkpoint": checkpoint, "part": parts[i], "plan": plan_id,
                     "corpus_meta": corpus_meta, "roster": spec["roster"], "donors": spec["outputs"]["queries.parquet"],
                     "pack": receipt.file_digest(pack / "manifest.json"),
                     "scorer": fit["files"]["runtime/src/casmi/inverse/score.py"]}
        if any(found.get(k) != v for k, v in signature.items()) or found["timing"].get("pinned_inputs", False) != pinned:
            raise ValueError(f"catalogue part {i} has a different scoring binding")
        checked(out / "inverse.parquet", found["outputs"]["inverse.parquet"])
        return True

    if spec["scope_name"] == "truth_formula":
        for i, name in enumerate(("warm-repeat", "second")):
            out = score_path(i)
            if not out.exists():
                out.symlink_to(a.canary.parent.resolve() / name, target_is_directory=True)
            if not valid(i):
                raise ValueError(f"canary output {i} is incomplete")

    def prepare(indices: list[int]) -> list[int]:
        missing = [i for i in indices if not valid(i)]

        def stage_part(i: int) -> None:
            pack = pack_path(i)
            stage(scoped("scripts.bench.refit_catalogue_inverse", "pack", "--data", a.data, "--plan", home / "plan",
                         "--part", i, "--recipe", a.prepared / "config.json", "--out", pack, "--workers", 1,
                         source=read_source, memory_max="4G", polars_threads=1), pack)

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(stage_part, i) for i in missing]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        return missing

    def read_group(indices: list[int]) -> None:
        if not indices:
            return
        cells = sum(parts[i]["pairs"] for i in indices)
        estimate = startup + (cells + cold["part"]["pairs"]) * per_pair + (file_write + 1.0) * (len(indices) + 1)
        limit = math.ceil(1.12 * estimate + 12.0)
        if limit > 900:
            raise ValueError("the grouped catalogue forecast exceeds a single lease")
        first, *remaining = indices
        name = f"casmi-bench-held-catalogue-{first:04d}-{indices[-1]:04d}"
        journal = leases / f"{first:04d}-{indices[-1]:04d}.json"
        admission = journal.with_suffix(".admission")
        cmd = scoped("scripts.bench.refit_inverse_scores", "read", "--data", a.data, "--prepared-fit", a.prepared,
                     "--checkpoint", weights, "--pack", pack_path(first), "--out", score_path(first),
                     "--admission", reference_pack, reference, admission,
                     gpu=True, source=read_source, **INVERSE_READ)
        for i in remaining:
            cmd += ["--next-part", str(pack_path(i)), str(score_path(i))]
        bindings = {"parts": indices, "plan": plan_id, "checkpoint": checkpoint, "runtime": runtime,
                    "packs": [receipt.file_digest(pack_path(i) / "manifest.json") for i in indices],
                    "admission_pack": cold["pack"], "admission_reference": reference_id}
        if journal.exists():
            scheduled = json.loads(journal.read_text())
            if scheduled["bindings"] != bindings:
                raise ValueError("the catalogue lease belongs to another prepared read")
            job = scheduled["job"]
        else:
            uid = os.getuid()
            key = f"{name}-{plan_id['sha256'][:12]}-{checkpoint['sha256'][:12]}-{runtime['sha256'][:12]}-{int(pinned)}"
            request = ["mlq", "--idempotency-key", key,
                       "submit", "--json", "--name", name, "--priority", str(REFIT_PRIORITY),
                       "--max-parallel-runs", "1", "--cwd", str(ROOT), "--time-limit", f"{limit}s",
                       "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                       "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", "--", *cmd]
            job = int(json.loads(subprocess.check_output(request, text=True))["id"])
            scheduled = {"job": job, "bindings": bindings, "pair_count": cells, "time_limit_s": limit,
                         "estimated_s": estimate}
            receipt.write(journal, scheduled)
        subprocess.run(["mlq", "follow", str(job)], check=False)
        measured = lease_receipt(job)
        receipt.write(journal, scheduled | measured)
        if not all(valid(i) for i in indices):
            raise RuntimeError(f"catalogue lease {job} did not publish every signed part")
        gate_path = admission / "manifest.json"
        passed = json.loads(gate_path.read_text())["qualification"]["passed"]
        gate_binding = {"path": str(gate_path), "manifest": receipt.file_digest(gate_path), "passed": passed}
        for i in indices:
            scored = json.loads((score_path(i) / "manifest.json").read_text())
            if scored.get("admission") != gate_binding or not scored.get("batch_composition"):
                raise ValueError(f"catalogue part {i} lacks its same-process admission or batch composition")
        review = review_admission(gate_binding, reference, reference_id, checkpoint, runtime, scorer)
        receipt.write(journal, scheduled | measured | {"admission": gate_binding, "review": review})
        if not review["passed"]:
            raise RuntimeError(f"catalogue lease {job} finished; unqualified scores and packs are held for review")

    read_group(prepare(list(range(len(parts)))))

    stage(scoped("scripts.bench.refit_catalogue_inverse", "publish", "--data", a.data, "--plan", home / "plan",
                 "--scores", scores, "--prepared", a.prepared, "--finished", a.finished,
                 "--canary", a.canary, "--out", a.out, memory_max="4G"), a.out)
    first = 2 if spec["scope_name"] == "truth_formula" else 0
    for i in range(first, len(parts)):
        staged = pack_path(i) / "blocks"
        if staged.is_dir():
            shutil.rmtree(staged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "work", "prepared", "finished", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--canary", type=Path, help="the matching runtime's passing transfer receipt")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4, help="concurrent one-worker CPU packs")
    a = parser.parse_args()
    with locked(a.work / "bulk.lock"):
        driver(a)


if __name__ == "__main__":
    main()
