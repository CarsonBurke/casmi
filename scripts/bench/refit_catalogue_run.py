"""Stream qualified truth-formula inverse parts through bounded GPU leases."""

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
from scripts.bench.refit_catalogue_inverse import require_canary, strict_regime, terminal_fit
from scripts.bench.refit_evidence_run import REFIT_PRIORITY, ROOT, scoped, stage
from scripts.bench.refit_reference import checked


def groups(parts: list[dict], maximum: int = 4_000_000) -> list[list[int]]:
    batches = []
    batch, pairs = [], 0
    for i, part in enumerate(parts):
        if batch and (parts[batch[0]]["pop"] != part["pop"] or pairs + part["pairs"] > maximum):
            batches.append(batch)
            batch, pairs = [], 0
        if part["pairs"] > maximum:
            raise ValueError("a catalogue part exceeds its grouped lease work limit")
        batch.append(i)
        pairs += part["pairs"]
    if batch:
        batches.append(batch)
    return batches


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
    a.canary = home / "canary/manifest.json"
    checkpoint, runtime = terminal_fit(a)
    require_canary(a.canary, checkpoint, runtime, plan_id)
    pinned = json.loads(a.canary.read_text())["pinned_inputs"]
    strict_regime(a.prepared, roster)
    fit = json.loads((a.prepared / "manifest.json").read_text())
    weights = checked(Path(fit["run"]) / "best.pt", checkpoint)
    fast = json.loads((home / "canary/warm-repeat/manifest.json").read_text())
    second = json.loads((home / "canary/second/manifest.json").read_text())
    cold = json.loads((home / "canary/single-reference/manifest.json").read_text())
    per_pair = max(x["timing"]["score_s"] / x["part"]["pairs"] for x in (fast, second))
    startup = max(12.0, watched_seconds(cold) - cold["timing"]["score_s"] + 9.0)
    file_write = max(x["timing"]["parquet_s"] for x in (fast, second))
    read_source = a.prepared / "runtime/src"
    scores, leases = home / "scores", home / "leases"
    scores.mkdir(exist_ok=True)
    leases.mkdir(exist_ok=True)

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
        if any(found.get(k) != v for k, v in signature.items()) or found["timing"]["pinned_inputs"] != pinned:
            raise ValueError(f"catalogue part {i} has a different scoring binding")
        checked(out / "inverse.parquet", found["outputs"]["inverse.parquet"])
        return True

    for i, name in enumerate(("warm-repeat", "second")):
        out = score_path(i)
        if not out.exists():
            out.symlink_to(Path("..") / "canary" / name, target_is_directory=True)
        if not valid(i):
            raise ValueError(f"canary output {i} is incomplete")

    def prepare(indices: list[int]) -> list[int]:
        missing = [i for i in indices if not valid(i)]
        for i in missing:
            pack = pack_path(i)
            stage(scoped("scripts.bench.refit_catalogue_inverse", "pack", "--data", a.data, "--plan", home / "plan",
                         "--part", i, "--recipe", a.prepared / "config.json", "--out", pack, "--workers", a.workers,
                         source=read_source, memory_max="8G"), pack)
        return missing

    def read_group(indices: list[int]) -> None:
        if not indices:
            return
        cells = sum(parts[i]["pairs"] for i in indices)
        estimate = startup + cells * per_pair + (file_write + 1.0) * len(indices)
        limit = math.ceil(1.35 * estimate + 7.0)
        if limit > 900:
            raise ValueError("the grouped catalogue forecast exceeds a single lease")
        first, *remaining = indices
        cmd = scoped("scripts.bench.refit_inverse_scores", "read", "--data", a.data, "--prepared-fit", a.prepared,
                     "--checkpoint", weights, "--pack", pack_path(first), "--out", score_path(first),
                     gpu=True, source=read_source)
        if pinned:
            cmd += ["--pin-inputs"]
        for i in remaining:
            cmd += ["--next-part", str(pack_path(i)), str(score_path(i))]
        name = f"casmi-bench-held-catalogue-{first:04d}-{indices[-1]:04d}"
        journal = leases / f"{first:04d}-{indices[-1]:04d}.json"
        bindings = {"parts": indices, "plan": plan_id, "checkpoint": checkpoint, "runtime": runtime,
                    "packs": [receipt.file_digest(pack_path(i) / "manifest.json") for i in indices]}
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
        for i in indices:
            shutil.rmtree(pack_path(i) / "blocks")

    batches = groups(parts)
    with ThreadPoolExecutor(max_workers=1) as producer:
        pending = producer.submit(prepare, batches[0])
        for index in range(len(batches)):
            ready = pending.result()
            if index + 1 < len(batches):
                pending = producer.submit(prepare, batches[index + 1])
            read_group(ready)

    stage(scoped("scripts.bench.refit_catalogue_inverse", "publish", "--data", a.data, "--plan", home / "plan",
                 "--scores", scores, "--prepared", a.prepared, "--finished", a.finished,
                 "--canary", a.canary, "--out", a.out), a.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "work", "prepared", "finished", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    a = parser.parse_args()
    with locked(a.work / "bulk.lock"):
        driver(a)


if __name__ == "__main__":
    main()
