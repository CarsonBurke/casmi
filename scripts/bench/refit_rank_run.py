"""Finish the inverse-driven W1 refit after the sealed inverse training run."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic

from casmi import receipt
from casmi.cache import locked
from scripts.bench.refit_evidence_run import scoped, stage


def timed(work: Path, phase: str, command: list[str], out: Path) -> None:
    """`stage`, with the wall of a phase this run executes appended to `phase-walls.json` as it lands."""
    if (out / "manifest.json").is_file():
        return
    start = monotonic()
    stage(command, out)
    path = work / "phase-walls.json"
    walls = json.loads(path.read_text()) if path.is_file() else {}
    walls[phase] = {"wall_s": round(monotonic() - start, 1), "done": datetime.now().astimezone().isoformat("T", "seconds")}
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(walls, indent=1) + "\n")
    staged.replace(path)
    print(f"refit phase {phase}: {walls[phase]['wall_s']:.0f} s wall", flush=True)


def fit_stage(phase: str, data: Path, work: Path, reference: Path, workers: int) -> None:
    out = work / phase
    if (out / "manifest.json").is_file():
        return
    args = [phase, "--data", data, "--work", work, "--reference", reference, "--workers", workers]
    if phase in ("fit-base", "fit-guided"):
        samples = work / f"{phase}-samples"
        timed(work, f"{phase}:prepare-samples",
              scoped("scripts.bench.refit_rank", *args, "--prepare-samples", memory_max="9G"), samples)
        # The folds train concurrently (`rank.fit_sampled`), each about 1 GB anon (fit-base, 2026-11-21: one fold resident).
        timed(work, f"{phase}:fit-samples",
              scoped("scripts.bench.refit_rank", *args, "--fit-samples", memory_max="9G"), out / "model")
    timed(work, phase, scoped("scripts.bench.refit_rank", *args, memory_max="9G"), out)


def run(a) -> None:
    work = a.home / "rank"
    found = json.loads((a.home / "inverse-fit-leases/complete.json").read_text())
    if found["checkpoint"] != receipt.file_digest(a.weights):
        raise ValueError("the ranker refit requires the selected guarded inverse checkpoint")
    if found["inputs"] != receipt.file_digest(a.prepared_fit / "manifest.json"):
        raise ValueError("the inverse fit receipt binds different prepared inputs")
    gpu = {"inverse_fit": found["leased_gpu_s"]}
    common = ["--data", a.data, "--donors", work / "freeze", "--reference", a.home / "reference",
              "--hits", work / "donor-analogs", "--recipe", a.prepared_fit / "config.json",
              "--checkpoint", a.weights, "--prepared-fit", a.prepared_fit]

    def evidence(name: str, source: Path) -> None:
        out = work / f"{name}-scores"
        root = a.home / "batch-work" / name
        mode = ["--without-library"] if name == "guided" else []
        arguments = [*common, "--root", root, "--roster", source, "--out", out, "--workers", a.score_workers, *mode]
        program = [sys.executable, "-m", "scripts.bench.refit_evidence_run", *map(str, arguments)]
        # The evidence controller verifies the runtime even when a signed output exists.
        if (out / "manifest.json").is_file():
            signed = json.loads((out / "manifest.json").read_text())
            if signed["provenance"]["runtime"] != found["inputs"]:
                raise ValueError(f"{name} donor evidence binds a different inverse runtime")
        timed(work, f"{name}-scores", program, out)
        gpu[f"{name}_scores"] = json.loads((root / "cost.json").read_text())["lease_s"]

    for name in ("base", "guided"):
        source = work / ("base/pool.parquet" if name == "base" else "guide/new.parquet")
        evidence(name, source)
        phases = ("fit-base", "guide") if name == "base" else ("fit-guided", "fit-no-f")
        for phase in phases:
            if phase.startswith("fit-"):
                fit_stage(phase, a.data, work, a.home / "reference", a.rank_workers)
            else:
                # The guide over the full donor roster passed 6G at 4 workers (OOM-killed 2026-11-22 00:34, 90 s in).
                # The host's main CPU pool is 14 GB, so it runs at 2 workers in 12G (predicted anon peak 7-9 GB).
                command = scoped("scripts.bench.refit_rank", phase, "--data", a.data, "--work", work,
                                 "--reference", a.home / "reference", "--workers", min(a.rank_workers, 2),
                                 memory_max="12G")
                timed(work, phase, command, work / phase)
    cpu = {"inverse_fit": found["cpu_s"]}
    for name in ("base", "guided"):
        cost = json.loads((a.home / "batch-work" / name / "cost.json").read_text())
        cpu[f"{name}_scores"] = sum(s["cpu_s"] for s in cost["scope"].values())
    for phase in ("freeze", "base", "donor-analogs", "fit-base", "guide", "fit-guided", "fit-no-f"):
        cpu[phase] = json.loads((work / phase / "manifest.json").read_text())["scope"]["cpu_s"]
        for mode in ("prepare", "fit"):
            child = work / phase / f"sample-{mode}-usage.json"
            if child.is_file():
                cpu[phase] += json.loads(child.read_text())["scope"]["cpu_s"]
    cpu["reference"] = json.loads((a.home / "reference/manifest.json").read_text())["scope"]["cpu_s"]
    cpu["inverse_prepare"] = json.loads((a.prepared_fit / "manifest.json").read_text())["usage"]["cpu_s"]
    receipt.write(work / "inverse-driven-cost.json",
                  {"leased_gpu_s": gpu, "total_gpu_s": sum(gpu.values()), "cpu_s": cpu, "total_cpu_s": sum(cpu.values())})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "home", "weights", "prepared-fit"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--score-workers", type=int, default=1, choices=range(1, 7))
    p.add_argument("--rank-workers", type=int, default=4, choices=range(1, 7))
    a = p.parse_args()
    for name, path in vars(a).items():
        if isinstance(path, Path):
            setattr(a, name, path.resolve())
    with locked(a.home / "rank/controller.lock"):
        run(a)


if __name__ == "__main__":
    main()
