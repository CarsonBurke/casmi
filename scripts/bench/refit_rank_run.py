"""Finish the inverse-driven W1 refit after the sealed inverse training run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from scripts.bench.refit_evidence_run import scoped, stage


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
        stage(program, out)
        gpu[f"{name}_scores"] = json.loads((root / "cost.json").read_text())["lease_s"]

    for name in ("base", "guided"):
        source = work / ("base/pool.parquet" if name == "base" else "guide/new.parquet")
        evidence(name, source)
        phases = ("fit-base", "guide") if name == "base" else ("fit-guided", "fit-no-f")
        for phase in phases:
            command = scoped("scripts.bench.refit_rank", phase, "--data", a.data, "--work", work,
                             "--reference", a.home / "reference", "--workers", a.rank_workers, memory_max="12G")
            stage(command, work / phase)
    cpu = {"inverse_fit": found["cpu_s"]}
    for name in ("base", "guided"):
        cost = json.loads((a.home / "batch-work" / name / "cost.json").read_text())
        cpu[f"{name}_scores"] = sum(s["cpu_s"] for s in cost["scope"].values())
    for phase in ("freeze", "base", "donor-analogs", "fit-base", "guide", "fit-guided", "fit-no-f"):
        cpu[phase] = json.loads((work / phase / "manifest.json").read_text())["scope"]["cpu_s"]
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
