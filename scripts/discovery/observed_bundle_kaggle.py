"""Offline CASMI kernel. The committed asset remains independent of the competition inputs."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PIN = "a3cb0b6978fe1f0d41323aaed539a3156ce8b0749395fd4df87c5a85d79c7f42"
COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"


def paths(mount):
    matches = []
    candidates = []
    for prefix in ("", "datasets/*/", "competitions/", "datasets/"):
        for path in mount.glob(prefix + "*/manifest.json"):
            if path.is_file() and path.stat().st_size < (1 << 20):
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() == PIN:
                    matches.append((path.parent, json.loads(content)))
        for path in mount.glob(prefix + "*/test.parquet"):
            if path.is_file():
                candidates.append(path)
    selected = [path for path in candidates if path.parent.name.lower() == COMPETITION]
    if len(selected) == 1:
        candidates = selected
    if len(matches) != 1 or len(candidates) != 1:
        raise ValueError(f"Ambiguous mounts, releases={len(matches)}, competition tests={len(candidates)}")
    root, doc = matches[0]
    run = root / "run.py"
    if hashlib.sha256(run.read_bytes()).hexdigest() != doc["pins"]["launcher"]:
        raise ValueError("Changed CASMI launcher")
    return run, candidates[0]


def main():
    launcher, test = paths(Path("/kaggle/input"))
    env = dict(
        os.environ, POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-u",
            str(launcher),
            "--pin",
            PIN,
            "--test",
            str(test),
            "--policy",
            "evidence",
            "--arm",
            "joint",
            "--transport",
            "cross",
            "--output",
            "/kaggle/working/submission.csv",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
