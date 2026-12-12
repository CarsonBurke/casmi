"""Exercise the isolated negative proposer and the cross-arm failure path."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.discovery.far_panel import ROOT
from scripts.discovery.far_panel_replay import RELEASE, run_grade, stage
from scripts.discovery.lineage_core import check


def controls(release):
    script = Path(__file__).with_name("far_panel_null.py").resolve()
    results = {}
    issued = []
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        for arm in ("query", "placebo"):
            with tempfile.TemporaryDirectory(dir=scratch) as work:
                folder = Path(work).resolve()
                root = folder / "staged"
                path = folder / "submission.parquet"
                stage(release, arm, root)
                env = {
                    key: os.environ[key]
                    for key in ("PATH", "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                    if key in os.environ
                }
                subprocess.run(
                    [sys.executable, "-I", str(script), str(root), str(path)], check=True, cwd=root, env=env
                )
                digest = receipt.file_digest(path)["sha256"]
                answers = pl.read_parquet(path)
                check(
                    answers.height == 739 and (answers["smiles"].list.len() == 1).all(), "incomplete response"
                )
                issued.append(answers)
                results[arm] = run_grade(release, arm, path, digest)
                check(results[arm]["summaries"]["all"]["hit"] == 0, "unexpected self-match")
                opposite = "placebo" if arm == "query" else "query"
                try:
                    run_grade(release, opposite, path, digest)
                except ValueError as exc:
                    if "wrong proposal input" not in str(exc):
                        raise
                else:
                    raise ValueError("accepted crossed arm")
    check(issued[0].equals(issued[1]), "mass-only control changed")
    return {"arms": results, "cross_veto": 2, "equal": True, "proposer": receipt.file_digest(script)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--release", default=RELEASE)
    args = cli.parse_args()
    scope = usage.Scope()
    result = controls(args.release)
    result["usage"] = scope.report()
    receipt.write(ROOT / "controls.json", result)
    print(result)
