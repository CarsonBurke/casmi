"""Stage the two arms in fresh trees, freeze both outputs before post-hoc diagnostics."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.disk import clone
from scripts.discovery.far_panel_replay import RELEASE, stage
from scripts.discovery.far_proposer import SIGNAL
from scripts.discovery.far_proposer_grammar import BASE, PAIR, require, sha
from scripts.discovery.ring_assembly_search import binding

ARMS = ("query", "placebo")
ISSUER = Path(__file__).with_name("ring_assembly_search.py").resolve()
DEST = Path("data/tmp/discovery_ring_assembly_20261211/issued")


def one_arm(staged, arm):
    with tempfile.TemporaryDirectory(dir=staged) as scratch:
        folder = Path(scratch)
        files = folder / "run"
        stage(RELEASE, arm, files)
        for source in [*(BASE / name for name in PAIR), *(BASE / "issued" / name for name in SIGNAL)]:
            clone(source, files / "fit" / source.name)
        offer = folder / "submission.parquet"
        env = {
            key: os.environ[key]
            for key in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
            if key in os.environ
        }
        env["CASMI_CACHE_ROOT"] = str(folder / "empty-cache")
        subprocess.run(
            [sys.executable, "-I", str(ISSUER), str(files), str(offer)],
            cwd=files,
            env=env,
            check=True,
        )
        report = json.loads(offer.with_suffix(".json").read_bytes())
        require(report["proposal"] == sha(offer), "output drift")
        query = files / "test.parquet"
        metadata = pl.read_parquet_metadata(offer)
        for name, value in binding(query).items():
            require(report[name] == value == metadata[name], "binding mismatch")
        actual = pl.read_parquet(offer, columns=["molecule_id"])
        expected = pl.read_parquet(query, columns=["molecule_id"]).unique(maintain_order=True)
        require(actual.equals(expected) and len(actual) == len(report["pairs"]) == 739, "wrong roster")
        offer.rename(staged / f"{arm}.parquet")
        return report


def run():
    scope = usage.Scope()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    require(not DEST.exists(), "fresh output required")
    with tempfile.TemporaryDirectory(dir=DEST.parent) as scratch:
        staged = Path(scratch).resolve() / "new"
        staged.mkdir()
        both = {arm: one_arm(staged, arm) for arm in ARMS}
        require(both["query"]["pairs"] == both["placebo"]["pairs"], "mass windows changed")
        report = {
            "release": RELEASE,
            "arms": both,
            "runner": sha(Path(__file__)),
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(staged / "issue.json", report)
        staged.rename(DEST)
        print("frozen", sha(DEST / "issue.json"), report["usage"])


if __name__ == "__main__":
    run()
