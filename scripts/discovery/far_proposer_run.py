"""Prepare a single measured reference transform, isolate the arms and bind both responses before grading."""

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
from scripts.discovery.far_proposer import INDEX_SHA, SIGNAL, prepare_spectra
from scripts.discovery.far_proposer_grammar import BASE, FIT, PAIR, require, sha

ARMS = ("query", "placebo")
ISSUER = Path(__file__).with_name("far_proposer.py").resolve()
DEST = BASE / "issued"


def one_arm(staged, signal, output):
    with tempfile.TemporaryDirectory(dir=staged) as scratch:
        folder = Path(scratch)
        files = folder / "run"
        stage(RELEASE, output.stem, files)
        for source in [*(BASE / name for name in PAIR), *(staged / name for name in SIGNAL)]:
            clone(source, files / "fit" / source.name)
        env = {
            key: os.environ[key]
            for key in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
            if key in os.environ
        }
        env["CASMI_CACHE_ROOT"] = str(folder / "empty-cache")
        # Same input and output names in both runs. The issuer receives no arm or role indicator.
        offer = folder / "submission.parquet"
        subprocess.run(
            [sys.executable, "-I", str(ISSUER), str(files), str(offer), signal],
            cwd=files,
            env=env,
            check=True,
        )
        audit = json.loads(offer.with_suffix(".json").read_bytes())
        require(audit["proposal"] == sha(offer) and audit["issuer"] == sha(ISSUER), "issuer drift")
        require(audit["casmi.raw"] == sha(files / "test.parquet"), "input drift")
        header = pl.read_parquet(offer, columns=["molecule_id"])
        roster = pl.read_parquet(files / "test.parquet", columns=["molecule_id"]).unique(maintain_order=True)
        require(
            header.equals(roster) and len(header) == 739 and len(audit["routes"]) == len(header),
            "bad response order",
        )
        offer.rename(output)
        return audit


def run():
    scope = usage.Scope()
    require(not DEST.exists(), "new destination required")
    with tempfile.TemporaryDirectory(dir=BASE) as scratch:
        staged = Path(scratch).resolve() / "new"
        staged.mkdir()
        signal = prepare_spectra(FIT, staged)
        both = {arm: one_arm(staged, signal, staged / f"{arm}.parquet") for arm in ARMS}
        require(both["query"]["routes"] == both["placebo"]["routes"], "mass search changed")
        report = {
            "release": RELEASE,
            "index": INDEX_SHA,
            "signal": signal,
            "arms": both,
            "runner": sha(Path(__file__)),
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(staged / "issue.json", report)
        staged.rename(DEST)
        print("both frozen", sha(DEST / "issue.json"), report["usage"])


if __name__ == "__main__":
    run()
