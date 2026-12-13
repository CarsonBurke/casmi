from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, panel

OVERLAY = ROOT / "data/kaggle/casmi-overlay-np-last/src"
ASSETS = ROOT / "data/kaggle/assets/data"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212/staged"
OUT = ROOT / "runs/crossfit/heldout/served_prior"
MODES = ("prior", "np-prior", "np-last")
COLUMN = {"served": None, "class": "remove_molecules", "all": "remove_molecules_all"}


def tree(arm: str, batch: int, removal: pl.DataFrame) -> Path:
    root = OUT / arm / f"batch{batch:02d}"
    (root / "data/corpus").mkdir(parents=True, exist_ok=True)
    if not (root / "src").exists():
        shutil.copytree(OVERLAY, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name, target in (("data/db", ASSETS / "db"), ("data/corpus/spectra_store", ASSETS / "corpus/spectra_store")):
        if not (root / name).exists():
            (root / name).symlink_to(target)
    structures = pl.read_parquet(ASSETS / "corpus/structures.parquet")
    if COLUMN[arm] is not None:
        gone = np.asarray(removal.filter(pl.col("batch") == batch)[COLUMN[arm]][0], np.int64)
        structures = structures.filter(~pl.col("mol_id").is_in(gone))
    stamp = hashlib.sha256(structures["mol_id"].to_numpy().tobytes() + (STAGED / f"batch{batch:02d}/test.parquet").read_bytes()).hexdigest()
    mark = root / "inputs.sha256"
    if mark.exists() and mark.read_text() != stamp:
        shutil.rmtree(root / "out", ignore_errors=True)
        shutil.rmtree(root / "data/test", ignore_errors=True)
    structures.write_parquet(root / "data/corpus/structures.parquet")
    mark.write_text(stamp)
    return root


def run(root: Path, batch: int, threads: int) -> None:
    env = os.environ | {"PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1", "POLARS_MAX_THREADS": str(threads)}
    staged = STAGED / f"batch{batch:02d}"
    if not (root / "data/test/queries.parquet").exists():
        subprocess.run([sys.executable, "-m", "casmi.data.test_set", "--src", str(staged / "test.parquet"), "--out", str(root / "data/test")], env=env, check=True)
    for mode in MODES:
        out = root / "out" / f"{mode}.csv"
        if not out.exists():
            subprocess.run([sys.executable, "-m", "casmi.submit", "--mode", mode, "--test", str(root / "data/test"), "--sample", str(staged / "sample_submission.csv"),
                            "--out", str(out), "--workers", str(threads)], env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, nargs="+", default=list(range(7)))
    parser.add_argument("--arms", nargs="+", default=["served", "class", "all"])
    parser.add_argument("--removal", type=Path, default=panel.PANEL / "removal_by_batch.parquet")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    removal = pl.read_parquet(args.removal)
    for arm in args.arms:
        for batch in args.batches:
            run(tree(arm, batch, removal), batch, args.threads)
            print(arm, batch, flush=True)


if __name__ == "__main__":
    main()
