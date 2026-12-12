"""Isolated negative control. Run with python -I on the staged files only."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl


def prepare(root, out):
    files = {
        "casmi.raw": "test.parquet",
        "casmi.fit_scans": "fit/scans.parquet",
        "casmi.fit_owners": "fit/owners.parquet",
    }
    digests = {}
    for tag, name in files.items():
        with (root / name).open("rb") as src:
            digests[tag] = hashlib.file_digest(src, "sha256").hexdigest()
    cols = ["molecule_id", "precursor_mz"]
    queries = pl.read_parquet(root / files["casmi.raw"], columns=cols).unique(
        "molecule_id", maintain_order=True, keep="first"
    )
    training = pl.read_parquet(root / files["casmi.fit_scans"], columns=cols).sort(
        "precursor_mz", maintain_order=True
    )
    refs = pl.read_parquet(root / files["casmi.fit_owners"], columns=["molecule_id", "smiles"])
    train = training.join(refs, on="molecule_id", how="left", maintain_order="left", validate="m:1")
    mass = train["precursor_mz"].to_numpy()
    target = queries["precursor_mz"].to_numpy()
    upper = mass.searchsorted(target).clip(0, len(mass) - 1)
    lower = (upper - 1).clip(min=0)
    index = np.where(abs(mass[upper] - target) < abs(mass[lower] - target), upper, lower)
    offers = pl.DataFrame(
        {"molecule_id": queries["molecule_id"], "smiles": [[s] for s in train["smiles"].gather(index)]}
    )
    if out.exists():
        raise FileExistsError(out)
    offers.write_parquet(out, metadata=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.out)
