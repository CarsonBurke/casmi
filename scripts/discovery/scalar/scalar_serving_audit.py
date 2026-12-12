"""Audit hosted scalar output against the pre-compression catalogue and raw precursor masses."""

import csv
import hashlib
import mmap
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import parse_adduct

ROOT = Path("data/tmp")
RAW = Path("data/raw/competition")


def checked(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"changed input {path}")
    return path


def table(kind):
    block = np.load(Path("data/e2s/isomers") / f"{kind}.npy", mmap_mode="r")
    block._mmap.madvise(mmap.MADV_RANDOM)
    return block


def main():
    hosted = checked(
        ROOT / "discovery_scalar_check_20261212/submission.csv",
        "28fd7173936fc5da6d6764fe3747b5c9b216b1051f794a58f57e3427e16a1686",
    )
    reference = checked(
        ROOT / "discovery_observed_scalar_20261212/reference.npz",
        "a4dac240ab6216bc0dd7824179f8b58d4c611d4f804182c496ec006dca5d7f85",
    )
    gate = checked(
        ROOT / "discovery_observed_product_20261212/visible/prices.npz",
        "00899e6b3a86ff04c336aecaf65ef08740ba51ec4ca3c55e1e491adfcb297e90",
    )
    with hosted.open(newline="") as stream, (RAW / "sample_submission.csv").open(newline="") as sample:
        rows = list(csv.DictReader(stream))
        roster = [r["molecule_id"] for r in csv.DictReader(sample)]
    if [r["molecule_id"] for r in rows] != roster or len(set(roster)) != 400:
        raise ValueError("sample order or identity changed")
    with np.load(reference) as ref, np.load(gate) as src:
        ids, sid, score = src["ids"], src["sid"], ref["prices"]
        ranking = np.argsort(-score, axis=1, kind="stable")[:, :25]
        selected = np.take_along_axis(sid, ranking, axis=1)
        if (sid < 0).any() or not np.array_equal(selected, ref["selected"]):
            raise ValueError("different visible admissions or decision")
        groups = np.searchsorted(table("group_off"), selected, side="right") - 1
        if not np.array_equal(groups, np.take_along_axis(src["groups"], ranking, axis=1)):
            raise ValueError("inventory mismatch")
    if not np.array_equal(table("ident")[selected], selected):
        raise ValueError("non-representative row")
    scans = pl.read_parquet(RAW / "test.parquet", columns=["molecule_id", "precursor_mz", "adduct"])
    vocab = set(Path("data/corpus/spectra_store/adducts.txt").read_text().splitlines())
    masses = {}
    for uid, pmz, name in scans.iter_rows():
        values = masses.setdefault(uid, [])
        if name in vocab:
            values.append(parse_adduct(name).neutral_mass(pmz))
    if list(masses) != ids.tolist() or set(roster) != set(masses):
        raise ValueError("changed owner axis")
    off, heap = table("smiles_off"), table("smiles_heap")
    mapping = {r["molecule_id"]: r["smiles"].split(";") for r in rows}
    for uid, block in zip(ids, selected, strict=True):
        words = [heap[off[i] : off[i + 1]].tobytes().decode("ascii") for i in block]
        if mapping[uid] != words or len(set(words)) != 25:
            raise ValueError("literal or rank mismatch")
    center = np.array([np.median(v) if v else np.nan for v in masses.values()])
    near = np.abs(table("group_mass")[groups] / center[:, None] - 1) <= 1e-5
    print(len(ids), selected.size, "sample positions moved", (ids != roster).sum())
    print(
        "no center, 10ppm top, any, all",
        np.isnan(center).sum(),
        near[:, 0].sum(),
        near.any(1).sum(),
        near.all(1).sum(),
    )
    print(usage.process())


if __name__ == "__main__":
    main()
