"""Freeze one formula from measured precursor mass without fitting or truth labels."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENTS, hill, parse_adduct
from scripts.c3_core_search.pool import PANELS, SCRATCH
from scripts.c3_core_search.readers import evidence
from scripts.c3_rerank.pool import RAW

PPM = 20.0


def nearest(masses: np.ndarray, mass: float | None) -> int | None:
    if mass is None or not np.isfinite(mass) or mass <= 0:
        return None
    index = int(np.searchsorted(masses, mass, side="left"))
    choices = range(max(0, index - 1), min(len(masses), index + 1))
    best = min(choices, key=lambda i: (abs(masses[i] - mass), i))
    return best if abs(masses[best] - mass) <= mass * PPM * 1e-6 else None


def measure(queries: pl.DataFrame, meta: Path) -> pl.DataFrame:
    scans = queries.select("qid", "spectra").explode("spectra").rename({"spectra": "scan"}).cast({"scan": pl.Int64})
    canonical = (pl.scan_parquet(meta).with_row_index("scan")
                 .select(pl.col("scan").cast(pl.Int64), "adduct", "precursor_mz")
                 .join(scans.select("scan").unique().lazy(), on="scan", how="semi").collect())
    scans = scans.join(canonical, on="scan", validate="m:1")
    if (scans.height != queries["spectra"].list.len().sum()
            or scans.select("qid", "scan").is_duplicated().any()):
        raise ValueError("measured scans are outside their exact physical query lists")
    adducts = {value: parse_adduct(value) for value in scans["adduct"].drop_nulls().unique()}
    neutral = [
        adducts[name].neutral_mass(mz)
        if adducts.get(name) is not None and mz is not None and np.isfinite(mz) and mz > 0 else None
        for name, mz in scans.select("adduct", "precursor_mz").iter_rows()
    ]
    return scans.with_columns(neutral=pl.Series(neutral, dtype=pl.Float64)).group_by("qid").agg(
        pl.col("neutral").median())


def prepare(root: Path, data: Path, out: Path) -> None:
    _, _, roster = evidence(root)
    index = data / "e2s/isomers"
    masses = np.load(index / "group_mass.npy", mmap_mode="r", allow_pickle=False)
    vectors = np.load(index / "group_formula.npy", mmap_mode="r", allow_pickle=False)
    if not len(masses) or masses.ndim != 1 or vectors.shape != (len(masses), len(ELEMENTS)):
        raise ValueError("invalid native mass/formula index")

    @lru_cache
    def composition(row):
        return hill(dict(zip(ELEMENTS, map(int, vectors[row]), strict=True))) if row is not None else None

    paths = {
        "acquisitions": root / "pool/queries.parquet",
        **{name: index / name for name in ("meta.json", "group_mass.npy", "group_formula.npy")},
    }
    frames = []
    with usage.Scope() as scope:
        for panel, (family, _) in PANELS.items():
            meta = data / RAW[panel] / "meta.parquet"
            paths[f"{panel}_raw_meta"] = meta
            selected = roster.filter(panel=panel)
            mass = measure(selected, meta).sort("qid")
            ranks = [composition(nearest(masses, value)) for value in mass["neutral"]]
            frames.append(mass.with_columns(pl.Series("formula", ranks, dtype=pl.String),
                                            panel=pl.lit(family)).select("panel", "qid", "formula", "neutral"))
        table = pl.concat(frames).sort("panel", "qid")
        out.mkdir()
        table.write_parquet(out / "formulas.parquet")
        seal = receipt.receipt(paths, {"scope": scope.report(), "ppm": PPM,
                                       "rank": "nearest measured median neutral precursor"})
        seal["outputs"] = {"formulas.parquet": receipt.file_digest(out / "formulas.parquet")}
        receipt.write(out / "formula.json", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRATCH)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.data, args.out)
