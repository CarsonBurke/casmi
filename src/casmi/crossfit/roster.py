"""The judged roster: one bag per (molecule, instrument) with its real cells. Nothing here reads a model.

A bag is what the competition calls a molecule: up to `MAX_SPECTRA` high-resolution scans of one structure on one
instrument class, in the test's adducts. Its cells are facts about the structure and the acquisition:

  absent    the catalogue holds no row with the structure's metric key (`anchors/own.npy < 0`); never simulated
  np_like   RDKit NP-likeness score > 0 (a structural property, defined for absent structures too)
  domain    instrument class; the hidden test is timsTOF

`query_mass` is the neutral mass a server would compute (median over the bag's scans of the adduct-corrected measured
precursor), and `ppm` its error against the structure's mass: the only use of the answer here, kept for the
mass-window ceiling.

    uv run python -m casmi.crossfit.roster
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.chem import TEST_ADDUCTS, parse_adduct
from casmi.crossfit import OUT, ROOT, folds

MAX_SPECTRA = 8  # the test has 1-7 (rarely 9) scans a molecule
SEED = 20261212


def build() -> pl.DataFrame:
    from casmi.cache import CACHE, ValueStore

    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet").sort("mol_id")
    np_score = ValueStore(CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(corpus["smiles"])
    anchors = ROOT / "data/e2s/isomers/anchors"
    corpus = corpus.join(np_score, on="smiles", how="left", maintain_order="left").with_columns(
        own=pl.Series(np.load(anchors / "own.npy")),
        status=pl.Series(np.load(anchors / "status.npy")),
        group=pl.Series(np.load(anchors / "group.npy")),
    )
    meta = (
        pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("high_res") & pl.col("adduct").is_in(list(TEST_ADDUCTS)))
    )
    adducts = {a: parse_adduct(a) for a in meta["adduct"].unique().to_list()}
    meta = meta.with_columns(
        neutral=pl.struct("adduct", "precursor_mz").map_elements(
            lambda r: adducts[r["adduct"]].neutral_mass(r["precursor_mz"]), return_dtype=pl.Float64),
        # an answer-independent order to cap a bag at MAX_SPECTRA
        order=(pl.col("scan").cast(pl.UInt64) * 0x9E3779B97F4A7C15 + SEED) % (1 << 61),
    )
    bags = (
        meta.sort("order")
        .group_by("mol_id", "domain")
        .agg(pl.col("scan").head(MAX_SPECTRA).sort().alias("scans"), pl.col("neutral").head(MAX_SPECTRA).median().alias("query_mass"),
             pl.col("lib").head(MAX_SPECTRA).unique().sort().alias("libs"), pl.len().alias("n_available"))
    )
    table = (
        bags.join(corpus.select("mol_id", "key", "mass", "charge", "n_heavy", "formula", "np_score", "own", "status", "group"), on="mol_id")
        .join(folds.load().select("mol_id", "family", "component", "fold", "buffer"), on="mol_id")
        .with_columns(
            absent=pl.col("own") < 0,
            np_like=(pl.col("np_score") > 0).fill_null(False),
            ppm=(pl.col("query_mass") - pl.col("mass")) / pl.col("mass") * 1e6,
            representable=pl.col("status") == 0,  # the catalogue's structure model takes it (neutral, <= 96 heavy atoms, ...)
        )
        .sort("mol_id", "domain")
        .with_row_index("bag")
    )
    return table


def cell(table: pl.DataFrame) -> pl.Series:
    """The cell name of each bag: presence x NP-likeness x instrument."""
    return table.select(
        pl.format("{}|{}|{}", pl.when("absent").then(pl.lit("absent")).otherwise(pl.lit("present")),
                  pl.when("np_like").then(pl.lit("np")).otherwise(pl.lit("other")), "domain").alias("cell"))["cell"]


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT / "roster.parquet")


if __name__ == "__main__":
    table = build()
    table.write_parquet(OUT / "roster.parquet")
    t = table.filter(pl.col("representable")).with_columns(cell(table.filter(pl.col("representable"))))
    q = [0.5, 0.9, 0.99, 0.999]
    summary = {
        "bags": table.height, "unrepresentable": int((~table["representable"]).sum()),
        "cells": {r["cell"]: {"bags": r["len"], "families": r["fam"]} for r in t.group_by("cell").agg(pl.len(), pl.col("family").n_unique().alias("fam")).sort("cell").to_dicts()},
        "abs_ppm_quantiles": {d: dict(zip(map(str, q), np.quantile(np.abs(t.filter(pl.col("domain") == d)["ppm"].to_numpy()), q).round(2).tolist(), strict=True))
                              for d in ("timstof", "orbitrap", "qtof")},
    }
    (OUT / "roster.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
