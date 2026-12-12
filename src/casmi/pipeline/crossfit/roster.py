"""The judged roster: one bag per (molecule, instrument) with its real cells. Nothing here reads a model.

A bag is what the competition calls a molecule: high-resolution scans of one structure on one instrument class, in
the test's adducts. `scans` is the judged view, cut to the test's scans-per-molecule distribution by a hash of the
molecule (`TEST_SPECTRA_COUNTS`); `all_scans` is what a fit on this molecule may read. Cells are facts:

  absent    `casmi.crossfit.catalogue` holds no row with the structure's metric key (`truth_row < 0`); never
            simulated. `store_dropped` marks the few whose key the raw database does hold but the store's structure
            model refused (charged, > 96 heavy atoms): they are in no cell.
  np        a natural product. Present: the truth's catalogue row is in COCONUT, LOTUS or NPAtlas (a fact). Absent:
            RDKit NP-likeness >= 1 and a ring scaffold known in COCONUT/LOTUS (the absence audit's rule,
            `inputs/absent_np_audit.parquet`). The bare score is not used: `np_score > 0` called 83 Enamine compounds
            and 5,526 GNPS combinatorial-synthesis conjugates natural products. No genuine absent NP exists on timsTOF.
  synth     every GNPS sub-library holding the molecule is a combinatorial-synthesis one (`SYNTHESIS`): amide, ester
            and bile-acid conjugates made in bulk for reverse metabolomics. Their own stratum, ahead of `np`: the
            NP rule calls 1,200 of the absent ones natural products, and they sit in a handful of huge families.
  gnps_sub  the molecule's GNPS sub-libraries
  domain    instrument class; the hidden test is timsTOF
  mass_ok   the bag's measured mass is within `WINDOW_PPM` of the structure's (false: a mislabelled adduct or
            precursor in a public library; never false on timsTOF)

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

TEST_SPECTRA_COUNTS = {1: 55, 2: 97, 3: 99, 4: 106, 5: 24, 6: 14, 7: 5}  # of the visible test's 400 molecules
WINDOW_PPM = 10.0
SYNTHESIS = (
    "GNPS-ALKYLAMINES-LIBRARY", "GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY", "GNPS-ION-MOBILITY-LIBRARY",
    "GNPS-N-ACYL-LIPIDS-MASSQL", "ECG-ACYL-AMIDES-C4-C24-LIBRARY", "ECG-ACYL-ESTERS-C4-C24-LIBRARY",
    "3-HYDROXY-ACYL-AMIDES-LIBRARY", "MULTIPLEX-SYNTHESIS-LIBRARY",
)  # timsTOF bags: |ppm| median 2.0, 99.9 % 4.7, max 4.7
SEED = 20261212


def _mix(x: pl.Expr, salt: int) -> pl.Expr:
    """A 61-bit hash of an integer column (wrapping multiply): an answer-independent order."""
    return ((x.cast(pl.UInt64) + salt) * 0x9E3779B97F4A7C15 // 65536) % (1 << 61)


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
    from casmi.crossfit.catalogue import Catalogue

    cat = Catalogue()
    ext = cat.ext_row_of(corpus["key"].to_list())
    own = corpus["own"].to_numpy()
    truth_row = np.where(own >= 0, own, np.where(ext >= 0, cat.n + ext, -1))
    db_keys = pl.scan_parquet(ROOT / "data/db/structures.parquet").select("ik14").filter(pl.col("ik14").is_in(corpus["key"].implode())).collect()["ik14"]
    col = {name: i for i, name in enumerate(cat.manifest["prior"])}
    have = np.flatnonzero(truth_row >= 0)
    order = np.argsort(truth_row[have])
    flags = np.zeros((len(truth_row), 3), bool)
    rows = np.asarray(cat.prior[truth_row[have][order]])[:, [col["in_coconut"], col["in_lotus"], col["in_npatlas"]]] > 0
    flags[have[order]] = rows
    audit = pl.read_parquet(OUT / "inputs/absent_np_audit.parquet").select(
        "mol_id", np_absent=pl.col("np_scaf") & (pl.col("np_score") >= 1))
    sub = pl.read_parquet(OUT / "inputs/gnps_sublib_audit.parquet").group_by("mol_id").agg(
        gnps_sub=pl.col("sub").unique().sort(),
        synth=pl.col("sub").str.replace(r"-ALL-PARTITION-\d+$", "").is_in(list(SYNTHESIS)).all())
    corpus = corpus.with_columns(truth_row=pl.Series(truth_row), in_raw_db=pl.col("key").is_in(db_keys.implode()),
                                 np_member=pl.Series(flags.any(axis=1)))
    corpus = corpus.join(audit, on="mol_id", how="left").join(sub, on="mol_id", how="left")
    meta = (
        pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("high_res") & pl.col("adduct").is_in(list(TEST_ADDUCTS)))
    )
    adducts = {a: parse_adduct(a) for a in meta["adduct"].unique().to_list()}
    meta = meta.with_columns(
        neutral=pl.struct("adduct", "precursor_mz").map_elements(
            lambda r: adducts[r["adduct"]].neutral_mass(r["precursor_mz"]), return_dtype=pl.Float64),
        order=_mix(pl.col("spec_id"), SEED),
    )
    counts = np.repeat(list(TEST_SPECTRA_COUNTS), list(TEST_SPECTRA_COUNTS.values()))
    bags = (
        meta.sort("order")
        .group_by("mol_id", "domain")
        .agg(pl.col("scan").alias("all_scans"), pl.col("neutral").alias("neutrals"), pl.col("lib").unique().sort().alias("libs"))
        .with_columns(take=pl.lit(pl.Series(counts)).implode().list.get((_mix(pl.col("mol_id"), SEED + 1) % len(counts)).cast(pl.UInt32)))
        .with_columns(scans=pl.col("all_scans").list.head(pl.col("take")).list.sort(),
                      query_mass=pl.col("neutrals").list.head(pl.col("take")).list.median(),
                      all_mass=pl.col("neutrals").list.median(),
                      all_scans=pl.col("all_scans").list.sort())
        .drop("neutrals", "take")
    )
    table = (
        bags.join(corpus.select("mol_id", "key", "mass", "charge", "n_heavy", "formula", "np_score", "truth_row", "status", "in_raw_db", "np_member", "np_absent", "gnps_sub", "synth"), on="mol_id")
        .join(folds.load().select("mol_id", "family", "cluster", "fold", "buffer"), on="mol_id")
        .with_columns(
            absent=pl.col("truth_row") < 0,
            source=pl.col("libs").list.first(),
            ppm=(pl.col("query_mass") - pl.col("mass")) / pl.col("mass") * 1e6,
        )
        .with_columns(np=pl.when("absent").then(pl.col("np_absent").fill_null(False)).otherwise(pl.col("np_member")),
                      synth=pl.col("synth").fill_null(False))
        .with_columns(store_dropped=pl.col("absent") & (pl.col("status") != 0) & pl.col("in_raw_db"),
                      mass_ok=pl.col("ppm").abs() <= WINDOW_PPM)
        .sort("mol_id", "domain")
        .with_row_index("bag")
    )
    return table


def cell(table: pl.DataFrame) -> pl.Series:
    """The cell name of each bag: presence x {synthesis library, natural product, other} x instrument."""
    return table.select(
        pl.format("{}|{}|{}", pl.when("absent").then(pl.lit("absent")).otherwise(pl.lit("present")),
                  pl.when("synth").then(pl.lit("synth")).when("np").then(pl.lit("np")).otherwise(pl.lit("other")), "domain").alias("cell"))["cell"]


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT / "roster.parquet")


def judged(table: pl.DataFrame) -> pl.DataFrame:
    """The bags that are in a cell."""
    return table.filter(~pl.col("store_dropped") & pl.col("mass_ok"))


if __name__ == "__main__":
    table = build()
    table.write_parquet(OUT / "roster.parquet")
    t = judged(table)
    t = t.with_columns(cell(t))
    summary = {
        "bags": table.height, "store_dropped": int(table["store_dropped"].sum()), "mass_not_ok": int((~table["mass_ok"]).sum()),
        "cells": {r["cell"]: {"bags": r["len"], "families": r["fam"], "clusters": r["clu"]} for r in t.group_by("cell").agg(
            pl.len(), pl.col("family").n_unique().alias("fam"), pl.col("cluster").n_unique().alias("clu")).sort("cell").to_dicts()},
        "timstof_scans_per_bag": dict(sorted(t.filter(pl.col("domain") == "timstof")["scans"].list.len().value_counts().rows())),
    }
    (OUT / "roster.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
