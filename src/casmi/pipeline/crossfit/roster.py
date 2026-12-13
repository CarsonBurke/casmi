from __future__ import annotations

import json
import re

import numpy as np
import polars as pl

from casmi.core.chem import ELECTRON, TEST_ADDUCTS, parse_adduct
from casmi.pipeline.crossfit import OUT, ROOT, folds

TEST_SPECTRA_COUNTS = {1: 55, 2: 97, 3: 99, 4: 106, 5: 24, 6: 14, 7: 5}
WINDOW_PPM = 10.0
SYNTHESIS = (
    "GNPS-ALKYLAMINES-LIBRARY", "GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY", "GNPS-ION-MOBILITY-LIBRARY",
    "GNPS-N-ACYL-LIPIDS-MASSQL", "ECG-ACYL-AMIDES-C4-C24-LIBRARY", "ECG-ACYL-ESTERS-C4-C24-LIBRARY",
    "3-HYDROXY-ACYL-AMIDES-LIBRARY", "MULTIPLEX-SYNTHESIS-LIBRARY", "GNPS-SYNTHESIS-CARNITINES",
)
SEED = 20261212


def synthetic(sub: pl.Expr) -> pl.Expr:
    return sub.str.contains("^(?:" + "|".join(re.escape(name) for name in SYNTHESIS) + ")(?:[-_].*)?$")


def _mix(x: pl.Expr, salt: int) -> pl.Expr:
    return ((x.cast(pl.UInt64) + salt) * 0x9E3779B97F4A7C15 // 65536) % (1 << 61)


def select_bag_scans(meta: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    libs = meta.group_by("mol_id", "domain").agg(pl.col("lib").unique().sort().alias("libs"))
    per_lib = (
        meta.group_by("mol_id", "domain", "lib")
        .agg(pl.len().alias("_n_lib"))
        .sort(["mol_id", "domain", "_n_lib", "lib"], descending=[False, False, True, False])
        .unique(["mol_id", "domain"], keep="first")
        .select("mol_id", "domain", "lib")
    )
    single = meta.join(per_lib, on=["mol_id", "domain", "lib"], how="semi").with_columns(pl.col("lib").alias("source"))
    counts = np.repeat(list(TEST_SPECTRA_COUNTS), list(TEST_SPECTRA_COUNTS.values()))
    adduct_n = single.group_by("mol_id", "domain", "adduct").agg(pl.len().alias("_add_n"))
    ordered = (
        single.join(adduct_n, on=["mol_id", "domain", "adduct"], how="left")
        .with_columns(
            _scan_ord=_mix(pl.col("spec_id"), seed),
            _add_ord=pl.struct("mol_id", "adduct").hash(seed=seed + 2),
        )
        .sort(["mol_id", "domain", "_add_n", "_add_ord", "_scan_ord"], descending=[False, False, True, False, False])
    )
    return (
        ordered.group_by("mol_id", "domain", "source", maintain_order=True)
        .agg(pl.col("scan").alias("all_scans"), pl.col("neutral").alias("neutrals"))
        .join(libs, on=["mol_id", "domain"], how="left")
        .with_columns(take=pl.lit(pl.Series(counts)).implode().list.get((_mix(pl.col("mol_id"), seed + 1) % len(counts)).cast(pl.UInt32)))
        .with_columns(
            scans=pl.col("all_scans").list.head(pl.col("take")).list.sort(),
            query_mass=pl.col("neutrals").list.head(pl.col("take")).list.median(),
            all_mass=pl.col("neutrals").list.median(),
            all_scans=pl.col("all_scans").list.sort(),
        )
        .drop("neutrals", "take")
    )


def build() -> pl.DataFrame:
    from casmi.core.cache import CACHE, ValueStore
    from casmi.pipeline.crossfit import pack

    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet").sort("mol_id")
    np_score = ValueStore(CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(corpus["smiles"])
    anchors = ROOT / "data/e2s/isomers/anchors"
    corpus = corpus.join(np_score, on="smiles", how="left", maintain_order="left").with_columns(
        own=pl.Series(np.load(anchors / "own.npy")),
        status=pl.Series(np.load(anchors / "status.npy")),
        group=pl.Series(np.load(anchors / "group.npy")),
    )
    from casmi.pipeline.crossfit.catalogue import Catalogue

    cat = Catalogue()
    ext = cat.ext_row_of(corpus["key"].to_list())
    own = corpus["own"].to_numpy()
    truth_row = np.where(own >= 0, own, np.where(ext >= 0, cat.n + ext, -1))
    names = pl.concat_list("key", "train_ik14s").list.drop_nulls()
    known = corpus.select(names.explode().unique())["key"]
    db_keys = pl.scan_parquet(ROOT / "data/db/structures.parquet").select("ik14").filter(pl.col("ik14").is_in(known.implode())).collect()["ik14"]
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
        synth=synthetic(pl.col("sub")).fill_null(False).all())
    corpus = corpus.with_columns(truth_row=pl.Series(truth_row), in_raw_db=names.list.eval(pl.element().is_in(db_keys.implode())).list.any(),
                                 np_member=pl.Series(flags.any(axis=1)))
    corpus = corpus.join(audit, on="mol_id", how="left").join(sub, on="mol_id", how="left")
    meta = (
        pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("high_res") & pl.col("adduct").is_in(list(TEST_ADDUCTS)))
    )
    shared = pack.find_shared_store_scans(meta["scan"].to_numpy(), meta["mol_id"].to_numpy())
    meta = meta.filter(pl.Series(~shared))
    adduct_names = meta["adduct"].unique().to_list()
    parsed = {a: parse_adduct(a) for a in adduct_names}
    adduct_tbl = pl.DataFrame({
        "adduct": adduct_names,
        "_abs_z": [float(abs(parsed[a].charge)) for a in adduct_names],
        "_z_e_minus_d": [float(parsed[a].charge * ELECTRON - parsed[a].delta_mass) for a in adduct_names],
        "_n_mol": [float(parsed[a].n_mol) for a in adduct_names],
    })
    meta = (
        meta.join(adduct_tbl, on="adduct", how="left")
        .with_columns(neutral=(pl.col("precursor_mz") * pl.col("_abs_z") + pl.col("_z_e_minus_d")) / pl.col("_n_mol"))
        .drop("_abs_z", "_z_e_minus_d", "_n_mol")
    )
    bags = select_bag_scans(meta, SEED)
    table = (
        bags.join(corpus.select("mol_id", "key", "mass", "charge", "n_heavy", "formula", "np_score", "truth_row", "status", "in_raw_db", "np_member", "np_absent", "gnps_sub", "synth"), on="mol_id")
        .join(folds.load().select("mol_id", "family", "cluster", "fold", "buffer"), on="mol_id")
        .with_columns(
            absent=pl.col("truth_row") < 0,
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
    return table.select(
        pl.format("{}|{}|{}", pl.when("absent").then(pl.lit("absent")).otherwise(pl.lit("present")),
                  pl.when("synth").then(pl.lit("synth")).when("np").then(pl.lit("np")).otherwise(pl.lit("other")), "domain").alias("cell"))["cell"]


def natural(table: pl.DataFrame) -> pl.Series:
    return table.select((pl.col("np") & ~pl.col("synth")).alias("natural"))["natural"]


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT / "roster.parquet")


def judged(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(~pl.col("store_dropped"))


if __name__ == "__main__":
    table = build()
    tmp = OUT / "roster.tmp.parquet"
    table.write_parquet(tmp)
    tmp.replace(OUT / "roster.parquet")
    t = judged(table)
    t = t.with_columns(cell(t))
    summary = {
        "fold_generation": folds.generation(),
        "single_library": True,
        "bags": table.height,
        "store_dropped": int(table["store_dropped"].sum()),
        "mass_not_ok": int((~table["mass_ok"]).sum()),
        "cells": {r["cell"]: {"bags": r["len"], "families": r["fam"], "clusters": r["clu"]} for r in t.group_by("cell").agg(
            pl.len(), pl.col("family").n_unique().alias("fam"), pl.col("cluster").n_unique().alias("clu")).sort("cell").to_dicts()},
        "timstof_scans_per_bag": dict(sorted(t.filter(pl.col("domain") == "timstof")["scans"].list.len().value_counts().rows())),
    }
    tmp_j = OUT / "roster.tmp.json"
    tmp_j.write_text(json.dumps(summary, indent=2) + "\n")
    tmp_j.replace(OUT / "roster.json")
    print(json.dumps(summary))
