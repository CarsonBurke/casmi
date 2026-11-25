"""Audit clean-z-other coverage in raw DB rows that the live isomer index omitted."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import REASONS, describe_many
from casmi.eval.candidates import BUCKET, window_buckets
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_open_catalogue_audit import C3, EXTERNAL, PPM, _formula_map
from scripts.iso_rag.c1_census import checked, output, read
from scripts.iso_rag.source_audit import exact_hits, take_database_rows

SOURCE = "db_raw_omitted"
POOL = "z_other"
INSIDE = "zenodo_owner_already_in_competition_enveda"
OUTSIDE = "zenodo_measured_MS2_owner_outside_competition_enveda"


def raw_formula_windows(raw: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Use the raw catalogue's recorded retrieval mass for each formula option."""
    ratio = PPM * 1e-6
    observed = window_buckets(queries.select("qid", "query_mass").filter(pl.col("query_mass").is_finite())
                              .with_columns(lo=pl.col("query_mass") * (1 - ratio),
                                            hi=pl.col("query_mass") * (1 + ratio)))
    masses = (raw.select("formula", "mono").drop_nulls().unique()
              .with_columns(bucket=(pl.col("mono") * BUCKET).floor().cast(pl.Int64)))
    return (masses.join(observed, on="bucket").filter(pl.col("mono").is_between(pl.col("lo"), pl.col("hi")))
            .select("qid", "formula").unique().sort("qid", "formula"))


def label_raw(base: pl.DataFrame, raw: pl.DataFrame, window: pl.DataFrame, exact: pl.DataFrame) -> pl.DataFrame:
    ratio = PPM * 1e-6
    matches = (base.select("qid", "truth_key", "truth_formula", "query_mass").join(
        exact, left_on="truth_key", right_on="metric_key")
        .with_columns(same_formula=(pl.col("formula") == pl.col("truth_formula")).fill_null(False),
                      in_window=pl.col("mono").is_between(pl.col("query_mass") * (1 - ratio),
                                                          pl.col("query_mass") * (1 + ratio)))
        .group_by("qid").agg(raw_exact_key=(pl.len() > 0), raw_exact_formula=pl.col("same_formula").any(),
                              raw_exact_key_10ppm=pl.col("in_window").any(),
                              raw_exact_formula_10ppm=(pl.col("same_formula") & pl.col("in_window")).any()))
    formula = raw["formula"].drop_nulls().unique()
    formula_window = (base.select("qid", formula="truth_formula").join(window, on=["qid", "formula"], how="semi")
                      .select("qid").with_columns(raw_formula_10ppm=pl.lit(True)))
    return (base.join(matches, on="qid", how="left", validate="1:1")
            .join(formula_window, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("raw_formula_10ppm", "raw_exact_key", "raw_exact_formula", "raw_exact_key_10ppm",
                                 "raw_exact_formula_10ppm").fill_null(False),
                          raw_formula_present=pl.col("truth_formula").is_in(formula.implode()).fill_null(False))
            .sort("qid"))


def enveda_tiers(data: Path, audit: Path, baseline: dict, per_query: Path) -> tuple[pl.DataFrame, dict]:
    root = data / EXTERNAL / "source-spectra-fast"
    manifest = root / "manifest.json"
    checked(manifest, baseline["inputs"]["sources"][root.name]["manifest"])
    metadata = output(root, read(manifest), "enveda180.parquet")
    exact = (pl.scan_parquet(output(audit, baseline, "exact-witnesses.parquet")).filter(source="enveda180")
             .select("smiles", "metric_key").unique().collect())
    raw = (pl.scan_parquet(metadata).select("smiles", "provenance").unique().collect(engine="streaming")
           .join(exact, on="smiles"))
    if set(raw["provenance"].unique()) - {INSIDE, OUTSIDE}:
        raise ValueError("an unrecognized Enveda structure release lane contains exact held keys")
    membership = raw.group_by("metric_key").agg(competition_owner=(pl.col("provenance") == INSIDE).any(),
                                                  extra_public_owner=(pl.col("provenance") == OUTSIDE).any())
    return ((pl.scan_parquet(per_query).filter(source="enveda180").filter("exact_present")
             .select("pool", "qid", "truth_key", "exact_formula_in_window").collect()
             .join(membership, left_on="truth_key", right_on="metric_key", how="left", validate="m:1")
             .sort("pool", "qid")), {"manifest": receipt.file_digest(manifest), "metadata": receipt.file_digest(metadata)})


def run(data: Path, audit: Path, out: Path) -> dict:
    manifest = audit / "manifest.json"
    baseline = read(manifest)
    if baseline["format"] != "c3-open-catalogue-audit-v1":
        raise ValueError("expected the signed open catalogue baseline")
    per_query = output(audit, baseline, "per-query.parquet")
    known = (pl.scan_parquet(per_query).filter(pool=POOL, source="db_index").select(
        "qid", "query_mass").collect().sort("qid"))
    if known.height != 534 or known["qid"].is_duplicated().any():
        raise ValueError("raw DB follow-up expects the 534 clean-z-other query acquisitions")
    db = checked(data / "db/structures.parquet", baseline["inputs"]["db"])
    index = checked(data / "e2s/isomers/meta.json", baseline["inputs"]["isomer_index"])
    map_path = index.with_name("db_to_row.npy")
    db_to_row = np.load(map_path, mmap_mode="r", allow_pickle=False)
    if db_to_row.ndim != 1 or len(db_to_row) != read(index)["database"]["rows"]:
        raise ValueError("raw row map addresses another primary database")
    omitted = np.flatnonzero(db_to_row < 0)
    raw = take_database_rows(db, omitted, columns=("ik14", "smiles", "formula", "mono"))
    formulas = _formula_map(raw["formula"]).drop("mono")
    raw = (raw.rename({"formula": "reported"}).join(formulas, on="reported", how="left", validate="m:1")
           .drop("reported").with_columns(source=pl.lit(SOURCE), metric_key=pl.lit(None, pl.String)))
    windows = raw_formula_windows(raw, known)
    windows.write_parquet(out / "raw-formula-windows.parquet")
    window_binding = receipt.file_digest(out / "raw-formula-windows.parquet")
    print(f"Sealed {windows.height:,} raw formula windows across {raw.height:,} omitted database rows.", flush=True)

    path = checked(_truth_path(data / C3), baseline["inputs"]["clean_labels"])
    truth = (pl.scan_parquet(path).filter(panel="clean_z", pool=POOL).select(
        "qid", truth_key="mkey", truth_smiles="smiles").collect().sort("qid"))
    base = (pl.scan_parquet(per_query).filter(pool=POOL, source="db_index").select(
        "qid", "truth_key", "truth_formula", "query_mass", native_formula_present="formula_present",
        native_formula_10ppm=pl.col("formula_rank").is_not_null(), native_exact="exact_present",
        native_exact_formula_10ppm="exact_formula_in_window").collect().sort("qid"))
    live = (pl.scan_parquet(per_query).filter(pool=POOL, source="db_live_index").select(
        "qid", live_exact="exact_present", live_exact_formula_10ppm="exact_formula_in_window").collect())
    if not truth.select("qid", "truth_key").equals(base.select("qid", "truth_key")):
        raise ValueError("raw catalogue truth roster differs from the prior sealed baseline")
    workers = min(grant(), 4)
    exact = exact_hits(raw, truth.select("truth_key", "truth_smiles").unique(), workers).sort("metric_key", "ik14")
    statuses = describe_many(exact["smiles"].to_list(), workers)["status"]
    exact = exact.with_columns(pl.Series("index_rejection", [REASONS[int(status)] for status in statuses], dtype=pl.String))
    joined = label_raw(base.join(live, on="qid", validate="1:1"), raw, windows, exact)
    joined.write_parquet(out / "raw-read.parquet")
    exact.write_parquet(out / "raw-exact-witnesses.parquet")
    enveda, enveda_binding = enveda_tiers(data, audit, baseline, per_query)
    enveda.write_parquet(out / "enveda-source-tiers.parquet")
    metrics = joined.select(
        queries=pl.len(), raw_exact_key=pl.col("raw_exact_key").sum(),
        raw_exact_formula=pl.col("raw_exact_formula").sum(), raw_exact_key_10ppm=pl.col("raw_exact_key_10ppm").sum(),
        raw_exact_formula_10ppm=pl.col("raw_exact_formula_10ppm").sum(),
        raw_new_exact_over_index=(pl.col("raw_exact_key") & ~pl.col("native_exact")).sum(),
        raw_new_exact_over_live=(pl.col("raw_exact_key") & ~pl.col("live_exact")).sum(),
        raw_new_reach_over_live=(pl.col("raw_exact_formula_10ppm") & ~pl.col("live_exact_formula_10ppm")).sum(),
        raw_formula_present=pl.col("raw_formula_present").sum(), raw_formula_10ppm=pl.col("raw_formula_10ppm").sum(),
        raw_new_formula_over_index=(pl.col("raw_formula_present") & ~pl.col("native_formula_present")).sum(),
        raw_new_formula_10ppm_over_index=(pl.col("raw_formula_10ppm") & ~pl.col("native_formula_10ppm")).sum(),
    ).row(0, named=True)
    enveda_summary = enveda.group_by("pool").agg(
        exact_keys=pl.len(), competition_owner=pl.col("competition_owner").sum(), extra_public_owner=pl.col("extra_public_owner").sum(),
        extra_public_owner_only=(pl.col("extra_public_owner") & ~pl.col("competition_owner")).sum(),
        exact_10ppm=pl.col("exact_formula_in_window").sum(),
    ).sort("pool").to_dicts()
    return {"format": "c3-open-catalogue-omissions-v1", "raw_omitted_rows": int(len(omitted)), "metrics": metrics,
            "enveda_metadata_tiers": enveda_summary,
            "inputs": {"baseline": receipt.file_digest(manifest), "database": baseline["inputs"]["db"],
                       "isomer_index": baseline["inputs"]["isomer_index"], "map": receipt.file_digest(map_path),
                       "enveda": enveda_binding, "clean_labels": baseline["inputs"]["clean_labels"]},
            "policy": {"ppm": PPM, "raw_mass": "Stored raw catalogue mono and recorded-adduct median query mass.",
                       "scope": "Retrospective exact keys and candidate availability in raw omitted rows only.",
                       "enveda": "Signed public structure-label metadata by depositor ownership tier, outside the primary open union."},
            "outputs": {"raw-formula-windows.parquet": window_binding} | {
                name: receipt.file_digest(out / name) for name in ("raw-read.parquet", "raw-exact-witnesses.parquet",
                                                                 "enveda-source-tiers.parquet")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(args.out.resolve()) as out, usage.Scope() as measured:
        report = run(args.data.resolve(), args.audit.resolve(), out)
        report["usage"] = measured.report()
        receipt.write(out / "manifest.json", report)
    print(report["metrics"], report["enveda_metadata_tiers"], flush=True)


if __name__ == "__main__":
    main()
