"""MassSpecGym v1.5 (`MassSpecGym1.5.tsv`), read into the competition training file's columns with strict
Zero-NIST / Zero-Proprietary audit.

Input (data/raw/massspecgym/):
  MassSpecGym1.5.tsv  MIT-licensed open benchmark release (explicitly allowed by AGENTS.md / Oct 17 host clarification;
                      RDKit-restandardized SMILES, zero NIST spectra).

All spectra are positive-mode MS/MS (`[M+H]+`, `[M+Na]+`) measured on Orbitrap or QTOF (`high_res_only=True` drops
records with missing instrument type).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi.data.massbank import canonical_adducts
from casmi.data.mona import NIST_RE, PROPRIETARY_RE

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/massspecgym"
TSV = RAW / "MassSpecGym1.5.tsv"
LIB = "massspecgym_ext"
LICENSE = "MIT"
CONTRIBUTOR = "MassSpecGym1.5"

COLUMNS = (
    "accession", "contributor", "license", "spectrum_type", "ingest_lib", "normalized_smiles", "inchikey14",
    "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev",
    "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
    "high_res_only", "admissible", "refusal",
)


def read_release(path: Path = TSV, adduct_spellings: list[str] = ()) -> tuple[pl.DataFrame, dict]:
    """Read `MassSpecGym1.5.tsv` into competition-file columns with provenance audit counts."""
    raw = pl.read_csv(
        path,
        separator="\t",
        columns=[
            "identifier", "mzs", "intensities", "smiles", "inchikey", "formula",
            "precursor_mz", "adduct", "instrument_type", "collision_energy",
        ],
        schema_overrides={
            "identifier": pl.String, "mzs": pl.String, "intensities": pl.String,
            "smiles": pl.String, "inchikey": pl.String, "formula": pl.String,
            "precursor_mz": pl.Float64, "adduct": pl.String, "instrument_type": pl.String,
            "collision_energy": pl.Float64,
        },
    )
    total = raw.height

    names = raw["adduct"].drop_nulls().unique().to_list()
    canonical = canonical_adducts(names, list(adduct_spellings))

    text = pl.concat_str("identifier", "instrument_type", "adduct", separator=" ", ignore_nulls=True)
    refusal = (
        pl.when(text.str.contains(f"(?i){NIST_RE.pattern}")).then(pl.lit("nist_origin"))
        .when(text.str.contains(f"(?i){PROPRIETARY_RE.pattern}")).then(pl.lit("vendor_library"))
        .when(pl.col("smiles").is_null() | (pl.col("inchikey").str.len_bytes() < 14)).then(pl.lit("no_structure"))
        .when(pl.col("precursor_mz").is_null() | (pl.col("precursor_mz") <= 0)).then(pl.lit("no_precursor"))
        .when(pl.col("adduct").replace_strict(canonical, default=None, return_dtype=pl.String).is_null())
        .then(pl.lit("no_adduct"))
        .when(pl.col("instrument_type").is_null()).then(pl.lit("no_instrument"))
        .otherwise(pl.lit(None, pl.String))
    )
    checked = raw.with_columns(refusal=refusal)
    refused_counts = dict(
        checked.filter(pl.col("refusal").is_not_null())
        .group_by("refusal").len().sort("len", descending=True).iter_rows()
    )

    ok = checked.filter(pl.col("refusal").is_null())
    mzs = pl.col("mzs").str.split(",").cast(pl.List(pl.Float64))
    inten = pl.col("intensities").str.split(",").cast(pl.List(pl.Float64))
    ce_list = (
        pl.when(pl.col("collision_energy").is_not_null() & (pl.col("collision_energy") > 0))
        .then(pl.concat_list([pl.col("collision_energy")]))
        .otherwise(pl.lit(None, pl.List(pl.Float64)))
    )

    df = ok.select(
        pl.col("identifier").alias("accession"),
        contributor=pl.lit(CONTRIBUTOR),
        license=pl.lit(LICENSE),
        spectrum_type=pl.lit("MS2"),
        ingest_lib=pl.lit(LIB),
        normalized_smiles=pl.col("smiles"),
        inchikey14=pl.col("inchikey").str.slice(0, 14),
        molecular_formula=pl.col("formula"),
        ionization_mode=pl.lit("positive"),
        instrument_type=pl.col("instrument_type"),
        adduct=pl.col("adduct").replace_strict(canonical, default=None, return_dtype=pl.String),
        precursor_mz=pl.col("precursor_mz"),
        collision_energy_ev=ce_list,
        collision_energy_orig_units=pl.when(ce_list.is_not_null()).then(pl.lit("eV")).otherwise(pl.lit("unknown")),
        ms2_mzs=mzs,
        ms2_normalized_intensities=inten.list.eval(pl.element() / pl.element().max()),
        base_peak_intensity=inten.list.max(),
        high_res_only=pl.lit(True),
        admissible=pl.lit(True),
        refusal=pl.lit(None, pl.String),
    ).select(*COLUMNS)

    audit = {
        "records": total,
        "admissible": df.height,
        "refused": refused_counts,
        "license": LICENSE,
    }
    return df, audit
