from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.core.chem import parse_adduct
from casmi.core.data.domains import instrument_domain

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/raw/massbank"
MSP = RAW / "MassBank_NISTformat.msp"
CATALOG = RAW / "MassBank.json"
LIB = "massbank_ext"

OPEN_LICENSES = frozenset({
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/licenses/by-sa/4.0",
    "https://creativecommons.org/licenses/by-nc/4.0",
    "https://creativecommons.org/licenses/by-nc-sa/4.0",
    "https://www.govdata.de/dl-de/by-2-0",
})
NIST_ORIGIN = re.compile(r"\bNIST\b", re.IGNORECASE)
NCE_REFERENCE_MZ = 500.0
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _records(path: Path) -> Iterator[tuple[dict[str, str], list[str]]]:
    meta: dict[str, str] = {}
    peaks: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                if meta:
                    yield meta, peaks
                meta, peaks = {}, []
            elif "Num Peaks" in meta:
                peaks.append(line)
            elif ":" in line:
                key, value = line.split(":", 1)
                meta.setdefault(key.strip(), value.strip())
    if meta:
        yield meta, peaks


def _peaks(lines: list[str]) -> tuple[list[float], list[float]]:
    mz, intensity = [], []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            mz.append(float(parts[0]))
            intensity.append(float(parts[1]))
    top = max(intensity, default=0.0)
    return mz, [v / top for v in intensity] if top > 0 else intensity


def _float(text: str | None) -> float | None:
    match = _NUMBER.search(text or "")
    return float(match.group()) if match else None


def collision_energy(text: str | None, precursor_mz: float | None, domain: str) -> tuple[list[float] | None, str]:
    values = [float(v) for v in _NUMBER.findall(text or "")]
    lowered = (text or "").lower()
    if not values or "kv" in lowered:
        return None, "unknown"
    if "%" in lowered or "nominal" in lowered or "nce" in lowered:
        unit = "NCE"
    elif "ev" in lowered:
        unit = "eV"
    elif re.search(r"\dv|\sv\b|v$", lowered):
        unit = "V"
    else:
        unit = "NCE" if domain in ("orbitrap", "itft") else "eV"
    if unit == "NCE":
        if precursor_mz is None:
            return None, unit
        values = [round(v * precursor_mz / NCE_REFERENCE_MZ, 1) for v in values]
    return values, unit


def _identity(smiles: str | None) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)[:14] or None
    except (ValueError, RuntimeError):
        return None


def licenses(catalog: Path = CATALOG) -> pl.DataFrame:
    entries = json.loads(catalog.read_text())
    return pl.DataFrame([(e["identifier"], e.get("license"), e.get("citation")) for e in entries
                         if e.get("@type") == "Dataset"],
                        schema={"accession": pl.String, "license": pl.String, "citation": pl.String}, orient="row")


def canonical_adducts(names: list[str], spellings: list[str]) -> dict[str, str]:
    by_ion: dict[tuple, str] = {}
    for spelling in spellings:
        ion = parse_adduct(spelling)
        if ion is not None:
            by_ion.setdefault((ion.n_mol, ion.delta, ion.charge), spelling)
    out = {}
    for name in names:
        ion = parse_adduct(name)
        if ion is not None:
            out[name] = by_ion.get((ion.n_mol, ion.delta, ion.charge), name)
    return out


def read_release(msp: Path = MSP, catalog: Path = CATALOG, adduct_spellings: list[str] = ()) -> pl.DataFrame:
    rows = []
    for meta, peak_lines in _records(msp):
        mz, intensity = _peaks(peak_lines)
        precursor = _float(meta.get("PrecursorMZ"))
        instrument = meta.get("Instrument_type")
        energies, unit = collision_energy(meta.get("Collision_energy"), precursor, instrument_domain(instrument))
        accession = meta["DB#"]
        rows.append({
            "accession": accession, "contributor": accession.split("-")[1], "name": meta.get("Name"),
            "spectrum_type": meta.get("Spectrum_type"), "normalized_smiles": meta.get("SMILES") or None,
            "ionization_mode": (meta.get("Ion_mode") or "").lower() or None, "instrument_type": instrument,
            "adduct": meta.get("Precursor_type"), "precursor_mz": precursor, "collision_energy_ev": energies,
            "collision_energy_orig_units": unit, "ms2_mzs": mz, "ms2_normalized_intensities": intensity,
        })
    schema = {"collision_energy_ev": pl.List(pl.Float64), "ms2_mzs": pl.List(pl.Float64),
              "ms2_normalized_intensities": pl.List(pl.Float64), "precursor_mz": pl.Float64}
    records = pl.DataFrame(rows, schema_overrides=schema)
    catalog_rows = licenses(catalog)
    missing = records.join(catalog_rows, on="accession", how="anti")
    if missing.height:
        raise ValueError(f"{missing.height} records are not in the catalog (another release?): "
                         f"{missing['accession'].head(3).to_list()}")
    records = records.join(catalog_rows, on="accession", how="left", maintain_order="left")
    adducts = canonical_adducts(records["adduct"].drop_nulls().unique().to_list(), list(adduct_spellings))
    smiles = records["normalized_smiles"].unique().drop_nulls().to_list()
    ik14 = dict(zip(smiles, map(_identity, smiles), strict=True))
    nist = pl.any_horizontal(pl.col(c).fill_null("").str.contains(f"(?i){NIST_ORIGIN.pattern}")
                             for c in ("accession", "name", "citation"))
    records = records.with_columns(
        ingest_lib=pl.lit(LIB),
        inchikey14=pl.col("normalized_smiles").replace_strict(ik14, default=None, return_dtype=pl.String),
        adduct=pl.col("adduct").replace_strict(adducts, default=None, return_dtype=pl.String),
        molecular_formula=pl.lit(None, pl.String),
        base_peak_intensity=pl.lit(None, pl.Float64),
        refusal=pl.when(nist).then(pl.lit("nist_origin"))
        .when(pl.col("license").is_null()).then(pl.lit("unlicensed"))
        .when(~pl.col("license").is_in(list(OPEN_LICENSES))).then(pl.lit("license_not_open")),
    )
    return records.with_columns(admissible=pl.col("refusal").is_null())


def admissibility(records: pl.DataFrame) -> dict:
    refused = records.filter(~pl.col("admissible"))
    return {
        "records": records.height,
        "admissible": int(records["admissible"].sum()),
        "refused": dict(refused.group_by("refusal").len().sort("len", descending=True).iter_rows()),
        "refused_by_contributor": dict(refused.group_by("contributor").len().sort("len", descending=True).iter_rows()),
        "by_license": dict(records.group_by(pl.col("license").fill_null("none")).len()
                           .sort("len", descending=True).iter_rows()),
    }


def ion_mode_consistent(records: pl.DataFrame) -> pl.Series:
    sign = {a: int(np.sign(parse_adduct(a).charge)) for a in records["adduct"].drop_nulls().unique().to_list()}
    charge = records["adduct"].replace_strict(sign, default=None, return_dtype=pl.Int64)
    mode = records["ionization_mode"].replace_strict({"positive": 1, "negative": -1}, default=None,
                                                     return_dtype=pl.Int64)
    return (mode == charge).fill_null(True)
