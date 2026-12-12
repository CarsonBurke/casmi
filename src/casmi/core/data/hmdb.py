"""HMDB's experimental MS/MS release, read into the competition training file's columns, with each record's
admissibility traced to the record HMDB copied.

Inputs (data/raw/hmdb/):
  msms_experimental/hmdb_experimental_msms_spectra.zip  one XML file per spectrum (HMDB 5.0, 2023-07-01;
                                                       CC BY-NC 4.0, allowed by the host's Oct 17 clarification)
  structures.zip                                        structures.sdf: each metabolite's SMILES by HMDB id
and, to trace the records HMDB copied, MassBank's release (`casmi.data.massbank.read_release`) and MoNA's LC-MS/MS
export (data/raw/mona/MoNA-export-LC-MS-MS_Spectra-msp.zip), read for the referenced records only.

HMDB measured few of these spectra itself. A record names where it came from in `data-source`/`data-source-id`
(MoNA, MassBank, GNPS, iTree, HMDB) or only in free text (`notes`, its references: CannabisDB spectra "from NIST14",
the Bruker-Sumner MetaboBASE library, MoNA, MassBank, GNPS, HMDB's own triple-quadrupole runs). Only the first kind
carries a precursor m/z (`adduct-mass`) and an ion type (`adduct`, [M+H]+ or [M-H]-). A record is admissible when
(`REFUSALS`, in order):
  * it is experimental (`predicted` false);
  * nothing names NIST (`NIST_ORIGIN`, release numbers included) or a vendor or commercial library (`VENDOR`) in its own text or in
    the copied record's (MoNA comments, MassBank accession, name and citation), and its source is not iTree;
  * the copied record is found: by accession in MassBank's catalog (its id is a MassBank accession's last part,
    unambiguous), else by DB# in the MoNA export; HMDB's own records (source HMDB) are their own origin. A record
    that names no source id is untraced, whatever its text says: its provenance cannot be checked;
  * the copied record grants use: MassBank's admissibility (`massbank.OPEN_LICENSES`, no NIST), or a MoNA
    `license=` comment among `MONA_LICENSES` (no ND: a library entry is a derivative; none given is refused, as
    MassBank's unlicensed records are);
  * HMDB's structure is the copied record's (InChIKey first block) and its ion type is the copied record's: a
    relabelled copy is a second label of one measurement;
  * it has a precursor m/z and an ion type.
Collision energies and the instrument come from the copied record where it has them (HMDB's XML keeps only a bare
number and an analyser class), converted as MassBank's (`massbank.collision_energy`).

Every record is labelled by the release it was copied from (`LIBS`), whose conventions (and model conditioning row,
`casmi.spectra.LIB_ALIASES`) it shares. `high_res_only` asks `casmi.data.library_build` to keep only high-resolution
spectra of this release.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl

from casmi.data.domains import instrument_domain
from casmi.data.massbank import _identity, canonical_adducts, collision_energy

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/raw/hmdb"
ZIP = RAW / "msms_experimental/hmdb_experimental_msms_spectra.zip"
STRUCTURES = RAW / "structures.zip"
MONA = ROOT / "data/raw/mona/MoNA-export-LC-MS-MS_Spectra-msp.zip"
LICENSE = "https://creativecommons.org/licenses/by-nc/4.0/"
LIBS = {"MassBank": "hmdb-massbank_ext", "MoNA": "hmdb-mona_ext", "GNPS": "hmdb-gnps_ext", "HMDB": "hmdb_ext"}
# NIST with or without a release number (CannabisDB's notes say "from NIST14"; MassBank's word match would miss it).
NIST_ORIGIN = re.compile(r"\bNIST\d*\b", re.IGNORECASE)
VENDOR = re.compile(r"metabobase|sumner library|bruker\.com|\bitree\b|mzcloud|wiley|\bvendor\b", re.IGNORECASE)
# MoNA's free-text license spellings that grant use (NC allowed since the Oct 17 clarification; ND is not).
MONA_LICENSES = frozenset({"CC0", "CC BY", "CC-BY", "CC BY-SA", "CC BY SA", "CC BY-NC", "CC BY-NC-SA", "CC BY-SA NC"})
REFUSALS = ("predicted", "nist_origin", "vendor_library", "untraced_source", "unlicensed", "license_not_open",
            "label_differs_from_source", "adduct_differs_from_source", "no_precursor")
ADDUCTS = {"M+H": "[M+H]+", "M-H": "[M-H]-"}
COLUMNS = ("accession", "contributor", "license", "spectrum_type", "ingest_lib", "normalized_smiles", "inchikey14",
           "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev",
           "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
           "high_res_only", "admissible", "refusal", "hmdb_id", "source", "source_id", "src_found")
_MONA_FIELDS = ("Name", "InChIKey", "Precursor_type", "Instrument_type", "Collision_energy", "Comments")
_MONA_LICENSE = re.compile(r'"license=([^"]*)"')


def _text(node: ET.Element, tag: str) -> str | None:
    child = node.find(tag)
    if child is None or child.get("nil") == "true":
        return None
    return (child.text or "").strip() or None


def spectra(path: Path = ZIP) -> Iterator[dict]:
    """Each XML file of the release, one at a time, as a dict of its fields and peaks. Files declaring a DTD or
    entities (none does) are an error: the parser expands no external entity, and none is expected."""
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            data = archive.read(info)
            if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
                raise ValueError(f"{info.filename} declares a DTD")
            root = ET.fromstring(data)
            refs = root.findall("references/reference")
            peaks = [(float(p.findtext("mass-charge")), float(p.findtext("intensity")))
                     for p in root.findall("ms-ms-peaks/ms-ms-peak")]
            yield {
                "accession": info.filename.removesuffix("_experimental.xml"),
                "hmdb_id": _text(root, "database-id"), "predicted": _text(root, "predicted"),
                "source": _text(root, "data-source"), "source_id": _text(root, "data-source-id"),
                "notes": _text(root, "notes"), "ionization_mode": _text(root, "ionization-mode"),
                "hmdb_instrument": _text(root, "instrument-type"), "analyzer": _text(root, "analyzer-type"),
                "hmdb_energy": _text(root, "collision-energy-voltage"), "hmdb_adduct": _text(root, "adduct"),
                "adduct_mass": _text(root, "adduct-mass"),
                "references": " | ".join(" ".join(filter(None, (r.findtext("database"), r.findtext("ref-text"))))
                                         for r in refs),
                "ms2_mzs": [mz for mz, _ in peaks], "intensity": [v for _, v in peaks],
            }


def structures(path: Path = STRUCTURES, ids: Iterable[str] | None = None) -> pl.DataFrame:
    """(hmdb_id, smiles) of structures.sdf's metabolites (those of `ids`)."""
    wanted = None if ids is None else set(ids)
    rows, record, key = [], {}, None
    with zipfile.ZipFile(path) as archive, archive.open("structures.sdf") as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
            line = line.rstrip("\r\n")
            if line == "$$$$":
                if wanted is None or record.get("HMDB_ID") in wanted:
                    rows.append((record.get("HMDB_ID"), record.get("SMILES")))
                record, key = {}, None
            elif line.startswith("> <"):
                key = line[3:line.index(">", 3)]
                key = key if key in ("HMDB_ID", "SMILES") else None
            elif key is not None and line:
                record[key] = line
                key = None
    return pl.DataFrame(rows, schema={"hmdb_id": pl.String, "smiles": pl.String}, orient="row")


def mona_records(path: Path, ids: Iterable[str]) -> pl.DataFrame:
    """Metadata (`_MONA_FIELDS`, no peaks) of the MoNA export's records whose DB# is in `ids`, streamed."""
    wanted = set(ids)
    rows, meta, in_peaks = [], {}, False
    with zipfile.ZipFile(path) as archive:
        stream = io.TextIOWrapper(archive.open(archive.infolist()[0]), encoding="utf-8", errors="replace")
        for line in stream:
            if line == "\n":
                if meta.get("DB#") in wanted:
                    rows.append(meta)
                meta, in_peaks = {}, False
            elif not in_peaks:
                key, _, value = line.partition(":")
                if key == "Num Peaks":
                    in_peaks = True
                elif (key == "DB#" or key in _MONA_FIELDS) and key not in meta:
                    meta[key] = value.strip()
    if meta.get("DB#") in wanted:
        rows.append(meta)
    schema = {"DB#": pl.String} | {k: pl.String for k in _MONA_FIELDS}
    return pl.DataFrame(rows, schema=schema).unique("DB#", keep="first", maintain_order=True)


def _sources(records: pl.DataFrame, massbank: pl.DataFrame, mona: pl.DataFrame) -> pl.DataFrame:
    """`records` with the copied record's fields (src_*): MassBank's by accession suffix (unambiguous ones), else
    MoNA's by DB#."""
    suffix = pl.col("accession").str.extract(r"-([^-]+)$")
    mb = (massbank.with_columns(source_id=suffix).filter(pl.col("source_id").is_unique())
          .select("source_id", src_found=pl.lit("massbank"), src_name=pl.col("name"), src_accession=pl.col("accession"),
                  src_text=pl.concat_str(pl.col("accession"), pl.col("name"), pl.col("citation"), separator=" ",
                                         ignore_nulls=True),
                  src_ik14=pl.col("inchikey14"), src_adduct=pl.col("adduct"), src_instrument=pl.col("instrument_type"),
                  src_energy=pl.col("collision_energy_ev"), src_energy_units=pl.col("collision_energy_orig_units"),
                  src_license=pl.col("license"), src_refusal=pl.col("refusal")))
    mo = mona.select(
        pl.col("DB#").alias("source_id"), src_found=pl.lit("mona"), src_name=pl.col("Name"),
        src_accession=pl.col("DB#"),
        src_text=pl.concat_str(pl.col("Name"), pl.col("Comments"), separator=" ", ignore_nulls=True),
        src_ik14=pl.col("InChIKey").str.slice(0, 14), src_adduct=pl.col("Precursor_type"),
        src_instrument=pl.col("Instrument_type"), src_energy_text=pl.col("Collision_energy"),
        src_license=pl.col("Comments").str.extract(_MONA_LICENSE.pattern))
    found = records.join(mb, on="source_id", how="left", maintain_order="left")
    rest = found.filter(pl.col("src_found").is_null()).select(records.columns).join(
        mo, on="source_id", how="left", maintain_order="left")
    return pl.concat([found.filter(pl.col("src_found").is_not_null()), rest], how="diagonal_relaxed").sort("row")


def read_release(path: Path = ZIP, structures_path: Path = STRUCTURES, massbank: pl.DataFrame | None = None,
                 mona_path: Path = MONA, adduct_spellings: list[str] = ()) -> pl.DataFrame:
    """Every record of the release, in its order, as competition-file rows with admissibility (module docstring).
    `massbank` is `casmi.data.massbank.read_release`'s records (with their `name` and `citation`)."""
    records = pl.DataFrame(list(spectra(path)), schema_overrides={
        "ms2_mzs": pl.List(pl.Float64), "intensity": pl.List(pl.Float64)}, infer_schema_length=None
    ).with_row_index("row")
    ids = records["source_id"].drop_nulls().unique().to_list()
    mona = mona_records(mona_path, ids)
    if massbank is None:
        massbank = pl.DataFrame(schema={c: pl.String for c in ("accession", "name", "citation", "inchikey14", "adduct",
                                                              "instrument_type", "license", "refusal",
                                                              "collision_energy_orig_units")}
                                | {"collision_energy_ev": pl.List(pl.Float64)})
    records = _sources(records, massbank, mona)

    smiles = structures(structures_path, records["hmdb_id"].drop_nulls().unique().to_list())
    ik14 = dict(zip(smiles["smiles"].to_list(), map(_identity, smiles["smiles"].to_list()), strict=True))
    smiles = smiles.with_columns(inchikey14=pl.col("smiles").replace_strict(ik14, default=None, return_dtype=pl.String))
    records = records.join(smiles.rename({"smiles": "normalized_smiles"}), on="hmdb_id", how="left",
                           maintain_order="left")

    names = records["src_adduct"].drop_nulls().unique().to_list() + list(ADDUCTS.values())
    canonical = canonical_adducts(names, list(adduct_spellings))
    adduct = pl.col("hmdb_adduct").replace_strict(ADDUCTS, default=None, return_dtype=pl.String)
    records = records.with_columns(
        adduct=adduct.replace_strict(canonical, default=None, return_dtype=pl.String),
        src_adduct=pl.col("src_adduct").replace_strict(canonical, default=None, return_dtype=pl.String),
        precursor_mz=pl.col("adduct_mass").cast(pl.Float64).pipe(lambda m: pl.when(m > 0).then(m)),
        instrument_type=pl.coalesce("src_instrument", "hmdb_instrument", "analyzer"),
    )

    text = pl.concat_str("notes", "references", "source", "source_id", "src_text", separator=" ", ignore_nulls=True)
    license_open = (pl.when(pl.col("src_found") == "massbank").then(pl.col("src_refusal").is_null())
                    .otherwise(pl.col("src_license").is_in(list(MONA_LICENSES))))
    refusal = (
        pl.when(pl.col("predicted") != "false").then(pl.lit("predicted"))
        .when(text.str.contains(f"(?i){NIST_ORIGIN.pattern}")
              | (pl.col("src_refusal") == "nist_origin")).then(pl.lit("nist_origin"))
        .when(text.str.contains(f"(?i){VENDOR.pattern}") | (pl.col("source") == "iTree")).then(pl.lit("vendor_library"))
        .when(pl.col("source") == "HMDB").then(None)
        .when(pl.col("src_found").is_null()).then(pl.lit("untraced_source"))
        .when(pl.col("src_license").is_null() & (pl.col("src_found") == "mona")).then(pl.lit("unlicensed"))
        .when(pl.col("src_refusal") == "unlicensed").then(pl.lit("unlicensed"))
        .when(~license_open).then(pl.lit("license_not_open"))
        .when(pl.col("src_ik14").is_null() | (pl.col("src_ik14") != pl.col("inchikey14")))
        .then(pl.lit("label_differs_from_source"))
        .when(pl.col("src_adduct").is_null() | (pl.col("src_adduct") != pl.col("adduct")))
        .then(pl.lit("adduct_differs_from_source"))
    )
    records = records.with_columns(refusal=refusal).with_columns(
        refusal=pl.when(pl.col("refusal").is_null() & (pl.col("precursor_mz").is_null() | pl.col("adduct").is_null()))
        .then(pl.lit("no_precursor")).otherwise(pl.col("refusal")))

    energies = [_energy(*args) for args in records.select(
        "src_energy", "src_energy_units", "src_energy_text", "hmdb_energy", "precursor_mz", "instrument_type").rows()]
    intensity = pl.col("intensity")
    return records.with_columns(
        pl.Series("collision_energy_ev", [e for e, _ in energies], pl.List(pl.Float64)),
        pl.Series("collision_energy_orig_units", [u for _, u in energies], pl.String),
        ingest_lib=pl.col("source").replace_strict(LIBS, default=None, return_dtype=pl.String),
        contributor=pl.coalesce(pl.concat_str("source", pl.col("source_id").str.extract(r"^([A-Za-z]+)"),
                                              separator=":"), "source"),
        license=pl.when(pl.col("src_found") == "massbank").then(pl.col("src_license"))
        .otherwise(pl.coalesce("src_license", pl.lit(LICENSE))),
        spectrum_type=pl.lit("MS2"),
        ionization_mode=pl.col("ionization_mode").str.to_lowercase().pipe(
            lambda mode: pl.when(mode.is_in(["positive", "negative"])).then(mode)),
        molecular_formula=pl.lit(None, pl.String),
        ms2_normalized_intensities=intensity.list.eval(pl.element() / pl.element().max()),
        base_peak_intensity=pl.lit(None, pl.Float64),
        high_res_only=pl.lit(True),
        admissible=pl.col("refusal").is_null(),
    ).select(*COLUMNS)


def _energy(src_energy, src_units, src_text, hmdb_energy, precursor, instrument) -> tuple[list[float] | None, str]:
    """Collision energies (eV) and original unit: MassBank's parsed ones, else MoNA's or HMDB's text."""
    if src_energy is not None:
        return src_energy, src_units
    return collision_energy(src_text or hmdb_energy, precursor, instrument_domain(instrument))


def admissibility(records: pl.DataFrame) -> dict:
    """Counts of what `read_release` admits and why it refuses the rest (in `REFUSALS` order), by source."""
    refused = records.filter(~pl.col("admissible"))
    return {
        "records": records.height,
        "admissible": int(records["admissible"].sum()),
        "refused": {r: int((refused["refusal"] == r).sum()) for r in REFUSALS},
        "admissible_by_lib": dict(records.filter(pl.col("admissible")).group_by("ingest_lib").len()
                                  .sort("len", descending=True).iter_rows()),
        "refused_by_source": {f"{s}/{r}": n for s, r, n in refused.group_by(
            pl.col("source").fill_null("none"), "refusal").len().sort("len", descending=True).iter_rows()},
    }
