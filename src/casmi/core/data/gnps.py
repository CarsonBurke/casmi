from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core.cache import CACHE, cached_values
from casmi.core.data.hmdb import NIST_ORIGIN, VENDOR
from casmi.core.data.massbank import NCE_REFERENCE_MZ, canonical_adducts

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/raw/gnps2"
LICENSE = "CC0-1.0"
LIB = "gnps_ext"
MULTIPLEX_LIB = "gnps-multiplex_ext"
INCHI_CACHE = CACHE / "smiles_of_inchi"
IDENTITY_CACHE = CACHE / "identities"

ADMIT = "admit"
LIBRARIES: dict[str, str] = {
    **dict.fromkeys((
        "GNPS-LIBRARY", "GNPS-SELLECKCHEM-FDA-PART1", "GNPS-SELLECKCHEM-FDA-PART2", "GNPS-PRESTWICKPHYTOCHEM",
        "GNPS-NIH-CLINICALCOLLECTION1", "GNPS-NIH-CLINICALCOLLECTION2", "GNPS-NIH-NATURALPRODUCTSLIBRARY",
        "GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE", "GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_NEGATIVE",
        "GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE", "GNPS-FAULKNERLEGACY", "GNPS-EMBL-MCF", "GNPS-MSMLS",
        "PSU-MSMLS", "GNPS-IOBA-NHC", "GNPS-SAM-SIK-KANG-LEGACY-LIBRARY",
        "GNPS-XENORHABDUS-PHOTORHABDUS-COMPOUNDS-LIBRARY", "GNPS-COLLECTIONS-MISC",
        "GNPS-COLLECTIONS-PESTICIDES-POSITIVE", "GNPS-COLLECTIONS-PESTICIDES-NEGATIVE", "GNPS-NUTRI-METAB-FEM-POS",
        "GNPS-NUTRI-METAB-FEM-NEG", "GNPS-REFRAME-DRUG-CCS-LIBRARY", "GNPS-ION-MOBILITY-LIBRARY",
        "GNPS-ION-MOBILITY-LIBRARY-FILTERED", "GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB", "GNPS-D2-AMINO-LIPID-LIBRARY",
        "GNPS-ALKYLAMINES-LIBRARY", "GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY", "3-HYDROXY-ACYL-AMIDES-LIBRARY",
        "ECG-ACYL-AMIDES-C4-C24-LIBRARY", "ECG-ACYL-ESTERS-C4-C24-LIBRARY", "BILELIB19", "BERKELEY-LAB",
        "CMMC-FOOD-BIOMARKERS", "DMIM-DRUG-METABOLITE-LIBRARY", "DRUGS-OF-ABUSE-LIBRARY", "ECRFS_DB",
        "ELIXDB-LICHEN-DATABASE", "HCE-CELL-LYSATE-LIPIDS", "IQAMDB", "LDB_POSITIVE", "LDB_NEGATIVE", "LEAFBOT",
        "MCE-DRUG", "MIADB", "MMV_POSITIVE", "MMV_NEGATIVE", "MSNLIB-POSITIVE", "MSNLIB-NEGATIVE", "NEO-MSMS",
        "PHENOLICSDB", "PNNL-LIPIDS-POSITIVE", "PNNL-LIPIDS-NEGATIVE", "PYRROLIZIDINE-ALKALOID-SPECTRAL-LIBRARY",
        "TUEBINGEN-NATURAL-PRODUCT-COLLECTION", "UM-NPDC", "WFSR-LIBRARY", "WINE-DB-ORBITRAP", "WINE-DB-QTOF",
        "XANTHONES-DB", "AASDB",
        "GNPS-NIST14-MATCHES",
        *(f"MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{i}" for i in range(1, 7)),
        "GNPS-SYNTHESIS-CARNITINES",
    ), ADMIT),
    **dict.fromkeys((
        "GNPS-IIMN-PROPOGATED", "GNPS-SUSPECTLIST", "GNPS-BILE-ACID-MODIFICATIONS", "GNPS-DRUG-ANALOG",
        "GNPS-CONJUGATED-METABOLOME-NEGATIVE", "GNPS-CONJUGATED-METABOLOME-POSITIVE-PARTITION-1",
        "GNPS-CONJUGATED-METABOLOME-POSITIVE-PARTITION-2", "GNPS-CONJUGATED-METABOLOME-POSITIVE-PARTITION-3",
        "GNPS-CANDIDATE-CARNITINES-MASSQL", "GNPS-MASSQL-BILE-ACID-ISOMER", "GNPS-N-ACYL-LIPIDS-MASSQL",
        "DEREPLICATOR_IDENTIFIED_LIBRARY",
    ), "propagated_label"),
    "GNPS-SCIEX-LIBRARY": "vendor_library", "SUMNER": "vendor_library",
    **dict.fromkeys(("MASSBANK", "MASSBANKEU", "MONA", "HMDB"), "duplicate_release"),
    **dict.fromkeys((f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}" for i in range(1, 5)), "duplicate_release"),
    **dict.fromkeys(("CASMI", "RESPECT", "BMDMS-NP", "BIRMINGHAM-UHPLC-MS-POS", "BIRMINGHAM-UHPLC-MS-NEG"),
                    "license_unverified"),
    **dict.fromkeys(("REFRAME-POSITIVE-LIBRARY", "REFRAME-NEGATIVE-LIBRARY"), "provenance_unclear"),
}
MULTIPLEX_NCE = (25.0, 40.0, 60.0)
QUALITY = frozenset({1, 2, 3})
REFUSALS = ("library_not_admitted", "nist_origin", "vendor_library", "library_quality", "not_ms2", "no_structure",
            "no_precursor", "no_adduct")
COLUMNS = ("accession", "contributor", "license", "spectrum_type", "ingest_lib", "normalized_smiles", "inchikey14",
           "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev",
           "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
           "high_res_only", "admissible", "refusal", "library", "library_decision", "name", "quality", "isomers",
           "isobaric")
_FIELDS = {"PEPMASS": "precursor", "CHARGE": "charge", "MSLEVEL": "ms_level", "SOURCE_INSTRUMENT": "instrument_type",
           "IONMODE": "ionization_mode", "NAME": "name", "PI": "pi",
           "DATACOLLECTOR": "collector", "SMILES": "smiles", "INCHI": "inchi", "LIBRARYQUALITY": "quality",
           "SPECTRUMID": "accession", "FILENAME": "filename"}
_MISSING = frozenset({"", "N/A", "NA", "n/a", "null", "None", " "})
_ISOMERS = re.compile(r"known isomers: (\d+); isobaric peaks(?: in run)?: (\d+)\)")


def read_library(path: Path) -> pl.DataFrame:
    lines = pl.read_csv(path, has_header=False, separator="\x1f", quote_char=None, new_columns=["line"],
                        schema={"line": pl.String}, truncate_ragged_lines=True).lazy()
    line = pl.col("line").str.strip_chars()
    lines = (lines.with_columns(line=line)
             .with_columns(begin=(pl.col("line") == "BEGIN IONS").cum_sum(),
                           end=(pl.col("line") == "END IONS").cum_sum())
             .filter((pl.col("begin") > pl.col("end")) & (pl.col("line") != "BEGIN IONS"))
             .select(pl.col("begin").alias("rec"), "line"))
    peak = pl.col("line").str.contains(r"^[0-9.]")
    pairs = pl.col("line").str.extract_groups(r"^(\S+)\s+(\S+)")
    peaks = (lines.filter(peak)
             .select("rec", mz=pairs.struct.field("1").cast(pl.Float64, strict=False),
                     intensity=pairs.struct.field("2").cast(pl.Float64, strict=False))
             .filter(pl.col("mz").is_not_null() & pl.col("intensity").is_not_null())
             .group_by("rec", maintain_order=True).agg("mz", "intensity"))
    fields = (lines.filter(~peak & pl.col("line").str.contains("="))
              .select("rec", key=pl.col("line").str.extract(r"^([^=]+)=").str.strip_chars().str.to_uppercase()
                      .replace_strict(_FIELDS, default=None),
                      value=pl.col("line").str.extract(r"^[^=]+=(.*)$").str.strip_chars().str.strip_chars('"')
                      .str.strip_chars())
              .filter(pl.col("key").is_not_null())
              .with_columns(value=pl.when(pl.col("value").is_in(list(_MISSING))).then(None).otherwise("value"))
              .unique(["rec", "key"], keep="first", maintain_order=True)
              .collect())
    records = lines.select("rec").unique(maintain_order=True).collect()
    if fields.height:
        records = records.join(fields.pivot(on="key", index="rec", values="value"), on="rec", how="left",
                               maintain_order="left")
    records = records.join(peaks.collect(), on="rec", how="left", maintain_order="left")
    schema = {field: pl.String for field in _FIELDS.values()} | {
        "mz": pl.List(pl.Float64), "intensity": pl.List(pl.Float64)}
    return records.select(pl.col(c).cast(t) if c in records.columns else pl.lit(None, t).alias(c)
                          for c, t in schema.items()).with_columns(pl.col("mz", "intensity").fill_null([]))


def library_files(raw: Path = RAW) -> list[Path]:
    return sorted(d / f"{d.name}.mgf" for d in raw.iterdir() if (d / "SOURCE.json").exists())


def receipts(raw: Path = RAW) -> dict[str, dict]:
    return {d.name: json.loads((d / "SOURCE.json").read_text()) for d in sorted(raw.iterdir())
            if (d / "SOURCE.json").exists()}


def _smiles_of_inchi(inchis: list[str]) -> list[tuple[str | None]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.MolFromInchi(i) for i in inchis]
    return [(Chem.MolToSmiles(m) if m is not None else None,) for m in mols]


def _read(path: Path, adduct_spellings: list[str]) -> pl.DataFrame:
    library = path.parent.name
    decision = LIBRARIES.get(library, "unreviewed")
    frame = read_library(path).with_columns(library=pl.lit(library), library_decision=pl.lit(decision))
    mode = pl.col("ionization_mode").str.to_lowercase()
    charge = pl.col("charge").str.extract(r"(\d+)").cast(pl.Int64, strict=False).fill_null(1).clip(1)
    token = pl.col("name").str.extract(r"\s(\S+)\s*$")
    ion = (pl.when(token.str.starts_with("[")).then(token)
           .when(mode.is_in(["positive", "negative"]))
           .then(pl.concat_str(pl.lit("["), token, pl.lit("]"),
                               pl.when(charge > 1).then(charge.cast(pl.String)).otherwise(pl.lit("")),
                               pl.when(mode == "positive").then(pl.lit("+")).otherwise(pl.lit("-")))))
    frame = frame.with_columns(ion=ion)
    canonical = canonical_adducts(frame["ion"].drop_nulls().unique().to_list(), list(adduct_spellings))
    isomers = pl.col("name").str.extract_groups(_ISOMERS.pattern)
    quality = pl.col("quality").cast(pl.Int64, strict=False)
    text = pl.concat_str("name", "pi", "collector", "filename", separator=" ", ignore_nulls=True)
    structure = pl.col("smiles").is_not_null() | pl.col("inchi").str.starts_with("InChI=").fill_null(False)
    refusal = (
        pl.when(pl.col("library_decision") != ADMIT).then(pl.lit("library_not_admitted"))
        .when(text.str.contains(f"(?i){NIST_ORIGIN.pattern}") & (pl.col("library") != "GNPS-NIST14-MATCHES"))
        .then(pl.lit("nist_origin"))
        .when(text.str.contains(f"(?i){VENDOR.pattern}")).then(pl.lit("vendor_library"))
        .when(~quality.is_in(list(QUALITY)).fill_null(True)).then(pl.lit("library_quality"))
        .when(pl.col("ms_level").fill_null("2") != "2").then(pl.lit("not_ms2"))
        .when(~structure).then(pl.lit("no_structure"))
        .when(pl.col("precursor_mz").is_null()).then(pl.lit("no_precursor"))
        .when(pl.col("adduct").is_null()).then(pl.lit("no_adduct"))
    )
    frame = frame.with_columns(
        precursor_mz=pl.col("precursor").cast(pl.Float64, strict=False).pipe(lambda m: pl.when(m > 0).then(m)),
        adduct=pl.col("ion").replace_strict(canonical, default=None, return_dtype=pl.String),
        isomers=isomers.struct.field("1").cast(pl.Int32), isobaric=isomers.struct.field("2").cast(pl.Int32),
        ionization_mode=pl.when(mode.is_in(["positive", "negative"])).then(mode),
        quality=quality.cast(pl.Int8),
    ).with_columns(refusal=refusal)
    kept = pl.col("refusal").is_null()
    intensity = pl.when(kept).then(pl.col("intensity")).otherwise(pl.lit([], pl.List(pl.Float64)))
    return frame.with_columns(
        ms2_mzs=pl.when(kept).then(pl.col("mz")).otherwise(pl.lit([], pl.List(pl.Float64))),
        ms2_normalized_intensities=intensity.list.eval(pl.element() / pl.element().max()),
        base_peak_intensity=pl.col("intensity").list.max(),
    ).drop("mz", "intensity", "ion", "precursor", "charge", "ms_level", "collector", "filename")


def _identities(smiles: list[str]) -> list[tuple[str | None, str | None, float | None]]:
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((None, None, None))
            continue
        key = Chem.MolToInchiKey(mol)
        out.append(((key[:14] if key else None), CalcMolFormula(mol), ExactMolWt(mol)))
    return out


def read_release(paths: list[Path] | None = None, adduct_spellings: list[str] = (), workers: int = 8) -> pl.DataFrame:
    frames = [_read(path, adduct_spellings) for path in sorted(paths if paths is not None else library_files())]
    if not frames:
        raise ValueError("no GNPS library to read")
    records = pl.concat(frames, rechunk=False)
    del frames

    open_ = pl.col("refusal").is_null()
    inchi = open_ & pl.col("smiles").is_null()
    if records.select(inchi.any()).item():
        from_inchi = cached_values(INCHI_CACHE, records.select(pl.col("inchi").filter(inchi).unique())["inchi"].to_list(), _smiles_of_inchi,
                                   {"smiles": pl.String}, workers, key="inchi")
        records = records.with_columns(smiles=pl.coalesce(
            "smiles", pl.when(inchi).then(pl.col("inchi").replace_strict(from_inchi["inchi"], from_inchi["smiles"],
                                                                         default=None))))
    records = records.rename({"smiles": "normalized_smiles"})
    smiles = records.select(pl.col("normalized_smiles").filter(open_).drop_nulls().unique())["normalized_smiles"]
    identity = cached_values(IDENTITY_CACHE, smiles.to_list(),
                             _identities, {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
                             workers, chunk=256)
    records = records.with_columns(
        inchikey14=pl.when(open_).then(pl.col("normalized_smiles").replace_strict(
            identity["smiles"], identity["ik14"], default=None)),
        refusal=pl.when(open_ & pl.col("normalized_smiles").is_null()).then(pl.lit("no_structure"))
        .otherwise("refusal"))

    is_multiplex = (pl.col("library").str.starts_with("MULTIPLEX-SYNTHESIS")
                    | (pl.col("library") == "GNPS-SYNTHESIS-CARNITINES"))
    energy = pl.concat_list([(pl.col("precursor_mz") * nce / NCE_REFERENCE_MZ).round(1) for nce in MULTIPLEX_NCE])
    return records.with_columns(
        collision_energy_ev=pl.when(is_multiplex & pl.col("precursor_mz").is_not_null()).then(energy),
        collision_energy_orig_units=pl.when(is_multiplex).then(pl.lit("NCE")).otherwise(pl.lit("unknown")),
        ingest_lib=pl.when(is_multiplex).then(pl.lit(MULTIPLEX_LIB)).otherwise(pl.lit(LIB)),
        contributor=pl.concat_str("library", pl.col("pi").fill_null("?"), separator=":"),
        license=pl.lit(LICENSE),
        spectrum_type=pl.lit("MS2"),
        molecular_formula=pl.lit(None, pl.String),
        high_res_only=pl.lit(True),
        admissible=pl.col("refusal").is_null(),
    ).select(*COLUMNS)


def admissibility(records: pl.DataFrame) -> dict:
    refused = records.filter(~pl.col("admissible"))
    by_library = (records.group_by("library", "library_decision")
                  .agg(pl.len().alias("records"), pl.col("admissible").sum().alias("admissible"))
                  .sort("records", descending=True))
    return {
        "records": records.height,
        "admissible": int(records["admissible"].sum()),
        "refused": dict(refused.group_by("refusal").len().sort("len", descending=True).iter_rows()),
        "by_library": {lib: {"decision": d, "records": n, "admissible": a} for lib, d, n, a in by_library.iter_rows()},
    }
