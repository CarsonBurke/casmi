from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.core.data.massbank import canonical_adducts

ROOT = Path(__file__).resolve().parents[4]
PARQUET = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
LIB = "enveda-180_ext"
CONTRIBUTOR = "enveda"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
INSTRUMENT = "timsTOF"
ION_MODES = {"ESI Positive": "positive", "ESI Negative": "negative"}
NEUTRALS = {"FA": "CH2O2", "Hac": "C2H4O2", "MeOH": "CH4O"}
_NEUTRAL = re.compile(rf"(?<=[+-])(?:{'|'.join(NEUTRALS)})(?=[+\-\]])")
_NORMALIZER = rdMolStandardize.Normalizer()


def normalized_smiles(smiles: str | None) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    mol = _NORMALIZER.normalize(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def formula_adduct(name: str) -> str:
    return _NEUTRAL.sub(lambda match: NEUTRALS[match.group()], name)


def read_release(path: Path = PARQUET, known_ik14s: Iterable[str] = (), adduct_spellings: list[str] = ()) -> pl.DataFrame:
    known = pl.LazyFrame({"inchikey14": pl.Series(known_ik14s, dtype=pl.String).unique()})
    rows = (
        pl.scan_parquet(path)
        .select("title", "pepmass", "adduct", "collision_energies", "ionmode", "inchikey", "smiles", "formula", "mzs",
                "intensities")
        .with_columns(inchikey14=pl.col("inchikey").str.slice(0, 14))
        .join(known, on="inchikey14", how="anti", maintain_order="left")
        .collect(engine="streaming")
    )
    names = rows["adduct"].unique().to_list()
    canonical = canonical_adducts([formula_adduct(name) for name in names], list(adduct_spellings))
    adducts = {name: canonical.get(formula_adduct(name)) for name in names}
    smiles = rows["smiles"].unique().to_list()
    spelling = dict(zip(smiles, map(normalized_smiles, smiles), strict=True))
    intensity = pl.col("intensities").cast(pl.List(pl.Float64))
    return rows.select(
        pl.col("title").alias("accession"),
        contributor=pl.lit(CONTRIBUTOR),
        license=pl.lit(LICENSE),
        spectrum_type=pl.lit("MS2"),
        ingest_lib=pl.lit(LIB),
        normalized_smiles=pl.col("smiles").replace_strict(spelling, default=None, return_dtype=pl.String),
        inchikey14=pl.col("inchikey14"),
        molecular_formula=pl.col("formula"),
        ionization_mode=pl.col("ionmode").replace_strict(ION_MODES, return_dtype=pl.String),
        instrument_type=pl.lit(INSTRUMENT),
        adduct=pl.col("adduct").replace_strict(adducts, default=None, return_dtype=pl.String),
        precursor_mz=pl.col("pepmass").cast(pl.Float64),
        collision_energy_ev=pl.col("collision_energies").str.split(",").cast(pl.List(pl.Float64))
        .list.eval(pl.element().abs()).list.sort(),
        collision_energy_orig_units=pl.lit("eV"),
        ms2_mzs=pl.col("mzs").cast(pl.List(pl.Float64)),
        ms2_normalized_intensities=intensity.list.eval(pl.element() / pl.element().max()),
        base_peak_intensity=intensity.list.max(),
        admissible=pl.lit(True),
    )
