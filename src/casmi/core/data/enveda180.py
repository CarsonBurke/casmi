"""The Enveda-180 Zenodo release, read into the competition training file's columns: its spectra of the molecules the
competition file lacks.

Input (data/raw/enveda180_zenodo/, Zenodo record 21346580, DOI 10.5281/zenodo.21346580, CC BY 4.0):
  enveda-180-filtered.parquet  the peak-filtered release; every field a string, peaks as lists of strings

The competition file's `enveda-180` rows are this library's measurements in 14 ion types with unfiltered peaks. The
release also files ions under loss, solvent and redox types ([M-H2O+H]+, [M-NH3+H]+, [M+O+H]+, [M+H2+H]+, ...), and a
molecule measured only as such an ion, or whose rows the competition file dropped, is absent from that file. Those
molecules' rows are what `read_release` returns; rows of molecules the competition file holds are not read (a second,
peak-filtered copy of a training measurement would mirror it).

Most of the returned spectra still repeat a competition-file spectrum: the same ion, which that file assigns to another
structure as (mostly) its [M+H]+ (9,082 of the 13,911 the library keeps, at binned cosine >= 0.9 within 3 mDa of the
precursor; docs/history/external_data_sources.md). Nothing here removes them.

Columns follow `data/raw/competition/train.parquet` as its `enveda-180` rows have them (`casmi.data.corpus`):
`normalized_smiles` (`normalized_smiles`, which reproduces the competition file's spelling), the InChIKey first block
as `inchikey14`, a lowercase `ionization_mode`, instrument type `timsTOF`, the adduct in the competition's spelling
where the two denote the same ion ([M+FA-H]- -> [M+CH2O2-H]-, [M-NH3+H]+ -> [M-H2N]+), collision energies as ascending
magnitudes in eV (the release signs them by polarity), peaks normalised to the base peak. Unlike those rows, m/z keeps
the release's six decimals. Every ion type is kept: the release's label is the ion's composition relative to the
structure, which `casmi.data.corpus.usable` then filters as it does the competition file's (no dimers). Plus the
columns `casmi.data.library_build` expects of a release: `accession` (the release's title), `contributor`, `license`,
`spectrum_type` and `admissible`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.data.massbank import canonical_adducts

ROOT = Path(__file__).resolve().parents[4]
PARQUET = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
LIB = "enveda-180_ext"
CONTRIBUTOR = "enveda"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
INSTRUMENT = "timsTOF"  # the competition file's name for the release's "Bruker timsTOF Pro 2"
ION_MODES = {"ESI Positive": "positive", "ESI Negative": "negative"}
# Neutrals the release names by abbreviation, as the formulas of the adduct grammar (`casmi.chem.parse_adduct`).
NEUTRALS = {"FA": "CH2O2", "Hac": "C2H4O2", "MeOH": "CH4O"}
_NEUTRAL = re.compile(rf"(?<=[+-])(?:{'|'.join(NEUTRALS)})(?=[+\-\]])")
_NORMALIZER = rdMolStandardize.Normalizer()


def normalized_smiles(smiles: str | None) -> str | None:
    """A release structure in the competition file's spelling: RDKit-normalised functional groups (a sulfoxide as
    [S+][O-]), no stereochemistry, canonical."""
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    mol = _NORMALIZER.normalize(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def formula_adduct(name: str) -> str:
    """A release adduct with its abbreviated neutrals written as formulas ([M+FA-H]- -> [M+CH2O2-H]-)."""
    return _NEUTRAL.sub(lambda match: NEUTRALS[match.group()], name)


def read_release(path: Path = PARQUET, known_ik14s: Iterable[str] = (), adduct_spellings: list[str] = ()) -> pl.DataFrame:
    """The release's spectra of molecules whose InChIKey first block is not in `known_ik14s`, in its order, as
    competition-file rows (module docstring). Unknown ion modes and non-numeric fields raise."""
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
