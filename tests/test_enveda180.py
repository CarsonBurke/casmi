from pathlib import Path

import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import parse_adduct
from casmi.data.domains import instrument_domain
from casmi.data.enveda180 import INSTRUMENT, LIB, LICENSE, formula_adduct, normalized_smiles, read_release
from casmi.data.massbank import ion_mode_consistent

SULFOXIDE, AMIDE = "C[S@](=O)C1=CC=CC=C1", "CC(=O)NC1=CC=CC=C1"
PEAKS = ((65.039, 10544.0), (77.0386, 900559.0), (109.0107, 195974.0))


def row(title: str, smiles: str, adduct: str, energies: str, peaks=PEAKS) -> dict:
    """A spectrum as the release files it: strings throughout, the precursor that of the adduct's ion."""
    mol = Chem.MolFromSmiles(smiles)
    return {"title": title, "pepmass": f"{parse_adduct(formula_adduct(adduct)).ion_mz(ExactMolWt(mol)):.6f}",
            "adduct": adduct, "collision_energies": energies,
            "ionmode": "ESI Negative" if adduct.endswith("-") else "ESI Positive", "inchikey": Chem.MolToInchiKey(mol),
            "smiles": smiles, "formula": CalcMolFormula(mol), "mzs": [f"{mz:.6f}" for mz, _ in peaks],
            "intensities": [f"{intensity:.2f}" for _, intensity in peaks]}


def release(path: Path, rows: list[dict]) -> Path:
    pl.DataFrame(rows).write_parquet(path)
    return path


@pytest.mark.parametrize(("smiles", "expected"), [
    (SULFOXIDE, "C[S+]([O-])c1ccccc1"),  # the competition file's sulfoxide, without the stereocentre
    ("O[C@@H]1C[C@@H](NC(=O)C2=CC=CC=C2)C1", "O=C(NC1CC(O)C1)c1ccccc1"),
    ("not a structure", None),
    (None, None),
])
def test_structures_take_the_competition_files_spelling(smiles, expected):
    assert normalized_smiles(smiles) == expected


@pytest.mark.parametrize(("name", "expected"), [
    ("[M+FA-H]-", "[M+CH2O2-H]-"), ("[2M+Hac-H]-", "[2M+C2H4O2-H]-"), ("[M+MeOH+Na]+", "[M+CH4O+Na]+"),
    ("[M+FA+Na]+", "[M+CH2O2+Na]+"), ("[M-CH3OH+H]+", "[M-CH3OH+H]+"), ("[M-H2O+H]+", "[M-H2O+H]+"),
])
def test_abbreviated_neutrals_become_formulas(name, expected):
    assert formula_adduct(name) == expected and parse_adduct(expected) is not None


def test_release_rows_take_the_competition_files_columns(tmp_path):
    path = release(tmp_path / "e.parquet", [
        row("enveda_1_01", SULFOXIDE, "[M+H]+", "20"),
        row("enveda_2_01", AMIDE, "[M+H]+", "40"),  # a molecule the competition file holds
        row("enveda_1_02", SULFOXIDE, "[M-NH3+H]+", "20,40,60"),
        row("enveda_1_03", SULFOXIDE, "[M+FA-H]-", "-60,-40,-20"),
        row("enveda_1_04", SULFOXIDE, "[2M+Na]+", "60"),
        row("enveda_1_05", SULFOXIDE, "[M+O+H]+", "40"),
    ])
    known = [Chem.MolToInchiKey(Chem.MolFromSmiles(AMIDE))[:14]]
    records = read_release(path, known, ["[M+H]+", "[M+CH2O2-H]-", "[M-H2N]+"])

    assert records["accession"].to_list() == ["enveda_1_01", "enveda_1_02", "enveda_1_03", "enveda_1_04", "enveda_1_05"]
    assert records["normalized_smiles"].unique().to_list() == ["C[S+]([O-])c1ccccc1"]
    assert records["inchikey14"].unique().to_list() == [Chem.MolToInchiKey(Chem.MolFromSmiles(SULFOXIDE))[:14]]
    # The corpus's spelling of the same ion; an ion it never spelled keeps the release's.
    assert records["adduct"].to_list() == ["[M+H]+", "[M-H2N]+", "[M+CH2O2-H]-", "[2M+Na]+", "[M+O+H]+"]
    assert records["ionization_mode"].to_list() == ["positive", "positive", "negative", "positive", "positive"]
    assert ion_mode_consistent(records).all()
    assert records["collision_energy_ev"].to_list() == [[20.0], [20.0, 40.0, 60.0], [20.0, 40.0, 60.0], [60.0], [40.0]]
    assert records["collision_energy_orig_units"].unique().to_list() == ["eV"]
    assert records["precursor_mz"][0] == pytest.approx(141.0369, abs=1e-4)
    assert records["ms2_mzs"][0].to_list() == [65.039, 77.0386, 109.0107]
    assert records["ms2_normalized_intensities"][0].to_list() == pytest.approx([10544 / 900559, 1.0, 195974 / 900559])
    assert records["base_peak_intensity"].to_list() == [900559.0] * 5
    assert records["instrument_type"].unique().to_list() == [INSTRUMENT] and instrument_domain(INSTRUMENT) == "timstof"
    assert records.select("ingest_lib", "license", "spectrum_type", "admissible").unique().rows() == [(LIB, LICENSE, "MS2", True)]
    assert read_release(path, [], []).height == 6 and read_release(path, [*known, records["inchikey14"][0]], []).height == 0


def test_unknown_ion_mode_is_refused(tmp_path):
    path = release(tmp_path / "e.parquet", [row("enveda_1_01", SULFOXIDE, "[M+H]+", "20") | {"ionmode": "APCI Positive"}])
    with pytest.raises(pl.exceptions.InvalidOperationError):
        read_release(path)
