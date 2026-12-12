import json

import polars as pl
import pytest

from casmi.data.massbank import (
    LIB,
    admissibility,
    canonical_adducts,
    collision_energy,
    ion_mode_consistent,
    read_release,
)

OPEN = "https://creativecommons.org/licenses/by/4.0/"


def msp(records: list[dict]) -> str:
    """MassBank's MSP layout of (fields, peaks) records."""
    blocks = []
    for fields in records:
        peaks = fields.pop("peaks")
        head = [f"{k}: {v}" for k, v in fields.items()] + [f"Num Peaks: {len(peaks)}"]
        blocks.append("\n".join(head + [f"{mz} {i}" for mz, i in peaks]))
    return "\n\n".join(blocks) + "\n"


def catalog(entries: list[tuple[str, str | None, str | None]]) -> str:
    """The Bioschemas catalog: one Dataset per (accession, license, citation), plus the other entity types it holds."""
    datasets = [{"@type": "Dataset", "identifier": a, **({"license": lic} if lic else {}), "citation": c}
                for a, lic, c in entries]
    return json.dumps([*datasets, {"@type": "ChemicalSubstance", "identifier": "not-a-record"}])


def record(accession: str, **fields) -> dict:
    return {"Name": "methyl p-coumarate", "DB#": accession, "SMILES": "COC(=O)/C=C/c1ccc(O)cc1",
            "Precursor_type": "[M+H]+", "Spectrum_type": "MS2", "PrecursorMZ": "179.0703",
            "Instrument_type": "LC-ESI-QTOF", "Ion_mode": "POSITIVE", "Collision_energy": "20 eV",
            "peaks": [(91.054, 300), (147.044, 999)]} | fields


@pytest.mark.parametrize(("text", "precursor", "domain", "expected"), [
    ("20 eV", 200.0, "qtof", ([20.0], "eV")),
    ("10-40 eV", 200.0, "qtof", ([10.0, 40.0], "eV")),
    ("35 (nominal)", 500.0, "orbitrap", ([35.0], "NCE")),
    ("30%", 250.0, "qtof", ([15.0], "NCE")),
    ("HCD 45 NCE", None, "orbitrap", (None, "NCE")),  # a normalized energy needs the precursor
    ("50", 1000.0, "orbitrap", ([100.0], "NCE")),  # bare numbers are normalized on Orbitrap-family instruments
    ("50", 1000.0, "qtof", ([50.0], "eV")),
    ("40 V", 300.0, "qqq", ([40.0], "V")),
    ("2 kV", 300.0, "qtof", (None, "unknown")),
    ("ramp", 300.0, "qtof", (None, "unknown")),
    (None, 300.0, "qtof", (None, "unknown")),
])
def test_collision_energy_units(text, precursor, domain, expected):
    assert collision_energy(text, precursor, domain) == expected


def test_adducts_take_the_spelling_of_the_same_ion():
    mapped = canonical_adducts(["[M+HCOO]-", "[M+H]+", "[M+Na]+", "nonsense"], ["[M+CH2O2-H]-", "[M+H]+"])
    assert mapped == {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+"}


def test_release_rows_and_refusals(tmp_path):
    (tmp_path / "r.msp").write_text(msp([
        record("MSBNK-A-1", **{"Precursor_type": "[M+HCOO]-", "Ion_mode": "NEGATIVE", "PrecursorMZ": "223.0612"}),
        record("MSBNK-A-2", Collision_energy="35 (nominal)", Instrument_type="LC-ESI-ITFT",
               peaks=[(91.054, 50), (147.044, 200)]),
        record("MSBNK-B-3", Name="from NIST 20"),
        record("MSBNK-C-4"),
        record("MSBNK-D-5", SMILES="not a smiles"),
    ]))
    (tmp_path / "c.json").write_text(catalog([
        ("MSBNK-A-1", OPEN, "x"), ("MSBNK-A-2", OPEN, None), ("MSBNK-B-3", OPEN, None), ("MSBNK-C-4", None, None),
        ("MSBNK-D-5", "https://example.org/all-rights-reserved", None),
    ]))
    rows = read_release(tmp_path / "r.msp", tmp_path / "c.json", ["[M+CH2O2-H]-", "[M+H]+"])
    assert rows["accession"].to_list() == ["MSBNK-A-1", "MSBNK-A-2", "MSBNK-B-3", "MSBNK-C-4", "MSBNK-D-5"]
    assert rows["ingest_lib"].unique().to_list() == [LIB]
    assert rows["contributor"].to_list() == ["A", "A", "B", "C", "D"]
    assert rows["adduct"].to_list()[:2] == ["[M+CH2O2-H]-", "[M+H]+"]
    assert rows["ionization_mode"].to_list()[:2] == ["negative", "positive"]
    assert rows["inchikey14"].to_list() == ["NITWSHWHQAQBAW"] * 4 + [None]
    assert rows["collision_energy_ev"].to_list()[:2] == [[20.0], [round(35 * 179.0703 / 500, 1)]]
    assert rows["ms2_normalized_intensities"][1].to_list() == [0.25, 1.0]  # normalised to the base peak
    assert rows["refusal"].to_list() == [None, None, "nist_origin", "unlicensed", "license_not_open"]
    assert rows["admissible"].to_list() == [True, True, False, False, False]
    counts = admissibility(rows)
    assert counts["records"] == 5 and counts["admissible"] == 2
    assert counts["refused"] == {"nist_origin": 1, "unlicensed": 1, "license_not_open": 1}
    assert counts["by_license"][OPEN] == 3 and counts["by_license"]["none"] == 1
    assert ion_mode_consistent(rows).to_list() == [True] * 5


def test_records_outside_the_catalog_are_an_error(tmp_path):
    (tmp_path / "r.msp").write_text(msp([record("MSBNK-A-1"), record("MSBNK-A-2")]))
    (tmp_path / "c.json").write_text(catalog([("MSBNK-A-1", OPEN, None)]))
    with pytest.raises(ValueError, match="not in the catalog"):
        read_release(tmp_path / "r.msp", tmp_path / "c.json")


def test_ion_mode_must_match_the_adduct_charge():
    rows = pl.DataFrame({"adduct": ["[M+H]+", "[M+H]+", "[M-H]-", None], "ionization_mode": ["positive", "negative", "negative", "positive"]})
    assert ion_mode_consistent(rows).to_list() == [True, False, True, True]
