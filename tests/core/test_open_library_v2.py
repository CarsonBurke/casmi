"""Unit tests for strict Zero-NIST / Zero-Proprietary provenance filtering in MoNA, MassSpecGym, and open_v2."""

from __future__ import annotations

import zipfile
from pathlib import Path

from casmi.data import massspecgym, mona
from casmi.spectra import LIB_ALIASES, LIB_INDEX


def _make_mona_msp(records: list[str]) -> str:
    return "\n\n".join(records) + "\n\n"


def test_mona_strict_zero_nist_and_vendor_audit(tmp_path: Path) -> None:
    valid_ccby = "\n".join([
        "Name: Caffeine",
        "DB#: MONA_TEST_001",
        "InChIKey: RYYVLZVUVIJVGH-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 195.0877",
        "Instrument_type: LC-ESI-QFT",
        "Ion_mode: P",
        "Collision_energy: 30 eV",
        'Comments: "SMILES=Cn1cnc2c1c(=O)n(C)c(=O)n2C" "license=CC BY 4.0" "submitter=OpenLab"',
        "Num Peaks: 3",
        "110.0713 50.0",
        "138.0662 100.0",
        "195.0877 25.0",
    ])
    nist_bad = "\n".join([
        "Name: Caffeine NIST20",
        "DB#: MONA_TEST_002",
        "InChIKey: RYYVLZVUVIJVGH-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 195.0877",
        "Instrument_type: LC-ESI-QFT",
        "Ion_mode: P",
        'Comments: "SMILES=Cn1cnc2c1c(=O)n(C)c(=O)n2C" "license=CC0"',
        "Num Peaks: 2",
        "110.0713 50.0",
        "138.0662 100.0",
    ])
    nist_comment_bad = "\n".join([
        "Name: Aspirin",
        "DB#: MONA_TEST_003",
        "InChIKey: BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "Precursor_type: [M-H]-",
        "Spectrum_type: MS2",
        "PrecursorMZ: 179.0350",
        "Instrument_type: LC-ESI-QTOF",
        "Ion_mode: N",
        'Comments: "SMILES=CC(=O)Oc1ccccc1C(=O)O" "source=NIST23" "license=CC BY"',
        "Num Peaks: 2",
        "137.0244 100.0",
        "179.0350 40.0",
    ])
    vendor_metlin = "\n".join([
        "Name: VendorCompound",
        "DB#: MONA_TEST_004",
        "InChIKey: BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 181.0495",
        "Instrument_type: LC-ESI-QTOF",
        "Ion_mode: P",
        'Comments: "SMILES=CC(=O)Oc1ccccc1C(=O)O" "source=METLIN" "license=CC BY"',
        "Num Peaks: 2",
        "121.0284 100.0",
        "139.0390 60.0",
    ])
    vendor_wiley = "\n".join([
        "Name: WileySpectrum",
        "DB#: MONA_TEST_005",
        "InChIKey: BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 181.0495",
        "Instrument_type: LC-ESI-QTOF",
        "Ion_mode: P",
        'Comments: "SMILES=CC(=O)Oc1ccccc1C(=O)O" "author=Wiley" "license=CC0"',
        "Num Peaks: 2",
        "121.0284 100.0",
        "139.0390 60.0",
    ])
    unlicensed = "\n".join([
        "Name: UnlicensedCompound",
        "DB#: MONA_TEST_006",
        "InChIKey: RYYVLZVUVIJVGH-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 195.0877",
        "Instrument_type: LC-ESI-QTOF",
        "Ion_mode: P",
        'Comments: "SMILES=Cn1cnc2c1c(=O)n(C)c(=O)n2C"',
        "Num Peaks: 2",
        "110.0713 50.0",
        "138.0662 100.0",
    ])
    nd_license = "\n".join([
        "Name: NoDerivCompound",
        "DB#: MONA_TEST_007",
        "InChIKey: RYYVLZVUVIJVGH-UHFFFAOYSA-N",
        "Precursor_type: [M+H]+",
        "Spectrum_type: MS2",
        "PrecursorMZ: 195.0877",
        "Instrument_type: LC-ESI-QTOF",
        "Ion_mode: P",
        'Comments: "SMILES=Cn1cnc2c1c(=O)n(C)c(=O)n2C" "license=CC BY-NC-ND"',
        "Num Peaks: 2",
        "110.0713 50.0",
        "138.0662 100.0",
    ])

    zpath = tmp_path / "mona_test.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("mona.msp", _make_mona_msp([
            valid_ccby, nist_bad, nist_comment_bad, vendor_metlin, vendor_wiley, unlicensed, nd_license,
        ]))

    df, audit = mona.read_release(zpath, adduct_spellings=["[M+H]+", "[M-H]-"])
    assert audit["records"] == 7
    assert audit["admissible"] == 1
    assert audit["refused"]["nist_origin"] == 2
    assert audit["refused"]["vendor_library"] == 2
    assert audit["refused"]["unlicensed"] == 1
    assert audit["refused"]["license_not_open"] == 1
    assert df.height == 1
    assert df["accession"][0] == "MONA_TEST_001"
    assert df["ingest_lib"][0] == "mona_ext"
    assert df["ionization_mode"][0] == "positive"
    assert df["adduct"][0] == "[M+H]+"


def test_massspecgym_reader_and_audit(tmp_path: Path) -> None:
    tsv = tmp_path / "msg.tsv"
    tsv.write_text(
        "identifier\tmzs\tintensities\tsmiles\tinchikey\tformula\tprecursor_mz\tadduct\tinstrument_type\tcollision_energy\n"
        "MSG001\t110.0713,138.0662\t0.5,1.0\tCn1cnc2c1c(=O)n(C)c(=O)n2C\tRYYVLZVUVIJVGH\tC8H10N4O2\t195.0877\t[M+H]+\tOrbitrap\t30.0\n"
        "MSG002\t110.0713,138.0662\t0.5,1.0\tCn1cnc2c1c(=O)n(C)c(=O)n2C\tRYYVLZVUVIJVGH\tC8H10N4O2\t195.0877\t[M+H]+\t\t30.0\n"
        "MSG_NIST20\t110.0713,138.0662\t0.5,1.0\tCn1cnc2c1c(=O)n(C)c(=O)n2C\tRYYVLZVUVIJVGH\tC8H10N4O2\t195.0877\t[M+H]+\tQTOF\t20.0\n"
    )
    df, audit = massspecgym.read_release(tsv, adduct_spellings=["[M+H]+", "[M+Na]+"])
    assert audit["records"] == 3
    assert audit["admissible"] == 1
    assert audit["refused"]["no_instrument"] == 1
    assert audit["refused"]["nist_origin"] == 1
    assert df["accession"][0] == "MSG001"
    assert df["ingest_lib"][0] == "massspecgym_ext"
    assert df["license"][0] == "MIT"


def test_lib_aliases_registered() -> None:
    assert "mona_ext" in LIB_ALIASES and "mona_ext" in LIB_INDEX
    assert "massspecgym_ext" in LIB_ALIASES and "massspecgym_ext" in LIB_INDEX
