import zipfile
from pathlib import Path

import polars as pl
import pytest
from rdkit import Chem
from test_massbank import OPEN, catalog, msp, record

from casmi.data import hmdb
from casmi.data.massbank import read_release

METHYL = "COC(=O)/C=C/c1ccc(O)cc1"  # [M+H]+ 179.0703
ETHYL = "CCOC(=O)/C=C/c1ccc(O)cc1"  # [M+H]+ 193.0859
PEAKS = ((91.054, 30.0), (119.049, 60.0), (147.044, 100.0))


def ik14(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def xml(hmdb_id: str, *, source=None, source_id=None, adduct="M+H", adduct_mass="179.0703", notes=None,
        reference=None, predicted="false", mode="Positive", energy="20", analyzer="QTOF", peaks=PEAKS) -> str:
    """One spectrum file in the release's layout."""
    def field(tag, value):
        return f"<{tag} nil=\"true\"/>" if value is None else f"<{tag}>{value}</{tag}>"
    refs = "" if reference is None else (
        f"<reference><database>{reference[0]}</database><ref-text>{reference[1]}</ref-text></reference>")
    body = "".join(f"<ms-ms-peak><mass-charge>{mz}</mass-charge><intensity>{i}</intensity></ms-ms-peak>"
                   for mz, i in peaks)
    return ("<?xml version=\"1.0\" encoding=\"UTF-8\"?><ms-ms>"
            + "".join(field(t, v) for t, v in [
                ("notes", notes), ("instrument-type", None), ("collision-energy-voltage", energy),
                ("ionization-mode", mode), ("predicted", predicted), ("analyzer-type", analyzer),
                ("data-source", source), ("data-source-id", source_id), ("adduct", adduct),
                ("adduct-mass", adduct_mass), ("database-id", hmdb_id)])
            + f"<references>{refs}</references><ms-ms-peaks>{body}</ms-ms-peaks></ms-ms>")


def write_zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return path


def sdf(structures: dict[str, str]) -> str:
    return "".join(f"\n  mol\n\nM  END\n> <HMDB_ID>\n{i}\n\n> <SMILES>\n{s}\n\n$$$$\n" for i, s in structures.items())


def mona(entries: list[dict]) -> str:
    return msp([{"Name": "x"} | e | {"peaks": [(91.054, 1)]} for e in entries])


@pytest.fixture
def release(tmp_path):
    files = {
        "HMDB1_ms_ms_spectrum_1_experimental.xml": xml("HMDB1", source="MassBank", source_id="AU000001"),
        "HMDB1_ms_ms_spectrum_2_experimental.xml": xml("HMDB1", source="MoNA", source_id="VF-NPL-1"),
        "HMDB1_ms_ms_spectrum_3_experimental.xml": xml("HMDB1", source="MoNA", source_id="MoNA000003"),  # no license
        "HMDB1_ms_ms_spectrum_4_experimental.xml": xml("HMDB1", source="MoNA", source_id="MoNA000004"),  # ND
        "HMDB1_ms_ms_spectrum_5_experimental.xml": xml(
            "HMDB1", adduct=None, adduct_mass=None,
            notes="adduct_type [M+H]+ original_collision_energy 20 CannabisDB spectra from NIST14 2020 June"),
        "HMDB1_ms_ms_spectrum_6_experimental.xml": xml(
            "HMDB1", adduct=None, adduct_mass=None, notes="From Sumner Library",
            reference=("Bruker-Sumner MetaboBASE Plant Library", "Plant Biology, The Noble Foundation")),
        "HMDB1_ms_ms_spectrum_7_experimental.xml": xml("HMDB1", source="iTree", source_id=None),
        "HMDB1_ms_ms_spectrum_8_experimental.xml": xml(  # names MoNA but no record id
            "HMDB1", adduct=None, adduct_mass=None, notes="instrument=qTof",
            reference=("MoNA", "MoNA - MassBank of America")),
        "HMDB1_ms_ms_spectrum_9_experimental.xml": xml("HMDB1", source="MoNA", source_id="MoNA000009"),  # ethyl
        "HMDB1_ms_ms_spectrum_10_experimental.xml": xml("HMDB1", source="MoNA", source_id="MoNA000010"),  # [M+Na]+
        "HMDB1_ms_ms_spectrum_11_experimental.xml": xml("HMDB1", source="MoNA", source_id="VF-NPL-1",
                                                        adduct_mass="-1.0"),
        "HMDB1_ms_ms_spectrum_12_experimental.xml": xml("HMDB1", source="MoNA", source_id="VF-NPL-1",
                                                        predicted="true"),
        "HMDB1_ms_ms_spectrum_13_experimental.xml": xml("HMDB1", source="MassBank", source_id="AU000002"),
        "HMDB1_ms_ms_spectrum_14_experimental.xml": xml("HMDB1", source="MoNA", source_id="MoNA999999"),  # absent
        "HMDB2_ms_ms_spectrum_15_experimental.xml": xml("HMDB2", source="HMDB", source_id="HMDB2_1",
                                                        adduct="M-H", adduct_mass="191.0714", mode="Negative"),
    }
    zip_path = write_zip(tmp_path / "spectra.zip", files)
    structures = write_zip(tmp_path / "structures.zip", {"structures.sdf": sdf({"HMDB1": METHYL, "HMDB2": ETHYL})})
    key = "InChIKey"
    mona_path = write_zip(tmp_path / "mona.zip", {"mona.msp": mona([
        {"DB#": "VF-NPL-1", key: f"{ik14(METHYL)}-UHFFFAOYSA-N", "Precursor_type": "[M+H]+",
         "Instrument_type": "LC-ESI-QTOF", "Collision_energy": "40 eV",
         "Comments": '"submitter=someone (a university)" "license=CC BY"'},
        {"DB#": "MoNA000003", key: f"{ik14(METHYL)}-UHFFFAOYSA-N", "Precursor_type": "[M+H]+",
         "Comments": '"submitter=someone"'},
        {"DB#": "MoNA000004", key: f"{ik14(METHYL)}-UHFFFAOYSA-N", "Precursor_type": "[M+H]+",
         "Comments": '"license=CC BY-NC-ND"'},
        {"DB#": "MoNA000009", key: f"{ik14(ETHYL)}-UHFFFAOYSA-N", "Precursor_type": "[M+H]+",
         "Comments": '"license=CC0"'},
        {"DB#": "MoNA000010", key: f"{ik14(METHYL)}-UHFFFAOYSA-N", "Precursor_type": "[M+Na]+",
         "Comments": '"license=CC0"'},
    ])})
    (tmp_path / "r.msp").write_text(msp([record("MSBNK-Athens_Univ-AU000001", Instrument_type="LC-ESI-ITFT"),
                                         record("MSBNK-Athens_Univ-AU000002", Name="from the NIST library")]))
    (tmp_path / "c.json").write_text(catalog([("MSBNK-Athens_Univ-AU000001", OPEN, None),
                                              ("MSBNK-Athens_Univ-AU000002", OPEN, None)]))
    massbank = read_release(tmp_path / "r.msp", tmp_path / "c.json", ["[M+H]+", "[M-H]-"])
    return hmdb.read_release(zip_path, structures, massbank, mona_path, ["[M+H]+", "[M-H]-", "[M+Na]+"])


def test_refusals_trace_each_record_to_the_one_hmdb_copied(release):
    refusal = dict(zip(release["accession"].str.extract(r"_(\d+)$").cast(int), release["refusal"], strict=True))
    assert refusal == {1: None, 2: None, 3: "unlicensed", 4: "license_not_open", 5: "nist_origin",
                       6: "vendor_library", 7: "vendor_library", 8: "untraced_source",
                       9: "label_differs_from_source", 10: "adduct_differs_from_source", 11: "no_precursor",
                       12: "predicted", 13: "nist_origin", 14: "untraced_source", 15: None}
    assert release["admissible"].to_list() == [r is None for r in refusal.values()]
    counts = hmdb.admissibility(release)
    assert counts["admissible"] == 3 and sum(counts["refused"].values()) == 12
    assert list(counts["refused"]) == list(hmdb.REFUSALS)


def test_admitted_rows_take_the_copied_records_fields(release):
    rows = release.filter(pl.col("admissible"))
    assert rows["ingest_lib"].to_list() == ["hmdb-massbank_ext", "hmdb-mona_ext", "hmdb_ext"]
    assert rows["normalized_smiles"].to_list() == [METHYL, METHYL, ETHYL]
    assert rows["inchikey14"].to_list() == [ik14(METHYL), ik14(METHYL), ik14(ETHYL)]
    assert rows["adduct"].to_list() == ["[M+H]+", "[M+H]+", "[M-H]-"]
    assert rows["ionization_mode"].to_list() == ["positive", "positive", "negative"]
    assert rows["precursor_mz"].to_list() == [179.0703, 179.0703, 191.0714]
    # The copied record's instrument and energies; HMDB's analyser class and bare number where it has none.
    assert rows["instrument_type"].to_list() == ["LC-ESI-ITFT", "LC-ESI-QTOF", "QTOF"]
    assert rows["collision_energy_ev"].to_list() == [[20.0], [40.0], [20.0]]
    assert rows["license"].to_list() == [OPEN, "CC BY", hmdb.LICENSE]
    assert rows["ms2_mzs"][0].to_list() == [91.054, 119.049, 147.044]
    assert rows["ms2_normalized_intensities"][0].to_list() == pytest.approx([0.3, 0.6, 1.0])
    assert rows["high_res_only"].all() and rows["spectrum_type"].unique().to_list() == ["MS2"]
    assert set(release.columns) == set(hmdb.COLUMNS)


def test_a_file_declaring_entities_is_an_error(tmp_path):
    bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><ms-ms>&a;</ms-ms>'
    with pytest.raises(ValueError, match="DTD"):
        list(hmdb.spectra(write_zip(tmp_path / "s.zip", {"x.xml": bomb})))


def test_mona_records_are_read_without_peaks(tmp_path):
    path = write_zip(tmp_path / "m.zip", {"m.msp": mona([{"DB#": "A", "Comments": '"license=CC0"'},
                                                          {"DB#": "B", "Precursor_type": "[M-H]-"}])})
    rows = hmdb.mona_records(path, ["B", "C"])
    assert rows["DB#"].to_list() == ["B"] and rows["Precursor_type"].to_list() == ["[M-H]-"]
