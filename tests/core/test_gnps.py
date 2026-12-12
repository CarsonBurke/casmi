import json

import polars as pl
import pytest

from casmi.data import gnps

METHYL = "COC(=O)/C=C/c1ccc(O)cc1"
METHYL_INCHI = "InChI=1S/C10H10O3/c1-13-10(12)7-4-8-2-5-9(11)6-3-8/h2-7,11H,1H3/b7-4+"


def ions(name, smiles=METHYL, precursor="179.070", mode="Positive", quality="1", level="2", inchi="N/A",
         peaks=((91.054, 30.0), (147.044, 100.0))):
    lines = ["BEGIN IONS", f"PEPMASS={precursor}", "CHARGE=1", f"MSLEVEL={level}", "SOURCE_INSTRUMENT=LC-ESI-Orbitrap",
             f"IONMODE={mode}", f"NAME={name}", "PI=Someone", "DATACOLLECTOR=Someone else", f"SMILES={smiles}",
             f'INCHI="{inchi}"', f"LIBRARYQUALITY={quality}", f"SPECTRUMID=CCMSLIB{len(name):08d}", "SCANS=1"]
    lines += [f"{mz}\t{i}" for mz, i in peaks] + ["END IONS", ""]
    return "\n".join(lines) + "\n"


def library(root, name, *records):
    d = root / name
    d.mkdir(parents=True)
    (d / f"{name}.mgf").write_text("".join(records))
    (d / "SOURCE.json").write_text(json.dumps({"library": name, "url": f"https://x/{name}.mgf", "sha256": "0" * 64,
                                               "bytes": 1}))
    return d / f"{name}.mgf"


@pytest.fixture
def release(tmp_path):
    paths = [
        library(tmp_path, "GNPS-LIBRARY",
                ions("methyl coumarate M+H"),
                ions("methyl coumarate M+Na", precursor="201.052"),
                ions("deprotonated M-H", precursor="177.055", mode="Negative"),
                ions("Spectral Match to methyl coumarate from NIST14 M+H"),
                ions("bronze M+H", quality="3"),
                ions("candidate M+H", quality="4"),
                ions("no structure M+H", smiles="N/A"),
                ions("from inchi M+H", smiles="N/A", inchi=METHYL_INCHI),
                ions("no ion type", precursor="179.070"),
                ions("MS1 M+H", level="1")),
        library(tmp_path, "GNPS-NIST14-MATCHES", ions("Spectral Match to coumarate from NIST14 M+H")),
        library(tmp_path, "MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1",
                ions("coumaric-acid_methanol (known isomers: 2; isobaric peaks: 1) M+H", precursor="180.000"),
                ions("coumaric-acid_methanol (known isomers: 0; isobaric peaks in run: 0) M+NH4", precursor="196.097")),
        library(tmp_path, "GNPS-SUSPECTLIST", ions("suspect M+H")),
        library(tmp_path, "SOMETHING-NEW", ions("new M+H")),
    ]
    return gnps.read_release(paths, ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"], workers=1)


def test_records_and_refusals(release):
    by_name = {r["name"]: r for r in release.iter_rows(named=True)}
    assert release.height == 15 and set(release.columns) == set(gnps.COLUMNS)
    assert {n: r["refusal"] for n, r in by_name.items() if r["refusal"]} == {
        "Spectral Match to methyl coumarate from NIST14 M+H": "nist_origin",
        "candidate M+H": "library_quality",
        "no structure M+H": "no_structure",
        "no ion type": "no_adduct",
        "MS1 M+H": "not_ms2",
        "suspect M+H": "library_not_admitted",
        "new M+H": "library_not_admitted",
    }
    assert by_name["Spectral Match to coumarate from NIST14 M+H"]["admissible"]  # the library whose NIST labels are allowed
    assert release.filter(pl.col("library") == "SOMETHING-NEW")["library_decision"].item() == "unreviewed"
    assert release.filter(pl.col("library") == "GNPS-SUSPECTLIST")["ms2_mzs"].item().to_list() == []  # not kept
    assert by_name["candidate M+H"]["ms2_mzs"] == [] and by_name["candidate M+H"]["ms2_normalized_intensities"] == []


def test_fields(release):
    by_name = {r["name"]: r for r in release.iter_rows(named=True)}
    r = by_name["methyl coumarate M+H"]
    assert r["adduct"] == "[M+H]+" and r["ionization_mode"] == "positive" and r["precursor_mz"] == 179.070
    assert r["inchikey14"] == "NITWSHWHQAQBAW" and r["license"] == gnps.LICENSE and r["ingest_lib"] == gnps.LIB
    assert r["ms2_mzs"] == [91.054, 147.044] and r["ms2_normalized_intensities"] == [0.3, 1.0]
    assert r["instrument_type"] == "LC-ESI-Orbitrap" and r["collision_energy_ev"] is None and r["quality"] == 1
    assert by_name["deprotonated M-H"]["adduct"] == "[M-H]-"
    assert by_name["methyl coumarate M+Na"]["adduct"] == "[M+Na]+"
    assert by_name["from inchi M+H"]["inchikey14"] == "NITWSHWHQAQBAW"  # SMILES from the InChI
    assert by_name["from inchi M+H"]["admissible"]


def test_multiplex_records(release):
    rows = release.filter(pl.col("ingest_lib") == gnps.MULTIPLEX_LIB).sort("precursor_mz")
    assert rows["isomers"].to_list() == [2, 0] and rows["isobaric"].to_list() == [1, 0]
    assert rows["adduct"].to_list() == ["[M+H]+", "[M+NH4]+"]
    assert rows["collision_energy_orig_units"].unique().to_list() == ["NCE"]
    assert rows["collision_energy_ev"][0].to_list() == [9.0, 14.4, 21.6]  # NCE 25/40/60 at m/z 180


def test_admissibility_counts(release):
    report = gnps.admissibility(release)
    assert report["records"] == 15 and report["admissible"] == 8
    assert report["by_library"]["GNPS-SUSPECTLIST"] == {"decision": "propagated_label", "records": 1, "admissible": 0}
