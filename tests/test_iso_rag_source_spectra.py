import json

import polars as pl
import pytest

from scripts.iso_rag.source_spectra import admitted_spectra, lipidmaps_records, msg_metadata, msg_overlap


def test_msg_projects_labels_and_metadata_without_requiring_peak_columns(tmp_path):
    v1 = tmp_path / "v1.tsv"
    v15 = tmp_path / "v15.tsv"
    v1.write_text("identifier\tsmiles\tinchikey\tformula\tprecursor_mz\tadduct\n"
                  "a\tOCC\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N\tC2H6O\t47.049\t[M+H]+\n")
    v15.write_text(v1.read_text().replace("OCC", "CCO"))
    first, second = (msg_metadata(path, role) for path, role in zip(
        (v1, v15), ("massspecgym_v1", "massspecgym_v1_5"), strict=True,
    ))
    assert first["admissible_ms2"].to_list() == [None]
    assert first["ik14"].to_list() == ["LFQSCWFLJHTTHZ"]
    assert msg_overlap(first, second) == {
        "shared_accessions": 1, "v1_only": 0, "v1_5_only": 0, "ik14_changed": 0,
        "formula_changed": 0, "precursor_mz_changed": 0, "adduct_changed": 0, "smiles_changed": 1,
    }
    with pytest.raises(ValueError, match="unique"):
        msg_overlap(pl.concat([first, first]), second)


def test_lipidmaps_preserves_live_ids_and_binds_obsolete_accessions(tmp_path):
    ids = tmp_path / "ids.tsv"
    ids.write_text("lm_id\tinchi_key\tsmiles\tobsolete_id\n"
                   "active\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N\tCCO\told\n"
                   "active\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N\tCCO\tolder\n")
    fields = {"mz": "47.049", "adduct": "[M.]+", "spectra": [{"mz": 31.033, "intensity": 1}],
              "instrument": "Orbitrap", "ion_mode": "Postitive"}
    spectra = tmp_path / "standards.json"
    spectra.write_text(json.dumps([{"id": i, "lm_id": label, **fields} for i, label in
                                   enumerate(("active", "old", "unbound"))]))
    linked = lipidmaps_records(spectra, ids)
    assert linked["normalized_smiles"].to_list() == ["CCO", "CCO", None]
    assert linked["ionization_mode"].to_list() == ["positive"] * 3
    assert linked["adduct"].to_list() == ["[M]+"] * 3
    assert linked["refusal"].to_list() == [None, None, "no_bound_LMSD_drawing"]


def test_refused_spectral_rows_cannot_seed_identity_or_copy_evidence():
    raw = pl.DataFrame({
        "accession": ["unlicensed"], "normalized_smiles": ["CCO"], "inchikey14": ["LFQSCWFLJHTTHZ"],
        "molecular_formula": ["C2H6O"], "precursor_mz": [47.049], "ionization_mode": ["positive"],
        "adduct": ["[M+H]+"], "instrument_type": ["Orbitrap"], "admissible": [False], "refusal": ["unlicensed"],
    })
    accepted = admitted_spectra(raw, "test-source", "test", None)
    assert accepted.select("smiles", "ik14", "admissible_ms2", "copy_of_corpus").row(0) == (
        None, None, False, None,
    )
