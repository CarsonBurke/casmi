import pytest

from scripts.discovery.standard_formulas import META, assess, audit, rows


def observation(**kwargs):
    example = {
        **META,
        "INCHIKEY": "A" * 14 + "-" + "B" * 10 + "-N",
        "SMILES": "OCC(O)C(O)CO",
        "FORMULA": "C4H10O4",
        "EXACTMASS": "122.05791",
        "SPECTRUMID": "1",
        "ADDUCT": "[M+H]+",
        "PEPMASS": "123.06518",
        "IONMODE": "Positive",
        "CHARGE": "1+",
        "Num peaks": "1",
    }
    return {**example, **kwargs}


def test_formula_guard_and_conservative_siblings():
    pair = [observation(), observation(SPECTRUMID="2", ADDUCT="[M+2H]+2")]
    result = audit(pair, set(), set())
    assert result["metadata"] == {"compatible": 1, "charge_conflict": 1}
    assert result["unknown_formula_and_key_no_n_ge4o"] == 1
    assert result["unknown_formula_and_key_all_siblings"] == 0
    assert audit(pair, set(), {"C4H10O4"})["unknown_formula_and_key"] == 0
    assert audit(pair, {"A" * 14}, set())["unknown_formula_and_key"] == 0
    assert assess(observation(PEPMASS="nan")) == "ion_mass"


def test_layout_and_uri():
    stream = ["BEGIN IONS"] + [f"{k}={v}" for k, v in observation().items()] + ["20.00 1", "END IONS"]
    assert list(rows(stream)) == [observation()]
    for text in (stream[:-1], stream[:-2] + ["END IONS"], stream[:1] + ["PI=other"] + stream[1:]):
        with pytest.raises(ValueError):
            list(rows(text))


def test_unassigned_scan_cannot_silently_become_an_owner():
    row = observation()
    del row["INCHIKEY"], row["SMILES"]
    result = audit([row], set(), set())
    assert result["all_keys"] == 0 and result["metadata"] == {"missing_identity": 1}
