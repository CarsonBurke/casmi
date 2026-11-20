from pathlib import Path

import polars as pl
import pytest

from scripts.bench import panel


def test_massbank_raw_retains_peak_order_and_scale(tmp_path: Path) -> None:
    path = tmp_path / "spectra.msp"
    lines = [f"{600 - i / 10:g} {i + 100}" for i in range(530)]
    path.write_text(
        "Name: other\nDB#: other\nPrecursorMZ: 99\nNum Peaks: 1\n50 10\n\n"
        "Name: selected\nDB#: MSBNK-test-A\nPrecursorMZ: 300.1234\nNum Peaks: 530\n" + "\n".join(lines) + "\n"
    )
    selected = pl.DataFrame({"release_row": [1], "accession": ["MSBNK-test-A"], "precursor_mz": [300.1234]})
    row = panel.massbank_raw(path, selected).row(0, named=True)
    assert row["raw_mz"] == [600 - i / 10 for i in range(530)]
    assert row["raw_intensity"] == list(range(100, 630))
    with pytest.raises(ValueError, match="differs from registry"):
        panel.massbank_raw(path, selected.with_columns(pl.lit("incorrect").alias("accession")))


def test_eligible_applies_key_formula_and_native_scan_guards() -> None:
    rows = pl.DataFrame(
        {
            "key": ["ok", "held_key", "held_formula", "ppm", "unsupported_adduct", "low_res", "peaks"],
            "formula": ["C12H22O", "C12H22O", "C12H24O", "C12H22O", "C12H22O", "C12H22O", "C12H22O"],
            "precursor_mz": [200.0] * 7,
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+", "[M+H]+", "[M-H2N]+", "[M+H]+", "[M+H]+"],
            "high_res": [True, True, True, True, True, False, True],
            "n_peaks": [4, 4, 4, 4, 4, 4, 3],
            "ppm": [0.0, 0.0, 0.0, 20.1, 0.0, 0.0, 0.0],
        }
    )
    result = panel.eligible(rows, pl.DataFrame({"key": ["held_key"]}), pl.DataFrame({"formula": ["C12H24O"]}))
    assert result["key"].to_list() == ["ok"]


def test_db_witnesses_compares_metric_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    database = pl.LazyFrame(
        {
            "ik14": ["same-draw", "label-alias", "wrong-formula"],
            "formula": ["C6H12O", "C6H12O", "C6H14O"],
            "smiles": ["true", "wrong", "true"],
        }
    )
    wanted = pl.DataFrame(
        {
            "train_ik14s": ["same-draw", "label-alias", "wrong-formula"],
            "formula": ["C6H12O", "C6H12O", "C6H12O"],
            "key": ["owner", "owner", "owner"],
        }
    )
    monkeypatch.setattr(
        panel,
        "metric_keys",
        lambda values, workers: pl.DataFrame(
            {
                "smiles": values,
                "key": ["owner" if value == "true" else "different" for value in values],
            }
        ),
    )
    assert panel.db_witnesses(database, wanted).to_dicts() == [{"key": "owner", "ik14": "same-draw"}]


def test_blind_input_hides_identity_and_preserves_energy_units():
    from scripts.bench.prepare import wire

    rows = pl.DataFrame({
        "qid": ["panel:ABCDEFGHIJKLMNOP", "panel:ABCDEFGHIJKLMNOP"],
        "key": ["ABCDEFGHIJKLMNOP", "ABCDEFGHIJKLMNOP"],
        "panel": ["panel", "panel"],
        "formula": ["C2H4", "C2H4"],
        "accession": ["deposit-2", "deposit-1"],
        "instrument": ["orbitrap", "orbitrap"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "mode": ["positive", "positive"],
        "precursor_mz": [29.0, 29.0],
        "ce": [[20.0], [25.0]],
        "ce_units": ["NCE", "eV"],
        "raw_mz": [[1.0, 2.0], [3.0, 4.0]],
        "raw_intensity": [[.5, 1.0], [1.0, .5]],
    })
    blind, answers = wire(rows)
    assert blind["molecule_id"].to_list() == ["m_000000", "m_000000"]
    assert blind["spectrum_id"].to_list() == ["s_000000", "s_000001"]
    assert blind["ms2_mzs"].to_list() == [[3.0, 4.0], [1.0, 2.0]]
    assert blind["collision_energy_ev"].to_list() == [[25.0], None]
    assert blind["collision_energy_orig"].to_list() == ["25.0", "20.0"]
    assert not set(blind.columns) & {"key", "qid", "formula", "accession"}
    assert answers["key"].to_list() == ["ABCDEFGHIJKLMNOP"]
