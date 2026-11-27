import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import parse_adduct
from scripts.four_engine_regime import inputs
from scripts.frontier_autopsy.sources import FrontierPanel


def _panel(name, spectra, queries, rows=None):
    return FrontierPanel(name=name, queries=queries, spectra=spectra, rows=rows, inputs=[], provenance={})


def test_acquisition_features_use_swapped_physical_rows_and_no_truth_metadata(tmp_path):
    pl.DataFrame({"adduct": ["[M+H]+", "[M+Cl]-"], "mode": ["positive", "negative"],
                  "precursor_mz": [240., 700.], "n_peaks": [18, 27]}).write_parquet(tmp_path / "meta.parquet")
    np.save(tmp_path / "ce.npy", np.asarray([[20., np.nan], [np.nan, np.nan]], dtype=np.float32))
    queries = pl.DataFrame({"qid": [5], "spectra": [[0]], "mass": [999.], "truth_formula": ["C4H4"]})
    right = _panel("np500-table", tmp_path, queries)
    swap = replace(right, name="np500-table_perm",
                   queries=queries.with_columns(pl.lit([1]).alias("spectra")))
    normal, _, _ = inputs.acquisition_features(right)
    swapped, _, _ = inputs.acquisition_features(swap)

    assert "neutral_mass" not in normal.columns and "truth_formula" not in normal.columns
    assert normal["physical_neutral_mass"][0] == pytest.approx(parse_adduct("[M+H]+").neutral_mass(240.))
    assert swapped["physical_neutral_mass"][0] == pytest.approx(parse_adduct("[M+Cl]-").neutral_mass(700.))
    assert normal["ce_present"][0] and not swapped["ce_present"][0]
    assert swapped["has_negative"][0] and swapped["has_cl"][0]


def test_two_cut_receipt_binds_all_native_candidates_and_ignores_truth(tmp_path, monkeypatch):
    geometry = tmp_path / inputs.GEOMETRY
    geometry.mkdir(parents=True)
    name = "np500-table_perm"
    path = geometry / f"{name}-scores.parquet"
    proof = geometry / f"{name}.json"
    t = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "tight_raw": [0.3, 0.8, float("nan")]})
    t.write_parquet(path)
    proof.write_text(json.dumps({"config": {"panel": name}, "inputs": {"scores": receipt.file_digest(path)}}))
    monkeypatch.setitem(inputs.GEOMETRY_SHA, name, receipt.file_digest(proof)["sha256"])
    panel = _panel(name, tmp_path, pl.DataFrame({"qid": [1], "spectra": [[0]]}),
                   t.select("qid", "ik14").with_columns(is_true=pl.Series([True, False, False])))

    read, _ = inputs.two_cut_features(panel, tmp_path)
    assert read.select(pl.col("two_cut_hit").max()).item() == pytest.approx(.8)
    assert read["two_cut_hit"].null_count() == 1
    with pytest.raises(ValueError, match="identities disagree"):
        inputs.two_cut_features(replace(panel, rows=panel.rows.head(2)), tmp_path)
    with pytest.raises(ValueError):
        path.write_bytes(b"corrupt")
        inputs.two_cut_features(panel, tmp_path)


def test_treecross_audit_reuses_only_identical_fit_config():
    first = {"train": {"lr": .001, "resume": "", "stop_after_sec": 100},
             "corpus": {"blocked": "proof"}, "model": {"width": 32}}
    final = first | {"train": first["train"] | {"resume": str(inputs.TC_RUN / "ckpt_last.pt"),
                                               "stop_after_sec": 200}}
    inputs._check_treecross_continuation(first, final)
    with pytest.raises(ValueError, match="outside the audited"):
        inputs._check_treecross_continuation(first, final | {"corpus": {"blocked": "other"}})
