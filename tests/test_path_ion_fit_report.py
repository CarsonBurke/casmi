import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit.report import (
    bind_score_receipt,
    nonnegative_listwise_weight,
    oof_readout,
    score_rows,
)


def test_score_tape_covers_exact_supported_drawing_coordinates():
    signed = pl.DataFrame({
        "bag_id": [3, 3, 3], "qid": [5, 5, 5], "row": [104, 110, 117],
        "ik14": ["A", "B", "C"], "ok": [True, False, True],
    })
    got = signed.filter("ok").drop("ok").with_columns(score=pl.Series([.1, .2]), ll=pl.Series([.7, .4]))
    result = score_rows(signed, got)
    assert result["pathion"].to_list() == [.1, None, .2]
    with pytest.raises(ValueError, match="eligible coverage"):
        score_rows(signed, got.head(1))
    with pytest.raises(ValueError, match="unknown drawing or physical row"):
        score_rows(signed, got.with_columns(pl.col("row") + 1))
    with pytest.raises(ValueError, match="repeated identity"):
        score_rows(signed, pl.concat([got, got.head(1)]))


def test_w1_calibration_uses_only_other_folds_and_checks_scan_embargo():
    bags = pl.DataFrame({
        "bag_id": [0, 1, 2, 3, 4], "fold_family": [0, 1, 2, 3, 4],
        "family": list("abcde"), "truth_key": list("WXYZQ"),
        "spectra": [[5], [6], [7], [8], [9]], "guarded": [True] * 5,
    })
    rows = pl.DataFrame({
        "bag_id": np.repeat(np.arange(5), 2),
        "is_true": np.tile([True, False], 5),
        "pathion": np.tile([.4, .1], 5),
        "incumbent": np.tile([0., 1.], 5),
    })
    a, a_fit = oof_readout(bags, rows, "incumbent")
    swapped = rows.with_columns(pl.when(pl.col("bag_id") == 0).then(~pl.col("is_true")).otherwise(pl.col("is_true")).alias("is_true"))
    b, b_fit = oof_readout(bags, swapped, "incumbent")
    assert a_fit[0] == b_fit[0]
    assert a_fit[1] != b_fit[1]
    assert a.filter(bag_id=0)["held_family_fusion"].equals(b.filter(bag_id=0)["held_family_fusion"])
    crossing = bags.with_columns(spectra=pl.Series([[5], [5], [7], [8], [9]]))
    with pytest.raises(ValueError, match="registered fold crosses spectra"):
        oof_readout(crossing, rows, "incumbent")


def test_calibrator_leaves_no_useful_residual_at_zero_scale():
    base = np.array([1., -1., 1., -1.])
    residual = -base
    y = np.array([1., 0., 1., 0.])
    assert nonnegative_listwise_weight(base, residual, y, np.array([2, 2])) == 0.



def test_score_receipt_binds_the_actual_staged_acquisition_manifest(tmp_path):
    tape, score = tmp_path / "scores.parquet", tmp_path / "scores.json"
    tape.write_bytes(b"example")
    stage = tmp_path / "manifest.json"
    manifest = {"format": "path-ion-eval-input-v1", "panel": "w1", "spectra": "given"}
    receipt.write(stage, manifest)
    receipt.write(score, {"output": receipt.file_digest(tape), "panels": {"w1": receipt.file_digest(stage)}})
    assert bind_score_receipt(Inputs(), tape, score, (tmp_path,)) == {"w1"}
    receipt.write(stage, manifest | {"spectra": "different"})
    with pytest.raises(ValueError, match="signed input changed"):
        bind_score_receipt(Inputs(), tape, score, (tmp_path,))
