import json

import numpy as np
import polars as pl
import pytest

from casmi.isoformer.anchor_calibration import (
    FORMAT,
    MAX_NOMINEES,
    MODEL_ROLES,
    WEIGHT_NAMES,
    calibrate,
    load_calibration,
)
from casmi.receipt import file_digest


@pytest.fixture
def manifest(tmp_path):
    models = {role: tmp_path / role for role in MODEL_ROLES}
    for role, path in models.items():
        path.write_text(role)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "format": FORMAT,
        "max_nominees": MAX_NOMINEES,
        "models": {role: file_digest(file) for role, file in models.items()},
        "weights": dict(zip(WEIGHT_NAMES, (1.0, 2.0, 0.0, 0.0, 0.5), strict=True)),
        "guard": {"domain_support": ["timstof", "qtof"], "min_finite_fraction": 0.8},
    }))
    return path, file_digest(path)["sha256"], models


@pytest.fixture
def window():
    nominees = pl.DataFrame({
        "qid": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "ik14": ["a", "b"] * 5,
        "ok": [True] * 10,
        "draws": [["a"], ["b"]] * 5,
    })
    roster = nominees.select("qid", "ik14")
    iso = roster.with_columns(
        score=pl.Series([0.0, 2.0] * 5), ll_weighted=pl.lit(1.0), r_iso=pl.lit(1.0)
    ).reverse()
    writer = roster.with_columns(
        writer_score=pl.Series([1.0, 0.0, 0.0, 0.0, 3.0, None, 1.0, 0.0, 1.0, 0.0]),
    )
    incumbent = pl.concat((
        roster.with_columns(stage2_score=pl.Series([7.0, 6.0] * 5)),
        pl.DataFrame({"qid": [1, 2], "ik14": ["outside", "outside"], "stage2_score": [8.0, 1.0]}),
    ))
    scans = pl.DataFrame({
        "qid": [1, 1, 2, 3, 4, 5, 5],
        "scan": [0, 1, 0, 0, 0, 0, 1],
        "domain": ["timstof", "qtof", "orbitrap", "timstof", "orbitrap", "timstof", None],
        "has_measured_ce": [False, False, False, False, True, False, False],
    })
    return incumbent, nominees, iso, writer, scans


def test_manifest_binds_bytes_and_every_model(manifest):
    path, digest, models = manifest
    cfg = load_calibration(path, expected_sha256=digest, models=models)
    assert cfg.weights["full"] == 1.0
    with pytest.raises(ValueError, match="calibration digest"):
        load_calibration(path, expected_sha256="0" * 64, models=models)
    models["stage2_fold4"].write_text("replacement")
    with pytest.raises(ValueError, match="stage2_fold4"):
        load_calibration(path, expected_sha256=digest, models=models)


def test_fixed_guard_preserves_unadmitted_and_nonnominated_rows(manifest, window):
    path, digest, models = manifest
    incumbent, *_ = window
    cfg = load_calibration(path, expected_sha256=digest, models=models)
    original = incumbent.clone()
    result = calibrate(*window, cfg)
    assert result.admissions["active"].to_list() == [True, False, False, True, False]
    assert result.scores.select("qid", "ik14", "draws").to_dicts() == [
        {"qid": 1, "ik14": "a", "draws": ["a"]}, {"qid": 1, "ik14": "b", "draws": ["b"]},
        {"qid": 4, "ik14": "a", "draws": ["a"]}, {"qid": 4, "ik14": "b", "draws": ["b"]},
    ]
    np.testing.assert_array_equal(result.scores["score"], [-0.5, 0.5, -0.5, 0.5])
    assert incumbent.equals(original)


def test_rejects_wrong_or_duplicate_reader_keys(manifest, window):
    path, digest, models = manifest
    incumbent, nominees, iso, writer, scans = window
    cfg = load_calibration(path, expected_sha256=digest, models=models)
    wrong = writer.with_columns(
        pl.when(pl.col("qid") == 1).then(pl.lit("elsewhere")).otherwise(pl.col("ik14")).alias("ik14")
    )
    with pytest.raises(ValueError, match="writer must have unique"):
        calibrate(incumbent, nominees, iso, wrong, scans, cfg)
    with pytest.raises(ValueError, match="IsoFormer does not exactly cover"):
        calibrate(incumbent, nominees, iso.head(9), writer, scans, cfg)
