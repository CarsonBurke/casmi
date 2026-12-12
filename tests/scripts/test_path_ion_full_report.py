import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit import report as fixed
from scripts.path_ion_full.report import bind_fit


def test_generative_report_binds_fit_endpoint(tmp_path):
    artifact = tmp_path / "ema_fixed.pt"
    artifact.write_bytes(b"fresh checkpoint")
    guard = {"sha256": "guard"}
    finish = {
        "recipe": "v3", "initializer": None, "guard": guard, "step": 10,
        "checkpoint": receipt.file_digest(artifact), "distinct_scans": 12,
        "epoch_draws": [12] * 5, "epoch_tape": {"sha256": "epoch"},
    }
    fit_spec = tmp_path / "result.json"
    score_spec = tmp_path / "scores.json"
    receipt.write(fit_spec, finish)
    recorded = {
        "guard": guard, "checkpoint": finish["checkpoint"], "fit_result": receipt.file_digest(fit_spec),
        "panels": {lane: {} for lane in (*fixed.PANELS, fixed.RIGHT_K64, fixed.PERM)},
    }
    receipt.write(score_spec, recorded)
    assert bind_fit(tmp_path, score_spec, Inputs())["epoch_draws"] == [12] * 5

    receipt.write(fit_spec, {**finish, "initializer": "warm start"})
    with pytest.raises(ValueError, match="signed input changed"):
        bind_fit(tmp_path, score_spec, Inputs())

    receipt.write(score_spec, {**recorded, "fit_result": receipt.file_digest(fit_spec)})
    with pytest.raises(ValueError, match="fresh generative endpoint"):
        bind_fit(tmp_path, score_spec, Inputs())
