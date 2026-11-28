from dataclasses import asdict

import pytest

from scripts.fwd_cascade.train import fit_config
from scripts.specworld import train_physics_v5 as train


def test_endpoint_binds_signed_passes_and_matching_law(monkeypatch, tmp_path):
    config = {
        "model": asdict(fit_config(("[M+H]+",))),
        "matching_law": "isotope",
        "epochs": 3,
        "ce_missing": .35,
        "scan_weighting": {"heavy_weight": 1.0, "minor_weight": 1.0},
    }
    saved = {"config": config}
    finish = {"epoch_draws": [1_601_698] * 3}
    audit = tmp_path / "audit.json"

    def checked(run_dir, audit_path, *, artifact_format):
        assert (run_dir, audit_path, artifact_format) == (tmp_path, audit, train.FORMAT)
        return saved, finish

    monkeypatch.setattr(train, "checked_endpoint", checked)
    assert train.checked_v5_endpoint(tmp_path, audit) == (saved, finish)
    for key, value in (("epochs", 2), ("matching_law", "monoisotopic"), ("ce_missing", 0.0)):
        old, config[key] = config[key], value
        with pytest.raises(ValueError, match="registered v5 fit"):
            train.checked_v5_endpoint(tmp_path, audit)
        config[key] = old
