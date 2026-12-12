"""Receipt and plateau checks for a lattice EMA continuation."""

import numpy as np
import pytest
import torch

from casmi import receipt
from scripts.specworld import train_physics_v6 as fit


def test_continuation_endpoint_keeps_signed_incumbent(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    audit.write_text("{}")
    guard = receipt.file_digest(audit)
    epoch = {"manifest": {"sha256": "epoch"}, "steps": 2}
    monkeypatch.setattr(fit, "open_audit", lambda _: {"epoch": epoch, "fit_binding": {"inventory_scans": 5}})
    np.save(tmp_path / "schedule.npy", [[0, 1], [1, 0], [0, 1]])
    continuation = {"baseline_nll": 2.5}
    config = {
        "continuation": continuation, "guard": guard, "epoch_tape": epoch["manifest"],
        "fit_scans": 5, "steps_per_epoch": 2,
        "probe_binding": {"fit_overlap": {"owners": 0, "keys": 0, "formulas": 0, "scan_copies": 0}},
    }
    path = tmp_path / "ema_fixed.pt"
    torch.save({"config": config, "step": 0}, path)
    history = [{"epoch": e, "nll": 2.51, "best_epoch": 0, "stale": e} for e in (1, 2, 3)]
    result = {
        "format": fit.FORMAT, "stop_reason": "probe_plateau", "guard": guard, "epoch_tape": epoch["manifest"],
        "checkpoint": receipt.file_digest(path), "schedule": receipt.file_digest(tmp_path / "schedule.npy"),
        "continuation": continuation, "epoch_draws": [5] * 3, "distinct_scans": 5, "selected_epoch": 0,
        "probe_history": history, "step": 6, "updates": {"adamw": 6, "ema": 6},
    }
    receipt.write(tmp_path / "result.json", result)
    assert fit.checked_endpoint(tmp_path, audit)[0]["step"] == 0
    history[1]["stale"] = 0
    receipt.write(tmp_path / "result.json", result)
    with pytest.raises(ValueError, match="selection rule"):
        fit.checked_endpoint(tmp_path, audit)
