"""Owner-disjoint convergence and signed checkpoint compatibility."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import receipt
from scripts.specworld.train_physics import ENCODERS, FORMAT, V4_FORMAT, load_fit_checkpoint, owner_partition


def test_probe_reserves_whole_formulas():
    data = SimpleNamespace(
        owners=np.arange(12),
        formulas=np.array(["CH4", "C2H4", "C2H4", "C2H4", "C3H6", "C3H6", "C4H8", "C4H8",
                           "C5H10", "C6H12", "C7H14", "C8H16"]),
    )
    train, probe, plan = owner_partition(data, 5)
    assert 0 < len(probe) <= 5
    assert plan["train_owners"] + plan["probe_owners"] == 12
    assert not (set(data.formulas[train]) & set(data.formulas[probe]))
    again, same_probe, same_plan = owner_partition(data, 5)
    np.testing.assert_array_equal(train, again)
    np.testing.assert_array_equal(probe, same_probe)
    assert plan == same_plan
    train, probe, plan = owner_partition(data, 0)
    assert train is None and not len(probe) and plan == {"train_owners": 12, "probe_owners": 0}


@pytest.mark.parametrize("version", [3, 4])
def test_signed_checkpoint_allows_completed_epochs_with_earlier_probe_selection(tmp_path, version):
    path = tmp_path / "ema.pt"
    common = {"format": FORMAT if version == 3 else V4_FORMAT, "encoders": ENCODERS,
              "config": {}, "physics_width": 128, "fit_binding": {"max_cuts": 3}, "max_cuts": 3}
    checkpoint = common | {"model": {}, "steps": 10, "primary_acquisitions": 80}
    fit = common | {"steps": 10, "primary_acquisitions": 80, "epoch_owner_visits": 80}
    if version == 4:
        checkpoint["selected_epoch"] = 1
        fit.update(selected_epoch=1, completed_epochs=2, train_plan={"epochs": 4, "epoch_steps": 10},
                   steps=20, primary_acquisitions=160, stop_reason="probe_plateau")
    torch.save(checkpoint, path)
    fit["checkpoint"] = receipt.file_digest(path)
    receipt.write(tmp_path / "fit.json", fit)
    loaded, proof, digest, got_version = load_fit_checkpoint(path)
    assert (loaded, proof, digest, got_version) == (checkpoint, fit, fit["checkpoint"], version)
    fit["primary_acquisitions"] += 1
    receipt.write(tmp_path / "fit.json", fit)
    with pytest.raises(ValueError, match="completed signed"):
        load_fit_checkpoint(path)
