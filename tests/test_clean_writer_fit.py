import json

import numpy as np
import pytest
import torch

from casmi import receipt
from casmi.aligned.wdata import measured_neutral_mass
from casmi.aligned.wtrain import Recipe
from scripts.specworld.train_clean_writer import FORMAT, _committed_reads, _publish


def test_blind_analog_mass_uses_precursor_slots():
    lines = np.array([[1.0, 1.0], [10.0, .5]], dtype=np.float64)
    adduct = np.array([[0, 1, -1], [-1, -1, -1]], dtype=np.int16)
    pmz = np.array([[101., 61., 999.], [1., 2., 3.]], dtype=np.float32)
    np.testing.assert_array_equal(measured_neutral_mass(adduct, pmz, lines), [101., 0.])


def test_plateau_publication_recovers_with_unrecorded_timing(tmp_path):
    binding = {"roles": {"sha256": "roles"}}
    identity = {"format": FORMAT, "inputs": binding}
    recipe = Recipe(steps=8, cull_patience=4)
    state = {"step": 10, "selected_step": 4, "culled": True, "best": .5, "holdout": "signed",
             "steps_per_epoch": 2, "training_owner_count": 10, "unsupported_owners": 0,
             "measured_owner_visits": 50}
    read = {"step": 4, "held_loss": .5, "stale_looks": 0}
    rows = [read, {"step": 10, "held_loss": .51, "stale_looks": 4}]
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"step"')
    assert _committed_reads(tmp_path, 10) == rows
    directory = tmp_path / "selected"
    directory.mkdir()
    selected = directory / "000004.pt"
    header = {"step": 4, "cursor": 4, "holdout": "signed", "dev": read, "writer_v5_v4": binding}
    torch.save(header | {"step": 5}, selected)
    profile = tmp_path / "warm.json"
    profile.write_text("{}")
    with pytest.raises(ValueError, match="winning held read"):
        _publish(tmp_path, profile, identity, state, recipe)
    assert not (tmp_path / "fit.json").exists()

    torch.save(header, selected)
    expected = receipt.file_digest(selected)
    result = _publish(tmp_path, profile, identity, state, recipe)
    assert result["outputs"]["generator_checkpoint"] == expected == receipt.file_digest(tmp_path / "best.pt")
    assert result["timing_gaps"] == [[0, 10]]
    assert result["warm_wall_ms_per_step"] is None
    assert result["measured_epochs_completed"] == 5
    assert not selected.exists()
