import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import selection_production as serving


def miniature(root, monkeypatch):
    inventory = SimpleNamespace(
        mass=np.array([10.0, 23.0]),
        formula=np.zeros((2, 16), np.int16),
        off=np.array([0, 3, 5]),
        reps=np.array([3, 2], np.int32),
    )
    aliases = np.array([2, 4], np.int32)
    density = serving.selection_density.Density(
        np.array([[2, 1, 1], [1, 0, 1]], np.uint32), serving.selection_density.axis_digest(inventory)
    )
    density.save(root / "density.npz")
    pin = hashlib.sha256((root / "density.npz").read_bytes()).hexdigest()
    receipt = json.dumps(
        dict(
            table=pin,
            axis=density.axis,
            aliases=hashlib.sha256(aliases.astype("<i8")).hexdigest(),
            schema="casmi.selection.production.v1",
            serving_only=True,
            allow_training=False,
            allow_evaluation=False,
        )
    ).encode()
    (root / "receipt.json").write_bytes(receipt)
    monkeypatch.setattr(serving, "RECEIPT", hashlib.sha256(receipt).hexdigest())
    monkeypatch.setattr(serving, "TABLE", pin)
    return inventory, aliases, density


def test_competition_reader_binds_eligibility(tmp_path, monkeypatch):
    inventory, banned, ref = miniature(tmp_path, monkeypatch)
    placed = serving.read(tmp_path, inventory, banned)
    np.testing.assert_array_equal(placed.dense(), ref.dense())
    for wrong in (banned[::-1], banned[1:], banned.astype(float), np.array([[2, 4]])):
        with pytest.raises(ValueError, match="policy"):
            serving.read(tmp_path, inventory, wrong)
    inventory.mass[0] += 1
    with pytest.raises(ValueError, match="order"):
        serving.read(tmp_path, inventory, banned)


def test_competition_reader_rejects_invalid_archive(tmp_path, monkeypatch):
    inventory, banned, _ = miniature(tmp_path, monkeypatch)
    (tmp_path / "density.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="table"):
        serving.read(tmp_path, inventory, banned)
    (tmp_path / "receipt.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="receipt"):
        serving.read(tmp_path, inventory, banned)
