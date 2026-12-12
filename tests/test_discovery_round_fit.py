from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import refit_spectra_features as features
from scripts.discovery import round_fit as fit
from scripts.discovery import round_models as models


@dataclass(frozen=True)
class Stub:
    spectra: object
    bits: object = None
    groups: object = None


def fake(ids=(0, 1, 4)):
    return SimpleNamespace(
        owners=np.array([2, 7]),
        indptr=np.array([0, 1, 3]),
        indices=np.array(ids),
        values=np.array([1.0, 0.8, 0.6]),
        width=5,
        owner_offsets=np.array([0, 2, 3]),
        scan=np.array([3, 4, 7]),
        sha256="a" * 64,
    )


def test_gather_all_view_rows_and_pads():
    x, y = fake(), fake((3, 1, 3))
    original = SimpleNamespace(
        indices=torch.tensor([[2, 5], [1, 4]]), weights=torch.tensor([[1.0, 0], [0.8, 0.6]])
    )
    col, val = fit.upload([x, y], x.owners, 2, "cpu", original)
    assert col.tolist() == [[2, 5], [1, 4], [0, 5], [1, 4], [3, 5], [1, 3]]
    assert (val[col == 5] == 0).all()
    assert models.view_index(
        torch.tensor([1, 0, 1, 0, 1]), torch.tensor([0.0, 0.499, 0.50, 0.749, 0.75]), 2
    ).tolist() == [1, 0, 3, 2, 5]
    with pytest.raises(ValueError):
        fit.upload([x], x.owners, 1, "cpu")
    with pytest.raises(ValueError):
        fit.upload([x], x.owners[::-1], 2, "cpu")


def test_condition_masks_aliases_together_and_protects_empty_inputs():
    ids = torch.tensor(features.BASE).repeat(6, 1)
    weights = torch.ones_like(ids).float()
    weights[:, -1] = 0
    masks = models.channel_masks("cpu")
    out = models.condition(ids, weights, masks, torch.arange(6))
    assert out.tolist() == [
        [1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 1, 1, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 1, 1, 0, 0],
    ]
    torch.testing.assert_close(
        models.condition(ids[:, :1], weights[:, :1], masks, torch.arange(6)), weights[:, :1]
    )


def test_receiver_only_changes_spectrum(monkeypatch):
    y = fake((2, 1, 4))
    monkeypatch.setattr(models.continuous_spectra, "RECEIVER", y.sha256)
    monkeypatch.setattr(models.continuous_spectra, "load_receiver", lambda: y)
    owner = Stub(fake(), object(), object())
    for arm in ("catalogue", *models.ARMS):
        target = models.receiver(arm, owner)
        assert target.bits is owner.bits and target.groups is owner.groups
        assert target.spectra is (y if arm in ("combined", "smooth") else owner.spectra)
    y.scan[0] = 1
    with pytest.raises(ValueError):
        models.receiver("smooth", owner)
    with pytest.raises(ValueError):
        models.receiver("arbitrary", replace(owner, bits=None))


def test_policies_keep_structure_embedding_contract():
    for arm in models.ARMS:
        with torch.device("meta"):
            m = models.make(arm)
        assert m.mass.shape == (65536, 256) and m.policy == "catalogue"
        assert isinstance(m, models.local_model.LocalModel) == (arm in ("combined", "local"))
        assert (models.objective(arm) == models.pair_objective.objective) == (arm in ("pair", "combined"))
