from types import SimpleNamespace

import pytest
import torch

from scripts.discovery import rotation_fit as fit


def test_checks_unpacked_address_and_groups_including_last():
    table = SimpleNamespace(
        neg=torch.tensor([[[0, 1, 2]], [[4, 3, 2]]], dtype=torch.int32),
        bits=torch.tensor([[8, 4], [1, 2], [6, 0], [1, 255], [128, 2], [0, 0]], dtype=torch.uint8),
        owners=SimpleNamespace(shifts=torch.arange(7, -1, -1).byte()),
        family=torch.tensor([0, 1, 3, 2, 2, -1]),
        importance=torch.arange(6).float(),
    )

    def gather(ids):
        return (
            fit.refit.unpack(table.bits[ids], table.owners.shifts).bfloat16(),
            table.family[ids],
            table.importance[ids],
        )

    table.gather = gather
    fit.check_addresses(table)
    table.gather = lambda ids: gather(ids % 5)
    with pytest.raises(ValueError, match="expanded"):
        fit.check_addresses(table)


def test_pair_and_reference_have_identical_observations():
    owners = SimpleNamespace(observations=lambda ids: (ids, ids + 1))
    view = fit.OriginalObservations(SimpleNamespace(owners=owners))
    assert view.get("pair", 3) == owners.observations(3)
    with pytest.raises(ValueError):
        view.get("smooth", 3)
