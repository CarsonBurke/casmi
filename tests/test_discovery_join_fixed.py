from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import join_fixed as fixed


def test_inventory_and_role_identity():
    bank = SimpleNamespace(owners=np.array([1, 4, 6]), group=np.array([1, 0, 0]), formula=np.array([9, 5]))
    sample = dict(owners=np.array([1, 6]), formula=np.array([5, 9]))
    np.testing.assert_array_equal(fixed.indices(sample, bank), [0, 2])
    for key, value in (("owners", [2, 6]), ("owners", [1, 7]), ("formula", [9, 9])):
        with pytest.raises(ValueError, match="inventory"):
            fixed.indices({**sample, key: np.array(value)}, bank)


def test_mismatched_energies_or_model_order_rejected():
    db = {name: np.arange(3, dtype="f4") + i for i, name in enumerate(fixed.NAMES)}
    menu = {name: np.arange(5, dtype="f4") for name in fixed.NAMES}
    ptr = np.array([0, 2, 3])
    expected = np.array([[1, 3], [2, 4]])
    assert fixed.align(db, menu, ptr, 5, expected)["decoy"]["fixed_prices"] is menu["decoy"]
    with pytest.raises(ValueError, match="drift"):
        fixed.align(db, menu, ptr, 5, expected[::-1])
    with pytest.raises(ValueError, match="axes"):
        fixed.align(dict(reversed(db.items())), menu, ptr, 5, expected)
    with pytest.raises(ValueError, match="incomplete"):
        fixed.align(db, menu, ptr, 6, expected)


def test_matching_slots_read_in_owner_order():
    prices = np.arange(20).reshape(2, 10)
    proof = dict(
        arms=["a", "b"],
        allow_promotion=False,
        fit="fit",
        catalogue=fixed.projection.catalogue_replay.RECEIPT_SHA,
    )
    module = SimpleNamespace(tape=lambda *_: (prices, proof), NAMES=("a", "b"))
    layout = SimpleNamespace(scores=np.array([0, 3, 8, 10]))
    out = fixed.matching_tape(module, "fit", "pin", layout, [0, 2], ("b",))
    assert out["b"].tolist() == [10, 11, 12, 18, 19]


def test_probes_equal_full_diagonal():
    q = torch.arange(24).reshape(3, 8).float()
    bits = torch.tensor([[5], [6], [127]], dtype=torch.uint8)
    net = SimpleNamespace(candidate=lambda x: x)
    np.testing.assert_array_equal(
        fixed.probes(net, q, bits), np.diag(q.numpy() @ np.unpackbits(bits.numpy(), axis=1).T)
    )
