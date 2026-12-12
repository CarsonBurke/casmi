import numpy as np
import pytest

from scripts.discovery import observed_search_universal_products as module


def candidates():
    x = np.zeros((3, 3, 2, 16), np.int16)
    x[0, :, :, 0] = [[2, 3], [3, 2], [4, 3]]
    x[1, :, 0, 0] = 3
    parts = np.zeros((3, 3, 2, 3))
    parts[:, :, :, 0] = -x[:, :, :, 0]
    parts[:, :, :, 1] = 2 * x[:, :, :, 0]
    return dict(atoms=x, terms=parts, width=np.array([4, 1, 0]))


def test_physical_union_and_isolated_scoring():
    slots = candidates()
    x = module.combine(slots)
    assert len(x["owner"]) == 4
    assert np.all(x["flags"][x["atoms"][:, 0] == 3] == 7)
    x["products"] = np.where(x["atoms"][:, 0] == 2, 50.0, 0.0)
    order = module.orders(x, 3, depth=2)
    for j in range(3):
        assert np.array_equal(x["atoms"][order[0, j]], slots["atoms"][0, j])
    assert (order[2] == -1).all()
    assert (order[1, :, 1] == -1).all()
    assert x["atoms"][order[0, -1, 0], 0] == 2
    assert x["atoms"][order[0, 5, 0], 0] == 4


def test_same_formula_cannot_receive_different_prices():
    slots = candidates()
    slots["terms"][0, 1, 0, 0] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        module.combine(slots)


def test_complete_mixed_charge_owners_keep_general_projector():
    from types import SimpleNamespace

    batch = SimpleNamespace(
        _vocab=("[M+H]+", "[M+2H]2+", "[2M+Na]+"),
        adduct_id=np.array([0, 2, 0, 1, 0, 2]),
        owner_offsets=np.array([0, 2, 4, 5, 6]),
        peak_off=np.arange(7),
    )
    charged, spans = module.charge_scopes(batch, np.array([50, 80, 30, 80]))
    assert charged.tolist() == [False, True, False, False]
    assert spans == [(0, 1), (1, 2), (2, 4)]
