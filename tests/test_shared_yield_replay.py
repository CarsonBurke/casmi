import torch

from casmi.chem import PROTON
from casmi.e2s.gpumatch import match
from scripts.shared_yield.replay import sparse_match


def test_sparse_cpu_match_agrees_with_native_live_edge_table():
    physical = torch.tensor([64., 64., 65., 120., 125., 0.], dtype=torch.float64)
    protonated = physical[0] + PROTON
    batch = {
        "row_mass": physical, "row_h": torch.tensor([8, 9, 10, 7, 11, 0]),
        "row_o": torch.tensor([0, 1, 2, 3, 4, 0]), "row_spec": torch.tensor([0, 0, 0, 1, 1, 2]),
        "spec_charge": torch.tensor([1, 1, 0]), "spec_carrier_mass": torch.tensor([float("nan")] * 3),
        "spec_carrier_h": torch.zeros(3, dtype=torch.int64),
        "spec_pmz": torch.tensor([180., 190., 0.], dtype=torch.float64),
        "spec_valid": torch.tensor([True, True, False]), "peak_spec": torch.tensor([0, 0, 0, 1, 2]),
        "peak_mz": torch.tensor([protonated, protonated + .001, 90., 120. + PROTON, 0.], dtype=torch.float64),
    }
    reference, info = match(batch, 64, 16)
    actual = sparse_match(batch, 64, 16)
    n = int(info["edges"])
    assert n > 0
    assert int(info["edge_overflow"]) == int(info["hit_overflow"]) == 0
    assert torch.equal(actual["item_valid"], reference["item_valid"])
    for field in ("e_peak", "e_item", "e_dmz", "e_mz"):
        assert torch.equal(actual[field], reference[field][:n])
