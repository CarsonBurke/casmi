from types import SimpleNamespace

import numpy as np
import torch

from scripts.specworld.diagnose_seed_timestep import _flags, _static_fields


def test_static_field_reuses_seed_at_both_timesteps_and_preserves_neutral_ties():
    condition = SimpleNamespace(
        valid=torch.ones((1, 2), dtype=torch.bool),
        bonds=torch.tensor([[[0, 4], [4, 0]]]),
        charges=torch.tensor([[5, 2]]),
    )

    def field(bonds, charges, time, context):
        assert bonds is condition.bonds and charges is condition.charges and context is condition
        assert abs(time.item() - invoked) < 1e-6
        return torch.zeros((1, 2, 5)), torch.nn.functional.one_hot(
            torch.tensor([[[0, 1], [1, 0]]]), 4,
        )

    for invoked in (0., 2 / 3):
        charges, bonds = _static_fields(field, condition, invoked)
        assert charges.tolist() == [[2, 2]]
        assert bonds.tolist() == [[[0, 1], [1, 0]]]


def test_label_errors_separate_observed_and_masked_pairs():
    stats = _flags(
        np.array([2, 1]), np.array([2, 0, 1, 2]), np.array([2, 2]), np.array([0, 1, 2, 2]),
        np.array([True, True, False, True]), np.array([0, 0, 0, 2]),
    )
    assert not stats["label_exact"]
    assert stats["observed_correct_errors"] == stats["observed_altered_errors"] == stats["masked_errors"] == 1
    assert stats["added_bonds"] == stats["dropped_bonds"] == stats["wrong_orders"] == stats["charge_errors"] == 1
