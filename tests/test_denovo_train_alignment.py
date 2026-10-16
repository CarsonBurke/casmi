"""Numerical loss regression retained from the archived draft trainer tests.

The prospective sampler/selection recipe is tested in test_alignment_training_contract.
No neural model is instantiated here.
"""
import torch

from casmi.denovo.alignment import alignment_loss


def test_metric_duplicates_are_positive_and_do_not_add_candidate_mass():
    predicted = torch.eye(2)
    target = predicted.clone()
    keys = torch.tensor([0, 1])
    base = alignment_loss(predicted, target, keys)[0]
    duplicate = alignment_loss(predicted[[0, 0, 1]], target[[0, 0, 1]], keys[[0, 0, 1]])[0]
    torch.testing.assert_close(base, duplicate[[0, 2]])
    only_one_key = alignment_loss(predicted, target, torch.tensor([0, 0]))[2]
    torch.testing.assert_close(only_one_key, torch.zeros(2))
