import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts.shared_yield.train import arrange_roles, quartet_objective, shared_scores


def test_conditional_scores_use_a_common_linear_measure_and_abstain_finitely():
    signal = torch.tensor([[[[1., 0., 20.], [0., 1., -torch.inf]],
                            [[-torch.inf, 2., 30.], [3., 2., -torch.inf]]]], requires_grad=True)
    weights = torch.tensor([[[3., 1., 99.], [1., 1., 1.]]])
    observed = torch.tensor([[True, True]])
    score, valid = shared_scores(signal, weights, weights > 0., observed)
    reference = (F.log_softmax(signal[0, 0, :, :2], dim=-1) * torch.tensor([.75, .25])).sum(-1)
    torch.testing.assert_close(score[0, 0], reference)
    torch.testing.assert_close(score[0, 1], torch.zeros(2))
    assert valid.tolist() == [[True, False]]
    score.sum().backward()
    assert torch.isfinite(signal.grad).all()
    assert signal.grad[0, 0, :, 2].abs().sum() == 0
    assert signal.grad[0, 1].abs().sum() == 0


def test_double_difference_cancels_candidate_bias_and_reverses_on_swap():
    score = torch.tensor([[[-1., -1.2], [-.7, -.9]], [[-1., -2.], [-2., -1.]]])
    valid = torch.tensor([[True, True], [True, False]])
    native = torch.tensor([[-1., -2.], [-4., -5.]])
    live = torch.tensor([True, True])
    _, stats = quartet_objective(score, valid, native, live)
    biased = score + torch.tensor([[.3, -.2], [-.2, .3]])
    _, shifted = quartet_objective(biased, valid, native, live)
    _, swapped = quartet_objective(score.flip(-1), valid, native, live)
    torch.testing.assert_close(stats[4], shifted[4])
    torch.testing.assert_close(swapped[4] - stats[4], torch.tensor(.2))
    assert stats[6:9].tolist() == [4., 3., 1.]


def test_callback_reorders_atomically_packed_roles_and_checks_both_identities():
    mapped = np.array([[7, 0], [7, 3], [7, 1], [7, 2]])
    scans = np.array([1, 2, 1, 2])
    mols = np.array([41, 41, 50, 50])
    np.testing.assert_array_equal(arrange_roles(mapped, scans, mols, 1), [[0, 2, 3, 1]])
    with pytest.raises(ValueError, match="identities"):
        arrange_roles(mapped, np.array([1, 2, 2, 1]), mols, 1)
    with pytest.raises(ValueError, match="duplicated"):
        arrange_roles(mapped[[0, 0, 2, 3]], scans, mols, 1)
