import pytest
import torch

from casmi.isoformer.library_topology import marginal_site_fractions


def test_native_words_and_global_node_are_aligned():
    membership = torch.zeros((1, 1, 2, 130))
    membership[0, 0, 0, [0, 64, 65, 66, 129]] = torch.tensor([1., .6, .3, .1, 1.])
    membership[0, 0, 1, 66] = float("nan")
    core = torch.tensor([[[[-(1 << 63), 0], [0, 1]]]], dtype=torch.int64)
    edit = torch.tensor([[[[0, 1], [-(1 << 63), 0]]]], dtype=torch.int64)
    got = marginal_site_fractions(membership, core, edit, torch.tensor([[[True, False]]]))
    torch.testing.assert_close(got.core, torch.tensor([[[[.6, 0.], [0., 0.]]]]))
    torch.testing.assert_close(got.modified, torch.tensor([[[[.3, 0.], [0., 0.]]]]))


def test_marginal_projection_backpropagates_to_live_atoms():
    membership = torch.tensor([[[[0., .6, .4]]]], requires_grad=True)
    got = marginal_site_fractions(membership, torch.tensor([[[[1, 0]]]]), torch.tensor([[[[2, 0]]]]),
                                  torch.tensor([[[True]]]))
    assert got.core.item() == pytest.approx(.6)
    got.core.sum().backward()
    torch.testing.assert_close(membership.grad, torch.tensor([[[[0., .4, -.6]]]]))


def test_empty_donor_axis_is_neutral():
    membership = torch.zeros((1, 2, 3, 1))
    words = torch.empty((1, 2, 0, 2), dtype=torch.int64)
    got = marginal_site_fractions(membership, words, words, torch.empty((1, 2, 0), dtype=torch.bool))
    assert got.core.shape == got.modified.shape == (1, 2, 3, 0)
