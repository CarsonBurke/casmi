import numpy as np
import torch

from scripts.discovery.ion_decoder import decoder_loss, marginal


def test_marginal_uses_owner_mass():
    logp = marginal(np.array([0, 3, 4, 5]), np.array([0, 2, 5, 1, 4]), np.array([1.0, 3.0, 7.0, 5.0, 3.0]), 3)
    np.testing.assert_allclose(np.exp(logp), (np.array([0.25, 1, 0.75]) + 1 / 3) / 3, rtol=1e-6)


def test_sparse_matches_dense_with_padding_and_empty():
    keys = torch.randn(4, 3, requires_grad=True)
    dictionary = torch.randn(6, 3, requires_grad=True) * 0.02
    prior = torch.randn(6)
    ids = torch.tensor([[2, 4, 6], [0, 7, 9], [7, 8, 9], [2, 3, 4]])
    w = torch.tensor([[1.0, 2, 5], [0.1, 5, 2], [2, 4, 0], [1, 2, 3]])
    f = decoder_loss(keys, dictionary, prior, ids, w, torch.tensor([True, True, True, False]))
    y = torch.zeros(2, 6)
    y[0, 2] = 1 / 3
    y[0, 4] = 2 / 3
    y[1, 0] = 1.0
    expected = torch.nn.functional.cross_entropy(50 * keys[:2] @ dictionary.T + prior, y, reduction="sum")
    torch.testing.assert_close(f, expected)
    torch.testing.assert_close(
        torch.autograd.grad(f, (keys, dictionary)), torch.autograd.grad(expected, (keys, dictionary))
    )
