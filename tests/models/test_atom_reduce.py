import pytest
import torch

from casmi.models.inverse.atom_reduce import evidence


def test_atom_mean_and_empty_derivatives():
    raw = torch.tensor([1.0, 2.0, 0.0, 10000.0, 20000.0, 40000.0], requires_grad=True)
    dots = raw.reshape(1, 1, 1, 3, 2)
    weights = torch.tensor([[[3.0]]], requires_grad=True)
    valid = torch.tensor([[1, 1], [1, 0], [0, 0]], dtype=torch.bool)
    out = evidence(dots, valid, weights, scale=0.5)
    p = (raw[:2] * 0.5).softmax(0)
    expected = (raw[:2] * 0.5).exp().mean().log()
    torch.testing.assert_close(out[0, :, 0], torch.stack([3 * expected, expected * 0, expected * 0]))
    out.sum().backward()
    torch.testing.assert_close(weights.grad.flatten(), expected[None])
    torch.testing.assert_close(raw.grad[:2], p * 1.5)
    assert raw.grad[2:].tolist() == [1.5, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        evidence(dots, valid[:2], weights)
