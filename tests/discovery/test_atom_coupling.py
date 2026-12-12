import torch

from scripts.discovery.atom_coupling import difference, shift


def test_rotations():
    q = torch.arange(2 * 128 * 4).view(2, 128, 4)
    out = shift(q, torch.tensor([47, 81]))
    assert torch.equal(out[0], q[0].roll(47, 0))
    assert torch.equal(out[1], q[1].roll(-47, 0))


def test_offset_cancels():
    price = torch.randn(3, 15)
    shared = torch.randn_like(price, requires_grad=True)
    real, null = torch.randn(2, 3, 15)
    torch.testing.assert_close(difference(real, real, price), price)
    update = difference(real + shared, null + shared, price)
    torch.testing.assert_close(update, difference(real, null, price))
    update.sum().backward()
    assert not shared.grad.any()
