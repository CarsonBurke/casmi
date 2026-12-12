import torch

from casmi.models.inverse.atom_fields import lookup


def test_offset_and_collisions():
    atoms = torch.zeros(1, 3, 9, dtype=torch.int32)
    atoms[0, 2, 0] = 14
    w = torch.arange(288 * 16, dtype=torch.float32).view(288, 16).requires_grad_()
    x = lookup(atoms, w)
    assert x.shape == (1, 3, 144)
    assert x[0, 0, 16].item() == 512 and x[0, 2, 0].item() == 224
    x.sum().backward()
    assert w.grad[0, 0] == 2 and w.grad[14, 0] == 1 and w.grad[32, 0] == 3
