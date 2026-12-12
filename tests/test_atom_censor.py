import torch

from scripts.discovery.atom_censor import censor


def test_owner_mask_preserves_boundary_context_and_input():
    q = torch.ones(2, 3, 5)
    q[..., 4] = torch.tensor([0.001, 0.01, 0.1])
    x = censor(q, torch.tensor([[0.0], [0.01]]))
    assert x.is_contiguous()
    assert x[..., 3].tolist() == [[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
    assert torch.all(q[..., 3] == 1.0) and torch.all(x[..., :3] == 1.0)
