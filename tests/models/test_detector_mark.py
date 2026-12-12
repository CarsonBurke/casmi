import torch

from casmi.models.inverse import detector_mark as m


def test_fractional_assignment():
    x = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 2, 3]])
    w = m.assignments(x)
    torch.testing.assert_close(w.sum(1), torch.ones_like(x).float())
    torch.testing.assert_close(w.sum(-1), torch.full((2, 4), 2.0))
    torch.testing.assert_close(w[0], torch.full_like(w[0], 0.25))
    torch.testing.assert_close(w[1, :, 1:6], torch.tensor([[0.2], [0.4], [0.4], [0.0]]).expand(4, 5))
    assert w[1, -1, -1] == 1


def test_condition_index():
    layer = m.Condition(torch.nn.Embedding(24, 24))
    for level in range(4):
        x = layer(torch.arange(24) + level * 24)
        torch.testing.assert_close(x, layer.ordinary.weight + layer.level.weight[level])
