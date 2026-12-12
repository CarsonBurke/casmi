import torch

from scripts.discovery.analog_geometry_fit import JITTER, feature


def test_conditioning_reversal_and_permutation():
    k = torch.tensor([[[1.0, 0.3, 0.0], [0.3, 1.0, 0.0]]]).unsqueeze(-1).expand(-1, -1, -1, 5)
    gram = torch.cat([k, torch.zeros_like(k[:, :1])], 1)
    signals = torch.tensor([[[1.0, 0, 1, 1, 0.9], [0.5, 0, 0, 1, 0.2], [0, 0, 0, 0, 0]]])
    active = torch.tensor([[True, True, False]])
    votes, conditional = feature(k, gram, signals, active)
    y = torch.tensor([0.9, 0.1])
    h = k[0, :, :2, 0]
    reg = h + torch.eye(2) * JITTER
    torch.testing.assert_close(votes[0, :, 24], h @ y)
    torch.testing.assert_close(conditional[0, :, 24], h @ torch.linalg.solve(reg, y))
    torch.testing.assert_close(conditional[0, :, 29], (h @ torch.linalg.solve(reg, h)).diagonal())
    flip = [1, 0, 2]
    again = feature(k[:, :, flip], gram[:, flip][:, :, flip], signals[:, flip], active)
    torch.testing.assert_close(again, (votes, conditional))
    reversed_scores = feature(k, gram, signals, active, reverse=True)[1]
    torch.testing.assert_close(reversed_scores[0, :, 24], h @ torch.linalg.solve(reg, y.flip(0)))
    torch.testing.assert_close(reversed_scores[:, :, 5::6], conditional[:, :, 5::6])


def test_empty_donors_have_no_votes():
    k = torch.zeros(2, 3, 8, 5)
    gram = torch.zeros(2, 8, 8, 5)
    signals = torch.zeros(2, 8, 5)
    active = torch.zeros(2, 8, dtype=torch.bool)
    assert all(not x.any() for x in feature(k, gram, signals, active, reverse=True))
