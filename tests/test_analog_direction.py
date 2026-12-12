import torch

from scripts.discovery import analog_direction as direction


def test_average_and_contrast_reconstruct():
    k = torch.tensor([[[0.6, 0.1, 0.0], [0.1, 0.5, 0.0]]]).unsqueeze(-1).expand(-1, -1, -1, 5)
    g = (
        torch.tensor([[[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        .unsqueeze(-1)
        .expand(-1, -1, -1, 5)
    )
    signals = torch.tensor(
        [[[1.0, 0.0, 1.0, 1.0, 0.9], [0.0, 0.2, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 0.0, 0.0]]]
    )
    active = torch.tensor([[True, True, False]])
    sym, delta, vote = direction.project(k, g, signals, active)
    s2, d2, _ = direction.project(k, g, signals[:, [1, 0, 2]], active)
    raw, full = direction.fit.feature(k, g, signals, active)
    torch.testing.assert_close(s2, sym)
    torch.testing.assert_close(d2, -delta)
    diff = (full - sym).reshape(1, 2, 5, 6)
    torch.testing.assert_close(diff[..., :5].flatten(2), delta)
    assert not diff[..., 5].any()
    torch.testing.assert_close(vote, raw[:, :, 24:25])
    _, single, only = direction.project(k, g, signals, torch.tensor([[False, True, False]]))
    assert not single.any()
    torch.testing.assert_close(only, k[:, :, 1, :1])
    assert all(not x.any() for x in direction.project(k, g, signals, torch.zeros_like(active)))
