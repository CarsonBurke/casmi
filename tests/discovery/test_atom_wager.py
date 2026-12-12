import torch

from scripts.discovery.atom_wager import amp, signed


def test_signed_update_is_odd_and_empty_is_zero():
    c = torch.randn(3, 8, 16, 5)
    x = amp.features(-torch.rand(3, 16) * 10)
    x[0] = 0
    mask = amp.difference(x)[..., 0] != 0
    y = signed(amp.odds(c, x), mask)
    assert not y[0].any()
    torch.testing.assert_close(y, -signed(amp.odds(c, x.roll(8, 1)), mask))
