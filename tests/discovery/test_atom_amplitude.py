from types import SimpleNamespace

import torch

from scripts.discovery.atom_amplitude import Reader, base, features, fixed, odds, sample


def test_addressing_keeps_pairs_distinct_except_singletons():
    x = SimpleNamespace(owner_offsets=torch.tensor([0, 2, 3]), peak_off=torch.tensor([0, 1, 7, 31]))
    draw = fixed("cpu")
    for v in draw.unbind(1):
        loc = sample(x, torch.tensor([0, 1]), v)
        peak, scan = loc.unbind(-1)
        assert (peak >= x.peak_off[scan]).all() and (peak < x.peak_off[scan + 1]).all()
        assert (scan[0] < 2).all() and (scan[1] == 2).all()
        assert torch.equal(scan[:, :64], scan[:, 64:])
        assert torch.equal(peak[:, :64] == peak[:, 64:], scan[:, :64] == 0)


def test_permutation_cancels_candidate_and_intensity_intercepts():
    c = torch.randn(3, 4, 8, 5)
    x = features(torch.randn(3, 8) - 4)
    ll = odds(c, x)
    torch.testing.assert_close(odds(c, x.roll(4, 1)), -ll)
    torch.testing.assert_close(odds(c + torch.randn(3, 4, 1, 5), x), ll)
    torch.testing.assert_close(odds(c, torch.ones_like(x)), torch.zeros_like(ll))


def test_encoder_does_not_observe_abundance():
    m = Reader().eval()
    mz = torch.rand(1, 8) * 250
    p = base.quadrature.Peaks(mz, 300 - mz, torch.zeros_like(mz, dtype=torch.long), torch.randn(1, 8, 16))
    x = m.measurements(p)
    p.context[..., :2] += 2
    y = m.measurements(p)
    assert torch.equal(x.probe, y.probe) and torch.equal(x.query, y.query)
    assert not torch.equal(x.influence, y.influence)
