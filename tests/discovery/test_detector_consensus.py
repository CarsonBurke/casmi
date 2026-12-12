import numpy as np
import torch

from casmi.inverse import detector_consensus as d
from scripts.discovery import ion_bridge_match


def test_grid_compatibility_and_mass():
    c = ion_bridge_match.carriers()
    net = d.Emitter(c)
    torch.testing.assert_close(net.carriers[:, :, :2], d.base.carrier_phases(c), atol=0, rtol=0)
    torch.testing.assert_close(
        net.units.view(-1, d.CHANNELS, d.base.BINS)[:, :2], d.base.molecular_phases(), atol=0, rtol=0
    )
    mz = torch.tensor([[123.4567, 98.0, 1011.123]])
    torch.testing.assert_close(net.bins(mz)[:, :2], d.base.bins(mz))
    b = d.base.MODES
    k = 3
    shift = torch.zeros(1, b, 14)
    shift[:, :, k] = 1
    mix = torch.zeros(1, b + 1)
    mix[:, 1] = 1
    noise = torch.full((1, 2, 2048), 1 / 2048)
    paths = d.base.Paths(None, None, shift, mix, noise)
    mass = 119.000
    signal = d.phases(mass).repeat(b, 1, 1).requires_grad_()
    law = net.law(signal, torch.tensor([0]), paths)
    expected = mass + c[0, :16] @ d.chem.ELEMENT_MASSES - c[0, 16] * d.chem.ELECTRON
    indices = np.rint(expected * np.array(d.RATES)).astype(np.int64) % 2048
    np.testing.assert_equal(law[0].argmax(-1).numpy(), indices)
    torch.testing.assert_close(law.sum(-1), torch.ones(1, d.CHANNELS))
    law.log().sum().backward()
    assert torch.isfinite(signal.grad).all()
