"""Check the physical distribution readout using the production Triton kernels."""

import math
import os

import pytest
import torch

from casmi.e2s.gpumatch import columns, item_mz
from casmi.forward.data import ITEMS
from scripts.forward_v3.distribution import MAX_PEAKS, _assign, _deposit, _features, _predicted_moment

pytestmark = pytest.mark.skipif(not os.environ.get("TRITON_INTERPRET"), reason="requires Triton's host interpreter")


def test_projection_conserves_ion_mass_and_coalesces_measured_centroids():
    def ints(*values):
        return torch.tensor(values, dtype=torch.int32)

    # Three repeated measurements at the first centroid compete with the
    # neighboring fourth peak for item zero. Calibration favors the first
    # centroid; input peak order breaks the three-way exact tie.
    ep = ints(0, 1, 2, 3, 3, 5)
    ei = ints(0, 0, 0, 0, 1, 2 * ITEMS)
    dm = torch.tensor([.0005, .0005, .0005, -.0005, 0., 0.])
    emz = torch.tensor([100., 100., 100., 100.001, 100.001, 0.])
    count = torch.tensor([5, 0, 0])
    ps = ints(0, 0, 0, 0, 1, 2)
    domain, mode = ints(0, 0, 0), ints(1, 1, 0)
    offset = torch.tensor([[0., 5.]])
    owner = torch.full((3 * ITEMS,), torch.iinfo(torch.int64).max, dtype=torch.int64)
    _assign[(1,)](ep, ei, dm, emz, count, ps, domain, mode, offset, owner, len(ep), 256)
    assert (owner[0] & 0xffffffff).item() == 0

    logits = torch.full((3, ITEMS), -torch.inf)
    logits[0, :3] = torch.tensor([.2, .3, .5]).log()
    logits[1, 3:5] = torch.tensor([.8, .2]).log()
    ptr = ints(0, 1, 2, 3, 5, 5, 6)
    z = torch.zeros(3)
    valid = torch.tensor([True, True, False])
    projected = torch.zeros(len(ps))
    _deposit[(len(ps),)](ei, owner, logits, ptr, ps, valid, z, projected, 32)
    torch.testing.assert_close(projected, torch.tensor([.2, 0., 0., .3, 0., 0.]))

    row_mass = torch.tensor([100., 101., 0.], dtype=torch.float64)
    charge = torch.tensor([1, 1, 0])
    carrier = torch.tensor([20., 20., 0.], dtype=torch.float64)
    precursor = torch.tensor([150., 150., 0.], dtype=torch.float64)
    moment = torch.zeros(3)
    absence = torch.zeros(3)
    _predicted_moment[(3,)](
        logits, torch.tensor([7, 24, 0]), ints(0, 1, 2, 3), z, row_mass,
        charge, carrier, precursor, valid, owner, moment, absence, 16,
    )
    mz = item_mz(row_mass[:, None], charge[:, None], carrier[:, None], *columns("cpu"))
    expected_mass = (logits.exp() * mz).sum(dim=1)[:2] / precursor[:2]
    torch.testing.assert_close(moment[:2].double(), expected_mass, atol=1e-6, rtol=0)
    torch.testing.assert_close(absence, torch.tensor([-.5, -.8, 0.]))

    features = torch.zeros((3, 11))
    weight = torch.tensor([.3, .4, .5, .5, 1., 0.])
    gate = torch.tensor([1., 0., -1., .5, 0., 0.])
    observed_mz = torch.tensor([100., 100., 100., 100.001, 101., 0.], dtype=torch.float64)
    _features[(3,)](
        projected, weight, gate, observed_mz, precursor, ints(0, 4, 5, 6), moment, absence,
        valid, features, MAX_PEAKS, 8, features.shape[1],
    )

    q = torch.tensor([2. / 3., 1. / 3., 0.])
    p = torch.tensor([.2, .3, .5])
    mix = (q + p) / 2.
    js = (torch.special.xlogy(q, q / mix) + torch.special.xlogy(p, p / mix)).sum() / 2.
    signal = weight[:4].square() * (-gate[:4]).sigmoid()
    gated = torch.stack((signal[:3].sum(), signal[3], signal.new_zeros(()))) / signal.sum()
    bc = (p * q).sqrt().sum()
    mean = (q[:2].double() @ observed_mz[[0, 3]]) / precursor[0]
    expected = torch.stack((
        p[:2].sum(), torch.dot(p, q) / (p.norm() * q.norm()), bc / math.sqrt(.5),
        bc, js, torch.zeros(()), torch.ones(()), (p * gated).sqrt().sum(),
        mean.float(), expected_mass[0].float(), absence[0],
    ))
    torch.testing.assert_close(features[0], expected)
    torch.testing.assert_close(features[1, :8], torch.tensor([0., 0., 0., 0., math.log(2.), 0., 0., 0.]))
    torch.testing.assert_close(features[2], torch.zeros_like(features[2]))
