"""Check delay, branch averaging, direction, finite support, and exact erasure."""

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_innovation, trajectory_site
from casmi.inverse import trajectory_shift as model
from scripts.discovery.trajectory_shift_probe import sensitivity


def strand(n=15):
    i = torch.arange(2 * n, dtype=torch.int32)
    ix = torch.where(i % 2 == 0, i - 2, i + 2)
    adj = torch.where((ix >= 0) & (ix < 2 * n), ix, -1)[None].contiguous()
    chemistry = torch.zeros((2 * n, 32))
    chemistry[:, 13] = 0.5
    chemistry[0, 2] = 1
    return trajectory_site.Graph(chemistry, adj, None, None)


def test_unit_impulse_and_no_return():
    g = strand()
    x = model.transport(g, 12).reshape(30, 12, 16)
    assert x[24, 11, 2] == 1 and not x[24, :11, 2].count_nonzero()
    assert x[22, 10, 2] == 1 and x[22, 11, 2] == -1
    assert not x[1::2, :, 2].count_nonzero()
    assert torch.equal(x[:, :6], model.transport(g, 6).reshape(30, 6, 16))
    assert sensitivity(g.incoming.numpy(), np.ones(30, bool)) == [1.0] * 12
    with pytest.raises(ValueError, match="transport"):
        model.transport(g, 8)


def test_branches_and_order():
    g = strand()
    a = g.incoming.repeat(2, 1)
    a[1].fill_(-1)
    a[1, 2] = 4
    g = g._replace(incoming=a)
    x = model.transport(g, 12)
    permuted = model.transport(g._replace(incoming=g.incoming.flip(0)), 12)
    assert torch.equal(x, permuted)
    assert x[2, 2] == 0.5


def test_preserve_all_discrete_fields():
    x = torch.eye(32)
    z = model.start(x)
    assert z.shape == (32, 16) and z[13, 15] == 1 and z[:, 15].sum() == 1
    torch.testing.assert_close(z[27:30, 12], torch.tensor([1 / 3, 2 / 3, 1.0]))
    assert z[7, 0] == 1 and z[30, 13] == 1 and z[31, 14] == 1


def test_intervention_and_zero_initialize():
    g = strand()
    net = model.Reader("twelve")
    ref = conditional_innovation.Reader("scalar")
    ref.load_state_dict({k: v for k, v in net.state_dict().items() if k in ref.state_dict()})
    natural = net.state(g).state
    assert torch.equal(natural, ref.graph(g))
    natural.sum().backward()
    assert net.delay.weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.delay.weight[0, 11 * 16 + 2] = 1
    actual = net.state(g).state
    erased = net.state(g, control="erase").state
    assert (actual[24, 0] - erased[24, 0]).item() == pytest.approx(1)
    assert torch.equal(net.state(g, control="near").state, erased)
    rev = net.state(g, control="reverse").state
    assert (rev[14, 0] - erased[14, 0]).item() == pytest.approx(1)
    assert (rev[24, 0] - erased[24, 0]).item() == 0
