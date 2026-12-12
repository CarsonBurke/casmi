from types import SimpleNamespace

import numpy as np
import torch
from test_discovery_cleavage_audit import fixture

from casmi.inverse import cleavage, ion_hazard
from scripts.discovery import products_opportunity as study


def test_readout():
    inputs, peaks = fixture()
    peaks[..., 2] = 100.0
    env = torch.randn_like(inputs[1])
    net = ion_hazard.Reader("environment").eval()
    old = cleavage.Reader(True).eval()
    with torch.no_grad():
        net.chemical.weight.normal_(0, 0.13)
        net.exposure.rule[-1].weight.normal_(0, 0.25)
        q = study.readout(net, old, inputs, peaks, env, torch.tensor([[2, 1, 1]]), torch.tensor([3]))
        d = dict(zip(study.COLUMNS, q, strict=True))
        torch.testing.assert_close(d["native"], net(inputs, peaks, env))
        torch.testing.assert_close(d["native"], d["positive_only"] + d["absence_only"])
        assert torch.isfinite(q).all()
        assert d["covered"].tolist() == [[2, 2, 0]]
        assert d["rare"].tolist() == [[1, 1, 0]]
        assert d["repeated"].tolist() == [[1, 2, 0]]
        assert not d["mix"][0, 2] and not d["common_mix"][0, 2]


def test_integrate():
    n = torch.tensor([[0.0, 0.5]])
    m = torch.tensor([[[0.0, 0.0], [0.5, 0.25]]])
    w = torch.ones(1, 2)
    y = study.integrated(m, n, w, torch.tensor([4.0]))
    prob = sum(
        p / 16 * (1 + x * 0.25) / (1 + x * 0.5) for p, x in zip(study.PRIOR, study.SCALES, strict=True)
    )
    assert np.isclose(y["mix"][0, 1], np.log(prob) * 0.5)
    y = study.integrated(m[:, :, :1], n, w[:, :1], torch.tensor([4.0]))
    for z in y.values():
        torch.testing.assert_close(z, torch.zeros_like(n), atol=1e-6, rtol=0.0)


def test_peers():
    valid = torch.tensor([[True, True, True, False]])
    hit = torch.tensor([[[True, True], [True, False], [False, False], [False, False]]])
    z = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    a = torch.tensor([[2.0, 1.0, 0.0, 0.0]])
    linear, sat = study.peer(z, a, hit, valid)
    assert linear[0, 0] == -4.5 and linear[0, 1] == 0 and not linear[0, 3]
    assert np.isclose(sat[0, 0], -3 * (np.exp(-0.5) - np.exp(-2.0)))
    z[0, 0] = 100
    assert study.peer(z, a, hit, valid)[1][0, 0] == sat[0, 0]


def test_incidence():
    v = SimpleNamespace(
        position=np.array([[1, 2, -1], [0, -1, -1]]),
        source=SimpleNamespace(index=np.array([[1, 2, 3]])),
        values=np.zeros((2, 3, 8)),
        hit_off=np.array([0, 2, 3, 3, 4, 4, 4]),
        hits=np.array([[1], [1], [0], [2]]),
    )
    assert study.incidence(v).tolist() == [[[False, False, True], [False, True, False], [True, False, False]]]
