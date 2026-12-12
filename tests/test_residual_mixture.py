"""Precision probes must preserve the measured support and owner ties."""

import numpy as np
import pytest
import torch

from casmi.inverse import residual_density
from scripts.discovery import residual_mixture as mix


def test_known_bias_conserves_center_and_window():
    x = torch.zeros(3, 16, dtype=torch.float64)
    x[:, 0] = torch.tensor([115.0, 200.0, 300.0])
    x[:, 2] = torch.tensor([250.0, 330.0, 560.0])
    x[:, 7] = torch.tensor([1.0, 1.0, -1.0])
    d = torch.tensor([-123.0, 54.0, 606.0], dtype=torch.float64)
    e = torch.tensor([54.0, 121.0, -31676.0], dtype=torch.float64)
    f = mix.shifted(x, d, e)
    expected = residual_density.basis(d, e - d, x[:, 0], x[:, 2])
    torch.testing.assert_close(f[:, 0], expected)
    torch.testing.assert_close(f[:, 0, 2], f[:, 1, 2])
    assert not torch.equal(f[:, 0, 0], f[:, 1, 0])
    assert (f > -1).all()


@pytest.mark.slow(reason="Numba compile for signed signature extraction")
def test_competing_signature_assertions():
    def pack(rows):
        h = np.zeros((len(rows), 8), np.uint8)
        h[:, 4:] = np.asarray(rows, dtype="<i2").view(np.uint8)
        return np.arange(len(h) + 1, dtype=np.int32), h

    a = mix._signatures(
        np.array([1, -1, 2, 0]), pack([(20, 30), (50, -60), (-32768, 0)]), pack([(20, 30), (50, 60), (1, 20)])
    )
    assert a[:, 0, 0].tolist() == [2, 0, 3, 1]
    assert a[3, 0].tolist() == [1, 20, 30, 3]
    b = a[::-1]
    c = mix.accepted(a, b, np.ones((len(a), 96), bool))
    assert c["shared"].sum() == 2 and c["different_mass"].sum() == 0


def test_probe_densities_are_applied_to_the_same_measured_peak():
    n = 3
    a = np.zeros((n, 96, 4), np.int16)
    a[:, 0, :] = [1, 20, 30, 1]
    b = a.copy()
    b[:, 0, :] = [1, -404, 454, 2]
    x = np.zeros((n, 96, 16), np.float32)
    x[:, 0, :10] = [100, 150, 250, 0.1, 10, 0, 6, 1, 0, 1]
    where = x[:, :, 0] > 0
    nets = {arm: mix.trial.make(arm) for arm in mix.trial.ARMS}
    stats = mix.block(nets, x, where, a, b, where, where)
    values = mix.summarize([stats])["tims_positive_strong"]
    assert values["n"] == values["distinct"] == 3
    assert values["chemistry"]["win"] == [1.0, 1.0, 1.0]
    assert values["flat"]["mixing"] == 0 and values["chemistry"]["mixing"] == 0.5
    assert 0 < values["chemistry"]["margin"][0] < values["flat"]["margin"][0]
