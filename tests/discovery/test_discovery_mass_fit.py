import numpy as np
import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective
from scripts.discovery import mass_fit as fit


def test_balanced_anchor_reconstructs_morgan2_scale_and_control_gradient():
    model = isomer.Isomer("catalogue", width=6, hidden=8).eval()
    ids = torch.tensor([[0, 2], [2, 4], [1, 5]])
    weights = torch.ones_like(ids).float()
    bits = torch.zeros(3, fit.refit.BITS)
    bits[:, ::30] = 1.0
    live = torch.tensor([True, True, False])
    args = (
        model,
        ids,
        weights,
        bits,
        torch.tensor([0, 0, 1]),
        live,
        1 - bits,
        torch.tensor([0, 0, 0]),
        torch.zeros(3),
    )
    original = pair_objective.objective(*args)
    base = fit.objective(*args, anchor=False)
    anchor = fit.objective(*args, anchor=True)
    torch.testing.assert_close(base[:5], original, atol=0, rtol=0)
    raw = model.spectrum(ids, weights)[1]
    local = F.binary_cross_entropy_with_logits(raw[:2, :2048], bits[:2, :2048], reduction="sum")
    tail = F.binary_cross_entropy_with_logits(raw[:2, 2048:], bits[:2, 2048:], reduction="sum")
    reference = original[0] - 64 * original[1] + 64 * (local / 2048 + tail / 9216)
    torch.testing.assert_close(anchor[0], reference)
    for actual, expected in ((anchor[0], reference), (base[0], original[0])):
        grad = torch.autograd.grad(actual, model.log_odds.weight, retain_graph=True)[0]
        ref = torch.autograd.grad(expected, model.log_odds.weight, retain_graph=True)[0]
        torch.testing.assert_close(grad, ref)


def test_same_architecture_and_projection_controls():
    assert fit.PROJECTIONS == {"mass": "mass", "anchor": "original", "joint": "mass"}
    with torch.device("meta"):
        for arm in fit.ARMS:
            net = fit.make(arm)
            assert sum(p.numel() for p in net.parameters()) == 99640320
            assert net.mass.shape == (65536, 1024)
    with pytest.raises(ValueError):
        fit.make("no")


def test_refuses_changed_physical_order(monkeypatch):
    from types import SimpleNamespace

    old = SimpleNamespace(
        owners=np.array([2, 3]), owner_offsets=np.arange(3), scan=np.array([7, 5]), width=65536
    )
    new = SimpleNamespace(
        **vars(old),
        sha256=fit.mass_spectra.FIT,
        indptr=np.array([0, 1, 2]),
        indices=np.array([111, 555]),
        values=np.ones(2),
    )
    monkeypatch.setattr(fit.mass_spectra, "load_fit", lambda: new)
    ids, values = fit.upload(old, torch.device("cpu"))
    assert ids.tolist() == [[111], [555]] and values.shape == (2, 1)
    new.scan = new.scan[::-1]
    with pytest.raises(ValueError, match="training observations"):
        fit.upload(old, torch.device("cpu"))
