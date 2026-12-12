"""Independent energy/likelihood oracle and immutable released role contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import conditional_residual as model
from scripts.discovery import cleavage_base as base
from scripts.discovery import cleavage_base_issue as issue


def tiny():
    rng = torch.Generator().manual_seed(7)
    x = torch.rand((9, 4, 5), generator=rng)
    x[:, :, 4] = 3.5
    live = torch.arange(4)[None, :] < torch.tensor([1, 2, 4, 3, 1, 3, 2, 4, 4])[:, None]
    target = torch.tensor([0, 1, 3, 4, 4, 2, 0, 4, 1])
    ions = torch.rand((9, 3, 10), generator=rng)
    coeff = torch.rand(5, generator=rng)
    outside = torch.rand(11, generator=rng)
    params = dict(coeff=coeff, outside=outside)
    z, miss = model.posterior(x, live, ions, **params)
    hit = target < 4

    def cost(features, valid, y, w):
        d = (features - features[:, :1]).masked_fill(~valid[..., None], 0)
        scales = d.flatten(0, 1).square().mean(0).sqrt()
        scales[scales == 0] = 1
        return [float(model.objective(d / scales, valid, y, w * scales)) / len(y)]

    cols = model.null_features(z, live, x[..., 0], ions)
    null = torch.stack([torch.zeros_like(cols), cols], 1)
    training = dict(
        order=cost(x[hit], live[hit], target[hit], coeff),
        null=cost(null, torch.ones_like(null[:, :, 0], dtype=torch.bool), (~hit).long(), outside),
    )
    return x, live, ions, target, params, z, miss, training


def test_absolute_logits_masking_penalties_and_miss_factorization():
    x, live, ions, y, weights, z, miss, loss = tiny()
    result = issue.verify(x, live, ions, y, weights, z, miss, loss, block=4)
    absolute = torch.cat((z, miss[:, None]), 1)
    oracle = torch.nn.functional.cross_entropy(absolute.double(), y)
    assert result["posterior_nll"] == pytest.approx(oracle.item(), abs=1e-10)
    assert result["hits"] == 6 and result["factor_error"] < 1e-10


def test_detects_a_common_offset_even_when_softmax_unchanged():
    x, live, ions, y, weights, z, miss, loss = tiny()
    with pytest.raises(ValueError, match="raw posterior"):
        issue.verify(x, live, ions, y, weights, z + 1, miss + 1, loss)
    with pytest.raises(ValueError, match="likelihood"):
        issue.verify(x, live, ions, y, weights, z, miss, dict(loss, null=[0.0]))


@pytest.mark.parametrize("role", ["receiver", "historical"])
def test_locked_views_share_original_storage_and_do_not_expose_answers(role, monkeypatch):
    logits = np.arange(36, dtype=np.float32).reshape(6, 2, 3)
    null = logits[:, :, 0]
    logits.flags.writeable = null.flags.writeable = False

    def fake(release, fit, requested):
        assert release == base.pin(role) and fit == base.FIT and role == requested
        return SimpleNamespace(
            sha256=release, menu="menu", logits=logits, miss=null, arms=base.transfer_issue.ARMS
        )

    monkeypatch.setattr(base.transfer_issue, "load", fake)
    x = base.load(role)
    assert not hasattr(x, "target") and x.menu == "menu"
    for name in base.ARMS:
        index = base.transfer_issue.ARMS.index(name)
        assert np.shares_memory(getattr(x, name), logits[index])
        assert np.shares_memory(getattr(x, name + "_miss"), null[index])
        assert not getattr(x, name).flags.writeable


def test_support_validation_rejects_finite_padding_and_bad_roles():
    live = np.array([[True, False], [True, True]])
    logits = np.where(live[None], 0.0, -np.inf).astype(np.float32).repeat(2, axis=0)
    outside = np.zeros((2, 2), dtype=np.float32)
    base.validate(logits, outside, live)
    logits[1, 0, 1] = 0
    with pytest.raises(ValueError, match="support"):
        base.validate(logits, outside, live)
    with pytest.raises(ValueError, match="role"):
        base.load("test")
