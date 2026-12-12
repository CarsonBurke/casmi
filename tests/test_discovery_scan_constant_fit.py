import numpy as np
import pytest
import torch

from scripts.discovery import scan_constant_fit as fit


def inputs():
    nets = {k: fit.source.make(k).eval() for k in fit.CHECKPOINTS}
    sizes = np.array([1, 2, 3, 3, 3, 5])
    observations = np.zeros((6, 5, 16), np.float32)
    context = torch.zeros(6, 5, 48)
    for i, (count, scans) in enumerate(zip(sizes, [1, 2, 3, 4, 8, 9], strict=True)):
        row = observations[i, :count]
        row[:, 2] = 250
        row[:, 5] = np.arange(count) % scans
        row[:, 6] = np.arange(count)
        row[:, 9] = scans
        context[i, :count, 0] = i + 1
    return nets, observations, context.bfloat16().view(torch.uint16).numpy()


def test_equal_owner_means_carrier_independent_and_shared_padding():
    nets, peaks, ctx = inputs()
    original = peaks.copy()
    stats = fit.estimate(nets, peaks, ctx, block=2)
    assert np.array_equal(peaks, original)
    assert stats["vectors"]["inputs"][0] == 3.5
    assert [g["owners"] for g in stats["groups"].values()] == [6, 1, 2, 2, 1]
    assert stats["groups"]["all"]["anchor_pooled_owner_ess"] < 6
    assert stats["groups"]["all"]["moments"]["quality"]["scale"] == 1.0
    assert stats["pairs"]["valid"] <= stats["pairs"]["computed"] < stats["pairs"]["padded"]
    peaks[..., 6] = 0
    assert stats == fit.estimate(nets, peaks, ctx, block=2)


def test_empty_or_inconsistent_anchor_set_rejected():
    nets, peaks, ctx = inputs()
    ctx[2, 1, 0] = 0
    with pytest.raises(ValueError, match="acquisition"):
        fit.estimate(nets, peaks, ctx)
    peaks[2, 0, 2] = 0
    with pytest.raises(ValueError, match="length"):
        fit.estimate(nets, peaks, ctx)
