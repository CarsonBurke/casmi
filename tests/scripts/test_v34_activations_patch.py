import numpy as np
import pytest
import torch

from casmi.v34.response import ResponseReader
from scripts.v34 import activations as probes
from scripts.v34 import activations_patch as study


@pytest.fixture
def inputs():
    torch.manual_seed(65)
    reader = ResponseReader(5, width=16).eval()
    mask = torch.arange(7) < torch.tensor([0, 5, 7, 2])[:, None]
    x, q = torch.randn(4, 7, 2, 5), torch.randn(4, 7, 8)
    altered = probes.ablate(reader, [0, 2, 4])
    return reader, altered, x, q, mask


def test_identity_reversal_and_isolated_observations(inputs):
    full, donor, x, q, valid = inputs

    def run(z, obs, mask):
        return study.factorial(full, {"change": donor}, (z, obs, mask), check=True)["change"]

    table = run(x, q, valid)
    torch.testing.assert_close(table[0], full(x, q, valid).margin)
    torch.testing.assert_close(table[-1], donor(x, q, valid).margin)
    torch.testing.assert_close(table, -run(x.flip(2), q, valid))
    order = [3, 1]
    torch.testing.assert_close(table[:, order], run(x[order], q[order], valid[order]))
    assert (table[:, 0] == 0).all()
    assert all(not m._forward_hooks for model in (full, donor) for m in model.modules())


def test_qk_and_v_are_both_clamped_at_both_layers(inputs):
    full, donor, x, q, valid = inputs
    obs = x, q, valid
    _, base = study.capture(full, obs)
    _, altered = study.capture(donor, obs)
    actual = study.patch(full, obs, base, altered)
    # Even if the network no longer computes any attention maps, the clamped
    # donor messages should be the only source of attention updates.
    with torch.no_grad():
        for layer in full.exchange:
            layer.qkv[-1].weight.zero_()
    torch.testing.assert_close(study.patch(full, obs, base, altered), actual, atol=0, rtol=0)
    assert (actual - study.patch(full, obs, altered, base)).abs().max() > 1e-6
    with pytest.raises(ValueError):
        study.patch(full, obs, base[:-1], altered)
    assert all(not m._forward_hooks for m in full.modules())


def test_shapley_splits_interactions_and_retains_negative_shares():
    # f=A - 3B + 6BC + 3ABC gives (2,1,4) by sharing interactions.
    a, b, c = (np.array([(i >> k) & 1 for i in range(8)], float) for k in range(3))
    t = a - 3 * b + 6 * b * c + 3 * a * b * c
    np.testing.assert_allclose(list(study.allocate(t).values()), [2, 1, 4])
    d = (2 * a - b)[:, None, None] * np.array([[[3.0, 1.0], [0.5, -1.5]]])
    result = study.explain(d)
    for key in ("margin", "offset", "response"):
        np.testing.assert_allclose(list(result[key]["share"].values()), [2, -1, 0])
    assert sum(result["single"].values()) == pytest.approx(0.25)


def test_gather_same_rows_and_masks_with_gaps_and_empty_scan():
    offsets = torch.tensor([0, 2, 2, 5, 7, 9, 10])
    x, q = torch.randn(10, 2, 3), torch.randn(10, 8)
    blocks = [(x, torch.zeros(3), torch.ones(3))]
    args = blocks, offsets, q
    x1, q1, mask1 = study.gather(*args, [2, 0])
    x2, q2, mask2 = study.replay.prepare(*args, 0, 3)
    order = [4, 5, 0, 1]
    torch.testing.assert_close(x1, x2[order])
    torch.testing.assert_close(q1, q2[order])
    torch.testing.assert_close(mask1, mask2[order])
