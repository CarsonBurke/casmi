from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery.live_evidence import LOCATION, AlignedEvidence, GroupedCPUAttention


def net(shift=None):
    cfg = SimpleNamespace(
        s_ret_recenter_to=shift, center_s_ret=False, cand_phys_dim=16, use_cand_phys_channel=True
    )
    return SimpleNamespace(
        cfg=cfg,
        metadata={"s_ret_recenter_to": LOCATION},
        drop_phys_cols=tuple(range(8)),
        drop_ref_peak_feat=True,
        score_bag=lambda b, *, amp_dtype: b["cand_phys_feat"],
    )


def test_recenter_exactly_once_on_valid_full_slate():
    features = np.arange(64, dtype=np.float32).reshape(4, 16)
    features[:, 8] = [-30, -29, -28, 100]
    bag = dict(cand_phys_feat=features, cand_valid=np.array([True, True, True, False]))
    original = features.copy()
    aligned = AlignedEvidence(net()).score_bag(bag)
    np.testing.assert_array_equal(features, original)
    original[:, 8] = np.array([-1, 0, 1, 0], np.float32) + np.float32(LOCATION)
    original[2:, 8] = [5, 0]
    np.testing.assert_array_equal(aligned, original)
    assert AlignedEvidence(net(LOCATION)).score_bag(bag) is features


def test_changed_reader_and_invalid_channels_fail():
    with pytest.raises(ValueError, match="calibration"):
        AlignedEvidence(net(4.2))
    wrong = net()
    wrong.cfg.center_s_ret = True
    with pytest.raises(ValueError, match="calibration"):
        AlignedEvidence(wrong)
    with pytest.raises(ValueError, match="channel"):
        AlignedEvidence(net()).score_bag(dict(cand_phys_feat=np.zeros((2, 8)), cand_valid=np.ones(2, bool)))


def test_bounded_cpu_groups_preserve_full_attention():
    f = torch.nn.functional.scaled_dot_product_attention
    g = torch.Generator().manual_seed(1)
    qkv = torch.randn(2, 11, 17, 3, 4, 16, generator=g).permute(3, 0, 1, 4, 2, 5)
    bias = torch.randn(2, 1, 4, 17, 17, generator=g)
    expected = f(*qkv, attn_mask=bias, dropout_p=0.0)
    mode = GroupedCPUAttention()
    mode.budget = 2 * 3 * 4 * 17 * 17
    with mode:
        got = f(*qkv, attn_mask=bias, dropout_p=0.0)
    assert torch.equal(expected, got)
