"""Check every historical arm, branch, interaction and comparator label."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import trajectory_tied_grade as protocol
from scripts.discovery import trajectory_tied_issue as issuer
from scripts.discovery import trajectory_tied_live_grade as live


def test_historical_bridge_does_not_move_slots_or_components():
    n = 48
    family = np.arange(n) // 2
    masked = np.arange(n) % 2 == 0
    active = family < 21
    sample = dict(
        ions=np.full(n, 0.2),
        both=0.1 + 0.2 * masked,
        structure=np.full(n, 0.12),
        pooled=0.2 * masked,
    )
    sample["both/vector"] = sample["both"] + 0.4
    rr = {"retained": sample, "expanded": {k: 1 - v for k, v in sample.items()}}
    cells = live.summarize(family, masked, active, rr, {"near": masked}, draws=96)
    c = cells["retained"]
    assert c["mixed"]["both"] == pytest.approx(0.13)
    assert c["mixed"]["both/vector"] == pytest.approx(0.53)
    assert c["retained_cohorts"]["near"]["scores"]["pooled"] == pytest.approx(0.2)
    assert c["effects"]["both - pooled"]["delta"] == pytest.approx(0.1)
    assert c["effects"]["ions - structure"]["delta"] == pytest.approx(0.08)
    assert c["effects"]["interaction"]["delta"] == pytest.approx(0.02)
    assert cells["expanded"]["effects"]["interaction"]["delta"] == pytest.approx(-0.02)
    assert set(c["hits"]) == set(sample)


def test_new_factor_labels_preserve_all_older_positions():
    stats = dict.fromkeys(protocol.previous.DELTA)
    for i, k in enumerate(stats):
        stats[k] = i
    assert protocol.factors(stats) == {
        "pooled - structure": 0,
        "ions - structure": 1,
        "both - structure": 2,
        "ions - pooled": 3,
        "both - pooled": 4,
        "both - ions": 5,
        "interaction": 6,
    }
    with pytest.raises(ValueError, match="factorial"):
        protocol.factors(dict(reversed(stats.items())))


def test_joint_inputs_can_be_shared_on_an_inactive_mass_branch():
    module = issuer.tied
    raw = SimpleNamespace(
        indices=torch.tensor([[1, 2], [3, module.refit.WIDTH]], dtype=torch.int32),
        weights=torch.tensor([[0.1, 0.2], [0.3, 0.0]]),
    )
    codes = torch.ones((2, 2, module.RANK))
    both = module.extend_input(raw.indices, raw.weights, codes, "both")
    matrix = torch.ones((module.WIDTH + 1, 3))
    matrix[module.refit.WIDTH : module.refit.WIDTH + module.RANK] = 0
    matrix[-1] = 0
    ions = module.extend_input(raw.indices, raw.weights, codes, "ions")
    assert torch.equal(matrix[both[0]] * both[1][:, :, None], matrix[ions[0]] * ions[1][:, :, None])


def test_exact_depth_follows_original_tie_order_and_missing():
    from scripts.discovery.trajectory_tied_depth import stable

    row = np.array([2, 4, 2, 2, 1], np.float32)
    got = stable(np.tile(row, 6), np.arange(0, 31, 5), np.array([0, 1, 2, 3, 4, -1]))
    assert got[:5].tolist() == [1, 0, 2, 3, 4]
    assert got[5] > 128


def test_compressed_ridge_direct_margins_match_dense_unsketched_formula():
    from scripts.discovery import trajectory_tied_exact as exact

    rng = np.random.default_rng(3)
    bits = rng.integers(0, 255, (12, 3), dtype=np.uint8)
    group = np.arange(12) // 6
    fold = np.arange(12) % 3
    d = rng.normal(size=(4, 24)).astype(np.float32)
    sketch = rng.normal(size=(24, 7)).astype(np.float32)
    reference = exact.unit_bits(bits)
    for i in range(2):
        for j in range(3):
            use = (group == i) & (fold == j)
            reference[use] -= reference[use].mean(0)
    result = exact.target_margins(bits, group, fold, d, sketch, chunk=3)
    np.testing.assert_allclose(result[:, :4], reference @ d.T, atol=2e-6)
    np.testing.assert_allclose(result[:, 4:], (reference @ sketch) @ (d @ sketch).T, atol=1e-5)
