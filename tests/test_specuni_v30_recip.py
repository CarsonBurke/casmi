"""Unit tests for SpecUni v30 (Hybrid-DAG Forward-v6b init, reciprocal isomer loss, perm-bag safety, C1v4 gate, H2 embargo)."""

from __future__ import annotations

import math

import pytest
import torch

from casmi.isoformer.library import LibraryEvidence
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, make_perm_bags
from casmi.specuni.losses import reciprocal_isomer_loss
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _apply_c1_gate_exact_eligible


def test_reciprocal_isomer_loss_invariance_and_convexity() -> None:
    """Verify reciprocal_isomer_loss cancels static priors in double-diff and strictly penalizes bias b(A) != b(B)."""
    B, C = 4, 6
    cand_valid = torch.ones((B, C), dtype=torch.bool)
    bag_has_truth = torch.ones((B,), dtype=torch.bool)
    active = torch.ones((B,), dtype=torch.bool)
    # Pair 0: bags (0, 1) share candidates; truth_A=0, partner_A=1; truth_B=2, partner_B=3
    # Pair 1: bags (2, 3) are singletons (no mate)
    truth_idx = torch.tensor([0, 2, 0, 1], dtype=torch.long)
    partner_idx = torch.tensor([1, 3, -1, -1], dtype=torch.long)
    mate_bag = torch.tensor([1, 0, -1, -1], dtype=torch.long)

    # Pure physical score with symmetric margin m = 1.5
    s_clean = torch.zeros((B, C), dtype=torch.float32)
    s_clean[0, 0] = 1.5
    s_clean[0, 1] = 0.0
    s_clean[1, 2] = 1.5
    s_clean[1, 3] = 0.0
    l_clean = reciprocal_isomer_loss(s_clean, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)

    # Adding a scan-only offset c(S) leaves loss 100% invariant
    s_shift = s_clean + torch.tensor([[3.7], [-2.1], [0.5], [1.2]])
    l_shift = reciprocal_isomer_loss(s_shift, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    assert abs(float(l_clean) - float(l_shift)) < 1e-6

    # Adding a static molecule bias b(A) = +2.0, b(B) = 0.0 shifts d_A -> 1.5+2.0, d_B -> 1.5-2.0
    # Strictly convex l_dir MUST strictly increase loss over b=0!
    s_biased = s_clean.clone()
    s_biased[0, 0] += 2.0  # A in bag 0
    s_biased[1, 3] += 2.0  # A (partner) in bag 1
    l_biased = reciprocal_isomer_loss(s_biased, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    assert float(l_biased) > float(l_clean) + 0.15

    # Gradient flows to both bags cleanly and is finite
    s_req = s_biased.clone().requires_grad_(True)
    loss_g = reciprocal_isomer_loss(s_req, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    loss_g.backward()
    assert s_req.grad is not None and torch.isfinite(s_req.grad).all()
    assert s_req.grad[0, 0].item() < 0.0 and s_req.grad[0, 1].item() > 0.0
    assert s_req.grad[1, 2].item() < 0.0 and s_req.grad[1, 3].item() > 0.0
    assert float(s_req.grad[2:].abs().max()) == 0.0

    # No pairs -> exact zero loss without crashing
    l_none = reciprocal_isomer_loss(
        s_clean, truth_idx, torch.full((B,), -1), torch.full((B,), -1), cand_valid, bag_has_truth, active
    )
    assert float(l_none) == 0.0


def test_make_perm_bags_respects_reciprocal_groups() -> None:
    """Ensure SwapGuard perm bags never pair a bag with its reciprocal mate or a bag whose truth is in rows."""
    bags = [
        {"bag_id": -1, "qid": 1, "rows": [10, 20, 30], "formula_ids": [0, 0, 0], "spectra": [101], "truth_idx": 0, "bag_has_truth": True, "recip_group": 1},
        {"bag_id": -2, "qid": 2, "rows": [20, 10, 30], "formula_ids": [0, 0, 0], "spectra": [102], "truth_idx": 0, "bag_has_truth": True, "recip_group": 1},
        {"bag_id": -3, "qid": 3, "rows": [40, 50, 60], "formula_ids": [0, 0, 0], "spectra": [201], "truth_idx": 0, "bag_has_truth": True, "recip_group": 2},
        {"bag_id": -4, "qid": 4, "rows": [50, 40, 60], "formula_ids": [0, 0, 0], "spectra": [202], "truth_idx": 0, "bag_has_truth": True, "recip_group": 2},
    ]
    perm = make_perm_bags(bags, b_p=4)
    assert len(perm) == 4
    # Bag 0 & 1 (group 1, spectra 101/102) MUST receive spectra from group 2 (201 or 202), NEVER 102/101!
    assert perm[0]["spectra"][0] in (201, 202)
    assert perm[1]["spectra"][0] in (201, 202)
    assert perm[2]["spectra"][0] in (101, 102)
    assert perm[3]["spectra"][0] in (101, 102)

    # Also test same-metric-key exclusion across absent/different-row bags (anti-URA-Head-B SwapGuard bug!)
    bags_kh = [
        {"bag_id": -1, "qid": 1, "rows": [10, 20], "formula_ids": [0, 0], "cand_khs": [111, 222], "truth_kh": 111, "spectra": [101], "truth_idx": 0, "bag_has_truth": True},
        # Bag 1 is absent (truth_idx=-1) and different row IDs, but its true owner key_hash 222 is in bag 0's roster!
        {"bag_id": -2, "qid": 2, "rows": [99, 88], "formula_ids": [0, 0], "cand_khs": [999, 888], "truth_kh": 222, "spectra": [102], "truth_idx": -1, "bag_has_truth": False},
        {"bag_id": -3, "qid": 3, "rows": [70, 71], "formula_ids": [0, 0], "cand_khs": [777, 778], "truth_kh": 777, "spectra": [103], "truth_idx": 0, "bag_has_truth": True},
    ]
    perm_kh = make_perm_bags(bags_kh, b_p=3)
    # Bag 0 MUST skip bag 1 (truth_kh=222 is in bag 0's cand_khs!) and pick bag 2 (spectrum 103)!
    assert perm_kh[0]["spectra"][0] == 103


def test_c1_gate_exact_eligible_masks_only_unconfirmed_same_key() -> None:
    """Verify _apply_c1_gate_exact_eligible gates same_key while preserving same_metric_key (anti-analog-leak)."""
    B, K, P, R = 2, 3, 4, 5
    sk = torch.ones((B, K, R), dtype=torch.bool)
    smk = torch.ones((B, K, R), dtype=torch.bool)
    c1_feat = torch.zeros((B, K, 5), dtype=torch.float32)
    # Slot (0, 0): active AND n_matched >= 2 -> KEEP
    c1_feat[0, 0, 4] = 1.0
    c1_feat[0, 0, 2] = math.log1p(2.0) / 3.0
    # Slot (0, 1): active BUT n_matched == 1 -> MASK OUT
    c1_feat[0, 1, 4] = 1.0
    c1_feat[0, 1, 2] = math.log1p(1.0) / 3.0
    # Slot (0, 2): inactive -> MASK OUT
    c1_feat[0, 2, 4] = 0.0
    c1_feat[0, 2, 2] = math.log1p(5.0) / 3.0

    ev = LibraryEvidence(
        peak=torch.zeros((B, P, R, 4)),
        peak_valid=torch.zeros((B, P, R), dtype=torch.bool),
        direct=torch.zeros((B, P, R), dtype=torch.bool),
        donor=torch.zeros((B, R, 3)),
        pair=torch.zeros((B, K, R, 6)),
        same_key=sk,
        same_metric_key=smk,
        c1_feat=c1_feat,
    )
    gated = _apply_c1_gate_exact_eligible(ev)
    assert bool(gated.same_key[0, 0].all())
    assert not bool(gated.same_key[0, 1].any())
    assert not bool(gated.same_key[0, 2].any())
    assert not bool(gated.same_key[1].any())
    # same_metric_key MUST remain untouched so unconfirmed self-keys stay excluded from analog pooling
    assert torch.equal(gated.same_metric_key, smk)


def test_forward_v6b_warm_start_hybrid_dag_and_latent_ce() -> None:
    """Verify SpecUniConfig.from_v5_run_dir + load_forward_v5_warm_start loads Forward-v6b Hybrid-DAG + LatentCE cleanly."""
    v6b_dir = ROOT / "runs/forward/v6b_9p6m_libopen2_zeroce"
    v6b_ckpt = v6b_dir / "ema_best.pt"
    if not v6b_ckpt.is_file():
        pytest.skip("Forward-v6b checkpoint not present")
    cfg = SpecUniConfig.from_v5_run_dir(
        v6b_dir,
        use_latent_ce=True,
        clean_head1_math=True,
        denoise_mode="ABC",
    )
    assert cfg.d_pair == 256
    assert cfg.frag_heads == 8
    assert cfg.frag_cascade_dag == "hybrid"
    assert cfg.to_physics_v5_config().frag_cascade_dag == "hybrid"

    model = SpecUni(cfg)
    assert model.latent_ce_est is not None
    # Before load, delta heads are zero-initialized; after load from v6b, they MUST be non-zero trained weights!
    assert float(model.latent_ce_est.delta_ce_head.weight.detach().abs().max()) == 0.0
    model.load_forward_v5_warm_start(v6b_ckpt)
    assert float(model.latent_ce_est.delta_ce_head.weight.detach().abs().max()) > 1e-4


def test_h2_embargo_keys_sha_verified() -> None:
    """Verify blind opaque H2 embargo mask loads and passes cryptographic SHA-256 verification."""
    mask_path = ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy"
    if not mask_path.is_file():
        pytest.skip("H2 embargo mask not present")
    from casmi.specuni.expanded_data import load_h2_embargo_keys

    drop_keys, rec = load_h2_embargo_keys(ROOT)
    assert rec["h2_embargo_mask_sha256"].startswith("43df5992b41e92b8")
    assert rec["n_h2_drop_rows"] == 72052
    assert len(drop_keys) == 72052
