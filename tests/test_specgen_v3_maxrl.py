"""Unit tests for SpecGen v3 Centered MaxRL + SpecUni-Verifier RIPO (Zero DPO)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.molstore import GROUPS, process_smiles
from casmi.writer.dpo import assert_zero_exposure
from casmi.writer.maxrl import (
    InMemoryPackedStore,
    centered_maxrl_advantage,
    dense_physics_advantage,
    ripo_kl_loss,
    ripo_ratio_bounds,
    supervised_ce_replay_loss,
)


def test_centered_maxrl_advantage_exact_properties() -> None:
    # B=5 queries, G=16 draws: K = 0 (all-miss), K = 1, K = 4, K = 8, K = 16 (all-hit)
    G = 16
    hits = torch.zeros((5, G), dtype=torch.float32)
    hits[1, 0] = 1.0
    hits[2, :4] = 1.0
    hits[3, :8] = 1.0
    hits[4, :] = 1.0

    adv = centered_maxrl_advantage(hits)
    assert adv.shape == (5, G)
    assert torch.isfinite(adv).all()

    # Exact zero-mean per query
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(5), atol=1e-6)

    # All-miss and all-hit groups dropped to exact 0
    assert torch.allclose(adv[0], torch.zeros(G))
    assert torch.allclose(adv[4], torch.zeros(G))

    # K=1: hit gets G/1 - 1 = +15.0, misses get -1.0 (no std normalization)
    assert adv[1, 0].item() == pytest.approx(15.0, abs=1e-5)
    assert torch.allclose(adv[1, 1:], torch.full((G - 1,), -1.0), atol=1e-5)

    # K=4: hits get G/4 - 1 = +3.0, misses get -1.0
    assert torch.allclose(adv[2, :4], torch.full((4,), 3.0), atol=1e-5)
    assert torch.allclose(adv[2, 4:], torch.full((G - 4,), -1.0), atol=1e-5)

    # K=8: hits get +1.0, misses get -1.0
    assert torch.allclose(adv[3, :8], torch.full((8,), 1.0), atol=1e-5)
    assert torch.allclose(adv[3, 8:], torch.full((8,), -1.0), atol=1e-5)


def test_dense_physics_advantage_ordering_invalid_and_dup_penalties() -> None:
    r_phys = torch.tensor(
        [
            [10.0, 10.0, 2.0, -5.0, float("nan"), float("nan")],  # mixed valid + dup + invalid
            [float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],  # all invalid
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor(
        [
            [True, True, True, True, False, False],
            [False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    dup_wrong = torch.tensor(
        [
            [False, True, False, False, False, False],
            [False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    adv = dense_physics_advantage(r_phys, valid, dup_wrong, invalid_penalty_z=1.25, dup_wrong_penalty=0.25)
    assert torch.isfinite(adv).all()
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv[1], torch.zeros(6))

    # Higher physics score > lower physics score
    assert adv[0, 0] > adv[0, 2] > adv[0, 3]
    # Duplicate wrong penalized strictly below first occurrence of equal score
    assert adv[0, 0] - adv[0, 1] == pytest.approx(0.25, abs=1e-5)
    # Valid median/high rollouts strictly beat invalid/dead-end rollouts
    assert adv[0, 2] > adv[0, 4]


def test_ripo_bounds_and_kl_anchor_finiteness() -> None:
    p_old = torch.tensor([0.005, 0.05, 0.5, 0.95, 0.995], dtype=torch.float32)
    r_lo, r_hi = ripo_ratio_bounds(p_old, delta=0.05)
    assert torch.isfinite(r_lo).all() and torch.isfinite(r_hi).all()
    assert (r_lo <= 1.0 + 1e-6).all() and (r_hi >= 1.0 - 1e-6).all()
    # Fisher-isometric: rare tokens get wider upper ratio room than near-1.0 confident grammar tokens
    assert (r_hi[0] - 1.0) > (r_hi[-1] - 1.0) * 10.0

    torch.manual_seed(0)
    N, L, V = 8, 12, 32
    pad_id = 0
    ref_logits = torch.randn(N, L, V)
    logits = ref_logits.clone().requires_grad_(True)
    targets = torch.randint(1, V, (N, L))
    targets[:, -3:] = pad_id

    with torch.no_grad():
        lp_old = torch.log_softmax(ref_logits, dim=-1).gather(-1, targets[..., None]).squeeze(-1)
    adv = torch.tensor([3.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])

    # Pass 1 (on-policy, logits == ref_logits): KL == 0, clip_frac == 0, finite grad
    loss1, m1 = ripo_kl_loss(logits, lp_old, ref_logits, targets, adv, pad_id, delta=0.05, beta_kl=0.05)
    assert torch.isfinite(loss1)
    assert m1["kl_loss"] == pytest.approx(0.0, abs=1e-6)
    assert m1["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    assert m1["mean_ratio"] == pytest.approx(1.0, abs=1e-5)
    loss1.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum().item() > 0.0

    # Pass 2 (perturbed policy): KL strictly > 0, loss finite, clipping activates on large shifts
    logits2 = (ref_logits + 0.5 * torch.randn_like(ref_logits)).detach().requires_grad_(True)
    loss2, m2 = ripo_kl_loss(logits2, lp_old, ref_logits, targets, adv, pad_id, delta=0.05, beta_kl=0.05)
    assert torch.isfinite(loss2)
    assert m2["kl_loss"] > 0.0
    assert m2["clip_frac"] > 0.0
    loss2.backward()
    assert logits2.grad is not None and torch.isfinite(logits2.grad).all()

    # Extreme negative-advantage ratio explosion check (dual-clip keeps pg_loss strictly bounded)
    extreme_lp_old = torch.full_like(lp_old, -15.0)
    loss_ext, m_ext = ripo_kl_loss(ref_logits, extreme_lp_old, ref_logits, targets, adv, pad_id, delta=0.05, beta_kl=0.05)
    assert torch.isfinite(loss_ext)
    assert abs(m_ext["pg_loss"]) < 10.0


def test_in_memory_packed_store_from_records() -> None:
    recs = [process_smiles("CCO"), process_smiles("c1ccccc1O")]
    store = InMemoryPackedStore(recs)
    assert len(store) == 2
    assert store.part is None
    # Formulas sorted ascending by mass within each molecule
    for i in range(2):
        a, b = int(store.formula_off[i]), int(store.formula_off[i + 1])
        masses = store.formula_mass[a:b]
        assert np.all(np.diff(masses) >= -1e-12)
    # Pair codes have exact n_atoms^2 length per molecule
    n_atoms = np.diff(store.atom_off)
    assert np.array_equal(np.diff(store.code_off), n_atoms * n_atoms)
    names = [name for group, names in GROUPS.items() if group is not None for name in names]
    copies = store.column_copies(names)
    assert len(copies) == len(names)


def test_zero_exposure_guard_and_zero_dpo_compliance() -> None:
    forb = {"z_np": {"KEYA1234567890"}, "np500": {"KEYB1234567890"}, "h1": {"KEYC1234567890"}}
    res = assert_zero_exposure(["KEYD1234567890", "KEYE1234567890"], forb)
    assert all(v == 0 for v in res.values())
    with pytest.raises(ValueError, match="V4 zero-exposure violation"):
        assert_zero_exposure(["KEYD1234567890", "KEYA1234567890"], forb)

    # Static compliance check: zero DPO loss / zero pc_sids in SpecGen v3 module code
    maxrl_src = (Path(__file__).resolve().parents[1] / "src/casmi/writer/maxrl.py").read_text()
    code_only = maxrl_src.split('"""', 2)[-1]
    for banned in ("dpo_loss", "dpo_margin", "dpo_beta", "pc_sids"):
        assert banned not in code_only


def test_supervised_ce_replay_loss_ignores_pad_and_has_finite_grad() -> None:
    torch.manual_seed(42)
    B, L, V = 4, 10, 32
    pad_id = 0
    logits = torch.randn(B, L, V, requires_grad=True)
    targets = torch.randint(1, V, (B, L))
    targets[:, -3:] = pad_id

    loss = supervised_ce_replay_loss(logits, targets, pad_id)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Padding positions must receive exact zero gradient
    assert torch.allclose(logits.grad[:, -3:, :], torch.zeros(B, 3, V))
    assert logits.grad[:, :-3, :].abs().sum().item() > 0.0
