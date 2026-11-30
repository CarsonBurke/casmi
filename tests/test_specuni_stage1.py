"""Unit tests for SpecUni-Stage1 pure-graph multi-scan bi-encoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.molgraph import graph_fields, reset_graphs
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.stage1 import (
    SpecUniStage1BiEncoder,
    SpecUniStage1Config,
    _apply_stage1_dead_scan_veto,
    compute_stage1_loss,
)


def _tiny_cfg() -> SpecUniStage1Config:
    return SpecUniStage1Config(
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=16,
        n_adducts=8,
        p_max=24,
        s_max=4,
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_embed=32,
        dropout=0.0,
    )


def _synthetic_mol_batch(n_mols: int = 6, mols_cap: int = 8, graph_rows: int = 4, row_len: int = 16):
    fields = graph_fields(graph_rows, row_len, mols_cap, tower_tokens=2)
    out = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in fields.items()}
    reset_graphs(out, dummy=mols_cap - 1)
    # Place 2-atom linear molecules in rows
    for i in range(n_mols):
        r = i // 2
        off = (i % 2) * 4
        base = r * row_len + off
        out["g_kind"][base] = 1
        out["g_mol"][base] = i
        out["g_mol_tok"][i] = base
        for a in range(2):
            pos = base + 1 + a
            out["g_kind"][pos] = 2
            out["g_mol"][pos] = i
            out["g_feat"][pos, 0] = (i + a) % 4
        b_slot = i % 2
        out["g_bond_pos"][r, b_slot, 0] = off + 1
        out["g_bond_pos"][r, b_slot, 1] = off + 2
        out["g_bond"][r, b_slot] = 1
    return {k: torch.from_numpy(v) for k, v in out.items()}


def _synthetic_spec_batch(B: int = 4, P: int = 24, S: int = 4, *, zero_ce: bool = True):
    rng = np.random.default_rng(42)
    mz = np.zeros((B, P), dtype=np.float64)
    pmz = np.full((B, P), 350.2, dtype=np.float32)
    w = np.zeros((B, P), dtype=np.float32)
    valid = np.zeros((B, P), dtype=np.bool_)
    scan_idx = np.zeros((B, P), dtype=np.int64)
    adduct = np.zeros((B, P), dtype=np.int64)
    polarity = np.ones((B, P), dtype=np.int64)
    ce = np.full((B, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
    s_valid = np.zeros((B, S), dtype=np.bool_)
    s_add = np.zeros((B, S), dtype=np.int64)
    s_pol = np.ones((B, S), dtype=np.int64)
    s_ce = np.full((B, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
    s_energy = np.zeros((B, S, 4), dtype=np.float32)

    for b in range(B):
        for s in range(2):
            s_valid[b, s] = True
            sl = slice(s * 6, s * 6 + 6)
            mz[b, sl] = np.sort(rng.uniform(50.0, 340.0, size=6))
            raw_w = rng.uniform(0.05, 1.0, size=6).astype(np.float32)
            w[b, sl] = raw_w / raw_w.sum()
            valid[b, sl] = True
            scan_idx[b, sl] = s
            if not zero_ce:
                ce[b, sl, 0] = 20.0 + 15.0 * s
                s_ce[b, s, 0] = 20.0 + 15.0 * s
    return {
        "mz": torch.from_numpy(mz),
        "pmz": torch.from_numpy(pmz),
        "w": torch.from_numpy(w),
        "valid": torch.from_numpy(valid),
        "scan_idx": torch.from_numpy(scan_idx),
        "adduct": torch.from_numpy(adduct),
        "polarity": torch.from_numpy(polarity),
        "ce": torch.from_numpy(ce),
        "s_valid": torch.from_numpy(s_valid),
        "s_add": torch.from_numpy(s_add),
        "s_pol": torch.from_numpy(s_pol),
        "s_ce": torch.from_numpy(s_ce),
        "s_energy": torch.from_numpy(s_energy),
    }


def test_stage1_forward_and_backward_zero_ce():
    cfg = _tiny_cfg()
    model = SpecUniStage1BiEncoder(cfg)
    sb = _synthetic_spec_batch(B=4, P=cfg.p_max, S=cfg.s_max, zero_ce=True)
    mb = _synthetic_mol_batch(n_mols=6, mols_cap=8, graph_rows=4, row_len=16)

    z_q = model.encode_spec(**sb)
    z_m = model.encode_mol(
        mb["g_feat"], mb["g_kind"], mb["g_mol"], mb["g_bond_pos"], mb["g_bond"], mb["g_mol_tok"], n_mols=6
    )
    assert z_q.shape == (4, cfg.d_embed)
    assert z_m.shape == (6, cfg.d_embed)
    assert torch.allclose(z_q.norm(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(z_m.norm(dim=-1), torch.ones(6), atol=1e-4)

    cand_slot = torch.tensor([[0, 4, 5], [1, 4, 5], [2, 4, 5], [3, 4, 5]], dtype=torch.long)
    cand_valid = torch.ones((4, 3), dtype=torch.bool)
    mol_hash = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.long)
    truth_hash = mol_hash[:4]
    cand_hash = mol_hash[cand_slot]

    loss, metrics = compute_stage1_loss(z_q, z_m, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, model.tau())
    assert torch.isfinite(loss)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)
    assert metrics["tau"] == pytest.approx(cfg.init_tau, rel=1e-3)


def test_dead_scan_veto_drops_single_peak_scan_when_good_exists():
    B, P, S = 2, 8, 3
    w = torch.zeros((B, P))
    pv = torch.zeros((B, P), dtype=torch.bool)
    si = torch.zeros((B, P), dtype=torch.long)
    sv = torch.tensor([[True, True, False], [True, False, False]])
    se = torch.ones((B, S, 4))

    # Bag 0: scan 0 has 1 peak (dead), scan 1 has 3 peaks (good) -> scan 0 should be vetoed
    w[0, 0] = 1.0
    pv[0, 0] = True
    si[0, 0] = 0
    w[0, 1:4] = 0.3
    pv[0, 1:4] = True
    si[0, 1:4] = 1

    # Bag 1: scan 0 has 1 peak and is the ONLY scan -> must be preserved!
    w[1, 0] = 1.0
    pv[1, 0] = True
    si[1, 0] = 0

    kp, ks, _ = _apply_stage1_dead_scan_veto(w, pv, si, sv, se, min_peaks=2)
    assert not bool(ks[0, 0]) and bool(ks[0, 1])
    assert not bool(kp[0, 0]) and bool(kp[0, 1:4].all())
    assert bool(ks[1, 0]) and bool(kp[1, 0])


def test_swapguard_penalties_detect_constant_direction_and_perm_variance():
    # Collapsed z_spec pointing in one constant direction -> large l_spec_mean and l_perm_var
    z_m = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
    z_q_const = torch.nn.functional.normalize(torch.ones(4, 16), dim=-1)
    cand_slot = torch.tensor([[0, 4, 5], [1, 4, 5], [2, 4, 5], [3, 4, 5]], dtype=torch.long)
    cand_valid = torch.ones((4, 3), dtype=torch.bool)
    mol_hash = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    truth_hash = mol_hash[:4]
    cand_hash = mol_hash[cand_slot]
    tau = torch.tensor(16.0)

    _, m_const = compute_stage1_loss(z_q_const, z_m, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, tau)
    assert m_const["l_spec_mean"] == pytest.approx(1.0, abs=1e-4)
    assert m_const["l_perm_var"] > 0.0

    # Zero-centered orthogonal z_q -> l_spec_mean == 0
    z_q_zero = torch.zeros(4, 16)
    z_q_zero[0, 0] = 1.0
    z_q_zero[1, 0] = -1.0
    z_q_zero[2, 1] = 1.0
    z_q_zero[3, 1] = -1.0
    _, m_zero = compute_stage1_loss(z_q_zero, z_m, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, tau)
    assert m_zero["l_spec_mean"] == pytest.approx(0.0, abs=1e-6)


def test_mass_sorted_swapguard_penalties():
    z_m = torch.nn.functional.normalize(torch.randn(16, 16), dim=-1)
    # Two mass clusters (200 Da vs 600 Da) with opposite constant directions:
    # global mean is ~0, but local mass-window mean is ~1.0!
    z_q = torch.zeros(16, 16)
    z_q[:8, 0] = 1.0
    z_q[8:, 0] = -1.0
    bag_pmz = torch.cat([torch.linspace(199.0, 201.0, 8), torch.linspace(599.0, 601.0, 8)])
    cand_slot = torch.stack([torch.arange(16), (torch.arange(16) + 1) % 16, (torch.arange(16) + 2) % 16], dim=1)
    cand_valid = torch.ones((16, 3), dtype=torch.bool)
    mol_hash = torch.arange(16, dtype=torch.long) + 100
    cand_hash = mol_hash[cand_slot]
    tau = torch.tensor(16.0)

    _, m = compute_stage1_loss(
        z_q, z_m, cand_slot, cand_valid, cand_hash, mol_hash, mol_hash, tau, bag_pmz=bag_pmz, w_local_mean=2.0
    )
    assert m["l_spec_mean"] == pytest.approx(0.0, abs=1e-6)
    assert m["l_local_mean"] == pytest.approx(1.0, abs=1e-4)
    assert m["l_perm_var"] > 0.0
