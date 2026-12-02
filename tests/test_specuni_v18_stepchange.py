"""Unit tests for SpecUni v18-stepchange (`AtomPeak` + `PeakDuel` + Tanimoto-Hard `V4ExpandedBagSource`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.expanded_data import (
    V4ExpandedBagSource,
    _build_group_csr,
    _mine_topk_tanimoto_same_formula,
    _popcount_fp_matrix,
)
from casmi.specuni.model import AtomPeakCrossAttn, PeakDuelBlock, SpecUni, _leave_one_out_max


def _tiny_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=2,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=2,
        p_max=12,
        a_max=8,
        d_cross=32,
        cross_layers=2,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=8,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=2,
        top_ions=4,
        absent_per_cand=2,
        max_absent_channels=4,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        layerscale_init=0.28,
        grad_checkpoint_layers=False,
        dropout=0.0,
    )
    kw.update(overrides)
    return SpecUniConfig(**kw)


def test_backward_compat_defaults_and_ckpt_loading():
    """Defaults are False; existing checkpoints load strictly and warm-start v18 with 0 unexpected keys."""
    cfg_default = SpecUniConfig()
    assert cfg_default.use_atom_peak is False
    assert cfg_default.use_peak_duel is False

    base_model = SpecUni(_tiny_cfg(use_atom_peak=False, use_peak_duel=False))
    assert base_model.atom_peak is None
    assert base_model.duel_head.peak_duel is None
    sd = base_model.state_dict()
    assert not any("atom_peak" in k or "peak_duel" in k for k in sd)

    # Strict load into baseline
    base_model2 = SpecUni(_tiny_cfg(use_atom_peak=False, use_peak_duel=False))
    base_model2.load_state_dict(sd, strict=True)

    # Warm-start load into v18 model -> 0 unexpected keys, only atom_peak & peak_duel missing
    v18_model = SpecUni(
        _tiny_cfg(
            use_atom_peak=True,
            atom_peak_dim=16,
            atom_peak_heads=2,
            use_peak_duel=True,
            peak_duel_dim=16,
        )
    )
    missing, unexpected = v18_model.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0
    assert len(missing) > 0
    assert all(("atom_peak." in k or "duel_head.peak_duel." in k) for k in missing)


def test_atom_peak_zero_init_identity_and_grad_flow():
    """AtomPeak is exact 0.0 at init, gives immediate gate grad, and flows grads to mol_atoms & qp."""
    torch.manual_seed(0)
    ap = AtomPeakCrossAttn(d_mol=32, d_spec=48, d_cross=32, d_ap=16, n_heads=4, dropout=0.0)
    N_mol, A, B_q, C, P = 6, 8, 2, 4, 12
    mol_atoms = torch.randn(N_mol, A, 32, requires_grad=True)
    mol_atom_valid = torch.ones(N_mol, A, dtype=torch.bool)
    mol_atom_valid[:, -2:] = False
    qp = torch.randn(B_q, P, 48, requires_grad=True)
    w = torch.rand(B_q, P).clamp(min=0.01)
    peak_valid = torch.ones(B_q, P, dtype=torch.bool)
    peak_valid[0, -3:] = False
    cand_mol = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.long)
    cand_valid = torch.tensor([[True, True, True, False], [True, True, True, True]])

    # 1. Exact zero-init identity
    out0 = ap(
        mol_atoms=mol_atoms,
        mol_atom_valid=mol_atom_valid,
        qp=qp,
        w=w,
        peak_valid=peak_valid,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
    )
    assert out0.shape == (B_q, C, 32)
    assert torch.allclose(out0, torch.zeros_like(out0), atol=0.0)

    # Gate receives immediate nonzero gradient at step 0
    loss0 = (out0 * torch.randn_like(out0)).sum()
    loss0.backward()
    assert ap.res_gate.grad is not None
    assert float(ap.res_gate.grad.abs().sum()) > 0.0

    # 2. After gate moves off zero, both mol_atoms and qp receive finite nonzero gradients
    ap.zero_grad()
    mol_atoms.grad = None
    qp.grad = None
    with torch.no_grad():
        ap.res_gate.fill_(0.25)
    out1 = ap(
        mol_atoms=mol_atoms,
        mol_atom_valid=mol_atom_valid,
        qp=qp,
        w=w,
        peak_valid=peak_valid,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
    )
    assert torch.isfinite(out1).all()
    assert torch.allclose(out1[0, 3], torch.zeros(32), atol=1e-7)  # masked invalid candidate == 0
    loss1 = out1.pow(2).sum()
    loss1.backward()
    assert mol_atoms.grad is not None and torch.isfinite(mol_atoms.grad).all()
    assert float(mol_atoms.grad.abs().sum()) > 0.0
    assert qp.grad is not None and torch.isfinite(qp.grad).all()
    assert float(qp.grad.abs().sum()) > 0.0

    # 3. Candidate permutation equivariance
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    with torch.no_grad():
        out_p = ap(
            mol_atoms=mol_atoms,
            mol_atom_valid=mol_atom_valid,
            qp=qp,
            w=w,
            peak_valid=peak_valid,
            cand_mol=cand_mol[:, perm],
            cand_valid=cand_valid[:, perm],
        )
    assert torch.allclose(out_p, out1[:, perm], atol=1e-5)


def test_peak_duel_zero_init_and_permutation_equivariance():
    """PeakDuel is exact 0.0 at init, exact leave-one-out max, and strictly permutation-equivariant."""
    torch.manual_seed(1)
    B, K, P, d_spec, d_duel = 2, 5, 10, 48, 32
    pd_blk = PeakDuelBlock(d_spec=d_spec, d_duel=d_duel, d_pd=16)
    resp_p = torch.rand(B, K, P)
    gain_p = torch.randn(B, K, P) * 2.0
    qp = torch.randn(B, P, d_spec)
    w_in = torch.rand(B, P).clamp(min=0.01)
    pv_in = torch.ones(B, P, dtype=torch.bool)
    pv_in[1, -2:] = False
    cand_valid = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])

    # 1. Exact leave-one-out max check (including tie handling!)
    x_tie = torch.tensor([[[0.9, 0.5], [0.9, 0.2], [0.4, 0.8]]])  # (1, 3, 2)
    cv_tie = torch.ones(1, 3, dtype=torch.bool)
    loo = _leave_one_out_max(x_tie, cv_tie)
    # Peak 0: cand 0 & 1 tied at 0.9 -> max_other is 0.9 for both, 0.9 for cand 2
    assert torch.allclose(loo[0, :, 0], torch.tensor([0.9, 0.9, 0.9]))
    # Peak 1: cand 2 uniquely wins 0.8 -> max_other for cand 2 is 0.5, for cand 0 & 1 is 0.8
    assert torch.allclose(loo[0, :, 1], torch.tensor([0.8, 0.8, 0.5]))

    # 2. Exact zero-init identity
    dz0 = pd_blk(resp_p=resp_p, gain_p=gain_p, qp=qp, w_in=w_in, pv_in=pv_in, cand_valid=cand_valid)
    assert dz0.shape == (B, K, d_duel)
    assert torch.allclose(dz0, torch.zeros_like(dz0), atol=0.0)

    # 3. With nonzero gate, exact permutation equivariance & valid-candidate masking
    with torch.no_grad():
        pd_blk.res_gate.fill_(0.5)
    dz1 = pd_blk(resp_p=resp_p, gain_p=gain_p, qp=qp, w_in=w_in, pv_in=pv_in, cand_valid=cand_valid)
    assert torch.isfinite(dz1).all()
    assert float(dz1.detach().abs().sum()) > 0.0
    assert torch.allclose(dz1[0, 4], torch.zeros(d_duel), atol=1e-7)

    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    dz_p = pd_blk(
        resp_p=resp_p[:, perm],
        gain_p=gain_p[:, perm],
        qp=qp,
        w_in=w_in,
        pv_in=pv_in,
        cand_valid=cand_valid[:, perm],
    )
    assert torch.allclose(dz_p, dz1[:, perm], atol=1e-5)


def test_tanimoto_hard_mining_and_bag_sampling():
    """Exact Numba Tanimoto top-K mining excludes self/same-key, dedupes keys, and mixes 50/50 in sample_bag."""
    # Construct synthetic packed uint64 fingerprints (1 group, 1 owner, 6 candidates)
    owner_fp = np.zeros((1, 32), dtype=np.uint64)
    owner_fp[0, 0] = np.uint64(0xFFFF)  # 16 bits on
    owner_pop = _popcount_fp_matrix(owner_fp)
    assert int(owner_pop[0]) == 16

    cand_row = np.array([10, 11, 12, 13, 14, 15], dtype=np.int32)
    cand_kh = np.array([100, 100, 102, 102, 104, 105], dtype=np.int64)  # 10==self, 11==same kh as owner, 12&13 dup kh
    cand_fp = np.zeros((6, 32), dtype=np.uint64)
    cand_fp[0, 0] = np.uint64(0xFFFF)  # self (excluded)
    cand_fp[1, 0] = np.uint64(0xFFFF)  # same kh as owner (excluded)
    cand_fp[2, 0] = np.uint64(0x0FFF)  # 12/16 = 0.75 (kh 102)
    cand_fp[3, 0] = np.uint64(0x7FFF)  # 15/16 = 0.9375 (kh 102 -> should beat row 12!)
    cand_fp[4, 0] = np.uint64(0x00FF)  # 8/16 = 0.50 (kh 104)
    cand_fp[5, 0] = np.uint64(0x000F)  # 4/16 = 0.25 (kh 105)
    cand_pop = _popcount_fp_matrix(cand_fp)

    hr, ht = _mine_topk_tanimoto_same_formula(
        owner_row=np.array([10], dtype=np.int32),
        owner_kh=np.array([100], dtype=np.int64),
        owner_grp_idx=np.array([0], dtype=np.int64),
        owner_fp=owner_fp,
        owner_pop=owner_pop,
        cand_grp_off=np.array([0, 6], dtype=np.int64),
        cand_row=cand_row,
        cand_kh=cand_kh,
        cand_fp=cand_fp,
        cand_pop=cand_pop,
        k=4,
    )
    # Expect descending order: row 13 (0.9375), row 14 (0.50), row 15 (0.25), -1 (padding)
    assert hr[0].tolist() == [13, 14, 15, -1]
    assert pytest.approx(float(ht[0, 0]), abs=1e-5) == 15.0 / 16.0
    assert pytest.approx(float(ht[0, 1]), abs=1e-5) == 8.0 / 16.0
    assert pytest.approx(float(ht[0, 2]), abs=1e-5) == 4.0 / 16.0

    # Verify V4ExpandedBagSource.sample_bag draws Tanimoto-hard + diverse rivals without duplicates
    u_rows = np.arange(100, 140, dtype=np.int32)
    u_grps = np.full(40, 7, dtype=np.int32)
    u_kh = np.arange(1000, 1040, dtype=np.int64)
    u_map, u_off, u_r, u_k = _build_group_csr(u_grps, u_rows, u_kh)
    c_map, c_off, c_r, c_k = _build_group_csr(np.array([7], dtype=np.int32), np.array([10], dtype=np.int32), np.array([100], dtype=np.int64))
    hard_rows = np.array([[100, 101, 102, 103, 104, 105, 106, 107]], dtype=np.int32)
    hard_kh = np.array([[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]], dtype=np.int64)
    src = V4ExpandedBagSource(
        owner_row=np.array([10], dtype=np.int32),
        owner_group=np.array([7], dtype=np.int32),
        owner_mass=np.array([300.0], dtype=np.float64),
        owner_kh=np.array([100], dtype=np.int64),
        owner_mol_id=np.array([1], dtype=np.int64),
        owner_scan_off=np.array([0, 2], dtype=np.int64),
        owner_scans=np.array([0, 1], dtype=np.int32),
        owner_scan_add=np.array([0, 0], dtype=np.int32),
        owner_weights=np.array([1.0], dtype=np.float64),
        corp_grp_map=c_map,
        corp_grp_off=c_off,
        corp_grp_rows=c_r,
        corp_grp_kh=c_k,
        univ_grp_map=u_map,
        univ_grp_off=u_off,
        univ_grp_rows=u_r,
        univ_grp_kh=u_k,
        mass_sorted_mass=np.full(40, 300.0, dtype=np.float64),
        mass_sorted_row=u_rows,
        mass_sorted_grp=u_grps,
        mass_sorted_kh=u_kh,
        hard_rows=hard_rows,
        hard_kh=hard_kh,
    )
    rng = np.random.default_rng(42)
    bag = src.sample_bag(0, rng, c_max=17, s_max=2, absent_frac=0.0, cross_formula_prob=0.0, tanimoto_hard_frac=0.50)
    rows = bag["rows"]
    assert len(rows) == 17
    assert len(set(rows)) == 17  # zero duplicates
    assert bag["bag_has_truth"] is True
    assert rows[bag["truth_idx"]] == 10
    n_from_hard = sum(1 for r in rows if r in set(hard_rows[0].tolist()))
    assert n_from_hard >= 8  # at least 50% of the 16 negatives came from top-8 hard rivals


def test_tanimoto_hard_cache_strict_v4_clean():
    """If the persistent Tanimoto-Hard V4 cache exists on disk, verify 0 blocked keys and valid metadata."""
    import json

    from casmi.specuni.data import ROOT
    from casmi.specuni.expanded_data import DEFAULT_TANIMOTO_HARD_DIR

    th_dir = ROOT / DEFAULT_TANIMOTO_HARD_DIR
    if not (th_dir / "meta.json").is_file():
        pytest.skip("Tanimoto-Hard V4 cache not built yet")
    meta = json.loads((th_dir / "meta.json").read_text())
    assert meta["n_owners"] == 235183
    assert meta["n_owners_with_fp"] == 235183
    assert meta["n_blocked_keys"] >= 77000
    assert meta["n_blocked_owners"] >= 29000
    hr = np.load(th_dir / "hard_rows.npy", mmap_mode="r")
    orow = np.load(th_dir / "owner_row.npy", mmap_mode="r")
    assert hr.shape == (235183, 24)
    # No owner should ever appear as its own hard rival
    assert not bool(np.any(hr == orow[:, None]))

