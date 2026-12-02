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
    apply_min_mass_filter,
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


def test_init_head1_only_and_atom_peak_gate_init_frozen_training(tmp_path):
    """--init-head1-only loads ONLY forward_v5 bit-identically, keeps Heads 2/3/AtomPeak fresh, and locks Head-1 during training."""
    import copy

    from casmi.e2s.kpack import PackedSpectra, PackedStore
    from casmi.specuni.data import ROOT, FastBagPacker
    from casmi.specuni.losses import compute_specuni_loss
    from casmi.specuni.train import _ema_update, build_specuni_param_groups, run_unified_step_from_raw

    # 1. Backward-compat default
    assert SpecUniConfig().atom_peak_gate_init == 0.0

    # 2. Save a source checkpoint (like data10x_v1: no atom_peak / no peak_duel) with distinct weights
    torch.manual_seed(11)
    src_cfg = _tiny_cfg(use_atom_peak=False, use_peak_duel=False)
    src_model = SpecUni(src_cfg)
    with torch.no_grad():
        for p in src_model.cross_layers.parameters():
            p.fill_(0.1234)
        for p in src_model.duel_head.parameters():
            p.fill_(-0.2345)
        for p in src_model.spec.parameters():
            p.fill_(0.3456)
    src_fwd_snap = {k: v.detach().clone() for k, v in src_model.forward_v5.state_dict().items()}
    ckpt_path = tmp_path / "src_ema.pt"
    torch.save({"model": src_model.state_dict()}, ckpt_path)

    # 3. Target model with AtomPeak(gate_init=0.05) + PeakDuel, initialized via load_head1_from_specuni_ckpt
    torch.manual_seed(22)
    tgt_cfg = _tiny_cfg(
        use_atom_peak=True,
        atom_peak_dim=16,
        atom_peak_heads=2,
        atom_peak_gate_init=0.05,
        use_peak_duel=True,
        peak_duel_dim=16,
        checkpoint_energies=False,
        ion_dropout=0.0,
    )
    tgt_model = SpecUni(tgt_cfg)
    assert tgt_model.atom_peak is not None
    assert torch.allclose(tgt_model.atom_peak.res_gate, torch.full((tgt_cfg.d_cross,), 0.05))

    n_loaded = tgt_model.load_head1_from_specuni_ckpt(ckpt_path)
    assert n_loaded == len(src_fwd_snap)

    # forward_v5 matches src_ckpt bit-identically
    for k, ref in src_fwd_snap.items():
        assert torch.equal(tgt_model.forward_v5.state_dict()[k], ref), f"forward_v5.{k} did not match init_ckpt"

    # cross_layers, duel_head, spec remain freshly initialized (NOT overwritten with src's sentinel values)
    assert not any(torch.allclose(p, torch.full_like(p, 0.1234)) for p in tgt_model.cross_layers.parameters())
    assert not any(torch.allclose(p, torch.full_like(p, -0.2345)) for p in tgt_model.duel_head.parameters())
    assert not any(torch.allclose(p, torch.full_like(p, 0.3456)) for p in tgt_model.spec.parameters())

    # 4. Freeze Head-1 and run 2 training steps on switch-pack -> forward_v5 stays bit-identical while Heads 2/3 & AtomPeak update
    packed_dir = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if not packed_dir.is_dir():
        pytest.skip("switch-pack not present")

    from casmi.spectra import MAX_CE_VALUES

    ema = copy.deepcopy(tgt_model).eval()
    n_frozen = tgt_model.freeze_head1()
    assert n_frozen > 0
    tgt_model.train()
    assert not tgt_model.forward_v5.training

    cross_snap = {k: v.detach().clone() for k, v in tgt_model.cross_layers.state_dict().items()}
    duel_snap = {k: v.detach().clone() for k, v in tgt_model.duel_head.state_dict().items()}
    ap_snap = {k: v.detach().clone() for k, v in tgt_model.atom_peak.state_dict().items()}

    opt = torch.optim.AdamW(build_specuni_param_groups(tgt_model, base_lr=1e-2, weight_decay=0.0))
    store = PackedStore(packed_dir)
    mz0 = np.array([100.0757, 150.0913, 200.1069, 300.1000], dtype=np.float64)
    w0 = np.array([0.25, 0.30, 0.25, 0.20], dtype=np.float32)
    mz1 = np.array([85.0648, 180.1019, 250.1438], dtype=np.float64)
    w1 = np.array([0.35, 0.40, 0.25], dtype=np.float32)
    ce_arr = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce_arr[0, 0] = 20.0
    ce_arr[1, 0] = 40.0
    spectra = PackedSpectra(
        mz=np.concatenate([mz0, mz1]),
        w=np.concatenate([w0, w1]),
        off=np.array([0, len(mz0), len(mz0) + len(mz1)], dtype=np.int64),
        feat=None,
        adduct_id=np.array([0, 0], dtype=np.int32),
        lib_id=np.array([0, 0], dtype=np.int32),
        domain_id=np.array([0, 0], dtype=np.int32),
        ce=ce_arr,
        precursor_mz=np.array([300.1000, 250.1438], dtype=np.float64),
        charge=np.array([1, 1], dtype=np.int8),
        carrier_mass=np.array([1.007276, 1.007276], dtype=np.float64),
        carrier_h=np.array([1, 1], dtype=np.int8),
        kept=np.array([True, True], dtype=np.bool_),
    )
    packer = FastBagPacker(store, spectra, p_max=tgt_cfg.p_max)
    bags = [
        {"bag_id": 1, "qid": 1, "rows": [0, 1, 2], "formula_ids": [0, 0, 0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": [1, 2, 3], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)

    ema_cache = None
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out, perm_out = run_unified_step_from_raw(tgt_model, raw, shape, meta, compute_perm=True)
        assert not out.ll_fwd.requires_grad
        loss_out = compute_specuni_loss(
            out,
            truth_idx=meta["truth_idx"][:2],
            cand_valid=meta["cand_valid"][:2],
            bag_has_truth=meta["bag_has_truth"][:2],
            active=torch.ones(2, dtype=torch.bool),
            truth_inst_mask=meta["inst_is_truth"],
            r_cross_perm=perm_out["r_cross_perm"],
            s_duel_perm=perm_out["s_duel_perm"],
            A_neural_perm=perm_out["A_neural_perm"],
            bag_spec_gate_perm=perm_out["bag_spec_gate_perm"],
            cand_valid_perm=perm_out.get("cand_valid_perm"),
            l2sp_anchors=[],
            l2sp_weight=0.0,
        )
        loss_out.total.backward()
        opt.step()
        ema_cache = _ema_update(ema, tgt_model, decay=0.9, _cache=ema_cache)

    for k, ref in src_fwd_snap.items():
        assert torch.equal(tgt_model.forward_v5.state_dict()[k], ref), f"model.forward_v5.{k} drifted!"
        assert torch.equal(ema.forward_v5.state_dict()[k], ref), f"ema.forward_v5.{k} drifted!"

    assert any(not torch.equal(tgt_model.cross_layers.state_dict()[k], ref) for k, ref in cross_snap.items())
    assert any(not torch.equal(tgt_model.duel_head.state_dict()[k], ref) for k, ref in duel_snap.items())
    assert any(not torch.equal(tgt_model.atom_peak.state_dict()[k], ref) for k, ref in ap_snap.items())
    assert not torch.equal(tgt_model.atom_peak.q_proj.weight, ap_snap["q_proj.weight"]), "AtomPeak q_proj must get step-0 grads with gate_init=0.05"


def test_init_head1_and_duel_and_min_mass_filter(tmp_path):
    """--init-head1-and-duel loads forward_v5 (frozen bit-exact) + compatible duel_head, leaving peak_duel/cross_layers/atom_peak/spec/absent fresh; --expanded-min-mass 450.0 strictly filters light owners."""
    import copy

    from casmi.specuni.data import sample_weighted_epoch_order

    # 1. Build a source checkpoint (like data10x_v1: no atom_peak, no peak_duel) with sentinel weights
    torch.manual_seed(31)
    src_cfg = _tiny_cfg(use_atom_peak=False, use_peak_duel=False)
    src_model = SpecUni(src_cfg)
    with torch.no_grad():
        for p in src_model.cross_layers.parameters():
            p.fill_(0.1111)
        for p in src_model.spec.parameters():
            p.fill_(0.2222)
        for p in src_model.absent_mlp.parameters():
            p.fill_(0.3333)
        for p in src_model.duel_head.parameters():
            p.fill_(-0.4444)
    src_fwd_snap = {k: v.detach().clone() for k, v in src_model.forward_v5.state_dict().items()}
    src_duel_snap = {k: v.detach().clone() for k, v in src_model.duel_head.state_dict().items()}
    ckpt_path = tmp_path / "data10x_like_ema.pt"
    torch.save({"model": src_model.state_dict()}, ckpt_path)

    # 2. Target model with AtomPeak(gate_init=0.05) + PeakDuel initialized via load_head1_and_duel_from_specuni_ckpt
    torch.manual_seed(42)
    tgt_cfg = _tiny_cfg(
        use_atom_peak=True,
        atom_peak_dim=16,
        atom_peak_heads=2,
        atom_peak_gate_init=0.05,
        use_peak_duel=True,
        peak_duel_dim=16,
        checkpoint_energies=False,
        ion_dropout=0.0,
    )
    tgt_model = SpecUni(tgt_cfg)
    n_fwd, n_duel, duel_missing = tgt_model.load_head1_and_duel_from_specuni_ckpt(ckpt_path)
    assert n_fwd == len(src_fwd_snap)
    assert n_duel == len(src_duel_snap)
    assert len(duel_missing) > 0
    assert all(k.startswith("peak_duel.") for k in duel_missing)

    # forward_v5 bit-identical to src
    for k, ref in src_fwd_snap.items():
        assert torch.equal(tgt_model.forward_v5.state_dict()[k], ref), f"forward_v5.{k} mismatch"

    # compatible duel_head tensors bit-identical to src
    tgt_duel_sd = tgt_model.duel_head.state_dict()
    for k, ref in src_duel_snap.items():
        assert torch.equal(tgt_duel_sd[k], ref), f"duel_head.{k} mismatch"

    # new peak_duel stays fresh (res_gate == 0.0, not overwritten with -0.4444)
    assert tgt_model.duel_head.peak_duel is not None
    assert torch.allclose(tgt_model.duel_head.peak_duel.res_gate, torch.zeros_like(tgt_model.duel_head.peak_duel.res_gate))

    # cross_layers, atom_peak, spec, absent_mlp stay freshly initialized
    assert not any(torch.allclose(p, torch.full_like(p, 0.1111)) for p in tgt_model.cross_layers.parameters())
    assert not any(torch.allclose(p, torch.full_like(p, 0.2222)) for p in tgt_model.spec.parameters())
    assert not any(torch.allclose(p, torch.full_like(p, 0.3333)) for p in tgt_model.absent_mlp.parameters())
    assert tgt_model.atom_peak is not None
    assert torch.allclose(tgt_model.atom_peak.res_gate, torch.full((tgt_cfg.d_cross,), 0.05))

    # freeze_head1 locks forward_v5 while leaving duel_head trainable
    ema = copy.deepcopy(tgt_model).eval()
    duel_trainable_before = {n for n, p in tgt_model.duel_head.named_parameters() if p.requires_grad}
    assert len(duel_trainable_before) > 0
    assert tgt_model.freeze_head1() > 0
    assert all(not p.requires_grad for p in tgt_model.forward_v5.parameters())
    assert {n for n, p in tgt_model.duel_head.named_parameters() if p.requires_grad} == duel_trainable_before
    assert all(torch.equal(ema.forward_v5.state_dict()[k], ref) for k, ref in src_fwd_snap.items())

    # 3. Verify --expanded-min-mass 450.0 filtering zeroes <450 Da owners & renormalizes active mean to 1.0
    masses = np.array([180.1, 312.2, 449.99, 450.0, 512.4, 780.5], dtype=np.float64)
    base_w = np.array([2.0, 1.5, 1.0, 0.5, 1.0, 1.5], dtype=np.float64)
    w_filt = apply_min_mass_filter(base_w, masses, min_mass=450.0)
    assert np.all(w_filt[:3] == 0.0)
    assert np.all(w_filt[3:] > 0.0)
    assert pytest.approx(float(w_filt[3:].mean()), abs=1e-12) == 1.0
    assert pytest.approx(float(w_filt[5] / w_filt[3]), abs=1e-12) == 3.0  # relative weights preserved

    # Residual resampling never draws any owner with mass < 450.0
    rng = np.random.default_rng(7)
    for _ in range(5):
        order = sample_weighted_epoch_order(w_filt, rng)
        assert len(order) > 0
        assert np.all(masses[order] >= 450.0)



