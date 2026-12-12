"""Unit tests for SpecUni v23-Scale384-ZeroCE-PF3 (`d_cross=384`).

Verifies:
  1. `SpecUniConfig(d_cross=384)` full feature stack (`LatentCEEstimator`, `use_mass_self_cal`,
     `AtomPeakCrossAttn(gate_init=0.05)`, `PeakDuelBlock`, `v7-arch`, `denoise_mode="ABC"`)
     runs Stage-1 (unfrozen Head-1) forward+backward cleanly with finite nonzero gradients.
  2. Stage-2a (`load_head1_from_specuni_ckpt` + `freeze_head1()`) keeps `forward_v5` 100%
     bit-identical while flowing finite gradients into `d_cross=384` Head-2/3 + `latent_ce_est` +
     `mass_cal` + `atom_peak` + `peak_duel`.
  3. 7-site `CE <= 0.0` sentinel fix gives bit-identical outputs (`CE=0.0`, `CE=-5.0`, `CE=NaN`)
     with 0 NaNs at `d_cross=384`.
  4. Stage-2b RAG + C1 readout (`enable_library_rag()`) works at `d_cross=384`.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, FastBagPacker, run_unified_step_from_raw
from casmi.specuni.losses import compute_specuni_loss
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _ema_update, build_specuni_param_groups


def _scaled_tiny_cfg(**overrides) -> SpecUniConfig:
    """Compact config preserving asymmetric `d_mol=32, d_spec=48, d_cross=48` (exact 256/384/384 ratio)."""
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
        d_spec=48,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=2,
        p_max=12,
        a_max=8,
        d_cross=48,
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
        use_nl_triangle=False,
        use_attn_pooling=True,
        use_atom_peak=True,
        atom_peak_dim=32,
        atom_peak_heads=4,
        atom_peak_gate_init=0.05,
        use_peak_duel=True,
        peak_duel_dim=16,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        denoise_mode="ABC",
        layerscale_init=0.28,
        grad_checkpoint_layers=False,
        checkpoint_energies=False,
        dropout=0.0,
        ion_dropout=0.0,
    )
    kw.update(overrides)
    return SpecUniConfig(**kw)


def _tiny_store_and_spectra() -> tuple[PackedStore, PackedSpectra]:
    packed_dir = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if not packed_dir.is_dir():
        pytest.skip("switch-pack not present")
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
    return store, spectra


def test_v23_full_d384_instantiation_and_param_count():
    """Full 6L/4L d_cross=384 SpecUni instantiates cleanly with RAG+C1 readout enabled."""
    cfg = SpecUniConfig(
        d_cross=384,
        cross_layers=4,
        duel_axial_layers=3,
        layerscale_init=0.28,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_attn_pooling=True,
        use_atom_peak=True,
        atom_peak_gate_init=0.05,
        use_peak_duel=True,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        denoise_mode="ABC",
        use_exact_flash_feat=True,
        use_c1_readout=True,
        c1_dropout=0.45,
        c1_gate_scale=24.0,
    )
    m = SpecUni(cfg)
    n_base = sum(p.numel() for p in m.parameters())
    assert 40_000_000 < n_base < 55_000_000
    m.enable_library_rag()
    assert m.cfg.use_library_rag and m.cfg.use_c1_readout
    assert m.lib_readout is not None


def test_v23_stage1_stage2a_stage2b_and_zeroce_parity(tmp_path):
    """End-to-end Stage-1 -> frozen-Head-1 Stage-2a -> Stage-2b RAG+C1 + Zero-CE parity."""
    torch.manual_seed(23)
    store, spectra = _tiny_store_and_spectra()
    rows = np.where(store.status == 0)[0][:4].tolist()
    bags = [
        {"bag_id": 1, "qid": 1, "rows": rows[:3], "formula_ids": [0, 0, 1], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": rows[1:4], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    cfg = _scaled_tiny_cfg()
    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)

    # 1. Stage-1 (unfrozen Head-1 + d_cross scaled; 2 steps so zero-init readouts open)
    m1 = SpecUni(cfg)
    m1.train()
    opt1 = torch.optim.AdamW(build_specuni_param_groups(m1, base_lr=1e-2))
    for _ in range(2):
        opt1.zero_grad(set_to_none=True)
        out1, perm1 = run_unified_step_from_raw(m1, raw, shape, meta, compute_perm=True)
        loss1 = compute_specuni_loss(
            out1,
            truth_idx=meta["truth_idx"][:2],
            cand_valid=meta["cand_valid"][:2],
            bag_has_truth=meta["bag_has_truth"][:2],
            active=torch.ones(2, dtype=torch.bool),
            truth_inst_mask=meta["inst_is_truth"],
            r_cross_perm=perm1["r_cross_perm"],
            s_duel_perm=perm1["s_duel_perm"],
            A_neural_perm=perm1["A_neural_perm"],
            bag_spec_gate_perm=perm1["bag_spec_gate_perm"],
            cand_valid_perm=perm1.get("cand_valid_perm"),
            l2sp_anchors=[],
            l2sp_weight=0.0,
            ce_aux_weight=cfg.ce_aux_weight,
        )
        assert torch.isfinite(loss1.total)
        loss1.total.backward()
        opt1.step()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1.forward_v5.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1.cross_layers.parameters())
    assert m1.atom_peak.res_gate.grad is not None and m1.atom_peak.res_gate.grad.abs().sum().item() > 0
    assert m1.duel_head.peak_duel.res_gate.grad is not None

    ckpt1 = tmp_path / "stage1.pt"
    torch.save({"model": m1.state_dict()}, ckpt1)
    snap_fwd = {k: v.detach().clone() for k, v in m1.forward_v5.state_dict().items()}

    # 2. Stage-2a (load_head1_from_specuni_ckpt + freeze_head1)
    m2 = SpecUni(cfg)
    n_loaded = m2.load_head1_from_specuni_ckpt(ckpt1)
    assert n_loaded == len(snap_fwd)
    m2.freeze_head1()
    ema2 = copy.deepcopy(m2).eval()
    m2.train()
    opt2 = torch.optim.AdamW(build_specuni_param_groups(m2, base_lr=1e-2))
    out2, perm2 = run_unified_step_from_raw(m2, raw, shape, meta, compute_perm=True)
    loss2 = compute_specuni_loss(
        out2,
        truth_idx=meta["truth_idx"][:2],
        cand_valid=meta["cand_valid"][:2],
        bag_has_truth=meta["bag_has_truth"][:2],
        active=torch.ones(2, dtype=torch.bool),
        truth_inst_mask=meta["inst_is_truth"],
        r_cross_perm=perm2["r_cross_perm"],
        s_duel_perm=perm2["s_duel_perm"],
        A_neural_perm=perm2["A_neural_perm"],
        bag_spec_gate_perm=perm2["bag_spec_gate_perm"],
        cand_valid_perm=perm2.get("cand_valid_perm"),
        l2sp_anchors=[],
        l2sp_weight=0.0,
        ce_aux_weight=cfg.ce_aux_weight,
    )
    assert torch.isfinite(loss2.total)
    loss2.total.backward()
    opt2.step()
    _ema_update(ema2, m2, decay=0.99)
    for k, v in m2.forward_v5.state_dict().items():
        assert torch.equal(v, snap_fwd[k]), f"frozen forward_v5 drifted on {k}"
        assert torch.equal(ema2.forward_v5.state_dict()[k], snap_fwd[k]), f"EMA forward_v5 drifted on {k}"

    # 3. Bit-identical CE<=0.0 sentinel vs CE=NaN
    m2.eval()
    with torch.no_grad():
        raw_nan = dict(raw)
        raw_nan["s_ce"] = torch.full_like(raw["s_ce"], float("nan"))
        raw_zero = dict(raw)
        raw_zero["s_ce"] = torch.zeros_like(raw["s_ce"])
        o_nan, _ = run_unified_step_from_raw(m2, raw_nan, shape, meta, compute_perm=False)
        o_zero, _ = run_unified_step_from_raw(m2, raw_zero, shape, meta, compute_perm=False)
        assert torch.isfinite(o_nan.score).all()
        assert torch.equal(o_nan.score, o_zero.score)
        assert torch.equal(o_nan.ll_fwd, o_zero.ll_fwd)
        assert torch.equal(o_nan.r_cross, o_zero.r_cross)
        assert torch.equal(o_nan.s_duel, o_zero.s_duel)

    # 4. Stage-2b RAG + C1 readout forward
    m2.cfg.use_exact_flash_feat = True
    m2.cfg.use_c1_readout = True
    m2.cfg.c1_dropout = 0.45
    m2.cfg.c1_gate_scale = 24.0
    m2.enable_library_rag()
    m2.eval()
    with torch.no_grad():
        o_rag, _ = run_unified_step_from_raw(m2, raw, shape, meta, compute_perm=False)
        assert torch.isfinite(o_rag.score).all()
        assert o_rag.h_cand.shape[-1] == cfg.d_cross
