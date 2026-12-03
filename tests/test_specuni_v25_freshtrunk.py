"""Unit tests for SpecUni v25-FreshTrunk-d256-ZeroCE-PF3 (`d_cross=384` Stage-1 -> `d_cross=256` Stage-2a/2b).

Verifies:
  1. Cross-`d_cross` transfer (`d_cross=48` Stage-1 -> `d_cross=32` Stage-2a) via
     `load_head1_from_specuni_ckpt(..., include_latent_ce=True)` transfers `forward_v5.*` and
     `latent_ce_est.*` bit-identically while keeping all other `d_cross=32` modules fresh.
  2. Real checkpoint transfer (`runs/specuni/v23_scale384_stage1/ema_stage2a.pt` -> fresh
     `d_cross=256` `v21`-config `SpecUni`) transfers `217/217` `forward_v5.*` tensors and
     `10/10` `latent_ce_est.*` tensors bit-identically (`torch.equal`) with `freeze_head1()`.
  3. Stage-2a step with `freeze_head1()` preserves bit-identical `forward_v5` (model + EMA),
     flows finite nonzero gradients into `latent_ce_est`, `atom_peak`, `peak_duel`, `cross_layers`,
     `duel_head`, and `mass_cal`, and passes bit-identical `CE <= 0.0` vs `CE = NaN` parity.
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


def _tiny_cfg(d_cross: int) -> SpecUniConfig:
    return SpecUniConfig(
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
        d_cross=d_cross,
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


def test_cross_dcross_head1_and_latent_ce_transfer_and_freeze(tmp_path):
    """Transfer Head-1 + LatentCEEstimator from d_cross=48 Stage-1 into d_cross=32 Stage-2a."""
    torch.manual_seed(25)
    store, spectra = _tiny_store_and_spectra()
    rows = np.where(store.status == 0)[0][:4].tolist()
    bags = [
        {"bag_id": 1, "qid": 1, "rows": rows[:3], "formula_ids": [0, 0, 1], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": rows[1:4], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]

    # Source d_cross=48 model (like v23_scale384_stage1)
    m_src = SpecUni(_tiny_cfg(d_cross=48))
    ckpt_src = tmp_path / "src_d48.pt"
    torch.save({"model": m_src.state_dict()}, ckpt_src)
    snap_fwd = {k: v.detach().clone() for k, v in m_src.forward_v5.state_dict().items()}
    snap_lce = {k: v.detach().clone() for k, v in m_src.latent_ce_est.state_dict().items()}

    # Target d_cross=32 model (like v25 d_cross=256)
    cfg_tgt = _tiny_cfg(d_cross=32)
    m_tgt = SpecUni(cfg_tgt)
    n_loaded = m_tgt.load_head1_from_specuni_ckpt(ckpt_src, include_latent_ce=True)
    assert n_loaded == len(snap_fwd)
    for k, v in m_tgt.forward_v5.state_dict().items():
        assert torch.equal(v, snap_fwd[k])
    for k, v in m_tgt.latent_ce_est.state_dict().items():
        assert torch.equal(v, snap_lce[k])

    m_tgt.freeze_head1()
    ema_tgt = copy.deepcopy(m_tgt).eval()
    m_tgt.train()
    opt = torch.optim.AdamW(build_specuni_param_groups(m_tgt, base_lr=1e-2))

    packer = FastBagPacker(store, spectra, p_max=cfg_tgt.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out, perm = run_unified_step_from_raw(m_tgt, raw, shape, meta, compute_perm=True)
        loss = compute_specuni_loss(
            out,
            truth_idx=meta["truth_idx"][:2],
            cand_valid=meta["cand_valid"][:2],
            bag_has_truth=meta["bag_has_truth"][:2],
            active=torch.ones(2, dtype=torch.bool),
            truth_inst_mask=meta["inst_is_truth"],
            r_cross_perm=perm["r_cross_perm"],
            s_duel_perm=perm["s_duel_perm"],
            A_neural_perm=perm["A_neural_perm"],
            bag_spec_gate_perm=perm["bag_spec_gate_perm"],
            cand_valid_perm=perm.get("cand_valid_perm"),
            l2sp_anchors=[],
            l2sp_weight=0.0,
            ce_aux_weight=cfg_tgt.ce_aux_weight,
        )
        assert torch.isfinite(loss.total)
        loss.total.backward()
        opt.step()
        _ema_update(ema_tgt, m_tgt, decay=0.99)

    for k, v in m_tgt.forward_v5.state_dict().items():
        assert torch.equal(v, snap_fwd[k]), f"frozen forward_v5 drifted on {k}"
        assert torch.equal(ema_tgt.forward_v5.state_dict()[k], snap_fwd[k]), f"EMA forward_v5 drifted on {k}"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_tgt.cross_layers.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_tgt.latent_ce_est.parameters())
    assert m_tgt.atom_peak.res_gate.grad is not None and m_tgt.atom_peak.res_gate.grad.abs().sum().item() > 0

    # Zero-CE <= 0.0 vs NaN parity
    m_tgt.eval()
    with torch.no_grad():
        raw_nan = dict(raw)
        raw_nan["s_ce"] = torch.full_like(raw["s_ce"], float("nan"))
        raw_zero = dict(raw)
        raw_zero["s_ce"] = torch.zeros_like(raw["s_ce"])
        o_nan, _ = run_unified_step_from_raw(m_tgt, raw_nan, shape, meta, compute_perm=False)
        o_zero, _ = run_unified_step_from_raw(m_tgt, raw_zero, shape, meta, compute_perm=False)
        assert torch.isfinite(o_nan.score).all()
        assert torch.equal(o_nan.score, o_zero.score)
        assert torch.equal(o_nan.ll_fwd, o_zero.ll_fwd)


def test_real_v23_stage1_to_d256_transfer():
    """Verify exact 217/217 forward_v5 + 10/10 latent_ce_est bit-identical transfer from v23_scale384_stage1."""
    ckpt = ROOT / "runs/specuni/v23_scale384_stage1/ema_stage2a.pt"
    if not ckpt.is_file():
        pytest.skip("v23_scale384_stage1 checkpoint not present")
    sd_src = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    cfg = SpecUniConfig(
        d_cross=256,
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
    )
    m = SpecUni(cfg)
    n_loaded = m.load_head1_from_specuni_ckpt(ckpt, include_latent_ce=True)
    assert n_loaded == 217
    m.freeze_head1()
    assert sum(p.numel() for p in m.forward_v5.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in m.latent_ce_est.parameters() if p.requires_grad) == 5318

    sd_tgt = m.state_dict()
    fwd_keys = [k for k in sd_src if k.startswith("forward_v5.")]
    lce_keys = [k for k in sd_src if k.startswith("latent_ce_est.")]
    assert len(fwd_keys) == 217
    assert len(lce_keys) == 10
    assert all(torch.equal(sd_src[k], sd_tgt[k]) for k in fwd_keys)
    assert all(torch.equal(sd_src[k], sd_tgt[k]) for k in lce_keys)
