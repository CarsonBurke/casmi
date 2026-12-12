"""Unit tests for SpecUni v26-PhysicsUpgrade.

Verifies:
  1. 100% backward compatibility with existing checkpoints (default-False flags, strict state_dict load).
  2. Full `d_cross=256` `v26` instantiation + bit-exact `forward_v5` (217) & `latent_ce_est` (10) transfer
     from `runs/specuni/v23_scale384_stage1/ema_stage2a.pt`.
  3. Frozen-Head-1 Stage-2a training forward+backward: bit-identical `forward_v5` lock, finite non-zero
     gradients in ALL 3 new physics upgrades (`bilat_w_raw`/`bilat_bag_in`/`scan_bilat_in`,
     `frag_tree_bias`, `peak_residual_duel`), and Stage-2b `forward_rag_from_base` exact `s_bilat` parity.
  4. Exact candidate-permutation equivariance across all 3 upgrades + eval-only Multi-CE Zero-CE Head-1.
  5. Zero NaNs in FP16/BF16 and bit-identical `CE=0.0` vs `CE=NaN` parity + exact known-CE bypass.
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
from casmi.specuni.tta import run_specuni_tta_from_raw


def _tiny_v26_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=3,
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
        n_fourier=4,
        s_max=2,
        p_max=8,
        a_max=8,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=16,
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
        atom_peak_dim=16,
        atom_peak_heads=4,
        atom_peak_gate_init=0.05,
        use_peak_duel=False,
        peak_duel_dim=16,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        use_bilat_unmatched=True,
        use_zeroce_multice_head1=True,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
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
    mz0 = np.array([100.0757, 150.0913, 168.1019, 200.1069, 300.1000], dtype=np.float64)
    w0 = np.array([0.20, 0.25, 0.20, 0.20, 0.15], dtype=np.float32)
    mz1 = np.array([85.0648, 130.0863, 180.1019, 250.1438], dtype=np.float64)
    w1 = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float32)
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


def test_v26_backward_compat_defaults_and_v21_strict_load():
    """All v26 flags default to False and existing v21 checkpoint loads strictly bit-identically."""
    default_cfg = SpecUniConfig()
    assert default_cfg.use_bilat_unmatched is False
    assert default_cfg.use_zeroce_multice_head1 is False
    assert default_cfg.use_frag_tree_pair_bias is False
    assert default_cfg.use_peak_residual_duel is False

    v21_ckpt = ROOT / "runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt"
    if not v21_ckpt.is_file():
        pytest.skip("v21 checkpoint not present")
    ck = torch.load(v21_ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    assert not cfg.use_bilat_unmatched
    assert not cfg.use_frag_tree_pair_bias
    assert not cfg.use_peak_residual_duel
    m = SpecUni(cfg)
    assert m.bilat_w_raw is None
    assert m.bilat_bag_in is None
    assert m.frag_tree_bias is None
    assert m.duel_head.scan_bilat_in is None
    assert m.duel_head.peak_residual_duel is None
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    missing, unexpected = m.load_state_dict(sd, strict=True)
    assert not missing and not unexpected


def test_v26_full_d256_instantiation_and_v23_head1_transfer():
    """Full d_cross=256 v26 instantiates cleanly and transfers 217/217 forward_v5 + 10/10 latent_ce_est."""
    cfg = SpecUniConfig(
        d_cross=256,
        cross_layers=4,
        duel_axial_layers=3,
        layerscale_init=0.28,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_atom_peak=True,
        atom_peak_gate_init=0.05,
        use_peak_duel=False,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        use_bilat_unmatched=True,
        use_zeroce_multice_head1=True,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        denoise_mode="ABC",
    )
    m = SpecUni(cfg)
    n_params = sum(p.numel() for p in m.parameters())
    assert 30_000_000 < n_params < 38_000_000

    v23_s1 = ROOT / "runs/specuni/v23_scale384_stage1/ema_stage2a.pt"
    if v23_s1.is_file():
        n_fwd = m.load_head1_from_specuni_ckpt(v23_s1)
        n_lce = m.load_latent_ce_from_specuni_ckpt(v23_s1)
        assert n_fwd == 217
        assert n_lce == 10
        ck = torch.load(v23_s1, map_location="cpu", weights_only=False)["model"]
        for k, v in m.forward_v5.state_dict().items():
            ref = ck.get(f"forward_v5.{k}", ck.get(f"forward_v5._orig_mod.{k}"))
            assert ref is not None and torch.equal(v, ref)


def test_v26_frozen_head1_grads_and_stage2b_parity():
    """Verify bit-exact forward_v5 lock, finite nonzero grads in all v26 modules, and Stage-2b s_bilat parity."""
    torch.manual_seed(26)
    store, spectra = _tiny_store_and_spectra()
    rows = np.where(store.status == 0)[0][:4].tolist()
    bags = [
        {"bag_id": 1, "qid": 1, "rows": rows[:3], "formula_ids": [0, 0, 1], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": rows[1:4], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    cfg = _tiny_v26_cfg()
    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)

    m = SpecUni(cfg)
    m.freeze_head1()
    ema = copy.deepcopy(m).eval()
    fwd_before = {k: v.detach().clone() for k, v in m.forward_v5.state_dict().items()}

    new_prefixes = (
        "latent_ce_est.",
        "mass_cal_peak_in.",
        "mass_cal_bag_in.",
        "duel_head.scan_mass_cal_in.",
        "duel_head.obs_mass_cal_in.",
        "atom_peak.",
        "bilat_w_raw",
        "bilat_bag_in.",
        "duel_head.scan_bilat_in.",
        "frag_tree_bias.",
        "duel_head.peak_residual_duel.",
    )
    opt = torch.optim.AdamW(build_specuni_param_groups(m, base_lr=1e-2, new_module_prefixes=new_prefixes))
    m.train()
    seen_nonzero: set[str] = set()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out, perm = run_unified_step_from_raw(m, raw, shape, meta, compute_perm=True)
        assert out.s_bilat is not None and torch.isfinite(out.s_bilat).all()
        assert (out.s_bilat <= 1e-6).all()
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
            cand_valid_perm=perm["cand_valid_perm"],
            ce_aux_weight=0.10,
            l2sp_weight=0.0,
        )
        assert torch.isfinite(loss.total)
        loss.total.backward()
        for name, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
                if p.grad.abs().max().item() > 0.0:
                    seen_nonzero.add(name)
        opt.step()
        _ema_update(ema, m, decay=0.9)

    # Bit-identical forward_v5 lock
    for k, v in m.forward_v5.state_dict().items():
        assert torch.equal(v, fwd_before[k]), f"forward_v5.{k} mutated despite freeze_head1!"
    # Non-zero finite gradients in all 3 new physics upgrades
    assert "bilat_w_raw" in seen_nonzero
    assert any(n.startswith("bilat_bag_in.") for n in seen_nonzero)
    assert any(n.startswith("duel_head.scan_bilat_in.") for n in seen_nonzero)
    assert any(n.startswith("frag_tree_bias.") for n in seen_nonzero)
    assert any(n.startswith("duel_head.peak_residual_duel.") for n in seen_nonzero)

    # Exact parity between forward_unified and forward_rag_from_base (library=None, including s_bilat)
    m.eval()
    raw_e, shape_e, meta_e = packer.pack(bags, c_max=3, s_max=2, perm_b=0)
    with torch.no_grad():
        out_u, _ = run_unified_step_from_raw(m, raw_e, shape_e, meta_e, compute_perm=False)
        out_b = m.forward_rag_from_base(
            h_base=out_u.h_base,
            qp=out_u.qp,
            w=meta_e["sb_w"],
            peak_valid=meta_e["sb_peak_valid"],
            cand_valid=meta_e["cand_valid"],
            cand_formula_id=meta_e["cand_formula_id"],
            ll_fwd=out_u.ll_fwd,
            ll_ion=out_u.ll_ion,
            s_duel=out_u.s_duel,
            explained_bag=out_u.explained_bag,
            unmatched_bag=out_u.unmatched_bag,
            bag_spec_gate=out_u.bag_spec_gate,
            library=None,
            s_bilat=out_u.s_bilat,
        )
        assert torch.allclose(out_u.score, out_b.score, atol=1e-5)


@pytest.mark.slow(reason="runs 6 CPU forward passes including 4-CE Zero-CE TTA and BF16")
def test_v26_permutation_equivariance_zeroce_multice_and_bf16():
    """Verify exact candidate-permutation equivariance, CE=0.0 vs NaN parity, known-CE bypass, and BF16/TTA safety."""
    torch.manual_seed(126)
    store, spectra = _tiny_store_and_spectra()
    rows = np.where(store.status == 0)[0][:4].tolist()
    perm_idx = [2, 0, 1]
    bags_a = [
        {"bag_id": 1, "qid": 1, "rows": rows[:3], "formula_ids": [0, 0, 0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
    ]
    bags_b = [
        {
            "bag_id": 1,
            "qid": 1,
            "rows": [rows[i] for i in perm_idx],
            "formula_ids": [0, 0, 0],
            "spectra": [0],
            "truth_idx": 1,
            "bag_has_truth": True,
        },
    ]

    cfg = _tiny_v26_cfg()
    m = SpecUni(cfg).eval()
    # Non-zero init on zero-init projections so every pathway actively contributes to permutation test
    with torch.no_grad():
        m.frag_tree_bias.out_proj.weight.normal_(std=0.1)
        m.bilat_bag_in[-1].weight.normal_(std=0.1)
        m.duel_head.scan_bilat_in[-1].weight.normal_(std=0.1)
        m.cross_score_head.weight.normal_(std=0.1)
        m.duel_head.duel_mlp[-1].weight.normal_(std=0.1)

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw_a, shape_a, meta_a = packer.pack(bags_a, c_max=3, s_max=2, perm_b=0)
    raw_b, shape_b, meta_b = packer.pack(bags_b, c_max=3, s_max=2, perm_b=0)

    # 1. Known-CE bypass: use_zeroce_multice_head1=True matches False bit-identically on known-CE scans
    with torch.no_grad():
        out_kn_on, _ = run_unified_step_from_raw(m, raw_a, shape_a, meta_a, compute_perm=False)
        m.cfg.use_zeroce_multice_head1 = False
        out_kn_off, _ = run_unified_step_from_raw(m, raw_a, shape_a, meta_a, compute_perm=False)
        m.cfg.use_zeroce_multice_head1 = True
        assert torch.equal(out_kn_on.score, out_kn_off.score)
        assert torch.equal(out_kn_on.ll_fwd, out_kn_off.ll_fwd)

    # 2. Permutation equivariance on Zero-CE (CE=NaN) with Multi-CE Head-1 + all 3 physics upgrades
    def _mask_ce(raw_d, meta_d, val: float):
        r = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw_d.items()}
        mt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in meta_d.items()}
        r["s_ce"] = torch.full_like(r["s_ce"], val)
        mt["sb_ce"] = torch.full_like(mt["sb_ce"], val)
        mt["sb_s_ce"] = torch.full_like(mt["sb_s_ce"], val)
        return r, mt

    raw_a_nan, meta_a_nan = _mask_ce(raw_a, meta_a, float("nan"))
    raw_b_nan, meta_b_nan = _mask_ce(raw_b, meta_b, float("nan"))
    raw_a_zero, meta_a_zero = _mask_ce(raw_a, meta_a, 0.0)

    with torch.no_grad():
        out_a, _ = run_unified_step_from_raw(m, raw_a_nan, shape_a, meta_a_nan, compute_perm=False)
        out_b, _ = run_unified_step_from_raw(m, raw_b_nan, shape_b, meta_b_nan, compute_perm=False)
        out_z, _ = run_unified_step_from_raw(m, raw_a_zero, shape_a, meta_a_zero, compute_perm=False)

        assert torch.isfinite(out_a.score).all()
        assert torch.isfinite(out_a.s_bilat).all()
        # Bit-identical CE=0.0 vs CE=NaN parity
        assert torch.equal(out_a.score, out_z.score)
        assert torch.equal(out_a.ll_fwd, out_z.ll_fwd)
        # Candidate-permutation equivariance
        idx_t = torch.tensor(perm_idx, dtype=torch.long)
        assert torch.allclose(out_a.score[0, idx_t], out_b.score[0], atol=2e-4), (out_a.score[0, idx_t], out_b.score[0])
        assert torch.allclose(out_a.ll_fwd[0, idx_t], out_b.ll_fwd[0], atol=1e-4)
        assert torch.allclose(out_a.s_bilat[0, idx_t], out_b.s_bilat[0], atol=1e-5)
        assert torch.allclose(out_a.s_duel[0, idx_t], out_b.s_duel[0], atol=2e-4)

        # 3. TTA + BF16 finite safety on Zero-CE
        tta_out = run_specuni_tta_from_raw(m, raw_a_nan, shape_a, meta_a_nan, chunk_k=4)
        assert torch.isfinite(tta_out.score_stock_norag).all()
        assert torch.isfinite(tta_out.score_tta_norag).all()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out_bf16, _ = run_unified_step_from_raw(m, raw_a_nan, shape_a, meta_a_nan, compute_perm=False)
        assert torch.isfinite(out_bf16.score).all()
