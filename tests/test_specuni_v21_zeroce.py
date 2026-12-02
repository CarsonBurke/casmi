"""Unit tests for SpecUni v21-zeroce-peakduel.

Verifies that combining:
  - `--init-head1-only --freeze-head1` (frozen Head-1 `forward_v5`)
  - `--use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10`
  - `--use-mass-self-cal`
  - `--use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel`
keeps `forward_v5` 100% bit-identical in both model and EMA, flows finite nonzero gradients
into `latent_ce_est`, `mass_cal_*`, `atom_peak`, `peak_duel`, `cross_layers`, and `duel_head`,
and handles 100% `CE = NaN` (Zero-CE eval) cleanly with 0 NaNs.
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


def test_v21_frozen_head1_latent_ce_masscal_peakduel_grads_and_zero_ce(tmp_path):
    """Frozen Head-1 stays bit-identical while latent_ce, mass_cal, atom_peak, peak_duel, cross_layers, duel_head all train cleanly and handle CE=NaN with 0 NaNs."""
    torch.manual_seed(17)
    src_cfg = _tiny_cfg(use_latent_ce=False, use_mass_self_cal=False, use_atom_peak=False, use_peak_duel=False)
    src_model = SpecUni(src_cfg)
    src_fwd_snap = {k: v.detach().clone() for k, v in src_model.forward_v5.state_dict().items()}
    ckpt_path = tmp_path / "data10x_v1_like.pt"
    torch.save({"model": src_model.state_dict()}, ckpt_path)

    torch.manual_seed(42)
    v21_cfg = _tiny_cfg(
        use_latent_ce=True,
        ce_drop_prob=0.45,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        use_atom_peak=True,
        atom_peak_dim=16,
        atom_peak_heads=2,
        atom_peak_gate_init=0.05,
        use_peak_duel=True,
        peak_duel_dim=16,
    )
    model = SpecUni(v21_cfg)
    n_loaded = model.load_head1_from_specuni_ckpt(ckpt_path)
    assert n_loaded == len(src_fwd_snap)
    ema = copy.deepcopy(model).eval()
    n_frozen = model.freeze_head1()
    assert n_frozen > 0
    assert all(not p.requires_grad for p in model.forward_v5.parameters())
    assert model.latent_ce_est is not None
    assert all(p.requires_grad for p in model.latent_ce_est.parameters())

    new_prefixes = (
        "latent_ce_est.",
        "mass_cal_peak_in.",
        "mass_cal_bag_in.",
        "duel_head.scan_mass_cal_in.",
        "duel_head.obs_mass_cal_in.",
        "atom_peak.",
        "duel_head.peak_duel.",
    )
    pgs = build_specuni_param_groups(model, base_lr=1e-2, new_module_prefixes=new_prefixes)
    opt = torch.optim.AdamW(pgs)

    store, spectra = _tiny_store_and_spectra()
    packer = FastBagPacker(store, spectra, p_max=v21_cfg.p_max)
    bags = [
        {"bag_id": 1, "qid": 1, "rows": [0, 1, 2], "formula_ids": [0, 0, 0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": [1, 2, 3], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)

    # Snapshot initial weights of all trainable target modules
    snaps = {
        "latent_ce_est": {k: v.detach().clone() for k, v in model.latent_ce_est.state_dict().items()},
        "mass_cal_peak_in": {k: v.detach().clone() for k, v in model.mass_cal_peak_in.state_dict().items()},
        "mass_cal_bag_in": {k: v.detach().clone() for k, v in model.mass_cal_bag_in.state_dict().items()},
        "duel_scan_mass_cal": {k: v.detach().clone() for k, v in model.duel_head.scan_mass_cal_in.state_dict().items()},
        "duel_obs_mass_cal": {k: v.detach().clone() for k, v in model.duel_head.obs_mass_cal_in.state_dict().items()},
        "atom_peak": {k: v.detach().clone() for k, v in model.atom_peak.state_dict().items()},
        "peak_duel": {k: v.detach().clone() for k, v in model.duel_head.peak_duel.state_dict().items()},
        "cross_layers": {k: v.detach().clone() for k, v in model.cross_layers.state_dict().items()},
        "duel_head": {k: v.detach().clone() for k, v in model.duel_head.state_dict().items()},
    }

    # Run 3 training steps (with ce_drop_prob=1.0 on step 0 so latent_ce_est definitely receives both ll_fwd & ce_aux grads!)
    model.train()
    ema_cache = None
    for step_i in range(3):
        model.cfg.ce_drop_prob = 1.0 if step_i == 0 else 0.45
        opt.zero_grad(set_to_none=True)
        out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
        assert out.ce_hat is not None and torch.isfinite(out.ce_hat).all()
        assert torch.isfinite(out.score).all()
        assert torch.isfinite(out.ll_fwd).all()
        assert torch.isfinite(out.r_cross).all()
        assert torch.isfinite(out.s_duel).all()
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
            ce_aux_weight=0.10,
        )
        assert torch.isfinite(loss_out.total)
        assert loss_out.l_ce_aux is not None and torch.isfinite(loss_out.l_ce_aux)
        loss_out.total.backward()

        # Verify all trainable grads are finite and forward_v5 has ZERO grads
        for name, p in model.named_parameters():
            if name.startswith("forward_v5."):
                assert p.grad is None, f"Frozen param {name} unexpectedly received a gradient!"
            elif p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

        opt.step()
        ema_cache = _ema_update(ema, model, decay=0.9, _cache=ema_cache)

    # 1. forward_v5 is 100% bit-identical in both model and EMA
    for k, ref in src_fwd_snap.items():
        assert torch.equal(model.forward_v5.state_dict()[k], ref), f"model.forward_v5.{k} drifted!"
        assert torch.equal(ema.forward_v5.state_dict()[k], ref), f"ema.forward_v5.{k} drifted!"

    # 2. All target modules received gradients and updated
    modules = {
        "latent_ce_est": model.latent_ce_est,
        "mass_cal_peak_in": model.mass_cal_peak_in,
        "mass_cal_bag_in": model.mass_cal_bag_in,
        "duel_scan_mass_cal": model.duel_head.scan_mass_cal_in,
        "duel_obs_mass_cal": model.duel_head.obs_mass_cal_in,
        "atom_peak": model.atom_peak,
        "peak_duel": model.duel_head.peak_duel,
        "cross_layers": model.cross_layers,
        "duel_head": model.duel_head,
    }
    for mname, mod in modules.items():
        changed = any(not torch.equal(mod.state_dict()[k], ref) for k, ref in snaps[mname].items())
        assert changed, f"Module {mname} did not update during training!"

    # 3. Eval mode with 100% CE = NaN (Zero-CE diagnostic path): 0 NaNs in every output
    model.eval()
    raw_zero = dict(raw)
    raw_zero["s_ce"] = torch.full_like(raw_zero["s_ce"], float("nan"))
    meta_zero = dict(meta)
    for k in ("sb_s_ce", "sb_ce"):
        if k in meta_zero:
            meta_zero[k] = torch.full_like(meta_zero[k], float("nan"))
    with torch.no_grad():
        out_z, _ = run_unified_step_from_raw(model, raw_zero, shape, meta_zero, compute_perm=False)
    for fname in ("score", "ll_fwd", "r_cross", "s_duel", "ce_hat"):
        val = getattr(out_z, fname)
        assert val is not None and torch.isfinite(val).all(), f"Zero-CE eval produced non-finite {fname}"
    if out_z.p_absent is not None:
        assert torch.isfinite(out_z.p_absent).all(), "Zero-CE eval produced non-finite p_absent"


@pytest.mark.parametrize(
    "variant,extra_cfg",
    [
        (
            "v21-zeroce-peakduel",
            dict(
                use_latent_ce=True,
                ce_drop_prob=0.45,
                ce_aux_weight=0.10,
                use_mass_self_cal=True,
                use_atom_peak=True,
                atom_peak_gate_init=0.05,
                use_peak_duel=True,
            ),
        ),
        (
            "v19-peakduel-s3",
            dict(
                use_latent_ce=False,
                use_mass_self_cal=False,
                use_atom_peak=True,
                atom_peak_gate_init=0.05,
                use_peak_duel=True,
            ),
        ),
    ],
)
def test_zero_ce_sentinel_bit_identical_to_nan(variant: str, extra_cfg: dict) -> None:
    """Numeric CE <= 0.0 (missing-CE sentinel) must produce bit-identical SpecUni outputs to CE = NaN."""
    torch.manual_seed(17)
    store, spectra = _tiny_store_and_spectra()
    cfg = _tiny_cfg(**extra_cfg)
    model = SpecUni(cfg)
    model.eval()

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    bags = [
        {"bag_id": 1, "qid": 1, "rows": [0, 1, 2], "formula_ids": [0, 0, 0], "spectra": [0, 1], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": [1, 2, 3], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=0)

    def _with_ce(fill_fn):
        r = dict(raw)
        r["s_ce"] = fill_fn(raw["s_ce"])
        m = dict(meta)
        for k in ("sb_s_ce", "sb_ce"):
            if k in m:
                m[k] = fill_fn(m[k])
        return r, m

    def _fill_const(t: torch.Tensor, val: float) -> torch.Tensor:
        return torch.full_like(t, val)

    def _fill_mixed(t: torch.Tensor, sentinel: float) -> torch.Tensor:
        out = torch.full_like(t, float("nan"))
        out[..., 0] = 20.0
        if out.shape[-1] > 1:
            out[..., 1] = sentinel
        return out

    r_nan, m_nan = _with_ce(lambda t: _fill_const(t, float("nan")))
    r_zero, m_zero = _with_ce(lambda t: _fill_const(t, 0.0))
    r_neg, m_neg = _with_ce(lambda t: _fill_const(t, -5.0))
    r_mix_nan, m_mix_nan = _with_ce(lambda t: _fill_mixed(t, float("nan")))
    r_mix_zero, m_mix_zero = _with_ce(lambda t: _fill_mixed(t, 0.0))

    with torch.no_grad():
        out_nan, _ = run_unified_step_from_raw(model, r_nan, shape, m_nan, compute_perm=False)
        out_zero, _ = run_unified_step_from_raw(model, r_zero, shape, m_zero, compute_perm=False)
        out_neg, _ = run_unified_step_from_raw(model, r_neg, shape, m_neg, compute_perm=False)
        out_mix_nan, _ = run_unified_step_from_raw(model, r_mix_nan, shape, m_mix_nan, compute_perm=False)
        out_mix_zero, _ = run_unified_step_from_raw(model, r_mix_zero, shape, m_mix_zero, compute_perm=False)

    fields = ("score", "ll_fwd", "ll_ion", "r_cross", "s_duel", "h_base", "qp", "bag_spec_gate")
    for fname in fields:
        t_nan = getattr(out_nan, fname)
        t_zero = getattr(out_zero, fname)
        t_neg = getattr(out_neg, fname)
        assert torch.isfinite(t_nan).all(), f"{variant}: non-finite NaN-CE {fname}"
        assert torch.equal(t_zero, t_nan), f"{variant}: CE=0.0 != CE=NaN in {fname}"
        assert torch.equal(t_neg, t_nan), f"{variant}: CE=-5.0 != CE=NaN in {fname}"
        assert torch.equal(
            getattr(out_mix_zero, fname), getattr(out_mix_nan, fname)
        ), f"{variant}: mixed [20.0, 0.0] != [20.0, NaN] in {fname}"

