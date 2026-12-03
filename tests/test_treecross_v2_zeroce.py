"""Focused unit tests for TreeCross-v2-10xData-ZeroCE (SpecDenoise ABC + NL-PairBias + LatentCE + CE<=0 fix + SwapGuard)."""

from dataclasses import replace

import numpy as np
import torch
from test_treecross import _synthetic_batch, _tiny_cfg

from casmi.specuni.denoise import DenoiseConfig, denoise_scan
from casmi.treecross.losses import compute_treecross_loss
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer, load_warm_start
from casmi.treecross.tta import (
    TreeCrossViewSpec,
    _transform_ce_tensor,
    encode_treecross_molecules,
    evaluate_treecross_view,
)


def _v2_cfg(**overrides) -> TreeCrossConfig:
    base = replace(
        _tiny_cfg(),
        spec_layers=1,
        mol_layers=1,
        p_max=12,
        s_max=4,
        use_tree_bias=False,
        use_yield_head=True,
        use_ssmax=True,
        use_p2a_hit_bias=True,
        use_comparative=True,
        use_peak_comp=True,
        comp_same_formula_only=True,
        use_stepped_flag=True,
        grass_tau=0.01,
        use_dead_scan_veto=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_latent_ce=True,
        denoise_mode="ABC",
    )
    return replace(base, **overrides)


def _batch(cands: int = 4, p_max: int = 12) -> dict[str, torch.Tensor]:
    batch = _synthetic_batch(cands=cands, p_max=p_max)
    for key in ("frag_code", "frag_stat", "frag_atoms"):
        batch[f"perm_{key}"] = batch[key][:2].clone()
    return batch


def test_warm_start_from_v8_phys_is_bit_exact_with_nl_and_latent_ce():
    torch.manual_seed(17)
    base_cfg = _v2_cfg(use_nl_pair_bias=False, use_nl_triangle=False, use_latent_ce=False, denoise_mode="raw")
    v8 = TreeCrossFormer(base_cfg).eval()
    v2 = TreeCrossFormer(_v2_cfg()).eval()
    load_warm_start(v2, v8.state_dict())

    batch = _batch()
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    with torch.no_grad():
        old = v8(batch, cand_formula_id=formula, compute_perm=True)
        new = v2(batch, cand_formula_id=formula, compute_perm=True)
    assert torch.equal(old.score, new.score)
    assert torch.equal(old.score_perm, new.score_perm)
    assert new.ce_hat is not None and torch.isfinite(new.ce_hat).all()


def test_zero_ce_sentinel_bit_exact_invariance_model_and_tta():
    torch.manual_seed(23)
    model = TreeCrossFormer(_v2_cfg(dropout=0.0)).eval()
    with torch.no_grad():
        model.spec.latent_ce_cond.weight.normal_(std=0.05)
        model.spec.scan_latent_dce_bias[-1].weight.normal_(std=0.05)
        model.spec.nl_bias.out_proj.weight.normal_(std=0.05)

    b_nan = _batch()
    b_nan["ce"].fill_(float("nan"))
    b_nan["s_ce"].fill_(float("nan"))

    b_zero = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_nan.items()}
    b_zero["ce"][..., 0] = 0.0
    b_zero["s_ce"][..., 0] = 0.0

    b_neg = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_nan.items()}
    b_neg["ce"][..., 0] = -5.0
    b_neg["s_ce"][..., 0] = -5.0

    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    with torch.no_grad():
        o_nan = model(b_nan, cand_formula_id=formula)
        o_zero = model(b_zero, cand_formula_id=formula)
        o_neg = model(b_neg, cand_formula_id=formula)
    assert torch.equal(o_nan.score, o_zero.score)
    assert torch.equal(o_nan.score, o_neg.score)
    assert torch.equal(o_nan.ce_hat, o_zero.ce_hat)

    # TTA _transform_ce_tensor must also treat CE<=0.0 identically to NaN
    t_nan = _transform_ce_tensor(b_nan["s_ce"], b_nan["s_valid"], ce_mode="fill_nan", ce_value=30.0)
    t_zero = _transform_ce_tensor(b_zero["s_ce"], b_zero["s_valid"], ce_mode="fill_nan", ce_value=30.0)
    t_neg = _transform_ce_tensor(b_neg["s_ce"], b_neg["s_valid"], ce_mode="fill_nan", ce_value=30.0)
    assert torch.equal(torch.isnan(t_nan), torch.isnan(t_zero))
    assert torch.equal(torch.isnan(t_nan), torch.isnan(t_neg))
    assert torch.equal(torch.nan_to_num(t_nan), torch.nan_to_num(t_zero))
    assert torch.equal(torch.nan_to_num(t_nan), torch.nan_to_num(t_neg))


def test_tta_stock_view_matches_native_forward_with_grass_veto_and_latent_ce():
    torch.manual_seed(31)
    model = TreeCrossFormer(_v2_cfg(dropout=0.0)).eval()
    with torch.no_grad():
        model.spec.latent_ce_cond.weight.normal_(std=0.05)
        model.spec.scan_latent_dce_bias[-1].weight.normal_(std=0.05)
        model.spec.nl_bias.out_proj.weight.normal_(std=0.05)

    batch = _batch()
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    with torch.no_grad():
        out = model(batch, cand_formula_id=formula)
        mcache = encode_treecross_molecules(model, batch)
        sc_tta, _, _ = evaluate_treecross_view(
            model, mcache, batch, TreeCrossViewSpec(name="stock"), cand_formula_id=formula
        )
    torch.testing.assert_close(sc_tta, out.score, atol=1e-5, rtol=1e-5)


def test_gradients_through_nl_pair_bias_latent_ce_and_perm_sd_floor():
    torch.manual_seed(42)
    model = TreeCrossFormer(_v2_cfg(dropout=0.0)).train()
    batch = _batch(cands=4, p_max=12)
    # Dropped input CE with known pre-dropout s_ce_true supervises LatentCEEstimator
    batch["s_ce_true"] = batch["s_ce"].clone()
    batch["s_ce_true"][..., 0] = 35.0
    batch["ce"].fill_(float("nan"))
    batch["s_ce"].fill_(float("nan"))
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)

    out = model(batch, cand_formula_id=formula, compute_perm=True, compute_aux=True)
    loss_out = compute_treecross_loss(
        out,
        batch,
        u_groups=2,
        k_mem=2,
        perm_scale_norm=True,
        perm_sd_floor=0.002,
        perm_var_weight=0.015,
        perm_pair_weight=0.55,
        perm_cov_weight=0.35,
        ce_aux_weight=0.10,
    )
    assert loss_out.ce_aux is not None and float(loss_out.ce_aux.item()) > 0.0
    loss_out.total.backward()

    params = dict(model.named_parameters())
    for name in (
        "spec.nl_bias.out_proj.weight",
        "spec.latent_ce_est.0.weight",
        "spec.latent_ce_cond.weight",
        "spec.scan_latent_dce_bias.2.weight",
    ):
        p = params[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"No grad for {name}"


def test_specdenoise_abc_filters_ringing_above_pmz_and_mass_defect():
    cfg = DenoiseConfig.from_mode("ABC")
    pmz = 300.15
    mz = np.array([150.08, 200.10, 299.85, 300.15, 301.15, 180.50], dtype=np.float64)
    w = np.array([0.3, 0.25, 0.15, 0.15, 0.10, 0.05], dtype=np.float32)
    mz_k, w_k, keep = denoise_scan(mz, w, pmz, cfg, charge=1)
    # 299.85 (ringing 0.30 Da), 301.15 (above pmz+0.45), 180.50 (forbidden mass defect) removed
    assert keep.tolist() == [0, 1, 3]
    assert np.isclose(float(w_k.sum()), 1.0, atol=1e-6)
    assert np.allclose(mz_k, [150.08, 200.10, 300.15])
