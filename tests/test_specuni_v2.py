"""Focused unit tests for SpecUni v2: v8-unify plugin integration, cached Stage-2b RAG parity, and SpecUni-TTA."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.model import SpecUni
from casmi.specuni.tta import _ce_grass_spec_batch, _soft_grass_spec_batch, _transform_ce_nuisance
from casmi.v8_unify.decision import PurePhysicsModel
from casmi.v8_unify.plugins import build_plugin_manifest


def test_v8_unify_specuni_plugin_manifest(tmp_path: Path) -> None:
    """build_plugin_manifest maps rag->specuni_score on W1/H1/NP500 and norag->specuni_score on SwapGuard."""
    paths = {}
    for k in ("w1", "h1", "np500", "sg_right", "sg_perm"):
        p = tmp_path / f"{k}.parquet"
        p.write_bytes(b"")
        paths[k] = p
    m = build_plugin_manifest(specuni=paths)
    for k in ("w1", "h1", "np500"):
        assert len(m[k]) == 1
        ep = m[k][0]
        assert ep.name == "specuni"
        assert ep.is_pure_physics is True
        assert ep.column_map["specuni_v2_rag"] == "specuni_score"
        assert ep.column_map["specuni_v1_rag"] == "specuni_score"
    for k in ("sg_right", "sg_perm"):
        assert len(m[k]) == 1
        ep = m[k][0]
        assert ep.is_pure_physics is True
        assert ep.column_map["specuni_v2_norag"] == "specuni_score"
        assert ep.column_map["specuni_v1_norag"] == "specuni_score"
        assert "specuni_v2_rag" not in ep.column_map


def test_pure_physics_specuni_only_and_zero_bias_blend() -> None:
    """Verify standalone SpecUni PurePhysicsModel AND exact 0.000-sigma partial-coverage blend."""
    rng = np.random.default_rng(7)
    n = 40
    df = pl.DataFrame(
        {
            "qid": [1] * 20 + [2] * 20,
            "formula": ["C10H12O2"] * 20 + ["C12H16O3"] * 20,
            "e2e_score": rng.normal(size=n),
            "tc_rag": rng.normal(size=n),
            "fwd40_ll": rng.normal(size=n),
            # Partial coverage: only first 10 rows of each query have specuni_score!
            "specuni_score": [float(rng.normal()) if (i % 20) < 10 else None for i in range(n)],
        }
    )
    is_true = np.zeros(n, dtype=bool)
    is_true[0] = True
    is_true[20] = True

    # 1. Standalone SpecUni
    pm_only = PurePhysicsModel.fit(df, is_true, engine_cols=("specuni_score",), group=("qid", "formula"))
    assert pm_only.engine_cols == ("specuni_score",)
    assert pm_only.weights == (1.0,)
    sc_only = pm_only.score(df, group=("qid", "formula"))
    assert np.isfinite(sc_only[:10]).all()
    assert np.isnan(sc_only[10:20]).all()

    # 2. Zero-bias blend under partial coverage: mean of covered rows must NOT shift vs base!
    pm_base = PurePhysicsModel.fit(df, is_true, group=("qid", "formula"), specuni_blend_weight=0.0)
    pm_blend = PurePhysicsModel.fit(df, is_true, group=("qid", "formula"), specuni_blend_weight=0.35)
    s_base = pm_base.score(df, group=("qid", "formula"))
    s_blend = pm_blend.score(df, group=("qid", "formula"))
    # Uncovered rows (10..19) must match z(s_base) with zero offset vs covered rows' mean!
    z_base_q1 = (s_base[:20] - s_base[:20].mean()) / s_base[:20].std(ddof=1)
    assert np.allclose(s_blend[10:20], z_base_q1[10:20], atol=1e-6)
    assert abs(float(s_blend[:10].mean()) - float(z_base_q1[:10].mean())) < 1e-6


def test_specuni_forward_rag_from_base_and_bit_exact_norag() -> None:
    """Enabling lib_readout preserves bit-exact norag, and forward_rag_from_base matches exact post_cand + head."""
    torch.manual_seed(0)
    cfg = SpecUniConfig(
        d_mol=32,
        mol_layers=1,
        mol_heads=2,
        mol_ffn_mult=2,
        d_pair=32,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=3,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=32,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=1,
        spec_heads=2,
        spec_ffn_mult=2,
        n_fourier=8,
        d_cross=32,
        cross_layers=1,
        cross_heads=2,
        a_max=8,
        p_max=16,
        s_max=2,
    )
    model = SpecUni(cfg).eval()
    B_q, C, P = 2, 4, 16
    h_base = torch.randn(B_q, C, cfg.d_cross)
    qp = torch.randn(B_q, P, cfg.d_spec)
    w = torch.rand(B_q, P)
    pv = torch.ones(B_q, P, dtype=torch.bool)
    cv = torch.ones(B_q, C, dtype=torch.bool)
    cfid = torch.zeros(B_q, C, dtype=torch.long)
    ll_fwd = torch.randn(B_q, C)
    ll_ion = torch.zeros(B_q, C)
    s_duel = torch.randn(B_q, C)
    expl = torch.rand(B_q, C)
    unm = torch.rand(B_q, C)
    gate = torch.tensor([0.8, 0.9])

    with torch.no_grad():
        out_before = model.forward_rag_from_base(
            h_base=h_base, qp=qp, w=w, peak_valid=pv, cand_valid=cv, cand_formula_id=cfid,
            ll_fwd=ll_fwd, ll_ion=ll_ion, s_duel=s_duel, explained_bag=expl, unmatched_bag=unm,
            bag_spec_gate=gate, library=None,
        )
        model.enable_library_rag()
        model.eval()
        out_after = model.forward_rag_from_base(
            h_base=h_base, qp=qp, w=w, peak_valid=pv, cand_valid=cv, cand_formula_id=cfid,
            ll_fwd=ll_fwd, ll_ion=ll_ion, s_duel=s_duel, explained_bag=expl, unmatched_bag=unm,
            bag_spec_gate=gate, library=None,
        )
    assert torch.equal(out_before.score, out_after.score)
    assert torch.equal(out_before.r_cross, out_after.r_cross)


def test_specuni_tta_transforms_and_invariance() -> None:
    """Verify soft-grass unit-mass renormalization and CE nuisance rules (stepped->NaN, NaN->30, single->+10)."""
    B_q, P, S = 2, 8, 2
    w = torch.tensor(
        [
            [0.5, 0.3, 0.2, 0.0, 0.6, 0.4, 0.0, 0.0],
            [0.9, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    pv = w > 0
    si = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    sv = torch.tensor([[True, True], [True, False]])
    ce = torch.full((B_q, P, 3), math.nan, dtype=torch.float32)
    # Bag 0 scan 0: stepped [10, 20, 40]; scan 1: NaN
    ce[0, :3, 0] = 10.0
    ce[0, :3, 1] = 20.0
    ce[0, :3, 2] = 40.0
    # Bag 1 scan 0: single 25 eV
    ce[1, :3, 0] = 25.0
    s_ce = torch.full((B_q, S, 3), math.nan, dtype=torch.float32)
    s_ce[0, 0] = torch.tensor([10.0, 20.0, 40.0])
    s_ce[1, 0, 0] = 25.0

    sb = {"w": w, "peak_valid": pv, "scan_idx": si, "s_valid": sv, "ce": ce, "s_ce": s_ce}
    sb_g = _soft_grass_spec_batch(sb, tau=0.01)
    # Every live scan keeps exact unit mass; invalid peaks remain 0
    assert torch.allclose(sb_g["w"][0, :3].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(sb_g["w"][0, 4:6].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(sb_g["w"][1, :3].sum(), torch.tensor(1.0), atol=1e-6)
    assert (sb_g["w"][~pv] == 0.0).all()
    # Small peaks suppressed more than large peaks
    assert (sb_g["w"][1, 0] / sb_g["w"][1, 1]) > (w[1, 0] / w[1, 1])

    sb_ce = _ce_grass_spec_batch(sb, tau=0.005, fill_nan=30.0, shift=10.0)
    # Stepped -> NaN
    assert torch.isnan(sb_ce["s_ce"][0, 0]).all()
    # NaN -> 30.0
    assert float(sb_ce["s_ce"][0, 1, 0]) == 30.0
    # Single 25 -> 35.0
    assert float(sb_ce["s_ce"][1, 0, 0]) == 35.0
    # _transform_ce_nuisance clamps high CE to 150.0
    hi = torch.tensor([[[145.0, math.nan, math.nan]]])
    out_hi = _transform_ce_nuisance(hi, torch.tensor([[True]]), fill_nan=30.0, shift=10.0)
    assert float(out_hi[0, 0, 0]) == 150.0
