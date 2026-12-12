"""Focused unit tests for v8.1 Super-Ensemble plugin hooks (TreeCross-v8-phys, SpecDuel v5, E2E v11.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    PurePhysicsModel,
    add_bilat_forward_column,
    z_within_group,
)
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import apply_plugins


def test_centered_z_upgrade_exact_replace_blend_and_zero_partial_bias() -> None:
    df = pl.DataFrame(
        {
            "qid": [1] * 6,
            "formula": ["C10H12O2"] * 6,
            "tc_rag": [10.0, 8.0, 6.0, 2.0, 1.0, 0.0],
            "tc_v8_phys_rag": [2.0, 5.0, 4.0, 3.0, 1.0, 0.0],
        }
    )
    z_base = z_within_group(df, "tc_rag", group=("qid", "formula"), clip_val=4.5)
    z_new = z_within_group(df, "tc_v8_phys_rag", group=("qid", "formula"), clip_val=4.5)

    # Full coverage: weight=1.0 -> exact replacement; weight=0.5 -> exact 50/50 blend
    rep = add_bilat_forward_column(df, group=("qid", "formula"), tc_v8_phys_weight=1.0)
    b50 = add_bilat_forward_column(df, group=("qid", "formula"), tc_v8_phys_weight=0.5)
    np.testing.assert_allclose(rep["tc_rag"].to_numpy(), z_new, atol=1e-12)
    np.testing.assert_allclose(b50["tc_rag"].to_numpy(), 0.5 * z_base + 0.5 * z_new, atol=1e-12)

    # Partial coverage (only top-3 rows scored by tc_v8_phys): exact 0.000-sigma mean shift on covered subset
    df_part = df.with_columns(
        pl.Series("tc_v8_phys_rag", [2.0, 5.0, 4.0, None, None, None], dtype=pl.Float64)
    )
    part = add_bilat_forward_column(df_part, group=("qid", "formula"), tc_v8_phys_weight=1.0)
    out = part["tc_rag"].to_numpy()
    np.testing.assert_allclose(out[:3].mean(), z_base[:3].mean(), atol=1e-12)
    np.testing.assert_allclose(out[3:], z_base[3:], atol=1e-12)
    # Within the covered subset, ordering matches tc_v8_phys_rag ([5.0, 4.0, 2.0] -> idx 1 > 2 > 0)
    assert out[1] > out[2] > out[0]


def test_treecross_v8_phys_swapguard_norag_mapping(tmp_path: Path) -> None:
    sg_p = tmp_path / "sg_right.parquet"
    pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["A", "B", "C"],
            "tc_v8_phys_norag": [0.1, 0.9, 0.5],
            "tc_v8_phys_bi": [0.2, 0.8, 0.4],
        }
    ).write_parquet(sg_p)

    manifest = build_plugin_manifest(treecross_v8_phys={"sg_right": sg_p})
    assert len(manifest["sg_right"]) == 1
    slots = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["A", "B", "C"],
            "e2e_score": [0.0, 0.0, 0.0],
            "tc_rag": [0.9, 0.1, 0.5],
            "fwd40_ll": [0.0, 0.0, 0.0],
        }
    )
    attached_df, attached = apply_plugins(slots, manifest["sg_right"])
    assert "treecross_v8_phys" in attached
    assert "tc_v8_phys_rag" in attached_df.columns
    np.testing.assert_allclose(attached_df["tc_v8_phys_rag"].to_numpy(), [0.1, 0.9, 0.5])

    # With tc_v8_phys_weight=1.0, PurePhysicsModel follows tc_v8_phys_norag (B > C > A)
    pm = PurePhysicsModel(
        engine_cols=("tc_rag",),
        weights=(1.0,),
        tc_v8_phys_weight=1.0,
    )
    sc = pm.score(attached_df, group=("qid",))
    assert sc[1] > sc[2] > sc[0]


def test_specduel_phys_resid_preserves_gate_and_zero_partial_bias() -> None:
    # Two queries: qid=1 has high bag_spec_gate (right spectrum), qid=2 has 10x smaller amplitude (foreign/perm)
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 2, 2, 2, 2],
            "e2e_score": [0.0] * 8,
            "tc_rag": [0.0] * 8,
            "fwd40_ll": [0.0] * 8,
            "sd_sg_specduel": [2.0, 1.0, 0.0, None, 0.2, 0.1, 0.0, None],
            "sd_sg_ll": [1.0, 1.0, 1.0, None, 0.1, 0.1, 0.1, None],
        }
    )
    pm = PurePhysicsModel(
        engine_cols=("e2e_score",),
        weights=(1.0,),
        w_specduel_resid=0.5,
    )
    sc = pm.score(df, group=("qid",))
    # Unscored rows get exact 0.0 shift; covered rows have exact zero mean shift
    np.testing.assert_allclose(sc[3], 0.0, atol=1e-12)
    np.testing.assert_allclose(sc[7], 0.0, atol=1e-12)
    np.testing.assert_allclose(sc[:3].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(sc[4:7].mean(), 0.0, atol=1e-12)
    # Gate amplitude is preserved (10x ratio between qid=1 and qid=2, NOT washed out by std division!)
    np.testing.assert_allclose(sc[0] / sc[4], 10.0, atol=1e-12)


def test_specduel_arm1_native_resid_and_copeland_no_s2_subtraction() -> None:
    listed = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "formula": ["C8H10N4O2"] * 4,
            "s2": [4.0, 2.0, 1.0, 0.0],
            "q": [1.0, 0.5, 0.0, -0.5],
            "pmi": [1.0, 0.5, 0.0, -0.5],
            "e2e_score": [1.0, 1.0, 1.0, 1.0],
            "tc_rag": [1.0, 1.0, 1.0, 1.0],
            "fwd40_ll": [1.0, 1.0, 1.0, 1.0],
            "sd_neural_resid": [-0.5, 0.5, None, None],
            "sd_copeland": [-1.0, 1.0, None, None],
        }
    )
    pm = PurePhysicsModel(engine_cols=("e2e_score",), weights=(1.0,))
    m_nr = Arm1WithinFormulaModel(
        0.0, 0.0, 0.0, 1.0, 0.0, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0,
        ("sd_neural_resid",), (1.0,), pm,
    )
    d_nr = m_nr._design_listed(listed)
    # Native centered residual: [-0.5, +0.5, 0.0, 0.0] (no z_s2 subtraction, no std division)
    np.testing.assert_allclose(d_nr["P_extra"][:, 0], [-0.5, 0.5, 0.0, 0.0], atol=1e-12)

    m_cop = Arm1WithinFormulaModel(
        0.0, 0.0, 0.0, 1.0, 0.0, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0,
        ("sd_copeland",), (1.0,), pm,
    )
    d_cop = m_cop._design_listed(listed)
    # Standardized copeland on finite rows, 0.0 on unscored rows
    assert d_cop["P_extra"][1, 0] > 0.0 > d_cop["P_extra"][0, 0]
    np.testing.assert_allclose(d_cop["P_extra"][2:, 0], [0.0, 0.0], atol=1e-12)


def test_e2e_v11_dropin_and_legacy_bundle_backward_compat(tmp_path: Path) -> None:
    p = tmp_path / "w1.parquet"
    pl.DataFrame(
        {"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "e2e_v11_score": [0.1, 0.5, 0.9]}
    ).write_parquet(p)
    manifest = build_plugin_manifest(e2e_v11={"w1": p})
    slots = pl.DataFrame(
        {"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "e2e_score": [0.9, 0.5, 0.1]}
    )
    df, attached = apply_plugins(slots, manifest["w1"])
    assert "e2e_v11" in attached
    pm = PurePhysicsModel(engine_cols=("e2e_score",), weights=(1.0,), e2e_v11_weight=1.0)
    sc = pm.score(df, group=("qid",))
    assert sc[2] > sc[1] > sc[0]

    # Legacy v8-release PurePhysicsModel dict loads cleanly with 0.0 defaults
    legacy = PurePhysicsModel.from_dict(
        {
            "engine_cols": ["e2e_score", "tc_rag", "fwd_family"],
            "weights": [0.38, 0.16, 0.46],
            "alpha_bilat": 1.0,
            "w_neg_unm": 0.0,
            "pct_mix": 0.0,
            "include_fwd5_in_family": False,
        }
    )
    assert legacy.tc_v8_phys_weight == 0.0
    assert legacy.e2e_v11_weight == 0.0
    assert legacy.w_specduel_resid == 0.0


def test_specduel_multi_lane_paths_and_forbidden_guard(tmp_path: Path) -> None:
    l0 = tmp_path / "lane-0-finalist-scores.parquet"
    l1 = tmp_path / "lane-1-finalist-scores.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "neural_resid": [0.4]}).write_parquet(l0)
    pl.DataFrame({"qid": [2], "ik14": ["B"], "neural_resid": [-0.3]}).write_parquet(l1)
    manifest = build_plugin_manifest(specduel_v5={"w1": (l0, l1)}, specduel_mode="phys_resid")
    assert manifest["w1"][0].paths == (l0, l1)
    slots = pl.DataFrame({"qid": [1, 2], "ik14": ["A", "B"]})
    out, _ = apply_plugins(slots, manifest["w1"])
    np.testing.assert_allclose(out["sd_phys_resid"].to_numpy(), [0.4, -0.3])

    with pytest.raises(ValueError, match="forbidden"):
        assert_no_forbidden_features(["qid", "pc_sids"], context="v81-test")
