"""Unit tests for Zero-LightGBM v10 consolidation (s1u_v5 anchor in v8_unify)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    load_bundle,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.plugins import build_plugin_manifest


def _synthetic_slots(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for qid in (10, 20, 30):
        for i in range(12):
            written = i >= 10
            member = i < 8
            rows.append(
                {
                    "qid": qid,
                    "ik14": f"IK{qid:02d}{i:010d}",
                    "smiles": f"C{'C' * (i + 1)}",
                    "formula": "C6H12O6" if i < 9 else "C7H14O6",
                    "member": member,
                    "written": written,
                    "release": float(-i - 1),
                    "s": float(1.0 - 0.1 * i),
                    "s2": float(rng.normal(0.0, 2.0)) if not written else float("nan"),
                    "s1u_v5": float(2.0 - 0.15 * i + rng.normal(0.0, 0.2)) if not written else float("nan"),
                    "specuni_score": float(2.5 - 0.2 * i + rng.normal(0.0, 0.2)) if (not written and i < 6) else float("nan"),
                    "specuni_p_absent": 0.25 if qid == 10 else 0.70,
                    "q": float(rng.normal(0.0, 1.0)),
                    "prior": float(rng.normal(-1.0, 0.5)),
                    "pmi": float(rng.normal(0.5, 0.8)),
                    "f0": float(rng.normal(0.0, 1.0)),
                    "a": float(rng.normal(0.0, 1.0)),
                    "generated": written,
                    "sampled": written,
                    "w_rank": float(i - 9) if written else float("nan"),
                    "in_library": False,
                    "hyp": (not member) or written,
                    "w5_q": float("nan"),
                }
            )
    return pl.DataFrame(rows)


def _sf_weights() -> slotfill.Weights:
    return slotfill.Weights.load(
        Path("/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json")
    )


@pytest.mark.parametrize("specuni_anchor", [False, True])
def test_zero_lgbm_s1u_anchor_invariant_to_legacy_s2(specuni_anchor: bool) -> None:
    """When base_anchor_col='s1u_v5' and anchor_col='s1u_v5', scrambling legacy s2 changes NOTHING."""
    slots_a = _synthetic_slots(seed=42)
    rng = np.random.default_rng(999)
    scrambled_s2 = np.where(slots_a["written"].to_numpy(), np.nan, rng.normal(50.0, 20.0, size=slots_a.height))
    slots_b = slots_a.with_columns(pl.Series("s2", scrambled_s2))

    pm = PurePhysicsModel(engine_cols=("specuni_score",), weights=(1.0,))
    m1 = Arm1WithinFormulaModel(
        w_s2_gap_z=0.5,
        w_c2_lo=0.6,
        w_c2_hi=2.1,
        alpha_q=0.85,
        gate_bias=0.05,
        gate_weights=(0.2, 0.3, 0.3, 0.2),
        w_phys=0.0 if specuni_anchor else 0.45,
        w_w5=0.0,
        extra_plugin_cols=(),
        extra_plugin_weights=(),
        physics_model=pm,
        hyp_f0_extra=0.05,
        hyp_f0_rank_extra=-0.10,
        hyp_phys_weight=0.20,
        w_specuni=0.0,
        hyp_specuni_weight=0.10,
        specuni_anchor=specuni_anchor,
        base_anchor_col="s1u_v5",
    )
    m2 = Arm2CrossChannelInterleave(
        tau_m=1.4,
        gamma_m=0.8,
        tau_h=1.9,
        gamma_h=1.1,
        pi_bias=0.3,
        pi_weights=(1.0, 0.5, 0.4, 0.25, -0.2, 0.45),
        anchor_col="s1u_v5",
    )
    sf_w = _sf_weights()

    mod_a, s1_a, m_a, _ = m1.apply_to_slots(slots_a, sf_w)
    mod_b, s1_b, m_b, _ = m1.apply_to_slots(slots_b, sf_w)
    np.testing.assert_allclose(s1_a, s1_b, rtol=0.0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_a, m_b, rtol=0.0, atol=1e-12, equal_nan=True)

    s2_a, pi_a = m2.score(mod_a, s1_a, m_a)
    s2_b, pi_b = m2.score(mod_b, s1_b, m_b)
    np.testing.assert_allclose(s2_a, s2_b, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pi_a["pi"].to_numpy(), pi_b["pi"].to_numpy(), rtol=0.0, atol=1e-12)


def test_zero_lgbm_bundle_serialization_and_legacy_compat(tmp_path: Path) -> None:
    """Bundle JSON round-trips base_anchor_col/anchor_col and stays compatible with legacy JSONs."""
    pm = PurePhysicsModel(engine_cols=("specuni_score", "s1u_v5"), weights=(0.75, 0.25))
    m1 = Arm1WithinFormulaModel(
        w_s2_gap_z=0.4,
        w_c2_lo=0.5,
        w_c2_hi=2.0,
        alpha_q=0.9,
        gate_bias=0.0,
        gate_weights=(0.2, 0.2, 0.2, 0.2),
        w_phys=0.5,
        w_w5=0.0,
        extra_plugin_cols=(),
        extra_plugin_weights=(),
        physics_model=pm,
        specuni_anchor=True,
        base_anchor_col="s1u_v5",
    )
    m2 = Arm2CrossChannelInterleave(
        tau_m=1.4,
        gamma_m=0.8,
        tau_h=1.9,
        gamma_h=1.1,
        pi_bias=0.3,
        pi_weights=(1.0, 0.5, 0.4, 0.25, -0.2, 0.45),
        anchor_col="s1u_v5",
    )
    p = tmp_path / "bundle.json"
    save_artifact(
        p,
        {
            "version": "v8-unify-v1",
            "pure_physics": pm.to_dict(),
            "arm1_within_formula": m1.to_dict(),
            "arm2_cross_channel": m2.to_dict(),
            "slot_fill_weights": "dummy.json",
        },
    )
    loaded = load_bundle(p)
    assert loaded.arm1_within_formula.base_anchor_col == "s1u_v5"
    assert loaded.arm2_cross_channel.anchor_col == "s1u_v5"
    assert loaded.pure_physics.engine_cols == ("specuni_score", "s1u_v5")

    # Legacy compatibility: dicts without base_anchor_col / anchor_col default to "s2"
    d1 = m1.to_dict()
    d2 = m2.to_dict()
    d1.pop("base_anchor_col")
    d2.pop("anchor_col")
    assert Arm1WithinFormulaModel.from_dict(d1).base_anchor_col == "s2"
    assert Arm2CrossChannelInterleave.from_dict(d2).anchor_col == "s2"

    # End-to-end score_bundle smoke on synthetic slots
    slots = _synthetic_slots(seed=7)
    sc, diag = score_bundle(slots, loaded, _sf_weights(), arm="arm2")
    assert sc.shape == (slots.height,)
    assert np.isfinite(sc).all()
    assert "w_c2_mean" in diag


def test_build_plugin_manifest_s1u(tmp_path: Path) -> None:
    s1u_paths = {k: tmp_path / f"{k}.parquet" for k in ("w1", "h1", "np500", "sg_right", "sg_perm")}
    manifest = build_plugin_manifest(s1u=s1u_paths)
    for k in ("w1", "h1", "np500", "sg_right", "sg_perm"):
        names = [p.name for p in manifest[k]]
        assert "s1u_v5" in names
        plug = [p for p in manifest[k] if p.name == "s1u_v5"][0]
        assert plug.is_pure_physics is True
        assert plug.column_map["s1u_v5"] == "s1u_v5"
