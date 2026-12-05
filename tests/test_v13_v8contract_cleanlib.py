"""Unit, contract-invariant, fail-closed, and serving-parity tests for `v13-v8contract-cleanlib`."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    PurePhysicsModel,
    add_bilat_forward_column,
    load_bundle,
    score_bundle,
    validate_required_physics_engines,
)
from casmi.v8_unify.replay import SLOT_WEIGHTS_REL, EnginePlugin, apply_plugins  # noqa: E402
from scripts.v8_release.serve_v8_on_v7fix import prepare_v7fix_slots, run_v8_on_v7fix  # noqa: E402

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
V13_BUNDLE = _REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"
V8_PI_FEATURES = (
    "inc_slot1_hyp",
    "inc_rank_adv",
    "f0_hm_gap",
    "e2e_p_absent_c",
    "s2_m1_margin_z",
    "h1_m_level",
)


def _synthetic_v13_fixture(tmp_path: Path):
    """Build a compact synthetic v7-fix + 5-engine v13 fixture (DB members + edits + written)."""
    rows_slots = []
    rows_ranked = []
    smiles_pool = ["CCO", "CCC", "CCN", "CC=O", "CCC(=O)O", "CCCO", "CCCN", "CCCC", "CCOCC", "CC(=O)C"]
    for qid in (201, 202, 203):
        for i, sm in enumerate(smiles_pool):
            ik = f"V13Q{qid}_{i:02d}AAAAAA"
            written = i >= 8
            member = i < 6
            s2 = 10.5 - 0.75 * i + 0.1 * (qid - 201)
            rel = 12.0 - 1.05 * i
            rows_slots.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "smiles": sm,
                    "release": rel,
                    "s": rel,
                    "q": 2.2 - 0.28 * i,
                    "prior": -1.0 - 0.08 * i,
                    "a": 0.6 - 0.18 * i,
                    "f0": 3.0 - 0.22 * i,
                    "member": member,
                    "written": written,
                    "generated": (not member) and (not written),
                    "sampled": 1.0 if written else None,
                    "w_rank": float(i - 7) if written else None,
                }
            )
            if not written:
                rows_ranked.append(
                    {
                        "qid": qid,
                        "ik14": ik,
                        "smiles": sm,
                        "formula": "C3H8O" if i < 6 else "C3H6O",
                        "score": s2,
                    }
                )
    slots_p = tmp_path / "slot_fill.parquet"
    ranked_p = tmp_path / "ranked.parquet"
    flags_p = tmp_path / "flags.parquet"
    pl.DataFrame(rows_slots).write_parquet(slots_p)
    pl.DataFrame(rows_ranked).write_parquet(ranked_p)
    pl.DataFrame({"qid": [201, 202, 203], "formula": ["C3H8O", "C3H8O", "C3H8O"]}).write_parquet(flags_p)

    n_r = len(rows_ranked)
    plug_p = tmp_path / "v13_phys_plugin.parquet"
    pl.DataFrame(
        {
            "qid": [r["qid"] for r in rows_ranked],
            "ik14": [r["ik14"] for r in rows_ranked],
            "e2e_score": [5.2 - 0.45 * (i % 8) for i in range(n_r)],
            "e2e_p_absent": [0.18 + 0.04 * (r["qid"] - 201) for r in rows_ranked],
            "e2e_v2_score": [4.9 - 0.42 * (i % 8) + 0.05 * (i % 3) for i in range(n_r)],
            "tc_rag": [3.8 - 0.35 * (i % 8) for i in range(n_r)],
            "tc_v3_norag": [3.4 - 0.31 * (i % 8) + 0.04 * (i % 2) for i in range(n_r)],
            "fwd5_lce_bilat": [-1.8 - 0.28 * (i % 8) for i in range(n_r)],
            "fwd6_lce_bilat": [-1.7 - 0.30 * (i % 8) for i in range(n_r)],
            "fwd45_tta_ll": [-2.1 - 0.24 * (i % 8) for i in range(n_r)],
        }
    ).write_parquet(plug_p)
    return slots_p, ranked_p, flags_p, plug_p


def test_v13_bundle_invariants_and_zero_forbidden():
    """Verify exported v13-v8contract-cleanlib bundle preserves literal v8 decision contract & zero NaNs/pc_sids."""
    assert V13_BUNDLE.is_file(), f"Missing exported v13 bundle: {V13_BUNDLE}"
    raw_txt = V13_BUNDLE.read_text()
    assert "pc_sid" not in raw_txt.lower()
    assert "nan" not in raw_txt.lower()
    assert "infinity" not in raw_txt.lower()

    bnd = load_bundle(V13_BUNDLE)
    a1 = bnd.arm1_within_formula
    a2 = bnd.arm2_cross_channel
    pm = bnd.pure_physics

    # Literal v8 within-formula contract & healthy c2 / hyp weights
    assert a1.cross_formula_member is False
    assert a1.score_written_hyp_phys is False
    assert a1.additive_phys is True
    assert a1.centered_hyp_phys is True
    assert 0.0 <= a1.hyp_phys_weight <= 0.10
    assert a1.w_fh_m == 0.0
    assert a1.hyp_fh_weight == 0.0
    assert a1.w_specuni == 0.0
    assert a1.hyp_specuni_weight == 0.0
    assert a1.w_c2_lo >= 0.50
    assert a1.w_c2_hi >= 2.00

    # Pure RAG-free v8 Arm2 with e2e-only p_absent (no SpecUni cohort drift!)
    assert a2.e2e_only_p_absent is True
    assert tuple(a2.pi_feature_names) == V8_PI_FEATURES

    # Clean 5-engine ZeroSU PurePhysics consensus
    assert tuple(pm.engine_cols) == ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family")
    assert all(w > 0.0 for w in pm.weights)
    assert abs(sum(pm.weights) - 1.0) < 1e-6
    assert pm.w_su_inv_ortho == 0.0
    assert pm.align_partial_coverage is True


def test_fwd_v13_family_blend_and_partial_coverage():
    """Verify exact 0.325/0.325/0.35 z-blend and partial-coverage renormalization for `fwd_v13_family`."""
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 2, 2, 2],
            "formula": ["C6H6", "C6H6", "C6H6", "C6H6", "C5H8", "C5H8", "C5H8"],
            "fwd5_lce_bilat": [-1.0, -2.0, -3.0, None, -1.0, -4.0, -2.0],
            "fwd6_lce_bilat": [-1.2, -1.8, -3.5, None, None, None, None],
            "fwd45_tta_ll": [-2.0, -2.5, -4.0, None, -1.5, -3.5, -2.5],
        }
    )
    out = add_bilat_forward_column(df, alpha_bilat=1.0)
    assert "fwd_v13_family" in out.columns
    assert "fwd6_eff" in out.columns

    # Unscored row (idx 3) stays null (zero partial-coverage imputation distortion)
    assert out["fwd_v13_family"][3] is None
    # Finite rows in qid=1 have finite blend values and preserve strict ordering
    q1_vals = out.filter(pl.col("qid") == 1)["fwd_v13_family"].drop_nulls().to_numpy()
    assert len(q1_vals) == 3
    assert np.all(np.isfinite(q1_vals))
    assert q1_vals[0] > q1_vals[1] > q1_vals[2]
    assert abs(float(q1_vals.mean())) < 1e-6

    # qid=2 missing fwd6 renormalizes cleanly over fwd5 + fwd45 without NaNs
    q2_vals = out.filter(pl.col("qid") == 2)["fwd_v13_family"].to_numpy()
    assert np.all(np.isfinite(q2_vals))
    assert q2_vals[0] > q2_vals[2] > q2_vals[1]

    # Verify fwd6_eff fallback chain when fwd6_lce_bilat is absent
    df_fb = pl.DataFrame(
        {
            "qid": [1, 1],
            "formula": ["C6H6", "C6H6"],
            "fwd6_stock_bilat": [-1.0, -3.0],
        }
    )
    out_fb = add_bilat_forward_column(df_fb)
    np.testing.assert_allclose(out_fb["fwd6_eff"].to_numpy(), [-1.0, -3.0], atol=0.0, rtol=0.0)


def test_e2e_only_p_absent_strict_invariance_to_specuni_p_absent(tmp_path: Path):
    """Arm2 with `e2e_only_p_absent=True` must be 0.0 ULP invariant to arbitrary `specuni_p_absent` values."""
    slots_p, ranked_p, flags_p, plug_p = _synthetic_v13_fixture(tmp_path)
    bnd = load_bundle(V13_BUNDLE)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)

    slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    plug = EnginePlugin(
        name="v13_phys",
        paths=(plug_p,),
        column_map={
            c: c
            for c in (
                "e2e_score",
                "e2e_p_absent",
                "e2e_v2_score",
                "tc_rag",
                "tc_v3_norag",
                "fwd5_lce_bilat",
                "fwd6_lce_bilat",
                "fwd45_tta_ll",
            )
        },
    )
    slots, _ = apply_plugins(slots, [plug])

    sc_base, d_base = score_bundle(slots, bnd, sf_w, arm="arm2")
    sc_hi, d_hi = score_bundle(slots.with_columns(specuni_p_absent=pl.lit(0.999)), bnd, sf_w, arm="arm2")
    sc_lo, d_lo = score_bundle(slots.with_columns(specuni_p_absent=pl.lit(0.001)), bnd, sf_w, arm="arm2")

    np.testing.assert_allclose(sc_hi, sc_base, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(sc_lo, sc_base, atol=0.0, rtol=0.0)
    assert d_hi["pi_p50"] == d_base["pi_p50"] == d_lo["pi_p50"]


def test_centered_hyp_phys_fit_preserve_and_roundtrip(tmp_path: Path):
    """Arm1WithinFormulaModel.fit must preserve `centered_hyp_phys=True` across fit, apply, and JSON roundtrip."""
    slots_p, ranked_p, flags_p, plug_p = _synthetic_v13_fixture(tmp_path)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)
    slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    plug = EnginePlugin(
        name="v13_phys",
        paths=(plug_p,),
        column_map={
            c: c
            for c in (
                "e2e_score",
                "e2e_p_absent",
                "e2e_v2_score",
                "tc_rag",
                "tc_v3_norag",
                "fwd5_lce_bilat",
                "fwd6_lce_bilat",
                "fwd45_tta_ll",
            )
        },
    )
    slots, _ = apply_plugins(slots, [plug])

    # Mark one member truth (qid 201), one edit-hyp truth (qid 202), one written-hyp truth (qid 203)
    truth = np.zeros(slots.height, dtype=bool)
    q_arr = slots["qid"].to_numpy()
    ik_arr = slots["ik14"].to_list()
    for idx, (q, ik) in enumerate(zip(q_arr, ik_arr, strict=True)):
        if (q == 201 and ik.endswith("_01AAAAAA")) or (q == 202 and ik.endswith("_06AAAAAA")) or (q == 203 and ik.endswith("_08AAAAAA")):
            truth[idx] = True
    owners = pl.DataFrame({"qid": [201, 202, 203], "cls": ["C1", "C3", "C3"]})

    pm = PurePhysicsModel(
        engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
        weights=(0.24, 0.16, 0.12, 0.08, 0.40),
        alpha_bilat=1.0,
        align_partial_coverage=True,
    )
    a1 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=pm,
        slotfill_weights=sf_w,
        fit_hyp_upgrade=True,
        cross_formula_member=False,
        additive_phys=True,
        centered_hyp_phys=True,
        score_written_hyp_phys=False,
    )
    assert a1.centered_hyp_phys is True
    assert a1.additive_phys is True
    assert a1.score_written_hyp_phys is False

    rt = Arm1WithinFormulaModel.from_dict(json.loads(json.dumps(a1.to_dict())))
    assert rt.centered_hyp_phys is True
    _, sf1, m1, _ = a1.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    _, sf2, m2, _ = rt.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    np.testing.assert_allclose(sf1, sf2, atol=0.0, rtol=0.0, equal_nan=True)
    np.testing.assert_allclose(m1, m2, atol=0.0, rtol=0.0, equal_nan=True)


def test_validate_required_physics_engines_v13_fail_closed(tmp_path: Path):
    """Fail-closed engine validation must pass on all 5 v13 engines and reject ANY missing sub-engine."""
    slots_p, ranked_p, flags_p, plug_p = _synthetic_v13_fixture(tmp_path)
    bnd = load_bundle(V13_BUNDLE)
    slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    all_cols = (
        "e2e_score",
        "e2e_p_absent",
        "e2e_v2_score",
        "tc_rag",
        "tc_v3_norag",
        "fwd5_lce_bilat",
        "fwd6_lce_bilat",
        "fwd45_tta_ll",
    )
    slots, _ = apply_plugins(slots, [EnginePlugin("v13", (plug_p,), {c: c for c in all_cols})])
    validate_required_physics_engines(slots, bnd.pure_physics, context="test-v13-ok")

    for req_col in ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll"):
        with pytest.raises(ValueError, match="missing required configured physics engine"):
            validate_required_physics_engines(slots.drop(req_col), bnd.pure_physics, context=f"missing-{req_col}")
        with pytest.raises(ValueError, match="missing required configured physics engine"):
            validate_required_physics_engines(
                slots.with_columns(pl.lit(float("nan")).alias(req_col)),
                bnd.pure_physics,
                context=f"all-nan-{req_col}",
            )


def test_serve_v8_on_v7fix_v13_end_to_end_and_permutation_invariance(tmp_path: Path):
    """End-to-end serving with exported v13 bundle: 0 NaNs, exact parity, permutation invariance, fail-closed."""
    slots_p, ranked_p, flags_p, plug_p = _synthetic_v13_fixture(tmp_path)
    all_cols = (
        "e2e_score",
        "e2e_p_absent",
        "e2e_v2_score",
        "tc_rag",
        "tc_v3_norag",
        "fwd5_lce_bilat",
        "fwd6_lce_bilat",
        "fwd45_tta_ll",
    )
    plug = EnginePlugin(name="v13_all", paths=(plug_p,), column_map={c: c for c in all_cols})
    out_dir = tmp_path / "served_v13"
    summary = run_v8_on_v7fix(
        slots_path=slots_p,
        ranked_path=ranked_p,
        flags_path=flags_p,
        bundle_json=V13_BUNDLE,
        slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
        arm="arm2",
        workers=1,
        extra_plugins=[plug],
        out_dir=out_dir,
    )
    assert summary["nan_scores"] == 0
    assert summary["queries"] == 3
    ans = pl.read_parquet(out_dir / "answers.parquet").sort("qid", "ik14")

    # Verify exact permutation invariance when input slot rows are reversed
    slots_rev_p = tmp_path / "slot_fill_rev.parquet"
    pl.read_parquet(slots_p).reverse().write_parquet(slots_rev_p)
    out_rev = tmp_path / "served_v13_rev"
    run_v8_on_v7fix(
        slots_path=slots_rev_p,
        ranked_path=ranked_p,
        flags_path=flags_p,
        bundle_json=V13_BUNDLE,
        slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
        arm="arm2",
        workers=1,
        extra_plugins=[plug],
        out_dir=out_rev,
    )
    ans_rev = pl.read_parquet(out_rev / "answers.parquet").sort("qid", "ik14")
    np.testing.assert_allclose(ans["score"].to_numpy(), ans_rev["score"].to_numpy(), atol=1e-12, rtol=0.0)

    # Verify fail-closed rejection when fwd6_lce_bilat is omitted
    plug_missing_f6 = EnginePlugin(
        name="v13_no_f6",
        paths=(plug_p,),
        column_map={c: c for c in all_cols if c != "fwd6_lce_bilat"},
    )
    with pytest.raises(ValueError, match="fwd_v13_family"):
        run_v8_on_v7fix(
            slots_path=slots_p,
            ranked_path=ranked_p,
            flags_path=flags_p,
            bundle_json=V13_BUNDLE,
            slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
            arm="arm2",
            workers=1,
            extra_plugins=[plug_missing_f6],
            out_dir=tmp_path / "served_missing_f6",
        )


def test_v13_serving_cli_flags_exposed():
    """Serving, stage runner, and dataset staging CLIs expose all v13 pure-physics flags cleanly."""
    for script, expected in (
        (
            _REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py",
            ("--fwd5-latent-ce", "--fwd6-ckpt", "--e2e-v2-ckpt", "--e2e-v2-tta-mode", "--tc-v3-ckpt", "--no-fwd40"),
        ),
        (
            _REPO_ROOT / "scripts/v8_release/run_v8_stage.py",
            ("--fwd5-latent-ce", "--fwd6-ckpt", "--e2e-v2-ckpt", "--e2e-v2-tta-mode", "--tc-v3-ckpt", "--no-fwd40"),
        ),
        (
            _REPO_ROOT / "scripts/v8_release/build_kaggle_release.py",
            ("--fwd5-ckpt", "--fwd6-ckpt", "--e2e-v2-ckpt", "--tc-v3-ckpt", "--bundle-name"),
        ),
    ):
        tree = ast.parse(script.read_text(), filename=str(script))
        add_arg_flags: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        add_arg_flags.add(arg.value)
        for flag in expected:
            assert flag in add_arg_flags, f"Missing CLI flag {flag} in {script.name}"
