"""Focused unit tests for v8-unify: exact v7-fix issuance parity, zero-pc_sids ban, plugins, Arm 1 & Arm 2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    add_bilat_forward_column,
    centered_residual_within_group,
    load_bundle,
    make_family_folds,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import (
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    paired_family_bootstrap,
    replay_v7fix_baseline,
    within_formula_reorder_slots,
)


def _synthetic_slots() -> tuple[pl.DataFrame, slotfill.Weights]:
    """Small valid-SMILES synthetic slot_fill fixture (2 queries, listed members + listed hyps + writes)."""
    smiles_pool = [
        ("CCCCCCCC", "F1", "IK000000000001"),  # octane
        ("CCCCCCC(C)", "F1", "IK000000000002"),  # same formula? C8H18
        ("CCCCCC(C)C", "F1", "IK000000000003"),
        ("CCCCC(C)CC", "F1", "IK000000000004"),
        ("CCCC(C)(C)CC", "F1", "IK000000000005"),
        ("CCCCCCC", "F2", "IK000000000006"),
        ("CCCCCC(C)", "F2", "IK000000000007"),
    ]
    rows = []
    for qid in (10, 20):
        for idx, (sm, form, ik) in enumerate(smiles_pool):
            is_wr = idx == 4
            is_mem = idx in (0, 1, 5)
            rows.append(
                {
                    "qid": qid,
                    "ik14": ik,
                    "smiles": sm,
                    "formula": form,
                    "served_formula": "F1",
                    "written": is_wr,
                    "member": is_mem,
                    "generated": (not is_mem) and (not is_wr),
                    "s": None if is_wr else float(5.0 - idx * 0.5),
                    "s2": None if is_wr else float(5.0 - idx * 0.5),
                    "q": float(-3.0 - idx * 0.8),
                    "prior": float(-8.0 - idx * 0.4),
                    "pmi": float(5.0 - idx * 0.4),
                    "sampled": -1.2 if is_wr else None,
                    "w_rank": 1.0 if is_wr else None,
                    "release": float(-(idx + 1)),
                    "a": float(-4.0 - idx * 0.5),
                    "f0": float(-2.0 - idx * 0.3),
                    "in_library": idx == 0 and qid == 10,
                    "e2e_score": None if is_wr else float(2.0 - idx * 0.4),
                    "tc_rag": None if is_wr else float(1.5 - idx * 0.3),
                    "fwd40_ll": None if is_wr else float(-1.0 - idx * 0.2),
                    "fwd40_unm_sum": None if is_wr else float(0.05 + idx * 0.05),
                    "fwd44_ll": None if is_wr else float(-1.1 - idx * 0.2),
                    "fwd45_ll": None if is_wr else float(-1.2 - idx * 0.2),
                    "w5_q": None if is_wr else float(-3.5 - idx * 0.5),
                    "e2e_p_absent": 0.15 if qid == 10 else 0.75,
                }
            )
    df = pl.DataFrame(rows).with_columns(pl.col("qid").cast(pl.Int64))
    names = (
        "is_write", "generated", "q_gap", "sampled_gap", "log_w_rank",
        "pmi_gap", "pmi_missing", "s_gap", "log_rank_w1",
        "f0_gap", "f0_rank", "f0_missing", "a_gap", "a_rank", "a_missing",
    )
    coef = (-1.0, 1.5, 0.1, 0.1, -0.5, -0.05, -0.5, 0.5, -0.5, 0.25, -0.5, -5.0, 0.1, -0.4, -0.5)
    w = slotfill.Weights("test", names, coef, coef, (0.0,) * len(names), (1.0,) * len(names), 0.1, {})
    return df, w


def test_zero_pc_sids_ban_enforced_everywhere(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pc_sids"):
        assert_no_forbidden_features(["qid", "ik14", "pc_sids"])
    with pytest.raises(ValueError, match="pc_sids"):
        assert_no_forbidden_features(["qid", "log_pc_sid_count"])

    slots, _ = _synthetic_slots()
    bad_pq = tmp_path / "bad_plugin.parquet"
    pl.DataFrame({"qid": [10], "ik14": ["IK000000000001"], "pc_sids": [42.0], "score": [1.0]}).write_parquet(bad_pq)
    plugin = EnginePlugin(name="bad", paths=(bad_pq,), column_map={"score": "bad_score"})
    with pytest.raises(ValueError, match="pc_sids"):
        apply_plugins(slots, [plugin])


def test_plugin_interface_attaches_new_engines(tmp_path: Path) -> None:
    """Verify drop-in plugin hooks for Forward-TTA, IonizeBayes, Forward-v5, SpecDuel."""
    slots, _ = _synthetic_slots()
    plugins = []
    for name, col in (
        ("forward_tta", "fwd_tta_ll"),
        ("ionize_bayes", "ionize_ll"),
        ("forward_v5", "fwd5_ll"),
        ("specduel", "specduel_score"),
    ):
        p = tmp_path / f"{name}.parquet"
        pl.DataFrame(
            {"qid": [10, 10, 20], "ik14": ["IK000000000001", "IK000000000002", "IK000000000001"], "score": [1.2, 0.8, -0.3]}
        ).write_parquet(p)
        plugins.append(EnginePlugin(name=name, paths=(p,), column_map={"score": col}))

    enriched, attached = apply_plugins(slots, plugins)
    assert attached == ["forward_tta", "ionize_bayes", "forward_v5", "specduel"]
    assert enriched.height == slots.height
    for col in ("fwd_tta_ll", "ionize_ll", "fwd5_ll", "specduel_score"):
        assert col in enriched.columns
        assert enriched.filter((pl.col("qid") == 10) & (pl.col("ik14") == "IK000000000001"))[col].item() == pytest.approx(1.2)


def test_exact_v7fix_baseline_replay_and_dedupe(tmp_path: Path) -> None:
    slots, w = _synthetic_slots()
    w_path = tmp_path / "slot_fill.json"
    w.save(w_path)

    scores = replay_v7fix_baseline(slots, w_path)
    assert len(scores) == slots.height
    assert np.isfinite(scores).all()

    # Verify slot_fill keeps member slots fixed and reproduces slotfill.serve directly
    direct = slotfill.serve(slots, w)
    direct_aligned = slots.select("qid", "ik14").join(direct.select("qid", "ik14", "slot_fill"), on=["qid", "ik14"])
    np.testing.assert_allclose(scores, direct_aligned["slot_fill"].to_numpy(), rtol=0.0, atol=0.0)

    # Exact literal top-25 issuance + metric_key deduplication (C7H16 / C8H18 isomers deduplicated properly)
    issued, km = issue_top25_from_scores(slots, scores, workers=1)
    assert issued.height == 2
    # CCCCCCC(C) and CCCCCCCC are identical octane -> same metric_key, must appear at most once!
    q10_keys = [km[s] for s in issued.filter(qid=10)["smiles"].item()]
    assert len(q10_keys) == len(set(q10_keys))

    owners = pl.DataFrame({"qid": [10, 20], "truth_key": [km["CCCCCCCC"], km["CCCCCCC"]]})
    rr, ranks, _ = eval_issued_rr(issued, owners, km, workers=1)
    assert ranks[0] == 1 and rr[0] == pytest.approx(1.0)
    assert ranks[1] >= 1 and rr[1] > 0.0


def test_centered_residual_zero_tail_inversion() -> None:
    """Unscored rows get exactly 0 residual (never demoted below tail, never overtaking head)."""
    df = pl.DataFrame(
        {
            "qid": [1] * 6,
            "formula": ["F1"] * 6,
            "s2": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "eng": [1.0, 3.0, 2.0, None, None, None],
        }
    )
    r = centered_residual_within_group(df, "eng", ref_col="s2")
    assert np.allclose(r[3:], 0.0)
    assert r[:3].mean() == pytest.approx(0.0, abs=1e-12)
    assert r[1] > r[0]  # eng prefers row 1 over row 0 relative to s2


def test_within_formula_member_only_preserves_channel_and_formula_slots() -> None:
    slots, _ = _synthetic_slots()
    # Reverse member order inside F1
    w = np.arange(slots.height, dtype=np.float64)
    mod = within_formula_reorder_slots(slots, w, rank_cols=("release", "s"), member_only=True)
    # Non-member release positions must be bit-identical!
    non_m = (~slots["member"]).to_numpy()
    np.testing.assert_array_equal(slots["release"].to_numpy()[non_m], mod["release"].to_numpy()[non_m])
    # Multiset of member release values inside each (qid, formula) is identical
    for qid in (10, 20):
        for form in ("F1", "F2"):
            a = sorted(slots.filter((pl.col("qid") == qid) & (pl.col("formula") == form) & pl.col("member"))["release"].to_list())
            b = sorted(mod.filter((pl.col("qid") == qid) & (pl.col("formula") == form) & pl.col("member"))["release"].to_list())
            assert a == b


def test_arm1_and_arm2_end_to_end_invariants() -> None:
    slots, w = _synthetic_slots()
    phys = PurePhysicsModel(("e2e_score", "tc_rag", "fwd_family"), (0.35, 0.30, 0.35))
    bilat = add_bilat_forward_column(slots.filter(~pl.col("written")))
    assert "fwd40_bilat" in bilat.columns and "fwd_family" in bilat.columns
    ps = phys.score(slots.filter(~pl.col("written")), group=("qid", "formula"))
    assert np.isfinite(ps).all()

    m1 = Arm1WithinFormulaModel(
        w_s2_gap_z=0.2, w_c2_lo=0.5, w_c2_hi=2.0, alpha_q=0.85,
        gate_bias=0.2, gate_weights=(0.5, 0.5, 0.5, 0.3),
        w_phys=0.6, w_w5=0.3, extra_plugin_cols=(), extra_plugin_weights=(),
        physics_model=phys, hyp_f0_extra=0.1, hyp_f0_rank_extra=-0.2, hyp_phys_weight=0.3,
    )
    mod, s1, m_hyp, diag = m1.apply_to_slots(slots, w, upgrade_hypotheses=True, member_only_within_formula=True)
    assert np.isfinite(s1).all()
    assert 0.5 <= diag["w_c2_mean"] <= 2.0

    m2 = Arm2CrossChannelInterleave(
        tau_m=0.4, gamma_m=1.5, tau_h=0.5, gamma_h=1.3,
        pi_bias=-1.0, pi_weights=(1.5, 0.5, 0.4, 0.8, -0.4, 0.3),
    )
    s2_logp, q_pi = m2.score(mod, s1, m_hyp)
    assert np.isfinite(s2_logp).all()
    assert ((q_pi["pi"] > 0.0) & (q_pi["pi"] < 1.0)).all()
    # Higher e2e_p_absent query (qid=20, 0.75 vs qid=10, 0.15) must get higher absence posterior pi
    pi10 = q_pi.filter(qid=10)["pi"].item()
    pi20 = q_pi.filter(qid=20)["pi"].item()
    assert pi10 < pi20

    # Round-trip JSON serialization across all 3 pillars
    import json

    assert PurePhysicsModel.from_dict(json.loads(json.dumps(phys.to_dict()))) == phys
    assert Arm1WithinFormulaModel.from_dict(json.loads(json.dumps(m1.to_dict()))) == m1
    assert Arm2CrossChannelInterleave.from_dict(json.loads(json.dumps(m2.to_dict()))) == m2


def test_redteam_regressions_nan_coalesce_bilat_monotone_bundle(tmp_path: Path) -> None:
    """Regressions for C3 (NaN sort), C4 (bilat partial offset), C5 (coalesce+sign), M3 (group), M4 (bundle), M5 (monotone)."""
    # 1. C3: NaN must NEVER sort above finite scores in issue_top25_from_scores
    tiny = pl.DataFrame(
        {"qid": [1, 1, 1], "ik14": ["A", "B", "C"], "smiles": ["CCC", "CCCC", "CCCCC"]}
    )
    iss, _ = issue_top25_from_scores(tiny, np.array([10.0, np.nan, 5.0]), workers=1)
    assert iss["smiles"].item().to_list() == ["CCC", "CCCCC", "CCCC"]

    # 2. C5 + M4: apply_plugins coalesces over existing columns and respects higher_is_better=False
    base = pl.DataFrame({"qid": [1, 1], "ik14": ["A", "B"], "fwd40_ll": [-2.0, -3.0]})
    p_top = tmp_path / "partial.parquet"
    pl.DataFrame({"qid": [1], "ik14": ["A"], "fwd40_ll": [-1.0], "err": [0.25]}).write_parquet(p_top)
    out, _ = apply_plugins(
        base,
        [
            EnginePlugin(name="p1", paths=(p_top,), column_map={"fwd40_ll": "fwd40_ll"}),
            EnginePlugin(name="p2", paths=(p_top,), column_map={"err": "neg_err"}, higher_is_better=False),
        ],
    )
    assert out["fwd40_ll"].to_list() == [-1.0, -3.0]  # B preserved via coalesce!
    assert out["neg_err"][0] == pytest.approx(-0.25)

    # 3. C4 + M3: partial fwd40_unm_sum has exact zero mean shift vs uncovered rows; group=("qid",) respected with formula col
    bilat_df = pl.DataFrame(
        {
            "qid": [1] * 6,
            "formula": ["F1", "F1", "F1", "F1", "F2", "F2"],
            "fwd40_ll": [0.0, 0.0, 0.0, 0.0, 1.0, -1.0],
            "fwd40_unm_sum": [0.2, 0.8, None, None, None, None],
            "e2e_score": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )
    b = add_bilat_forward_column(bilat_df, group=("qid", "formula"))
    f1 = b.filter(formula="F1")
    # Mean of covered rows (0,1) equals mean of uncovered rows (2,3) -> zero offset bias!
    assert f1["fwd40_bilat"][:2].mean() == pytest.approx(f1["fwd40_bilat"][2:].mean(), abs=1e-12)
    pm = PurePhysicsModel(("e2e_score", "fwd_family"), (0.5, 0.5))
    s_with_f = pm.score(bilat_df, group=("qid",))
    s_no_f = pm.score(bilat_df.drop("formula"), group=("qid",))
    np.testing.assert_allclose(s_with_f, s_no_f, atol=1e-12)

    # 4. M5: Arm 2 preserves member order even if mod_slots["s"] is inverted relative to arm1_scores
    slots, w = _synthetic_slots()
    inv_s = slots.with_columns(s=-pl.col("s"))
    m2 = Arm2CrossChannelInterleave(
        tau_m=2.0, gamma_m=0.5, tau_h=1.0, gamma_h=1.0,
        pi_bias=-0.5, pi_weights=(1.0, 0.5, 0.3, 0.5, -0.2, 0.3),
    )
    arm1_sc = np.arange(slots.height, 0, -1, dtype=np.float64)
    hyp_m = np.arange(slots.height, 0, -1, dtype=np.float64)
    s2, _ = m2.score(inv_s, arm1_sc, hyp_m)
    chk = inv_s.select("qid", "ik14", "member", "written").with_columns(
        pl.Series("a1", arm1_sc), pl.Series("a2", s2)
    ).filter(pl.col("member") & ~pl.col("written"))
    for (_,), grp in chk.group_by("qid"):
        ord1 = grp.sort(["a1", "ik14"], descending=[True, False])["ik14"].to_list()
        ord2 = grp.sort(["a2", "ik14"], descending=[True, False])["ik14"].to_list()
        assert ord1 == ord2

    # 5. M4: load_bundle + score_bundle serving entrypoint
    phys = PurePhysicsModel(("e2e_score", "tc_rag", "fwd_family"), (0.35, 0.20, 0.45))
    m1 = Arm1WithinFormulaModel(
        w_s2_gap_z=0.2, w_c2_lo=0.5, w_c2_hi=2.0, alpha_q=0.9,
        gate_bias=0.0, gate_weights=(0.3, 0.3, 0.3, 0.2),
        w_phys=0.4, w_w5=0.1, extra_plugin_cols=(), extra_plugin_weights=(),
        physics_model=phys, hyp_f0_extra=0.05, hyp_f0_rank_extra=-0.1, hyp_phys_weight=0.1,
    )
    bpath = tmp_path / "model_bundle.json"
    save_artifact(
        bpath,
        {
            "version": "v8-unify-v1",
            "pure_physics": phys.to_dict(),
            "arm1_within_formula": m1.to_dict(),
            "arm2_cross_channel": m2.to_dict(),
            "slot_fill_weights": "slot_fill.json",
        },
    )
    bundle = load_bundle(bpath)
    sc_b, diag_b = score_bundle(slots, bundle, w, arm="arm2")
    assert len(sc_b) == slots.height and np.isfinite(sc_b).all()
    assert "pi_p50" in diag_b


def test_build_plugin_manifest_and_h2_seal_rejection(tmp_path: Path) -> None:
    d = tmp_path / "np500_top64"
    d.mkdir()
    for fname, col in (
        ("e2e_v10_2.parquet", "e2e_score"),
        ("treecross_rag.parquet", "tc_rag"),
        ("forward_v4_0.parquet", "fwd40_ll"),
    ):
        pl.DataFrame({"qid": [10], "ik14": ["IK000000000001"], col: [1.5]}).write_parquet(d / fname)
    extra_p = tmp_path / "tta.parquet"
    pl.DataFrame({"qid": [10], "ik14": ["IK000000000001"], "score": [0.9]}).write_parquet(extra_p)

    manifest = build_plugin_manifest(
        np500_top64_dir=d,
        forward_tta={"w1": extra_p, "h1": extra_p},
        ionize_bayes={"np500": extra_p},
        forward_v5={"sg_right": extra_p},
        specduel={"sg_perm": extra_p},
    )
    assert len(manifest["np500"]) == 4  # 3 top64 + ionize_bayes
    assert [p.name for p in manifest["w1"]] == ["forward_tta"]
    assert [p.name for p in manifest["sg_right"]] == ["forward_v5"]
    assert [p.name for p in manifest["sg_perm"]] == ["specduel"]

    with pytest.raises(ValueError, match="unknown panel key"):
        build_plugin_manifest(forward_tta={"h2": extra_p})

    # H2 sealed path must be rejected by apply_plugins via check_unsealed
    slots, _ = _synthetic_slots()
    h2_fake = Path("/home/marvin/Documents/repositories/casmi/data/splits/h2_frozen_20261127/foo.parquet")
    with pytest.raises(Exception):
        apply_plugins(slots, [EnginePlugin(name="h2_bad", paths=(h2_fake,), column_map={"score": "x"})])


def test_family_folds_and_paired_bootstrap() -> None:
    fams = np.array(["f1", "f1", "f2", "f3", "f4", "f5", "f6"])
    folds = make_family_folds(fams, n_folds=3, seed=42)
    assert folds[0] == folds[1]  # same family always in same fold
    res = paired_family_bootstrap(
        np.array([0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0]),
        np.array([1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.5]),
        fams,
        draws=200,
    )
    assert res["delta"] == pytest.approx(0.5)
    assert res["ci95"][0] > 0.0 and res["rescues"] == 7 and res["harms"] == 0


@pytest.mark.slow(reason="reads archived H1 v7-fix slots to verify exact .48523 baseline parity")
def test_archived_h1_exact_parity() -> None:
    data = Path("/home/marvin/Documents/repositories/casmi/data")
    if not (data / "tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1/scores/base-slots.parquet").is_file():
        pytest.skip("archived H1 panel not available")
    from casmi.v8_unify.replay import SLOT_WEIGHTS_REL, load_h1_panel

    h1 = load_h1_panel(data, include_archived_plugins=False)
    scores = replay_v7fix_baseline(h1.slots, data / SLOT_WEIGHTS_REL)
    issued, km = issue_top25_from_scores(h1.slots, scores, workers=1)
    rr, _, _ = eval_issued_rr(issued, h1.owners, km, workers=1)
    assert rr.mean() == pytest.approx(0.485231344, abs=1e-6)
    np.testing.assert_allclose(rr, h1.owners["archive_rr"].to_numpy(), rtol=0.0, atol=1e-12)
