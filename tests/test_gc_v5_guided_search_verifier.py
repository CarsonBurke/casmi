"""Targeted unit tests for `SpecWorld GC v5` local moves, candidate-local physics, and OOF Challenger Verifier."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.specworld.challenger_verifier import (
    ChallengerVerifierConfig,
    assert_clean_verifier_features,
    build_challenger_feature_matrix,
    compute_incumbent_context,
    issue_top25_with_challenger_verifier,
    train_oof_challenger_verifier,
)
from casmi.specworld.gc_v5_search import (
    GCV5SearchConfig,
    expand_step2_local_moves_for_query,
    generate_local_moves_for_query,
    generate_local_moves_from_seed,
    merge_and_cap_gc_v5_candidates,
    verify_exact_formula_and_valence,
)


def test_local_moves_preserve_formula_valence_and_connectivity() -> None:
    """Every generated local move across diverse scaffolds preserves exact formula, valence, and connectivity."""
    seeds = [
        ("Cc1ccccc1O", "C7H8O"),  # o-cresol
        ("CCCC(=O)C", "C5H10O"),  # 2-pentanone
        ("COc1ccc(O)cc1C(=O)C", "C9H10O3"),  # substituted acetophenone
        ("CCOC(=O)c1ccc(Cl)cc1", "C9H9ClO2"),  # ethyl 4-chlorobenzoate
        ("O=C1CC(c2ccccc2)Oc2cc(O)cc(O)c21", "C15H12O4"),  # pinocembrin flavanone
    ]
    seen_families: set[str] = set()
    for smi, formula in seeds:
        props = generate_local_moves_from_seed(
            smi,
            target_formula=formula,
            max_pendant_atoms=6,
            max_raw_moves=96,
            include_general_2switches=True,
            max_general_2switches=32,
        )
        assert len(props) >= 5, f"Expected >=5 local moves for {smi}, got {len(props)}"
        seed_mk = metric_key(smi)
        for p in props:
            assert p.formula == formula
            assert p.metric_key != seed_mk
            assert verify_exact_formula_and_valence(p.smiles, formula), f"Invalid move {p.smiles} from {smi}"
            seen_families.add(p.move_family)

    assert "substituent_migration" in seen_families
    assert "carbonyl_shift" in seen_families
    assert "pendant_swap" in seen_families


def test_local_moves_reach_exact_regioisomers_1step_and_2step() -> None:
    """1-step moves directly reach ortho->meta/para cresol and 2-pentanone->3-pentanone."""
    cresol_props = generate_local_moves_from_seed("Cc1ccccc1O", target_formula="C7H8O")
    cresol_mks = {p.metric_key for p in cresol_props}
    assert metric_key("Cc1cccc(O)c1") in cresol_mks  # m-cresol
    assert metric_key("Cc1ccc(O)cc1") in cresol_mks  # p-cresol

    ketone_props = generate_local_moves_from_seed("CCCC(=O)C", target_formula="C5H10O")
    ketone_mks = {p.metric_key for p in ketone_props}
    assert metric_key("CCC(=O)CC") in ketone_mks  # 3-pentanone

    # 2-step expansion produces strictly novel exact-formula proposals excluding step-1 keys
    step1_parents = [(p.smiles, float(-i)) for i, p in enumerate(cresol_props[:4])]
    step2_props = expand_step2_local_moves_for_query(
        step1_parents,
        cfg=GCV5SearchConfig(enable_step2_beam=True, step2_beam_width=3),
        existing_keys=cresol_mks | {metric_key("Cc1ccccc1O")},
    )
    for p in step2_props:
        assert p.step == 2
        assert p.metric_key not in cresol_mks
        assert verify_exact_formula_and_valence(p.smiles, "C7H8O")


def test_canonical_embargo_rejects_acetone_enol_despite_raw_key_hint() -> None:
    """Embargoing acetone (`CC(=O)C`) MUST reject enol (`C=C(O)C`) even with a stale raw_key_map hint."""
    acetone_mk = metric_key("CC(=O)C")
    enol_smi = "C=C(O)C"
    # Confirm tautomer canonicalization maps enol -> acetone's canonical metric_key
    assert metric_key(enol_smi) == acetone_mk

    stale_raw_hint = {enol_smi: "ZAMOUSCENKQFHK"}  # non-tautomerized raw InChIKey14
    merged = merge_and_cap_gc_v5_candidates(
        gc_v4_rows=[{"smiles": enol_smi, "fwd6_lce_bilat": 10.0}],
        local_move_rows=[{"smiles": "CCC=O", "fwd6_lce_bilat": 5.0}],
        has_db_incumbents=True,
        exclude_keys={acetone_mk},
        canonical_key_map=None,
        raw_key_map=stale_raw_hint,
    )
    out_mks = {r["metric_key"] for r in merged}
    assert acetone_mk not in out_mks
    assert metric_key("CCC=O") in out_mks

    # Also verify seed filtering in generate_local_moves_for_query rejects embargoed enol seed
    props = generate_local_moves_for_query(
        [enol_smi],
        exclude_keys={acetone_mk},
        canonical_key_map=None,
        raw_key_map=stale_raw_hint,
    )
    assert props == []


def test_candidate_local_physics_slate_invariance_zero_ulp() -> None:
    """Candidate-local LCE reduction (`sum(L_bag * q_se)`) is bit-exact 0.0 ULP invariant to slate additions."""
    rng = np.random.default_rng(42)
    s_q = 4
    g_plus_1 = 9
    # Frozen/deterministic q_se (reported CE on scans 0,1; uniform prior on zero-CE scans 2,3)
    q_se = np.zeros((s_q, g_plus_1), dtype=np.float64)
    q_se[0, 0] = 1.0
    q_se[1, 0] = 1.0
    q_se[2, 1:] = 1.0 / (g_plus_1 - 1)
    q_se[3, 1:] = 1.0 / (g_plus_1 - 1)

    l_cand_a = rng.normal(size=(1, s_q, g_plus_1))
    l_extra = rng.normal(size=(15, s_q, g_plus_1))
    l_full = np.concatenate([l_cand_a, l_extra], axis=0)

    sc_alone = np.sum(l_cand_a * q_se[None, :, :], axis=(1, 2))[0]
    sc_with_slate = np.sum(l_full * q_se[None, :, :], axis=(1, 2))[0]
    assert sc_alone == sc_with_slate  # Exact 0.0 ULP!

    # Verify merge_and_cap_gc_v5_candidates respects 24 (DB-present) / 32 (empty-DB) caps & dedupes before cap
    smiles_pool = [f"{'C' * (i + 3)}O" for i in range(40)]
    rows = [{"smiles": s, "fwd6_lce_bilat": float(40 - i)} for i, s in enumerate(smiles_pool)]
    # Duplicate top candidate with lower score to ensure dedupe before cap
    rows.append({"smiles": smiles_pool[0], "fwd6_lce_bilat": -99.0})
    capped_db = merge_and_cap_gc_v5_candidates(rows, [], has_db_incumbents=True)
    capped_emp = merge_and_cap_gc_v5_candidates(rows, [], has_db_incumbents=False)
    assert len(capped_db) == 24
    assert len(capped_emp) == 32
    assert len({r["metric_key"] for r in capped_db}) == 24


def test_verifier_forbidden_features_fail_closed() -> None:
    """Verifier MUST reject `in_library` and `pc_sids` fail-closed."""
    with pytest.raises(ValueError, match="Forbidden verifier feature"):
        assert_clean_verifier_features(("d_fwd6_lce_vs_m1_z", "in_library"))
    with pytest.raises(ValueError, match="Forbidden verifier feature"):
        assert_clean_verifier_features(("d_fwd6_lce_vs_m1_z", "log_pc_sids"))


def test_verifier_oof_isolation_c1_lock_and_swapguard_null() -> None:
    """Verify strict 5-fold OOF isolation, C1 Rank-1 lock, and SwapGuard wrong-spectrum suppression."""
    rng = np.random.default_rng(123)
    db_rows = []
    cand_rows = []
    qid_to_fold: dict[int, int] = {}
    truth_key_by_qid: dict[int, str] = {}
    db_present_qids: set[int] = set()

    for q in range(100):
        fold = q % 5
        qid_to_fold[q] = fold
        is_db = q < 60
        if is_db:
            db_present_qids.add(q)
        truth_mk = f"MK_TRUE_{q:04d}"
        truth_key_by_qid[q] = truth_mk

        # 3 DB incumbents per query
        for j in range(3):
            mk = truth_mk if (is_db and j == 0) else f"MK_DB_{q:04d}_{j}"
            f6_base = (8.0 if (is_db and j == 0) else 2.0) + float(rng.normal(0.0, 0.5))
            db_rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "base_score": float(5.0 - j),
                    "fwd6_lce_bilat": f6_base,
                    "fwd6_explained": 0.65 if (is_db and j == 0) else 0.25,
                    "e2e_score": 2.0 if (is_db and j == 0) else 0.1,
                    "e2e_v2_score": 1.8 if (is_db and j == 0) else 0.0,
                    "c1_prob": 0.92 if (is_db and q < 10 and j == 0) else 0.05,
                    "c1_max_n_matched": 5 if (is_db and q < 10 and j == 0) else 0,
                    "ana_lib_cos_tan": 0.8 if is_db else 0.2,
                }
            )

        # 4 novel challengers per query
        for j in range(4):
            is_pos = (not is_db) and (j == 0)
            mk = truth_mk if is_pos else f"MK_CAND_{q:04d}_{j}"
            f6_c = (10.0 if is_pos else 1.5) + float(rng.normal(0.0, 0.5))
            cand_rows.append(
                {
                    "qid": q,
                    "metric_key": mk,
                    "fwd6_lce_bilat": f6_c,
                    "fwd6_explained": 0.72 if is_pos else 0.20,
                    "fh_gap": 0.0 if is_pos else -1.5,
                    "in_local_move": bool(j % 2 == 0),
                }
            )

    db_df = pl.DataFrame(db_rows)
    cand_df = pl.DataFrame(cand_rows)
    ctx = compute_incumbent_context(db_df)

    models_a, oof_a, _ = train_oof_challenger_verifier(
        cand_df, ctx, qid_to_fold, truth_key_by_qid=truth_key_by_qid, db_present_qids=db_present_qids
    )

    # Flip EVERY truth label in fold 0 -> fold 0's model & OOF predictions MUST be bit-identical!
    truth_flipped = dict(truth_key_by_qid)
    for q in range(100):
        if q % 5 == 0:
            truth_flipped[q] = "MK_NONEXISTENT"
    models_b, oof_b, _ = train_oof_challenger_verifier(
        cand_df, ctx, qid_to_fold, truth_key_by_qid=truth_flipped, db_present_qids=db_present_qids
    )
    assert models_a[0].weights == models_b[0].weights
    assert models_a[0].bias == models_b[0].bias
    m_f0 = (cand_df["qid"].to_numpy() % 5) == 0
    assert np.array_equal(oof_a[m_f0], oof_b[m_f0])

    # C1-locked queries (q < 10) NEVER allow challenger in Ranks 1..3
    issued, _tel = issue_top25_with_challenger_verifier(
        db_df, cand_df, oof_a, ctx, cfg=models_a[0].cfg
    )
    c1_top3 = issued.filter((pl.col("qid") < 10) & (pl.col("rank") <= 3))
    assert int(c1_top3["is_challenger"].sum()) == 0

    # SwapGuard null check: zero explained fraction on wrong spectra -> 0 challenger entries!
    cand_wrong = cand_df.with_columns(pl.lit(0.02).alias("fwd6_explained"))
    x_wrong = build_challenger_feature_matrix(cand_wrong, ctx)
    probs_wrong = models_a[0].predict_proba(x_wrong)
    issued_wrong, tel_wrong = issue_top25_with_challenger_verifier(
        db_df, cand_wrong, probs_wrong, ctx, cfg=ChallengerVerifierConfig(swapguard_min_abs_expl=0.10)
    )
    assert tel_wrong["n_r1_promotions"] == 0
    assert tel_wrong["n_r2_entries"] == 0
    assert tel_wrong["n_tail_entries"] == 0
    assert int(issued_wrong["is_challenger"].sum()) == 0


def test_p1_1_acetone_enol_canonical_dedupe_single_slot() -> None:
    """P1 #1 regression: acetone and its enol tautomer MUST collapse into ONE canonical slot (never 2!)."""
    acetone_smi = "CC(=O)C"
    enol_smi = "C=C(O)C"
    canon_mk = metric_key(acetone_smi)
    assert metric_key(enol_smi) == canon_mk

    merged = merge_and_cap_gc_v5_candidates(
        gc_v4_rows=[{"smiles": acetone_smi, "fwd6_lce_bilat": 5.0}],
        local_move_rows=[{"smiles": enol_smi, "fwd6_lce_bilat": 9.0}],
        has_db_incumbents=True,
    )
    assert len(merged) == 1
    assert merged[0]["metric_key"] == canon_mk
    assert merged[0]["gc_v5_rank_score"] == 9.0
    assert merged[0]["in_gc_v4"] is True
    assert merged[0]["in_local_move"] is True


def test_p1_2_outer_fold_oof_issuance_isolation() -> None:
    """P1 #2 regression: changing fold 1's calibrated config has 0.0 effect on fold 0's issued Top-25."""
    from casmi.specworld.challenger_verifier import ChallengerVerifierModel, issue_top25_oof_by_fold

    db_df = pl.DataFrame(
        {
            "qid": [0, 0, 1, 1],
            "metric_key": ["DB_A0", "DB_B0", "DB_A1", "DB_B1"],
            "base_score": [5.0, 4.0, 5.0, 4.0],
            "fwd6_lce_bilat": [2.0, 1.0, 2.0, 1.0],
            "fwd6_explained": [0.3, 0.2, 0.3, 0.2],
        }
    )
    cand_df = pl.DataFrame(
        {
            "qid": [0, 1],
            "metric_key": ["CAND_0", "CAND_1"],
            "fwd6_lce_bilat": [6.0, 6.0],
            "fwd6_explained": [0.65, 0.65],
        }
    )
    ctx = compute_incumbent_context(db_df)
    probs = np.array([0.88, 0.88], dtype=np.float64)
    qid_to_fold = {0: 0, 1: 1}

    def _mk_model(r1_t: float) -> ChallengerVerifierModel:
        cfg = ChallengerVerifierConfig(r1_prob_thresh=r1_t, r1_min_d_fwd6_z=1.0, r1_min_abs_expl=0.3)
        n_f = len(cfg.feature_names)
        return ChallengerVerifierModel(
            feature_names=cfg.feature_names,
            mean=(0.0,) * n_f,
            std=(1.0,) * n_f,
            weights=(0.0,) * n_f,
            bias=0.0,
            cfg=cfg,
        )

    iss_a, _ = issue_top25_oof_by_fold(db_df, cand_df, probs, ctx, [_mk_model(0.85), _mk_model(0.95)], qid_to_fold)
    iss_b, _ = issue_top25_oof_by_fold(db_df, cand_df, probs, ctx, [_mk_model(0.85), _mk_model(0.50)], qid_to_fold)

    # Fold 0 output is identical; Fold 1 changed from DB_A1 at rank 1 to CAND_1 at rank 1!
    assert iss_a.filter(pl.col("qid") == 0).equals(iss_b.filter(pl.col("qid") == 0))
    assert iss_a.filter((pl.col("qid") == 1) & (pl.col("rank") == 1))["metric_key"].to_list() == ["DB_A1"]
    assert iss_b.filter((pl.col("qid") == 1) & (pl.col("rank") == 1))["metric_key"].to_list() == ["CAND_1"]


def test_p1_5_eligible_calibration_empty_db_swapguard_and_nan_guard() -> None:
    """P1 #5 regression: eligible-challenger calibration, Empty-DB SwapGuard floor, and NaN rank guard."""
    import importlib.util
    from pathlib import Path

    from casmi.specworld.challenger_verifier import calibrate_thresholds_nested

    script_p = Path(__file__).resolve().parents[1] / "scripts/specworld/eval_gc_v5_2x2.py"
    spec = importlib.util.spec_from_file_location("eval_gc_v5_2x2_mod", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _standalone_reach_and_mrr = mod._standalone_reach_and_mrr

    # 1. Eligible-challenger calibration: row 0 has higher prob (0.99) but FAILS d_fwd6_z (-1.0);
    #    row 1 has lower prob (0.90) but PASSES eligibility and IS a DB theft -> must reject r1_t <= 0.90!
    cal = calibrate_thresholds_nested(
        val_probs=np.array([0.99, 0.90]),
        val_d_fwd6_z=np.array([-1.0, 2.0]),
        val_abs_expl=np.array([0.80, 0.80]),
        val_c1_prob=np.array([0.0, 0.0]),
        val_qids=np.array([10, 10]),
        val_is_true=np.array([False, False]),
        val_is_db_present=np.array([True, True]),
        base_cfg=ChallengerVerifierConfig(r1_min_d_fwd6_z=1.40, r1_min_abs_expl=0.40),
        max_db_r1_theft_rate=0.0,
    )
    assert cal.r1_prob_thresh > 0.90

    # 2. Empty-DB SwapGuard floor: low explained fraction (< 0.10) emits 0 rows!
    emp_db = pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String, "base_score": pl.Float64})
    cand_bad = pl.DataFrame(
        {"qid": [1, 1], "metric_key": ["C1", "C2"], "fwd6_lce_bilat": [5.0, 4.0], "fwd6_explained": [0.03, 0.05]}
    )
    iss_emp, tel_emp = issue_top25_with_challenger_verifier(
        emp_db, cand_bad, np.array([0.95, 0.90]), {}, cfg=ChallengerVerifierConfig(swapguard_min_abs_expl=0.10)
    )
    assert iss_emp.height == 0
    assert tel_emp["n_r1_promotions"] == 0

    # 3. NaN truth score NEVER sorts to Rank 1 in _standalone_reach_and_mrr!
    nan_df = pl.DataFrame(
        {"qid": [7, 7], "metric_key": ["TRUTH_MK", "OTHER_MK"], "fwd6_lce_bilat": [float("nan"), -5.0]}
    )
    own = pl.DataFrame({"qid": [7], "truth_key": ["TRUTH_MK"]})
    res = _standalone_reach_and_mrr(nan_df, own, cap=24)
    assert res["reach"] == 0
    assert res["t1"] == 0


def test_p2_6_incumbent_tie_breaking_matches_issuance() -> None:
    """P2 #6 regression: tied base_score incumbents break identically by canonical metric_key ascending."""
    df_a = pl.DataFrame(
        {
            "qid": [1, 1],
            "metric_key": ["MK_ZZZ", "MK_AAA"],
            "base_score": [5.0, 5.0],
            "fwd6_lce_bilat": [10.0, 2.0],
            "fwd6_explained": [0.8, 0.4],
        }
    )
    df_b = df_a.reverse()
    ctx_a = compute_incumbent_context(df_a)
    ctx_b = compute_incumbent_context(df_b)
    # Both must pick MK_AAA (canonical ascending) as top1 -> f6_m1 == 2.0!
    assert ctx_a[1]["f6_m1"] == 2.0
    assert ctx_b[1]["f6_m1"] == 2.0

    empty_c = pl.DataFrame(
        schema={"qid": pl.Int64, "metric_key": pl.String, "fwd6_lce_bilat": pl.Float64, "fwd6_explained": pl.Float64}
    )
    iss_a, _ = issue_top25_with_challenger_verifier(df_a, empty_c, np.empty(0), ctx_a)
    iss_b, _ = issue_top25_with_challenger_verifier(df_b, empty_c, np.empty(0), ctx_b)
    assert iss_a.filter(pl.col("rank") == 1)["metric_key"].to_list() == ["MK_AAA"]
    assert iss_b.filter(pl.col("rank") == 1)["metric_key"].to_list() == ["MK_AAA"]


def test_r2_p1_1_nan_empty_db_guard_and_fail_closed_101_calibration() -> None:
    """Round-2 P1 #1 regression: NaN/inf Forward scores rejected in Empty-DB; fail-closed 1.01 when all thresholds steal."""
    from casmi.specworld.challenger_verifier import calibrate_thresholds_nested

    # 1. NaN/inf Forward candidate can NEVER be issued in Empty-DB even with high prob & explained!
    emp_db = pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String, "base_score": pl.Float64})
    cands = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "metric_key": ["NAN_MK", "INF_MK", "GOOD_MK"],
            "fwd6_lce_bilat": [float("nan"), float("inf"), -4.0],
            "fwd6_explained": [0.99, 0.99, 0.55],
        }
    )
    iss, _ = issue_top25_with_challenger_verifier(
        emp_db, cands, np.array([0.999, 0.999, 0.70]), {}, cfg=ChallengerVerifierConfig()
    )
    assert iss["metric_key"].to_list() == ["GOOD_MK"]

    # 2. If EVERY threshold in grid violates max_db_r1_theft_rate, calibrate returns 1.01 (disabling promotion!)
    cal = calibrate_thresholds_nested(
        val_probs=np.array([0.999]),
        val_d_fwd6_z=np.array([3.0]),
        val_abs_expl=np.array([0.90]),
        val_c1_prob=np.array([0.0]),
        val_qids=np.array([1]),
        val_is_true=np.array([False]),
        val_is_db_present=np.array([True]),
        base_cfg=ChallengerVerifierConfig(r1_min_d_fwd6_z=1.40, r1_min_abs_expl=0.40),
        max_db_r1_theft_rate=0.0,
    )
    assert cal.r1_prob_thresh == 1.01


def test_r2_p1_2_strict_1to1_derangement_no_reuse_no_wraparound() -> None:
    """Round-2 P1 #2 regression: strict 1-to-1 bijection per stratum, no donor reuse, no mass-extreme wraparound."""
    import importlib.util
    from pathlib import Path
    from unittest.mock import patch

    script_p = Path(__file__).resolve().parents[1] / "scripts/specworld/eval_gc_v5_2x2.py"
    spec = importlib.util.spec_from_file_location("eval_gc_v5_2x2_r2", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeStore:
        def __init__(self, _p: Path) -> None:
            # 5 queries in same (pol=1, aid=0, has_ce=1, multi=0) at masses 200, 210, 220, 230, 500 (outlier!)
            # plus 1 singleton in aid=1 at mass 205
            self.adduct_id = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
            self.precursor_mz = np.array([200.0, 210.0, 220.0, 230.0, 500.0, 205.0], dtype=np.float64)
            self.ce = np.full((6, 1), 30.0, dtype=np.float32)

    records = [{"qid": i} for i in range(6)]
    q2sp = {i: [i] for i in range(6)}

    with (
        patch.object(mod, "SpectrumStore", _FakeStore),
        patch.object(mod, "_build_store_pol_lut", lambda _s: np.array([1, 1], dtype=np.int32)),
        patch.object(mod, "check_unsealed", lambda p: p),
    ):
        wmap, n_excl = mod._acquisition_matched_derangement(records, q2sp, Path("fake"), max_mass_jump_da=100.0)

    # Query 5 (singleton aid=1) and trailing 3-group (2,3,4 where 4 is 500 Da -> jump 280 > 100) excluded!
    # Queries 0 and 1 swap cleanly 1-to-1 (no self-map, no donor reuse, no wraparound 200<->500!).
    assert set(wmap.keys()) == {0, 1}
    assert wmap[0] == [1] and wmap[1] == [0]
    assert n_excl == 4
    # Verify bijection (no donor reused)
    assigned = [tuple(v) for v in wmap.values()]
    assert len(assigned) == len(set(assigned))


def test_r2_p2_4_incumbent_context_blank_and_duplicate_key_invariance() -> None:
    """Round-2 P2 #4 regression: blank keys ignored and tied duplicate canonical keys break deterministically."""
    df_a = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "metric_key": ["", "MK_A", "MK_A", "MK_B"],
            "base_score": [99.0, 5.0, 5.0, 4.0],
            "fwd6_lce_bilat": [50.0, 2.0, 8.0, 1.0],
            "fwd6_explained": [0.99, 0.3, 0.7, 0.2],
        }
    )
    df_b = df_a.reverse()
    ctx_a = compute_incumbent_context(df_a)
    ctx_b = compute_incumbent_context(df_b)
    # Blank key (score 99.0) MUST be ignored; duplicate MK_A must pick higher (f6=8.0, expl=0.7) regardless of order!
    assert ctx_a[1]["m_cnt"] == 2.0
    assert ctx_a[1]["f6_m1"] == 8.0
    assert ctx_b[1]["f6_m1"] == 8.0
    assert ctx_a[1]["f6_exp_m1"] == ctx_b[1]["f6_exp_m1"] == 0.7


def test_r3_p1_disjoint_scans_nan_rho_and_p2_c1_blank_e2e_tiebreak() -> None:
    """Round-3 regression: disjoint scan-ID derangement, NaN SwapGuard rho on 0 comparable queries,
    blank-key filtering before C1 lock, and e2e_v10/e2e_v2 tie-breaking invariance."""
    import importlib.util
    import math
    from pathlib import Path
    from unittest.mock import patch

    script_p = Path(__file__).resolve().parents[1] / "scripts/specworld/eval_gc_v5_2x2.py"
    spec = importlib.util.spec_from_file_location("eval_gc_v5_2x2_r3", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Disjoint scan-ID check: QIDs 0 and 1 share scan ID 99 -> MUST be excluded!
    class _FakeStore:
        def __init__(self, _p: Path) -> None:
            self.adduct_id = np.zeros(105, dtype=np.int32)
            self.precursor_mz = np.full(105, 300.0, dtype=np.float64)
            self.ce = np.full((105, 1), 30.0, dtype=np.float32)

    with (
        patch.object(mod, "SpectrumStore", _FakeStore),
        patch.object(mod, "_build_store_pol_lut", lambda _s: np.array([1], dtype=np.int32)),
        patch.object(mod, "check_unsealed", lambda p: p),
    ):
        wmap, n_excl = mod._acquisition_matched_derangement(
            [{"qid": 0}, {"qid": 1}], {0: [1, 99], 1: [2, 99]}, Path("fake")
        )
    assert wmap == {}
    assert n_excl == 2

    # 2. SwapGuard _terminal_med_rho returns NaN (never 0.0!) when 0 queries are comparable
    empty_iss = pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String, "rank": pl.Int32})
    assert math.isnan(mod._terminal_med_rho(empty_iss, empty_iss))

    # 3. P2: blank-key row with c1_prob=0.99 MUST NOT trigger C1 lock; exact (score, fwd6, expl) ties
    #    break deterministically by (e2e_score, e2e_v2_score) regardless of row order!
    df_a = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "metric_key": ["", "MK_A", "MK_A"],
            "base_score": [99.0, 5.0, 5.0],
            "fwd6_lce_bilat": [10.0, 4.0, 4.0],
            "fwd6_explained": [0.9, 0.5, 0.5],
            "e2e_score": [5.0, 1.0, 3.5],
            "e2e_v2_score": [5.0, 0.5, 2.0],
            "c1_prob": [0.99, 0.10, 0.10],
            "c1_max_n_matched": [5, 0, 0],
        }
    )
    ctx_a = compute_incumbent_context(df_a)
    ctx_b = compute_incumbent_context(df_a.reverse())
    assert ctx_a[1]["inc_c1_m1_prob"] == 0.0
    assert ctx_a[1]["inc_fit_gate"] == ctx_b[1]["inc_fit_gate"]


def test_r4_p1_duplicate_key_preserves_max_verified_c1_order_invariant() -> None:
    """Round-4 P1 regression: reversing two tied same-key rows with c1=0.95 vs 0.0 preserves c1=0.95."""
    df_a = pl.DataFrame(
        {
            "qid": [1, 1],
            "metric_key": ["MK_A", "MK_A"],
            "base_score": [5.0, 5.0],
            "fwd6_lce_bilat": [4.0, 4.0],
            "fwd6_explained": [0.5, 0.5],
            "c1_prob": [0.95, 0.0],
            "c1_max_n_matched": [4, 0],
        }
    )
    assert compute_incumbent_context(df_a)[1]["inc_c1_m1_prob"] == 0.95
    assert compute_incumbent_context(df_a.reverse())[1]["inc_c1_m1_prob"] == 0.95
