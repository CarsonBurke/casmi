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
