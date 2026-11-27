"""Unit tests for the zero-shot H2 evaluation harness (`scripts.fwd_cascade.eval_h2_zeroshot`) on a 2-query fixture."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from scripts.fwd_cascade.eval_h2_zeroshot import (
    attach_active_scores,
    compute_query_rr_mkey,
    estimate_h2_cost,
    evaluate_paired_table,
    predict_stage2_zeroshot,
)
from scripts.stage2_v5.features import ARMS, PanelFeatureCache, build_features, fit_spread_floors


def _make_2query_fixture() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Synthetic 2-query H2 fixture covering tautomer deduplication, expected ties, and all Stage2-v5 columns."""
    queries = pl.DataFrame(
        {
            "qid": [0, 1],
            "molecule_id": ["H2_0000", "H2_0001"],
            "stratum": ["H2-EnvedaExt", "H2-ExtZeroCE"],
            "family": ["fam_a", "fam_b"],
            "neutral_mass": [320.1, 610.3],
            "query_mass": [320.1, 610.3],
            "physical_neutral_mass": [320.1, 610.3],
            "in_db_10ppm": [True, True],
            "pc_synonyms": [3, 25],
            "pc_literature": [0, 4],
            "adducts": [["[M+H]+", "[M-H]-"], ["[M+Na]+"]],
            "modes": [["positive", "negative"], ["positive"]],
            "ce_present": [0.0, 0.0],
            "has_negative": [1.0, 0.0],
            "has_na": [0.0, 1.0],
            "has_cl": [0.0, 0.0],
            "max_two_cut_hit": [0.8, 0.6],
            "max_forward_explained": [0.75, 0.65],
            "n_scans": [3.0, 2.0],
            "median_peaks": [24.0, 40.0],
        }
    )
    # Query 0: 4 rows where two rivals share ONE tautomer metric key (`MK_DUP`) above truth -> must count as 1 rival!
    # Query 1: 3 rows where active-v7 ranks truth #1 while legacy stage2_score ranks truth #3.
    rows = pl.DataFrame(
        {
            "qid": [0, 0, 0, 0, 1, 1, 1],
            "ik14": ["Q0_D1A", "Q0_D1B", "Q0_T", "Q0_D2", "Q1_T", "Q1_D1", "Q1_D2"],
            "mkey": ["MK_DUP", "MK_DUP", "MK_Q0_T", "MK_Q0_D2", "MK_Q1_T", "MK_Q1_D1", "MK_Q1_D2"],
            "formula": ["C16H20O4", "C16H20O4", "C16H20O4", "C16H20O4", "C32H44O10", "C32H44O10", "C32H44O10"],
            "is_true": [False, False, True, False, True, False, False],
            "stage2_score": [2.0, 1.9, 1.5, 0.1, 0.2, 1.0, 0.8],
            "e2e_rag": [0.5, 0.4, 2.5, -1.0, 2.8, 0.1, -0.5],
            "e2e_norag": [0.5, 0.4, 2.5, -1.0, 2.8, 0.1, -0.5],
            "e2e_p_absent": [0.1, 0.1, 0.05, 0.3, 0.05, 0.2, 0.4],
            "fwd_ll": [-5.0, -5.2, -1.5, -8.0, -2.0, -6.0, -7.0],
            "fwd_explained": [0.5, 0.48, 0.85, 0.2, 0.78, 0.35, 0.3],
            "tc_norag": [0.2, 0.1, 1.8, -0.5, 1.9, 0.2, -0.3],
            "tc_rag": [np.nan] * 7,
            "tc_bi": [0.1, 0.1, 1.2, -0.4, 1.3, 0.0, -0.2],
            "writer": [-15.0, -16.0, -10.0, -20.0, np.nan, np.nan, np.nan],
            "writer_pmi": [0.5, 0.2, 3.0, -1.0, np.nan, np.nan, np.nan],
            "writer_v5": [-14.0, -15.5, -9.5, -19.5, np.nan, np.nan, np.nan],
            "writer_v5_pmi": [0.6, 0.3, 3.1, -0.9, np.nan, np.nan, np.nan],
            "two_cut_hit": [0.5, 0.5, 0.9, 0.2, 0.8, 0.3, 0.2],
            "s1_inv_max": [0.2, 0.1, 0.9, -0.5, 0.8, 0.2, 0.1],
            "s1_lib_sim_max": [0.0] * 7,
            "s1_lib_frag_max": [0.0] * 7,
            "s1_ana_max": [0.3, 0.2, 0.5, 0.1, 0.4, 0.2, 0.1],
            "s1_ana_wmean": [0.2, 0.1, 0.4, 0.1, 0.3, 0.1, 0.1],
            "s1_fwd_ll": [-4.0, -4.1, -2.0, -6.0, -3.0, -5.0, -6.0],
            "s1_fwd_explained": [0.5, 0.45, 0.8, 0.2, 0.7, 0.3, 0.2],
            "in_pubchem": [1, 1, 1, 0, 1, 1, 0],
            "in_coconut": [0, 0, 0, 0, 1, 0, 0],
            "in_lotus": [0, 0, 0, 0, 0, 0, 0],
            "in_hmdb": [0, 0, 0, 0, 0, 0, 0],
            "in_chebi": [0, 0, 0, 0, 0, 0, 0],
            "in_lipidmaps": [0, 0, 0, 0, 0, 0, 0],
            "in_npatlas": [0, 0, 0, 0, 0, 0, 0],
            "in_library": [0, 0, 0, 0, 0, 0, 0],
            "generated": [0, 0, 0, 1, 0, 0, 1],
            "n_routes": [0, 0, 0, 1, 0, 0, 1],
            "np_likeness": [0.0, 0.0, 0.0, np.nan, 1.2, 0.1, np.nan],
            "pc_synonyms": [10, 10, 3, 0, 25, 2, 0],
            "pc_literature": [0, 0, 0, 0, 4, 0, 0],
            "pc_patents": [0, 0, 0, 0, 1, 0, 0],
            "pc_n_cids": [1, 1, 1, 0, 2, 1, 0],
            "coconut_organisms": [0, 0, 0, 0, 3, 0, 0],
            "lotus_organisms": [0, 0, 0, 0, 0, 0, 0],
        }
    )
    return rows, queries


def test_h2_zeroshot_mkey_dedupe_stage2_arms_and_paired_report(tmp_path, deny_cuda):
    rows, queries = _make_2query_fixture()

    # 1. Verify canonical tautomer `mkey` deduplication + absent-truth 0.0 + NaN unscored negative policy:
    # In qid=0, `Q0_D1A` (2.0) and `Q0_D1B` (1.9) share `MK_DUP` above truth `Q0_T` (1.5) -> truth rank is 2 (RR=0.5), NOT 3 (0.333)!
    # In qid=1, `stage2_score` ranks truth 3rd -> RR=1/3.
    rr_leg = compute_query_rr_mkey(rows, queries, "stage2_score")
    np.testing.assert_allclose(rr_leg, [0.5, 1.0 / 3.0], atol=1e-6)
    rr_missing_truth = compute_query_rr_mkey(rows.filter(~((pl.col("qid") == 1) & pl.col("is_true"))), queries, "stage2_score")
    np.testing.assert_allclose(rr_missing_truth, [0.5, 0.0], atol=1e-6)

    # 2. Verify attach_active_scores cleanly overwrites/joins engine parquets 1:1
    sc_dir = tmp_path / "active_scores"
    sc_dir.mkdir()
    rows.select("qid", "ik14", pl.col("fwd_ll").alias("fwd_ll")).write_parquet(sc_dir / "forward_v4.parquet")
    merged = attach_active_scores(rows.drop("fwd_ll"), sc_dir)
    assert "fwd_ll" in merged.columns and len(merged) == len(rows)

    # 3. Verify strictly zero-shot Stage2-v5 scoring across all 3 arms (`noprov`, `nopop`, `capped_prior`) + writer masking + pc_sids ban!
    cache = PanelFeatureCache.from_panel(merged.sort("qid", "ik14"), queries.sort("qid"))
    floors = fit_spread_floors(merged, queries, np.ones(len(queries), dtype=bool), include_s1=True, cache=cache)
    for arm in ARMS:
        X, spec = build_features(merged, queries, floors, arm=arm, include_s1=True, include_shelf_flag=False, cache=cache)
        dtr = lgb.Dataset(X, label=merged["is_true"].cast(pl.Int32).to_numpy(), group=[4, 3], feature_name=list(spec.names))
        bst = lgb.train(
            {"objective": "lambdarank", "num_leaves": 4, "min_child_samples": 1, "min_data_in_bin": 1, "verbose": -1, "n_jobs": 1},
            dtr,
            num_boost_round=3,
        )
        p_def = predict_stage2_zeroshot(merged, queries, boosters=[bst], fold_floors=[floors], arm=arm, include_s1=True, cache=cache)
        p_mw = predict_stage2_zeroshot(merged, queries, boosters=[bst], fold_floors=[floors], arm=arm, include_s1=True, mask_writer=True, cache=cache)
        assert np.isfinite(p_def).all() and np.isfinite(p_mw).all()
        merged = merged.with_columns(pl.Series(f"v5_{arm}", p_def))

    # Hard pc_sids ban check
    with pytest.raises(AssertionError, match="pc_sids"):
        predict_stage2_zeroshot(
            merged.with_columns(pl.lit(0).alias("pc_sids")),
            queries,
            boosters=[bst],
            fold_floors=[floors],
            arm="capped_prior",
        )

    # 4. Verify paired report slices (strata, mass, popularity, adducts, preservation)
    rep = evaluate_paired_table(merged, queries, ["stage2_score", "e2e_rag", "v5_noprov", "v5_nopop", "v5_capped_prior"])
    assert rep["slices"]["all"]["n"] == 2
    assert rep["slices"]["all"]["mrr"]["e2e_rag"] == 1.0
    assert rep["slices"]["all"]["mrr"]["stage2_score"] == pytest.approx(0.41667, abs=1e-4)
    assert "stratum/H2-EnvedaExt" in rep["slices"] and "stratum/H2-ExtZeroCE" in rep["slices"]
    assert "heavy_ge_550" in rep["slices"] and "syn_1_5" in rep["slices"]
    assert rep["preservation_vs_baseline"]["e2e_rag"]["new_top1"] == 2


def test_h2_cost_estimate_on_frozen_manifest(deny_cuda):
    from scripts.fwd_cascade.eval_h2_zeroshot import DEFAULT_H2_DIR

    if not (DEFAULT_H2_DIR / "manifest.json").is_file():
        pytest.skip("Frozen H2 not present")
    est_core = estimate_h2_cost(DEFAULT_H2_DIR, ["H2-EnvedaExt", "H2-ExtZeroCE"])
    est_plus = estimate_h2_cost(DEFAULT_H2_DIR, ["H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy"], c2_only_multiplex=True)
    assert est_core.n_queries == 207 and est_plus.n_queries == 407
    assert est_core.total_gpu_s > 0 and est_plus.total_gpu_s > est_core.total_gpu_s
