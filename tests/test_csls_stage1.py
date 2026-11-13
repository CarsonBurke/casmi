import numpy as np
import polars as pl

from casmi.studies.csls import csls_scores
from casmi.studies.stage1_audit import cheap_formula_rank, compare_lists


def test_csls_units_and_penalty_direction():
    scores = csls_scores(np.array([5.0, 5.0]), np.array([0.1, 0.3]), np.array([0.5, 0.8]), 20.0)
    assert scores["inv_csls_all"][0] > scores["inv_csls_all"][1]
    np.testing.assert_allclose(scores["inv_csls_top32_scaled"], [0.0, -3.0])
    np.testing.assert_allclose(scores["neg_hub_top32"], [-0.5, -0.8])


def test_cheap_formula_has_no_truth_or_xe_dependency_and_missing_scores_finite():
    t = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "formula": ["A", "A", "B"],
            "inv_mean": [1.0, 2.0, 3.0],
            "ana_max": [None, None, None],
            "lib_sim_max": [None, None, None],
            "xe_mean": [100.0, 99.0, 0.0],
        },
        schema_overrides={"ana_max": pl.Float64, "lib_sim_max": pl.Float64},
    )
    got = cheap_formula_rank(t)
    assert got["formula"].to_list() == ["B", "A"]
    assert got["formula_rank"].to_list() == [1, 2]
    assert got["cheap"].is_finite().all()


def test_shortlist_overlap_and_recall_do_not_depend_on_score_table_row_order():
    t = pl.DataFrame(
        {"qid": [1, 1, 1, 2], "ik14": ["a", "b", "c", "d"], "is_true": [False, True, False, False]}
    )
    c = t.select("qid", "ik14").with_columns(rank_score=pl.Series([0.0, 1.0, 2.0, 1.0]))
    a = t.select("qid", "ik14").with_columns(rank_score=pl.Series([2.0, 1.0, 0.0, 1.0]))
    r = compare_lists(t, c.reverse(), a.reverse()).sort("qid")
    assert r["control_recall500"].to_list() == [True, False]
    assert r["no_xe_recall500"].to_list() == [True, False]
    assert r["top5_overlap"].to_list() == [3, 1]
    assert r["top5_count"].to_list() == [3, 1]


def test_recall500_detects_truth_leaving_the_budget():
    n = 502
    t = pl.DataFrame(
        {"qid": [7] * n, "ik14": [f"k{i:04}" for i in range(n)], "is_true": [True] + [False] * (n - 1)}
    )
    control = t.select("qid", "ik14").with_columns(rank_score=pl.Series(np.arange(n, 0, -1, dtype=float)))
    arm = control.with_columns(
        pl.when(pl.col("ik14") == "k0000").then(-1.0).otherwise(pl.col("rank_score")).alias("rank_score")
    )
    result = compare_lists(t, control, arm)
    assert result["control_recall500"].item()
    assert not result["no_xe_recall500"].item()
    assert result["top5_overlap"].item() == 4


def test_nonfinite_stage1_scores_are_rejected():
    import pytest

    t = pl.DataFrame({"qid": [1], "ik14": ["k"], "is_true": [True]})
    control = t.select("qid", "ik14").with_columns(rank_score=pl.lit(0.0))
    arm = control.with_columns(rank_score=pl.lit(float("nan")))
    with pytest.raises(ValueError, match="coverage"):
        compare_lists(t, control, arm)


def test_compute_counts_weight_spectra_and_bound_existing_dedup():
    from casmi.studies.stage1_audit import workload_counts

    full = pl.DataFrame({"qid": [1, 2], "len": [500, 500]})
    short = pl.DataFrame({"qid": [1, 2], "len": [20, 10]})
    spectra = pl.DataFrame({"qid": [1, 2], "n_spectra": [1, 3]})
    got = workload_counts(full, short, spectra, full_unique=10, short_unique=5, block=100)
    assert got["full"]["logical_spectrum_candidate_pairs"] == 2000
    assert got["shortlist"]["logical_spectrum_candidate_pairs"] == 50
    assert got["logical_crosshead_and_fragment_matching_pair_reduction"] == 40
    assert got["full"]["existing_molecule_encodes_lower_bound"] == 10
    assert got["full"]["existing_molecule_encodes_upper_bound"] == 19
    assert got["hypothetical_naive_molecule_evaluation_reduction"] == 100
    assert not got["naive_ratio_is_new_caching_speedup"]


def test_shortlist_boundary_ties_use_original_pool_order_not_lexical_keys():
    keys = ["z_truth"] + [f"a{i:03}" for i in range(500)]
    t = pl.DataFrame({"qid": [1] * 501, "ik14": keys, "is_true": [True] + [False] * 500})
    scores = t.select("qid", "ik14").with_columns(rank_score=pl.lit(1.0))
    first = compare_lists(t, scores.reverse(), scores.reverse())
    last = compare_lists(t.reverse(), scores, scores)
    assert first["control_recall500"].item()
    assert not last["control_recall500"].item()
    assert first["control_boundary_tie500"].item()
    assert first["control_boundary_tie5"].item()
