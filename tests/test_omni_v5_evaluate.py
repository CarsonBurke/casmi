import polars as pl

from scripts.omni_np.v5_evaluate import POSITION, check_channels, fixed_pairs


def test_readout_position_check_reports_exact_values_and_null_coverage():
    values = {
        "v4_ll": [-2.0, -1.0, None],
        "control_ll": [-2.0000002, -1.0, None],
        **{f"v4_{c}": [1, 2, None] for c in POSITION},
        **{f"control_{c}": [1, 2, None] for c in POSITION},
    }
    rows = pl.DataFrame(values)
    same = check_channels(rows, ("control",))["control"]
    assert all(v == 0 for v in same["unchanged_head_columns"].values())
    assert 0 < same["max_abs_ll_difference"] < 1e-6
    rows = rows.with_columns(pl.col("control_spec_min").fill_null(0))
    changed = check_channels(rows, ("control",))["control"]["unchanged_head_columns"]
    assert changed["spec_min_changed"] == changed["spec_min_null_mask_changed"] == 1


def test_adverse_margins_use_common_coverage_after_selecting_native_rivals():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1, 1], "ik14": ["A", "B", "C", "D", "E"], "is_true": [True, False, False, True, False],
        "v4_ll": [1.0, 3.0, 2.0, 1.0, 2.0], "v4_r": [1.0, -1.0, 5.0, 0.0, 0.0],
        "treatment_ll": [1.0, 3.0, 2.0, 1.0, 2.0], "treatment_r": [0.0, 1.0, -5.0, 1.0, None],
    }).with_columns(v4_score=pl.col("v4_ll") + pl.col("v4_r"),
                    treatment_score=pl.col("treatment_ll") + pl.col("treatment_r"))
    counts = fixed_pairs(rows, pl.DataFrame({"qid": [0, 1]}), {"all": pl.lit(True)}, ("v4", "treatment"))["all"]
    assert counts["v4_selected_pairs"] == 2
    assert counts["common_finite_pairs"] == 1
    assert counts["treatment_r_adverse"] == 1
    assert counts["v4_r_adverse"] == 0


def test_pathway_read_can_change_both_native_ll_and_r_with_identical_scan_counts():
    from scripts.omni_np.v5_evaluate import PATHWAY_ARMS, pairings

    rows = pl.DataFrame({
        "v4_ll": [-2.0, None], "early_ll": [-1.0, None], "late_ll": [-1.5, None],
        "v4_n_spec": [2, None], "early_n_spec": [2, None], "late_n_spec": [2, None],
    })
    inv = check_channels(rows, PATHWAY_ARMS)
    assert inv["early"]["max_abs_ll_difference"] == 1.0
    assert inv["late"]["max_abs_ll_difference"] == .5
    assert inv["early"]["unchanged_head_columns"]["n_spec_changed"] == 0
    assert ("early", "late") in pairings(PATHWAY_ARMS)


def test_energy_strata_use_the_physical_bag_and_drop_unreported_ce(tmp_path):
    import numpy as np

    from scripts.omni_np.v5_evaluate import energy_strata

    path = tmp_path / "ce.npy"
    np.save(path, np.array([[float("nan"), float("nan")], [21., float("nan")], [21., 49.]]))
    bags = pl.DataFrame({"qid": [8, 2, 4], "spectra": [[0], [1, 0], [2, 1]]})
    queries, groups = energy_strata(bags.select("qid").sort("qid"), bags, path, [])
    assert queries.filter(groups["no_reported_energy"])["qid"].to_list() == [8]
    assert queries.filter(groups["one_reported_value"])["qid"].to_list() == [2]
    assert queries.filter(groups["raw_energy_span_ge20"])["qid"].to_list() == [4]
