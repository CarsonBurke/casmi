from __future__ import annotations

import importlib.util

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, lb_calibrate


def test_default_probe_constraints_are_feasible_and_enforced():
    cons = lb_calibrate.default_probe_constraints()
    rng = np.random.default_rng(7)
    n_sys = 12
    n_col = len(lb_calibrate.STRATA)
    w_true = np.array([0.15, 0.03, 0.12, 0.30, 0.01, 0.09, 0.08, 0.05, 0.07, 0.10], dtype=np.float64)
    assert abs(w_true.sum() - 1.0) < 1e-12
    assert (cons.g @ w_true <= cons.h + 1e-12).all()
    a = rng.uniform(0.0, 0.9, size=(n_sys, n_col))
    a[:, -2:] = 0.0
    y = a @ w_true
    w_hat = lb_calibrate.fit_simplex(a, y, constraints=cons, ridge=1e-6)
    assert abs(w_hat.sum() - 1.0) < 1e-9
    assert (w_hat >= -1e-9).all()
    assert (cons.g @ w_hat <= cons.h + 1e-6).all()
    assert np.max(np.abs(a @ w_hat - y)) < 1e-4


def test_fit_simplex_ridge_centers_on_uniform_not_lp_vertex():
    cons = lb_calibrate.default_probe_constraints()
    a = np.zeros((1, len(lb_calibrate.STRATA)), dtype=np.float64)
    y = np.zeros(1, dtype=np.float64)
    w_hat = lb_calibrate.fit_simplex(a, y, constraints=cons, ridge=1.0)
    assert abs(w_hat[lb_calibrate.STRATUM_IDX["c1_np"]] - w_hat[lb_calibrate.STRATUM_IDX["c1_other"]]) < 1e-4
    assert w_hat[lb_calibrate.STRATUM_IDX["c3_np"]] > 0.05
    assert w_hat[lb_calibrate.STRATUM_IDX["c3_other"]] > 0.05


def test_probe_constraints_tighten_admissible_interval_and_preserve_truth():
    cons = lb_calibrate.default_probe_constraints()
    w_true = np.array([0.15, 0.02, 0.12, 0.28, 0.01, 0.10, 0.07, 0.05, 0.10, 0.10], dtype=np.float64)
    a = np.array([
        [0.93, 0.86, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.75, 0.01, 0.90, 0.55, 0.01, 0.00, 0.15, 0.01, 0.00, 0.00],
        [0.78, 0.00, 0.90, 0.62, 0.17, 0.11, 0.00, 0.00, 0.00, 0.00],
        [0.02, 0.05, 0.05, 0.01, 0.00, 0.00, 0.12, 0.02, 0.00, 0.00],
    ], dtype=np.float64)
    y = a @ w_true
    probe = np.array([0.93, 0.85, 0.45, 0.40, 0.35, 0.20, 0.15, 0.10, 0.00, 0.00], dtype=np.float64)
    truth = float(probe @ w_true)
    lo_u, hi_u = lb_calibrate.admissible_interval(a, y, probe, slack=0.01, constraints=None)
    lo_c, hi_c = lb_calibrate.admissible_interval(a, y, probe, slack=0.01, constraints=cons)
    assert lo_u <= truth <= hi_u
    assert lo_c <= truth <= hi_c
    assert (hi_c - lo_c) < (hi_u - lo_u)


def test_evaluate_calibration_handles_noisy_s_min_without_interval_collapse():
    cons = lb_calibrate.default_probe_constraints()
    w_true = np.array([0.16, 0.02, 0.12, 0.26, 0.01, 0.08, 0.08, 0.07, 0.10, 0.10], dtype=np.float64)
    rng = np.random.default_rng(42)
    vecs, scores, fams = {}, {}, {}
    for i in range(12):
        v = rng.uniform(0.0, 0.95, size=len(lb_calibrate.STRATA))
        v[-2:] = 0.0
        name = f"sys_{i}"
        vecs[name] = v.tolist()
        scores[name] = float(np.clip(v @ w_true + rng.normal(0.0, 0.025), 0.0, 1.0))
        fams[name] = f"fam_{i % 4}"
    res = lb_calibrate.evaluate_calibration(vecs, scores, fams, constraints=cons, ridge=1e-4, slack=0.015)
    assert res["effective_slack"] >= res["min_feasible_slack"] + 0.015 - 1e-9
    widths = [d["width"] for d in res["loo"]["by_system"].values()]
    assert min(widths) > 0.02


def test_excluding_families_drops_matching_constraints_in_loo():
    cons = lb_calibrate.default_probe_constraints()
    no_lib = cons.excluding_families({"public library search"})
    assert no_lib is not None
    assert "c1_upper_0.22" not in no_lib.labels
    assert "c2_np_lowlit_upper_0.08" in no_lib.labels
    no_w1 = cons.excluding_families({"W1/.510/v13"})
    assert no_w1 is None


def test_ivw_combine_does_not_collapse_on_small_zero_variance_slice():
    got = lb_calibrate._ivw_combine([(0.0, 0.0, 5, 4), (0.30, 0.06, 30, 26)])
    assert got["rr"] > 0.15
    assert got["se"] > 0.02
    assert got["bags"] == 35
    assert got["clusters"] == 30


def test_ivw_combine_does_not_overweight_singleton_nan_se():
    got = lb_calibrate._ivw_combine([(0.62, 0.22, 5, 4), (1.0, float("nan"), 1, 1)])
    assert got["rr"] < 0.75
    assert got["bags"] == 6
    assert got["clusters"] == 5


def test_excluding_systems_keeps_libsearch_constraint_for_analog_loo():
    cons = lb_calibrate.default_probe_constraints()
    no_analog = cons.excluding_systems({"analog"}, {"public library search"})
    assert no_analog is not None
    assert "c1_upper_0.22" in no_analog.labels
    no_lib = cons.excluding_systems({"libsearch"}, {"public library search"})
    assert no_lib is not None
    assert "c1_upper_0.22" not in no_lib.labels


def test_compare_systems_paired_bootstrap_and_admissible_delta():
    n_bags = 40
    ann = pl.DataFrame({
        "bag": pl.Series(range(n_bags), dtype=pl.UInt32),
        "cluster": pl.Series([i % 20 for i in range(n_bags)], dtype=pl.Int64),
        "fold": pl.Series([0] * n_bags, dtype=pl.Int8),
        "class": pl.Series([1] * 20 + [2] * 20, dtype=pl.Int8),
        "kind": ["np"] * 20 + ["other"] * 20,
        "tims": [True] * n_bags,
        "cell": ["present|np|timstof"] * 20 + ["present|other|timstof"] * 20,
        "domain": ["timstof"] * n_bags,
        "population": [None] * n_bags,
        "cat_stratum": ["pc_highlit"] * 20 + ["pc_lowlit"] * 20,
        "absent": [False] * n_bags,
        "design_weight": [1.0] * n_bags,
        "literature": [500.0] * 20 + [0.0] * 20,
    })
    rr_a = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.40] * 20 + [0.60] * 20})
    rr_b = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.60] * 20 + [0.65] * 20})
    w = {s: 0.0 for s in lb_calibrate.STRATA}
    w["c1_np"] = 0.5
    w["c2_other_lowlit"] = 0.5
    got = lb_calibrate.compare_systems(ann, rr_a, rr_a, rr_b, rr_b, w, draws=500, seed=1)
    assert abs(got["delta"] - 0.125) < 1e-9
    assert got["shared_class_bags"] == n_bags
    assert got["ci95"][0] > 0.12


def test_judge_issued_handles_empty_predictions_and_rank_ties():
    spec = importlib.util.spec_from_file_location("lb_cal_cli", ROOT / "scripts/crossfit/lb_calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table = pl.DataFrame({"bag": pl.Series([0, 1, 2], dtype=pl.UInt32), "key": ["K0", "K1", "K2"]})
    wanted = pl.DataFrame({"bag": pl.Series([0, 1, 2], dtype=pl.UInt32), "molecule_id": ["m0", "m1", "m2"]})
    issued = pl.DataFrame({
        "molecule_id": ["m0", "m0", "m1", "m1"],
        "rank": pl.Series([0, 0, 0, 1], dtype=pl.Int32),
        "key": ["K0", "WRONG", "WRONG", "K1"],
    })
    got = mod._judge_issued(issued, table, wanted).sort("bag")
    assert got["bag"].to_list() == [0, 1, 2]
    rr = got["rr"].to_list()
    assert abs(rr[0] - 0.75) < 1e-6
    assert abs(rr[1] - 0.5) < 1e-6
    assert rr[2] == 0.0


def test_in_pubchem_lower_bound_enforced_and_feasible():
    cons = lb_calibrate.default_probe_constraints()
    assert "in_pubchem_total_lower_0.447" in cons.labels
    x0 = lb_calibrate._feasible_point(len(lb_calibrate.STRATA), cons)
    assert lb_calibrate._is_feasible(x0, cons)
    in_pc_idx = [
        lb_calibrate.STRATUM_IDX[s]
        for s in ("c1_np", "c1_other", "c2_np_highlit", "c2_np_modlit", "c2_np_lowlit", "c2_other_highlit", "c2_other_lowlit")
    ]
    assert float(np.sum(x0[in_pc_idx])) >= 0.447 - 1e-6


def test_apply_delta_is_monotonic_under_uniform_gain():
    a = lb_calibrate._apply_delta({"bags": 17, "clusters": 8, "rr": 0.581, "se": 0.10}, {"delta": 0.12, "se_delta": 0.04})
    b = lb_calibrate._apply_delta({"bags": 17, "clusters": 8, "rr": 0.641, "se": 0.10}, {"delta": 0.12, "se_delta": 0.04})
    assert abs((b["rr"] - a["rr"]) - 0.060) < 1e-9
    assert b["rr"] > a["rr"]


def test_compare_systems_separates_c12_delta_from_c3():
    n_bags = 30
    ann = pl.DataFrame({
        "bag": pl.Series(range(n_bags), dtype=pl.UInt32),
        "cluster": pl.Series([i % 15 for i in range(n_bags)], dtype=pl.Int64),
        "fold": pl.Series([0] * n_bags, dtype=pl.Int8),
        "class": pl.Series([2] * 15 + [3] * 15, dtype=pl.Int8),
        "kind": ["other"] * 15 + ["np"] * 15,
        "tims": [True] * 15 + [False] * 15,
        "cell": ["present|other|timstof"] * 15 + ["absent|np|qtof"] * 15,
        "domain": ["timstof"] * 15 + ["qtof"] * 15,
        "population": [None] * n_bags,
        "cat_stratum": ["pc_lowlit"] * 15 + ["absent"] * 15,
        "absent": [False] * 15 + [True] * 15,
        "design_weight": [1.0] * n_bags,
        "literature": [0.0] * n_bags,
    })
    rr_a = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.70] * 15 + [0.00] * 15})
    rr_b = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.60] * 15 + [0.30] * 15})
    w = {s: 0.0 for s in lb_calibrate.STRATA}
    w["c2_other_lowlit"] = 0.5
    w["c3_np"] = 0.5
    got = lb_calibrate.compare_systems(ann, rr_a, rr_a, rr_b, rr_b, w, draws=400, seed=3)
    assert abs(got["delta"] - 0.10) < 1e-9
    assert abs(got["delta_c12"] - (-0.05)) < 1e-9
    assert got["ci95_c12"][1] < 0.0


def test_sensitivity_priors_sum_to_one_and_compare_detects_win():
    for name, wmap in lb_calibrate.SENSITIVITY_PRIORS.items():
        assert set(wmap.keys()) == set(lb_calibrate.SENSITIVITY_STRATA), name
        assert abs(sum(wmap.values()) - 1.0) < 1e-9, name
        assert wmap["c1_np"] >= 2.0 * wmap["c1_other"]
        assert wmap["c2_np_highlit_pool"] + wmap["c2_np_modlit_pool"] <= 0.20 + 1e-9

    n_bags = 40
    ann = pl.DataFrame({
        "bag": pl.Series(range(n_bags), dtype=pl.UInt32),
        "cluster": pl.Series([i % 20 for i in range(n_bags)], dtype=pl.Int64),
        "fold": pl.Series([0] * n_bags, dtype=pl.Int8),
        "class": pl.Series([1] * 20 + [2] * 20, dtype=pl.Int8),
        "kind": ["np"] * 20 + ["other"] * 20,
        "tims": [True] * n_bags,
        "cell": ["present|np|timstof"] * 20 + ["present|other|timstof"] * 20,
        "domain": ["timstof"] * n_bags,
        "population": [None] * n_bags,
        "cat_stratum": ["pc_highlit"] * 20 + ["pc_lowlit"] * 20,
        "absent": [False] * n_bags,
        "design_weight": [1.0] * n_bags,
        "literature": [500.0] * 20 + [0.0] * 20,
    })
    rr_a = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.40] * 20 + [0.60] * 20})
    rr_b = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.70] * 20 + [0.75] * 20})
    got = lb_calibrate.compare_sensitivity_priors(ann, rr_a, rr_a, rr_b, rr_b, fold=0, draws=400, seed=5)
    assert got["passes_gate"]
    assert got["min_delta"] > 0.05
    assert not got["fame_driven"]

    rr_c1_only = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.90] * 20 + [0.60] * 20})
    got_c1 = lb_calibrate.compare_sensitivity_priors(ann, rr_a, rr_a, rr_c1_only, rr_a, fold=0, draws=400, seed=5)
    assert not got_c1["fame_driven"]
    assert got_c1["passes_gate"]

    rr_fame = pl.DataFrame({"bag": pl.Series(range(n_bags), dtype=pl.UInt32), "rr": [0.90] * 20 + [0.60] * 20})
    got_f = lb_calibrate.compare_sensitivity_priors(ann, rr_a, rr_a, rr_fame, rr_fame, fold=0, draws=400, seed=5)
    assert got_f["fame_driven"]
    assert not got_f["passes_gate"]


def test_discounted_calibration_recovers_learned_discount():
    cons = lb_calibrate.tight_probe_constraints()
    w_true = np.array([0.14, 0.04, 0.10, 0.25, 0.02, 0.09, 0.04, 0.07, 0.15, 0.10], dtype=np.float64)
    assert abs(w_true.sum() - 1.0) < 1e-12
    assert (cons.g @ w_true <= cons.h + 1e-12).all()
    rng = np.random.default_rng(11)
    c23 = np.array([s not in ("c1_np", "c1_other") for s in lb_calibrate.STRATA], dtype=bool)
    vecs, scores, learned = {}, {}, {}
    for i in range(10):
        v = rng.uniform(0.0, 0.9, size=len(lb_calibrate.STRATA))
        v[-2:] = 0.0
        is_l = i >= 5
        name = f"s{i}"
        vecs[name] = v.tolist()
        learned[name] = is_l
        v_eff = v * np.where(c23, 0.70, 1.0) if is_l else v
        scores[name] = float(v_eff @ w_true)
    got = lb_calibrate.evaluate_discounted_calibration(vecs, scores, learned, constraints=cons)
    assert abs(got["best_alpha"] - 0.70) <= 0.02
    assert got["min_feasible_slack"] < 1e-3
    assert "loo" in got


def test_annotate_panel_filters_bad_mass_bags():
    class _FakeCat:
        n = 2
        manifest = {"prior": ["in_pubchem", "in_coconut", "in_lotus", "log1p_pc_literature"]}
        prior = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    panel_bags = pl.DataFrame({
        "bag": pl.Series([1, 2], dtype=pl.UInt32),
        "mol_id": pl.Series([10, 20], dtype=pl.Int64),
        "cell": ["present|np|qtof", "present|np|timstof"],
        "domain": ["qtof", "timstof"],
    })
    table = pl.DataFrame({
        "bag": pl.Series([1, 2], dtype=pl.UInt32),
        "truth_row": pl.Series([0, 1], dtype=pl.Int64),
        "absent": [False, False],
        "ppm": [150000.0, 1.0],
        "mass_ok": [False, True],
    })
    clean = lb_calibrate.annotate_panel(panel_bags, table=table, cat=_FakeCat(), fame_table=pl.DataFrame(), mass_ok_only=True)
    raw = lb_calibrate.annotate_panel(panel_bags, table=table, cat=_FakeCat(), fame_table=pl.DataFrame(), mass_ok_only=False)
    assert clean["bag"].to_list() == [2]
    assert raw["bag"].to_list() == [1, 2]
