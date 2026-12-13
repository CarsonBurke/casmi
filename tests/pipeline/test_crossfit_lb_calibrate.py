from __future__ import annotations

import numpy as np

from casmi.pipeline.crossfit import lb_calibrate


def test_default_probe_constraints_are_feasible_and_enforced():
    cons = lb_calibrate.default_probe_constraints()
    rng = np.random.default_rng(7)
    n_sys = 10
    n_col = len(lb_calibrate.STRATA)
    w_true = np.array([0.15, 0.03, 0.42, 0.01, 0.09, 0.08, 0.05, 0.17], dtype=np.float64)
    assert abs(w_true.sum() - 1.0) < 1e-12
    assert (cons.g @ w_true <= cons.h + 1e-12).all()
    a = rng.uniform(0.0, 0.9, size=(n_sys, n_col))
    a[:, -1] = 0.0
    y = a @ w_true
    w_hat = lb_calibrate.fit_simplex(a, y, constraints=cons, ridge=1e-6)
    assert abs(w_hat.sum() - 1.0) < 1e-9
    assert (w_hat >= -1e-9).all()
    assert (cons.g @ w_hat <= cons.h + 1e-7).all()
    assert np.max(np.abs(a @ w_hat - y)) < 1e-4


def test_probe_constraints_tighten_admissible_interval_and_preserve_truth():
    cons = lb_calibrate.default_probe_constraints()
    w_true = np.array([0.15, 0.02, 0.40, 0.01, 0.10, 0.07, 0.05, 0.20], dtype=np.float64)
    a = np.array([
        [0.93, 0.86, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.75, 0.01, 0.72, 0.01, 0.00, 0.15, 0.01, 0.00],
        [0.78, 0.00, 0.75, 0.17, 0.11, 0.00, 0.00, 0.00],
        [0.02, 0.05, 0.01, 0.00, 0.00, 0.12, 0.02, 0.00],
    ], dtype=np.float64)
    y = a @ w_true
    probe = np.array([0.93, 0.85, 0.45, 0.35, 0.20, 0.15, 0.10, 0.00], dtype=np.float64)
    truth = float(probe @ w_true)
    lo_u, hi_u = lb_calibrate.admissible_interval(a, y, probe, slack=0.01, constraints=None)
    lo_c, hi_c = lb_calibrate.admissible_interval(a, y, probe, slack=0.01, constraints=cons)
    assert lo_u <= truth <= hi_u
    assert lo_c <= truth <= hi_c
    assert (hi_c - lo_c) < (hi_u - lo_u)


def test_evaluate_calibration_returns_exact_loo_and_lofo_metrics():
    cons = lb_calibrate.default_probe_constraints()
    w_true = np.array([0.16, 0.02, 0.38, 0.01, 0.08, 0.08, 0.07, 0.20], dtype=np.float64)
    rng = np.random.default_rng(123)
    vecs, scores, fams = {}, {}, {}
    for i in range(8):
        v = rng.uniform(0.0, 0.95, size=len(lb_calibrate.STRATA))
        v[-1] = 0.0
        name = f"sys_{i}"
        vecs[name] = v.tolist()
        scores[name] = float(v @ w_true)
        fams[name] = f"fam_{i % 4}"
    res = lb_calibrate.evaluate_calibration(vecs, scores, fams, constraints=cons, ridge=1e-6, slack=0.01)
    assert res["in_sample"]["r2"] > 0.999
    assert res["loo"]["r2"] > 0.98
    assert res["loo"]["rmse"] < 0.01
    assert res["lofo"]["r2"] > 0.95
    assert res["loo"]["pairwise_accuracy"] == 1.0


def test_ivw_combine_does_not_collapse_on_small_zero_variance_slice():
    got = lb_calibrate._ivw_combine([(0.0, 0.0, 5, 4), (0.30, 0.06, 30, 26)])
    assert got["rr"] > 0.15
    assert got["bags"] == 35
    assert got["clusters"] == 30
