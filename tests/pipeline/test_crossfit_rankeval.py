from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.core.chem import metric_key
from casmi.core.metric import expected_rr
from casmi.pipeline.crossfit import component, rankeval


def _probe_stats_clean() -> dict:
    return {
        "public": {"prior": 0.121, "np_first": 0.173, "np_last": 0.010},
        "strata": {
            "np|annotated|public": {
                "molecules": 2000,
                "prior": 0.18,
                "prior_sq": 0.18**2 + 0.04,
                "np_first": 0.42,
                "np_first_sq": 0.42**2 + 0.06,
                "np_last": 0.015,
                "np_last_sq": 0.015**2 + 0.005,
            },
            "np|annotated|e180": {
                "molecules": 24,
                "prior": 0.22,
                "prior_sq": 0.22**2 + 0.04,
                "np_first": 0.46,
                "np_first_sq": 0.46**2 + 0.06,
                "np_last": 0.020,
                "np_last_sq": 0.020**2 + 0.005,
            },
            "np|unannotated|public": {
                "molecules": 800,
                "prior": 0.05,
                "prior_sq": 0.05**2 + 0.02,
                "np_first": 0.28,
                "np_first_sq": 0.28**2 + 0.05,
                "np_last": 0.008,
                "np_last_sq": 0.008**2 + 0.003,
            },
            "other|public": {
                "molecules": 1500,
                "prior": 0.25,
                "prior_sq": 0.25**2 + 0.05,
                "np_first": 0.06,
                "np_first_sq": 0.06**2 + 0.02,
                "np_last": 0.020,
                "np_last_sq": 0.020**2 + 0.005,
            },
            "other|e180": {
                "molecules": 250,
                "prior": 0.20,
                "prior_sq": 0.20**2 + 0.05,
                "np_first": 0.05,
                "np_first_sq": 0.05**2 + 0.02,
                "np_last": 0.018,
                "np_last_sq": 0.018**2 + 0.005,
            },
        },
    }


def _fast_cfg(**overrides) -> rankeval.GateConfig:
    base = dict(draws=256, candidates=4000, seed=12345)
    base.update(overrides)
    return rankeval.GateConfig(**base)


def _make_roster(
    counts: dict[tuple[str, str], int],
    *,
    start_bag: int = 0,
    start_mol: int = 0,
    start_cluster: int = 0,
) -> pl.DataFrame:
    rows: list[dict] = []
    b = start_bag
    m = start_mol
    c = start_cluster
    for (pg, dom), n in counts.items():
        for _ in range(n):
            rows.append(
                {
                    "bag": b,
                    "mol_id": m,
                    "cluster": c,
                    "probe_group": pg,
                    "domain": dom,
                    "domain_group": f"{pg}|{dom}",
                    "absent": pg == "absent",
                }
            )
            b += 1
            m += 1
            c += 1
    return pl.DataFrame(rows)


def _bag_scores_df(bags: np.ndarray, rrs: np.ndarray, null_scores: np.ndarray | None = None) -> pl.DataFrame:
    cols: dict[str, np.ndarray] = {
        "bag": np.asarray(bags, dtype=np.int64),
        "rr": np.asarray(rrs, dtype=np.float64),
    }
    if null_scores is not None:
        cols["null_score"] = np.asarray(null_scores, dtype=np.float64)
    return pl.DataFrame(cols)


def test_clean_scan_slices_regimes_and_shared_filtering():
    packed = {
        "manifest": {"adducts": ["[M+H]+", "[M-H]-", "[M+Na]+"]},
        "row_of": np.array([6, 5, 4, 3, 2, 1, 0], dtype=np.int64),
        "has_ce": np.array([True, False, True, False, True, True, False], dtype=bool),
        "positive": np.array([True, False, True, False, True, True, True], dtype=bool),
        "adduct": np.array([0, 1, 2, 1, 2, 0, 0], dtype=np.int64),
        "shared": np.array([False, False, False, False, False, True, True], dtype=bool),
    }
    table = pl.DataFrame(
        {
            "bag": [0, 1, 2, 3, 4, 5],
            "scans": [
                [],
                [0, 1],
                [6, 1],
                [5, 3],
                [6, 5, 4],
                [4, 2, 2, 4],
            ],
        }
    )
    out = rankeval.clean_scan_slices(table, packed)
    assert out["n_clean_scans"].to_list() == [0, 0, 1, 2, 3, 4]
    assert out["n_scans_bin"].to_list() == ["0", "0", "1", "2-3", "2-3", "4+"]
    assert out["ce_regime"].to_list() == ["empty", "empty", "all_ce", "no_ce", "partial_ce", "all_ce"]
    assert out["polarity_regime"].to_list() == ["empty", "empty", "pos_only", "neg_only", "mixed", "pos_only"]
    assert out["adduct_regime"].to_list() == ["empty", "empty", "H_pos_only", "H_neg_only", "mixed", "other_single"]

    empty_out = rankeval.clean_scan_slices(pl.DataFrame(schema={"bag": pl.Int64, "scans": pl.List(pl.Int64)}), packed)
    assert empty_out.height == 0
    assert empty_out.columns == ["n_clean_scans", "n_scans_bin", "ce_regime", "polarity_regime", "adduct_regime"]


def test_annotate_roster_groups_store_dropped_and_catalogue():
    cat = SimpleNamespace(
        manifest={"prior": ["other", "log1p_pc_literature"]},
        prior=np.array([[0.0, 2.5], [0.0, 0.0], [1.0, 1.2], [0.0, 0.0]], dtype=np.float64),
    )
    packed = {
        "manifest": {"adducts": ["[M+H]+", "[M-H]-"]},
        "has_ce": np.array([True, False], dtype=bool),
        "positive": np.array([True, False], dtype=bool),
        "adduct": np.array([0, 1], dtype=np.int64),
        "shared": np.array([False, True], dtype=bool),
    }
    raw = pl.DataFrame(
        {
            "bag": [0, 1, 2, 3, 4, 5, 6],
            "truth_row": [0, 1, 2, 3, -1, 0, 0],
            "np": [True, True, False, False, False, False, True],
            "absent": [False, False, False, False, True, False, False],
            "synth": [False, False, False, False, False, True, False],
            "libs": [
                ["enveda-np-examples"],
                ["gnps"],
                ["enveda-180"],
                ["gnps"],
                ["enveda-180"],
                ["gnps"],
                ["gnps"],
            ],
            "domain": ["timstof", "public", "timstof", "public", "timstof", "public", "public"],
            "n_heavy": [10, 20, 30, 40, 50, 60, 100],
            "store_dropped": [False, False, False, False, False, False, True],
            "scans": [[0], [0, 1], [1], [0], [], [0], [0]],
        }
    )
    ann = rankeval.annotate_roster(raw, cat=cat, packed=packed)
    assert ann.height == 6
    assert ann["bag"].to_list() == [0, 1, 2, 3, 4, 5]
    assert ann["annotated"].to_list() == [True, False, True, False, False, True]
    assert ann["is_e180"].to_list() == [False, False, True, False, True, False]
    assert ann["is_npx"].to_list() == [True, False, False, False, False, False]
    assert ann["probe_group"].to_list() == [
        "np_annotated",
        "np_unannotated",
        "other_e180",
        "other_public",
        "absent",
        "synth",
    ]
    assert ann["domain_group"].to_list() == [
        "np_annotated|timstof",
        "np_unannotated|public",
        "other_e180|timstof",
        "other_public|public",
        "absent|timstof",
        "synth|public",
    ]
    assert ann["heavy"].to_list() == [False, False, False, False, True, True]
    assert ann["n_clean_scans"].to_list() == [1, 1, 0, 1, 0, 1]
    assert ann["ce_regime"].to_list() == ["all_ce", "all_ce", "empty", "all_ce", "empty", "all_ce"]


def test_lb_posterior_molecule_weighted_vs_equal_distortion():
    base = _probe_stats_clean()
    pub_np_heavy = {"prior": 0.17, "np_first": 0.34, "np_last": 0.015}
    skewed = {
        "public": pub_np_heavy,
        "strata": {k: dict(v) for k, v in base["strata"].items()},
    }
    skewed["strata"]["np|annotated|e180"] = {
        "molecules": 24,
        "prior": 0.80,
        "prior_sq": 0.80**2 + 0.03,
        "np_first": 0.90,
        "np_first_sq": 0.90**2 + 0.03,
        "np_last": 0.10,
        "np_last_sq": 0.10**2 + 0.005,
    }
    pub_only = {
        "public": pub_np_heavy,
        "strata": {k: dict(v) for k, v in base["strata"].items() if k != "np|annotated|e180"},
    }

    p_ref = rankeval.lb_posterior_draws(pub_only, draws=1024, candidates=12_000, seed=77, mode="molecule_weighted")
    p_mol = rankeval.lb_posterior_draws(skewed, draws=1024, candidates=12_000, seed=77, mode="molecule_weighted")
    p_eq = rankeval.lb_posterior_draws(skewed, draws=1024, candidates=12_000, seed=77, mode="equal")

    ref_med = p_ref["quantiles"]["np_annotated"][1]
    mol_med = p_mol["quantiles"]["np_annotated"][1]
    eq_med = p_eq["quantiles"]["np_annotated"][1]
    assert abs(mol_med - ref_med) < 0.025
    assert abs(eq_med - ref_med) > 0.15
    assert abs(eq_med - ref_med) > 5.0 * abs(mol_med - ref_med)


def test_lb_posterior_raw_probes_cov_fixed_absent_and_reproducibility():
    rng = np.random.default_rng(101)
    cov_true = np.array([[0.04, 0.025, -0.005], [0.025, 0.06, -0.006], [-0.005, -0.006, 0.005]])
    raw_probes = {
        "np_annotated": rng.multivariate_normal([0.18, 0.42, 0.015], cov_true, size=200),
        "np_unannotated": rng.multivariate_normal([0.05, 0.28, 0.008], cov_true * 0.5, size=150),
        "other_public": rng.multivariate_normal([0.25, 0.06, 0.020], cov_true * 0.8, size=180),
        "other_e180": rng.multivariate_normal([0.20, 0.05, 0.018], cov_true * 0.8, size=100),
        "absent": np.zeros((50, 3), dtype=np.float64),
    }
    pub = {"prior": 0.121, "np_first": 0.173, "np_last": 0.010}
    p_raw_1 = rankeval.lb_posterior_draws(None, public=pub, raw_probes=raw_probes, draws=512, candidates=6000, seed=55)
    p_raw_2 = rankeval.lb_posterior_draws(None, public=pub, raw_probes=raw_probes, draws=512, candidates=6000, seed=55)
    assert np.array_equal(p_raw_1["weights"], p_raw_2["weights"])
    assert p_raw_1["ess"] == p_raw_2["ess"]
    assert p_raw_1["quantiles"] == p_raw_2["quantiles"]
    assert p_raw_1["best_weights"] == p_raw_2["best_weights"]
    assert p_raw_1["weights"].shape == (512, len(rankeval.PROBE_GROUPS))
    assert np.allclose(p_raw_1["weights"].sum(axis=1), 1.0, atol=1e-12)
    assert (p_raw_1["weights"] >= 0.0).all()
    assert p_raw_1["ess"] > 1.0
    for g in rankeval.PROBE_GROUPS:
        q05, q50, q95 = p_raw_1["quantiles"][g]
        assert q05 <= q50 <= q95

    p_sum = rankeval.lb_posterior_draws(_probe_stats_clean(), draws=512, candidates=6000, seed=55)
    assert np.allclose(p_sum["weights"].sum(axis=1), 1.0, atol=1e-12)
    assert np.isfinite(p_sum["ess"]) and p_sum["ess"] > 1.0

    z_a = np.linspace(-1.0, 1.0, 200)
    z_b = np.sin(np.linspace(0.0, 6.0 * np.pi, 200))
    z_a = (z_a - z_a.mean()) / z_a.std()
    z_b = (z_b - z_b.mean()) / z_b.std()
    pos_corr_block = np.column_stack([0.18 + 0.15 * z_a, 0.42 + 0.20 * (0.9 * z_a + 0.435889894 * z_b), 0.015 + 0.02 * z_b])
    neg_corr_block = np.column_stack([0.18 + 0.15 * z_a, 0.42 + 0.20 * (-0.9 * z_a + 0.435889894 * z_b), 0.015 + 0.02 * z_b])
    rp_pos = {**raw_probes, "np_annotated": pos_corr_block}
    rp_neg = {**raw_probes, "np_annotated": neg_corr_block}
    p_pos = rankeval.lb_posterior_draws(None, public=pub, raw_probes=rp_pos, draws=256, candidates=4000, seed=55)
    p_neg = rankeval.lb_posterior_draws(None, public=pub, raw_probes=rp_neg, draws=256, candidates=4000, seed=55)
    assert p_pos["ess"] != pytest.approx(p_neg["ess"], rel=1e-3)

    bad_mat = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, -0.5]])
    pd_mat = rankeval._make_pd_cov(bad_mat, floor=1e-5)
    assert np.allclose(pd_mat, pd_mat.T, atol=1e-12)
    assert np.linalg.eigvalsh(pd_mat).min() >= 1e-5 - 1e-12

    p_fix = rankeval.lb_posterior_draws(_probe_stats_clean(), fixed_absent=0.30, draws=512, candidates=4000, seed=55)
    assert np.allclose(p_fix["weights"][:, -1], 0.30, atol=1e-12)
    assert np.allclose(p_fix["weights"].sum(axis=1), 1.0, atol=1e-12)
    assert p_fix["best_weights"]["absent"] == pytest.approx(0.30, abs=1e-12)

    p_all_abs = rankeval.lb_posterior_draws(_probe_stats_clean(), fixed_absent=1.0, draws=64, candidates=500, seed=55)
    assert np.allclose(p_all_abs["weights"][:, -1], 1.0)
    assert np.allclose(p_all_abs["weights"][:, :-1], 0.0)


def test_bayesian_cluster_bootstrap_positive_denoms_and_neff():
    clusters = np.array([10, 20, 20, 30, 30, 30, 30, 30], dtype=np.int64)
    cells = np.array(["tiny"] * len(clusters))
    expected_neff = (8.0 * 8.0) / (1.0**2 + 2.0**2 + 5.0**2)
    assert rankeval.n_eff_clusters(clusters) == pytest.approx(expected_neff, abs=1e-12)
    assert rankeval.n_eff_clusters(np.array([], dtype=np.int64)) == 0.0

    vals = {"alt": np.array([0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]), "lgb": np.full(8, 0.4)}
    res = rankeval.bayesian_cluster_draws(clusters, cells, vals, draws=2048, seed=19, cluster_equal=False)
    cell = res["cells"]["tiny"]
    assert cell["bags"] == 8
    assert cell["clusters"] == 3
    assert cell["n_eff_clusters"] == pytest.approx(expected_neff, abs=1e-12)
    assert cell["draws"].shape == (2049, 2)
    assert np.isfinite(cell["draws"]).all()
    assert cell["draws"][0, 0] == pytest.approx(vals["alt"].mean(), abs=1e-12)

    res_eq = rankeval.bayesian_cluster_draws(clusters, cells, vals, draws=2048, seed=19, cluster_equal=True)
    assert np.isfinite(res_eq["cells"]["tiny"]["draws"]).all()
    assert res_eq["cells"]["tiny"]["draws"][0, 0] == pytest.approx((0.0 + 0.5 + 1.0) / 3.0, abs=1e-12)
    assert res_eq["cells"]["tiny"]["n_eff_clusters"] == pytest.approx(3.0, abs=1e-12)

    empty = rankeval.bayesian_cluster_draws(np.array([]), np.array([]), {"a": np.array([])}, draws=16)
    assert empty["cells"] == {} and empty["clusters"] == 0


def test_cluster_equal_exposes_regression_masked_by_giant_cluster():
    giant_n = 200
    small_k = 20
    small_per = 2
    clusters = np.concatenate([np.zeros(giant_n, dtype=np.int64), np.repeat(np.arange(1, small_k + 1), small_per)])
    cells = np.full(len(clusters), "np_annotated")
    alt = np.concatenate([np.full(giant_n, 0.80), np.full(small_k * small_per, 0.20)])
    lgb = np.concatenate([np.full(giant_n, 0.70), np.full(small_k * small_per, 0.60)])

    ev_bag = rankeval.evaluate_cells(
        clusters, cells, {"alt": alt, "lgb": lgb}, contrasts=(("alt", "lgb"),), draws=1024, seed=7, cluster_equal=False
    )
    ev_clu = rankeval.evaluate_cells(
        clusters, cells, {"alt": alt, "lgb": lgb}, contrasts=(("alt", "lgb"),), draws=1024, seed=7, cluster_equal=True
    )

    bag_delta = ev_bag["contrasts"]["alt - lgb"]["np_annotated"]["delta"]
    clu_delta = ev_clu["contrasts"]["alt - lgb"]["np_annotated"]["delta"]
    assert bag_delta[0] > 0.0
    assert clu_delta[0] == pytest.approx((0.10 - 20.0 * 0.40) / 21.0, abs=1e-12)
    assert clu_delta[2] < 0.0
    assert ev_clu["contrasts"]["alt - lgb"]["np_annotated"]["p_better"] < 0.01


def test_reduce_candidates_ties_dedup_null_logit_and_chunks():
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 0, 0, 0, 1, 1],
            "metric_key": ["K_T", "K_T", "K_TIE", "K_HI", "K_DUP", "K_DUP", "K_A", "K_B"],
            "formula": ["F1", "F1", "F1", "F2", "F2", "F2", "F1", "F2"],
            "score": [1.0, 5.0, 5.0 + 1e-6, 6.0, 7.0, 2.0, 3.0, 1.0],
            "is_true": [True, False, False, False, False, False, False, False],
            "c1": [True, False, False, False, False, False, False, False],
            "null_logit": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0],
        }
    )
    out = rankeval.reduce_candidates(df, c1_col="c1", null_logit_col="null_logit")
    assert out.height == 2
    row0 = out.row(0, named=True)
    assert row0["bag"] == 0
    assert row0["listed"] is True
    assert row0["size"] == 4
    assert row0["better"] == 2
    assert row0["tied"] == 1
    assert row0["rr"] == pytest.approx(float(expected_rr(np.array([2]), np.array([1]))[0]), abs=1e-12)
    assert row0["top1"] == 0.0
    assert row0["recall_at_25"] == 1.0
    assert row0["c1_hit"] is True
    assert np.isfinite(row0["nll_raw"])

    row1 = out.row(1, named=True)
    assert row1["bag"] == 1
    assert row1["listed"] is False
    assert row1["rr"] == 0.0
    assert row1["top1"] == 0.0
    assert row1["recall_at_25"] == 0.0
    assert row1["c1_hit"] is False
    expected_absent_nll = float(np.log(np.exp(3.0) + np.exp(1.0) + np.exp(2.0)) - 2.0)
    assert row1["nll_raw"] == pytest.approx(expected_absent_nll, abs=1e-10)

    out_no_null = rankeval.reduce_candidates(df)
    assert np.isnan(out_no_null.row(1, named=True)["nll_raw"])

    chunked = rankeval.reduce_candidate_chunks([df.filter(pl.col("bag") == 1), df.head(0), df.filter(pl.col("bag") == 0)])
    assert chunked.equals(out_no_null)

    with pytest.raises(AssertionError, match="bag split across chunks"):
        rankeval.reduce_candidate_chunks([df.slice(0, 3), df.slice(3, 5)])


def test_meta_cross_formula_collapse_exposed():
    rows: list[dict] = []
    for b in range(6):
        scores_by_f = [
            ("F_wrong1", [10.0, 9.0, 8.0], [False, False, False]),
            ("F_wrong2", [7.0, 6.0, 5.0], [False, False, False]),
            ("F_true", [4.0, 3.0, 2.0], [True, False, False]),
        ]
        k = 0
        for f_name, scs, trs in scores_by_f:
            for sc, tr in zip(scs, trs, strict=True):
                rows.append({"bag": b, "metric_key": f"B{b}_K{k}", "formula": f_name, "score": sc, "is_true": tr})
                k += 1
    out = rankeval.reduce_candidates(pl.DataFrame(rows))
    assert (out["wf_n_isomers"].to_numpy() == 3).all()
    assert out["wf_nontrivial"].to_numpy().all()
    assert np.allclose(out["wf_rr"].to_numpy(), 1.0)
    assert np.allclose(out["wf_top1"].to_numpy(), 1.0)
    assert (out["n_formulas"].to_numpy() == 3).all()
    assert np.allclose(out["xf_top1"].to_numpy(), 0.0)
    assert np.allclose(out["xf_rr"].to_numpy(), 1.0 / 3.0)
    assert np.allclose(out["rr"].to_numpy(), 1.0 / 7.0)


def test_meta_temperature_calibration_invariance():
    rng = np.random.default_rng(2026)
    scores_list: list[np.ndarray] = []
    truth_idxs: list[int] = []
    rows_by_scale: dict[float, list[dict]] = {1.0: [], 10.0: [], 0.1: []}
    for b in range(25):
        s = rng.normal(0.0, 1.0, size=12)
        t_idx = int(rng.integers(0, 12))
        s[t_idx] += 1.6
        scores_list.append(s)
        truth_idxs.append(t_idx)
        for scale in rows_by_scale:
            for i in range(12):
                rows_by_scale[scale].append(
                    {
                        "bag": b,
                        "metric_key": f"B{b}_K{i}",
                        "formula": f"F{i % 3}",
                        "score": float(s[i] * scale),
                        "is_true": i == t_idx,
                    }
                )

    t1 = rankeval.calibrate_temperature(scores_list, truth_idxs)
    t10 = rankeval.calibrate_temperature([s * 10.0 for s in scores_list], truth_idxs)
    t01 = rankeval.calibrate_temperature([s * 0.1 for s in scores_list], truth_idxs)
    assert t10 == pytest.approx(10.0 * t1, rel=1e-4)
    assert t01 == pytest.approx(0.1 * t1, rel=1e-4)

    r1 = rankeval.reduce_candidates(pl.DataFrame(rows_by_scale[1.0]), temperature=t1)
    r10 = rankeval.reduce_candidates(pl.DataFrame(rows_by_scale[10.0]), temperature=t10)
    r01 = rankeval.reduce_candidates(pl.DataFrame(rows_by_scale[0.1]), temperature=t01)

    raw1 = float(r1["nll_raw"].mean())
    raw10 = float(r10["nll_raw"].mean())
    raw01 = float(r01["nll_raw"].mean())
    assert abs(raw10 - raw1) > 0.5
    assert abs(raw01 - raw1) > 0.2

    assert np.allclose(r1["nll_cal"].to_numpy(), r10["nll_cal"].to_numpy(), atol=1e-5)
    assert np.allclose(r1["nll_cal"].to_numpy(), r01["nll_cal"].to_numpy(), atol=1e-5)


def test_c3_theft_metrics_on_present_db_truths():
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3],
            "metric_key": ["T0", "D0", "G0", "T1", "D1", "G1", "T2", "T2", "G2", "GT3", "GD3"],
            "formula": ["F1"] * 11,
            "score": [5.0, 4.0, 8.0, 5.0, 9.0, 7.0, 5.0, 10.0, 1.0, 6.0, 4.0],
            "is_true": [True, False, False, True, False, False, True, False, False, True, False],
            "is_gen": [False, False, True, False, False, True, False, True, True, True, True],
        }
    )
    out = rankeval.reduce_candidates(df, generated_col="is_gen")
    assert out["c3_theft_r1"].to_list() == [True, False, False, None]
    assert out["c3_theft_above_truth"].to_list() == [True, True, False, None]
    deltas = out["c3_present_rr_delta"].to_numpy()
    assert deltas[0] == pytest.approx(0.5 - 1.0, abs=1e-12)
    assert deltas[1] == pytest.approx(1.0 / 3.0 - 0.5, abs=1e-12)
    assert deltas[2] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(deltas[3])


def test_swapguard_derangement_properties():
    rng = np.random.default_rng(99)
    n = 30
    bags = np.arange(n, dtype=np.int64)
    adducts = np.array(["[M+H]+"] * 15 + ["[M-H]-"] * 15)
    masses = np.concatenate([np.linspace(200.0, 340.0, 15), np.linspace(205.0, 345.0, 15)])
    clusters = np.array([i % 5 for i in range(n)], dtype=np.int64)
    partner = rankeval.swapguard_derangement(bags, masses, adducts, clusters, seed=42)
    assert partner.shape == (n,)
    assert (partner != np.arange(n)).all()
    assert (adducts[partner] == adducts).all()
    assert (clusters[partner] != clusters).all()
    assert float(np.median(np.abs(masses[partner] - masses))) <= 20.0

    singleton_adducts = np.array(["[M+H]+", "[M+H]+", "[M-H]-", "[M+Na]+"])
    p_fall = rankeval.swapguard_derangement(
        np.arange(4),
        np.array([100.0, 102.0, 101.0, 103.0]),
        singleton_adducts,
        np.array([0, 1, 2, 3]),
        seed=1,
    )
    assert (p_fall != np.arange(4)).all()
    assert (np.array([0, 1, 2, 3])[p_fall] != np.array([0, 1, 2, 3])).all()

    p_same_clu = rankeval.swapguard_derangement(
        np.arange(4),
        rng.uniform(100, 200, size=4),
        np.array(["[M+H]+"] * 4),
        np.zeros(4, dtype=np.int64),
        seed=2,
    )
    assert (p_same_clu != np.arange(4)).all()

    assert len(rankeval.swapguard_derangement(np.array([]), np.array([]), np.array([]), np.array([]))) == 0
    with pytest.raises(ValueError, match="at least 2 bags"):
        rankeval.swapguard_derangement(np.array([0]), np.array([100.0]), np.array(["[M+H]+"]), np.array([0]))


def _build_invariance_world(seed: int = 314):
    rng = np.random.default_rng(seed)
    counts = {
        ("np_annotated", "timstof"): 24,
        ("np_unannotated", "timstof"): 16,
        ("other_e180", "timstof"): 16,
        ("other_public", "public"): 16,
        ("absent", "timstof"): 8,
    }
    rost = _make_roster(counts)
    n_cands = 60
    rows: list[dict] = []
    for rec in rost.iter_rows(named=True):
        b = rec["bag"]
        is_abs = rec["absent"]
        spec_base = rng.normal(0.0, 1.0, size=n_cands)
        spec_alt = rng.normal(0.0, 1.0, size=n_cands)
        prior = rng.normal(0.0, 1.0, size=n_cands)
        noise = rng.normal(0.0, 1.0, size=n_cands)
        if not is_abs:
            spec_base[0] += 2.2
            spec_alt[0] += 3.6
            prior[0] += 2.8
        perm = rng.permutation(n_cands)
        while np.any(perm == np.arange(n_cands)):
            perm = rng.permutation(n_cands)
        for i in range(n_cands):
            rows.append(
                {
                    "bag": b,
                    "metric_key": f"B{b}_K{i}",
                    "formula": f"F{i % 4}",
                    "is_true": (not is_abs) and (i == 0),
                    "spec_base": float(spec_base[i]),
                    "spec_base_swapped": float(spec_base[perm[i]]),
                    "spec_alt": float(spec_alt[i]),
                    "spec_alt_swapped": float(spec_alt[perm[i]]),
                    "prior": float(prior[i]),
                    "noise": float(noise[i]),
                    "noise_swapped": float(noise[perm[i]]),
                }
            )
    return rost, pl.DataFrame(rows)


def test_meta_v30_prior_shortcut_fails_gate3_and_gate4():
    rost, cands = _build_invariance_world(seed=401)

    lgb_full = rankeval.reduce_candidates(
        cands.with_columns((2.0 * pl.col("spec_base") + 1.0 * pl.col("prior")).alias("score"))
    )
    lgb_zp_df = cands.with_columns((2.0 * pl.col("spec_base")).alias("score"))
    lgb_zp = rankeval.reduce_candidates(lgb_zp_df)
    lgb_swap_df = cands.with_columns((2.0 * pl.col("spec_base_swapped")).alias("score"))
    lgb_swap = rankeval.swapguard_metrics(lgb_zp_df, lgb_swap_df)

    v30_full = rankeval.reduce_candidates(
        cands.with_columns((5.0 * pl.col("prior") + 0.01 * pl.col("noise")).alias("score"))
    )
    v30_zp_df = cands.with_columns((0.01 * pl.col("noise")).alias("score"))
    v30_zp = rankeval.reduce_candidates(v30_zp_df)
    v30_orig_swap_df = cands.with_columns((5.0 * pl.col("prior") + 0.01 * pl.col("noise")).alias("score"))
    v30_perm_swap_df = cands.with_columns((5.0 * pl.col("prior") + 0.01 * pl.col("noise_swapped")).alias("score"))
    v30_swap = rankeval.swapguard_metrics(v30_orig_swap_df, v30_perm_swap_df)

    report = rankeval.compare_rankers(
        v30_full,
        lgb_full,
        rost,
        alt_zp_bags=v30_zp,
        lgb_zp_bags=lgb_zp,
        alt_swap=v30_swap,
        lgb_swap=lgb_swap,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert report["verdict"] == "FAIL"
    assert report["gates"]["prior_cleared_zp"]["status"] == "fail"
    assert report["gates"]["swapguard"]["status"] == "fail"
    assert v30_swap["perm_rr"] > 0.5
    assert v30_swap["median_rho"] > 0.9


def test_meta_legitimate_spectral_plus_additive_prior_passes_gate4():
    rost, cands = _build_invariance_world(seed=402)

    lgb_full = rankeval.reduce_candidates(
        cands.with_columns((2.0 * pl.col("spec_base") + 1.0 * pl.col("prior")).alias("score"))
    )
    lgb_zp_df = cands.with_columns((2.0 * pl.col("spec_base")).alias("score"))
    lgb_zp = rankeval.reduce_candidates(lgb_zp_df)
    lgb_swap_df = cands.with_columns((2.0 * pl.col("spec_base_swapped")).alias("score"))
    lgb_swap = rankeval.swapguard_metrics(lgb_zp_df, lgb_swap_df)

    alt_full = rankeval.reduce_candidates(
        cands.with_columns((3.0 * pl.col("spec_alt") + 1.5 * pl.col("prior")).alias("score"))
    )
    alt_zp_df = cands.with_columns((3.0 * pl.col("spec_alt")).alias("score"))
    alt_zp = rankeval.reduce_candidates(alt_zp_df)
    alt_swap_df = cands.with_columns((3.0 * pl.col("spec_alt_swapped")).alias("score"))
    alt_swap = rankeval.swapguard_metrics(alt_zp_df, alt_swap_df)

    assert alt_swap["perm_rr"] <= 0.100
    assert abs(alt_swap["median_rho"]) < 0.10

    report = rankeval.compare_rankers(
        alt_full,
        lgb_full,
        rost,
        alt_zp_bags=alt_zp,
        lgb_zp_bags=lgb_zp,
        alt_swap=alt_swap,
        lgb_swap=lgb_swap,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert report["gates"]["swapguard"]["status"] == "pass"
    assert report["gates"]["prior_cleared_zp"]["status"] == "pass"
    assert report["gates"]["lb_posterior"]["status"] == "pass"
    assert report["gates"]["timstof_domain"]["status"] == "pass"
    tbl = rankeval.summary_table(report)
    assert set(tbl["section"].to_list()) == {"lb_posterior", "stratum_bag", "stratum_clu", "timstof", "zp_posterior"}


def test_meta_v159_np_annotated_regression_masked_by_other_e180_fails_gate1():
    rost = _make_roster(
        {
            ("np_annotated", "public"): 25,
            ("np_unannotated", "public"): 20,
            ("other_public", "public"): 20,
            ("other_e180", "timstof"): 60,
            ("absent", "timstof"): 10,
        }
    )
    pg = rost["probe_group"].to_numpy()
    rng = np.random.default_rng(159)
    noise = rng.normal(0.0, 0.03, size=rost.height)
    lgb_rr = np.where(
        pg == "np_annotated",
        0.65,
        np.where(pg == "np_unannotated", 0.45, np.where(pg == "other_public", 0.55, np.where(pg == "other_e180", 0.45, 0.0))),
    )
    alt_rr = np.where(
        pg == "np_annotated",
        0.42,
        np.where(pg == "np_unannotated", 0.48, np.where(pg == "other_public", 0.58, np.where(pg == "other_e180", 0.92, 0.0))),
    )
    lgb_rr = np.clip(lgb_rr + np.where(pg == "absent", 0.0, noise), 0.0, 1.0)
    alt_rr = np.clip(alt_rr + np.where(pg == "absent", 0.0, noise), 0.0, 1.0)
    assert float(alt_rr.mean() - lgb_rr.mean()) > 0.15

    report = rankeval.compare_rankers(
        _bag_scores_df(rost["bag"].to_numpy(), alt_rr),
        _bag_scores_df(rost["bag"].to_numpy(), lgb_rr),
        rost,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g1 = report["gates"]["lb_posterior"]
    assert report["verdict"] == "FAIL"
    assert g1["status"] == "fail"
    assert g1["checks"]["present_strata_non_regression"] is False
    assert g1["checks"]["np_annotated_cluster_equal_floor"] is False


def test_gate2_power_guard_and_other_e180_timstof_regression():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 2,
            ("np_unannotated", "timstof"): 1,
            ("np_annotated", "public"): 20,
            ("np_unannotated", "public"): 20,
            ("other_public", "public"): 20,
            ("other_e180", "timstof"): 20,
            ("absent", "timstof"): 6,
        }
    )
    bags = rost["bag"].to_numpy()
    pg = rost["probe_group"].to_numpy()
    dg = rost["domain_group"].to_numpy()

    lgb_rr = np.where(pg == "absent", 0.0, 0.45)
    alt_win = np.where(pg == "absent", 0.0, 0.70)
    rep_low_pow = rankeval.compare_rankers(
        _bag_scores_df(bags, alt_win),
        _bag_scores_df(bags, lgb_rr),
        rost,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g2_low = rep_low_pow["gates"]["timstof_domain"]
    assert g2_low["status"] == "insufficient_power"
    assert g2_low["checks"]["timstof_np_powered"] is False
    assert g2_low["timstof_np_n_eff_clusters"] == pytest.approx(3.0, abs=1e-12)
    assert rep_low_pow["verdict"] == "INCOMPLETE"
    assert "timstof_domain" in rep_low_pow["insufficient_power_gates"]

    alt_reg_e180 = np.where(dg == "other_e180|timstof", 0.20, alt_win)
    rep_fail = rankeval.compare_rankers(
        _bag_scores_df(bags, alt_reg_e180),
        _bag_scores_df(bags, lgb_rr),
        rost,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g2_fail = rep_fail["gates"]["timstof_domain"]
    assert g2_fail["status"] == "fail"
    assert g2_fail["checks"]["other_e180_timstof_non_regression"] is False
    assert rep_fail["verdict"] == "FAIL"


def test_gate5_exposure_unmarked_refused_and_marked_labeled():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 10,
            ("other_public", "public"): 10,
        }
    )
    n_eval = rost.height
    n_total = n_eval + 4
    bags = rost["bag"].to_numpy()
    eval_mols = rost["mol_id"].to_numpy()
    relations = {
        "morgan_a": np.array([n_eval], dtype=np.int32),
        "morgan_b": np.array([0], dtype=np.int32),
        "alias_a": np.array([], dtype=np.int64),
        "alias_b": np.array([], dtype=np.int64),
    }
    folds_table = pl.DataFrame({"mol_id": np.arange(n_total), "family": np.arange(n_total)})

    trained_direct = np.zeros(n_total, dtype=bool)
    trained_direct[1] = True
    unmarked_direct = component.Component("alt", "ranking", trained_direct, exposed=False)
    lvl_direct = component.exposure(trained_direct, relations=relations, table=folds_table)
    with pytest.raises(component.Exposed):
        component.column(unmarked_direct, eval_mols, lvl_direct)

    trained_rel = np.zeros(n_total, dtype=bool)
    trained_rel[n_eval] = True
    unmarked_rel = component.Component("alt", "ranking", trained_rel, exposed=False)
    lvl_rel = component.exposure(trained_rel, relations=relations, table=folds_table)
    with pytest.raises(component.Exposed):
        component.column(unmarked_rel, eval_mols, lvl_rel)

    alt_df = _bag_scores_df(bags, np.full(n_eval, 0.75))
    lgb_df = _bag_scores_df(bags, np.full(n_eval, 0.50))

    rep_unmarked = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_component=unmarked_rel,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g5_unm = rep_unmarked["gates"]["exposure_and_parity"]
    assert g5_unm["status"] == "fail"
    assert g5_unm["checks"]["alt_exposure_valid"] is False
    assert g5_unm["exposure"]["alt"]["column"] == "unmarked_exposed"
    assert g5_unm["exposure"]["alt"]["error"] is not None
    assert rep_unmarked["verdict"] == "FAIL"

    marked_rel = component.Component("alt", "ranking", trained_rel, exposed=True)
    rep_marked_partial = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_component=marked_rel,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g5_mp = rep_marked_partial["gates"]["exposure_and_parity"]
    assert g5_mp["status"] == "incomplete"
    assert g5_mp["checks"]["alt_exposure_valid"] is True
    assert g5_mp["exposure"]["alt"]["column"] == "exposed"
    assert "exposure_and_parity:lgb_component" in rep_marked_partial["missing_gates"]
    assert "exposure_and_parity:serve_parity" in rep_marked_partial["missing_gates"]
    assert rep_marked_partial["verdict"] == "INCOMPLETE"

    trained_clean = np.zeros(n_total, dtype=bool)
    trained_clean[n_eval + 1] = True
    clean_comp = component.Component("alt", "ranking", trained_clean, exposed=False)
    clean_lgb = component.Component("lgb", "ranking", trained_clean, exposed=False)
    parity_ok = {"pass": True, "n_queries": n_eval, "top1_match_rate": 1.0, "top25_exact_rate": 1.0, "fallback_rate": 0.0}
    swap_ok = {
        "mode": "zp_swap",
        "n_bags": n_eval,
        "n_listed_bags": n_eval,
        "perm_rr": 0.02,
        "median_rho": 0.01,
    }
    rep_pass_exposed = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_zp_bags=alt_df,
        lgb_zp_bags=lgb_df,
        alt_swap=swap_ok,
        lgb_swap=swap_ok,
        alt_component=marked_rel,
        lgb_component=clean_lgb,
        serve_parity=parity_ok,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_pass_exposed["gates"]["exposure_and_parity"]["status"] == "pass"
    assert rep_pass_exposed["gates"]["exposure_and_parity"]["exposure"]["alt"]["column"] == "exposed"
    assert rep_pass_exposed["verdict"] == "PASS_EXPOSED"

    rep_clean = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_zp_bags=alt_df,
        lgb_zp_bags=lgb_df,
        alt_swap=swap_ok,
        lgb_swap=swap_ok,
        alt_component=clean_comp,
        lgb_component=clean_lgb,
        serve_parity=parity_ok,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_clean["gates"]["exposure_and_parity"]["status"] == "pass"
    assert rep_clean["gates"]["exposure_and_parity"]["exposure"]["alt"]["column"] == "clean"
    assert rep_clean["verdict"] == "PASS"

    with pytest.raises(ValueError, match="missing mol_id"):
        rankeval.compare_rankers(
            alt_df,
            lgb_df,
            rost.drop("mol_id"),
            alt_component=clean_comp,
            relations=relations,
            folds_table=folds_table,
            probe_stats=_probe_stats_clean(),
            config=_fast_cfg(),
        )


def _write_served_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for qid, smi in rows:
            w.writerow([qid, smi])
    return path


def test_verify_serve_parity_exact_and_all_failure_modes(tmp_path: Path):
    s_eth, s_pro, s_but, s_ben, s_ace = "CCO", "CCC", "CCCC", "c1ccccc1", "CC(=O)O"
    k_eth = metric_key(s_eth)
    k_pro = metric_key(s_pro)
    k_but = metric_key(s_but)
    k_ben = metric_key(s_ben)
    k_ace = metric_key(s_ace)
    assert all(k is not None for k in (k_eth, k_pro, k_but, k_ben, k_ace))
    assert metric_key("OCC") == k_eth

    offline = {
        "Q1": [k_eth, k_pro, k_but],
        "Q2": [k_ben, k_pro, k_eth],
    }

    p_ok = _write_served_csv(tmp_path / "ok.csv", [("Q1", f"{s_eth};{s_pro};{s_but}"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_ok = rankeval.verify_serve_parity(offline, p_ok)
    assert r_ok["pass"] is True
    assert r_ok["top1_match_rate"] == 1.0
    assert r_ok["top25_exact_rate"] == 1.0
    assert r_ok["fallback_rate"] == 0.0
    assert r_ok["duplicate_key_rows"] == 0
    assert r_ok["missing_ids"] == 0

    p_dup = _write_served_csv(tmp_path / "dup.csv", [("Q1", "CCO;OCC;CCC"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_dup = rankeval.verify_serve_parity(offline, p_dup)
    assert r_dup["pass"] is False
    assert r_dup["duplicate_key_rows"] == 1

    p_miss = _write_served_csv(tmp_path / "miss.csv", [("Q1", f"{s_eth};{s_pro};{s_but}")])
    r_miss = rankeval.verify_serve_parity(offline, p_miss)
    assert r_miss["pass"] is False
    assert r_miss["missing_ids"] == 1

    p_top1 = _write_served_csv(tmp_path / "top1.csv", [("Q1", f"{s_pro};{s_eth};{s_but}"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_top1 = rankeval.verify_serve_parity(offline, p_top1)
    assert r_top1["pass"] is False
    assert r_top1["top1_match_rate"] == 0.5
    assert r_top1["top25_exact_rate"] == 0.5
    assert len(r_top1["mismatches"]) == 1

    p_top25 = _write_served_csv(tmp_path / "top25.csv", [("Q1", f"{s_eth};{s_but};{s_pro}"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_top25 = rankeval.verify_serve_parity(offline, p_top25)
    assert r_top25["pass"] is False
    assert r_top25["top1_match_rate"] == 1.0
    assert r_top25["top25_exact_rate"] == 0.5

    p_fb = _write_served_csv(tmp_path / "fb.csv", [("Q1", f"{s_eth};{s_pro};{s_ace}"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_fb = rankeval.verify_serve_parity(
        offline,
        p_fb,
        min_exact_top1=0.0,
        min_exact_top25=0.0,
        max_fallback_rate=0.0,
        fallback_keys={k_ace},
    )
    assert r_fb["pass"] is False
    assert r_fb["fallback_rate"] == pytest.approx(0.5)

    p_bad = _write_served_csv(tmp_path / "bad.csv", [("Q1", "NOT_VALID_SMILES;CCC"), ("Q2", f"{s_ben};{s_pro};{s_eth}")])
    r_bad = rankeval.verify_serve_parity(offline, p_bad)
    assert r_bad["pass"] is False
    assert r_bad["invalid_smiles_rows"] == 1

    p_empty = _write_served_csv(tmp_path / "empty.csv", [("Q1", ""), ("Q2", f"{s_ben};{s_pro}")])
    r_empty = rankeval.verify_serve_parity({"Q1": [], "Q2": [k_ben, k_pro]}, p_empty)
    assert r_empty["pass"] is True
    assert r_empty["top1_match_rate"] == 1.0
    assert r_empty["top25_exact_rate"] == 1.0


def test_gate5_multifold_components_and_missing_folds():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 10,
            ("other_public", "public"): 10,
        }
    ).with_columns(pl.Series("fold", [i % 2 for i in range(40)], dtype=pl.Int64))
    n_eval = rost.height
    bags = rost["bag"].to_numpy()
    mols = rost["mol_id"].to_numpy()
    folds_arr = rost["fold"].to_numpy()
    relations = {
        "morgan_a": np.array([], dtype=np.int32),
        "morgan_b": np.array([], dtype=np.int32),
        "alias_a": np.array([], dtype=np.int64),
        "alias_b": np.array([], dtype=np.int64),
    }
    folds_table = pl.DataFrame({"mol_id": np.arange(n_eval), "family": np.arange(n_eval)})

    t_f0 = np.zeros(n_eval, dtype=bool)
    t_f0[mols[folds_arr == 1]] = True
    t_f1 = np.zeros(n_eval, dtype=bool)
    t_f1[mols[folds_arr == 0]] = True
    clean_map = {
        0: component.Component("alt_f0", "ranking", t_f0, exposed=False),
        1: component.Component("alt_f1", "ranking", t_f1, exposed=False),
    }
    lgb_map = {
        0: component.Component("lgb_f0", "ranking", t_f0, exposed=False),
        1: component.Component("lgb_f1", "ranking", t_f1, exposed=False),
    }
    alt_df = _bag_scores_df(bags, np.full(n_eval, 0.75))
    lgb_df = _bag_scores_df(bags, np.full(n_eval, 0.50))
    parity_ok = {"pass": True, "n_queries": n_eval}
    swap_ok = {"mode": "zp_swap", "n_bags": n_eval, "n_listed_bags": n_eval, "perm_rr": 0.02, "median_rho": 0.01}

    rep_clean = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_zp_bags=alt_df,
        lgb_zp_bags=lgb_df,
        alt_swap=swap_ok,
        lgb_swap=swap_ok,
        alt_component=clean_map,
        lgb_component=lgb_map,
        serve_parity=parity_ok,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_clean["verdict"] == "PASS"
    assert rep_clean["gates"]["exposure_and_parity"]["exposure"]["alt"]["by_fold"] == {0: "clean", 1: "clean"}

    t_f1_leak = t_f1.copy()
    t_f1_leak[mols[folds_arr == 1][0]] = True
    marked_map = {
        0: component.Component("alt_f0", "ranking", t_f0, exposed=False),
        1: component.Component("alt_f1", "ranking", t_f1_leak, exposed=True),
    }
    rep_exp = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_zp_bags=alt_df,
        lgb_zp_bags=lgb_df,
        alt_swap=swap_ok,
        lgb_swap=swap_ok,
        alt_component=marked_map,
        lgb_component=lgb_map,
        serve_parity=parity_ok,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_exp["verdict"] == "PASS_EXPOSED"
    assert rep_exp["gates"]["exposure_and_parity"]["exposure"]["alt"]["column"] == "exposed"
    assert rep_exp["gates"]["exposure_and_parity"]["exposure"]["alt"]["by_fold"] == {0: "clean", 1: "exposed"}

    unmarked_map = {
        0: component.Component("alt_f0", "ranking", t_f0, exposed=False),
        1: component.Component("alt_f1", "ranking", t_f1_leak, exposed=False),
    }
    rep_fail = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_zp_bags=alt_df,
        lgb_zp_bags=lgb_df,
        alt_swap=swap_ok,
        lgb_swap=swap_ok,
        alt_component=unmarked_map,
        lgb_component=lgb_map,
        serve_parity=parity_ok,
        relations=relations,
        folds_table=folds_table,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_fail["verdict"] == "FAIL"
    assert rep_fail["gates"]["exposure_and_parity"]["status"] == "fail"
    assert rep_fail["gates"]["exposure_and_parity"]["exposure"]["alt"]["status"] == "unmarked_exposed"
    assert rep_fail["gates"]["exposure_and_parity"]["exposure"]["alt"]["valid"] is False

    with pytest.raises(ValueError, match="missing fold"):
        rankeval.compare_rankers(
            alt_df,
            lgb_df,
            rost.drop("fold"),
            alt_component=clean_map,
            relations=relations,
            folds_table=folds_table,
            probe_stats=_probe_stats_clean(),
            config=_fast_cfg(),
        )

    with pytest.raises(ValueError, match="missing judged folds"):
        rankeval.compare_rankers(
            alt_df,
            lgb_df,
            rost,
            alt_component={0: clean_map[0]},
            relations=relations,
            folds_table=folds_table,
            probe_stats=_probe_stats_clean(),
            config=_fast_cfg(),
        )


def test_gate1_point_floor_and_gate2_underpowered_regression_and_missing_slices():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 2,
            ("np_unannotated", "timstof"): 1,
            ("np_annotated", "public"): 20,
            ("np_unannotated", "public"): 20,
            ("other_public", "public"): 20,
            ("other_e180", "timstof"): 20,
            ("absent", "timstof"): 6,
        }
    )
    bags = rost["bag"].to_numpy()
    pg = rost["probe_group"].to_numpy()
    dom = rost["domain"].to_numpy()
    lgb_rr = np.where(pg == "absent", 0.0, 0.50)
    alt_rr = np.where(pg == "absent", 0.0, 0.70)
    np_ts = (dom == "timstof") & np.isin(pg, ("np_annotated", "np_unannotated"))
    alt_reg_ts_np = np.where(np_ts, 0.10, alt_rr)

    rep_sig_reg_low_neff = rankeval.compare_rankers(
        _bag_scores_df(bags, alt_reg_ts_np),
        _bag_scores_df(bags, lgb_rr),
        rost,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    g2 = rep_sig_reg_low_neff["gates"]["timstof_domain"]
    assert g2["timstof_np_n_eff_clusters"] < 15.0
    assert g2["timstof_np"]["delta"][2] < 0.0
    assert g2["status"] == "fail"
    assert rep_sig_reg_low_neff["verdict"] == "FAIL"

    rost_wide = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 16,
            ("other_public", "public"): 16,
        }
    )
    w_bags = rost_wide["bag"].to_numpy()
    w_pg = rost_wide["probe_group"].to_numpy()
    w_lgb = np.full(rost_wide.height, 0.50)
    w_alt = np.full(rost_wide.height, 0.80)
    np_idx = np.flatnonzero(w_pg == "np_annotated")
    w_alt[np_idx[:8]] = 0.70
    w_alt[np_idx[8:]] = 0.30
    rep_wide = rankeval.compare_rankers(
        _bag_scores_df(w_bags, w_alt),
        _bag_scores_df(w_bags, w_lgb),
        rost_wide,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    np_clu_d = rep_wide["gates"]["lb_posterior"]["strata_cluster_equal"]["np_annotated"]["delta"]
    assert np_clu_d[0] == pytest.approx(0.0, abs=1e-12)
    assert np_clu_d[1] < -0.005
    assert np_clu_d[2] > 0.0
    assert rep_wide["gates"]["lb_posterior"]["checks"]["np_annotated_cluster_equal_floor"] is True

    rost_no_e180 = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "public"): 10,
            ("other_public", "public"): 10,
        }
    )
    rep_no_e180 = rankeval.compare_rankers(
        _bag_scores_df(rost_no_e180["bag"].to_numpy(), np.full(rost_no_e180.height, 0.75)),
        _bag_scores_df(rost_no_e180["bag"].to_numpy(), np.full(rost_no_e180.height, 0.50)),
        rost_no_e180,
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_no_e180["gates"]["timstof_domain"]["checks"]["other_e180_timstof_non_regression"] is False
    assert rep_no_e180["gates"]["timstof_domain"]["status"] == "incomplete"
    assert rep_no_e180["verdict"] == "INCOMPLETE"

    rep_empty_transfer = rankeval.compare_rankers(
        _bag_scores_df(w_bags, np.full(rost_wide.height, 0.75)),
        _bag_scores_df(w_bags, w_lgb),
        rost_wide,
        transfer_bags=np.array([999_999], dtype=np.int64),
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_empty_transfer["gates"]["timstof_domain"]["checks"]["transfer_non_regression"] is False
    assert rep_empty_transfer["gates"]["timstof_domain"]["status"] == "incomplete"
    assert rep_empty_transfer["verdict"] == "INCOMPLETE"


def test_posterior_integrated_contrast_w_mean_alignment_and_validation():
    w = np.vstack([np.tile([0.05, 0.90, 0.05], (70, 1)), np.tile([0.85, 0.10, 0.05], (30, 1))])
    n_b = 100
    alt_g = {
        "g0": np.full(n_b + 1, 1.0, dtype=np.float64),
        "g1": np.full(n_b + 1, 0.2, dtype=np.float64),
        "g2": np.full(n_b + 1, 0.0, dtype=np.float64),
    }
    lgb_g = {
        "g0": np.full(n_b + 1, 0.1, dtype=np.float64),
        "g1": np.full(n_b + 1, 0.1, dtype=np.float64),
        "g2": np.full(n_b + 1, 0.0, dtype=np.float64),
    }
    res = rankeval.posterior_integrated_contrast(alt_g, lgb_g, {"groups": ["g0", "g1", "g2"], "weights": w})
    w_mean = w.mean(axis=0)
    w_mean /= w_mean.sum()
    w_med = np.median(w, axis=0)
    w_med /= w_med.sum()
    d0 = np.array([0.9, 0.1, 0.0])
    assert res["mean_weights"]["g0"] == pytest.approx(float(w_mean[0]), abs=1e-12)
    assert res["median_weights"]["g0"] == pytest.approx(float(w_med[0]), abs=1e-12)
    assert res["delta_joint"]["point"] == pytest.approx(float(d0 @ w_mean), abs=1e-12)
    assert res["delta_joint"]["alt_point"] == pytest.approx(float(np.array([1.0, 0.2, 0.0]) @ w_mean), abs=1e-12)
    assert res["delta_joint"]["lgb_point"] == pytest.approx(float(np.array([0.1, 0.1, 0.0]) @ w_mean), abs=1e-12)
    assert res["delta_median_mix"]["point"] == pytest.approx(float(d0 @ w_med), abs=1e-12)
    assert res["delta_joint"]["ci"][0] <= res["delta_joint"]["point"] <= res["delta_joint"]["ci"][1]
    assert abs(res["delta_joint"]["point"] - res["delta_median_mix"]["point"]) > 0.15

    with pytest.raises(ValueError, match="non-empty"):
        rankeval.posterior_integrated_contrast({}, {}, {"groups": ["g0"], "weights": np.ones((4, 1))})
    with pytest.raises(ValueError, match="identical group keys"):
        rankeval.posterior_integrated_contrast({"g0": np.ones(5)}, {"g1": np.ones(5)}, {"groups": ["g0"], "weights": np.ones((4, 1))})


def test_gate3_mismatched_bags_raises():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 10,
            ("other_public", "public"): 10,
        }
    )
    bags = rost["bag"].to_numpy()
    alt_df = _bag_scores_df(bags, np.full(rost.height, 0.75))
    lgb_df = _bag_scores_df(bags, np.full(rost.height, 0.50))
    with pytest.raises(ValueError, match="bag set must match"):
        rankeval.compare_rankers(
            alt_df,
            lgb_df,
            rost,
            alt_zp_bags=alt_df.head(rost.height - 2),
            lgb_zp_bags=lgb_df.head(rost.height - 2),
            probe_stats=_probe_stats_clean(),
            config=_fast_cfg(),
        )


def test_swapguard_absent_non_dilution_null_keys_constant_scores_and_gate4_guards():
    rows_o: list[dict] = []
    rows_p: list[dict] = []
    for b in range(2):
        for i in range(4):
            rows_o.append({"bag": b, "metric_key": f"K{i}", "score": float(4 - i), "is_true": i == 0})
            rows_p.append({"bag": b, "metric_key": f"K{i}", "score": float([2.0, 3.0, 1.0, 0.0][i]), "is_true": i == 0})
    for b in range(2, 10):
        for i in range(4):
            rows_o.append({"bag": b, "metric_key": f"K{i}", "score": float(4 - i), "is_true": False})
            rows_p.append({"bag": b, "metric_key": f"K{i}", "score": float(i), "is_true": False})
    m = rankeval.swapguard_metrics(pl.DataFrame(rows_o), pl.DataFrame(rows_p))
    assert m["n_bags"] == 10
    assert m["n_listed_bags"] == 2
    assert m["orig_rr"] == pytest.approx(1.0, abs=1e-12)
    assert m["perm_rr"] == pytest.approx(0.5, abs=1e-12)
    assert m["orig_rr_all"] == pytest.approx(0.2, abs=1e-12)
    assert m["perm_rr_all"] == pytest.approx(0.1, abs=1e-12)

    const_o = pl.DataFrame(
        {"bag": [0] * 10, "metric_key": [f"K{i}" for i in range(10)], "score": [1.0] * 10, "is_true": [i == 0 for i in range(10)]}
    )
    const_p = pl.DataFrame(
        {"bag": [0] * 10, "metric_key": [f"K{i}" for i in range(10)], "score": [2.0] * 10, "is_true": [i == 0 for i in range(10)]}
    )
    m_const = rankeval.swapguard_metrics(const_o, const_p)
    assert m_const["top1_retention"] == pytest.approx(0.1, abs=1e-12)
    assert m_const["n_rho_bags"] == 0

    null_o = pl.DataFrame(
        {"bag": [0, 0, 0], "metric_key": [None, None, "K1"], "score": [10.0, 1.0, 5.0], "is_true": [False, False, True]}
    )
    null_p = pl.DataFrame(
        {"bag": [0, 0, 0], "metric_key": [None, None, "K1"], "score": [10.0, 1.0, 5.0], "is_true": [False, False, True]}
    )
    m_null = rankeval.swapguard_metrics(null_o, null_p)
    assert m_null["n_joined_rows"] == 3
    assert m_null["orig_rr"] == pytest.approx(0.5, abs=1e-12)
    assert m_null["orig_rr"] == pytest.approx(float(rankeval.reduce_candidates(null_o)["rr"][0]), abs=1e-12)

    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 10,
            ("other_public", "public"): 10,
        }
    )
    bags = rost["bag"].to_numpy()
    alt_df = _bag_scores_df(bags, np.full(rost.height, 0.75))
    lgb_df = _bag_scores_df(bags, np.full(rost.height, 0.50))

    rep_abs_cap = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_swap={"mode": "zp_swap", "n_bags": 40, "perm_rr": 0.130, "median_rho": 0.01},
        lgb_swap={"mode": "zp_swap", "n_bags": 40, "perm_rr": 0.300, "median_rho": 0.01},
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_abs_cap["gates"]["swapguard"]["status"] == "fail"
    assert rep_abs_cap["gates"]["swapguard"]["limits"]["perm_rr_limit"] == pytest.approx(0.120, abs=1e-12)
    assert rep_abs_cap["gates"]["swapguard"]["checks"]["perm_rr_within_cap"] is False

    rep_mode = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_swap={"mode": "zp_swap", "n_bags": 40, "perm_rr": 0.02, "median_rho": 0.01},
        lgb_swap={"mode": "full_swap", "n_bags": 40, "perm_rr": 0.02, "median_rho": 0.01},
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_mode["gates"]["swapguard"]["status"] == "fail"
    assert rep_mode["gates"]["swapguard"]["checks"]["mode_match"] is False

    rep_empty_swap = rankeval.compare_rankers(
        alt_df,
        lgb_df,
        rost,
        alt_swap={"mode": "zp_swap", "n_bags": 0, "perm_rr": 0.02, "median_rho": 0.01},
        lgb_swap={"mode": "zp_swap", "n_bags": 40, "perm_rr": 0.02, "median_rho": 0.01},
        probe_stats=_probe_stats_clean(),
        config=_fast_cfg(),
    )
    assert rep_empty_swap["gates"]["swapguard"]["status"] == "fail"
    assert rep_empty_swap["gates"]["swapguard"]["checks"]["non_empty"] is False


def test_c3_theft_truth_collision_decoy_boost_missing_cols_and_logaddexp():
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 1, 1, 1, 2, 2, 2],
            "metric_key": ["T0", "T0", "G0", "T1", "D1", "D1", "T2", "D2", "D2"],
            "formula": ["F1"] * 9,
            "score": [5.0, 10.0, 7.0, 5.0, 4.0, 8.0, 5.0, 6.0, 8.0],
            "is_true": [True, False, False, True, False, False, True, False, False],
            "is_gen": [False, True, True, False, False, True, False, False, True],
        }
    )
    out = rankeval.reduce_candidates(df, generated_col="is_gen")
    assert out["c3_theft_r1"].to_list() == [False, False, False]
    assert out["c3_theft_above_truth"].to_list() == [False, True, False]
    assert out["c3_present_rr_delta"].to_numpy() == pytest.approx([0.0, -0.5, 0.0], abs=1e-12)

    with pytest.raises(ValueError, match="generated_col"):
        rankeval.reduce_candidates(df.drop("is_gen"), generated_col="is_gen")
    with pytest.raises(ValueError, match="c1_col"):
        rankeval.reduce_candidates(df, c1_col="missing_c1")
    with pytest.raises(ValueError, match="null_logit_col"):
        rankeval.reduce_candidates(df, null_logit_col="missing_nl")

    big_df = pl.DataFrame(
        {
            "bag": [0, 0, 1, 1],
            "metric_key": ["A", "B", "C", "D"],
            "formula": ["F1", "F2", "F1", "F2"],
            "score": [1000.0, 999.0, 1000.0, 998.0],
            "is_true": [True, False, False, False],
            "nl": [999.5, 999.5, 1001.0, 1001.0],
        }
    )
    big_out = rankeval.reduce_candidates(big_df, temperature=0.5, null_logit_col="nl")
    assert np.isfinite(big_out["nll_raw"].to_numpy()).all()
    assert np.isfinite(big_out["nll_cal"].to_numpy()).all()
    assert np.isfinite(big_out["null_score"].to_numpy()).all()


def test_absence_auroc_nan_safety_and_input_validations():
    rost = _make_roster(
        {
            ("np_annotated", "timstof"): 16,
            ("np_unannotated", "timstof"): 4,
            ("other_e180", "timstof"): 10,
            ("other_public", "public"): 10,
            ("absent", "timstof"): 6,
        }
    )
    bags = rost["bag"].to_numpy()
    is_abs = rost["absent"].to_numpy()
    alt_ns: list[float | None] = [2.0 if a else -2.0 for a in is_abs.tolist()]
    lgb_ns: list[float | None] = [1.0 if a else -1.0 for a in is_abs.tolist()]
    alt_ns[0] = float("nan")
    alt_ns[-1] = None
    lgb_ns[1] = float("inf")
    alt_df = pl.DataFrame({"bag": bags, "rr": np.where(is_abs, 0.0, 0.75), "null_score": pl.Series(alt_ns, dtype=pl.Float64)})
    lgb_df = pl.DataFrame({"bag": bags, "rr": np.where(is_abs, 0.0, 0.50), "null_score": pl.Series(lgb_ns, dtype=pl.Float64)})
    rep = rankeval.compare_rankers(alt_df, lgb_df, rost, probe_stats=_probe_stats_clean(), config=_fast_cfg())
    auroc = rep["diagnostics"]["absence_auroc"]["genuine_absent_vs_present"]
    assert auroc["alt"] == pytest.approx(1.0, abs=1e-12)
    assert auroc["lgb"] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="public_size"):
        rankeval.lb_posterior_draws(_probe_stats_clean(), public_size=0, draws=16, candidates=100)
    with pytest.raises(ValueError, match="draws"):
        rankeval.lb_posterior_draws(_probe_stats_clean(), draws=0, candidates=100)
    with pytest.raises(ValueError, match="candidates"):
        rankeval.lb_posterior_draws(_probe_stats_clean(), draws=16, candidates=0)
    with pytest.raises(ValueError, match="alpha"):
        rankeval.lb_posterior_draws(_probe_stats_clean(), alpha=0.0, draws=16, candidates=100)
    with pytest.raises(ValueError, match="missing non-absent groups"):
        rankeval.lb_posterior_draws(
            None,
            public={"prior": 0.1, "np_first": 0.2, "np_last": 0.01},
            raw_probes={"np_annotated": np.ones((10, 3))},
            draws=16,
            candidates=100,
        )

    with pytest.raises(ValueError, match="non-finite"):
        rankeval.calibrate_temperature([np.array([1.0, float("nan"), 2.0])], [0])
    with pytest.raises(ValueError, match="non-finite"):
        rankeval.calibrate_temperature([np.array([1.0, float("inf"), 2.0])], [0])
