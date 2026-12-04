"""Unit tests for Track E: Strictly Candidate-Symmetric Regime-Conditioned Engine Trust."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.decision import (
    REGIME_ACQ_COLS,
    SUPPORTED_REGIME_FEATURES,
    PurePhysicsModel,
    compute_specuni_basin_std,
    extract_query_acquisition_features,
    extract_regime_features,
)


def _make_synthetic_panel(n_queries: int = 40, k: int = 16, seed: int = 42) -> tuple[pl.DataFrame, np.ndarray]:
    """Build a synthetic 2-regime panel with all acquisition & reliability observables."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    truth: list[bool] = []
    for q in range(n_queries):
        # Half heavy/Zero-CE/low-expl (SpecUni+TC shine), half light/CE-present/high-expl (Fwd+E2E shine)
        heavy_regime = (q % 2) == 0
        true_idx = int(rng.integers(0, k))
        pmz = float(rng.uniform(550.0, 750.0) if heavy_regime else rng.uniform(180.0, 280.0))
        ce_abs = 1.0 if heavy_regime else 0.0
        has_na = 1.0 if (q % 5 == 0) else 0.0
        has_neg = 1.0 if (q % 3 == 0) else 0.0
        dual_pol = 1.0 if (has_neg > 0.5 and (q % 6 == 0)) else 0.0
        stepped = 0.0 if heavy_regime else 1.0
        n_scans = 8.0 if heavy_regime else 2.0
        n_peaks = 25.0 if heavy_regime else 180.0

        # Generate engine signals: regime-dependent SNR!
        sig_su = 2.0 if heavy_regime else 0.0
        sig_tc = 1.6 if heavy_regime else 0.0
        sig_e2e = 0.0 if heavy_regime else 1.8
        sig_fwd5 = 0.0 if heavy_regime else 2.2
        sig_fwd45 = 0.0 if heavy_regime else (2.4 if has_na > 0.5 else 1.5)

        su_nr = rng.normal(0.0, 1.0, size=k)
        su_rg = su_nr + (rng.normal(0.0, 0.1, size=k) + (0.8 * np.eye(1, k, true_idx)[0] if heavy_regime else 0.0))
        su_nr[true_idx] += sig_su
        su_rg[true_idx] += sig_su

        tc_nr = rng.normal(0.0, 1.0, size=k)
        tc_rg = tc_nr + (0.8 * np.eye(1, k, true_idx)[0] if heavy_regime else rng.normal(0.0, 0.02, size=k))
        tc_nr[true_idx] += sig_tc
        tc_rg[true_idx] += sig_tc

        e2e = rng.normal(0.0, 1.0, size=k)
        e2e[true_idx] += sig_e2e

        fwd5_st = rng.normal(0.0, 1.0, size=k)
        fwd5_lce = fwd5_st + rng.normal(0.0, 0.15, size=k)
        fwd5_st[true_idx] += sig_fwd5
        fwd5_lce[true_idx] += sig_fwd5 + (0.4 if heavy_regime else 0.0)

        fwd45 = rng.normal(0.0, 1.0, size=k)
        fwd45[true_idx] += sig_fwd45

        fwd5_expl = np.clip(rng.normal(0.25 if heavy_regime else 0.78, 0.06, size=k), 0.02, 0.98)
        basin_std = np.clip(rng.normal(0.25 if heavy_regime else 0.75, 0.05, size=k), 0.05, 1.5)
        c1_p = np.zeros(k, dtype=np.float64)
        if heavy_regime and (q % 4 == 0):
            c1_p[true_idx] = 0.92

        for i in range(k):
            rows.append(
                {
                    "qid": q,
                    "ik14": f"KEY_{q:03d}_{i:02d}",
                    "formula": "C20H30O5" if (i < k // 2 or i == true_idx) else "C21H28O4",
                    "specuni_rag": float(su_rg[i]),
                    "specuni_norag": float(su_nr[i]),
                    "specuni_fwd": float(su_nr[i] * 0.7 + rng.normal(0.0, 0.3)),
                    "e2e_score": float(e2e[i]),
                    "tc_v3_norag": float(tc_nr[i]),
                    "tc_v3_rag": float(tc_rg[i]),
                    "fwd5_lce_bilat": float(fwd5_lce[i]),
                    "fwd5_stock_bilat": float(fwd5_st[i]),
                    "fwd5_unmatched": float(1.0 - fwd5_expl[i]),
                    "fwd5_explained": float(fwd5_expl[i]),
                    "fwd45_tta_ll": float(fwd45[i]),
                    "c1_prob": float(c1_p[i]),
                    "su_basin_std": float(basin_std[i]),
                    "q_has_na": has_na,
                    "q_has_neg": has_neg,
                    "q_is_dual_pol": dual_pol,
                    "q_ce_absent": ce_abs,
                    "q_is_stepped_ce": stepped,
                    "q_pmz": pmz,
                    "q_n_scans": n_scans,
                    "q_n_peaks": n_peaks,
                }
            )
            truth.append(i == true_idx)
    return pl.DataFrame(rows), np.asarray(truth, dtype=bool)


def test_static_zero_ulp_parity() -> None:
    df, _ = _make_synthetic_panel(n_queries=10, k=12, seed=1)
    static = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
    )
    # Zero B matrix with matching log-odds bias must equal static weights to < 1e-13
    min_s = 0.04
    free_m = 1.0 - 4 * min_s
    pw = np.array([0.25, 0.25, 0.10, 0.40])
    a = np.log((pw - min_s) / free_m)
    a = a - a.mean()
    zero_reg = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
        regime_feature_names=("has_na", "log_pmz", "fwd5_expl_mean", "su_basin_std"),
        regime_bias=tuple(float(x) for x in a),
        regime_weights=tuple((0.0, 0.0, 0.0, 0.0) for _ in range(4)),
        regime_min_share=min_s,
    )
    sc_s = static.score(df, group=("qid",))
    sc_r = zero_reg.score(df, group=("qid",))
    assert np.allclose(sc_s, sc_r, atol=1e-12, rtol=1e-12)


def test_all_regime_features_strictly_candidate_permutation_invariant() -> None:
    """Permuting candidate order inside every query must leave ALL 26 regime features,
    regime weights w_m(q), and PurePhysicsModel scores bit-aligned (< 1e-12)."""
    df, _ = _make_synthetic_panel(n_queries=12, k=16, seed=7)
    all_feats = tuple(sorted(SUPPORTED_REGIME_FEATURES))
    rng = np.random.default_rng(123)

    # Permute rows strictly within each query AND shuffle query block order too
    perm = rng.permutation(df.height)
    inv_perm = np.argsort(perm)
    df_perm = df[perm.tolist()]

    # 1. Regime feature matrix invariance
    from casmi.v8_unify.decision import add_bilat_forward_column

    wk_orig = add_bilat_forward_column(df, group=("qid",))
    wk_perm = add_bilat_forward_column(df_perm, group=("qid",))
    F_orig = extract_regime_features(wk_orig, all_feats)
    F_perm = extract_regime_features(wk_perm, all_feats)[inv_perm]
    assert np.isfinite(F_orig).all()
    assert np.allclose(F_orig, F_perm, atol=1e-12, rtol=1e-12), "Regime features violated candidate-permutation invariance!"

    # 2. Regime-conditioned PurePhysicsModel weights & score invariance (both qid & qid+formula)
    B = rng.normal(0.0, 0.4, size=(5, len(all_feats)))
    model = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff", "fwd45_eff"),
        weights=(0.25, 0.25, 0.10, 0.26, 0.14),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
        regime_feature_names=all_feats,
        regime_bias=(0.1, 0.0, -0.4, 0.2, 0.1),
        regime_weights=tuple(tuple(float(x) for x in row) for row in B),
        regime_min_share=0.04,
        regime_delta_clip=1.5,
    )
    W_orig = model.compute_regime_weights(df)
    W_perm = model.compute_regime_weights(df_perm)[inv_perm]
    assert np.allclose(W_orig, W_perm, atol=1e-12, rtol=1e-12)
    assert np.allclose(W_orig.sum(axis=1), 1.0, atol=1e-12)
    assert float(W_orig.min()) >= 0.04 - 1e-12

    for grp in (("qid",), ("qid", "formula")):
        s_orig = model.score(df, group=grp)
        s_perm = model.score(df_perm, group=grp)[inv_perm]
        assert np.allclose(s_orig, s_perm, atol=1e-12, rtol=1e-12)


def test_fit_regime_recovers_true_regime_trust_and_beats_static() -> None:
    """On a 2-regime panel where SpecUni+TC win on heavy/Zero-CE and Fwd+E2E win on light/CE,
    fit_regime must recover the right regime weights and beat static consensus out-of-sample."""
    df_tr, y_tr = _make_synthetic_panel(n_queries=80, k=16, seed=10)
    df_va, y_va = _make_synthetic_panel(n_queries=80, k=16, seed=99)
    feats = ("log_pmz", "ce_absent", "fwd5_expl_mean", "su_basin_std", "rag_activity", "c1_strong")
    engs = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff", "fwd45_eff")

    reg_model = PurePhysicsModel.fit_regime(
        df_tr,
        y_tr,
        feats,
        engine_cols=engs,
        groups=(("qid",), ("qid", "formula")),
        l2_bias=0.10,
        l2_regime=0.05,
        regime_min_share=0.03,
        regime_delta_clip=2.0,
    )
    static_model = PurePhysicsModel(
        engine_cols=engs,
        weights=(0.25, 0.25, 0.10, 0.26, 0.14),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
    )

    W_va = reg_model.compute_regime_weights(df_va)
    heavy_mask = (df_va["q_ce_absent"].to_numpy() > 0.5)
    light_mask = ~heavy_mask

    # On heavy/Zero-CE, SpecUni+TC share must substantially exceed light/CE share
    su_tc_heavy = float((W_va[heavy_mask, 0] + W_va[heavy_mask, 2]).mean())
    su_tc_light = float((W_va[light_mask, 0] + W_va[light_mask, 2]).mean())
    fwd_e2e_light = float((W_va[light_mask, 1] + W_va[light_mask, 3] + W_va[light_mask, 4]).mean())
    fwd_e2e_heavy = float((W_va[heavy_mask, 1] + W_va[heavy_mask, 3] + W_va[heavy_mask, 4]).mean())
    assert su_tc_heavy > su_tc_light + 0.20
    assert fwd_e2e_light > fwd_e2e_heavy + 0.20

    def _mrr(df: pl.DataFrame, y: np.ndarray, sc: np.ndarray) -> float:
        sub = df.select("qid").with_columns(pl.Series("y", y), pl.Series("sc", sc))
        rk = (
            sub.sort(["qid", "sc"], descending=[False, True])
            .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter("y")
            .group_by("qid")
            .agg(pl.col("rk").min().alias("rk"))
        )
        return float((1.0 / rk["rk"].to_numpy()).mean())

    mrr_static = _mrr(df_va, y_va, static_model.score(df_va, group=("qid",)))
    mrr_reg = _mrr(df_va, y_va, reg_model.score(df_va, group=("qid",)))
    assert mrr_reg > mrr_static + 0.02

    # Exact JSON round-trip serialization
    d = json.loads(json.dumps(reg_model.to_dict()))
    reloaded = PurePhysicsModel.from_dict(d)
    assert np.allclose(reg_model.score(df_va, group=("qid",)), reloaded.score(df_va, group=("qid",)), atol=1e-12)


def test_swapguard_missing_columns_and_null_safety() -> None:
    """When RAG/C1/acq columns are absent (SwapGuard NoRAG), regime model degrades smoothly
    with zero NaNs and random-chance MRR on uninformative permuted scores."""
    rng = np.random.default_rng(2026)
    n_q, k = 100, 32
    rows = []
    truth = []
    for q in range(n_q):
        t_i = int(rng.integers(0, k))
        for i in range(k):
            rows.append(
                {
                    "qid": q,
                    "ik14": f"SG_{q}_{i}",
                    "specuni_norag": float(rng.normal()),
                    "specuni_fwd": float(rng.normal()),
                    "e2e_score": float(rng.normal()),
                    "tc_v3_norag": float(rng.normal()),
                    "fwd5_lce_bilat": float(rng.normal()),
                    "fwd45_tta_ll": float(rng.normal()),
                    "fwd5_explained": float(rng.uniform(0.1, 0.9)),
                    "su_basin_std": float(rng.uniform(0.2, 0.8)),
                }
            )
            truth.append(i == t_i)
    sg_perm = pl.DataFrame(rows)
    y_perm = np.asarray(truth, dtype=bool)

    feats = ("has_na", "log_pmz", "c1_strong", "rag_activity", "fwd5_expl_mean", "su_basin_std", "agree_su")
    B = rng.normal(0.0, 0.5, size=(4, len(feats)))
    model = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
        regime_feature_names=feats,
        regime_bias=(0.0, 0.0, -0.5, 0.5),
        regime_weights=tuple(tuple(float(x) for x in row) for row in B),
    )
    sc = model.score(sg_perm, group=("qid",))
    assert np.isfinite(sc).all()
    sub = sg_perm.select("qid").with_columns(pl.Series("y", y_perm), pl.Series("sc", sc))
    rk = (
        sub.sort(["qid", "sc"], descending=[False, True])
        .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
        .filter("y")
        .group_by("qid")
        .agg(pl.col("rk").min().alias("rk"))
    )
    perm_mrr = float((1.0 / rk["rk"].to_numpy()).mean())
    # Expected random MRR at K=32 is H_32/32 = 0.1268; must stay near chance (zero leakage)
    assert perm_mrr < 0.20


def test_basin_std_and_acquisition_extractor_and_forbidden_guard() -> None:
    rng = np.random.default_rng(5)
    gids = np.repeat(np.arange(5), 10)
    pm = {
        "v26_physics_sev2_pf3": {"norag": rng.normal(size=50)},
        "data10x_v1_sev2_pf3": {"norag": rng.normal(size=50)},
        "v28_scratch_v26_sev2_pf3": {"norag": rng.normal(size=50)},
        "v29_clean_scratch_sev2_pf3": {"norag": rng.normal(size=50)},
    }
    sd_orig = compute_specuni_basin_std(pm, gids)
    perm = rng.permutation(50)
    inv_p = np.argsort(perm)
    pm_p = {k: {"norag": v["norag"][perm]} for k, v in pm.items()}
    sd_perm = compute_specuni_basin_std(pm_p, gids[perm])[inv_p]
    assert np.allclose(sd_orig, sd_perm, atol=1e-12)
    assert (sd_orig >= 0.0).all()

    class _MockStore:
        meta = pl.DataFrame(
            {
                "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-", "[M+H]+"],
                "mode": ["positive", "positive", "negative", "positive"],
            }
        )
        precursor_mz = np.array([250.0, 272.0, 400.0, 620.0])
        ce = np.array([[20.0, 40.0], [np.nan, np.nan], [30.0, np.nan], [0.0, np.nan]])
        peak_off = np.array([0, 30, 80, 120, 150])

    qdf = pl.DataFrame({"qid": [1, 2, 3], "spectra": [[0, 2], [1], [3]]})
    acq = extract_query_acquisition_features(qdf, _MockStore())
    assert set(REGIME_ACQ_COLS).issubset(set(acq.columns))
    r1 = acq.filter(pl.col("qid") == 1).to_dicts()[0]
    assert r1["q_has_na"] == 0.0 and r1["q_has_neg"] == 1.0 and r1["q_is_dual_pol"] == 1.0
    assert r1["q_ce_absent"] == 0.0 and r1["q_is_stepped_ce"] == 1.0
    r2 = acq.filter(pl.col("qid") == 2).to_dicts()[0]
    assert r2["q_has_na"] == 1.0 and r2["q_ce_absent"] == 1.0
    r3 = acq.filter(pl.col("qid") == 3).to_dicts()[0]
    assert r3["q_ce_absent"] == 1.0 and r3["q_pmz"] == 620.0

    # Forbidden pc_sids must raise loudly in fit_regime
    df, y = _make_synthetic_panel(n_queries=6, k=8, seed=2)
    with pytest.raises(ValueError):
        PurePhysicsModel.fit_regime(df.with_columns(pl.lit(1.0).alias("pc_sids")), y, ("log_pmz",))


def test_regime_model_end_to_end_bundle_json_and_partial_coverage() -> None:
    """Verify regime-gated PurePhysicsModel handles partial engine coverage with zero NaNs
    and preserves exact candidate-permutation invariance inside JSON-reloaded models."""
    df, y = _make_synthetic_panel(n_queries=24, k=12, seed=31)
    # Introduce realistic partial coverage on tail rows (e2e_score and fwd45 missing on 25% of rows)
    rng = np.random.default_rng(77)
    e2e_col = df["e2e_score"].to_numpy().copy()
    f45_col = df["fwd45_tta_ll"].to_numpy().copy()
    e2e_col[rng.random(len(e2e_col)) < 0.25] = np.nan
    f45_col[rng.random(len(f45_col)) < 0.25] = np.nan
    df_part = df.with_columns(pl.Series("e2e_score", e2e_col), pl.Series("fwd45_tta_ll", f45_col))

    feats = ("has_na", "has_neg", "ce_absent", "log_pmz", "c1_strong", "rag_activity", "fwd5_expl_top10", "su_basin_std")
    engs = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd5_eff", "fwd45_eff")
    model = PurePhysicsModel.fit_regime(
        df_part,
        y,
        feats,
        engine_cols=engs,
        l2_bias=0.25,
        l2_regime=0.50,
    )
    sc = model.score(df_part, group=("qid",))
    assert np.isfinite(sc).all()

    # Exact JSON roundtrip & candidate permutation invariance under partial coverage
    reloaded = PurePhysicsModel.from_dict(json.loads(json.dumps(model.to_dict())))
    perm = rng.permutation(df_part.height)
    inv_perm = np.argsort(perm)
    sc_perm = reloaded.score(df_part[perm.tolist()], group=("qid",))[inv_perm]
    assert np.allclose(sc, sc_perm, atol=1e-12, rtol=1e-12)


def test_redteam_regression_lce_centering_formula_parity_nan_safety() -> None:
    """Regression tests for red-team P0/P1/P2 findings:
    1. Centered fwd5_lce_bilat upgrade produces 0.000-sigma head/tail offset even under -20 nat shift.
    2. agree_* and peak_fwd regime weights are identical under group=('qid',) vs ('qid', 'formula').
    3. <2 SpecUni basins yield NaN -> neutral 0.0 su_basin_std (not -1.5).
    4. Single-row NaN in q_* does not wipe the query's acquisition feature.
    """
    from casmi.v8_unify.decision import add_bilat_forward_column

    # 1. Centered fwd5_lce_bilat head-vs-tail shift test
    df_lce = pl.DataFrame(
        {
            "qid": [1] * 6,
            "ik14": [f"K{i}" for i in range(6)],
            "fwd5_bilat": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
            # Head (first 3 rows) has -20 nat scale shift in BOTH lce and stock, with +0.5 LCE gain on row 0
            "fwd5_stock_bilat": [-10.0, -11.0, -12.0, np.nan, np.nan, np.nan],
            "fwd5_lce_bilat": [-9.5, -11.2, -12.3, np.nan, np.nan, np.nan],
        }
    )
    wk_lce = add_bilat_forward_column(df_lce, group=("qid",))
    f5 = wk_lce["fwd5_eff"].to_numpy()
    # Head mean must match original head mean (9.0), NEVER shifted down to -11.0 below tail (6.0)!
    assert abs(float(f5[:3].mean()) - 9.0) < 1e-12
    assert float(f5[:3].min()) > float(f5[3:].max())

    # 2. Query-level regime weights identical under group=("qid",) vs ("qid", "formula") even with agree_*/peak_fwd
    df, _ = _make_synthetic_panel(n_queries=8, k=12, seed=55)
    feats = ("agree_su", "agree_fwd", "peak_fwd", "log_pmz", "fwd5_expl_top10")
    rng = np.random.default_rng(11)
    B = rng.normal(0.0, 0.3, size=(4, len(feats)))
    m = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        regime_feature_names=feats,
        regime_bias=(0.1, 0.0, -0.3, 0.2),
        regime_weights=tuple(tuple(float(x) for x in r) for r in B),
    )
    W_q = m.compute_regime_weights(df, group=("qid",))
    W_f = m.compute_regime_weights(df, group=("qid", "formula"))
    assert np.allclose(W_q, W_f, atol=1e-12)

    # 3. <2 basins -> NaN -> neutral 0.0 feature (not -1.5)
    gids = np.repeat(np.arange(3), 5)
    sd_one = compute_specuni_basin_std({"v26_physics_sev2_pf3": {"norag": np.arange(15, dtype=float)}}, gids)
    assert np.isnan(sd_one).all()
    F_sd = extract_regime_features(pl.DataFrame({"qid": gids, "su_basin_std": sd_one}), ("su_basin_std",))
    assert np.allclose(F_sd, 0.0, atol=1e-12)

    # 4. Single-row NaN in q_* does not wipe query acquisition feature
    df_nan = pl.DataFrame({"qid": [1, 1, 1], "q_has_na": [1.0, 1.0, np.nan], "q_pmz": [600.0, np.nan, 600.0]})
    F_nan = extract_regime_features(df_nan, ("has_na", "log_pmz"))
    assert np.allclose(F_nan[:, 0], 1.0, atol=1e-12)
    assert float(F_nan[0, 1]) > 1.0


