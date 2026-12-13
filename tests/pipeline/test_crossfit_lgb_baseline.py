from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import component, folds, lgb_baseline, rankeval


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


def test_feature_schema_fail_closed_and_config_validation():
    with pytest.raises(ValueError, match="spectral_cols must be non-empty"):
        lgb_baseline.FeatureSchema(spectral_cols=(), prior_cols=("p1",))
    with pytest.raises(ValueError, match="prior_cols must be non-empty"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=())
    with pytest.raises(ValueError, match="pairwise disjoint"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1", "x"), prior_cols=("x",))
    with pytest.raises(ValueError, match="pairwise disjoint"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("p1",), shape_cols=("s1",))
    with pytest.raises(ValueError, match="pairwise disjoint"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("p1",), shape_cols=("p1",))
    with pytest.raises(ValueError, match="duplicates"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1", "s1"), prior_cols=("p1",))
    with pytest.raises(ValueError, match="ppm_col"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("ppm", "p1"))
    with pytest.raises(ValueError, match="ppm_col"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("p1",), shape_cols=("ppm",))
    with pytest.raises(ValueError, match="np_clear_cols"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("p1",), np_clear_cols=("s1",))
    with pytest.raises(ValueError, match="categorical_cols"):
        lgb_baseline.FeatureSchema(spectral_cols=("s1",), prior_cols=("p1",), categorical_cols=("unknown",))

    for kwargs in (
        dict(spectral_cols=("s1",), prior_cols=("in_library",)),
        dict(spectral_cols=("in_library",), prior_cols=("p1",)),
        dict(spectral_cols=("s1",), prior_cols=("p1",), shape_cols=("src.in_library",)),
    ):
        with pytest.raises(ValueError, match="allow_exposed_library"):
            lgb_baseline.FeatureSchema(**kwargs)

    ok = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("in_library", "p1"),
        np_clear_cols=("p1",),
        allow_exposed_library=True,
    )
    assert "in_library" in ok.prior_cols

    with pytest.raises(ValueError, match="recipe"):
        lgb_baseline.LgbConfig(recipe="invalid")
    with pytest.raises(ValueError, match="shape_block"):
        lgb_baseline.LgbConfig(shape_block="invalid")
    with pytest.raises(ValueError, match="strictly increasing"):
        lgb_baseline.LgbConfig(rounds_ladder=(50, 50))
    with pytest.raises(ValueError, match="hard_by"):
        lgb_baseline.LgbConfig(hard_neg=5, hard_by=None)


def test_build_features_and_interaction_constraints_modes():
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1", "s_cat"),
        prior_cols=("p1", "log1p_pc_literature", "in_coconut", "in_lotus"),
        shape_cols=("sh1",),
        np_clear_cols=("in_coconut", "in_lotus"),
        categorical_cols=("s_cat",),
    )
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 1, 1],
            "formula": ["F1", "F1", "F2", "F1", "F2"],
            "metric_key": ["K0", "K1", "K2", "K3", "K4"],
            "is_true": [True, False, False, True, False],
            "ppm": [0.5, -1.2, 2.0, -0.3, 1.5],
            "s1": [3.0, 1.0, 2.0, 4.0, 0.5],
            "s_cat": ["a", "b", "a", "b", "a"],
            "p1": [1.0, 0.2, 0.8, 0.9, 0.1],
            "log1p_pc_literature": [2.0, 0.0, 1.0, 0.5, 0.0],
            "in_coconut": [1, 0, 0, 1, 0],
            "in_lotus": [0, 0, 1, 0, 0],
            "sh1": [10.0, 10.0, 10.0, 20.0, 20.0],
        }
    )
    feat_df, names, group_map = lgb_baseline.build_features(df, schema)
    assert feat_df.columns == names
    assert set(names) == set(group_map)
    assert set(group_map.values()) <= {"spectral", "prior", "shape"}
    assert all(dt == pl.Float32 for dt in feat_df.dtypes)
    for col in ("n_cands", "n_formulas", "formula_isomers", "formula_share", "sh1"):
        assert group_map[col] == "shape"
    for col in ("ppm", "abs_ppm", "s1", "s1_gap", "s1_pct", "s1_fgap", "s1_fmax_gap", "s1_fmean", "s_cat"):
        assert group_map[col] == "spectral"
    for col in ("p1", "p1_gap", "p1_pct", "p1_fgap", "p1_fmax_gap", "formula_literature", "formula_np"):
        assert group_map[col] == "prior"

    with pytest.raises(ValueError, match="unmapped feature"):
        lgb_baseline.interaction_constraints(names + ["ghost"], group_map, "both")
    with pytest.raises(ValueError, match="shape_block"):
        lgb_baseline.interaction_constraints(names, group_map, "bad")

    grouped = lgb_baseline.feature_groups(names, group_map)
    s_set, p_set, sh_set = set(grouped["spectral"]), set(grouped["prior"]), set(grouped["shape"])

    ic_both = lgb_baseline.interaction_constraints(names, group_map, "both")
    assert set(ic_both[0]) == s_set | sh_set
    assert set(ic_both[1]) == p_set | sh_set
    assert set(ic_both[0]) & set(ic_both[1]) == sh_set

    ic_spec = lgb_baseline.interaction_constraints(names, group_map, "spectral")
    assert set(ic_spec[0]) == s_set | sh_set
    assert set(ic_spec[1]) == p_set
    assert set(ic_spec[0]) & set(ic_spec[1]) == set()

    ic_none = lgb_baseline.interaction_constraints(names, group_map, "none")
    assert set(ic_none[0]) == s_set
    assert set(ic_none[1]) == p_set
    assert (set(ic_none[0]) | set(ic_none[1])) & sh_set == set()


def test_clear_np_truth_duplicates_and_full_bag_recompute():
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("p_np", "p_keep"),
        np_clear_cols=("p_np",),
        lit_col=None,
        np_flag_cols=(),
        ppm_col=None,
    )
    df = pl.DataFrame(
        {
            "bag": [1, 1, 1, 1, 2, 2],
            "formula": ["F1", "F1", "F1", "F2", "F1", "F2"],
            "metric_key": ["K_TRUE", "K_TRUE", "K_ISO", "K_F2", "K_TRUE", "K_OTHER"],
            "is_true": [True, False, False, False, False, True],
            "s1": [3.0, 2.5, 1.0, 2.0, 1.0, 4.0],
            "p_np": [10.0, 9.0, 2.0, 6.0, 8.0, 5.0],
            "p_keep": [3.0, 3.0, 1.0, 4.0, 2.0, 7.0],
        }
    )
    cleared = lgb_baseline.clear_np_truth(df, schema)
    assert cleared["p_np"].to_list() == [0.0, 0.0, 2.0, 6.0, 8.0, 0.0]
    assert cleared["p_keep"].to_list() == df["p_keep"].to_list()

    feat, _, _ = lgb_baseline.build_features(cleared, schema)
    assert feat["p_np_gap"][0] == pytest.approx(-6.0, abs=1e-6)
    assert feat["p_np_gap"][1] == pytest.approx(-6.0, abs=1e-6)
    assert feat["p_np_gap"][3] == pytest.approx(0.0, abs=1e-6)
    assert feat["p_np_fgap"][0] == pytest.approx(-2.0, abs=1e-6)
    assert feat["p_np_fmax_gap"][0] == pytest.approx(-4.0, abs=1e-6)
    assert feat["p_np_fmax_gap"][3] == pytest.approx(0.0, abs=1e-6)


def test_clear_all_priors_zeroes_priors_and_formula_aggregates():
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("p1", "log1p_pc_literature", "in_coconut", "in_lotus"),
        np_clear_cols=("in_coconut",),
    )
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 1, 1],
            "formula": ["F1", "F1", "F2", "F1", "F2"],
            "metric_key": ["A", "B", "C", "D", "E"],
            "is_true": [True, False, False, True, False],
            "ppm": [0.2, -0.5, 1.1, 0.1, -2.0],
            "s1": [3.0, 1.0, 2.0, 5.0, 1.0],
            "p1": [4.0, 1.0, 2.5, 3.0, 0.5],
            "log1p_pc_literature": [3.0, 1.0, 2.0, 4.0, 0.0],
            "in_coconut": [1, 1, 0, 0, 1],
            "in_lotus": [0, 1, 1, 1, 0],
        }
    )
    f_orig, names, group_map = lgb_baseline.build_features(df, schema)
    cleared = lgb_baseline.clear_all_priors(df, schema)
    f_zero, _, _ = lgb_baseline.build_features(cleared, schema)

    for c in ("p1", "log1p_pc_literature", "in_coconut", "in_lotus"):
        assert (cleared[c].to_numpy() == 0).all()
    assert (f_zero["formula_literature"].to_numpy() == 0.0).all()
    assert (f_zero["formula_np"].to_numpy() == 0.0).all()
    for name in names:
        if group_map[name] == "prior" and not name.endswith("_pct"):
            assert (f_zero[name].to_numpy() == 0.0).all()
        elif group_map[name] in ("spectral", "shape"):
            assert np.array_equal(f_zero[name].to_numpy(), f_orig[name].to_numpy())


def test_permute_spectral_raw_synchronized_derangement_and_ppm():
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1", "s2"),
        prior_cols=("p1",),
        lit_col=None,
        np_flag_cols=(),
    )
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 0, 1, 1, 1, 2],
            "formula": ["F1", "F1", "F2", "F2", "F1", "F2", "F2", "F1"],
            "metric_key": [f"K{i}" for i in range(8)],
            "is_true": [True, False, False, False, True, False, False, True],
            "s1": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 99.0],
            "s2": [11.0, 21.0, 31.0, 41.0, 101.0, 201.0, 301.0, 991.0],
            "ppm": [0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 15.0, 49.5],
            "p1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        }
    )

    p_no_ppm = lgb_baseline.permute_spectral_raw(df, schema, seed=17, include_ppm=False)
    assert np.array_equal(p_no_ppm["p1"].to_numpy(), df["p1"].to_numpy())
    assert np.array_equal(p_no_ppm["ppm"].to_numpy(), df["ppm"].to_numpy())
    assert np.allclose(p_no_ppm["s2"].to_numpy(), 10.0 * p_no_ppm["s1"].to_numpy() + 1.0)
    assert (p_no_ppm["s1"].to_numpy()[:7] != df["s1"].to_numpy()[:7]).all()
    assert p_no_ppm["s1"][7] == df["s1"][7]
    assert sorted(p_no_ppm["s1"].to_list()[:4]) == sorted(df["s1"].to_list()[:4])
    assert sorted(p_no_ppm["s1"].to_list()[4:7]) == sorted(df["s1"].to_list()[4:7])

    f_perm, _, _ = lgb_baseline.build_features(p_no_ppm, schema)
    exp_fmean_b0_f1 = float(np.mean(p_no_ppm["s1"].to_numpy()[:2]))
    assert f_perm["s1_fmean"][0] == pytest.approx(exp_fmean_b0_f1, abs=1e-5)

    p_with_ppm = lgb_baseline.permute_spectral_raw(df, schema, seed=17, include_ppm=True)
    assert (p_with_ppm["ppm"].to_numpy()[:7] != df["ppm"].to_numpy()[:7]).all()
    assert np.allclose(p_with_ppm["ppm"].to_numpy(), 0.5 * p_with_ppm["s1"].to_numpy())
    assert np.allclose(p_with_ppm["s2"].to_numpy(), 10.0 * p_with_ppm["s1"].to_numpy() + 1.0)


def test_max_neg_subsampling_preserves_full_bag_derived_features():
    rng = np.random.default_rng(77)
    n_cands = 31
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1", "s2"),
        prior_cols=("p1", "log1p_pc_literature", "in_coconut"),
        np_clear_cols=("in_coconut",),
        np_flag_cols=("in_coconut",),
    )
    df = pl.DataFrame(
        {
            "bag": [0] * n_cands,
            "formula": [f"F{i % 3}" for i in range(n_cands)],
            "metric_key": [f"K{i}" for i in range(n_cands)],
            "is_true": [i == 0 for i in range(n_cands)],
            "ppm": rng.normal(0.0, 2.0, size=n_cands),
            "s1": rng.normal(0.0, 2.0, size=n_cands),
            "s2": rng.normal(0.0, 2.0, size=n_cands),
            "p1": rng.uniform(0.0, 5.0, size=n_cands),
            "log1p_pc_literature": rng.uniform(0.0, 4.0, size=n_cands),
            "in_coconut": [1 if i % 4 == 0 else 0 for i in range(n_cands)],
        }
    )
    full_feat, names, _ = lgb_baseline.build_features(df, schema)
    full_x = full_feat.to_numpy()
    full_aug_x = lgb_baseline.build_features(lgb_baseline.clear_np_truth(df, schema), schema)[0].to_numpy()

    is_true = df["is_true"].to_numpy()
    starts = np.array([0], dtype=np.int64)
    ends = np.array([n_cands], dtype=np.int64)
    bag_mask = np.array([True])

    cfg_none = lgb_baseline.LgbConfig(max_neg=None, seed=11)
    keep_none = lgb_baseline._subsample_mask(df, schema, cfg_none, is_true, starts, ends)
    o_none, x_none, a_none, xa_none = lgb_baseline._extract_feature_blocks(
        df, schema, starts, ends, bag_mask, keep_none, bag_mask, len(names), {}
    )

    cfg_sub = lgb_baseline.LgbConfig(max_neg=5, hard_neg=2, hard_by="s1", seed=11)
    keep_sub = lgb_baseline._subsample_mask(df, schema, cfg_sub, is_true, starts, ends)
    o_sub, x_sub, a_sub, xa_sub = lgb_baseline._extract_feature_blocks(
        df, schema, starts, ends, bag_mask, keep_sub, bag_mask, len(names), {}
    )

    assert len(o_sub) < len(o_none)
    assert 0 in o_sub
    assert np.array_equal(x_none, full_x)
    assert np.array_equal(x_sub, full_x[o_sub])
    assert np.array_equal(xa_none, full_aug_x)
    assert np.array_equal(xa_sub, full_aug_x[a_sub])


def _synthetic_crossfit_dataset(seed: int = 2026):
    rng = np.random.default_rng(seed)
    group_specs = (
        ("np_annotated", "timstof", 25),
        ("np_unannotated", "timstof", 20),
        ("other_e180", "timstof", 20),
        ("other_public", "public", 20),
        ("absent", "timstof", 10),
    )
    roster_rows: list[dict] = []
    mol_id = 0
    for pg, dom, count in group_specs:
        for i in range(count):
            roster_rows.append(
                {
                    "bag": mol_id,
                    "mol_id": mol_id,
                    "cluster": mol_id,
                    "fold": i % 5,
                    "probe_group": pg,
                    "domain": dom,
                    "domain_group": f"{pg}|{dom}",
                    "absent": pg == "absent",
                }
            )
            mol_id += 1
    n_mols = mol_id
    rost = pl.DataFrame(roster_rows)
    fold_arr = rost["fold"].to_numpy().astype(np.int8)

    edge_a: list[int] = []
    edge_b: list[int] = []
    for k in range(5):
        mols_k = np.flatnonzero(fold_arr == k)
        mols_next = np.flatnonzero(fold_arr == ((k + 1) % 5))
        for t in range(2):
            edge_a.append(int(mols_k[t]))
            edge_b.append(int(mols_next[t]))
    ea = np.array(edge_a, dtype=np.int64)
    eb = np.array(edge_b, dtype=np.int64)
    buf_arr = folds.buffers(fold_arr, ea, eb, folds=5)
    assert (buf_arr > 0).any()

    folds_df = pl.DataFrame(
        {
            "mol_id": np.arange(n_mols, dtype=np.int64),
            "family": np.arange(n_mols, dtype=np.int64),
            "fold": fold_arr,
            "buffer": buf_arr,
        }
    )
    relations = {
        "morgan_a": ea.astype(np.int32),
        "morgan_b": eb.astype(np.int32),
        "alias_a": np.zeros(0, dtype=np.int64),
        "alias_b": np.zeros(0, dtype=np.int64),
    }

    n_cands = 20
    cand_rows: list[dict] = []
    for rec in rost.iter_rows(named=True):
        b = rec["bag"]
        m = rec["mol_id"]
        pg = rec["probe_group"]
        is_abs = rec["absent"]
        is_np = pg in ("np_annotated", "np_unannotated")
        s1 = rng.normal(0.0, 1.0, size=n_cands)
        s2 = rng.normal(0.0, 1.0, size=n_cands)
        s_strong = rng.normal(0.0, 1.0, size=n_cands)
        ppm = rng.normal(0.0, 3.0, size=n_cands)
        p1 = rng.normal(0.0, 1.0, size=n_cands)
        lit = np.maximum(0.0, rng.normal(0.2, 0.8, size=n_cands))
        in_coc = (rng.random(n_cands) < 0.15).astype(np.int64)
        in_lot = (rng.random(n_cands) < 0.15).astype(np.int64)
        if not is_abs:
            s1[0] += 1.7
            s2[0] += 1.4
            s_strong[0] += 4.2
            ppm[0] = float(rng.normal(0.0, 0.4))
            p1[0] += 2.2
            if pg == "np_annotated":
                lit[0] += 2.5
            if is_np:
                in_coc[0] = 1
        for i in range(n_cands):
            cand_rows.append(
                {
                    "bag": b,
                    "mol_id": m,
                    "metric_key": f"M{m}_K{i}",
                    "formula": f"F{i % 4}",
                    "is_true": (not is_abs) and (i == 0),
                    "s1": float(s1[i]),
                    "s2": float(s2[i]),
                    "s_strong": float(s_strong[i]),
                    "ppm": float(ppm[i]),
                    "p1": float(p1[i]),
                    "log1p_pc_literature": float(lit[i]),
                    "in_coconut": int(in_coc[i]),
                    "in_lotus": int(in_lot[i]),
                }
            )
    cands = pl.DataFrame(cand_rows)
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1", "s2"),
        prior_cols=("p1", "log1p_pc_literature", "in_coconut", "in_lotus"),
        np_clear_cols=("in_coconut", "in_lotus"),
    )
    return rost, folds_df, relations, cands, schema


def test_fit_crossfit_lgb_zero_leakage_with_buffer_bits():
    rost, folds_df, relations, cands, schema = _synthetic_crossfit_dataset(seed=701)
    fold_arr = folds_df["fold"].to_numpy()
    buf_arr = folds_df["buffer"].to_numpy()
    cfg = lgb_baseline.LgbConfig(
        recipe="v13",
        rounds_ladder=(4, 8),
        num_leaves=7,
        min_data_in_leaf=4,
        max_neg=15,
        num_threads=2,
        seed=701,
    )
    res = lgb_baseline.fit_crossfit_lgb(cands, folds_df, schema, cfg)
    for k in range(5):
        trained_k = res.component_trained[k]
        assert trained_k.shape == (folds_df.height,)
        assert trained_k.dtype == bool
        assert not trained_k[fold_arr == k].any()
        assert not trained_k[((buf_arr >> k) & 1) == 1].any()
        assert np.array_equal(trained_k, folds.fit_mask(fold_arr, buf_arr, (k,)))
        lvl = component.exposure(trained_k, relations=relations, table=folds_df)
        fold_k_mols = np.flatnonzero(fold_arr == k)
        assert component.column(component.Component(f"lgb_f{k}", "ranking", trained_k), fold_k_mols, lvl) == "clean"

    extra_up = np.zeros(folds_df.height, dtype=bool)
    extra_up[0] = True
    res_up = lgb_baseline.fit_crossfit_lgb(
        cands, folds_df, schema, cfg, eval_folds=(0,), upstream_trained={0: extra_up}
    )
    assert res_up.component_trained[0][0]


def test_fit_crossfit_lgb_v13_factorized_and_end_to_end_compare_rankers():
    rost, folds_df, relations, cands, schema = _synthetic_crossfit_dataset(seed=808)
    ladder = (6, 12, 18)
    cfg_v13 = lgb_baseline.LgbConfig(
        recipe="v13",
        rounds_ladder=ladder,
        num_leaves=7,
        min_data_in_leaf=5,
        max_neg=15,
        num_threads=2,
        seed=808,
    )
    cfg_fac = lgb_baseline.LgbConfig(
        recipe="factorized",
        rounds_ladder=ladder,
        num_leaves=7,
        min_data_in_leaf=5,
        max_neg=15,
        num_threads=2,
        shape_block="none",
        seed=808,
    )

    res_v13 = lgb_baseline.fit_crossfit_lgb(cands, folds_df, schema, cfg_v13)
    res_fac = lgb_baseline.fit_crossfit_lgb(cands, folds_df, schema, cfg_fac)

    for res in (res_v13, res_fac):
        assert len(res.boosters) == 5
        assert np.isfinite(res.oof_scores).all()
        assert np.isfinite(res.zp_scores).all()
        assert np.isfinite(res.swap_scores).all()
        assert np.isfinite(res.swap_ppm_scores).all()
        for k in range(5):
            assert res.fold_rounds[k] in ladder
            assert res.fold_temps[k] > 0.0
            assert set(res.inner_history[k]) == set(ladder)

    sample_x = lgb_baseline.build_features(cands.head(40), schema)[0].to_numpy()
    b0 = res_v13.boosters[0]
    preds_l = lgb_baseline.predict_ladder(b0, sample_x, (2, 4, res_v13.fold_rounds[0]))
    for r, arr in preds_l.items():
        direct = np.asarray(b0.predict(sample_x, num_iteration=r), dtype=np.float64)
        assert np.allclose(arr, direct, atol=1e-10)

    fac_b0 = res_fac.boosters[0]
    grouped = lgb_baseline.feature_groups(res_fac.feature_names, res_fac.group_map)
    s_cols = grouped["spectral"]
    p_cols = grouped["prior"]
    x_a = sample_x[:10].copy()
    x_b = x_a.copy()
    x_b[:, p_cols] += 1.5
    x_c = x_a.copy()
    x_c[:, s_cols] += 2.0
    x_d = x_c.copy()
    x_d[:, p_cols] += 1.5
    diff_spec1 = np.asarray(fac_b0.predict(x_b)) - np.asarray(fac_b0.predict(x_a))
    diff_spec2 = np.asarray(fac_b0.predict(x_d)) - np.asarray(fac_b0.predict(x_c))
    assert np.allclose(diff_spec1, diff_spec2, atol=1e-10)

    lgb_full_bags = rankeval.reduce_candidates(cands.with_columns(pl.Series("score", res_v13.oof_scores)))
    lgb_zp_df = cands.with_columns(pl.Series("score", res_v13.zp_scores))
    lgb_zp_bags = rankeval.reduce_candidates(lgb_zp_df)
    lgb_swap_df = cands.with_columns(pl.Series("score", res_v13.swap_scores))
    lgb_swap = rankeval.swapguard_metrics(lgb_zp_df, lgb_swap_df)

    strong_schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s_strong",),
        prior_cols=("p1",),
        lit_col=None,
        np_flag_cols=(),
        ppm_col=None,
    )
    strong_full_bags = rankeval.reduce_candidates(
        cands.with_columns((4.0 * pl.col("s_strong") + 1.5 * pl.col("p1")).alias("score"))
    )
    strong_zp_df = cands.with_columns((4.0 * pl.col("s_strong")).alias("score"))
    strong_zp_bags = rankeval.reduce_candidates(strong_zp_df)
    strong_perm_df = lgb_baseline.permute_spectral_raw(cands, strong_schema, seed=909).with_columns(
        (4.0 * pl.col("s_strong")).alias("score")
    )
    strong_swap = rankeval.swapguard_metrics(strong_zp_df, strong_perm_df)

    clean_trained = np.zeros(folds_df.height, dtype=bool)
    clean_alt = component.Component("strong", "ranking", clean_trained, exposed=False)
    clean_lgb = component.Component("lgb_v13", "ranking", clean_trained, exposed=False)
    parity_ok = {"pass": True, "n_queries": rost.height, "top1_match_rate": 1.0, "top25_exact_rate": 1.0, "fallback_rate": 0.0}

    rep_pass = rankeval.compare_rankers(
        strong_full_bags,
        lgb_full_bags,
        rost,
        alt_zp_bags=strong_zp_bags,
        lgb_zp_bags=lgb_zp_bags,
        alt_swap=strong_swap,
        lgb_swap=lgb_swap,
        alt_component=clean_alt,
        lgb_component=clean_lgb,
        serve_parity=parity_ok,
        probe_stats=_probe_stats_clean(),
        config=rankeval.GateConfig(draws=256, candidates=4000, seed=808),
        relations=relations,
        folds_table=folds_df,
    )
    assert rep_pass["verdict"] == "PASS"
    assert all(st == "pass" for st in rep_pass["gate_statuses"].values())

    rng = np.random.default_rng(910)
    noise = rng.normal(0.0, 1.0, size=cands.height)
    cands_sc = cands.with_columns(pl.Series("noise", noise))
    sc_schema = lgb_baseline.FeatureSchema(
        spectral_cols=("noise",),
        prior_cols=("p1",),
        lit_col=None,
        np_flag_cols=(),
        ppm_col=None,
    )
    sc_full_bags = rankeval.reduce_candidates(
        cands_sc.with_columns((5.0 * pl.col("p1") + 0.01 * pl.col("noise")).alias("score"))
    )
    sc_zp_bags = rankeval.reduce_candidates(cands_sc.with_columns((0.01 * pl.col("noise")).alias("score")))
    sc_orig_swap = cands_sc.with_columns((5.0 * pl.col("p1") + 0.01 * pl.col("noise")).alias("score"))
    sc_perm_swap = lgb_baseline.permute_spectral_raw(cands_sc, sc_schema, seed=911).with_columns(
        (5.0 * pl.col("p1") + 0.01 * pl.col("noise")).alias("score")
    )
    sc_swap = rankeval.swapguard_metrics(sc_orig_swap, sc_perm_swap)

    rep_fail = rankeval.compare_rankers(
        sc_full_bags,
        lgb_full_bags,
        rost,
        alt_zp_bags=sc_zp_bags,
        lgb_zp_bags=lgb_zp_bags,
        alt_swap=sc_swap,
        lgb_swap=lgb_swap,
        alt_component=clean_alt,
        lgb_component=clean_lgb,
        serve_parity=parity_ok,
        probe_stats=_probe_stats_clean(),
        config=rankeval.GateConfig(draws=256, candidates=4000, seed=808),
        relations=relations,
        folds_table=folds_df,
    )
    assert rep_fail["verdict"] == "FAIL"
    assert rep_fail["gates"]["prior_cleared_zp"]["status"] == "fail"
    assert rep_fail["gates"]["swapguard"]["status"] == "fail"
