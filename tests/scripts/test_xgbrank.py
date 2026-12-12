import json

import numpy as np
import pytest
import xgboost as xgb

from casmi.pipeline import rank, xgbrank


def ranking_fixture(seed: int = 0, groups: int = 30):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 41, groups)
    qids = np.repeat(np.arange(groups), sizes)
    x = rng.integers(0, 25, (len(qids), 4)).astype(np.float32)
    signal = x[:, 0] + 0.5 * x[:, 1] + rng.normal(0, 4, len(qids))
    label = np.zeros(len(qids), np.float32)
    for g in range(groups):
        idx = np.flatnonzero(qids == g)
        label[idx[np.argsort(-signal[idx])[:rng.integers(1, 3)]]] = 1
    return x, label, qids, sizes


LGB_RECIPE = {"objective": "lambdarank", "lambdarank_truncation_level": 25, "learning_rate": 0.05, "num_leaves": 2,
              "min_data_in_leaf": 1, "lambda_l2": 1.0, "feature_fraction": 1.0, "bagging_fraction": 1.0,
              "bagging_freq": 0, "verbosity": -1, "num_threads": 1, "deterministic": True, "seed": 0}


@pytest.mark.parametrize("scale", [1.0, 1e-3])
def test_mapped_xgboost_trees_give_lightgbm_lambdarank_scores(scale):
    import lightgbm as lgb

    x, label, qids, sizes = ranking_fixture()
    gw = np.random.default_rng(1).uniform(0.2, 3.0, len(sizes)) * scale
    ds = lgb.Dataset(x, label, group=sizes, weight=np.repeat(gw, sizes),
                     params={"min_data_in_bin": 1, "feature_pre_filter": False, "max_bin": 255, "verbosity": -1,
                             "min_data_in_leaf": 1})
    want = lgb.train(LGB_RECIPE, ds, num_boost_round=20).predict(x, raw_score=True)
    params, notes = xgbrank.params_from_lightgbm(LGB_RECIPE, gw, device="cpu")
    assert notes["weight_factor"] == pytest.approx(len(gw) / gw.sum())
    d = xgb.DMatrix(x, label=label, qid=qids, weight=gw)
    got = xgb.train(params, d, num_boost_round=20).predict(d, output_margin=True)
    np.testing.assert_allclose(got, want, rtol=5e-5, atol=1e-7)
    naive = params | {"eta": LGB_RECIPE["learning_rate"], "lambda": LGB_RECIPE["lambda_l2"]}
    off = xgb.train(naive, d, num_boost_round=20).predict(d, output_margin=True)
    assert np.abs(off - want).max() > 100 * np.abs(got - want).max()


def test_params_refuse_what_they_cannot_map():
    gw = np.ones(3)
    with pytest.raises(ValueError, match="no XGBoost mapping"):
        xgbrank.params_from_lightgbm(rank.PARAMS | {"cat_smooth": 5.0}, gw)
    with pytest.raises(ValueError, match="lambdarank"):
        xgbrank.params_from_lightgbm(rank.PARAMS | {"objective": "none"}, gw)
    with pytest.raises(ValueError, match="bagging_freq"):
        xgbrank.params_from_lightgbm(rank.PARAMS | {"bagging_freq": 2}, gw)
    p, notes = xgbrank.params_from_lightgbm(rank.PARAMS | {"seed": 3}, gw * 0.5)
    assert notes == {"weight_factor": 2.0, "no_analogue": {"min_data_in_leaf": 50}}
    assert p["eta"] == 0.1 and p["lambda"] == 4.0 and p["min_child_weight"] == pytest.approx(4e-3)
    assert (p["subsample"], p["colsample_bytree"], p["max_leaves"], p["max_depth"], p["seed"]) == (0.8, 0.8, 31, 0, 3)
    assert p["lambdarank_num_pair_per_sample"] == 25 and p["grow_policy"] == "lossguide"


@pytest.mark.parametrize("scale", [1.0, 1e-3])
def test_round0_row_hessians_are_xgboosts(scale):
    x, _, qids, sizes = ranking_fixture(seed=3)
    rng = np.random.default_rng(4)
    label = rng.integers(0, 4, len(qids)).astype(np.float32)
    label[qids == 0] = 1
    gw = rng.uniform(0.2, 3.0, len(sizes)) * scale
    h = xgbrank.row_hessians(qids, label, gw, 25)
    assert (h[qids == 0] == 0).all() and (h[qids != 0] > 0).all()
    params, _ = xgbrank.params_from_lightgbm(LGB_RECIPE | {"num_leaves": 64}, gw, device="cpu")
    params |= {"min_child_weight": 0.0, "max_leaves": 0, "max_depth": 6, "grow_policy": "depthwise"}
    d = xgb.DMatrix(x, label=label, qid=qids, weight=gw)
    b = xgb.train(params, d, num_boost_round=1)
    leaf = b.predict(d, pred_leaf=True).astype(int).ravel()
    tree = json.loads(b.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"][0]
    cover = np.asarray(tree["sum_hessian"])
    assert cover[0] == pytest.approx(h.sum(), rel=1e-5)
    leaves = np.unique(leaf)
    assert len(leaves) > 8
    np.testing.assert_allclose(np.bincount(leaf, h, len(cover))[leaves], cover[leaves], rtol=1e-4)


def test_min_data_in_leaf_becomes_the_hessian_of_that_many_mean_rows():
    x, label, qids, sizes = ranking_fixture()
    gw = np.random.default_rng(1).uniform(0.2, 3.0, len(sizes))
    recipe = rank.PARAMS | {"seed": 0}
    p, notes = xgbrank.params_from_lightgbm(recipe, gw, qids=qids, label=label, device="cpu")
    mean_h = xgbrank.row_hessians(qids, label, gw, 25).mean()
    assert p["min_child_weight"] == pytest.approx(50 * mean_h) and 50 * mean_h > 2 * notes["weight_factor"] * 1e-3
    assert notes["min_child_weight"]["round0_mean_row_hessian"] == pytest.approx(mean_h)
    assert "no_analogue" not in notes
    p2, _ = xgbrank.params_from_lightgbm(recipe, gw * 1e-3, qids=qids, label=label, device="cpu")
    assert p2["min_child_weight"] == pytest.approx(p["min_child_weight"], rel=1e-6)
    with pytest.raises(ValueError, match="together"):
        xgbrank.params_from_lightgbm(recipe, gw, qids=qids, device="cpu")


def test_group_weights_are_per_query():
    qids = np.array([0, 0, 2, 2, 2, 5])
    assert xgbrank.group_weights(qids, np.array([1.0, 1.0, 0.5, 0.5, 0.5, 2.0])).tolist() == [1.0, 0.5, 2.0]
    with pytest.raises(ValueError, match="different weights"):
        xgbrank.group_weights(qids, np.array([1.0, 1.0, 0.5, 0.4, 0.5, 2.0]))
    with pytest.raises(ValueError, match="qid order"):
        xgbrank.group_weights(qids[::-1], np.ones(6))

