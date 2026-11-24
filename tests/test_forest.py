"""casmi.forest equals lightgbm.Booster.predict bit for bit, on a model with every split kind the rankers use."""

import lightgbm as lgb
import numpy as np
import pytest

from casmi import forest


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 6)).astype(np.float32)
    x[:, 2] = rng.integers(0, 40, n)  # categorical, more than 32 categories (two bitset words)
    x[rng.random(n) < 0.2, 0] = np.nan  # NaN splits
    x[rng.random(n) < 0.3, 1] = 0.0  # zero-heavy
    x[:, 4] = np.round(x[:, 4], 1)  # values exactly at thresholds
    y = (np.nan_to_num(x[:, 0]) + (x[:, 2] % 3 == 0) + x[:, 4] > 0.5).astype(int)
    data = lgb.Dataset(x, y, categorical_feature=[2], free_raw_data=False)
    booster = lgb.train({"objective": "binary", "num_leaves": 15, "verbose": -1, "min_data_per_group": 5,
                         "cat_smooth": 1, "max_cat_to_onehot": 2, "use_missing": True}, data, num_boost_round=40)
    path = tmp_path_factory.mktemp("forest") / "model.txt"
    booster.save_model(str(path))
    return path, lgb.Booster(model_file=str(path))


def probe_rows(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2000, 6)).astype(np.float32)
    x[:, 2] = rng.integers(-3, 70, 2000)  # negative and unseen categories
    x[rng.random(2000) < 0.2, 2] = np.nan
    x[rng.random(2000) < 0.2, 0] = np.nan
    x[rng.random(2000) < 0.1, 1] = np.nan
    x[rng.random(2000) < 0.2, 1] = 0.0
    x[rng.random(2000) < 0.05, 3] = -0.0
    x[rng.random(2000) < 0.05, 3] = 1e-38  # below kZeroThreshold: LightGBM reads it as 0
    x[rng.random(2000) < 0.05, 3] = np.float32(-1e-35)  # at kZeroThreshold (the float 1e-35f): zero too
    x[:, 4] = np.round(x[:, 4], 1)
    return x


def test_numpy_walk_equals_lightgbm(model):
    path, booster = model
    f = forest.load(path)
    assert (f.decision & forest.CATEGORICAL).any()
    assert not f.raw_output  # binary: predict() is the sigmoid of the raw score
    x = probe_rows()
    np.testing.assert_array_equal(forest.predict_numpy(f, x), booster.predict(x, raw_score=True))


@pytest.mark.gpu
def test_gpu_walk_equals_lightgbm(model):
    path, booster = model
    x = probe_rows(2)
    got = forest.predict_folds([path, path], x, chunk=700)
    want = booster.predict(x, raw_score=True)
    np.testing.assert_array_equal(got[0], want)
    np.testing.assert_array_equal(got[1], want)


LADDER = (1, 7, 20, 33, 40)


def increments(booster, x, ladder):
    """casmi.rank.predict_ladder's sums (one Booster.predict per rung, added to the running total)."""
    out, acc, prev = [], np.zeros(len(x)), 0
    for k in ladder:
        acc = acc + booster.predict(x, start_iteration=prev, num_iteration=k - prev, raw_score=True)
        out.append(acc)
        prev = k
    return np.stack(out)


def test_numpy_ladder_equals_the_increments(model):
    path, booster = model
    x = probe_rows(3)
    np.testing.assert_array_equal(forest.predict_numpy(forest.load(path), x, LADDER), increments(booster, x, LADDER))


def test_an_in_memory_booster_parses_as_its_saved_model(model):
    path, booster = model
    a, b = forest.from_booster(booster), forest.load(path)
    for field in ("feature", "threshold", "decision", "left", "right", "leaf", "depth", "cat_bounds", "cat_bits"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("ladder", [(0, 5), (5, 5), (3, 41), ()])
def test_a_bad_ladder_is_refused(model, ladder):
    with pytest.raises(ValueError, match="ladder"):
        forest.rungs(forest.load(model[0]), ladder)


@pytest.mark.gpu
def test_gpu_ladder_by_fold_equals_each_folds_increments(model, tmp_path):
    path, booster = model
    rng = np.random.default_rng(4)
    x = probe_rows(4)
    y = (np.nan_to_num(x[:, 0]) > 0).astype(int)
    # a second fold with the same feature names: a lambdarank model over the same columns
    ranker = lgb.train({"objective": "lambdarank", "num_leaves": 7, "verbose": -1, "min_data_in_leaf": 5},
                       lgb.Dataset(x, y, group=[100] * 20, categorical_feature=[2]), num_boost_round=40)
    models = [booster, ranker]
    fold = rng.integers(0, 2, len(x))
    got = forest.predict_held_out(models, x, fold, LADDER, chunk=700)
    for f, b in enumerate(models):
        np.testing.assert_array_equal(got[:, fold == f], increments(b, x[fold == f], LADDER))
    plain = forest.predict_held_out([path, path], x, fold, chunk=900)
    np.testing.assert_array_equal(plain, booster.predict(x, raw_score=True))


def test_random_forest_is_refused(tmp_path):
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(500, 3)), rng.normal(size=500)
    booster = lgb.train({"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.8, "verbose": -1},
                        lgb.Dataset(x, y), num_boost_round=3)
    booster.save_model(str(tmp_path / "rf.txt"))
    with pytest.raises(ValueError, match="averaged"):
        forest.load(tmp_path / "rf.txt")
