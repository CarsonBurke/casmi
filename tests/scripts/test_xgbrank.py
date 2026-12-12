"""casmi.xgbrank and the ranker lab's XGBoost learner (`lab.fit_xgb`, the x-* arms).

- The mapping: on a fixture where both learners bin every value apart, XGBoost's trees under
  `params_from_lightgbm` give LightGBM lambdarank's scores to float rounding over 20 rounds, with weights at any
  scale; without the mapping's two factors they do not. The trees are stumps: below the root LightGBM never splits a
  node on a feature none of whose splits gained at an ancestor (its `is_splittable` pruning), which XGBoost has no
  counterpart for, so deeper trees part at the first such node (casmi.xgbrank's docstring).
- The lab's fit on a small synthetic lab (CPU here; on the GPU in the `gpu` tests): every shortlist row scored by its
  own fold's saved model, each rung equal to the model truncated there; the fold's rows, copies, labels and per-query
  weights as fit_gbdt builds them; the categorical features as XGBoost categoricals; two fits equal bit for bit.

XGBoost and CuPy are the project's `ranker` dependency group (installed by default); the GPU tests run in an mlq job.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import xgboost as xgb

from casmi import rank, xgbrank

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
import lab  # noqa: E402

# ---------------------------------------------------------------------------------------------------- the mapping


def ranking_fixture(seed: int = 0, groups: int = 30):
    """Queries of 5-40 rows (above and below the truncation level), one or two positives each, integer-valued
    features (every value its own bin in both learners), rows in qid order."""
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


@pytest.mark.parametrize("scale", [1.0, 1e-3])  # mean-1 weights, and weights summing to far below the group count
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
    # (LightGBM reads its sigmoid from a table, and sums in another order)
    np.testing.assert_allclose(got, want, rtol=5e-5, atol=1e-7)
    # without the Hessian and weight factors (eta and lambda as LightGBM's), the trees are other trees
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
    """`row_hessians` against XGBoost's own first round: every leaf's cover (its rows' Hessian sum) of a deep tree,
    on graded labels, unequal query weights, queries past the truncation level and a query of equal labels."""
    x, _, qids, sizes = ranking_fixture(seed=3)
    rng = np.random.default_rng(4)
    label = rng.integers(0, 4, len(qids)).astype(np.float32)
    label[qids == 0] = 1  # no pair: no Hessian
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
    # the bound is a curvature scale: invariant to the weights' scale, as LightGBM's row count is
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


# ---------------------------------------------------------------------------------------------------- the lab's fit


NAMES = ["s1", "s1_gap", "edit_kind", "prior", "anb_s1", "in_coconut", "in_lotus"]


def synthetic_lab(tmp_path: Path, seed: int = 0, n_q: int = 40, arm: "lab.Arm | None" = None) -> "lab.Training":
    """A lab of `n_q` queries in the shapes `lab.training` gives: full lists (6-30 rows), training rows (the full rows
    less a few held rows), cleared copies of some trained queries, untrained queries (weight 0), family folds."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(6, 31, n_q)
    qid_f = np.repeat(np.arange(n_q), sizes)
    n = len(qid_f)
    x = rng.normal(size=(n, len(NAMES))).astype(np.float32)
    x[:, 2] = rng.integers(0, 4, n)  # edit_kind's codes (rank.EDIT_KINDS), missing where not generated
    x[rng.random(n) < 0.3, 2] = np.nan
    x[rng.random(n) < 0.1, 0] = np.nan
    x[:, 5:] = rng.random((n, 2)) < 0.4
    is_true = np.zeros(n, bool)
    for q in range(n_q):
        idx = np.flatnonzero(qid_f == q)
        is_true[idx[np.argmax(np.nan_to_num(x[idx, 0]) + (x[idx, 2] == 1))]] = True
    held = (rng.random(n) < 0.05) & ~is_true
    full_row = np.flatnonzero(~held)
    qid_t = qid_f[full_row].astype(np.int64)
    weight_q = np.where(rng.random(n_q) < 0.85, rng.uniform(0.2, 2.0, n_q), 0.0)
    trained_q = weight_q > 0
    copied_q = trained_q & (rng.random(n_q) < 0.4)
    aug_t = copied_q[qid_t]
    x_aug = x[full_row][aug_t].copy()
    x_aug[:, 5:] = 0  # cleared memberships
    np.save(tmp_path / "X_full.npy", x)
    np.save(tmp_path / "X_train.npy", x[full_row])
    np.save(tmp_path / "X_aug.npy", x_aug)
    (tmp_path / "prep.json").write_text(json.dumps({"names": NAMES}))
    arm = arm or lab.Arm(folds="family", rounds=20, wscale="mean1", pools=lab.E180, learner="xgb")
    share = arm.non_np_share
    keep_t = trained_q[qid_t]
    return lab.Training(
        arm, tmp_path, NAMES, pl.DataFrame({"qid": np.arange(n_q)}),
        pl.DataFrame({"qid": qid_f, "is_true": is_true, "mkey": qid_f.astype("S14")}), full_row,
        rng.integers(0, lab.FOLDS, n_q), weight_q, np.where(copied_q, (1 - share) * weight_q, weight_q),
        share * weight_q, copied_q, qid_t, is_true[full_row].astype(np.int32), qid_t.astype("S14"), keep_t,
        keep_t[aug_t] & copied_q[qid_t[aug_t]], np.flatnonzero(aug_t))


def test_fit_xgb_scores_every_row_by_its_folds_saved_model_at_every_rung(tmp_path, monkeypatch):
    t = synthetic_lab(tmp_path)
    out = tmp_path / "arm"
    out.mkdir()
    built = []
    real = xgb.QuantileDMatrix

    def spy(data, **kw):  # what each fold's sketch is built from
        built.append({"x": np.array(data), **{k: kw[k] for k in ("label", "qid", "weight", "feature_types")}})
        return real(data, **kw)

    monkeypatch.setattr(xgb, "QuantileDMatrix", spy)
    ladder = [5, 10, 20]
    oof, log = lab.fit_xgb("x-test", t, out, ladder, 0.0, device="cpu")
    assert oof.shape == (len(ladder), t.rows_full.height) and oof.dtype == np.float32
    x_full = np.load(tmp_path / "X_full.npy")
    fold_f = t.fold_q[t.rows_full["qid"].to_numpy()]
    for f in range(lab.FOLDS):
        b = xgb.Booster(model_file=str(out / f"fold{f}.ubj"))
        assert b.num_boosted_rounds() == 20
        assert b.feature_types == ["q", "q", "c", "q", "q", "q", "q"] and b.feature_names == NAMES
        held = np.flatnonzero(fold_f == f)
        d = xgb.DMatrix(x_full[held], feature_names=NAMES, feature_types=b.feature_types, enable_categorical=True)
        for j, k in enumerate(ladder):
            assert np.array_equal(oof[j, held], b.predict(d, iteration_range=(0, k), output_margin=True))
        # the fold's rows, copies, labels and per-query weights, as fit_gbdt builds its LightGBM set
        tr, ag = t.fold_rows(f)
        want_q = np.concatenate([t.qid_t[tr], t.qid_t[t.aug_index[ag]] + rank.NON_NP_QID])
        want_w = np.concatenate([t.weight_orig_q[t.qid_t[tr]], t.weight_copy_q[t.qid_t[t.aug_index[ag]]]])
        got = built[f]
        assert np.array_equal(got["qid"], want_q)
        assert np.array_equal(got["label"], np.concatenate([t.label_t[tr], t.label_t[t.aug_index[ag]]]))
        assert np.array_equal(got["weight"], xgbrank.group_weights(want_q, want_w))
        assert len(ag) and np.array_equal(got["x"], np.concatenate([np.load(tmp_path / "X_train.npy")[tr],
                                                                    np.load(tmp_path / "X_aug.npy")[ag]]),
                                          equal_nan=True)
        assert got["feature_types"][NAMES.index("edit_kind")] == "c"
        assert log["xgb"]["folds"][f]["weight_factor"] == pytest.approx(
            len(got["weight"]) / got["weight"].astype(np.float32).astype(np.float64).sum())
    # the trees split on the categorical feature as a category
    dump = json.loads(xgb.Booster(model_file=str(out / "fold0.ubj")).save_raw("json"))
    split_types = {st for tree in dump["learner"]["gradient_booster"]["model"]["trees"] for st in tree["split_type"]}
    assert 1 in split_types


def test_fit_xgb_reads_the_arms_feature_view(tmp_path):
    t = synthetic_lab(tmp_path, arm=lab.Arm(folds="family", rounds=3, wscale="mean1", pools=lab.E180,
                                            learner="xgb", features="anagate"))
    (tmp_path / "arm").mkdir()
    lab.fit_xgb("x-test", t, tmp_path / "arm", [3], 0.0, device="cpu")
    b = xgb.Booster(model_file=str(tmp_path / "arm/fold0.ubj"))
    assert b.feature_names == lab.feature_view(np.zeros((1, len(NAMES)), np.float32), NAMES, "anagate")[1]


def test_xgb_twins_of_the_e180_arms():
    twins = {k for k in lab.ARMS if k.startswith("x-")}
    assert {"x-inc", "x-m1", "x-m1-s1", "x-unw"} <= twins and not {"x-m1-addprior", "x-m1-addroutes"} & twins
    for k in twins:
        assert lab.ARMS[k] == lab.replace(lab.ARMS["e" + k[1:]], learner="xgb")
    assert lab.gate_of("x-m1@300") == "xgb" and lab.GUARD_REFS["xgb"] == "x-inc@600"
    assert lab.gate_of("x-m1&e-m1@300") == "cpu"  # the cross-learner bag, gated as the CPU recipe it averages
    with pytest.raises(ValueError):
        lab.gate_of("x-m1&g-m1@300")  # XGBoost with LightGBM's CUDA learner: no incumbent gates the mix
    assert lab.predicted_wall(lab.ARMS["x-m1"]) < lab.predicted_wall(lab.ARMS["g-m1"])


# ---------------------------------------------------------------------------------------------------- on the GPU


@pytest.mark.gpu
def test_two_gpu_fits_are_equal_bit_for_bit_and_each_rung_is_the_truncated_model(tmp_path):
    """Two fits of one arm on the card: the same OOF bits and the same saved models; each rung the model truncated
    there, as the DMatrix path predicts it."""
    t = synthetic_lab(tmp_path, n_q=60)
    runs = []
    for r in range(2):
        out = tmp_path / f"run{r}"
        out.mkdir()
        oof, log = lab.fit_xgb("x-test", t, out, [5, 10, 20], 0.0, device="cuda")
        assert log["xgb"]["vram_peak_mib"] > 0  # the driver's count of this process
        runs.append((out, oof))
    (a_out, a), (b_out, b) = runs
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    for f in range(lab.FOLDS):
        assert (a_out / f"fold{f}.ubj").read_bytes() == (b_out / f"fold{f}.ubj").read_bytes()
    x_full = np.load(tmp_path / "X_full.npy")
    fold_f = t.fold_q[t.rows_full["qid"].to_numpy()]
    for f in range(lab.FOLDS):
        bst = xgb.Booster(model_file=str(a_out / f"fold{f}.ubj"))
        bst.set_param({"device": "cuda"})
        held = np.flatnonzero(fold_f == f)
        d = xgb.DMatrix(x_full[held], feature_names=NAMES, feature_types=bst.feature_types, enable_categorical=True)
        for j, k in enumerate([5, 10, 20]):  # (the DMatrix path sums the trees in another order: to rounding)
            np.testing.assert_allclose(a[j, held], bst.predict(d, iteration_range=(0, k), output_margin=True),
                                       rtol=1e-6, atol=1e-6)
