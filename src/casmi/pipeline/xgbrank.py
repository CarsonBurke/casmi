"""XGBoost's hist learner as a twin of the rankers' LightGBM lambdarank (`casmi.rank.PARAMS`), for its GPU learner.

LightGBM's CUDA learner is not deterministic run to run, and its quantized-gradient mode refuses categorical features
(data/tmp/ranker_20261121/diag/makefast/gpu_price.json); XGBoost's GPU hist rounds gradients to fixed point before its
atomics and repeats bit for bit. This module maps a LightGBM lambdarank recipe onto XGBoost so that the two optimise
the same objective with the same leaf values, and says what has no analogue.

The objective is the same function. XGBoost's rank:ndcg with `lambdarank_pair_method="topk"` and
`lambdarank_num_pair_per_sample=k` builds LightGBM's pairs at `lambdarank_truncation_level=k` (each of the top k by
the current score against every row below it, equal labels skipped), with the same exponential gain, discount and
IDCG at k, the same division of |delta NDCG| by (.01 + |score gap|) (`lambdarank_score_normalization`, LightGBM's
`lambdarank_norm`), the same log2(1 + sum)/sum normalisation of a query's gradients (`lambdarank_normalization`),
and the query's weight applied after it (src/objective/lambdarank_obj.{h,cc,cu} at v3.4.1 against LightGBM's
rank_objective.hpp). Two scale factors differ, and both are closed exactly:
  - XGBoost's pair Hessian is twice LightGBM's (sigmoid' x delta x 2);
  - XGBoost multiplies every gradient and Hessian by n_groups / sum of the group weights, so its weights act at mean 1
    whatever their scale; LightGBM uses them as given (the lab's "sum1" weights make lambda_l2 = 1 a strong prior).
With c that weight factor, XGBoost's G and H are (c G, 2 c H), so its leaf -cG / (2cH + lambda') equals half of
LightGBM's -G / (H + lambda) at lambda' = 2 c lambda, and eta' = 2 eta restores the step. Split gains are then c/2
times LightGBM's, so every split ranks the same, and min_child_weight = 2 c min_sum_hessian_in_leaf is LightGBM's
Hessian bound. On a fixture where both learners bin every value apart, their stumps agree to float rounding over 20
rounds, at mean-1 and sum-far-below-1 weights (tests/scripts/test_xgbrank.py).

What has no analogue, or differs:
  - min_data_in_leaf: XGBoost bounds a leaf's Hessian sum only, not its row count. Given the training rows' queries
    and labels, the count bound becomes a Hessian bound instead: min_child_weight = max(2c min_sum_hessian_in_leaf,
    min_data_in_leaf x the mean row Hessian XGBoost computes in round 0, where every score is 0), so a leaf must
    hold about as much curvature as min_data_in_leaf typical rows (`row_hessians`). It is a scale, not a count:
    rows carry unequal Hessians (top-ranked rows and heavy queries more), and the Hessians shrink as the scores
    part, so the bound binds harder in later rounds than LightGBM's count does.
  - LightGBM's split search prunes: a feature none of whose splits gains at a node is marked unsplittable there and
    is never split below it (FeatureHistogram::is_splittable, propagated to the children); XGBoost searches every
    feature at every node. Below the root, the two learners part at the first node where this binds (on the test
    fixture, a split of gain 2.78 LightGBM could not see, taken in place of its 1.79). Large lambda against small
    Hessian sums (sum-1 weights) makes negative gains, and so this pruning, common.
  - Binning: LightGBM bins each feature from a 200k-row sample (min_data_in_bin 3); XGBoost sketches every row.
  - Categorical splits: both partition-split four-category features (LightGBM sorts categories by G/(H + cat_smooth),
    XGBoost by its leaf weight) at max_cat_to_onehot 4, but LightGBM's cat_smooth, cat_l2 and min_data_per_group
    have no XGBoost counterpart. Categories enter as XGBoost categoricals (`feature_types`), codes as LightGBM reads
    them, missing as missing.
  - Row and feature subsampling draw from other generators: the same fractions, other subsets.
  - Constraints: XGBoost has interaction and monotone constraints, but not LightGBM's "advanced" monotone method;
    this module refuses constraints rather than call that a twin.
"""

from __future__ import annotations

import numpy as np

# The LightGBM parameters a recipe may carry and how each maps; anything else is refused, so no parameter is dropped
# silently. Metric and evaluation parameters act on no tree; threads, verbosity and determinism are run settings.
_IGNORED = frozenset({"metric", "eval_at", "verbosity", "num_threads", "deterministic", "force_col_wise",
                      "force_row_wise", "device_type"})
_MAPPED = frozenset({"objective", "lambdarank_truncation_level", "learning_rate", "num_leaves", "max_depth",
                     "min_data_in_leaf", "min_sum_hessian_in_leaf", "feature_fraction", "bagging_fraction",
                     "bagging_freq", "lambda_l2", "lambda_l1", "max_bin", "seed", "min_gain_to_split"})
# LightGBM's defaults for the mapped parameters a recipe may leave out.
LGB_DEFAULTS = {"max_depth": -1, "min_sum_hessian_in_leaf": 1e-3, "feature_fraction": 1.0, "bagging_fraction": 1.0,
                "bagging_freq": 0, "lambda_l2": 0.0, "lambda_l1": 0.0, "max_bin": 255, "seed": 0,
                "min_gain_to_split": 0.0, "min_data_in_leaf": 20, "lambdarank_truncation_level": 30}
# LightGBM's max_cat_to_onehot default; XGBoost one-hot splits below its own value and partition-splits from it, as
# LightGBM does for these features (e-m1:mk's fold 0 holds two-category splits on edit_kind/guided_kind).
MAX_CAT_TO_ONEHOT = 4


def weight_factor(group_weight: np.ndarray) -> float:
    """XGBoost's ranking weight normalisation (`RankingCache::weight_norm_`): n_groups / the sum of the group weights,
    as float32 weights summed in double."""
    w = np.asarray(group_weight, np.float32).astype(np.float64)
    return float(len(w) / w.sum())


def row_hessians(qids: np.ndarray, label: np.ndarray, group_weight: np.ndarray, truncation: int) -> np.ndarray:
    """Each row's Hessian in XGBoost's first rank:ndcg round (topk pairs at `truncation`, exp gain, the log2(1+S)/S
    query normalisation, the weights times `weight_factor`), float64 per row of `qids` (non-decreasing). Every score
    is then 0, so a query ranks its rows in input order (XGBoost's stable sort of tied scores), the score
    normalisation is off (best == worst) and each pair's sigmoid is 1/2: a pair (i, j) whose labels differ adds
    |delta NDCG@k| / 2 to both rows' Hessians and |delta NDCG@k| to the query's S."""
    qids, label = np.asarray(qids), np.asarray(label)
    if (np.diff(qids) < 0).any():
        raise ValueError("rows must be grouped by query in non-decreasing qid order")
    n_rows = len(qids)
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    sizes = np.diff(np.r_[starts, n_rows])
    group = np.repeat(np.arange(len(starts)), sizes)
    pos = np.arange(n_rows) - starts[group]
    gain = np.exp2(label.astype(np.float64)) - 1.0
    discount = 1.0 / np.log2(np.arange(max(sizes.max(initial=0), truncation)) + 2.0)
    # IDCG@k: each query's gains in decreasing order, the first k discounted.
    order = np.lexsort((-gain, group))
    ideal = np.where(pos < truncation, gain[order] * discount[np.minimum(pos, len(discount) - 1)], 0.0)
    idcg = np.bincount(group, ideal, len(starts))
    inv_idcg = np.divide(1.0, idcg, out=np.zeros_like(idcg), where=idcg > 0)
    h = np.zeros(n_rows)
    for i in range(min(truncation, sizes.max(initial=0))):
        below = pos > i  # rows j > i of a query holding a row at rank i
        head = starts[group[below]] + i
        delta = (np.abs(gain[head] - gain[below]) * np.abs(discount[i] - discount[pos[below]])
                 * inv_idcg[group[below]])
        h[below] += delta / 2
        h += np.bincount(head, delta / 2, n_rows)
    s = np.bincount(group, h, len(starts))  # each pair's |delta| reached both its rows as |delta| / 2
    norm = np.divide(np.log2(1.0 + s), s, out=np.ones_like(s), where=s > 0)
    w = np.asarray(group_weight, np.float32).astype(np.float64)
    return h * (norm * w * weight_factor(group_weight))[group]


def params_from_lightgbm(lgb_params: dict, group_weight: np.ndarray, *, qids: np.ndarray | None = None,
                         label: np.ndarray | None = None, device: str = "cuda",
                         threads: int = 1) -> tuple[dict, dict]:
    """XGBoost parameters (for `xgboost.train`) equivalent to the LightGBM lambdarank recipe `lgb_params` on a
    training set whose per-query weights are `group_weight` (see the module docstring), and the notes: the weight
    factor c, the min_child_weight bound and its source, and the LightGBM parameters without an XGBoost analogue.
    With the training rows' `qids` and `label`, min_data_in_leaf becomes a Hessian bound (`row_hessians`);
    without them it is dropped and min_child_weight maps min_sum_hessian_in_leaf alone."""
    unknown = set(lgb_params) - _IGNORED - _MAPPED
    if unknown:
        raise ValueError(f"LightGBM parameters with no XGBoost mapping: {sorted(unknown)}")
    if lgb_params.get("objective") != "lambdarank":
        raise ValueError(f"objective {lgb_params.get('objective')!r}: only LightGBM's lambdarank has a twin")
    p = LGB_DEFAULTS | lgb_params
    if p["bagging_freq"] not in (0, 1):
        raise ValueError(f"bagging_freq {p['bagging_freq']}: XGBoost subsamples every round")
    if p["min_gain_to_split"]:
        raise ValueError("min_gain_to_split: not mapped")
    c = weight_factor(group_weight)
    floor = 2.0 * c * p["min_sum_hessian_in_leaf"]
    notes = {"weight_factor": c}
    if (qids is None) != (label is None):
        raise ValueError("qids and label come together")
    if qids is None:
        min_child_weight = floor
        notes["no_analogue"] = {"min_data_in_leaf": p["min_data_in_leaf"]}
    else:
        mean_h = float(row_hessians(qids, label, group_weight, int(p["lambdarank_truncation_level"])).mean())
        min_child_weight = max(floor, p["min_data_in_leaf"] * mean_h)
        notes["min_child_weight"] = {"value": min_child_weight, "from_min_sum_hessian": floor,
                                     "round0_mean_row_hessian": mean_h, "min_data_in_leaf": p["min_data_in_leaf"]}
    subsample = p["bagging_fraction"] if p["bagging_freq"] == 1 else 1.0
    out = {
        "device": device, "tree_method": "hist", "objective": "rank:ndcg",
        "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": int(p["lambdarank_truncation_level"]),
        "ndcg_exp_gain": True, "lambdarank_normalization": True, "lambdarank_score_normalization": True,
        "lambdarank_unbiased": False,
        "eta": 2.0 * p["learning_rate"], "grow_policy": "lossguide", "max_leaves": int(p["num_leaves"]),
        "max_depth": max(0, int(p["max_depth"])),
        "lambda": 2.0 * c * p["lambda_l2"], "alpha": c * p["lambda_l1"],
        "min_child_weight": min_child_weight, "gamma": 0.0,
        "subsample": subsample, "colsample_bytree": p["feature_fraction"],
        "max_bin": int(p["max_bin"]), "max_cat_to_onehot": MAX_CAT_TO_ONEHOT,
        "seed": int(p["seed"]), "nthread": threads, "verbosity": 0, "base_score": 0.0,
    }
    return out, notes


def group_weights(qids: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per query group of `qids` (non-decreasing), its weight: `weight` is per row and must be constant within a
    group, since XGBoost ranking weights are per group (LightGBM's per-row weights are then the same objective)."""
    qids = np.asarray(qids)
    if (np.diff(qids) < 0).any():
        raise ValueError("rows must be grouped by query in non-decreasing qid order")
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    w = np.asarray(weight)[starts]
    if not np.array_equal(np.repeat(w, np.diff(np.r_[starts, len(qids)])), np.asarray(weight)):
        raise ValueError("a query's rows carry different weights")
    return w


def feature_types(names: list[str], categorical: tuple[str, ...]) -> list[str]:
    """XGBoost's `feature_types`: "c" for the categorical features (LightGBM's `categorical_feature`), else "q"."""
    return ["c" if n in categorical else "q" for n in names]


def predict_ladder(booster, x, ladder: list[int]) -> np.ndarray:
    """The booster's margins (lambdarank's scores) of `x` (a NumPy or CUDA array on the booster's device) at each
    round count of `ladder`, (len(ladder), len(x)) float32: each rung its own prediction of the first k rounds, so a
    rung is the model truncated there (on the CPU bit for bit against `Booster.predict`; on the GPU in-place
    prediction can differ from DMatrix prediction in the last float32 bits)."""
    if list(ladder) != sorted(set(ladder)) or not ladder or ladder[0] < 1:
        raise ValueError("ladder: increasing positive round counts")
    out = np.empty((len(ladder), x.shape[0]), np.float32)
    for j, k in enumerate(ladder):
        p = booster.inplace_predict(x, iteration_range=(0, k), predict_type="margin")
        out[j] = p.get() if hasattr(p, "get") else p  # a CuPy array on the GPU
    return out
