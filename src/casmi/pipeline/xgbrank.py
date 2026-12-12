from __future__ import annotations

import numpy as np

_IGNORED = frozenset({"metric", "eval_at", "verbosity", "num_threads", "deterministic", "force_col_wise",
                      "force_row_wise", "device_type"})
_MAPPED = frozenset({"objective", "lambdarank_truncation_level", "learning_rate", "num_leaves", "max_depth",
                     "min_data_in_leaf", "min_sum_hessian_in_leaf", "feature_fraction", "bagging_fraction",
                     "bagging_freq", "lambda_l2", "lambda_l1", "max_bin", "seed", "min_gain_to_split"})
LGB_DEFAULTS = {"max_depth": -1, "min_sum_hessian_in_leaf": 1e-3, "feature_fraction": 1.0, "bagging_fraction": 1.0,
                "bagging_freq": 0, "lambda_l2": 0.0, "lambda_l1": 0.0, "max_bin": 255, "seed": 0,
                "min_gain_to_split": 0.0, "min_data_in_leaf": 20, "lambdarank_truncation_level": 30}
MAX_CAT_TO_ONEHOT = 4


def weight_factor(group_weight: np.ndarray) -> float:
    w = np.asarray(group_weight, np.float32).astype(np.float64)
    return float(len(w) / w.sum())


def row_hessians(qids: np.ndarray, label: np.ndarray, group_weight: np.ndarray, truncation: int) -> np.ndarray:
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
    order = np.lexsort((-gain, group))
    ideal = np.where(pos < truncation, gain[order] * discount[np.minimum(pos, len(discount) - 1)], 0.0)
    idcg = np.bincount(group, ideal, len(starts))
    inv_idcg = np.divide(1.0, idcg, out=np.zeros_like(idcg), where=idcg > 0)
    h = np.zeros(n_rows)
    for i in range(min(truncation, sizes.max(initial=0))):
        below = pos > i
        head = starts[group[below]] + i
        delta = (np.abs(gain[head] - gain[below]) * np.abs(discount[i] - discount[pos[below]])
                 * inv_idcg[group[below]])
        h[below] += delta / 2
        h += np.bincount(head, delta / 2, n_rows)
    s = np.bincount(group, h, len(starts))
    norm = np.divide(np.log2(1.0 + s), s, out=np.ones_like(s), where=s > 0)
    w = np.asarray(group_weight, np.float32).astype(np.float64)
    return h * (norm * w * weight_factor(group_weight))[group]


def params_from_lightgbm(lgb_params: dict, group_weight: np.ndarray, *, qids: np.ndarray | None = None,
                         label: np.ndarray | None = None, device: str = "cuda",
                         threads: int = 1) -> tuple[dict, dict]:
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
    qids = np.asarray(qids)
    if (np.diff(qids) < 0).any():
        raise ValueError("rows must be grouped by query in non-decreasing qid order")
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    w = np.asarray(weight)[starts]
    if not np.array_equal(np.repeat(w, np.diff(np.r_[starts, len(qids)])), np.asarray(weight)):
        raise ValueError("a query's rows carry different weights")
    return w


def feature_types(names: list[str], categorical: tuple[str, ...]) -> list[str]:
    return ["c" if n in categorical else "q" for n in names]


def predict_ladder(booster, x, ladder: list[int]) -> np.ndarray:
    if list(ladder) != sorted(set(ladder)) or not ladder or ladder[0] < 1:
        raise ValueError("ladder: increasing positive round counts")
    out = np.empty((len(ladder), x.shape[0]), np.float32)
    for j, k in enumerate(ladder):
        p = booster.inplace_predict(x, iteration_range=(0, k), predict_type="margin")
        out[j] = p.get() if hasattr(p, "get") else p
    return out
