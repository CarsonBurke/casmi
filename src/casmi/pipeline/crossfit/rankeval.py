from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from casmi.core.chem import metric_key
from casmi.core.metric import MAX_RANK, expected_rr, key_counts, key_representatives, place
from casmi.pipeline.crossfit import OUT, catalogue, component, pack, roster

SEED = 20261212
PROBE_GROUPS = ("np_annotated", "np_unannotated", "other_public", "other_e180", "absent")
PRESENT_PROBE_GROUPS = ("np_annotated", "np_unannotated", "other_public", "other_e180")
ALL_GROUPS = (*PROBE_GROUPS, "synth")
PUBLIC_PROBES = ("prior", "np_first", "np_last")
TIMSTOF_PRIMARY_GROUPS = ("np_annotated", "np_unannotated", "other_e180", "absent")
DEFAULT_PUBLIC = {"prior": 0.121, "np_first": 0.173, "np_last": 0.010}
_PROBE_CORR = np.array(
    [[1.0, 0.70, -0.30], [0.70, 1.0, -0.30], [-0.30, -0.30, 1.0]],
    dtype=np.float64,
)
_ACQ_SLICE_COLS = ("ce_regime", "polarity_regime", "adduct_regime", "n_scans_bin", "heavy")


@dataclass(frozen=True)
class GateConfig:
    public_size: int = 133
    draws: int = 4096
    seed: int = SEED
    alpha: float = 0.5
    min_timstof_np_neff: float = 15.0
    min_stratum_point_floor: float = -0.005
    swap_perm_rr_cap: float = 0.100
    swap_perm_rr_abs_max: float = 0.120
    swap_perm_rr_slack: float = 0.005
    swap_rho_cap: float = 0.15
    swap_rho_slack: float = 0.02
    zp_ci_floor: float = 0.0
    min_joint_p_better: float = 0.975
    candidates: int = 200_000


def clean_scan_slices(table: pl.DataFrame, packed: dict) -> pl.DataFrame:
    n = table.height
    if n == 0:
        return pl.DataFrame(
            schema={
                "n_clean_scans": pl.Int32,
                "n_scans_bin": pl.String,
                "ce_regime": pl.String,
                "polarity_regime": pl.String,
                "adduct_regime": pl.String,
            }
        )
    row_of = np.asarray(packed["row_of"]) if "row_of" in packed else None
    has_ce = np.asarray(packed["has_ce"], dtype=bool)
    positive = np.asarray(packed["positive"], dtype=bool)
    adduct = np.asarray(packed["adduct"], dtype=np.int64)
    shared = np.asarray(packed["shared"], dtype=bool) if "shared" in packed else np.zeros(len(has_ce), dtype=bool)
    adduct_names = list(packed["manifest"]["adducts"])
    h_pos_id = adduct_names.index("[M+H]+") if "[M+H]+" in adduct_names else -1
    h_neg_id = adduct_names.index("[M-H]-") if "[M-H]-" in adduct_names else -1

    exp = (
        pl.DataFrame({"_i": np.arange(n, dtype=np.int64), "_s": table["scans"]})
        .explode("_s", empty_as_null=False, keep_nulls=False)
        .drop_nulls("_s")
    )
    if exp.height:
        bag_idx = exp["_i"].to_numpy()
        flat_scans = exp["_s"].to_numpy().astype(np.int64)
        if row_of is not None:
            valid = (flat_scans >= 0) & (flat_scans < len(row_of))
            bag_idx, flat_scans = bag_idx[valid], flat_scans[valid]
            rows = row_of[flat_scans].astype(np.int64)
        else:
            rows = flat_scans
        keep = (rows >= 0) & (rows < len(has_ce))
        bag_idx, rows = bag_idx[keep], rows[keep]
        clean = ~shared[rows]
        bag_idx, rows = bag_idx[clean], rows[clean]
    else:
        bag_idx = np.zeros(0, dtype=np.int64)
        rows = np.zeros(0, dtype=np.int64)

    n_clean = np.bincount(bag_idx, minlength=n).astype(np.int32)
    ce_cnt = np.bincount(bag_idx, weights=has_ce[rows].astype(np.int64), minlength=n).astype(np.int32)
    pos_cnt = np.bincount(bag_idx, weights=positive[rows].astype(np.int64), minlength=n).astype(np.int32)
    add_vals = adduct[rows]
    h_pos_mask = (add_vals == h_pos_id) if h_pos_id >= 0 else np.zeros(len(rows), dtype=bool)
    h_neg_mask = (add_vals == h_neg_id) if h_neg_id >= 0 else np.zeros(len(rows), dtype=bool)
    h_pos_cnt = np.bincount(bag_idx, weights=h_pos_mask.astype(np.int64), minlength=n).astype(np.int32)
    h_neg_cnt = np.bincount(bag_idx, weights=h_neg_mask.astype(np.int64), minlength=n).astype(np.int32)

    add_min = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    add_max = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    if len(bag_idx):
        np.minimum.at(add_min, bag_idx, add_vals)
        np.maximum.at(add_max, bag_idx, add_vals)
    single_adduct = (n_clean > 0) & (add_min == add_max)

    n_scans_bin = np.where(
        n_clean == 0,
        "0",
        np.where(n_clean == 1, "1", np.where(n_clean <= 3, "2-3", "4+")),
    )
    ce_regime = np.where(
        n_clean == 0,
        "empty",
        np.where(ce_cnt == n_clean, "all_ce", np.where(ce_cnt == 0, "no_ce", "partial_ce")),
    )
    polarity_regime = np.where(
        n_clean == 0,
        "empty",
        np.where(pos_cnt == n_clean, "pos_only", np.where(pos_cnt == 0, "neg_only", "mixed")),
    )
    adduct_regime = np.where(
        n_clean == 0,
        "empty",
        np.where(
            h_pos_cnt == n_clean,
            "H_pos_only",
            np.where(
                h_neg_cnt == n_clean,
                "H_neg_only",
                np.where(single_adduct, "other_single", "mixed"),
            ),
        ),
    )
    return pl.DataFrame(
        {
            "n_clean_scans": n_clean,
            "n_scans_bin": n_scans_bin.astype(str),
            "ce_regime": ce_regime.astype(str),
            "polarity_regime": polarity_regime.astype(str),
            "adduct_regime": adduct_regime.astype(str),
        }
    )


def annotate_roster(
    table: pl.DataFrame | None = None,
    cat: catalogue.Catalogue | None = None,
    packed: dict | None = None,
    *,
    load_pack: bool = False,
) -> pl.DataFrame:
    t = roster.load() if table is None else table
    if "store_dropped" in t.columns:
        t = t.filter(~pl.col("store_dropped"))
    if "annotated" not in t.columns:
        cat_obj = catalogue.Catalogue() if cat is None else cat
        truth_row = t["truth_row"].to_numpy()
        lit_col = cat_obj.manifest["prior"].index("log1p_pc_literature")
        annotated = np.zeros(t.height, dtype=bool)
        have = np.flatnonzero(truth_row >= 0)
        if len(have):
            order = np.argsort(truth_row[have])
            annotated[have[order]] = np.asarray(cat_obj.prior[truth_row[have][order]])[:, lit_col] > 0
        t = t.with_columns(annotated=pl.Series(annotated))
    else:
        t = t.with_columns(annotated=pl.col("annotated").cast(pl.Boolean).fill_null(False))

    if "libs" in t.columns:
        is_e180 = pl.col("libs").list.contains("enveda-180").fill_null(False)
        is_npx = pl.col("libs").list.contains("enveda-np-examples").fill_null(False)
    else:
        is_e180 = pl.col("is_e180").cast(pl.Boolean).fill_null(False) if "is_e180" in t.columns else pl.lit(False)
        is_npx = pl.col("is_npx").cast(pl.Boolean).fill_null(False) if "is_npx" in t.columns else pl.lit(False)

    absent_expr = pl.col("absent").cast(pl.Boolean).fill_null(False) if "absent" in t.columns else pl.lit(False)
    synth_expr = pl.col("synth").cast(pl.Boolean).fill_null(False) if "synth" in t.columns else pl.lit(False)
    np_expr = pl.col("np").cast(pl.Boolean).fill_null(False) if "np" in t.columns else pl.lit(False)

    t = t.with_columns(is_e180=is_e180, is_npx=is_npx)
    probe_expr = (
        pl.when(absent_expr)
        .then(pl.lit("absent"))
        .when(synth_expr)
        .then(pl.lit("synth"))
        .when(np_expr & pl.col("annotated"))
        .then(pl.lit("np_annotated"))
        .when(np_expr & ~pl.col("annotated"))
        .then(pl.lit("np_unannotated"))
        .when(pl.col("is_e180"))
        .then(pl.lit("other_e180"))
        .otherwise(pl.lit("other_public"))
    )
    t = t.with_columns(probe_group=probe_expr)
    if "domain" in t.columns:
        t = t.with_columns(domain_group=pl.format("{}|{}", "probe_group", "domain"))
    else:
        t = t.with_columns(domain_group=pl.format("{}|unknown", "probe_group"))

    if "n_heavy" in t.columns:
        if t.height > 0:
            q75 = t["n_heavy"].drop_nulls().quantile(0.75)
            heavy_expr = (pl.col("n_heavy") >= q75).fill_null(False) if q75 is not None else pl.lit(False)
        else:
            heavy_expr = pl.lit(False, dtype=pl.Boolean)
        t = t.with_columns(heavy=heavy_expr)

    if packed is None and load_pack and "scans" in t.columns:
        packed = pack.load()
    if packed is not None and "scans" in t.columns:
        t = t.with_columns(clean_scan_slices(t, packed))
    return t


def _make_pd_cov(mat: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, floor)
    return (vecs * vals) @ vecs.T


def _group_strata_keys(strata: Mapping[str, Mapping[str, float]], group: str) -> list[str]:
    if group in strata:
        return [group]
    if group == "np_annotated":
        return sorted(c for c in strata if c.startswith("np|annotated"))
    if group == "np_unannotated":
        return sorted(c for c in strata if c.startswith("np|unannotated"))
    if group == "other_public":
        return ["other|public"] if "other|public" in strata else []
    if group == "other_e180":
        return ["other|e180"] if "other|e180" in strata else []
    return []


def lb_posterior_draws(
    probe_stats: dict | None = None,
    public: Mapping[str, float] | None = None,
    *,
    public_size: int = 133,
    alpha: float = 0.5,
    draws: int = 4096,
    candidates: int = 200_000,
    seed: int = SEED,
    fixed_absent: float | None = None,
    mode: str = "molecule_weighted",
    raw_probes: Mapping[str, np.ndarray] | None = None,
) -> dict:
    if public_size <= 0:
        raise ValueError(f"public_size must be positive, got {public_size}")
    if draws <= 0:
        raise ValueError(f"draws must be positive, got {draws}")
    if candidates <= 0:
        raise ValueError(f"candidates must be positive, got {candidates}")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if probe_stats is None and raw_probes is None:
        probe_stats = json.loads((OUT / "static_probes.json").read_text())
    if raw_probes is not None and probe_stats is None:
        missing_groups = [
            g
            for g in PRESENT_PROBE_GROUPS
            if g not in raw_probes or np.asarray(raw_probes[g]).ndim != 2 or np.asarray(raw_probes[g]).shape[0] == 0
        ]
        if missing_groups:
            raise ValueError(f"raw_probes missing non-absent groups: {missing_groups}")
    if public is None:
        public = probe_stats["public"] if (probe_stats is not None and "public" in probe_stats) else DEFAULT_PUBLIC
    y = np.array([float(public[p]) for p in PUBLIC_PROBES], dtype=np.float64)
    n_groups = len(PROBE_GROUPS)
    n_probes = len(PUBLIC_PROBES)
    mu_g = np.zeros((n_groups, n_probes), dtype=np.float64)
    cov_g = np.zeros((n_groups, n_probes, n_probes), dtype=np.float64)
    strata = probe_stats.get("strata", {}) if probe_stats is not None else {}

    for i, g in enumerate(PROBE_GROUPS):
        if raw_probes is not None and g in raw_probes:
            arr = np.asarray(raw_probes[g], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0:
                assert arr.shape[1] == n_probes
                mu_g[i] = arr.mean(axis=0)
                if arr.shape[0] > 1:
                    c = np.cov(arr, rowvar=False, ddof=0)
                    cov_g[i] = 0.5 * (c + c.T)
            continue
        subs = _group_strata_keys(strata, g)
        if not subs:
            continue
        if mode == "molecule_weighted":
            ws = np.array([float(strata[c].get("molecules", strata[c].get("scored", 1.0))) for c in subs], dtype=np.float64)
        elif mode in ("equal", "unweighted"):
            ws = np.ones(len(subs), dtype=np.float64)
        else:
            raise ValueError(f"unsupported mode {mode!r}")
        ws = ws / ws.sum()
        sub_mean = np.array([[float(strata[c][p]) for p in PUBLIC_PROBES] for c in subs], dtype=np.float64)
        sub_sq = np.array([[float(strata[c][f"{p}_sq"]) for p in PUBLIC_PROBES] for c in subs], dtype=np.float64)
        mean_i = ws @ sub_mean
        sq_i = ws @ sub_sq
        var_i = np.maximum(sq_i - mean_i**2, 1e-6)
        sd_i = np.sqrt(var_i)
        mu_g[i] = mean_i
        cov_g[i] = _make_pd_cov(np.outer(sd_i, sd_i) * _PROBE_CORR, floor=1e-6)

    rng = np.random.default_rng(seed)
    if fixed_absent is None:
        w = rng.dirichlet(np.full(n_groups, alpha, dtype=np.float64), size=candidates)
    else:
        fa = float(fixed_absent)
        assert 0.0 <= fa <= 1.0
        w = np.zeros((candidates, n_groups), dtype=np.float64)
        if fa < 1.0:
            w[:, :-1] = rng.dirichlet(np.full(n_groups - 1, alpha, dtype=np.float64), size=candidates) * (1.0 - fa)
        w[:, -1] = fa

    m2_g = cov_g + mu_g[:, :, None] * mu_g[:, None, :]
    mu = w @ mu_g
    e_xx = np.einsum("cg,gij->cij", w, m2_g)
    sigma = (e_xx - mu[:, :, None] * mu[:, None, :]) / float(public_size) + 1e-6 * np.eye(n_probes)[None, :, :]
    chol = np.linalg.cholesky(sigma)
    logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    diff = (y[None, :] - mu)[:, :, None]
    sol = np.linalg.solve(chol, diff)[..., 0]
    quad = np.sum(sol * sol, axis=-1)
    logw = -0.5 * (quad + logdet)

    p = np.exp(logw - np.max(logw))
    p /= p.sum()
    ess = float(1.0 / np.sum(p * p))

    quantiles: dict[str, list[float]] = {}
    for i, g in enumerate(PROBE_GROUPS):
        order = np.argsort(w[:, i])
        cdf_g = np.cumsum(p[order])
        cdf_g[-1] = 1.0
        idx_q = np.clip(np.searchsorted(cdf_g, [0.05, 0.50, 0.95]), 0, candidates - 1)
        quantiles[g] = [float(w[order[j], i]) for j in idx_q.tolist()]

    positions = (rng.random() + np.arange(draws, dtype=np.float64)) / float(draws)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    sample_idx = np.clip(np.searchsorted(cdf, positions), 0, candidates - 1)
    rng.shuffle(sample_idx)
    resampled_w = w[sample_idx]

    best = int(np.argmax(logw))
    return {
        "groups": list(PROBE_GROUPS),
        "weights": resampled_w,
        "ess": ess,
        "quantiles": quantiles,
        "best_weights": dict(zip(PROBE_GROUPS, w[best].tolist(), strict=True)),
        "best_predicted": dict(zip(PUBLIC_PROBES, mu[best].tolist(), strict=True)),
        "public_size": int(public_size),
        "alpha": float(alpha),
        "fixed_absent": None if fixed_absent is None else float(fixed_absent),
        "mode": mode,
    }


def n_eff_clusters(clusters: np.ndarray) -> float:
    c = np.asarray(clusters)
    if len(c) == 0:
        return 0.0
    _, counts = np.unique(c, return_counts=True)
    s = float(counts.sum())
    return float((s * s) / np.sum(counts.astype(np.float64) ** 2))


def bayesian_cluster_draws(
    clusters: np.ndarray,
    cells: np.ndarray,
    values_map: Mapping[str, np.ndarray],
    *,
    draws: int = 4096,
    seed: int = SEED,
    cluster_equal: bool = False,
) -> dict:
    names = list(values_map)
    clusters_arr = np.asarray(clusters)
    cells_arr = np.asarray(cells)
    n_rows = len(clusters_arr)
    values = (
        np.column_stack([np.asarray(values_map[k], dtype=np.float64) for k in names])
        if names
        else np.zeros((n_rows, 0), dtype=np.float64)
    )
    assert len(values) == n_rows == len(cells_arr)
    if n_rows == 0:
        return {"arms": names, "draws": int(draws), "cluster_equal": bool(cluster_equal), "clusters": 0, "cells": {}}
    assert np.isfinite(values).all()

    _, group = np.unique(clusters_arr, return_inverse=True)
    n_clusters = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones((1, n_clusters), dtype=np.float64), rng.exponential(1.0, size=(draws, n_clusters))])

    out_cells: dict[str, dict] = {}
    for c in sorted(set(cells_arr.tolist())):
        mask = cells_arr == c
        g_cell = group[mask]
        v_cell = values[mask]
        n_bags = int(mask.sum())
        uniq_c, inv_c, counts_c = np.unique(g_cell, return_inverse=True, return_counts=True)
        n_clu_c = int(len(uniq_c))
        neff_c = float(n_clu_c) if cluster_equal else float((n_bags * n_bags) / np.sum(counts_c.astype(np.float64) ** 2))
        num = np.zeros((n_clu_c, len(names)), dtype=np.float64)
        np.add.at(num, inv_c, v_cell)
        w_c = weights[:, uniq_c]
        if cluster_equal:
            num = num / counts_c[:, None].astype(np.float64)
            means = (w_c @ num) / w_c.sum(axis=1, keepdims=True)
        else:
            means = (w_c @ num) / (w_c @ counts_c.astype(np.float64))[:, None]
        out_cells[c] = {
            "draws": means,
            "bags": n_bags,
            "clusters": n_clu_c,
            "n_eff_clusters": neff_c,
        }
    return {
        "arms": names,
        "draws": int(draws),
        "cluster_equal": bool(cluster_equal),
        "clusters": n_clusters,
        "cells": out_cells,
    }


def _summarize_1d(arr: np.ndarray) -> list[float]:
    lo, hi = np.quantile(arr[1:], [0.025, 0.975])
    return [float(arr[0]), float(lo), float(hi)]


def evaluate_cells(
    clusters: np.ndarray,
    cells: np.ndarray,
    values_map: Mapping[str, np.ndarray],
    *,
    contrasts: tuple[tuple[str, str], ...] = (),
    draws: int = 4096,
    seed: int = SEED,
    cluster_equal: bool = False,
) -> dict:
    raw = bayesian_cluster_draws(clusters, cells, values_map, draws=draws, seed=seed, cluster_equal=cluster_equal)
    names = raw["arms"]
    out = {
        "arms": names,
        "draws": raw["draws"],
        "cluster_equal": raw["cluster_equal"],
        "clusters": raw["clusters"],
        "cells": {},
        "contrasts": {},
    }
    for c, info in raw["cells"].items():
        d = info["draws"]
        out["cells"][c] = {
            "bags": info["bags"],
            "clusters": info["clusters"],
            "n_eff_clusters": info["n_eff_clusters"],
            "values": {k: _summarize_1d(d[:, i]) for i, k in enumerate(names)},
        }
    for a, b in contrasts:
        i, j = names.index(a), names.index(b)
        rec = {}
        for c, info in raw["cells"].items():
            diff = info["draws"][:, i] - info["draws"][:, j]
            lo, hi = np.quantile(diff[1:], [0.025, 0.975])
            rec[c] = {
                "bags": info["bags"],
                "clusters": info["clusters"],
                "n_eff_clusters": info["n_eff_clusters"],
                "delta": [float(diff[0]), float(lo), float(hi)],
                "p_better": float(np.mean(diff[1:] > 0.0)),
            }
        out["contrasts"][f"{a} - {b}"] = rec
    return out


def posterior_integrated_contrast(
    alt_draws_by_group: Mapping[str, np.ndarray],
    lgb_draws_by_group: Mapping[str, np.ndarray],
    posterior_weights: Mapping | np.ndarray,
    *,
    declared_zero: tuple[str, ...] = ("absent",),
) -> dict:
    if not alt_draws_by_group:
        raise ValueError("alt_draws_by_group must be non-empty")
    if set(alt_draws_by_group) != set(lgb_draws_by_group):
        raise ValueError("alt_draws_by_group and lgb_draws_by_group must have identical group keys")
    if isinstance(posterior_weights, Mapping):
        groups = list(posterior_weights["groups"])
        w = np.asarray(posterior_weights["weights"], dtype=np.float64)
    else:
        groups = list(PROBE_GROUPS)
        w = np.asarray(posterior_weights, dtype=np.float64)
    assert w.ndim == 2 and w.shape[1] == len(groups) and w.shape[0] > 0

    first_arr = next(iter(alt_draws_by_group.values()))
    n_rows = len(first_arr)
    n_b = n_rows - 1
    assert n_b > 0

    declared_set = set(declared_zero)
    alt_mat = np.zeros((n_rows, len(groups)), dtype=np.float64)
    lgb_mat = np.zeros((n_rows, len(groups)), dtype=np.float64)
    for idx, g in enumerate(groups):
        if g in alt_draws_by_group and g in lgb_draws_by_group:
            alt_mat[:, idx] = np.asarray(alt_draws_by_group[g], dtype=np.float64)
            lgb_mat[:, idx] = np.asarray(lgb_draws_by_group[g], dtype=np.float64)
        elif g in declared_set:
            alt_mat[:, idx] = 0.0
            lgb_mat[:, idx] = 0.0
        else:
            raise KeyError(f"missing group {g!r} in draws")

    delta_mat = alt_mat - lgb_mat
    w_mean_raw = w.mean(axis=0)
    w_mean_sum = float(w_mean_raw.sum())
    w_mean = w_mean_raw / w_mean_sum if w_mean_sum > 0.0 else np.full(len(groups), 1.0 / len(groups), dtype=np.float64)
    w_med_raw = np.median(w, axis=0)
    w_med_sum = float(w_med_raw.sum())
    w_med = w_med_raw / w_med_sum if w_med_sum > 0.0 else w_mean

    d_med = delta_mat @ w_med
    alt_med = alt_mat @ w_med
    lgb_med = lgb_mat @ w_med
    med_lo, med_hi = np.quantile(d_med[1:], [0.025, 0.975])

    m = min(n_b, w.shape[0])
    d_joint = np.sum(delta_mat[1 : m + 1] * w[:m], axis=1)
    q025, q05, q50, q95, q975 = np.quantile(d_joint, [0.025, 0.05, 0.50, 0.95, 0.975])

    mix_only = w @ delta_mat[0]
    mix_q05, mix_q50, mix_q95 = np.quantile(mix_only, [0.05, 0.50, 0.95])

    return {
        "groups": groups,
        "mean_weights": dict(zip(groups, w_mean.tolist(), strict=True)),
        "median_weights": dict(zip(groups, w_med.tolist(), strict=True)),
        "delta_median_mix": {
            "point": float(d_med[0]),
            "ci": [float(med_lo), float(med_hi)],
            "p_better": float(np.mean(d_med[1:] > 0.0)),
            "alt": _summarize_1d(alt_med),
            "lgb": _summarize_1d(lgb_med),
        },
        "delta_joint": {
            "point": float(delta_mat[0] @ w_mean),
            "ci": [float(q025), float(q975)],
            "q05": float(q05),
            "q50": float(q50),
            "q95": float(q95),
            "p_better": float(np.mean(d_joint > 0.0)),
            "alt_point": float(alt_mat[0] @ w_mean),
            "lgb_point": float(lgb_mat[0] @ w_mean),
        },
        "worst_q05_mix_delta": float(mix_q05),
        "mix_only_quantiles": [float(mix_q05), float(mix_q50), float(mix_q95)],
    }


def calibrate_temperature(
    scores_by_bag: Sequence[np.ndarray],
    truth_idx_by_bag: Sequence[int],
    *,
    lo: float = 1e-3,
    hi: float = 1e3,
) -> float:
    valid = [
        (np.asarray(s, dtype=np.float64), int(t))
        for s, t in zip(scores_by_bag, truth_idx_by_bag, strict=True)
        if len(s) > 0 and 0 <= int(t) < len(s)
    ]
    if not valid:
        return 1.0
    lens = np.array([len(s) for s, _ in valid], dtype=np.int64)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    bag_of = np.repeat(np.arange(len(valid), dtype=np.int64), lens)
    flat = np.concatenate([s for s, _ in valid])
    if not np.isfinite(flat).all():
        raise ValueError("non-finite score in valid bag for temperature calibration")
    truth_flat = starts + np.array([t for _, t in valid], dtype=np.int64)

    def loss(log_t: float) -> float:
        z = flat * np.exp(-log_t)
        mx = np.maximum.reduceat(z, starts)
        lse = mx + np.log(np.add.reduceat(np.exp(z - mx[bag_of]), starts))
        return float(np.mean(lse - z[truth_flat]))

    res = minimize_scalar(loss, bounds=(float(np.log(lo)), float(np.log(hi))), method="bounded")
    return float(np.exp(res.x))


def _dedup_chunk_arrays(
    bag_i: np.ndarray,
    keys: Sequence[str | None],
    scores: np.ndarray,
    is_true: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(bag_i)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, bag_i[1:] != bag_i[:-1]])
    k_arr = np.asarray(keys, dtype=object)
    truth_keys = {(int(b), k) for b, k, t in zip(bag_i.tolist(), k_arr.tolist(), is_true.tolist(), strict=True) if t and k is not None}
    prop_true = is_true | np.array(
        [k is not None and (int(b), k) in truth_keys for b, k in zip(bag_i.tolist(), k_arr.tolist(), strict=True)],
        dtype=bool,
    )
    keep = key_representatives(starts, keys, scores)
    return keep, prop_true, starts


def reduce_candidates(
    df: pl.DataFrame,
    *,
    temperature: float = 1.0,
    key_col: str = "metric_key",
    formula_col: str = "formula",
    score_col: str = "score",
    truth_col: str = "is_true",
    generated_col: str | None = None,
    c1_col: str | None = None,
    null_logit_col: str | None = None,
) -> pl.DataFrame:
    assert temperature > 0.0
    for opt_name, opt_col in (("generated_col", generated_col), ("c1_col", c1_col), ("null_logit_col", null_logit_col)):
        if opt_col is not None and opt_col not in df.columns:
            raise ValueError(f"{opt_name}={opt_col!r} missing from dataframe columns")
    base_schema: dict[str, pl.DataType] = {
        "bag": pl.Int64,
        "listed": pl.Boolean,
        "size": pl.Int64,
        "better": pl.Int64,
        "tied": pl.Int64,
        "rr": pl.Float64,
        "top1": pl.Float64,
        "recall_at_25": pl.Float64,
        "wf_rr": pl.Float64,
        "wf_top1": pl.Float64,
        "wf_n_isomers": pl.Int64,
        "wf_nontrivial": pl.Boolean,
        "xf_rr": pl.Float64,
        "xf_top1": pl.Float64,
        "n_formulas": pl.Int64,
        "nll_raw": pl.Float64,
        "nll_cal": pl.Float64,
        "null_score": pl.Float64,
    }
    if generated_col is not None:
        base_schema["c3_theft_r1"] = pl.Boolean
        base_schema["c3_theft_above_truth"] = pl.Boolean
        base_schema["c3_present_rr_delta"] = pl.Float64
    if c1_col is not None:
        base_schema["c1_hit"] = pl.Boolean
    if df.height == 0:
        return pl.DataFrame(schema=base_schema)

    ordered = df.sort("bag", maintain_order=True)
    raw_bags = ordered["bag"].to_numpy().astype(np.int64)
    bag_ids, raw_bag_i = np.unique(raw_bags, return_inverse=True)
    n_bags = len(bag_ids)
    raw_keys = ordered[key_col].to_list()
    raw_scores = ordered[score_col].cast(pl.Float64).to_numpy()
    raw_true = ordered[truth_col].cast(pl.Boolean).fill_null(False).to_numpy()
    assert not np.isnan(raw_scores).any()

    keep, prop_true, _ = _dedup_chunk_arrays(raw_bag_i, raw_keys, raw_scores, raw_true)
    d_bag_i = raw_bag_i[keep]
    d_scores = raw_scores[keep]
    d_true = prop_true[keep]
    d_starts = np.flatnonzero(np.r_[True, d_bag_i[1:] != d_bag_i[:-1]])

    st, better, tied, listed = key_counts(d_starts, d_true, d_scores)
    size = np.diff(np.r_[d_starts, len(d_scores)]).astype(np.int64)
    rr = np.where(listed, expected_rr(better, tied), 0.0)
    top1 = (listed & (better == 0) & (tied == 0)).astype(np.float64)
    recall_at_25 = (listed & (better + tied < MAX_RANK)).astype(np.float64)

    wf_rr = np.full(n_bags, np.nan, dtype=np.float64)
    wf_top1 = np.full(n_bags, np.nan, dtype=np.float64)
    wf_n_isomers = np.zeros(n_bags, dtype=np.int64)
    wf_nontrivial = np.zeros(n_bags, dtype=bool)
    xf_rr = np.full(n_bags, np.nan, dtype=np.float64)
    xf_top1 = np.full(n_bags, np.nan, dtype=np.float64)
    n_formulas = np.zeros(n_bags, dtype=np.int64)

    if formula_col in ordered.columns:
        d_formula = ordered[formula_col].filter(pl.Series(keep)).to_list()
        truth_formula: list[str | None] = [None] * n_bags
        for bi, f_val, is_t in zip(d_bag_i.tolist(), d_formula, d_true.tolist(), strict=True):
            if is_t and f_val is not None:
                truth_formula[bi] = f_val
        same_f = np.array(
            [f_val is not None and truth_formula[bi] == f_val for bi, f_val in zip(d_bag_i.tolist(), d_formula, strict=True)],
            dtype=bool,
        )
        wf_n_isomers = np.bincount(d_bag_i, weights=same_f.astype(np.int64), minlength=n_bags).astype(np.int64)
        above_d, level_d = place(d_scores, st[d_bag_i])
        wf_neg = same_f & ~d_true
        wf_better = np.bincount(d_bag_i, weights=(wf_neg & above_d).astype(np.int64), minlength=n_bags).astype(np.int64)
        wf_tied = np.bincount(d_bag_i, weights=(wf_neg & level_d).astype(np.int64), minlength=n_bags).astype(np.int64)
        wf_valid = listed & (wf_n_isomers > 0)
        wf_rr = np.where(wf_valid, expected_rr(wf_better, wf_tied), np.nan)
        wf_top1 = np.where(wf_valid, ((wf_better == 0) & (wf_tied == 0)).astype(np.float64), np.nan)
        wf_nontrivial = wf_valid & (wf_n_isomers >= 2)

        f_df = (
            pl.DataFrame({"_bi": d_bag_i, "_f": d_formula, "_s": d_scores, "_t": d_true})
            .filter(pl.col("_f").is_not_null())
            .group_by("_bi", "_f")
            .agg(pl.col("_s").max(), pl.col("_t").any())
            .sort("_bi")
        )
        if f_df.height:
            f_bi = f_df["_bi"].to_numpy()
            f_s = f_df["_s"].to_numpy()
            f_t = f_df["_t"].to_numpy()
            n_formulas = np.bincount(f_bi, minlength=n_bags).astype(np.int64)
            f_st = np.full(n_bags, -np.inf, dtype=np.float64)
            if f_t.any():
                np.maximum.at(f_st, f_bi[f_t], f_s[f_t])
            xf_has = np.isfinite(f_st)
            f_above, f_level = place(f_s, f_st[f_bi])
            xf_better = np.bincount(f_bi, weights=(~f_t & f_above).astype(np.int64), minlength=n_bags).astype(np.int64)
            xf_tied = np.bincount(f_bi, weights=(~f_t & f_level).astype(np.int64), minlength=n_bags).astype(np.int64)
            xf_rr = np.where(xf_has, expected_rr(xf_better, xf_tied), np.nan)
            xf_top1 = np.where(xf_has, ((xf_better == 0) & (xf_tied == 0)).astype(np.float64), np.nan)

    mx_raw = np.maximum.reduceat(d_scores, d_starts)
    lse_raw = mx_raw + np.log(np.add.reduceat(np.exp(d_scores - mx_raw[d_bag_i]), d_starts))
    s_cal = d_scores / float(temperature)
    mx_cal = np.maximum.reduceat(s_cal, d_starts)
    lse_cal = mx_cal + np.log(np.add.reduceat(np.exp(s_cal - mx_cal[d_bag_i]), d_starts))

    if null_logit_col is not None:
        nl = ordered[null_logit_col].cast(pl.Float64).to_numpy()[keep][d_starts]
        lse_j_raw = np.logaddexp(lse_raw, nl)
        nl_cal = nl / float(temperature)
        lse_j_cal = np.logaddexp(lse_cal, nl_cal)
        nll_raw = np.where(listed, lse_j_raw - st, lse_j_raw - nl)
        nll_cal = np.where(listed, lse_j_cal - st / float(temperature), lse_j_cal - nl_cal)
        null_score = nl - lse_j_raw
    else:
        nll_raw = np.where(listed, lse_raw - st, np.nan)
        nll_cal = np.where(listed, lse_cal - st / float(temperature), np.nan)
        null_score = -mx_raw

    cols: dict[str, pl.Series | np.ndarray] = {
        "bag": bag_ids,
        "listed": listed,
        "size": size,
        "better": better,
        "tied": tied,
        "rr": rr,
        "top1": top1,
        "recall_at_25": recall_at_25,
        "wf_rr": wf_rr,
        "wf_top1": wf_top1,
        "wf_n_isomers": wf_n_isomers,
        "wf_nontrivial": wf_nontrivial,
        "xf_rr": xf_rr,
        "xf_top1": xf_top1,
        "n_formulas": n_formulas,
        "nll_raw": nll_raw,
        "nll_cal": nll_cal,
        "null_score": null_score,
    }

    if generated_col is not None:
        raw_gen = ordered[generated_col].cast(pl.Boolean).fill_null(False).to_numpy()
        db_mask = ~raw_gen
        db_has_truth = np.bincount(raw_bag_i, weights=(prop_true & db_mask).astype(np.int64), minlength=n_bags) > 0
        rr_db = np.zeros(n_bags, dtype=np.float64)
        st_db = np.full(n_bags, -np.inf, dtype=np.float64)
        if db_mask.any():
            db_bi = raw_bag_i[db_mask]
            db_scores = raw_scores[db_mask]
            db_true = prop_true[db_mask]
            db_keys = [raw_keys[i] for i in np.flatnonzero(db_mask).tolist()]
            db_keep, db_prop, _ = _dedup_chunk_arrays(db_bi, db_keys, db_scores, db_true)
            dd_bi = db_bi[db_keep]
            dd_scores = db_scores[db_keep]
            dd_true = db_prop[db_keep]
            dd_starts = np.flatnonzero(np.r_[True, dd_bi[1:] != dd_bi[:-1]])
            dd_st, dd_better, dd_tied, dd_listed = key_counts(dd_starts, dd_true, dd_scores)
            dd_bags = dd_bi[dd_starts]
            st_db[dd_bags] = dd_st
            rr_db[dd_bags] = np.where(dd_listed, expected_rr(dd_better, dd_tied), 0.0)
        db_key_set = {
            (int(b), k)
            for b, k, is_db in zip(raw_bag_i.tolist(), raw_keys, db_mask.tolist(), strict=True)
            if is_db and k is not None
        }
        is_db_key_row = db_mask | np.array(
            [k is not None and (int(b), k) in db_key_set for b, k in zip(raw_bag_i.tolist(), raw_keys, strict=True)],
            dtype=bool,
        )
        max_db_key_score = np.full(n_bags, -np.inf, dtype=np.float64)
        if is_db_key_row.any():
            np.maximum.at(max_db_key_score, raw_bag_i[is_db_key_row], raw_scores[is_db_key_row])
        gen_only = raw_gen & ~is_db_key_row
        theft_r1_raw = np.zeros(n_bags, dtype=bool)
        theft_above_raw = np.zeros(n_bags, dtype=bool)
        if gen_only.any():
            gb = raw_bag_i[gen_only]
            gs = raw_scores[gen_only]
            beats_r1 = place(gs, max_db_key_score[gb])[0]
            beats_truth = place(gs, st[gb])[0]
            theft_r1_raw = np.bincount(gb, weights=beats_r1.astype(np.int64), minlength=n_bags) > 0
            theft_above_raw = np.bincount(gb, weights=beats_truth.astype(np.int64), minlength=n_bags) > 0
        db_decoy_max: dict[tuple[int, str], float] = {}
        for b_i, k, sc, is_db, is_t in zip(
            raw_bag_i.tolist(), raw_keys, raw_scores.tolist(), db_mask.tolist(), prop_true.tolist(), strict=True
        ):
            if is_db and not is_t and k is not None:
                key_bk = (b_i, k)
                prev = db_decoy_max.get(key_bk)
                if prev is None or sc > prev:
                    db_decoy_max[key_bk] = sc
        cb_list: list[int] = []
        c_gen_list: list[float] = []
        c_db_list: list[float] = []
        for b_i, k, sc, is_g, is_t in zip(
            raw_bag_i.tolist(), raw_keys, raw_scores.tolist(), raw_gen.tolist(), prop_true.tolist(), strict=True
        ):
            if is_g and not is_t and k is not None:
                db_s = db_decoy_max.get((b_i, k))
                if db_s is not None:
                    cb_list.append(b_i)
                    c_gen_list.append(sc)
                    c_db_list.append(db_s)
        if cb_list:
            cb = np.array(cb_list, dtype=np.int64)
            c_gen = np.array(c_gen_list, dtype=np.float64)
            c_db = np.array(c_db_list, dtype=np.float64)
            was_below = place(st_db[cb], c_db)[0]
            raised_above = place(c_gen, st_db[cb])[0]
            decoy_boost_theft = np.bincount(cb, weights=(was_below & raised_above).astype(np.int64), minlength=n_bags) > 0
            theft_above_raw = theft_above_raw | decoy_boost_theft
        cols["c3_theft_r1"] = pl.Series(
            "c3_theft_r1",
            [bool(v) if h else None for v, h in zip(theft_r1_raw.tolist(), db_has_truth.tolist(), strict=True)],
            dtype=pl.Boolean,
        )
        cols["c3_theft_above_truth"] = pl.Series(
            "c3_theft_above_truth",
            [bool(v) if h else None for v, h in zip(theft_above_raw.tolist(), db_has_truth.tolist(), strict=True)],
            dtype=pl.Boolean,
        )
        cols["c3_present_rr_delta"] = np.where(db_has_truth, rr - rr_db, np.nan)

    if c1_col is not None:
        raw_c1 = ordered[c1_col].cast(pl.Boolean).fill_null(False).to_numpy()
        cols["c1_hit"] = np.bincount(raw_bag_i, weights=(prop_true & raw_c1).astype(np.int64), minlength=n_bags) > 0

    return pl.DataFrame(cols)


def reduce_candidate_chunks(chunks: Iterable[pl.DataFrame], **kwargs) -> pl.DataFrame:
    parts = [reduce_candidates(chunk, **kwargs) for chunk in chunks if chunk.height > 0]
    if not parts:
        key_col = kwargs.get("key_col", "metric_key")
        score_col = kwargs.get("score_col", "score")
        truth_col = kwargs.get("truth_col", "is_true")
        schema: dict[str, pl.DataType] = {"bag": pl.Int64, key_col: pl.String, score_col: pl.Float64, truth_col: pl.Boolean}
        if kwargs.get("generated_col") is not None:
            schema[kwargs["generated_col"]] = pl.Boolean
        if kwargs.get("c1_col") is not None:
            schema[kwargs["c1_col"]] = pl.Boolean
        if kwargs.get("null_logit_col") is not None:
            schema[kwargs["null_logit_col"]] = pl.Float64
        empty = pl.DataFrame(schema=schema)
        return reduce_candidates(empty, **kwargs)
    out = pl.concat(parts, how="vertical_relaxed").sort("bag")
    assert out["bag"].n_unique() == out.height, "bag split across chunks"
    return out


def safe_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    if len(p) == 0 or len(n) == 0 or not (np.isfinite(p).all() and np.isfinite(n).all()):
        return None
    ranks = rankdata(np.concatenate([p, n]))
    u = float(ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0)
    return float(u / (len(p) * len(n)))


def _nearest_diff_cluster(order: np.ndarray, masses: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    m = len(order)
    out = np.full(m, -1, dtype=np.int64)
    if m < 2:
        return out
    left = np.full(m, -1, dtype=np.int64)
    for p in range(1, m):
        prev = order[p - 1]
        left[p] = prev if clusters[prev] != clusters[order[p]] else left[p - 1]
    right = np.full(m, -1, dtype=np.int64)
    for p in range(m - 2, -1, -1):
        nxt = order[p + 1]
        right[p] = nxt if clusters[nxt] != clusters[order[p]] else right[p + 1]
    for p in range(m):
        l_idx, r_idx = int(left[p]), int(right[p])
        if l_idx < 0 and r_idx < 0:
            continue
        if l_idx < 0:
            out[p] = r_idx
        elif r_idx < 0:
            out[p] = l_idx
        else:
            dl = abs(float(masses[order[p]]) - float(masses[l_idx]))
            dr = abs(float(masses[r_idx]) - float(masses[order[p]]))
            if abs(dl - dr) <= 1e-12:
                out[p] = l_idx if rng.random() < 0.5 else r_idx
            else:
                out[p] = l_idx if dl < dr else r_idx
    return out


def _nearest_any_other(order: np.ndarray, masses: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    m = len(order)
    out = np.full(m, -1, dtype=np.int64)
    if m < 2:
        return out
    for p in range(m):
        if p == 0:
            out[p] = order[1]
        elif p == m - 1:
            out[p] = order[m - 2]
        else:
            l_idx, r_idx = int(order[p - 1]), int(order[p + 1])
            dl = abs(float(masses[order[p]]) - float(masses[l_idx]))
            dr = abs(float(masses[r_idx]) - float(masses[order[p]]))
            if abs(dl - dr) <= 1e-12:
                out[p] = l_idx if rng.random() < 0.5 else r_idx
            else:
                out[p] = l_idx if dl < dr else r_idx
    return out


def swapguard_derangement(
    bags: np.ndarray,
    masses: np.ndarray,
    adducts: np.ndarray,
    clusters: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    n = len(bags)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n < 2:
        raise ValueError("need at least 2 bags for derangement")
    masses_f = np.asarray(masses, dtype=np.float64)
    adducts_a = np.asarray(adducts)
    clusters_a = np.asarray(clusters)
    assert len(masses_f) == len(adducts_a) == len(clusters_a) == n

    rng = np.random.default_rng(seed)
    tie = rng.random(n)
    partner = np.full(n, -1, dtype=np.int64)

    _, add_code = np.unique(adducts_a, return_inverse=True)
    for code in range(int(add_code.max()) + 1):
        idxs = np.flatnonzero(add_code == code)
        if len(idxs) < 2:
            continue
        sub_order = idxs[np.lexsort((tie[idxs], masses_f[idxs]))]
        picked = _nearest_diff_cluster(sub_order, masses_f, clusters_a, rng)
        ok = picked >= 0
        partner[sub_order[ok]] = picked[ok]

    missing = partner < 0
    if missing.any():
        global_order = np.lexsort((tie, masses_f))
        picked_g = _nearest_diff_cluster(global_order, masses_f, clusters_a, rng)
        fill = missing[global_order] & (picked_g >= 0)
        partner[global_order[fill]] = picked_g[fill]

    missing = partner < 0
    if missing.any():
        for code in range(int(add_code.max()) + 1):
            idxs = np.flatnonzero(add_code == code)
            if len(idxs) < 2 or not missing[idxs].any():
                continue
            sub_order = idxs[np.lexsort((tie[idxs], masses_f[idxs]))]
            picked = _nearest_any_other(sub_order, masses_f, rng)
            fill = missing[sub_order] & (picked >= 0)
            partner[sub_order[fill]] = picked[fill]

    missing = partner < 0
    if missing.any():
        global_order = np.lexsort((tie, masses_f))
        picked_a = _nearest_any_other(global_order, masses_f, rng)
        fill = missing[global_order]
        partner[global_order[fill]] = picked_a[fill]

    assert (partner >= 0).all() and (partner != np.arange(n)).all()
    return partner


def _dedup_for_swap(df: pl.DataFrame, key_col: str, score_col: str, truth_col: str) -> pl.DataFrame:
    is_null = pl.col(key_col).is_null()
    return (
        df.with_columns(
            _is_null=is_null,
            _swap_key=pl.when(is_null)
            .then(is_null.cast(pl.Int64).cum_sum().over("bag").cast(pl.String))
            .otherwise(pl.col(key_col).cast(pl.String)),
        )
        .group_by("bag", "_is_null", "_swap_key")
        .agg(
            pl.col(score_col).cast(pl.Float64).max().alias("_score"),
            pl.col(truth_col).cast(pl.Boolean).fill_null(False).any().alias("_true"),
        )
    )


def swapguard_metrics(
    orig_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    *,
    key_col: str = "metric_key",
    score_col: str = "score",
    truth_col: str = "is_true",
    mode: str = "zp_swap",
) -> dict:
    orig_d = _dedup_for_swap(orig_df, key_col, score_col, truth_col).rename({"_score": "_orig_s", "_true": "_orig_t"})
    perm_d = _dedup_for_swap(perm_df, key_col, score_col, truth_col).rename({"_score": "_perm_s", "_true": "_perm_t"})
    joined = orig_d.join(perm_d, on=["bag", "_is_null", "_swap_key"], how="inner").sort(["bag", "_is_null", "_swap_key"])
    if joined.height == 0:
        return {
            "mode": mode,
            "n_bags": 0,
            "n_listed_bags": 0,
            "n_rho_bags": 0,
            "n_joined_rows": 0,
            "orig_rr": float("nan"),
            "perm_rr": float("nan"),
            "orig_rr_all": float("nan"),
            "perm_rr_all": float("nan"),
            "rr_drop": float("nan"),
            "median_rho": float("nan"),
            "mean_rho": float("nan"),
            "top1_retention": float("nan"),
        }

    bags = joined["bag"].to_numpy()
    s_orig = joined["_orig_s"].to_numpy().astype(np.float64)
    s_perm = joined["_perm_s"].to_numpy().astype(np.float64)
    t_orig = joined["_orig_t"].to_numpy()
    t_perm = joined["_perm_t"].to_numpy()
    starts = np.flatnonzero(np.r_[True, bags[1:] != bags[:-1]])
    ends = np.r_[starts[1:], len(bags)]

    _, ob, ot, oh = key_counts(starts, t_orig, s_orig)
    _, pb, pt, ph = key_counts(starts, t_perm, s_perm)
    orig_rr_arr = np.where(oh, expected_rr(ob, ot), 0.0)
    perm_rr_arr = np.where(ph, expected_rr(pb, pt), 0.0)
    listed_mask = oh | ph
    n_listed = int(listed_mask.sum())

    rhos: list[float] = []
    top1_sum = 0.0
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        xo = s_orig[a:b]
        xp = s_perm[a:b]
        n_b = b - a
        max_o = float(np.max(xo))
        max_p = float(np.max(xp))
        if np.isfinite(max_o) and np.isfinite(max_p):
            top_o = np.flatnonzero(xo == max_o)
            top_p = np.flatnonzero(xp == max_p)
            inter = len(np.intersect1d(top_o, top_p))
            top1_sum += float(inter) / float(len(top_o) * len(top_p))
        if n_b >= 2:
            rx = rankdata(xo)
            ry = rankdata(xp)
            dx = rx - rx.mean()
            dy = ry - ry.mean()
            denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
            if denom > 0.0:
                rhos.append(float(np.dot(dx, dy) / denom))

    n_bags = len(starts)
    orig_rr_all = float(np.mean(orig_rr_arr))
    perm_rr_all = float(np.mean(perm_rr_arr))
    if n_listed > 0:
        orig_rr = float(np.mean(orig_rr_arr[listed_mask]))
        perm_rr = float(np.mean(perm_rr_arr[listed_mask]))
        rr_drop = float(orig_rr - perm_rr)
    else:
        orig_rr = float("nan")
        perm_rr = float("nan")
        rr_drop = float("nan")
    return {
        "mode": mode,
        "n_bags": int(n_bags),
        "n_listed_bags": n_listed,
        "n_rho_bags": int(len(rhos)),
        "n_joined_rows": int(joined.height),
        "orig_rr": orig_rr,
        "perm_rr": perm_rr,
        "orig_rr_all": orig_rr_all,
        "perm_rr_all": perm_rr_all,
        "rr_drop": rr_drop,
        "median_rho": float(np.median(rhos)) if rhos else float("nan"),
        "mean_rho": float(np.mean(rhos)) if rhos else float("nan"),
        "top1_retention": float(top1_sum / n_bags),
    }


def verify_serve_parity(
    offline_top_keys: Mapping[str, list[str]],
    served_csv: Path,
    *,
    max_rank: int = MAX_RANK,
    min_exact_top1: float = 1.0,
    min_exact_top25: float = 1.0,
    max_fallback_rate: float = 0.0,
    fallback_keys: set[str] | None = None,
) -> dict:
    served_map: dict[str, list[str | None]] = {}
    key_cache: dict[str, str | None] = {}
    duplicate_id_rows = 0
    duplicate_key_rows = 0
    invalid_smiles_rows = 0

    def to_key(smi: str) -> str | None:
        if smi not in key_cache:
            key_cache[smi] = metric_key(smi)
        return key_cache[smi]

    with Path(served_csv).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row["molecule_id"]).strip()
            if qid in served_map:
                duplicate_id_rows += 1
            raw_smi = (row.get("smiles") or "").strip()
            smiles_list = [s.strip() for s in raw_smi.split(";") if s.strip()][:max_rank] if raw_smi else []
            keys_list = [to_key(s) for s in smiles_list]
            if any(k is None for k in keys_list):
                invalid_smiles_rows += 1
            valid_keys = [k for k in keys_list if k is not None]
            if len(valid_keys) != len(set(valid_keys)):
                duplicate_key_rows += 1
            served_map[qid] = keys_list

    offline_norm = {str(k): list(v)[:max_rank] for k, v in offline_top_keys.items()}
    offline_ids = set(offline_norm)
    served_ids = set(served_map)
    missing_ids = len(offline_ids - served_ids)
    extra_ids = len(served_ids - offline_ids)
    n_queries = len(offline_ids)

    top1_matches = 0
    top25_matches = 0
    n_fallbacks = 0
    mismatches: list[dict] = []

    for qid in sorted(offline_ids & served_ids):
        off = offline_norm[qid]
        srv = served_map[qid]
        top1_ok = (not off and not srv) or (bool(off) and bool(srv) and (off[0] == srv[0]))
        top25_ok = off == srv
        if top1_ok:
            top1_matches += 1
        if top25_ok:
            top25_matches += 1
        elif len(mismatches) < 50:
            mismatches.append(
                {
                    "molecule_id": qid,
                    "offline_top1": off[0] if off else None,
                    "served_top1": srv[0] if srv else None,
                    "offline_len": len(off),
                    "served_len": len(srv),
                }
            )
        if fallback_keys is not None:
            off_set = set(off)
            if any((k is not None) and (k in fallback_keys) and (k not in off_set) for k in srv):
                n_fallbacks += 1

    top1_match_rate = float(top1_matches / n_queries) if n_queries > 0 else 0.0
    top25_exact_rate = float(top25_matches / n_queries) if n_queries > 0 else 0.0
    fallback_rate = float(n_fallbacks / n_queries) if n_queries > 0 else 0.0
    passed = (
        n_queries > 0
        and missing_ids == 0
        and extra_ids == 0
        and duplicate_id_rows == 0
        and duplicate_key_rows == 0
        and invalid_smiles_rows == 0
        and top1_match_rate >= min_exact_top1
        and top25_exact_rate >= min_exact_top25
        and fallback_rate <= max_fallback_rate
    )
    return {
        "pass": bool(passed),
        "n_queries": int(n_queries),
        "missing_ids": int(missing_ids),
        "extra_ids": int(extra_ids),
        "duplicate_id_rows": int(duplicate_id_rows),
        "duplicate_key_rows": int(duplicate_key_rows),
        "invalid_smiles_rows": int(invalid_smiles_rows),
        "top1_match_rate": top1_match_rate,
        "top25_exact_rate": top25_exact_rate,
        "fallback_rate": fallback_rate,
        "mismatches": mismatches,
    }


def _align_arms(alt_bags: pl.DataFrame, lgb_bags: pl.DataFrame, roster_annotated: pl.DataFrame) -> pl.DataFrame:
    alt_ids = set(alt_bags["bag"].to_list())
    lgb_ids = set(lgb_bags["bag"].to_list())
    assert alt_ids == lgb_ids, "alt_bags and lgb_bags must contain the same bags"
    assert "probe_group" in roster_annotated.columns, "roster_annotated missing probe_group"
    alt_r = alt_bags.rename({c: f"alt_{c}" for c in alt_bags.columns if c != "bag"})
    lgb_r = lgb_bags.rename({c: f"lgb_{c}" for c in lgb_bags.columns if c != "bag"})
    joined = roster_annotated.join(alt_r, on="bag", how="inner").join(lgb_r, on="bag", how="inner").sort("bag")
    assert joined.height == len(alt_ids), "some scored bags missing from roster_annotated"
    return joined


def _paired_cell_summary(raw_draws: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c, info in raw_draws["cells"].items():
        d = info["draws"]
        diff = d[:, 0] - d[:, 1]
        out[c] = {
            "bags": info["bags"],
            "clusters": info["clusters"],
            "n_eff_clusters": info["n_eff_clusters"],
            "alt": _summarize_1d(d[:, 0]),
            "lgb": _summarize_1d(d[:, 1]),
            "delta": _summarize_1d(diff),
            "p_better": float(np.mean(diff[1:] > 0.0)),
        }
    return out


def _paired_subset_metric(
    clusters: np.ndarray,
    alt_val: np.ndarray,
    lgb_val: np.ndarray,
    *,
    draws: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> dict:
    keep = np.isfinite(alt_val) & np.isfinite(lgb_val)
    if not keep.any():
        return {"bags": 0, "clusters": 0, "n_eff_clusters": 0.0, "overall": None, "by_group": {}}
    c = clusters[keep]
    a = alt_val[keep]
    b = lgb_val[keep]
    ov_raw = bayesian_cluster_draws(c, np.full(len(c), "all"), {"alt": a, "lgb": b}, draws=draws, seed=seed)
    overall = _paired_cell_summary(ov_raw)["all"]
    by_group: dict[str, dict] = {}
    if groups is not None:
        g_raw = bayesian_cluster_draws(c, groups[keep], {"alt": a, "lgb": b}, draws=draws, seed=seed)
        by_group = _paired_cell_summary(g_raw)
    return {
        "bags": int(keep.sum()),
        "clusters": overall["clusters"],
        "n_eff_clusters": overall["n_eff_clusters"],
        "overall": overall,
        "by_group": by_group,
    }


def _strip_posterior_weights(post: dict) -> dict:
    return {k: v for k, v in post.items() if k != "weights"}


def _eval_arm_exposure(
    arm_name: str,
    comp: component.Component | Mapping[int, component.Component],
    mol_ids: np.ndarray,
    fold_arr: np.ndarray | None,
    relations: dict | None,
    folds_table: pl.DataFrame | None,
) -> tuple[bool, dict]:
    if isinstance(comp, Mapping):
        if fold_arr is None:
            raise ValueError(f"roster_annotated missing fold for multi-fold {arm_name}_component exposure check")
        judged_folds = sorted(int(f) for f in np.unique(fold_arr).tolist())
        missing_folds = [k for k in judged_folds if k not in comp]
        if missing_folds:
            raise ValueError(f"{arm_name}_component missing judged folds: {missing_folds}")
        by_fold: dict[int, str] = {}
        for k in judged_folds:
            comp_k = comp[k]
            mask_k = fold_arr == k
            try:
                lvl_k = component.exposure(comp_k.trained, relations=relations, table=folds_table)
                by_fold[k] = component.column(comp_k, mol_ids[mask_k], lvl_k)
            except component.Exposed as exc:
                return False, {
                    "column": "unmarked_exposed",
                    "status": "unmarked_exposed",
                    "valid": False,
                    "error": str(exc),
                    "failed_fold": k,
                    "by_fold": by_fold,
                }
        col_name = "exposed" if any(v == "exposed" for v in by_fold.values()) else "clean"
        return True, {
            "column": col_name,
            "status": col_name,
            "valid": True,
            "error": None,
            "by_fold": by_fold,
        }
    try:
        lvl = component.exposure(comp.trained, relations=relations, table=folds_table)
        col_name = component.column(comp, mol_ids, lvl)
        return True, {
            "column": col_name,
            "status": col_name,
            "valid": True,
            "error": None,
        }
    except component.Exposed as exc:
        return False, {
            "column": "unmarked_exposed",
            "status": "unmarked_exposed",
            "valid": False,
            "error": str(exc),
        }


def compare_rankers(
    alt_bags: pl.DataFrame,
    lgb_bags: pl.DataFrame,
    roster_annotated: pl.DataFrame,
    *,
    alt_zp_bags: pl.DataFrame | None = None,
    lgb_zp_bags: pl.DataFrame | None = None,
    alt_swap: dict | None = None,
    lgb_swap: dict | None = None,
    alt_component: component.Component | Mapping[int, component.Component] | None = None,
    lgb_component: component.Component | Mapping[int, component.Component] | None = None,
    serve_parity: dict | None = None,
    probe_stats: dict | None = None,
    config: GateConfig | None = None,
    transfer_bags: np.ndarray | None = None,
    relations: dict | None = None,
    folds_table: pl.DataFrame | None = None,
) -> dict:
    cfg = GateConfig() if config is None else config
    aligned = _align_arms(alt_bags, lgb_bags, roster_annotated)
    clusters = aligned["cluster"].to_numpy()
    probe_groups = aligned["probe_group"].to_numpy()
    domain_groups = aligned["domain_group"].to_numpy() if "domain_group" in aligned.columns else np.array([f"{g}|unknown" for g in probe_groups.tolist()])
    alt_rr = aligned["alt_rr"].to_numpy().astype(np.float64)
    lgb_rr = aligned["lgb_rr"].to_numpy().astype(np.float64)

    draws_bag = bayesian_cluster_draws(clusters, probe_groups, {"alt": alt_rr, "lgb": lgb_rr}, draws=cfg.draws, seed=cfg.seed, cluster_equal=False)
    draws_clu = bayesian_cluster_draws(clusters, probe_groups, {"alt": alt_rr, "lgb": lgb_rr}, draws=cfg.draws, seed=cfg.seed, cluster_equal=True)
    strata_bag = _paired_cell_summary(draws_bag)
    strata_clu = _paired_cell_summary(draws_clu)

    alt_by_g = {g: info["draws"][:, 0] for g, info in draws_bag["cells"].items()}
    lgb_by_g = {g: info["draws"][:, 1] for g, info in draws_bag["cells"].items()}
    alt_clu_g = {g: info["draws"][:, 0] for g, info in draws_clu["cells"].items()}
    lgb_clu_g = {g: info["draws"][:, 1] for g, info in draws_clu["cells"].items()}

    post_primary = lb_posterior_draws(
        probe_stats,
        public_size=cfg.public_size,
        alpha=cfg.alpha,
        draws=cfg.draws,
        candidates=cfg.candidates,
        seed=cfg.seed,
    )
    contrast_primary = posterior_integrated_contrast(alt_by_g, lgb_by_g, post_primary)
    contrast_primary_clu = posterior_integrated_contrast(alt_clu_g, lgb_clu_g, post_primary)

    sensitivity_specs = {
        "n200": {"public_size": 200, "alpha": cfg.alpha, "fixed_absent": None},
        "alpha1": {"public_size": cfg.public_size, "alpha": 1.0, "fixed_absent": None},
        "absent_15": {"public_size": cfg.public_size, "alpha": cfg.alpha, "fixed_absent": 0.15},
        "absent_30": {"public_size": cfg.public_size, "alpha": cfg.alpha, "fixed_absent": 0.30},
        "absent_39": {"public_size": cfg.public_size, "alpha": cfg.alpha, "fixed_absent": 0.39},
    }
    sensitivity: dict[str, dict] = {}
    for label, spec in sensitivity_specs.items():
        p_s = lb_posterior_draws(
            probe_stats,
            public_size=spec["public_size"],
            alpha=spec["alpha"],
            fixed_absent=spec["fixed_absent"],
            draws=cfg.draws,
            candidates=cfg.candidates,
            seed=cfg.seed,
        )
        sensitivity[label] = {
            "posterior": _strip_posterior_weights(p_s),
            "contrast": posterior_integrated_contrast(alt_by_g, lgb_by_g, p_s),
        }

    present_non_reg = all(strata_bag[g]["delta"][2] >= 0.0 for g in PRESENT_PROBE_GROUPS if g in strata_bag)
    if "np_annotated" in strata_clu:
        np_clu_d = strata_clu["np_annotated"]["delta"]
        np_ann_clu_ok = (np_clu_d[2] >= 0.0) and (np_clu_d[0] >= cfg.min_stratum_point_floor)
    else:
        np_ann_clu_ok = True
    g1_checks = {
        "median_mix_ci_lo_pos": contrast_primary["delta_median_mix"]["ci"][0] > 0.0,
        "joint_p_better": contrast_primary["delta_joint"]["p_better"] >= cfg.min_joint_p_better,
        "worst_q05_mix_pos": contrast_primary["worst_q05_mix_delta"] > 0.0,
        "np_annotated_cluster_equal_floor": np_ann_clu_ok,
        "present_strata_non_regression": present_non_reg,
    }
    gate1 = {
        "status": "pass" if all(g1_checks.values()) else "fail",
        "checks": g1_checks,
        "posterior": _strip_posterior_weights(post_primary),
        "primary": contrast_primary,
        "primary_cluster_equal": contrast_primary_clu,
        "strata_bag": strata_bag,
        "strata_cluster_equal": strata_clu,
        "sensitivity": sensitivity,
    }

    timstof_mask = (aligned["domain"].to_numpy() == "timstof") if "domain" in aligned.columns else np.char.endswith(domain_groups.astype(str), "|timstof")
    timstof_strata_bag: dict[str, dict] = {}
    timstof_strata_clu: dict[str, dict] = {}
    timstof_np_summary: dict | None = None
    timstof_np_neff = 0.0
    if timstof_mask.any():
        td_bag = bayesian_cluster_draws(
            clusters[timstof_mask],
            domain_groups[timstof_mask],
            {"alt": alt_rr[timstof_mask], "lgb": lgb_rr[timstof_mask]},
            draws=cfg.draws,
            seed=cfg.seed,
            cluster_equal=False,
        )
        td_clu = bayesian_cluster_draws(
            clusters[timstof_mask],
            domain_groups[timstof_mask],
            {"alt": alt_rr[timstof_mask], "lgb": lgb_rr[timstof_mask]},
            draws=cfg.draws,
            seed=cfg.seed,
            cluster_equal=True,
        )
        all_td_bag = _paired_cell_summary(td_bag)
        all_td_clu = _paired_cell_summary(td_clu)
        want_ts = [f"{g}|timstof" for g in TIMSTOF_PRIMARY_GROUPS]
        timstof_strata_bag = {k: all_td_bag[k] for k in want_ts if k in all_td_bag}
        timstof_strata_clu = {k: all_td_clu[k] for k in want_ts if k in all_td_clu}

        np_ts_mask = timstof_mask & np.isin(probe_groups, ("np_annotated", "np_unannotated"))
        if np_ts_mask.any():
            timstof_np_neff = n_eff_clusters(clusters[np_ts_mask])
            np_ts_raw = bayesian_cluster_draws(
                clusters[np_ts_mask],
                np.full(int(np_ts_mask.sum()), "np|timstof"),
                {"alt": alt_rr[np_ts_mask], "lgb": lgb_rr[np_ts_mask]},
                draws=cfg.draws,
                seed=cfg.seed,
                cluster_equal=False,
            )
            timstof_np_summary = _paired_cell_summary(np_ts_raw)["np|timstof"]

    missing_gates: list[str] = []
    transfer_summary: dict | None = None
    transfer_missing = False
    transfer_regressed = False
    transfer_ok = True
    if transfer_bags is not None:
        tb_mask = np.isin(aligned["bag"].to_numpy(), np.asarray(transfer_bags))
        if tb_mask.any():
            tb_raw = bayesian_cluster_draws(
                clusters[tb_mask],
                np.full(int(tb_mask.sum()), "transfer"),
                {"alt": alt_rr[tb_mask], "lgb": lgb_rr[tb_mask]},
                draws=cfg.draws,
                seed=cfg.seed,
                cluster_equal=False,
            )
            transfer_summary = _paired_cell_summary(tb_raw)["transfer"]
            transfer_ok = transfer_summary["delta"][2] >= 0.0
            transfer_regressed = not transfer_ok
        else:
            transfer_missing = True
            transfer_ok = False
            missing_gates.append("timstof_domain:transfer_bags")

    other_e180_ts = timstof_strata_bag.get("other_e180|timstof")
    other_e180_missing = other_e180_ts is None
    if other_e180_missing:
        other_e180_ok = False
        other_e180_regressed = False
        missing_gates.append("timstof_domain:other_e180|timstof")
    else:
        other_e180_ok = other_e180_ts["delta"][2] >= 0.0
        other_e180_regressed = not other_e180_ok

    timstof_np_powered = timstof_np_neff >= cfg.min_timstof_np_neff
    if timstof_np_summary is None:
        timstof_np_no_sig_reg = False
        timstof_np_sig_reg = False
    else:
        ts_d = timstof_np_summary["delta"]
        timstof_np_sig_reg = ts_d[2] < 0.0
        timstof_np_no_sig_reg = (ts_d[2] >= 0.0) and (ts_d[0] >= cfg.min_stratum_point_floor)
    timstof_np_failed = timstof_np_sig_reg or (timstof_np_powered and not timstof_np_no_sig_reg)

    if other_e180_regressed or transfer_regressed or timstof_np_failed:
        g2_status = "fail"
    elif other_e180_missing or transfer_missing:
        g2_status = "incomplete"
    elif not timstof_np_powered:
        g2_status = "insufficient_power"
    else:
        g2_status = "pass"
    gate2 = {
        "status": g2_status,
        "checks": {
            "other_e180_timstof_non_regression": other_e180_ok,
            "timstof_np_powered": timstof_np_powered,
            "timstof_np_non_regression": timstof_np_no_sig_reg,
            "transfer_non_regression": transfer_ok,
        },
        "timstof_np_n_eff_clusters": float(timstof_np_neff),
        "min_timstof_np_neff": float(cfg.min_timstof_np_neff),
        "timstof_np": timstof_np_summary,
        "strata_bag": timstof_strata_bag,
        "strata_cluster_equal": timstof_strata_clu,
        "transfer": transfer_summary,
    }

    if alt_zp_bags is None or lgb_zp_bags is None:
        gate3: dict = {"status": "skipped"}
        missing_gates.append("prior_cleared_zp")
    else:
        zp_aligned = _align_arms(alt_zp_bags, lgb_zp_bags, roster_annotated)
        if set(zp_aligned["bag"].to_list()) != set(aligned["bag"].to_list()):
            raise ValueError("alt_zp_bags/lgb_zp_bags bag set must match alt_bags/lgb_bags")
        zp_clu = zp_aligned["cluster"].to_numpy()
        zp_pg = zp_aligned["probe_group"].to_numpy()
        zp_alt_rr = zp_aligned["alt_rr"].to_numpy().astype(np.float64)
        zp_lgb_rr = zp_aligned["lgb_rr"].to_numpy().astype(np.float64)
        zp_draws_bag = bayesian_cluster_draws(zp_clu, zp_pg, {"alt": zp_alt_rr, "lgb": zp_lgb_rr}, draws=cfg.draws, seed=cfg.seed, cluster_equal=False)
        zp_draws_clu = bayesian_cluster_draws(zp_clu, zp_pg, {"alt": zp_alt_rr, "lgb": zp_lgb_rr}, draws=cfg.draws, seed=cfg.seed, cluster_equal=True)
        zp_alt_g = {g: info["draws"][:, 0] for g, info in zp_draws_bag["cells"].items()}
        zp_lgb_g = {g: info["draws"][:, 1] for g, info in zp_draws_bag["cells"].items()}
        zp_contrast = posterior_integrated_contrast(zp_alt_g, zp_lgb_g, post_primary)

        both_full_zp = aligned.select("bag", "cluster", "probe_group", "alt_rr", "lgb_rr").join(
            zp_aligned.select("bag", pl.col("alt_rr").alias("alt_zp_rr"), pl.col("lgb_rr").alias("lgb_zp_rr")),
            on="bag",
            how="inner",
        )
        prior_drop: dict = {}
        if both_full_zp.height:
            pd_raw = bayesian_cluster_draws(
                both_full_zp["cluster"].to_numpy(),
                both_full_zp["probe_group"].to_numpy(),
                {
                    "alt_drop": both_full_zp["alt_rr"].to_numpy().astype(np.float64) - both_full_zp["alt_zp_rr"].to_numpy().astype(np.float64),
                    "lgb_drop": both_full_zp["lgb_rr"].to_numpy().astype(np.float64) - both_full_zp["lgb_zp_rr"].to_numpy().astype(np.float64),
                },
                draws=cfg.draws,
                seed=cfg.seed,
                cluster_equal=False,
            )
            pd_cells = _paired_cell_summary(pd_raw)
            w_med = np.array([zp_contrast["median_weights"][g] for g in PROBE_GROUPS], dtype=np.float64)
            alt_drop_lb = float(sum(w_med[i] * pd_cells[g]["alt"][0] for i, g in enumerate(PROBE_GROUPS) if g in pd_cells))
            lgb_drop_lb = float(sum(w_med[i] * pd_cells[g]["lgb"][0] for i, g in enumerate(PROBE_GROUPS) if g in pd_cells))
            prior_drop = {"lb_alt_drop": alt_drop_lb, "lb_lgb_drop": lgb_drop_lb, "by_stratum": pd_cells}

        zp_ci_ok = zp_contrast["delta_median_mix"]["ci"][0] >= cfg.zp_ci_floor
        gate3 = {
            "status": "pass" if zp_ci_ok else "fail",
            "checks": {"zp_median_mix_ci_floor": zp_ci_ok},
            "zp_ci_floor": float(cfg.zp_ci_floor),
            "primary": zp_contrast,
            "strata_bag": _paired_cell_summary(zp_draws_bag),
            "strata_cluster_equal": _paired_cell_summary(zp_draws_clu),
            "prior_drop": prior_drop,
        }

    if alt_swap is None or lgb_swap is None:
        gate4: dict = {"status": "skipped"}
        missing_gates.append("swapguard")
    else:
        alt_n_bags = int(alt_swap.get("n_bags", 0))
        lgb_n_bags = int(lgb_swap.get("n_bags", 0))
        non_empty_ok = (alt_n_bags > 0) and (lgb_n_bags > 0)
        mode_match_ok = alt_swap.get("mode") == lgb_swap.get("mode")
        alt_prr = float(alt_swap.get("perm_rr", float("nan")))
        lgb_prr = float(lgb_swap.get("perm_rr", float("nan")))
        alt_rho = float(alt_swap.get("median_rho", float("nan")))
        lgb_rho = float(lgb_swap.get("median_rho", float("nan")))
        prr_rel = max(cfg.swap_perm_rr_cap, lgb_prr + cfg.swap_perm_rr_slack) if np.isfinite(lgb_prr) else cfg.swap_perm_rr_cap
        prr_lim = min(cfg.swap_perm_rr_abs_max, prr_rel)
        rho_lim = max(cfg.swap_rho_cap, lgb_rho + cfg.swap_rho_slack) if np.isfinite(lgb_rho) else cfg.swap_rho_cap
        prr_ok = bool(np.isfinite(alt_prr) and alt_prr <= prr_lim)
        rho_ok = bool(np.isfinite(alt_rho) and alt_rho <= rho_lim)
        g4_checks = {
            "non_empty": non_empty_ok,
            "mode_match": mode_match_ok,
            "perm_rr_within_cap": prr_ok,
            "median_rho_within_cap": rho_ok,
        }
        gate4 = {
            "status": "pass" if all(g4_checks.values()) else "fail",
            "checks": g4_checks,
            "limits": {"perm_rr_limit": float(prr_lim), "median_rho_limit": float(rho_lim)},
            "alt": dict(alt_swap),
            "lgb": dict(lgb_swap),
        }

    if alt_component is None and lgb_component is None and serve_parity is None:
        gate5: dict = {"status": "skipped"}
        missing_gates.append("exposure_and_parity")
    else:
        g5_checks: dict[str, bool] = {}
        g5_missing: list[str] = []
        exposure_info: dict[str, dict] = {}
        if alt_component is not None or lgb_component is not None:
            if "mol_id" not in aligned.columns:
                raise ValueError("roster_annotated missing mol_id for exposure check")
            mol_ids = aligned["mol_id"].to_numpy()
            if isinstance(alt_component, Mapping) or isinstance(lgb_component, Mapping):
                if "fold" not in aligned.columns:
                    raise ValueError("roster_annotated missing fold for multi-fold exposure check")
                if aligned["fold"].is_null().any():
                    raise ValueError("roster_annotated contains null fold for multi-fold exposure check")
                fold_arr: np.ndarray | None = aligned["fold"].to_numpy().astype(np.int64)
            else:
                fold_arr = None
        else:
            mol_ids = np.zeros(0, dtype=np.int64)
            fold_arr = None
        for arm_name, comp in (("alt", alt_component), ("lgb", lgb_component)):
            if comp is None:
                sub = f"{arm_name}_component"
                g5_missing.append(sub)
                missing_gates.append(f"exposure_and_parity:{sub}")
                continue
            valid_ok, info = _eval_arm_exposure(arm_name, comp, mol_ids, fold_arr, relations, folds_table)
            exposure_info[arm_name] = info
            g5_checks[f"{arm_name}_exposure_valid"] = valid_ok
        parity_info = None
        if serve_parity is None:
            g5_missing.append("serve_parity")
            missing_gates.append("exposure_and_parity:serve_parity")
        else:
            parity_ok = bool(serve_parity.get("pass", False))
            g5_checks["serve_parity"] = parity_ok
            parity_info = dict(serve_parity)
        if not all(g5_checks.values()):
            g5_status = "fail"
        elif g5_missing:
            g5_status = "incomplete"
        else:
            g5_status = "pass"
        gate5 = {
            "status": g5_status,
            "checks": g5_checks,
            "missing": g5_missing,
            "exposure": exposure_info,
            "serve_parity": parity_info,
        }

    diagnostics: dict = {}
    if "alt_wf_rr" in aligned.columns and "lgb_wf_rr" in aligned.columns:
        wf_all = _paired_subset_metric(clusters, aligned["alt_wf_rr"].to_numpy().astype(np.float64), aligned["lgb_wf_rr"].to_numpy().astype(np.float64), draws=cfg.draws, seed=cfg.seed, groups=probe_groups)
        wf_nt = None
        if "alt_wf_nontrivial" in aligned.columns and "lgb_wf_nontrivial" in aligned.columns:
            nt_mask = aligned["alt_wf_nontrivial"].fill_null(False).to_numpy() & aligned["lgb_wf_nontrivial"].fill_null(False).to_numpy()
            if nt_mask.any():
                wf_nt = {
                    "wf_rr": _paired_subset_metric(clusters[nt_mask], aligned["alt_wf_rr"].to_numpy().astype(np.float64)[nt_mask], aligned["lgb_wf_rr"].to_numpy().astype(np.float64)[nt_mask], draws=cfg.draws, seed=cfg.seed, groups=probe_groups[nt_mask]),
                    "wf_top1": _paired_subset_metric(clusters[nt_mask], aligned["alt_wf_top1"].to_numpy().astype(np.float64)[nt_mask], aligned["lgb_wf_top1"].to_numpy().astype(np.float64)[nt_mask], draws=cfg.draws, seed=cfg.seed, groups=probe_groups[nt_mask]) if ("alt_wf_top1" in aligned.columns and "lgb_wf_top1" in aligned.columns) else None,
                }
        diagnostics["within_formula"] = {"all_listed": wf_all, "nontrivial": wf_nt}

    if "alt_xf_rr" in aligned.columns and "lgb_xf_rr" in aligned.columns:
        diagnostics["cross_formula"] = {
            "xf_rr": _paired_subset_metric(clusters, aligned["alt_xf_rr"].to_numpy().astype(np.float64), aligned["lgb_xf_rr"].to_numpy().astype(np.float64), draws=cfg.draws, seed=cfg.seed, groups=probe_groups),
            "xf_top1": _paired_subset_metric(clusters, aligned["alt_xf_top1"].to_numpy().astype(np.float64), aligned["lgb_xf_top1"].to_numpy().astype(np.float64), draws=cfg.draws, seed=cfg.seed, groups=probe_groups) if ("alt_xf_top1" in aligned.columns and "lgb_xf_top1" in aligned.columns) else None,
        }

    cal_diag: dict = {}
    for col in ("nll_cal", "nll_raw"):
        if f"alt_{col}" in aligned.columns and f"lgb_{col}" in aligned.columns:
            cal_diag[col] = _paired_subset_metric(clusters, aligned[f"alt_{col}"].to_numpy().astype(np.float64), aligned[f"lgb_{col}"].to_numpy().astype(np.float64), draws=cfg.draws, seed=cfg.seed, groups=probe_groups)
    if cal_diag:
        diagnostics["calibration"] = cal_diag

    if "absent" in aligned.columns and "alt_null_score" in aligned.columns and "lgb_null_score" in aligned.columns:
        abs_mask = aligned["absent"].cast(pl.Boolean).fill_null(False).to_numpy()
        alt_ns = aligned["alt_null_score"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        lgb_ns = aligned["lgb_null_score"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        alt_ok = np.isfinite(alt_ns)
        lgb_ok = np.isfinite(lgb_ns)
        diagnostics["absence_auroc"] = {
            "genuine_absent_vs_present": {
                "alt": safe_auc(alt_ns[abs_mask & alt_ok], alt_ns[(~abs_mask) & alt_ok]),
                "lgb": safe_auc(lgb_ns[abs_mask & lgb_ok], lgb_ns[(~abs_mask) & lgb_ok]),
                "n_absent": int(abs_mask.sum()),
                "n_present": int((~abs_mask).sum()),
            }
        }

    if "alt_c1_hit" in aligned.columns:
        c1_mask = aligned["alt_c1_hit"].cast(pl.Boolean).fill_null(False).to_numpy()
        present_mask = ~aligned["absent"].cast(pl.Boolean).fill_null(False).to_numpy() if "absent" in aligned.columns else np.ones(aligned.height, dtype=bool)
        c1_cells = np.where(c1_mask, "c1", "c2")
        if present_mask.any():
            c1_raw = bayesian_cluster_draws(clusters[present_mask], c1_cells[present_mask], {"alt": alt_rr[present_mask], "lgb": lgb_rr[present_mask]}, draws=cfg.draws, seed=cfg.seed)
            diagnostics["c1_vs_c2"] = _paired_cell_summary(c1_raw)

    c3_diag: dict = {}
    for arm in ("alt", "lgb"):
        if f"{arm}_c3_theft_r1" in aligned.columns:
            r1 = aligned[f"{arm}_c3_theft_r1"]
            valid_c3 = r1.is_not_null().to_numpy()
            if valid_c3.any():
                c3_diag[arm] = {
                    "bags": int(valid_c3.sum()),
                    "theft_r1_rate": float(r1.drop_nulls().mean()),
                    "theft_above_truth_rate": float(aligned[f"{arm}_c3_theft_above_truth"].drop_nulls().mean()) if f"{arm}_c3_theft_above_truth" in aligned.columns else None,
                    "mean_present_rr_delta": float(np.nanmean(aligned[f"{arm}_c3_present_rr_delta"].to_numpy().astype(np.float64)[valid_c3])) if f"{arm}_c3_present_rr_delta" in aligned.columns else None,
                }
    if c3_diag:
        diagnostics["c3_theft"] = c3_diag

    acq_diag: dict = {}
    for col in _ACQ_SLICE_COLS:
        if col in aligned.columns:
            vals = aligned[col].cast(pl.String).fill_null("null").to_numpy()
            acq_raw = bayesian_cluster_draws(clusters, vals, {"alt": alt_rr, "lgb": lgb_rr}, draws=cfg.draws, seed=cfg.seed)
            acq_diag[col] = _paired_cell_summary(acq_raw)
    if acq_diag:
        diagnostics["acquisition_slices"] = acq_diag

    gates = {
        "lb_posterior": gate1,
        "timstof_domain": gate2,
        "prior_cleared_zp": gate3,
        "swapguard": gate4,
        "exposure_and_parity": gate5,
    }
    statuses = {name: g["status"] for name, g in gates.items()}
    insufficient_gates = [name for name, st in statuses.items() if st == "insufficient_power"]
    if any(st == "fail" for st in statuses.values()):
        verdict = "FAIL"
    elif missing_gates or any(st in ("incomplete", "insufficient_power", "skipped") for st in statuses.values()):
        verdict = "INCOMPLETE"
    else:
        alt_col = gate5.get("exposure", {}).get("alt", {}).get("column")
        if alt_col == "exposed":
            verdict = "PASS_EXPOSED"
        elif alt_col == "clean":
            verdict = "PASS"
        else:
            verdict = "INCOMPLETE"

    return {
        "verdict": verdict,
        "gate_statuses": statuses,
        "missing_gates": missing_gates,
        "insufficient_power_gates": insufficient_gates,
        "bags": int(aligned.height),
        "clusters": int(draws_bag["clusters"]),
        "gates": gates,
        "diagnostics": diagnostics,
    }


def summary_table(report: dict) -> pl.DataFrame:
    rows: list[dict] = []
    g1 = report["gates"]["lb_posterior"]
    pm = g1["primary"]["delta_median_mix"]
    pj = g1["primary"]["delta_joint"]
    rows.append(
        {
            "section": "lb_posterior",
            "label": f"median_mix_n{g1['posterior']['public_size']}",
            "bags": report["bags"],
            "clusters": report["clusters"],
            "n_eff_clusters": None,
            "alt": pm["alt"][0],
            "lgb": pm["lgb"][0],
            "delta": pm["point"],
            "ci_lo": pm["ci"][0],
            "ci_hi": pm["ci"][1],
            "p_better": pm["p_better"],
        }
    )
    rows.append(
        {
            "section": "lb_posterior",
            "label": f"joint_n{g1['posterior']['public_size']}",
            "bags": report["bags"],
            "clusters": report["clusters"],
            "n_eff_clusters": None,
            "alt": pj["alt_point"],
            "lgb": pj["lgb_point"],
            "delta": pj["point"],
            "ci_lo": pj["ci"][0],
            "ci_hi": pj["ci"][1],
            "p_better": pj["p_better"],
        }
    )
    for section, mapping in (("stratum_bag", g1["strata_bag"]), ("stratum_clu", g1["strata_cluster_equal"])):
        for label, info in mapping.items():
            rows.append(
                {
                    "section": section,
                    "label": label,
                    "bags": info["bags"],
                    "clusters": info["clusters"],
                    "n_eff_clusters": info["n_eff_clusters"],
                    "alt": info["alt"][0],
                    "lgb": info["lgb"][0],
                    "delta": info["delta"][0],
                    "ci_lo": info["delta"][1],
                    "ci_hi": info["delta"][2],
                    "p_better": info["p_better"],
                }
            )
    g2 = report["gates"]["timstof_domain"]
    for label, info in g2.get("strata_bag", {}).items():
        rows.append(
            {
                "section": "timstof",
                "label": label,
                "bags": info["bags"],
                "clusters": info["clusters"],
                "n_eff_clusters": info["n_eff_clusters"],
                "alt": info["alt"][0],
                "lgb": info["lgb"][0],
                "delta": info["delta"][0],
                "ci_lo": info["delta"][1],
                "ci_hi": info["delta"][2],
                "p_better": info["p_better"],
            }
        )
    g3 = report["gates"]["prior_cleared_zp"]
    if g3.get("status") != "skipped":
        zm = g3["primary"]["delta_median_mix"]
        rows.append(
            {
                "section": "zp_posterior",
                "label": "zp_median_mix",
                "bags": None,
                "clusters": None,
                "n_eff_clusters": None,
                "alt": zm["alt"][0],
                "lgb": zm["lgb"][0],
                "delta": zm["point"],
                "ci_lo": zm["ci"][0],
                "ci_hi": zm["ci"][1],
                "p_better": zm["p_better"],
            }
        )
    return pl.DataFrame(rows)
