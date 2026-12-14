from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "casmi.slate_reranker.v1"
MAX_ALPHA_PRIOR = 0.35
VALID_MODES: tuple[str, ...] = ("linear", "lgb_resid", "mlp_resid")

CTX_KEYS: tuple[str, ...] = (
    "n_scans",
    "n_iso_scans",
    "multi_pol",
    "mean_n_peaks",
    "has_ce",
    "has_obs_iso",
    "query_mass",
    "n_window_cands",
)

FEATURE_NAMES: tuple[str, ...] = (
    "s1",
    "cross",
    "bag",
    "ll_gen",
    "r_bilat",
    "r_slate",
    "iso_sum",
    "explained",
    "an",
    "an_tan",
    "iso_valid",
    "ll_obs",
    "ll_miss",
    "w_matched_frag",
    "abs_ppm",
    "an_max_sim_joint",
    "an_n_nbs_log",
    "bag_gap",
    "bag_z",
    "bag_top2_margin",
    "s1_gap",
    "s1_z",
    "ll_gen_gap",
    "ll_gen_z",
    "ll_gen_top2_margin",
    "r_bilat_gap",
    "r_bilat_z",
    "r_slate_gap",
    "r_slate_z",
    "iso_sum_gap",
    "iso_sum_z",
    "iso_sum_top2_margin",
    "explained_gap",
    "explained_z",
    "an_gap",
    "an_z",
    "an_top2_margin",
    "an_tan_gap",
    "an_tan_z",
    "log_n_same_formula",
    "bag_fgap",
    "bag_fmax_gap",
    "bag_fz",
    "bag_frank_pct",
    "iso_sum_fgap",
    "iso_sum_fmax_gap",
    "iso_sum_fz",
    "iso_sum_frank_pct",
    "ll_gen_fgap",
    "ll_gen_fmax_gap",
    "ll_gen_fz",
    "ll_gen_frank_pct",
    "an_fgap",
    "an_fmax_gap",
    "an_fz",
    "an_frank_pct",
    "min_z_bag_iso",
    "abs_diff_z_bag_iso",
    "z_ll_minus_slate",
    "min_z_all3",
    "bag_x_iso_z",
    "ctx_n_scans",
    "ctx_n_iso_scans",
    "ctx_multi_pol",
    "ctx_mean_n_peaks",
    "ctx_has_ce",
    "ctx_has_obs_iso",
    "ctx_query_mass",
    "ctx_n_window_cands",
    "slate_log_n_cands",
)

FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

_MONOTONE_POS: frozenset[str] = frozenset(
    {
        "s1",
        "cross",
        "bag",
        "ll_gen",
        "r_bilat",
        "r_slate",
        "iso_sum",
        "explained",
        "an",
        "an_tan",
        "bag_gap",
        "bag_z",
        "bag_top2_margin",
        "ll_gen_gap",
        "ll_gen_z",
        "ll_gen_top2_margin",
        "iso_sum_gap",
        "iso_sum_z",
        "iso_sum_top2_margin",
        "an_gap",
        "an_z",
        "an_top2_margin",
        "min_z_bag_iso",
    }
)

MONOTONE_CONSTRAINTS: tuple[int, ...] = tuple(1 if name in _MONOTONE_POS else 0 for name in FEATURE_NAMES)


def _to_clean_1d(arr: object, n: int, default: float = 0.0) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if arr is None:
        return np.full(n, float(default), dtype=np.float64)
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(out) != n:
        if len(out) == 0:
            return np.full(n, float(default), dtype=np.float64)
        padded = np.full(n, float(default), dtype=np.float64)
        m = min(len(out), n)
        padded[:m] = out[:m]
        out = padded
    else:
        out = out.copy()
    bad = ~np.isfinite(out)
    if np.any(bad):
        out[bad] = float(default)
    return out


def _safe_ctx_float(ctx: Mapping[str, float | int | bool] | None, key: str, default: float = 0.0) -> float:
    if ctx is None:
        return float(default)
    val = ctx.get(key)
    if val is None:
        return float(default)
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _slate_stats(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(v)
    if n <= 1:
        z = np.zeros(n, dtype=np.float64)
        return z, z.copy(), z.copy()
    v_max = float(np.max(v))
    gap = v - v_max
    mu = float(np.mean(v))
    sd = float(np.std(v))
    z_sc = (v - mu) / sd if sd > 1e-6 else np.zeros(n, dtype=np.float64)
    top1_i = int(np.argmax(v))
    top2_vals = np.partition(v, -2)[-2:]
    v_second = float(min(top2_vals[0], top2_vals[1]))
    top2_m = gap.copy()
    top2_m[top1_i] = v[top1_i] - v_second
    return gap, z_sc, top2_m


def _formula_stats(
    v: np.ndarray,
    groups: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(v)
    fgap = np.zeros(n, dtype=np.float64)
    fmax_gap = np.zeros(n, dtype=np.float64)
    fz = np.zeros(n, dtype=np.float64)
    frank_pct = np.zeros(n, dtype=np.float64)
    if n == 0 or not groups:
        return fgap, fmax_gap, fz, frank_pct
    global_max = float(np.max(v))
    for g in groups:
        m = len(g)
        if m == 0:
            continue
        gv = v[g]
        g_max = float(np.max(gv))
        fmax_gap[g] = g_max - global_max
        if m >= 2:
            fgap[g] = gv - g_max
            g_mu = float(np.mean(gv))
            g_sd = float(np.std(gv))
            if g_sd > 1e-6:
                fz[g] = (gv - g_mu) / g_sd
            ord_desc = np.argsort(-gv, kind="stable")
            ranks = np.empty(m, dtype=np.float64)
            ranks[ord_desc] = np.arange(m, dtype=np.float64)
            frank_pct[g] = 1.0 - ranks / float(m - 1)
    return fgap, fmax_gap, fz, frank_pct


@dataclass(frozen=True)
class SlateFeatures:
    feature_names: tuple[str, ...]
    X_spec: np.ndarray
    prior_u: np.ndarray
    rep_indices: np.ndarray
    inv_map: np.ndarray
    unique_keys: tuple[str, ...]
    n_orig: int


def extract_slate_features(
    cat_keys: Sequence[str],
    s1: np.ndarray,
    cross: np.ndarray,
    ll_gen: np.ndarray,
    r_bilat: np.ndarray,
    r_slate: np.ndarray,
    explained: np.ndarray,
    an: np.ndarray,
    an_tan: np.ndarray,
    prior: np.ndarray,
    *,
    iso_valid: np.ndarray | None = None,
    ll_obs: np.ndarray | None = None,
    ll_miss: np.ndarray | None = None,
    w_matched_frag: np.ndarray | None = None,
    ppm_err: np.ndarray | None = None,
    formula_id: Sequence[str | int | None] | np.ndarray | None = None,
    an_max_sim_joint: np.ndarray | None = None,
    an_n_nbs: np.ndarray | None = None,
    ctx: Mapping[str, float | int | bool] | None = None,
    has_iso: bool | None = None,
) -> SlateFeatures:
    n = len(cat_keys)
    n_feat = len(FEATURE_NAMES)
    if n == 0:
        return SlateFeatures(
            feature_names=FEATURE_NAMES,
            X_spec=np.zeros((0, n_feat), dtype=np.float64),
            prior_u=np.zeros(0, dtype=np.float64),
            rep_indices=np.zeros(0, dtype=np.int64),
            inv_map=np.zeros(0, dtype=np.int64),
            unique_keys=(),
            n_orig=0,
        )

    s1_a = _to_clean_1d(s1, n, 0.0)
    cross_a = _to_clean_1d(cross, n, 0.0)
    ll_gen_a = _to_clean_1d(ll_gen, n, 0.0)
    r_bilat_a = _to_clean_1d(r_bilat, n, 0.0)
    r_slate_a = _to_clean_1d(r_slate, n, 0.0)
    explained_a = _to_clean_1d(explained, n, 0.0)
    an_a = _to_clean_1d(an, n, 0.0)
    an_tan_a = _to_clean_1d(an_tan, n, 0.0)
    prior_a = _to_clean_1d(prior, n, 0.0)

    if iso_valid is None:
        iso_v_default = 0.0 if (has_iso is False) else 1.0
        iso_valid_a = np.full(n, iso_v_default, dtype=np.float64)
    else:
        iso_valid_a = np.clip(_to_clean_1d(iso_valid, n, 1.0), 0.0, 1.0)
        if has_iso is False:
            iso_valid_a = np.zeros(n, dtype=np.float64)

    ll_obs_a = _to_clean_1d(ll_obs, n, 0.0)
    ll_miss_a = _to_clean_1d(ll_miss, n, 0.0)
    w_matched_a = _to_clean_1d(w_matched_frag, n, 0.0)
    ppm_a = _to_clean_1d(ppm_err, n, 0.0)
    an_max_sim_a = _to_clean_1d(an_max_sim_joint, n, 0.0)
    an_n_nbs_a = _to_clean_1d(an_n_nbs, n, 0.0)

    prelim = (
        0.25 * (s1_a + cross_a)
        + iso_valid_a * (ll_gen_a + r_bilat_a + r_slate_a)
        + 6.0 * an_a
    )

    key_to_u: dict[str, int] = {}
    unique_keys_l: list[str] = []
    rep_list: list[int] = []
    rep_prelim: list[float] = []
    inv_map = np.full(n, -1, dtype=np.int64)

    for j in range(n):
        raw_k = cat_keys[j]
        k = "" if raw_k is None else str(raw_k)
        if not k:
            continue
        p_j = float(prelim[j])
        u = key_to_u.get(k)
        if u is None:
            u = len(unique_keys_l)
            key_to_u[k] = u
            unique_keys_l.append(k)
            rep_list.append(j)
            rep_prelim.append(p_j)
        elif p_j > rep_prelim[u]:
            rep_list[u] = j
            rep_prelim[u] = p_j
        inv_map[j] = u

    rep_idx = np.asarray(rep_list, dtype=np.int64)
    u_len = len(rep_idx)
    if u_len == 0:
        return SlateFeatures(
            feature_names=FEATURE_NAMES,
            X_spec=np.zeros((0, n_feat), dtype=np.float64),
            prior_u=np.zeros(0, dtype=np.float64),
            rep_indices=rep_idx,
            inv_map=inv_map,
            unique_keys=(),
            n_orig=n,
        )

    s1_u = s1_a[rep_idx]
    cross_u = cross_a[rep_idx]
    bag_u = s1_u + cross_u
    iso_v_u = iso_valid_a[rep_idx]
    ll_gen_u = iso_v_u * ll_gen_a[rep_idx]
    r_bilat_u = iso_v_u * r_bilat_a[rep_idx]
    r_slate_u = iso_v_u * r_slate_a[rep_idx]
    iso_sum_u = ll_gen_u + r_bilat_u + r_slate_u
    explained_u = iso_v_u * np.clip(explained_a[rep_idx], 0.0, 1.0)
    an_u = an_a[rep_idx]
    an_tan_u = an_tan_a[rep_idx]
    prior_u = prior_a[rep_idx]
    ll_obs_u = iso_v_u * ll_obs_a[rep_idx]
    ll_miss_u = iso_v_u * ll_miss_a[rep_idx]
    w_matched_u = iso_v_u * w_matched_a[rep_idx]
    abs_ppm_u = np.clip(np.abs(ppm_a[rep_idx]), 0.0, 100.0)
    an_max_sim_u = an_max_sim_a[rep_idx]
    an_n_nbs_log_u = np.log1p(np.maximum(an_n_nbs_a[rep_idx], 0.0))

    bag_gap, bag_z, bag_top2 = _slate_stats(bag_u)
    s1_gap, s1_z, _ = _slate_stats(s1_u)
    ll_gap, ll_z, ll_top2 = _slate_stats(ll_gen_u)
    bil_gap, bil_z, _ = _slate_stats(r_bilat_u)
    sl_gap, sl_z, _ = _slate_stats(r_slate_u)
    iso_gap, iso_z, iso_top2 = _slate_stats(iso_sum_u)
    exp_gap, exp_z, _ = _slate_stats(explained_u)
    an_gap, an_z, an_top2 = _slate_stats(an_u)
    tan_gap, tan_z, _ = _slate_stats(an_tan_u)

    log_n_same_f = np.zeros(u_len, dtype=np.float64)
    f_groups: list[np.ndarray] = []
    if formula_id is not None and len(formula_id) == n:
        by_f: dict[str, list[int]] = {}
        for u_pos, orig_j in enumerate(rep_idx.tolist()):
            fv = formula_id[orig_j]
            if fv is None:
                continue
            fs = str(fv).strip()
            if not fs:
                continue
            by_f.setdefault(fs, []).append(u_pos)
        if by_f:
            for idxs in by_f.values():
                arr_g = np.asarray(idxs, dtype=np.int64)
                f_groups.append(arr_g)
                log_n_same_f[arr_g] = math.log1p(float(len(idxs) - 1))

    bag_fgap, bag_fmax_gap, bag_fz, bag_frank = _formula_stats(bag_u, f_groups)
    iso_fgap, iso_fmax_gap, iso_fz, iso_frank = _formula_stats(iso_sum_u, f_groups)
    ll_fgap, ll_fmax_gap, ll_fz, ll_frank = _formula_stats(ll_gen_u, f_groups)
    an_fgap, an_fmax_gap, an_fz, an_frank = _formula_stats(an_u, f_groups)

    min_z_bag_iso = np.minimum(bag_z, iso_z)
    abs_diff_z_bag_iso = np.abs(bag_z - iso_z)
    z_ll_minus_slate = ll_z - sl_z
    has_an_active = bool(np.any(an_u != 0.0))
    min_z_all3 = np.minimum(min_z_bag_iso, an_z) if has_an_active else min_z_bag_iso
    bag_x_iso_z = np.clip(bag_z, -5.0, 5.0) * np.clip(iso_z, -5.0, 5.0)

    c_n_scans = math.log1p(max(_safe_ctx_float(ctx, "n_scans", 0.0), 0.0))
    c_n_iso_scans = math.log1p(max(_safe_ctx_float(ctx, "n_iso_scans", 0.0), 0.0))
    c_multi_pol = 1.0 if _safe_ctx_float(ctx, "multi_pol", 0.0) > 0.0 else 0.0
    c_mean_peaks = math.log1p(max(_safe_ctx_float(ctx, "mean_n_peaks", 0.0), 0.0))
    c_has_ce = 1.0 if _safe_ctx_float(ctx, "has_ce", 0.0) > 0.0 else 0.0
    c_has_obs_iso = 1.0 if _safe_ctx_float(ctx, "has_obs_iso", 0.0) > 0.0 else 0.0
    raw_mass = _safe_ctx_float(ctx, "query_mass", 0.0)
    c_query_mass = float(np.clip(raw_mass / 1000.0, 0.0, 2.0)) if raw_mass > 0.0 else 0.0
    c_n_win = math.log1p(max(_safe_ctx_float(ctx, "n_window_cands", 0.0), 0.0))
    c_slate_n = math.log1p(float(u_len))

    X = np.empty((u_len, n_feat), dtype=np.float64)
    X[:, 0] = s1_u
    X[:, 1] = cross_u
    X[:, 2] = bag_u
    X[:, 3] = ll_gen_u
    X[:, 4] = r_bilat_u
    X[:, 5] = r_slate_u
    X[:, 6] = iso_sum_u
    X[:, 7] = explained_u
    X[:, 8] = an_u
    X[:, 9] = an_tan_u
    X[:, 10] = iso_v_u
    X[:, 11] = ll_obs_u
    X[:, 12] = ll_miss_u
    X[:, 13] = w_matched_u
    X[:, 14] = abs_ppm_u
    X[:, 15] = an_max_sim_u
    X[:, 16] = an_n_nbs_log_u
    X[:, 17] = bag_gap
    X[:, 18] = bag_z
    X[:, 19] = bag_top2
    X[:, 20] = s1_gap
    X[:, 21] = s1_z
    X[:, 22] = ll_gap
    X[:, 23] = ll_z
    X[:, 24] = ll_top2
    X[:, 25] = bil_gap
    X[:, 26] = bil_z
    X[:, 27] = sl_gap
    X[:, 28] = sl_z
    X[:, 29] = iso_gap
    X[:, 30] = iso_z
    X[:, 31] = iso_top2
    X[:, 32] = exp_gap
    X[:, 33] = exp_z
    X[:, 34] = an_gap
    X[:, 35] = an_z
    X[:, 36] = an_top2
    X[:, 37] = tan_gap
    X[:, 38] = tan_z
    X[:, 39] = log_n_same_f
    X[:, 40] = bag_fgap
    X[:, 41] = bag_fmax_gap
    X[:, 42] = bag_fz
    X[:, 43] = bag_frank
    X[:, 44] = iso_fgap
    X[:, 45] = iso_fmax_gap
    X[:, 46] = iso_fz
    X[:, 47] = iso_frank
    X[:, 48] = ll_fgap
    X[:, 49] = ll_fmax_gap
    X[:, 50] = ll_fz
    X[:, 51] = ll_frank
    X[:, 52] = an_fgap
    X[:, 53] = an_fmax_gap
    X[:, 54] = an_fz
    X[:, 55] = an_frank
    X[:, 56] = min_z_bag_iso
    X[:, 57] = abs_diff_z_bag_iso
    X[:, 58] = z_ll_minus_slate
    X[:, 59] = min_z_all3
    X[:, 60] = bag_x_iso_z
    X[:, 61] = c_n_scans
    X[:, 62] = c_n_iso_scans
    X[:, 63] = c_multi_pol
    X[:, 64] = c_mean_peaks
    X[:, 65] = c_has_ce
    X[:, 66] = c_has_obs_iso
    X[:, 67] = c_query_mass
    X[:, 68] = c_n_win
    X[:, 69] = c_slate_n

    bad_x = ~np.isfinite(X)
    if np.any(bad_x):
        X[bad_x] = 0.0

    return SlateFeatures(
        feature_names=FEATURE_NAMES,
        X_spec=X,
        prior_u=prior_u,
        rep_indices=rep_idx,
        inv_map=inv_map,
        unique_keys=tuple(unique_keys_l),
        n_orig=n,
    )


@dataclass(frozen=True)
class LinearParams:
    w_s1: float = 0.25
    w_cross: float = 0.25
    w_ll_gen: float = 1.0
    w_r_bilat: float = 1.0
    w_r_slate: float = 1.0
    w_explained: float = 0.0
    w_an: float = 6.0
    w_an_tan: float = 0.0
    w_ll_obs: float = 0.0
    w_ll_miss: float = 0.0
    w_matched_frag: float = 0.0
    w_abs_ppm: float = 0.0
    w_an_max_sim: float = 0.0
    w_bag_fgap: float = 0.0
    w_iso_fgap: float = 0.0
    w_ll_fgap: float = 0.0
    w_an_fgap: float = 0.0
    w_min_z_bag_iso: float = 0.0
    w_abs_diff_z: float = 0.0
    c_bag_multi_pol: float = 0.0
    c_bag_peaks: float = 0.0
    c_bag_mass: float = 0.0
    c_iso_scans: float = 0.0
    c_iso_ce: float = 0.0
    c_iso_peaks: float = 0.0
    c_iso_obs: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LinearParams:
        valid = set(cls.__dataclass_fields__.keys())
        kw = {k: float(v) for k, v in data.items() if k in valid and v is not None}
        return cls(**kw)


def eval_linear_spec(X_spec: np.ndarray, lp: LinearParams) -> np.ndarray:
    if X_spec.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    bag_ctx = (
        lp.c_bag_multi_pol * X_spec[:, FEATURE_INDEX["ctx_multi_pol"]]
        + lp.c_bag_peaks * X_spec[:, FEATURE_INDEX["ctx_mean_n_peaks"]]
        + lp.c_bag_mass * X_spec[:, FEATURE_INDEX["ctx_query_mass"]]
    )
    iso_ctx = (
        lp.c_iso_scans * X_spec[:, FEATURE_INDEX["ctx_n_iso_scans"]]
        + lp.c_iso_ce * X_spec[:, FEATURE_INDEX["ctx_has_ce"]]
        + lp.c_iso_peaks * X_spec[:, FEATURE_INDEX["ctx_mean_n_peaks"]]
        + lp.c_iso_obs * X_spec[:, FEATURE_INDEX["ctx_has_obs_iso"]]
    )
    scale_bag = np.exp(np.clip(bag_ctx, -0.5, 0.5))
    scale_iso = np.exp(np.clip(iso_ctx, -0.5, 0.5))

    bag_term = lp.w_s1 * X_spec[:, 0] + lp.w_cross * X_spec[:, 1]
    iso_term = (
        lp.w_ll_gen * X_spec[:, 3]
        + lp.w_r_bilat * X_spec[:, 4]
        + lp.w_r_slate * X_spec[:, 5]
        + lp.w_explained * X_spec[:, 7]
    )
    out = (
        scale_bag * bag_term
        + scale_iso * iso_term
        + lp.w_an * X_spec[:, 8]
        + lp.w_an_tan * X_spec[:, 9]
        + lp.w_ll_obs * X_spec[:, 11]
        + lp.w_ll_miss * X_spec[:, 12]
        + lp.w_matched_frag * X_spec[:, 13]
        + lp.w_abs_ppm * X_spec[:, 14]
        + lp.w_an_max_sim * X_spec[:, 15]
        + lp.w_bag_fgap * X_spec[:, FEATURE_INDEX["bag_fgap"]]
        + lp.w_iso_fgap * X_spec[:, FEATURE_INDEX["iso_sum_fgap"]]
        + lp.w_ll_fgap * X_spec[:, FEATURE_INDEX["ll_gen_fgap"]]
        + lp.w_an_fgap * X_spec[:, FEATURE_INDEX["an_fgap"]]
        + lp.w_min_z_bag_iso * X_spec[:, FEATURE_INDEX["min_z_bag_iso"]]
        + lp.w_abs_diff_z * X_spec[:, FEATURE_INDEX["abs_diff_z_bag_iso"]]
    )
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class MlpResidParams:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    w1: tuple[tuple[float, ...], ...]
    b1: tuple[float, ...]
    w2: tuple[float, ...]
    b2: float = 0.0
    resid_cap: float = 2.0

    def predict(self, X_spec: np.ndarray) -> np.ndarray:
        if X_spec.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        mean_a = np.asarray(self.mean, dtype=np.float64)
        scale_a = np.where(np.asarray(self.scale, dtype=np.float64) > 1e-6, np.asarray(self.scale, dtype=np.float64), 1.0)
        w1_a = np.asarray(self.w1, dtype=np.float64)
        b1_a = np.asarray(self.b1, dtype=np.float64)
        w2_a = np.asarray(self.w2, dtype=np.float64)
        z = np.clip((X_spec - mean_a) / scale_a, -8.0, 8.0)
        h = np.tanh(z @ w1_a.T + b1_a)
        raw = h @ w2_a + float(self.b2)
        cap = max(float(self.resid_cap), 1e-6)
        return cap * np.tanh(raw / cap)

    def to_dict(self) -> dict[str, object]:
        return {
            "mean": [float(v) for v in self.mean],
            "scale": [float(v) for v in self.scale],
            "w1": [[float(x) for x in row] for row in self.w1],
            "b1": [float(v) for v in self.b1],
            "w2": [float(v) for v in self.w2],
            "b2": float(self.b2),
            "resid_cap": float(self.resid_cap),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MlpResidParams:
        return cls(
            mean=tuple(float(v) for v in data["mean"]),
            scale=tuple(float(v) for v in data["scale"]),
            w1=tuple(tuple(float(x) for x in row) for row in data["w1"]),
            b1=tuple(float(v) for v in data["b1"]),
            w2=tuple(float(v) for v in data["w2"]),
            b2=float(data.get("b2", 0.0)),
            resid_cap=float(data.get("resid_cap", 2.0)),
        )


def compute_spec_margin(s_spec: np.ndarray) -> float:
    if len(s_spec) < 2:
        return 0.0
    fin = s_spec[np.isfinite(s_spec)]
    if len(fin) < 2:
        return 0.0
    top2 = np.partition(fin, -2)[-2:]
    margin = float(max(top2[0], top2[1]) - min(top2[0], top2[1]))
    return margin if (math.isfinite(margin) and margin > 0.0) else 0.0


def apply_damped_prior(
    s_spec: np.ndarray,
    prior_u: np.ndarray,
    *,
    alpha_prior: float,
    prior_margin_scale: float,
    temperature: float = 1.0,
) -> np.ndarray:
    if len(s_spec) == 0:
        return np.zeros(0, dtype=np.float64)
    ap = min(max(float(alpha_prior), 0.0), MAX_ALPHA_PRIOR)
    pms = max(float(prior_margin_scale), 0.0)
    temp = max(float(temperature), 1e-6)
    if ap > 0.0:
        spec_margin = compute_spec_margin(s_spec)
        alpha_eff = ap / (1.0 + pms * max(0.0, spec_margin))
        out = s_spec + alpha_eff * prior_u
    else:
        out = s_spec
    return out / temp


def map_unique_to_original(unique_scores: np.ndarray, inv_map: np.ndarray) -> np.ndarray:
    n_orig = len(inv_map)
    if n_orig == 0:
        return np.zeros(0, dtype=np.float64)
    if len(unique_scores) == 0:
        return np.zeros(n_orig, dtype=np.float64)
    floor = float(np.min(unique_scores)) - 10.0
    safe_idx = np.maximum(inv_map, 0)
    return np.where(inv_map >= 0, unique_scores[safe_idx], floor).astype(np.float64, copy=False)


@dataclass
class SlateReranker:
    mode: str = "linear"
    linear: LinearParams = field(default_factory=LinearParams)
    alpha_prior: float = 0.15
    prior_margin_scale: float = 0.0
    temperature: float = 1.0
    mlp: MlpResidParams | None = None
    lgb_model_file: str | None = None
    schema: str = SCHEMA
    feature_names: tuple[str, ...] = FEATURE_NAMES
    lgb_booster: object | None = field(default=None, repr=False, compare=False)
    _mlp_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"unsupported mode {self.mode!r}; expected one of {VALID_MODES}")
        if not math.isfinite(float(self.alpha_prior)):
            raise ValueError(f"alpha_prior must be finite, got {self.alpha_prior!r}")
        if float(self.alpha_prior) < 0.0 or float(self.alpha_prior) > MAX_ALPHA_PRIOR + 1e-12:
            raise ValueError(f"alpha_prior must be in [0, {MAX_ALPHA_PRIOR}], got {self.alpha_prior!r}")
        self.alpha_prior = min(max(float(self.alpha_prior), 0.0), MAX_ALPHA_PRIOR)
        self.prior_margin_scale = max(float(self.prior_margin_scale), 0.0)
        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature!r}")
        self.temperature = float(self.temperature)
        self.feature_names = tuple(self.feature_names)
        if self.feature_names != FEATURE_NAMES:
            raise ValueError("SlateReranker feature_names mismatch against FEATURE_NAMES")
        if self.mode == "mlp_resid" and self.mlp is not None:
            mean_a = np.asarray(self.mlp.mean, dtype=np.float64)
            raw_sc = np.asarray(self.mlp.scale, dtype=np.float64)
            scale_a = np.where(raw_sc > 1e-6, raw_sc, 1.0)
            w1_t = np.ascontiguousarray(np.asarray(self.mlp.w1, dtype=np.float64).T)
            b1_a = np.asarray(self.mlp.b1, dtype=np.float64)
            w2_a = np.asarray(self.mlp.w2, dtype=np.float64)
            self._mlp_cache = (
                mean_a,
                scale_a,
                w1_t,
                b1_a,
                w2_a,
                float(self.mlp.b2),
                max(float(self.mlp.resid_cap), 1e-6),
            )

    def _predict_mlp(self, X_spec: np.ndarray) -> np.ndarray:
        if X_spec.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        if self._mlp_cache is not None:
            mean_a, scale_a, w1_t, b1_a, w2_a, b2, cap = self._mlp_cache
            z = np.clip((X_spec - mean_a) / scale_a, -8.0, 8.0)
            h = np.tanh(z @ w1_t + b1_a)
            raw = h @ w2_a + b2
            return cap * np.tanh(raw / cap)
        if self.mlp is None:
            return np.zeros(X_spec.shape[0], dtype=np.float64)
        return self.mlp.predict(X_spec)

    def _predict_lgb(self, X_spec: np.ndarray) -> np.ndarray:
        if X_spec.shape[0] == 0 or self.lgb_booster is None:
            return np.zeros(X_spec.shape[0], dtype=np.float64)
        pred = self.lgb_booster.predict(X_spec, num_threads=1)
        return np.asarray(pred, dtype=np.float64).reshape(-1)

    def compute_spec_scores(self, feats: SlateFeatures) -> np.ndarray:
        s_opt1 = eval_linear_spec(feats.X_spec, self.linear)
        if self.mode == "linear":
            return s_opt1
        if self.mode == "lgb_resid":
            return s_opt1 + self._predict_lgb(feats.X_spec)
        if self.mode == "mlp_resid":
            return s_opt1 + self._predict_mlp(feats.X_spec)
        raise ValueError(f"unsupported mode {self.mode!r}")

    def score_features(self, feats: SlateFeatures) -> np.ndarray:
        if feats.n_orig == 0:
            return np.zeros(0, dtype=np.float64)
        if feats.X_spec.shape[0] == 0:
            return np.zeros(feats.n_orig, dtype=np.float64)
        s_spec = self.compute_spec_scores(feats)
        u_scores = apply_damped_prior(
            s_spec,
            feats.prior_u,
            alpha_prior=self.alpha_prior,
            prior_margin_scale=self.prior_margin_scale,
            temperature=self.temperature,
        )
        return map_unique_to_original(u_scores, feats.inv_map)

    def score(
        self,
        cat_keys: Sequence[str],
        s1: np.ndarray,
        cross: np.ndarray,
        ll_gen: np.ndarray,
        r_bilat: np.ndarray,
        r_slate: np.ndarray,
        explained: np.ndarray,
        an: np.ndarray,
        an_tan: np.ndarray,
        prior: np.ndarray,
        *,
        iso_valid: np.ndarray | None = None,
        ll_obs: np.ndarray | None = None,
        ll_miss: np.ndarray | None = None,
        w_matched_frag: np.ndarray | None = None,
        ppm_err: np.ndarray | None = None,
        formula_id: Sequence[str | int | None] | np.ndarray | None = None,
        an_max_sim_joint: np.ndarray | None = None,
        an_n_nbs: np.ndarray | None = None,
        ctx: Mapping[str, float | int | bool] | None = None,
        has_iso: bool | None = None,
    ) -> np.ndarray:
        feats = extract_slate_features(
            cat_keys,
            s1,
            cross,
            ll_gen,
            r_bilat,
            r_slate,
            explained,
            an,
            an_tan,
            prior,
            iso_valid=iso_valid,
            ll_obs=ll_obs,
            ll_miss=ll_miss,
            w_matched_frag=w_matched_frag,
            ppm_err=ppm_err,
            formula_id=formula_id,
            an_max_sim_joint=an_max_sim_joint,
            an_n_nbs=an_n_nbs,
            ctx=ctx,
            has_iso=has_iso,
        )
        return self.score_features(feats)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": self.schema,
            "mode": self.mode,
            "feature_names": list(self.feature_names),
            "linear": self.linear.to_dict(),
            "alpha_prior": float(self.alpha_prior),
            "prior_margin_scale": float(self.prior_margin_scale),
            "temperature": float(self.temperature),
        }
        if self.mode == "mlp_resid" and self.mlp is not None:
            payload["mlp"] = self.mlp.to_dict()
        if self.mode == "lgb_resid" and self.lgb_model_file is not None:
            payload["lgb_model_file"] = str(self.lgb_model_file)
        return payload

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lgb_file = self.lgb_model_file
        if self.mode == "lgb_resid":
            if self.lgb_booster is None:
                raise ValueError("lgb_resid mode requires lgb_booster to save")
            lgb_name = f"{p.stem}.lgb"
            lgb_path = p.parent / lgb_name
            self.lgb_booster.save_model(str(lgb_path))
            lgb_file = lgb_name
            self.lgb_model_file = lgb_file
        payload = self.to_dict()
        if lgb_file is not None and self.mode == "lgb_resid":
            payload["lgb_model_file"] = lgb_file
        p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> SlateReranker:
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        schema = str(raw.get("schema") or "")
        if schema != SCHEMA:
            raise ValueError(f"unsupported SlateReranker schema {schema!r}; expected {SCHEMA!r}")
        mode = str(raw["mode"])
        linear = LinearParams.from_dict(raw.get("linear", {}))
        mlp = MlpResidParams.from_dict(raw["mlp"]) if (mode == "mlp_resid" and raw.get("mlp") is not None) else None
        lgb_file = str(raw["lgb_model_file"]) if raw.get("lgb_model_file") else None
        lgb_booster = None
        if mode == "lgb_resid":
            if not lgb_file:
                raise ValueError("lgb_resid artifact missing lgb_model_file")
            lgb_path = p.parent / lgb_file
            if not lgb_path.is_file():
                raise FileNotFoundError(f"missing sibling LightGBM model file: {lgb_path}")
            import lightgbm as lgb

            lgb_booster = lgb.Booster(model_file=str(lgb_path))
        return cls(
            mode=mode,
            linear=linear,
            alpha_prior=float(raw.get("alpha_prior", 0.15)),
            prior_margin_scale=float(raw.get("prior_margin_scale", 0.0)),
            temperature=float(raw.get("temperature", 1.0)),
            mlp=mlp,
            lgb_model_file=lgb_file,
            schema=schema,
            feature_names=tuple(raw.get("feature_names", FEATURE_NAMES)),
            lgb_booster=lgb_booster,
        )
