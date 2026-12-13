from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import linprog, minimize

from casmi.pipeline.crossfit import catalogue, panel, roster

STRATA = (
    "c1_np",
    "c1_other",
    "c2_np_highlit",
    "c2_np_lowlit",
    "c2_np_not_pc",
    "c2_other_highlit",
    "c2_other_lowlit",
    "c3_absent",
)
STRATUM_IDX = {name: i for i, name in enumerate(STRATA)}
LOWLIT_THRESHOLD = 10.5
SEED = 20261212
DEFAULT_SLACK = 0.015
DEFAULT_RIDGE = 1e-4
LB_NOISE = 0.025


@dataclass(frozen=True)
class LinearConstraints:
    g: np.ndarray
    h: np.ndarray
    labels: tuple[str, ...]


def default_probe_constraints() -> LinearConstraints:
    n = len(STRATA)
    rows: list[tuple[str, np.ndarray, float]] = []

    def add(label: str, coeffs: dict[str, float], rhs: float) -> None:
        v = np.zeros(n, dtype=np.float64)
        for k, val in coeffs.items():
            v[STRATUM_IDX[k]] = val
        rows.append((label, v, float(rhs)))

    add("c1_upper_0.22", {"c1_np": 1.0, "c1_other": 1.0}, 0.22)
    add("c1_lower_0.14", {"c1_np": -1.0, "c1_other": -1.0}, -0.14)
    add("c2_np_lowlit_upper_0.04", {"c2_np_lowlit": 1.0}, 0.04)
    add("not_pubchem_total_lower_0.06", {"c2_np_not_pc": -1.0, "c1_other": -1.0, "c3_absent": -1.0}, -0.06)
    add("other_present_upper_0.35", {"c1_other": 1.0, "c2_other_highlit": 1.0, "c2_other_lowlit": 1.0}, 0.35)
    return LinearConstraints(
        g=np.vstack([r[1] for r in rows]),
        h=np.array([r[2] for r in rows], dtype=np.float64),
        labels=tuple(r[0] for r in rows),
    )


def annotate_panel(
    panel_bags: pl.DataFrame | None = None,
    table: pl.DataFrame | None = None,
    cat: catalogue.Catalogue | None = None,
) -> pl.DataFrame:
    table = roster.load() if table is None else table
    b = panel.bags(table) if panel_bags is None else panel_bags
    need = [c for c in ("truth_row", "absent") if c not in b.columns]
    if need:
        b = b.join(table.select("bag", *need), on="bag", how="left")
    cat = catalogue.Catalogue() if cat is None else cat
    names = cat.manifest["prior"]
    tr = b["truth_row"].to_numpy()
    have = np.flatnonzero((tr >= 0) & (tr < cat.n))
    prior = np.zeros((b.height, len(names)), dtype=np.float32)
    if have.size:
        order = np.argsort(tr[have])
        prior[have[order]] = np.asarray(cat.prior[tr[have][order]])
    in_pc = prior[:, names.index("in_pubchem")] > 0
    in_np = (prior[:, names.index("in_coconut")] > 0) | (prior[:, names.index("in_lotus")] > 0)
    lit = np.expm1(prior[:, names.index("log1p_pc_literature")])
    valid = (tr >= 0) & (tr < cat.n)
    highlit = valid & in_pc & (lit > LOWLIT_THRESHOLD)
    lowlit = valid & in_pc & (lit <= LOWLIT_THRESHOLD)
    not_pc = valid & in_np & (~in_pc)
    return b.with_columns(
        kind=pl.col("cell").str.split("|").list.get(1).replace({"synth": "other"}),
        tims=pl.col("domain") == "timstof",
        cat_stratum=pl.when(pl.col("absent"))
        .then(pl.lit("absent"))
        .when(pl.Series(not_pc))
        .then(pl.lit("np_not_pc"))
        .when(pl.Series(highlit))
        .then(pl.lit("pc_highlit"))
        .when(pl.Series(lowlit))
        .then(pl.lit("pc_lowlit"))
        .otherwise(pl.lit("ext_or_other")),
    )


def _cluster_boot(
    values: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    draws: int = 2000,
    seed: int = SEED,
) -> dict:
    n = len(values)
    if n == 0:
        return {"bags": 0, "clusters": 0, "ess": 0.0, "rr": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    w_sum = float(w.sum())
    mean = float((w * v).sum() / w_sum)
    _, inv = np.unique(clusters, return_inverse=True)
    m = int(inv.max()) + 1
    cw = np.bincount(inv, weights=w, minlength=m)
    cv = np.bincount(inv, weights=w * v, minlength=m)
    ess = float((cw.sum() ** 2) / max(float((cw**2).sum()), 1e-12))
    if m < 2 or draws <= 0:
        return {"bags": n, "clusters": m, "ess": ess, "rr": mean, "se": 0.0, "lo": mean, "hi": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(draws, m))
    num = cv[idx].sum(axis=1)
    den = cw[idx].sum(axis=1)
    boots = num / np.maximum(den, 1e-12)
    lo, hi = np.quantile(boots, (0.025, 0.975))
    return {
        "bags": n,
        "clusters": m,
        "ess": ess,
        "rr": mean,
        "se": float(boots.std(ddof=1)),
        "lo": float(lo),
        "hi": float(hi),
    }


def _stat_from_frame(frame: pl.DataFrame, draws: int, seed: int) -> dict:
    if not frame.height:
        return _cluster_boot(np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), draws=draws, seed=seed)
    return _cluster_boot(
        frame["rr"].to_numpy(),
        frame["design_weight"].to_numpy(),
        frame["cluster"].to_numpy(),
        draws=draws,
        seed=seed,
    )


def _paired_inst_offset(
    annotated: pl.DataFrame,
    rr_all: pl.DataFrame,
    cat_stratum: str,
    draws: int = 2000,
    seed: int = SEED,
) -> dict:
    tims = (
        annotated.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == cat_stratum))
        .select("bag", "mol_id", "cluster")
        .join(rr_all.select("bag", rr_tims=pl.col("rr")), on="bag", how="inner")
    )
    other = (
        annotated.filter((pl.col("population") == panel.PAIRED_OTHER) & (pl.col("cat_stratum") == cat_stratum))
        .select("bag", "mol_id")
        .join(rr_all.select("bag", rr_other=pl.col("rr")), on="bag", how="inner")
        .group_by("mol_id")
        .agg(pl.col("rr_other").mean().alias("rr_other"))
    )
    paired = tims.join(other, on="mol_id", how="inner").with_columns(delta=pl.col("rr_tims") - pl.col("rr_other"))
    if not paired.height:
        return {"pairs": 0, "clusters": 0, "delta": 0.0, "se": 0.0}
    stat = _cluster_boot(
        paired["delta"].to_numpy(),
        np.ones(paired.height, dtype=np.float64),
        paired["cluster"].to_numpy(),
        draws=draws,
        seed=seed,
    )
    return {"pairs": stat["bags"], "clusters": stat["clusters"], "delta": stat["rr"], "se": stat["se"]}


def _ivw_combine(parts: list[tuple[float, float, int, int]]) -> dict:
    valid = [(m, se, b, c) for m, se, b, c in parts if b > 0 and np.isfinite(m)]
    if not valid:
        return {"bags": 0, "clusters": 0, "rr": float("nan"), "se": float("nan")}
    if len(valid) == 1:
        m, se, b, c = valid[0]
        return {"bags": b, "clusters": c, "rr": float(np.clip(m, 0.0, 1.0)), "se": float(se)}
    inv_var = np.array([1.0 / (se * se + 0.04 / max(c, 1)) for _, se, _, c in valid], dtype=np.float64)
    w = inv_var / inv_var.sum()
    mean = float(np.clip(sum(wi * p[0] for wi, p in zip(w, valid, strict=True)), 0.0, 1.0))
    se = float(np.sqrt(sum((wi * p[1]) ** 2 for wi, p in zip(w, valid, strict=True))))
    return {"bags": sum(p[2] for p in valid), "clusters": sum(p[3] for p in valid), "rr": mean, "se": se}


def summarize_system(
    annotated: pl.DataFrame,
    rr_class: pl.DataFrame,
    rr_all: pl.DataFrame,
    *,
    mode: str = "pooled_inst_adj",
    fold: int | None = None,
    draws: int = 2000,
    seed: int = SEED,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    j_class = base.join(rr_class.select("bag", "rr"), on="bag", how="inner")
    j_all = base.join(rr_all.select("bag", "rr"), on="bag", how="inner")
    c1_np = _stat_from_frame(j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims")), draws, seed + 1)
    c1_other = _stat_from_frame(j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "other") & pl.col("tims")), draws, seed + 2)
    c2_np_hi_tims = _stat_from_frame(
        j_all.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit")),
        draws,
        seed + 3,
    )
    c2_np_hi_pub = _stat_from_frame(
        j_class.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_highlit")),
        draws,
        seed + 4,
    )
    c2_np_lo_unpaired = _stat_from_frame(
        j_class.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & pl.col("tims")),
        draws,
        seed + 5,
    )
    c2_np_lo_removed = _stat_from_frame(
        j_all.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit")),
        draws,
        seed + 6,
    )
    c2_np_lo_pub = _stat_from_frame(
        j_class.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_lowlit")),
        draws,
        seed + 7,
    )
    c2_np_not_pc_raw = _stat_from_frame(
        j_class.filter(pl.col("population") == panel.NOT_PUBCHEM),
        draws,
        seed + 8,
    )
    c2_other_hi = _stat_from_frame(
        j_class.filter((pl.col("class") == 2) & (pl.col("kind") == "other") & (~pl.col("tims")) & (pl.col("cat_stratum") == "pc_highlit")),
        draws,
        seed + 9,
    )
    c2_other_lo = _stat_from_frame(
        j_class.filter((pl.col("class") == 2) & (pl.col("kind") == "other") & pl.col("tims")),
        draws,
        seed + 10,
    )
    c3_np = _stat_from_frame(j_class.filter((pl.col("class") == 3) & (pl.col("kind") == "np")), draws, seed + 11)
    c3_other_tims = _stat_from_frame(j_class.filter((pl.col("class") == 3) & (pl.col("kind") == "other") & pl.col("tims")), draws, seed + 12)
    c3_absent = _stat_from_frame(
        j_class.filter((pl.col("class") == 3) & ((pl.col("kind") == "np") | pl.col("tims"))),
        draws,
        seed + 13,
    )
    off_hi = _paired_inst_offset(base, rr_all, "pc_highlit", draws=draws, seed=seed + 20)
    off_lo = _paired_inst_offset(base, rr_all, "pc_lowlit", draws=draws, seed=seed + 21)

    if mode == "timstof_primary":
        c2_np_hi = c2_np_hi_tims
        c2_np_lo = _ivw_combine([
            (c2_np_lo_unpaired["rr"], c2_np_lo_unpaired["se"], c2_np_lo_unpaired["bags"], c2_np_lo_unpaired["clusters"]),
            (c2_np_lo_removed["rr"], c2_np_lo_removed["se"], c2_np_lo_removed["bags"], c2_np_lo_removed["clusters"]),
        ])
        c2_np_not_pc = c2_np_not_pc_raw
    elif mode == "pooled_inst_adj":
        pub_hi_adj = float(np.clip(c2_np_hi_pub["rr"] + off_hi["delta"], 0.0, 1.0)) if c2_np_hi_pub["bags"] else float("nan")
        pub_hi_se = float(np.hypot(c2_np_hi_pub["se"], off_hi["se"])) if c2_np_hi_pub["bags"] else float("nan")
        c2_np_hi = _ivw_combine([
            (c2_np_hi_tims["rr"], c2_np_hi_tims["se"], c2_np_hi_tims["bags"], c2_np_hi_tims["clusters"]),
            (pub_hi_adj, pub_hi_se, c2_np_hi_pub["bags"], c2_np_hi_pub["clusters"]),
        ])
        d_lo = off_lo["delta"] if off_lo["pairs"] >= 10 else off_hi["delta"]
        d_lo_se = off_lo["se"] if off_lo["pairs"] >= 10 else off_hi["se"]
        pub_lo_adj = float(np.clip(c2_np_lo_pub["rr"] + d_lo, 0.0, 1.0)) if c2_np_lo_pub["bags"] else float("nan")
        pub_lo_se = float(np.hypot(c2_np_lo_pub["se"], d_lo_se)) if c2_np_lo_pub["bags"] else float("nan")
        c2_np_lo = _ivw_combine([
            (c2_np_lo_unpaired["rr"], c2_np_lo_unpaired["se"], c2_np_lo_unpaired["bags"], c2_np_lo_unpaired["clusters"]),
            (c2_np_lo_removed["rr"], c2_np_lo_removed["se"], c2_np_lo_removed["bags"], c2_np_lo_removed["clusters"]),
            (pub_lo_adj, pub_lo_se, c2_np_lo_pub["bags"], c2_np_lo_pub["clusters"]),
        ])
        not_pc_rr = float(np.clip(c2_np_not_pc_raw["rr"] + (off_hi["delta"] if c2_np_not_pc_raw["rr"] > 0.0 else 0.0), 0.0, 1.0)) if c2_np_not_pc_raw["bags"] else float("nan")
        not_pc_se = float(np.hypot(c2_np_not_pc_raw["se"], off_hi["se"] if c2_np_not_pc_raw["rr"] > 0.0 else 0.0)) if c2_np_not_pc_raw["bags"] else float("nan")
        c2_np_not_pc = {
            "bags": c2_np_not_pc_raw["bags"],
            "clusters": c2_np_not_pc_raw["clusters"],
            "rr": not_pc_rr,
            "se": not_pc_se,
        }
    else:
        raise ValueError(f"unknown mode: {mode}")

    strata = {
        "c1_np": c1_np,
        "c1_other": c1_other,
        "c2_np_highlit": c2_np_hi,
        "c2_np_lowlit": c2_np_lo,
        "c2_np_not_pc": c2_np_not_pc,
        "c2_other_highlit": c2_other_hi,
        "c2_other_lowlit": c2_other_lo,
        "c3_absent": c3_absent,
    }
    return {
        "mode": mode,
        "fold": fold,
        "scored_class_bags": j_class.height,
        "scored_all_bags": j_all.height,
        "strata": strata,
        "vector": [float(strata[k]["rr"]) for k in STRATA],
        "se_vector": [float(strata[k]["se"]) for k in STRATA],
        "paired_offset": {"highlit": off_hi, "lowlit": off_lo},
        "raw": {
            "c2_np_hi_tims": c2_np_hi_tims,
            "c2_np_hi_pub": c2_np_hi_pub,
            "c2_np_lo_unpaired": c2_np_lo_unpaired,
            "c2_np_lo_removed": c2_np_lo_removed,
            "c2_np_lo_pub": c2_np_lo_pub,
            "c2_np_not_pc_raw": c2_np_not_pc_raw,
            "c3_np": c3_np,
            "c3_other_tims": c3_other_tims,
        },
    }


def _feasible_point(n: int, constraints: LinearConstraints | None) -> np.ndarray:
    if constraints is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    res = linprog(
        np.zeros(n, dtype=np.float64),
        A_ub=constraints.g,
        b_ub=constraints.h,
        A_eq=np.ones((1, n), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        raise ValueError(f"infeasible linear constraints: {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def fit_simplex(
    a: np.ndarray,
    y: np.ndarray,
    *,
    constraints: LinearConstraints | None = None,
    ridge: float = DEFAULT_RIDGE,
    prior_w: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = a.shape[1]
    sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w0 = _feasible_point(n, constraints) if prior_w is None else np.asarray(prior_w, dtype=np.float64)
    a_w = a * np.sqrt(sw)[:, None]
    y_w = y * np.sqrt(sw)

    def obj(w: np.ndarray) -> float:
        r = a_w @ w - y_w
        d = w - w0
        return float(0.5 * (r @ r) + 0.5 * ridge * (d @ d))

    def grad(w: np.ndarray) -> np.ndarray:
        r = a_w @ w - y_w
        return a_w.T @ r + ridge * (w - w0)

    cons = [{"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda _: np.ones(n, dtype=np.float64)}]
    if constraints is not None:
        cons.append({"type": "ineq", "fun": lambda w: constraints.h - constraints.g @ w, "jac": lambda _: -constraints.g})
    bounds = [(0.0, 1.0)] * n
    best_x = w0.copy()
    best_val = obj(best_x)
    starts = [w0, np.full(n, 1.0 / n, dtype=np.float64)]
    for x0 in starts:
        res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
        if res.success and float(res.fun) < best_val:
            x = np.clip(res.x, 0.0, 1.0)
            s = float(x.sum())
            if s > 0:
                x = x / s
            best_x = x
            best_val = float(res.fun)
    return best_x


def min_feasible_slack(
    a: np.ndarray,
    y: np.ndarray,
    constraints: LinearConstraints | None = None,
) -> float:
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m, n = a.shape
    c = np.zeros(n + 1, dtype=np.float64)
    c[-1] = 1.0
    a_ub = np.vstack([
        np.hstack([a, -np.ones((m, 1))]),
        np.hstack([-a, -np.ones((m, 1))]),
    ])
    b_ub = np.concatenate([y, -y])
    if constraints is not None:
        a_ub = np.vstack([a_ub, np.hstack([constraints.g, np.zeros((len(constraints.h), 1))])])
        b_ub = np.concatenate([b_ub, constraints.h])
    a_eq = np.zeros((1, n + 1), dtype=np.float64)
    a_eq[0, :n] = 1.0
    bounds = [(0.0, 1.0)] * n + [(0.0, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=np.array([1.0]), bounds=bounds, method="highs")
    if not res.success:
        return float("inf")
    return float(res.x[-1])


def admissible_interval(
    a: np.ndarray,
    y: np.ndarray,
    direction: np.ndarray,
    *,
    slack: float = DEFAULT_SLACK,
    constraints: LinearConstraints | None = None,
) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    n = a.shape[1]
    a_ub = np.vstack([a, -a])
    b_ub = np.concatenate([y + slack, slack - y])
    if constraints is not None:
        a_ub = np.vstack([a_ub, constraints.g])
        b_ub = np.concatenate([b_ub, constraints.h])
    a_eq = np.ones((1, n), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    out = []
    for sign in (1.0, -1.0):
        res = linprog(sign * direction, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        out.append(float(sign * res.fun) if res.success else float("nan"))
    return out[0], out[1]


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    n = len(y_true)
    conc, total = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dy = y_true[i] - y_true[j]
            if abs(dy) < 1e-9:
                continue
            total += 1
            dp = y_pred[i] - y_pred[j]
            if dy * dp > 0:
                conc += 1
            elif dp == 0:
                conc += 0.5
    return {
        "n": n,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pairwise_concordant": conc,
        "pairwise_total": total,
        "pairwise_accuracy": float(conc / total) if total else float("nan"),
    }


def evaluate_calibration(
    vectors: dict[str, list[float]],
    scores: dict[str, float],
    families: dict[str, str],
    *,
    se_vectors: dict[str, list[float]] | None = None,
    constraints: LinearConstraints | None = None,
    ridge: float = DEFAULT_RIDGE,
    slack: float = DEFAULT_SLACK,
    noise: float = LB_NOISE,
) -> dict:
    names = sorted(k for k in vectors if k in scores and np.all(np.isfinite(vectors[k])))
    if len(names) < 2:
        return {"systems": names, "skipped": "fewer than 2 finite systems"}
    a = np.array([vectors[k] for k in names], dtype=np.float64)
    y = np.array([scores[k] for k in names], dtype=np.float64)
    se_mat = np.array([se_vectors[k] for k in names], dtype=np.float64) if se_vectors is not None else np.zeros_like(a)

    w_full = fit_simplex(a, y, constraints=constraints, ridge=ridge)
    eff_slack = max(slack, min_feasible_slack(a, y, constraints=constraints) + 1e-5)
    w_ranges = {}
    for j, s in enumerate(STRATA):
        e = np.zeros(len(STRATA), dtype=np.float64)
        e[j] = 1.0
        lo, hi = admissible_interval(a, y, e, slack=eff_slack, constraints=constraints)
        w_ranges[s] = [round(lo, 4), round(hi, 4)]

    full_pred = a @ w_full
    in_sample = _regression_metrics(y, full_pred)

    loo_pred = np.zeros(len(names), dtype=np.float64)
    loo_detail = {}
    for i, name in enumerate(names):
        keep = np.arange(len(names)) != i
        w_i = fit_simplex(a[keep], y[keep], constraints=constraints, ridge=ridge)
        p_i = float(a[i] @ w_i)
        loo_pred[i] = p_i
        s_i = max(slack, min_feasible_slack(a[keep], y[keep], constraints=constraints) + 1e-5)
        lo, hi = admissible_interval(a[keep], y[keep], a[i], slack=s_i, constraints=constraints)
        pred_se = float(np.sqrt(np.sum((w_i * se_mat[i]) ** 2)))
        loo_detail[name] = {
            "family": families.get(name, name),
            "public": float(y[i]),
            "predicted": p_i,
            "residual": float(p_i - y[i]),
            "panel_se": pred_se,
            "admissible": [lo, hi],
            "width": float(hi - lo),
            "within_noise": bool(np.isfinite(lo) and lo - noise <= y[i] <= hi + noise),
            "point_within_noise": bool(abs(p_i - y[i]) <= noise),
        }

    unique_fams = sorted({families.get(n, n) for n in names})
    lofo_y, lofo_p = [], []
    lofo_detail = {}
    if len(unique_fams) >= 2:
        for i, name in enumerate(names):
            fam = families.get(name, name)
            keep = np.array([families.get(n, n) != fam for n in names], dtype=bool)
            if int(keep.sum()) < 2:
                continue
            w_f = fit_simplex(a[keep], y[keep], constraints=constraints, ridge=ridge)
            p_f = float(a[i] @ w_f)
            s_f = max(slack, min_feasible_slack(a[keep], y[keep], constraints=constraints) + 1e-5)
            lo, hi = admissible_interval(a[keep], y[keep], a[i], slack=s_f, constraints=constraints)
            pred_se = float(np.sqrt(np.sum((w_f * se_mat[i]) ** 2)))
            lofo_y.append(float(y[i]))
            lofo_p.append(p_f)
            lofo_detail[name] = {
                "family": fam,
                "public": float(y[i]),
                "predicted": p_f,
                "residual": float(p_f - y[i]),
                "panel_se": pred_se,
                "admissible": [lo, hi],
                "width": float(hi - lo),
                "within_noise": bool(np.isfinite(lo) and lo - noise <= y[i] <= hi + noise),
                "point_within_noise": bool(abs(p_f - y[i]) <= noise),
            }

    return {
        "systems": names,
        "constrained": constraints is not None,
        "ridge": ridge,
        "effective_slack": float(eff_slack),
        "weights": {s: round(float(w_full[j]), 5) for j, s in enumerate(STRATA)},
        "weight_ranges": w_ranges,
        "in_sample": in_sample,
        "loo": {**_regression_metrics(y, loo_pred), "by_system": loo_detail},
        "lofo": (
            {**_regression_metrics(np.array(lofo_y), np.array(lofo_p)), "by_system": lofo_detail}
            if len(lofo_y) >= 2
            else {"skipped": "fewer than 2 leave-one-family-out predictions"}
        ),
    }
