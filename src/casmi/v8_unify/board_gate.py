"""Zero-H2 Board-Matched Evaluation Gate and Retrodiction Calibration.

Constructs a physically grounded, zero-H2 evaluation gate aligned with the hidden
Kaggle timsTOF board composition (`docs/model.md` §1.1-§1.4, `docs/validation.md`):
  - Population mix: ``e180`` = 0.14 (vs 40.5% in raw W1 C3!), ``np`` (100% timsTOF,
    CE-present) = 0.44, ``pub`` = 0.42 (with CE-present ``pub`` upweighted to 65%
    of each ``pub`` class cell).
  - Class mix: ``C1`` = 0.18, ``C2`` = 0.57, ``C3`` = 0.25.
  - Cross-lab C2 grounding: blends ``W1_C2_board`` (0.50) with zero-shot cross-lab
    ``NP500`` (0.25) and ``H1`` (0.25) inside the 0.57 C2 mass so neither Stage-A
    W1 overfitting nor ``v10.6``-style C3/C1 collapse can game the gate.
  - Hard SwapGuard gate (``perm_mrr <= 0.100``, ``median_rho <= 0.250``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.specworld.data import check_unsealed
from casmi.v8_unify.replay import SWAPGUARD_PERM_CAP, SWAPGUARD_RHO_CAP, paired_family_bootstrap

PROTOCOL_CELLS_REL = Path("tmp/kaggle_v8_20261128/protocol_panel/w1_protocol_cells.parquet")

# Board-matched class and (pool, cls) target weights from docs/model.md §1.1-§1.4:
#   e180 = 0.10 + 0.04 = 0.14 (matches 0.14 [0.078, 0.228])
#   np   = 0.10 + 0.23 + 0.11 = 0.44 (100% timsTOF CE-present)
#   pub  = 0.08 + 0.24 + 0.10 = 0.42
#   C1   = 0.18, C2 = 0.57, C3 = 0.25
BOARD_CLASS_WEIGHTS: dict[str, float] = {
    "C1": 0.18,
    "C2": 0.57,
    "C3": 0.25,
}

BOARD_CELL_WEIGHTS: dict[tuple[str, str], float] = {
    ("np", "C1"): 0.10,
    ("pub", "C1"): 0.08,
    ("e180", "C2"): 0.10,
    ("np", "C2"): 0.23,
    ("pub", "C2"): 0.24,
    ("e180", "C3"): 0.04,
    ("np", "C3"): 0.11,
    ("pub", "C3"): 0.10,
}

# Within the C2 class mass (0.57), share allocated to W1_C2_board vs zero-shot cross-lab panels
DEFAULT_C2_W1_SHARE = 0.50
DEFAULT_C2_NP500_SHARE = 0.25
DEFAULT_C2_H1_SHARE = 0.25
DEFAULT_PUB_CE_SHARE = 0.65


@dataclass(frozen=True)
class BoardGateConfig:
    """Configurable mixture weights for the zero-H2 Board-Matched Evaluation Gate."""

    c1_weight: float = 0.18
    c2_weight: float = 0.57
    c3_weight: float = 0.25
    c2_w1_share: float = DEFAULT_C2_W1_SHARE
    c2_np500_share: float = DEFAULT_C2_NP500_SHARE
    c2_h1_share: float = DEFAULT_C2_H1_SHARE
    pub_ce_share: float = DEFAULT_PUB_CE_SHARE
    e180_c2_share_of_c2: float = 0.10 / 0.57
    np_c2_share_of_c2: float = 0.23 / 0.57
    pub_c2_share_of_c2: float = 0.24 / 0.57
    e180_c3_share_of_c3: float = 0.04 / 0.25
    np_c3_share_of_c3: float = 0.11 / 0.25
    pub_c3_share_of_c3: float = 0.10 / 0.25
    np_c1_share_of_c1: float = 0.10 / 0.18
    pub_c1_share_of_c1: float = 0.08 / 0.18

    def cell_weights(self) -> dict[tuple[str, str], float]:
        return {
            ("np", "C1"): self.c1_weight * self.np_c1_share_of_c1,
            ("pub", "C1"): self.c1_weight * self.pub_c1_share_of_c1,
            ("e180", "C2"): self.c2_weight * self.e180_c2_share_of_c2,
            ("np", "C2"): self.c2_weight * self.np_c2_share_of_c2,
            ("pub", "C2"): self.c2_weight * self.pub_c2_share_of_c2,
            ("e180", "C3"): self.c3_weight * self.e180_c3_share_of_c3,
            ("np", "C3"): self.c3_weight * self.np_c3_share_of_c3,
            ("pub", "C3"): self.c3_weight * self.pub_c3_share_of_c3,
        }


DEFAULT_BOARD_CFG = BoardGateConfig()


def load_w1_protocol_meta(data: Path) -> pl.DataFrame:
    """Load W1 query acquisition metadata (`pool`, `cls`, `has_ce`, `query_mass`, `median_peaks`, `scans`)."""
    p = check_unsealed(data / PROTOCOL_CELLS_REL)
    return pl.read_parquet(p).with_columns(pl.col("qid").cast(pl.Int64))


def compute_board_w1_weights(
    owners: pl.DataFrame,
    protocol_meta: pl.DataFrame | None = None,
    *,
    cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
) -> np.ndarray:
    """Compute exact board-matched per-query weights over W1 owners (sums to 1.0).

    Respects `e180 ~ 0.14`, `np = 0.44` (timsTOF CE-present), `pub = 0.42`
    (with `has_ce=True` queries receiving `cfg.pub_ce_share` of each `pub` class cell
    when `protocol_meta` provides `has_ce`).
    """
    n = owners.height
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    work = owners.select(pl.col("qid").cast(pl.Int64), "pool", "cls")
    if protocol_meta is not None and "has_ce" in protocol_meta.columns:
        work = work.join(
            protocol_meta.select(pl.col("qid").cast(pl.Int64), "has_ce").unique("qid"),
            on="qid",
            how="left",
            maintain_order="left",
        ).with_columns(pl.col("has_ce").fill_null(True))
    else:
        work = work.with_columns(pl.lit(True).alias("has_ce"))

    pools = work["pool"].to_numpy()
    clss = work["cls"].to_numpy()
    has_ce = work["has_ce"].to_numpy().astype(bool)
    cell_w = cfg.cell_weights()
    w = np.zeros(n, dtype=np.float64)

    for (pool_name, cls_name), target_mass in cell_w.items():
        if target_mass <= 0.0:
            continue
        m = (pools == pool_name) & (clss == cls_name)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        if pool_name == "pub":
            m_ce = m & has_ce
            m_no = m & (~has_ce)
            n_ce = int(m_ce.sum())
            n_no = int(m_no.sum())
            if n_ce > 0 and n_no > 0:
                w[m_ce] = (target_mass * cfg.pub_ce_share) / n_ce
                w[m_no] = (target_mass * (1.0 - cfg.pub_ce_share)) / n_no
            else:
                w[m] = target_mass / cnt
        else:
            w[m] = target_mass / cnt

    s = float(w.sum())
    if s <= 0.0:
        raise ValueError("Board W1 weights summed to 0; check owners pool/cls values")
    return w / s


def _weighted_mean(rr: np.ndarray, w: np.ndarray) -> float:
    s = float(w.sum())
    if s <= 0.0:
        return float("nan")
    return float(np.dot(w, rr) / s)


def _paired_composite_bootstrap(
    *,
    w1_base: np.ndarray,
    w1_arm: np.ndarray,
    w1_fam: np.ndarray,
    w1_w: np.ndarray,
    w1_cls: np.ndarray,
    h1_base: np.ndarray,
    h1_arm: np.ndarray,
    h1_fam: np.ndarray,
    np_base: np.ndarray,
    np_arm: np.ndarray,
    np_fam: np.ndarray,
    cfg: BoardGateConfig,
    draws: int = 5000,
    seed: int = 20261203,
) -> dict[str, float | list[float]]:
    """Exact paired 5,000-draw family-cluster bootstrap for the Board-Matched Composite Gate."""
    rng = np.random.default_rng(seed)

    def _boot_panel(base_rr: np.ndarray, arm_rr: np.ndarray, fam: np.ndarray, weights: np.ndarray) -> tuple[float, float, np.ndarray]:
        b_m = _weighted_mean(base_rr, weights)
        a_m = _weighted_mean(arm_rr, weights)
        _, codes = np.unique(fam, return_inverse=True)
        n_fam = int(codes.max()) + 1
        fw = np.bincount(codes, weights=weights, minlength=n_fam)
        fd = np.bincount(codes, weights=weights * (arm_rr - base_rr), minlength=n_fam)
        idx = rng.integers(0, n_fam, size=(draws, n_fam))
        d_boot = fd[idx].sum(axis=1) / np.maximum(fw[idx].sum(axis=1), 1e-30)
        return b_m, a_m, d_boot

    # Split W1 weights into C1, C2, C3 normalized conditional weights
    m_c1 = w1_cls == "C1"
    m_c2 = w1_cls == "C2"
    m_c3 = w1_cls == "C3"

    # Resample W1 families ONCE per draw so C1/C2/C3 stay coupled on shared families
    _, w1_codes = np.unique(w1_fam, return_inverse=True)
    n_w1_fam = int(w1_codes.max()) + 1
    w1_idx = rng.integers(0, n_w1_fam, size=(draws, n_w1_fam))

    def _w1_slice_boot(mask: np.ndarray) -> tuple[float, float, np.ndarray]:
        wm = np.where(mask, w1_w, 0.0)
        b_m = _weighted_mean(w1_base, wm)
        a_m = _weighted_mean(w1_arm, wm)
        fw = np.bincount(w1_codes, weights=wm, minlength=n_w1_fam)
        fd = np.bincount(w1_codes, weights=wm * (w1_arm - w1_base), minlength=n_w1_fam)
        d_boot = fd[w1_idx].sum(axis=1) / np.maximum(fw[w1_idx].sum(axis=1), 1e-30)
        return b_m, a_m, d_boot

    b_c1, a_c1, d_c1 = _w1_slice_boot(m_c1)
    b_c2, a_c2, d_c2 = _w1_slice_boot(m_c2)
    b_c3, a_c3, d_c3 = _w1_slice_boot(m_c3)

    b_h1, a_h1, d_h1 = _boot_panel(h1_base, h1_arm, h1_fam, np.ones(len(h1_base), dtype=np.float64))
    b_np, a_np, d_np = _boot_panel(np_base, np_arm, np_fam, np.ones(len(np_base), dtype=np.float64))

    base_c2_comp = cfg.c2_w1_share * b_c2 + cfg.c2_np500_share * b_np + cfg.c2_h1_share * b_h1
    arm_c2_comp = cfg.c2_w1_share * a_c2 + cfg.c2_np500_share * a_np + cfg.c2_h1_share * a_h1
    d_c2_comp = cfg.c2_w1_share * d_c2 + cfg.c2_np500_share * d_np + cfg.c2_h1_share * d_h1

    base_bmg = cfg.c1_weight * b_c1 + cfg.c2_weight * base_c2_comp + cfg.c3_weight * b_c3
    arm_bmg = cfg.c1_weight * a_c1 + cfg.c2_weight * arm_c2_comp + cfg.c3_weight * a_c3
    d_bmg = cfg.c1_weight * d_c1 + cfg.c2_weight * d_c2_comp + cfg.c3_weight * d_c3

    lo, hi = np.quantile(d_bmg, [0.025, 0.975]).tolist()
    return {
        "base": round(float(base_bmg), 5),
        "arm": round(float(arm_bmg), 5),
        "delta": round(float(arm_bmg - base_bmg), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_better": round(float((d_bmg > 0.0).mean()), 4),
    }


def compute_bmg_scalar(
    *,
    w1_rr: np.ndarray,
    w1_owners: pl.DataFrame,
    h1_rr: np.ndarray,
    np500_rr: np.ndarray,
    protocol_meta: pl.DataFrame | None = None,
    cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
) -> dict[str, float]:
    """Compute exact scalar Board-Matched Gate (`bmg`) and its decomposed components."""
    w1_w = compute_board_w1_weights(w1_owners, protocol_meta, cfg=cfg)
    cls_arr = w1_owners["cls"].to_numpy()
    pool_arr = w1_owners["pool"].to_numpy()

    def _cond(mask: np.ndarray) -> float:
        return _weighted_mean(w1_rr, np.where(mask, w1_w, 0.0))

    def _safe_mean(arr: np.ndarray) -> float:
        return round(float(np.mean(arr)), 5) if len(arr) > 0 else float("nan")

    w1_c1_b = _cond(cls_arr == "C1")
    w1_c2_b = _cond(cls_arr == "C2")
    w1_c3_b = _cond(cls_arr == "C3")
    w1_board = _weighted_mean(w1_rr, w1_w)
    h1_m = float(np.mean(h1_rr)) if len(h1_rr) > 0 else float("nan")
    np_m = float(np.mean(np500_rr)) if len(np500_rr) > 0 else float("nan")

    c2_comp = cfg.c2_w1_share * w1_c2_b + cfg.c2_np500_share * np_m + cfg.c2_h1_share * h1_m
    bmg = cfg.c1_weight * w1_c1_b + cfg.c2_weight * c2_comp + cfg.c3_weight * w1_c3_b

    m_c3_np = (cls_arr == "C3") & (pool_arr == "np")
    m_c3_pub = (cls_arr == "C3") & (pool_arr == "pub")
    m_c3_nppub = (cls_arr == "C3") & (pool_arr != "e180")
    m_c3_e180 = (cls_arr == "C3") & (pool_arr == "e180")
    m_envnp = pool_arr == "np"

    out = {
        "bmg": round(bmg, 5),
        "w1_board_weighted": round(w1_board, 5),
        "w1_c1_board": round(w1_c1_b, 5),
        "w1_c2_board": round(w1_c2_b, 5),
        "w1_c3_board": round(w1_c3_b, 5),
        "c2_composite": round(c2_comp, 5),
        "w1_all": _safe_mean(w1_rr),
        "w1_envnp": _safe_mean(w1_rr[m_envnp]),
        "w1_c1": _safe_mean(w1_rr[cls_arr == "C1"]),
        "w1_c2": _safe_mean(w1_rr[cls_arr == "C2"]),
        "w1_c3_all": _safe_mean(w1_rr[cls_arr == "C3"]),
        "w1_c3_np": _safe_mean(w1_rr[m_c3_np]),
        "w1_c3_pub": _safe_mean(w1_rr[m_c3_pub]),
        "w1_c3_nppub": _safe_mean(w1_rr[m_c3_nppub]),
        "w1_c3_e180": _safe_mean(w1_rr[m_c3_e180]),
        "h1": round(h1_m, 5),
        "np500": round(np_m, 5),
    }
    if "weight" in w1_owners.columns:
        bw = w1_owners["weight"].to_numpy().astype(np.float64)
        out["w1_bw_legacy"] = round(_weighted_mean(w1_rr, bw), 5)
    return out


def evaluate_board_matched_gate(
    *,
    w1_rr: np.ndarray,
    w1_owners: pl.DataFrame,
    h1_rr: np.ndarray,
    h1_owners: pl.DataFrame,
    np500_rr: np.ndarray,
    np500_owners: pl.DataFrame,
    swapguard: dict | None = None,
    baseline: dict[str, np.ndarray] | None = None,
    protocol_meta: pl.DataFrame | None = None,
    cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
    draws: int = 5000,
) -> dict:
    """Full Board-Matched Gate report with paired family bootstraps and mixture sensitivity."""
    scalars = compute_bmg_scalar(
        w1_rr=w1_rr,
        w1_owners=w1_owners,
        h1_rr=h1_rr,
        np500_rr=np500_rr,
        protocol_meta=protocol_meta,
        cfg=cfg,
    )

    # Mixture sensitivity across C3 share in {0.15, 0.25, 0.35} and cross-lab C2 share in {0.0, 0.35, 0.50}
    sensitivity: dict[str, float] = {}
    for c3_s in (0.15, 0.25, 0.35):
        c2_s = 1.0 - cfg.c1_weight - c3_s
        for xl_s in (0.0, 0.35, 0.50):
            scfg = BoardGateConfig(
                c1_weight=cfg.c1_weight,
                c2_weight=c2_s,
                c3_weight=c3_s,
                c2_w1_share=1.0 - xl_s,
                c2_np500_share=0.5 * xl_s,
                c2_h1_share=0.5 * xl_s,
                pub_ce_share=cfg.pub_ce_share,
            )
            tag = f"c3_{int(round(c3_s * 100))}_xl_{int(round(xl_s * 100))}"
            sensitivity[tag] = compute_bmg_scalar(
                w1_rr=w1_rr,
                w1_owners=w1_owners,
                h1_rr=h1_rr,
                np500_rr=np500_rr,
                protocol_meta=protocol_meta,
                cfg=scfg,
            )["bmg"]

    sg_pass = None
    if swapguard is not None:
        sg_pass = bool(
            float(swapguard["perm_mrr"]) <= SWAPGUARD_PERM_CAP
            and float(swapguard["median_rho"]) <= SWAPGUARD_RHO_CAP
        )

    out: dict = {
        "scalars": scalars,
        "sensitivity": sensitivity,
        "swapguard": swapguard,
        "swapguard_pass": sg_pass,
    }

    if baseline is not None:
        w1_w = compute_board_w1_weights(w1_owners, protocol_meta, cfg=cfg)
        w1_fam = w1_owners["family"].to_numpy()
        w1_cls = w1_owners["cls"].to_numpy()
        w1_pool = w1_owners["pool"].to_numpy()
        h1_fam = h1_owners["family"].to_numpy()
        np_fam = np500_owners["family"].to_numpy()

        b_w1 = baseline["w1"]
        b_h1 = baseline["h1"]
        b_np = baseline["np500"]

        out["paired_vs_base"] = {
            "bmg": _paired_composite_bootstrap(
                w1_base=b_w1,
                w1_arm=w1_rr,
                w1_fam=w1_fam,
                w1_w=w1_w,
                w1_cls=w1_cls,
                h1_base=b_h1,
                h1_arm=h1_rr,
                h1_fam=h1_fam,
                np_base=b_np,
                np_arm=np500_rr,
                np_fam=np_fam,
                cfg=cfg,
                draws=draws,
            ),
            "w1_board_weighted": paired_family_bootstrap(b_w1, w1_rr, w1_fam, weights=w1_w, draws=draws, seed=1),
            "w1_envnp": paired_family_bootstrap(
                b_w1[w1_pool == "np"], w1_rr[w1_pool == "np"], w1_fam[w1_pool == "np"], draws=draws, seed=2
            ),
            "w1_c1": paired_family_bootstrap(
                b_w1[w1_cls == "C1"], w1_rr[w1_cls == "C1"], w1_fam[w1_cls == "C1"], draws=draws, seed=3
            ),
            "w1_c2": paired_family_bootstrap(
                b_w1[w1_cls == "C2"], w1_rr[w1_cls == "C2"], w1_fam[w1_cls == "C2"], draws=draws, seed=4
            ),
            "w1_c3_np": paired_family_bootstrap(
                b_w1[(w1_cls == "C3") & (w1_pool == "np")],
                w1_rr[(w1_cls == "C3") & (w1_pool == "np")],
                w1_fam[(w1_cls == "C3") & (w1_pool == "np")],
                draws=draws,
                seed=5,
            ),
            "w1_c3_nppub": paired_family_bootstrap(
                b_w1[(w1_cls == "C3") & (w1_pool != "e180")],
                w1_rr[(w1_cls == "C3") & (w1_pool != "e180")],
                w1_fam[(w1_cls == "C3") & (w1_pool != "e180")],
                draws=draws,
                seed=6,
            ),
            "h1": paired_family_bootstrap(b_h1, h1_rr, h1_fam, draws=draws, seed=7),
            "np500": paired_family_bootstrap(b_np, np500_rr, np_fam, draws=draws, seed=8),
        }
    return out


def check_retrodiction(
    systems: dict[str, dict[str, float]],
    known_lb: dict[str, float],
) -> dict:
    """Verify exact rank ordering and linear calibration against historical Public LB scores."""
    shared = [name for name in known_lb if name in systems]
    lb_order = sorted(shared, key=lambda s: known_lb[s], reverse=True)
    bmg_order = sorted(shared, key=lambda s: systems[s]["bmg"], reverse=True)
    w1b_order = sorted(shared, key=lambda s: systems[s]["w1_board_weighted"], reverse=True)
    h1_order = sorted(shared, key=lambda s: systems[s]["h1"], reverse=True)

    exact_rank_match = bmg_order == lb_order
    # Pairwise concordance (Kendall tau-a)
    concordant = 0
    total_pairs = 0
    for i in range(len(shared)):
        for j in range(i + 1, len(shared)):
            a, b = shared[i], shared[j]
            if known_lb[a] == known_lb[b]:
                continue
            total_pairs += 1
            if (known_lb[a] - known_lb[b]) * (systems[a]["bmg"] - systems[b]["bmg"]) > 0:
                concordant += 1

    xs = np.array([systems[s]["bmg"] for s in shared], dtype=np.float64)
    ys = np.array([known_lb[s] for s in shared], dtype=np.float64)
    slope, intercept = (float("nan"), float("nan"))
    r2 = float("nan")
    if len(shared) >= 2 and float(np.std(xs)) > 1e-12:
        slope, intercept = [float(v) for v in np.polyfit(xs, ys, 1)]
        yhat = slope * xs + intercept
        ss_res = float(np.sum((ys - yhat) ** 2))
        ss_tot = float(np.sum((ys - ys.mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        "systems": shared,
        "lb_order": lb_order,
        "bmg_order": bmg_order,
        "w1_board_order": w1b_order,
        "h1_only_order": h1_order,
        "exact_rank_match": exact_rank_match,
        "concordant_pairs": concordant,
        "total_pairs": total_pairs,
        "linear_slope": round(slope, 4),
        "linear_intercept": round(intercept, 4),
        "r2": round(r2, 4),
        "per_system": {
            s: {
                "lb": known_lb[s],
                "bmg": systems[s]["bmg"],
                "w1_board_weighted": systems[s]["w1_board_weighted"],
                "w1_envnp": systems[s]["w1_envnp"],
                "h1": systems[s]["h1"],
                "np500": systems[s]["np500"],
                "w1_c3_nppub": systems[s]["w1_c3_nppub"],
                "pred_lb": round(slope * systems[s]["bmg"] + intercept, 4) if np.isfinite(slope) else float("nan"),
            }
            for s in lb_order
        },
    }
