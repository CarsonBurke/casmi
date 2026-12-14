from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog, minimize

from casmi.core.metric import MAX_RANK, expected_rr
from casmi.pipeline.crossfit import catalogue, fame, panel, roster

STRATA = (
    "c1_np",
    "c1_other",
    "c2_np_highlit",
    "c2_np_modlit",
    "c2_np_lowlit",
    "c2_np_not_pc",
    "c2_other_highlit",
    "c2_other_lowlit",
    "c3_np",
    "c3_other",
)
C12_STRATA = (
    "c1_np",
    "c1_other",
    "c2_np_highlit",
    "c2_np_modlit",
    "c2_np_lowlit",
    "c2_np_not_pc",
    "c2_other_highlit",
    "c2_other_lowlit",
)
STRATUM_IDX = {name: i for i, name in enumerate(STRATA)}
LOWLIT_THRESHOLD = 10.5
MODLIT_THRESHOLD = 1000.0
SENSITIVITY_STRATA = (
    "c1_np",
    "c1_other",
    "c2_np_highlit_pool",
    "c2_np_modlit_pool",
    "c2_np_lowlit_pool",
    "c2_np_not_pc",
    "c2_other_highlit",
    "c2_other_lowlit",
)
SENSITIVITY_PRIORS: dict[str, dict[str, float]] = {
    "np_heavy": {
        "c1_np": 0.16,
        "c1_other": 0.04,
        "c2_np_highlit_pool": 0.04,
        "c2_np_modlit_pool": 0.14,
        "c2_np_lowlit_pool": 0.14,
        "c2_np_not_pc": 0.24,
        "c2_other_highlit": 0.04,
        "c2_other_lowlit": 0.20,
    },
    "balanced": {
        "c1_np": 0.15,
        "c1_other": 0.06,
        "c2_np_highlit_pool": 0.04,
        "c2_np_modlit_pool": 0.14,
        "c2_np_lowlit_pool": 0.12,
        "c2_np_not_pc": 0.20,
        "c2_other_highlit": 0.07,
        "c2_other_lowlit": 0.22,
    },
    "fame_low": {
        "c1_np": 0.16,
        "c1_other": 0.06,
        "c2_np_highlit_pool": 0.02,
        "c2_np_modlit_pool": 0.08,
        "c2_np_lowlit_pool": 0.16,
        "c2_np_not_pc": 0.24,
        "c2_other_highlit": 0.04,
        "c2_other_lowlit": 0.24,
    },
}
FAME_IMMUNE_WEIGHTS: dict[str, float] = {
    "c2_np_lowlit_pool": 0.35,
    "c2_np_not_pc": 0.35,
    "c2_other_lowlit": 0.30,
}
FAME_SENSITIVE_C2_WEIGHTS: dict[str, float] = {
    "c2_np_highlit_pool": 0.40,
    "c2_np_modlit_pool": 0.40,
    "c2_other_highlit": 0.20,
}
PROBE_ALIGNED_WEIGHTS: dict[str, float] = {
    "c1_np": 0.14,
    "c1_other": 0.04,
    "c2_np_highlit": 0.16,
    "c2_np_modlit": 0.16,
    "c2_np_lowlit": 0.03,
    "c2_np_not_pc": 0.06,
    "c2_other_highlit": 0.04,
    "c2_other_lowlit": 0.09,
    "c3_np": 0.22,
    "c3_other": 0.06,
}
C3_WEIGHT_SCENARIOS: tuple[float, ...] = (0.0, 0.20, 0.30)
TIMS_SYNTH_BIAS_THRESHOLD = -0.02
SEED = 20261212
DEFAULT_SLACK = 0.015
DEFAULT_RIDGE = 1e-4
LB_NOISE = 0.025


PPM_MATCH_MAX = 10.0


@dataclass(frozen=True)
class LinearConstraints:
    g: np.ndarray
    h: np.ndarray
    labels: tuple[str, ...]
    source_families: tuple[tuple[str, ...], ...]
    source_systems: tuple[tuple[str, ...], ...] = ()

    def excluding_families(self, held: set[str]) -> LinearConstraints | None:
        keep = [i for i, fams in enumerate(self.source_families) if not (held & set(fams))]
        if not keep:
            return None
        return LinearConstraints(
            g=self.g[keep],
            h=self.h[keep],
            labels=tuple(self.labels[i] for i in keep),
            source_families=tuple(self.source_families[i] for i in keep),
            source_systems=tuple(self.source_systems[i] for i in keep) if self.source_systems else (),
        )

    def excluding_systems(self, held_systems: set[str], held_families: set[str] | None = None) -> LinearConstraints | None:
        if not self.source_systems:
            return self.excluding_families(held_families or held_systems)
        hf = held_families or set()
        keep = [
            i
            for i, (syss, fams) in enumerate(zip(self.source_systems, self.source_families, strict=True))
            if not (held_systems & set(syss)) and (bool(syss) or not (hf & set(fams)))
        ]
        if not keep:
            return None
        return LinearConstraints(
            g=self.g[keep],
            h=self.h[keep],
            labels=tuple(self.labels[i] for i in keep),
            source_families=tuple(self.source_families[i] for i in keep),
            source_systems=tuple(self.source_systems[i] for i in keep),
        )


def default_probe_constraints() -> LinearConstraints:
    n = len(STRATA)
    rows: list[tuple[str, np.ndarray, float, tuple[str, ...], tuple[str, ...]]] = []

    def add(label: str, coeffs: dict[str, float], rhs: float, fams: tuple[str, ...], syss: tuple[str, ...]) -> None:
        v = np.zeros(n, dtype=np.float64)
        for k, val in coeffs.items():
            v[STRATUM_IDX[k]] = val
        rows.append((label, v, float(rhs), fams, syss))

    add("c1_upper_0.22", {"c1_np": 1.0, "c1_other": 1.0}, 0.22, ("public library search", "W1/.510/v13"), ("libsearch",))
    add("c1_lower_0.14", {"c1_np": -1.0, "c1_other": -1.0}, -0.14, ("public library search", "W1/.510/v13"), ("libsearch",))
    add("c2_np_lowlit_upper_0.08", {"c2_np_lowlit": 1.0}, 0.08, ("W1/.510/v13",), ())
    add("not_pubchem_total_lower_0.038", {"c2_np_not_pc": -1.0, "c3_np": -1.0, "c3_other": -1.0}, -0.038, ("W1/.510/v13",), ())
    add(
        "in_pubchem_total_lower_0.447",
        {
            "c1_np": -1.0,
            "c1_other": -1.0,
            "c2_np_highlit": -1.0,
            "c2_np_modlit": -1.0,
            "c2_np_lowlit": -1.0,
            "c2_other_highlit": -1.0,
            "c2_other_lowlit": -1.0,
        },
        -0.447,
        ("W1/.510/v13",),
        (),
    )
    add(
        "other_present_upper_0.35",
        {"c1_other": 1.0, "c2_other_highlit": 1.0, "c2_other_lowlit": 1.0},
        0.35,
        ("W1/.510/v13", "weight-free prior probes"),
        ("np-last", "prior", "np-prior"),
    )
    return LinearConstraints(
        g=np.vstack([r[1] for r in rows]),
        h=np.array([r[2] for r in rows], dtype=np.float64),
        labels=tuple(r[0] for r in rows),
        source_families=tuple(r[3] for r in rows),
        source_systems=tuple(r[4] for r in rows),
    )


def tight_probe_constraints() -> LinearConstraints:
    base = default_probe_constraints()
    n = len(STRATA)
    extra_g: list[np.ndarray] = []
    extra_h: list[float] = []
    extra_l: list[str] = []
    extra_f: list[tuple[str, ...]] = []
    extra_s: list[tuple[str, ...]] = []

    def add(label: str, coeffs: dict[str, float], rhs: float, fams: tuple[str, ...], syss: tuple[str, ...]) -> None:
        v = np.zeros(n, dtype=np.float64)
        for k, val in coeffs.items():
            v[STRATUM_IDX[k]] = val
        extra_g.append(v)
        extra_h.append(float(rhs))
        extra_l.append(label)
        extra_f.append(fams)
        extra_s.append(syss)

    add("c2_np_lowlit_upper_0.03", {"c2_np_lowlit": 1.0}, 0.03, ("W1/.510/v13",), ())
    add("c1_np_ge_2x_c1_other", {"c1_np": -1.0, "c1_other": 2.0}, 0.0, ("W1/.510/v13",), ())
    add("c3_upper_0.40", {"c3_np": 1.0, "c3_other": 1.0}, 0.40, ("W1/.510/v13",), ())
    add(
        "np_total_lower_0.55",
        {"c1_np": -1.0, "c2_np_highlit": -1.0, "c2_np_modlit": -1.0, "c2_np_lowlit": -1.0, "c2_np_not_pc": -1.0, "c3_np": -1.0},
        -0.55,
        ("W1/.510/v13",),
        (),
    )
    return LinearConstraints(
        g=np.vstack([base.g, np.vstack(extra_g)]),
        h=np.concatenate([base.h, np.array(extra_h, dtype=np.float64)]),
        labels=base.labels + tuple(extra_l),
        source_families=base.source_families + tuple(extra_f),
        source_systems=base.source_systems + tuple(extra_s),
    )


def annotate_panel(
    panel_bags: pl.DataFrame | None = None,
    table: pl.DataFrame | None = None,
    cat: catalogue.Catalogue | None = None,
    fame_table: pl.DataFrame | None = None,
    *,
    mass_ok_only: bool = True,
) -> pl.DataFrame:
    table = roster.load() if table is None else table
    b = panel.bags(table) if panel_bags is None else panel_bags
    want_cols = ["truth_row", "absent", "ppm"] + (["mass_ok"] if "mass_ok" in table.columns else [])
    need = [c for c in want_cols if c not in b.columns]
    if need:
        b = b.join(table.select("bag", *need), on="bag", how="left")
    if mass_ok_only and "mass_ok" in b.columns:
        b = b.filter(pl.col("mass_ok").fill_null(False))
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
    lit_row = np.expm1(prior[:, names.index("log1p_pc_literature")]).astype(np.float64)
    ft = fame.load() if fame_table is None else fame_table
    if "mol_id" in b.columns and ft is not None and ft.height:
        fm = b.select("mol_id").join(
            ft.select(pl.col("mol_id").cast(b.schema["mol_id"]), _fame_lit=pl.col("literature")),
            on="mol_id",
            how="left",
        )
        fame_lit = fm["_fame_lit"].fill_null(-1.0).to_numpy().astype(np.float64)
        lit = np.where(fame_lit >= 0.0, np.maximum(fame_lit, lit_row), lit_row)
    else:
        lit = lit_row
    valid = (tr >= 0) & (tr < cat.n)
    highlit = valid & in_pc & (lit > LOWLIT_THRESHOLD)
    lowlit = valid & in_pc & (lit <= LOWLIT_THRESHOLD)
    not_pc = valid & in_np & (~in_pc)
    return b.with_columns(
        kind=pl.col("cell").str.split("|").list.get(1).replace({"synth": "other"}),
        tims=pl.col("domain") == "timstof",
        literature=pl.Series(lit, dtype=pl.Float64),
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
    if w_sum <= 0.0:
        return {"bags": n, "clusters": 0, "ess": 0.0, "rr": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    mean = float((w * v).sum() / w_sum)
    _, inv = np.unique(clusters, return_inverse=True)
    m = int(inv.max()) + 1
    cw = np.bincount(inv, weights=w, minlength=m)
    cv = np.bincount(inv, weights=w * v, minlength=m)
    ess = float((cw.sum() ** 2) / max(float((cw**2).sum()), 1e-12))
    if m < 2 or draws <= 0:
        return {"bags": n, "clusters": m, "ess": ess, "rr": mean, "se": float("nan"), "lo": mean, "hi": mean}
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


def _stat_from_frame(frame: pl.DataFrame, draws: int, seed: int, *, equal_cell_weights: bool = False) -> dict:
    if not frame.height:
        return _cluster_boot(np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), draws=draws, seed=seed)
    if equal_cell_weights:
        norm = frame.with_columns(
            _w=pl.col("design_weight") / pl.col("design_weight").mean().over("cell"),
        )
        weights = norm["_w"].to_numpy()
    else:
        weights = frame["design_weight"].to_numpy()
    return _cluster_boot(
        frame["rr"].to_numpy(),
        weights,
        frame["cluster"].to_numpy(),
        draws=draws,
        seed=seed,
    )


def _domain_shares(frame: pl.DataFrame) -> dict[str, float]:
    if not frame.height:
        return {}
    counts = frame.group_by("domain").len()
    tot = float(counts["len"].sum())
    return {str(d): float(c) / tot for d, c in counts.iter_rows()}


def _paired_inst_ratio(
    annotated: pl.DataFrame,
    rr_all: pl.DataFrame,
    cat_stratum: str,
    domain_shares: dict[str, float] | None = None,
    draws: int = 2000,
    seed: int = SEED,
    shrink: float = 0.05,
    max_ppm: float | None = PPM_MATCH_MAX,
) -> dict:
    ppm_ok = (pl.col("ppm").abs() <= max_ppm) if (max_ppm is not None and "ppm" in annotated.columns) else pl.lit(True)
    tims = (
        annotated.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == cat_stratum) & ppm_ok)
        .select("bag", "mol_id", "cluster")
        .join(rr_all.select("bag", rr_tims=pl.col("rr")), on="bag", how="inner")
    )
    other_rows = (
        annotated.filter((pl.col("population") == panel.PAIRED_OTHER) & (pl.col("cat_stratum") == cat_stratum) & ppm_ok)
        .select("bag", "mol_id", "domain")
        .join(rr_all.select("bag", rr_other=pl.col("rr")), on="bag", how="inner")
    )
    if not tims.height or not other_rows.height:
        return {"pairs": 0, "clusters": 0, "rr_tims": float("nan"), "rr_other": float("nan"), "ratio": float("nan"), "delta": float("nan"), "se": float("nan"), "se_delta": float("nan")}
    if domain_shares:
        other_rows = other_rows.with_columns(
            _dw=pl.col("domain").replace_strict(domain_shares, default=0.0, return_dtype=pl.Float64),
        ).filter(pl.col("_dw") > 0.0)
        if not other_rows.height:
            return {"pairs": 0, "clusters": 0, "rr_tims": float("nan"), "rr_other": float("nan"), "ratio": float("nan"), "delta": float("nan"), "se": float("nan"), "se_delta": float("nan")}
        other = other_rows.group_by("mol_id").agg(
            ((pl.col("rr_other") * pl.col("_dw")).sum() / pl.col("_dw").sum()).alias("rr_other"),
        )
    else:
        other = other_rows.group_by("mol_id").agg(pl.col("rr_other").mean().alias("rr_other"))
    paired = tims.join(other, on="mol_id", how="inner")
    if not paired.height:
        return {"pairs": 0, "clusters": 0, "rr_tims": float("nan"), "rr_other": float("nan"), "ratio": float("nan"), "delta": float("nan"), "se": float("nan"), "se_delta": float("nan")}
    rt = paired["rr_tims"].to_numpy().astype(np.float64)
    ro = paired["rr_other"].to_numpy().astype(np.float64)
    clu = paired["cluster"].to_numpy()
    mean_t = float(rt.mean())
    mean_o = float(ro.mean())
    ratio = float((mean_t + shrink) / (mean_o + shrink))
    delta = float(mean_t - mean_o)
    _, inv = np.unique(clu, return_inverse=True)
    m = int(inv.max()) + 1
    if m < 2 or draws <= 0:
        se = float("nan")
        se_delta = float("nan")
    else:
        rng = np.random.default_rng(seed)
        cn = np.bincount(inv, minlength=m).astype(np.float64)
        ct = np.bincount(inv, weights=rt, minlength=m)
        co = np.bincount(inv, weights=ro, minlength=m)
        idx = rng.integers(0, m, size=(draws, m))
        den = np.maximum(cn[idx].sum(axis=1), 1.0)
        bt = ct[idx].sum(axis=1) / den
        bo = co[idx].sum(axis=1) / den
        br = (bt + shrink) / (bo + shrink)
        se = float(br.std(ddof=1))
        se_delta = float((bt - bo).std(ddof=1))
    return {"pairs": paired.height, "clusters": m, "rr_tims": mean_t, "rr_other": mean_o, "ratio": ratio, "delta": delta, "se": se, "se_delta": se_delta}


def c3_sensitivity_scores(
    c12_score: float,
    c3_score: float,
    weights: tuple[float, ...] = C3_WEIGHT_SCENARIOS,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for w in weights:
        key = f"w{int(round(w * 100)):02d}"
        if w == 0.0:
            val = float(c12_score)
        elif w == 1.0:
            val = float(c3_score)
        else:
            val = float((1.0 - w) * c12_score + w * c3_score)
        out[key] = val
    return out


def paired_np_tims_gap(
    annotated: pl.DataFrame,
    rr_all: pl.DataFrame,
    *,
    fold: int | None = None,
    draws: int = 2000,
    seed: int = SEED,
    max_ppm: float | None = PPM_MATCH_MAX,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    ppm_ok = (pl.col("ppm").abs() <= max_ppm) if (max_ppm is not None and "ppm" in base.columns) else pl.lit(True)
    tims_rows = (
        base.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & ppm_ok)
        .select("bag", "mol_id", "cluster")
        .join(rr_all.select("bag", rr_tims=pl.col("rr")), on="bag", how="inner")
    )
    other_rows = (
        base.filter((pl.col("population") == panel.PAIRED_OTHER) & ppm_ok)
        .select("bag", "mol_id")
        .join(rr_all.select("bag", rr_other=pl.col("rr")), on="bag", how="inner")
    )
    if not tims_rows.height or not other_rows.height:
        return {
            "pairs": 0,
            "clusters": 0,
            "rr_tims": float("nan"),
            "rr_other": float("nan"),
            "gap": float("nan"),
            "se": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "tims_synth_bias": False,
        }
    tims = tims_rows.group_by("mol_id").agg(
        pl.col("rr_tims").mean().alias("rr_tims"),
        pl.col("cluster").first().alias("cluster"),
    )
    other = other_rows.group_by("mol_id").agg(pl.col("rr_other").mean().alias("rr_other"))
    paired = tims.join(other, on="mol_id", how="inner").sort("mol_id")
    if not paired.height:
        return {
            "pairs": 0,
            "clusters": 0,
            "rr_tims": float("nan"),
            "rr_other": float("nan"),
            "gap": float("nan"),
            "se": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "tims_synth_bias": False,
        }
    rt = paired["rr_tims"].to_numpy().astype(np.float64)
    ro = paired["rr_other"].to_numpy().astype(np.float64)
    diff = rt - ro
    clu = paired["cluster"].to_numpy()
    mean_t = float(rt.mean())
    mean_o = float(ro.mean())
    gap = float(mean_t - mean_o)
    st = _cluster_boot(diff, np.ones(len(diff), dtype=np.float64), clu, draws=draws, seed=seed)
    hi = float(st["hi"])
    return {
        "pairs": paired.height,
        "clusters": int(st["clusters"]),
        "rr_tims": mean_t,
        "rr_other": mean_o,
        "gap": gap,
        "se": float(st["se"]),
        "lo": float(st["lo"]),
        "hi": hi,
        "tims_synth_bias": bool(paired.height >= 10 and gap < TIMS_SYNTH_BIAS_THRESHOLD and (not np.isfinite(hi) or hi < 0.0)),
    }


def _ivw_combine(parts: list[tuple[float, float, int, int]]) -> dict:
    valid = [(m, se, b, c) for m, se, b, c in parts if b > 0 and np.isfinite(m)]
    if not valid:
        return {"bags": 0, "clusters": 0, "rr": float("nan"), "se": float("nan")}
    if len(valid) == 1:
        m, se, b, c = valid[0]
        eff_se = se if (c >= 2 and np.isfinite(se)) else float(np.sqrt(0.25 / max(c, 1)))
        return {"bags": b, "clusters": c, "rr": float(np.clip(m, 0.0, 1.0)), "se": eff_se}
    eff_var = np.array(
        [(se * se + 0.04 / max(c, 1)) if (c >= 2 and np.isfinite(se)) else (0.25 / max(c, 1)) for _, se, _, c in valid],
        dtype=np.float64,
    )
    inv_var = 1.0 / eff_var
    w = inv_var / inv_var.sum()
    mean = float(np.clip(sum(wi * p[0] for wi, p in zip(w, valid, strict=True)), 0.0, 1.0))
    se = float(np.sqrt(np.sum((w**2) * eff_var)))
    return {"bags": sum(p[2] for p in valid), "clusters": sum(p[3] for p in valid), "rr": mean, "se": se}


def _apply_delta(stat: dict, offset_info: dict) -> dict:
    if stat["bags"] == 0 or not np.isfinite(stat["rr"]):
        return stat
    d = offset_info.get("delta", float("nan"))
    if not np.isfinite(d):
        return stat
    rr = float(np.clip(stat["rr"] + d, 0.0, 1.0))
    se_s = 0.0 if not np.isfinite(stat["se"]) else stat["se"]
    se_d = offset_info.get("se_delta", float("nan"))
    se_d = 0.0 if not np.isfinite(se_d) else se_d
    se = float(np.hypot(se_s, se_d))
    return {"bags": stat["bags"], "clusters": stat["clusters"], "rr": rr, "se": se}


def _stat_eq_fame3(frame: pl.DataFrame, draws: int, seed: int) -> dict:
    if not frame.height or "literature" not in frame.columns:
        return _stat_from_frame(frame, draws, seed)
    tagged = frame.with_columns(
        _fbin=pl.when(pl.col("literature") <= 100.0)
        .then(pl.lit("le100"))
        .when(pl.col("literature") <= 1000.0)
        .then(pl.lit("101_1000"))
        .otherwise(pl.lit("gt1000")),
    )
    weighted = tagged.with_columns(_w=pl.col("design_weight") / pl.col("design_weight").sum().over("_fbin"))
    return _cluster_boot(weighted["rr"].to_numpy(), weighted["_w"].to_numpy(), weighted["cluster"].to_numpy(), draws=draws, seed=seed)


def summarize_system(
    annotated: pl.DataFrame,
    rr_class: pl.DataFrame,
    rr_all: pl.DataFrame,
    *,
    mode: str = "timstof_primary",
    fold: int | None = None,
    draws: int = 2000,
    seed: int = SEED,
    c1_fame_reweight: bool = False,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    j_class = base.join(rr_class.select("bag", "rr"), on="bag", how="inner")
    j_all = base.join(rr_all.select("bag", "rr"), on="bag", how="inner")

    f_c1_np = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims"))
    c1_np_raw = _stat_from_frame(f_c1_np, draws, seed + 1)
    c1_np_eq3 = _stat_eq_fame3(f_c1_np, draws, seed + 13)
    c1_np = c1_np_eq3 if c1_fame_reweight else c1_np_raw

    f_c1_other = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "other") & pl.col("tims"))
    c1_other = _stat_from_frame(f_c1_other, draws, seed + 2)
    c1_other_in_cat = _stat_from_frame(f_c1_other.filter(~pl.col("absent")), draws, seed + 14)
    c1_other_absent = _stat_from_frame(f_c1_other.filter(pl.col("absent")), draws, seed + 15)

    f_np_hi_tims = j_all.filter(
        (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") > MODLIT_THRESHOLD)
    )
    f_np_mod_tims = j_all.filter(
        (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") <= MODLIT_THRESHOLD)
    )
    c2_np_hi_tims = _stat_from_frame(f_np_hi_tims, draws, seed + 3)
    c2_np_mod_tims = _stat_from_frame(f_np_mod_tims, draws, seed + 17)
    f_np_hi_pub = j_all.filter(
        (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") > MODLIT_THRESHOLD)
    )
    f_np_mod_pub = j_all.filter(
        (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") <= MODLIT_THRESHOLD)
    )
    c2_np_hi_pub = _stat_from_frame(f_np_hi_pub, draws, seed + 4, equal_cell_weights=True)
    c2_np_mod_pub = _stat_from_frame(f_np_mod_pub, draws, seed + 18, equal_cell_weights=True)
    f_np_lo_unpaired = j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit"))
    f_np_lo_removed = j_all.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit"))
    c2_np_lo_unpaired = _stat_from_frame(f_np_lo_unpaired, draws, seed + 5)
    c2_np_lo_removed = _stat_from_frame(f_np_lo_removed, draws, seed + 6)
    c2_np_lo_tims = _stat_from_frame(pl.concat([f_np_lo_unpaired, f_np_lo_removed], how="vertical"), draws, seed + 16)
    f_np_lo_pub = j_all.filter(
        (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_lowlit")
    )
    c2_np_lo_pub = _stat_from_frame(f_np_lo_pub, draws, seed + 7, equal_cell_weights=True)
    f_not_pc = j_all.filter(pl.col("population") == panel.NOT_PUBCHEM)
    c2_np_not_pc_raw = _stat_from_frame(f_not_pc, draws, seed + 8)
    f_other_hi = j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "other") & (~pl.col("tims")) & (pl.col("cat_stratum") == "pc_highlit"))
    c2_other_hi_raw = _stat_from_frame(f_other_hi, draws, seed + 9, equal_cell_weights=True)
    c2_other_lo = _stat_from_frame(
        j_all.filter((pl.col("class") == 2) & (pl.col("cell") == "present|other|timstof") & (pl.col("cat_stratum") == "pc_lowlit")),
        draws,
        seed + 10,
    )
    c3_np = _stat_from_frame(j_all.filter((pl.col("class") == 3) & (pl.col("kind") == "np")), draws, seed + 11)
    c3_other = _stat_from_frame(j_all.filter((pl.col("class") == 3) & (pl.col("kind") == "other") & pl.col("tims")), draws, seed + 12)

    off_not_pc = _paired_inst_ratio(base, rr_all, "pc_highlit", domain_shares=_domain_shares(f_not_pc), draws=draws, seed=seed + 20)
    off_other_hi = _paired_inst_ratio(base, rr_all, "pc_highlit", domain_shares=_domain_shares(f_other_hi), draws=draws, seed=seed + 21)
    off_lo = _paired_inst_ratio(base, rr_all, "pc_lowlit", domain_shares=_domain_shares(f_np_lo_pub), draws=draws, seed=seed + 22)
    tims_gap = paired_np_tims_gap(base, rr_all, fold=None, draws=draws, seed=seed + 23)

    if mode == "timstof_primary":
        c2_np_hi = c2_np_hi_tims
        c2_np_mod = c2_np_mod_tims
        c2_np_lo = c2_np_lo_tims
        c2_np_not_pc = c2_np_not_pc_raw
        c2_other_hi = c2_other_hi_raw
    elif mode == "inst_adjusted":
        c2_np_hi = c2_np_hi_tims
        c2_np_mod = c2_np_mod_tims
        use_off_lo = off_lo if off_lo["pairs"] >= 10 else off_not_pc
        pub_lo_adj = _apply_delta(c2_np_lo_pub, use_off_lo)
        c2_np_lo = _ivw_combine([
            (c2_np_lo_tims["rr"], c2_np_lo_tims["se"], c2_np_lo_tims["bags"], c2_np_lo_tims["clusters"]),
            (pub_lo_adj["rr"], pub_lo_adj["se"], pub_lo_adj["bags"], pub_lo_adj["clusters"]),
        ])
        c2_np_not_pc = _apply_delta(c2_np_not_pc_raw, off_not_pc)
        c2_other_hi = _apply_delta(c2_other_hi_raw, off_other_hi)
    else:
        raise ValueError(f"unknown mode: {mode}")

    strata = {
        "c1_np": c1_np,
        "c1_other": c1_other,
        "c2_np_highlit": c2_np_hi,
        "c2_np_modlit": c2_np_mod,
        "c2_np_lowlit": c2_np_lo,
        "c2_np_not_pc": c2_np_not_pc,
        "c2_other_highlit": c2_other_hi,
        "c2_other_lowlit": c2_other_lo,
        "c3_np": c3_np,
        "c3_other": c3_other,
    }
    return {
        "mode": mode,
        "fold": fold,
        "c1_fame_reweight": c1_fame_reweight,
        "scored_class_bags": j_class.height,
        "scored_all_bags": j_all.height,
        "strata": strata,
        "vector": [float(strata[k]["rr"]) for k in STRATA],
        "se_vector": [0.0 if not np.isfinite(strata[k]["se"]) else float(strata[k]["se"]) for k in STRATA],
        "paired_ratio": {"not_pc_domain": off_not_pc, "other_hi_domain": off_other_hi, "lowlit_domain": off_lo},
        "paired_np_tims_gap": tims_gap,
        "raw": {
            "c1_np_raw": c1_np_raw,
            "c1_np_eq3": c1_np_eq3,
            "c1_other_in_cat": c1_other_in_cat,
            "c1_other_absent": c1_other_absent,
            "c2_np_hi_tims": c2_np_hi_tims,
            "c2_np_hi_pub": c2_np_hi_pub,
            "c2_np_mod_tims": c2_np_mod_tims,
            "c2_np_mod_pub": c2_np_mod_pub,
            "c2_np_lo_unpaired": c2_np_lo_unpaired,
            "c2_np_lo_removed": c2_np_lo_removed,
            "c2_np_lo_tims": c2_np_lo_tims,
            "c2_np_lo_pub": c2_np_lo_pub,
            "c2_np_not_pc_raw": c2_np_not_pc_raw,
            "c2_other_hi_raw": c2_other_hi_raw,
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


def _is_feasible(x: np.ndarray, constraints: LinearConstraints | None, tol: float = 1e-6) -> bool:
    if not np.all(np.isfinite(x)):
        return False
    if float(x.min()) < -tol or abs(float(x.sum()) - 1.0) > tol:
        return False
    return constraints is None or bool((constraints.g @ x <= constraints.h + tol).all())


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
    if (sw < 0.0).any():
        raise ValueError("sample_weights must be non-negative")
    center = np.full(n, 1.0 / n, dtype=np.float64) if prior_w is None else np.asarray(prior_w, dtype=np.float64)
    x_feas = _feasible_point(n, constraints)
    a_w = a * np.sqrt(sw)[:, None]
    y_w = y * np.sqrt(sw)

    def obj(w: np.ndarray) -> float:
        r = a_w @ w - y_w
        d = w - center
        return float(0.5 * (r @ r) + 0.5 * ridge * (d @ d))

    def grad(w: np.ndarray) -> np.ndarray:
        r = a_w @ w - y_w
        return a_w.T @ r + ridge * (w - center)

    cons = [{"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda _: np.ones(n, dtype=np.float64)}]
    if constraints is not None:
        cons.append({"type": "ineq", "fun": lambda w: constraints.h - constraints.g @ w, "jac": lambda _: -constraints.g})
    bounds = [(0.0, 1.0)] * n
    best_x = x_feas.copy()
    best_val = obj(best_x)
    starts = [x_feas, center] if _is_feasible(center, constraints) else [x_feas, np.full(n, 1.0 / n, dtype=np.float64)]
    for x0 in starts:
        res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
        if not np.all(np.isfinite(res.x)):
            continue
        cand = np.asarray(res.x, dtype=np.float64)
        clipped = np.clip(cand, 0.0, 1.0)
        s = float(clipped.sum())
        if s > 0.0:
            clipped = clipped / s
        for x in (clipped, cand):
            if _is_feasible(x, constraints) and obj(x) < best_val:
                best_x = x
                best_val = obj(x)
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
    if not np.isfinite(slack):
        return float("nan"), float("nan")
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
    conc, total = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dy = y_true[i] - y_true[j]
            if abs(dy) < 1e-9:
                continue
            total += 1
            dp = y_pred[i] - y_pred[j]
            if abs(dp) < 1e-9:
                conc += 0.5
            elif dy * dp > 0:
                conc += 1.0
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
    s_min = min_feasible_slack(a, y, constraints=constraints)
    eff_slack = s_min + slack if np.isfinite(s_min) else float("nan")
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
        fam = families.get(name, name)
        cons_i = constraints.excluding_systems({name}, {fam}) if constraints is not None else None
        keep = np.arange(len(names)) != i
        w_i = fit_simplex(a[keep], y[keep], constraints=cons_i, ridge=ridge)
        p_i = float(a[i] @ w_i)
        loo_pred[i] = p_i
        s_min_i = min_feasible_slack(a[keep], y[keep], constraints=cons_i)
        s_i = s_min_i + slack if np.isfinite(s_min_i) else float("nan")
        lo, hi = admissible_interval(a[keep], y[keep], a[i], slack=s_i, constraints=cons_i)
        pred_se = float(np.sqrt(np.sum((w_i * se_mat[i]) ** 2)))
        loo_detail[name] = {
            "family": fam,
            "public": float(y[i]),
            "predicted": p_i,
            "residual": float(p_i - y[i]),
            "panel_se_indep": pred_se,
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
            cons_f = constraints.excluding_families({fam}) if constraints is not None else None
            keep = np.array([families.get(n, n) != fam for n in names], dtype=bool)
            if int(keep.sum()) < 2:
                continue
            w_f = fit_simplex(a[keep], y[keep], constraints=cons_f, ridge=ridge)
            p_f = float(a[i] @ w_f)
            s_min_f = min_feasible_slack(a[keep], y[keep], constraints=cons_f)
            s_f = s_min_f + slack if np.isfinite(s_min_f) else float("nan")
            lo, hi = admissible_interval(a[keep], y[keep], a[i], slack=s_f, constraints=cons_f)
            pred_se = float(np.sqrt(np.sum((w_f * se_mat[i]) ** 2)))
            lofo_y.append(float(y[i]))
            lofo_p.append(p_f)
            lofo_detail[name] = {
                "family": fam,
                "public": float(y[i]),
                "predicted": p_f,
                "residual": float(p_f - y[i]),
                "panel_se_indep": pred_se,
                "admissible": [lo, hi],
                "width": float(hi - lo),
                "within_noise": bool(np.isfinite(lo) and lo - noise <= y[i] <= hi + noise),
                "point_within_noise": bool(abs(p_f - y[i]) <= noise),
            }

    return {
        "systems": names,
        "constrained": constraints is not None,
        "ridge": ridge,
        "min_feasible_slack": float(s_min),
        "effective_slack": float(eff_slack),
        "weights": {s: float(w_full[j]) for j, s in enumerate(STRATA)},
        "weight_ranges": w_ranges,
        "in_sample": in_sample,
        "loo": {**_regression_metrics(y, loo_pred), "by_system": loo_detail},
        "lofo": (
            {**_regression_metrics(np.array(lofo_y), np.array(lofo_p)), "by_system": lofo_detail}
            if len(lofo_y) >= 2
            else {"skipped": "fewer than 2 leave-one-family-out predictions"}
        ),
    }


def _stratum_frames(
    base: pl.DataFrame,
    j_class: pl.DataFrame,
    j_all: pl.DataFrame,
    *,
    c1_fame_reweight: bool = False,
) -> dict[str, tuple[pl.DataFrame, bool, bool]]:
    f_c1_np = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims"))
    f_c1_other = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "other") & pl.col("tims"))
    f_c2_np_hi = j_all.filter(
        (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") > MODLIT_THRESHOLD)
    )
    f_c2_np_mod = j_all.filter(
        (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") <= MODLIT_THRESHOLD)
    )
    f_c2_np_lo = pl.concat(
        [
            j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit")),
            j_all.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit")),
        ],
        how="vertical",
    )
    f_not_pc = j_all.filter(pl.col("population") == panel.NOT_PUBCHEM)
    f_other_hi = j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "other") & (~pl.col("tims")) & (pl.col("cat_stratum") == "pc_highlit"))
    f_other_lo = j_all.filter((pl.col("class") == 2) & (pl.col("cell") == "present|other|timstof") & (pl.col("cat_stratum") == "pc_lowlit"))
    f_c3_np = j_all.filter((pl.col("class") == 3) & (pl.col("kind") == "np"))
    f_c3_other = j_all.filter((pl.col("class") == 3) & (pl.col("kind") == "other") & pl.col("tims"))
    return {
        "c1_np": (f_c1_np, False, c1_fame_reweight),
        "c1_other": (f_c1_other, False, False),
        "c2_np_highlit": (f_c2_np_hi, False, False),
        "c2_np_modlit": (f_c2_np_mod, False, False),
        "c2_np_lowlit": (f_c2_np_lo, False, False),
        "c2_np_not_pc": (f_not_pc, False, False),
        "c2_other_highlit": (f_other_hi, True, False),
        "c2_other_lowlit": (f_other_lo, False, False),
        "c3_np": (f_c3_np, False, False),
        "c3_other": (f_c3_other, False, False),
    }


def _frame_weights(frame: pl.DataFrame, *, equal_cell_weights: bool, eq_fame3: bool) -> np.ndarray:
    if not frame.height:
        return np.zeros(0, dtype=np.float64)
    if eq_fame3 and "literature" in frame.columns:
        tagged = frame.with_columns(
            _fbin=pl.when(pl.col("literature") <= 100.0)
            .then(pl.lit("le100"))
            .when(pl.col("literature") <= 1000.0)
            .then(pl.lit("101_1000"))
            .otherwise(pl.lit("gt1000")),
        )
        return tagged.with_columns(_w=pl.col("design_weight") / pl.col("design_weight").sum().over("_fbin"))["_w"].to_numpy()
    if equal_cell_weights:
        return frame.with_columns(_w=pl.col("design_weight") / pl.col("design_weight").mean().over("cell"))["_w"].to_numpy()
    return frame["design_weight"].to_numpy().astype(np.float64)


def compare_systems(
    annotated: pl.DataFrame,
    rr_a_class: pl.DataFrame,
    rr_a_all: pl.DataFrame,
    rr_b_class: pl.DataFrame,
    rr_b_all: pl.DataFrame,
    weights: dict[str, float] | np.ndarray,
    *,
    a_fit: np.ndarray | None = None,
    y_fit: np.ndarray | None = None,
    slack: float = DEFAULT_SLACK,
    constraints: LinearConstraints | None = None,
    fold: int | None = None,
    draws: int = 2000,
    seed: int = SEED,
    c1_fame_reweight: bool = False,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    j_class = (
        base.join(rr_a_class.select("bag", rr_a=pl.col("rr")), on="bag", how="inner")
        .join(rr_b_class.select("bag", rr_b=pl.col("rr")), on="bag", how="inner")
        .with_columns(diff=pl.col("rr_b") - pl.col("rr_a"))
    )
    j_all = (
        base.join(rr_a_all.select("bag", rr_a=pl.col("rr")), on="bag", how="inner")
        .join(rr_b_all.select("bag", rr_b=pl.col("rr")), on="bag", how="inner")
        .with_columns(diff=pl.col("rr_b") - pl.col("rr_a"))
    )
    w_vec = np.array([float(weights[s]) for s in STRATA], dtype=np.float64) if isinstance(weights, dict) else np.asarray(weights, dtype=np.float64)
    sframes = _stratum_frames(base, j_class, j_all, c1_fame_reweight=c1_fame_reweight)

    all_clusters = np.unique(
        np.concatenate(
            [f["cluster"].to_numpy() for f, _, _ in sframes.values() if f.height]
            or [np.zeros(0, dtype=np.int64)]
        )
    )
    m = len(all_clusters)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, m, size=(draws, m)) if (m >= 2 and draws > 0) else None

    per_stratum: dict[str, dict] = {}
    diff_vec = np.zeros(len(STRATA), dtype=np.float64)
    c12_mask = np.array([s in C12_STRATA for s in STRATA], dtype=bool)
    boot_total = np.zeros(draws, dtype=np.float64) if boot_idx is not None else None
    boot_c12 = np.zeros(draws, dtype=np.float64) if boot_idx is not None else None

    for j, name in enumerate(STRATA):
        frame, eq_cell, eq_f3 = sframes[name]
        if not frame.height:
            per_stratum[name] = {"bags": 0, "clusters": 0, "rr_a": float("nan"), "rr_b": float("nan"), "delta": 0.0, "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
            continue
        fw = _frame_weights(frame, equal_cell_weights=eq_cell, eq_fame3=eq_f3)
        ra = frame["rr_a"].to_numpy().astype(np.float64)
        rb = frame["rr_b"].to_numpy().astype(np.float64)
        dv = rb - ra
        w_sum = float(fw.sum())
        mean_a = float((fw * ra).sum() / w_sum)
        mean_b = float((fw * rb).sum() / w_sum)
        delta = mean_b - mean_a
        diff_vec[j] = delta
        clu = frame["cluster"].to_numpy()
        n_clu = int(np.unique(clu).size)
        if boot_idx is not None and n_clu >= 2:
            pos = np.searchsorted(all_clusters, clu)
            cw = np.bincount(pos, weights=fw, minlength=m)
            cd = np.bincount(pos, weights=fw * dv, minlength=m)
            den = cw[boot_idx].sum(axis=1)
            num = cd[boot_idx].sum(axis=1)
            bd = np.where(den > 1e-12, num / np.maximum(den, 1e-12), delta)
            lo, hi = np.quantile(bd, (0.025, 0.975))
            se = float(bd.std(ddof=1))
            boot_total += w_vec[j] * bd
            if c12_mask[j]:
                boot_c12 += w_vec[j] * bd
        else:
            se, lo, hi = float("nan"), delta, delta
            if boot_total is not None:
                boot_total += w_vec[j] * delta
                if c12_mask[j]:
                    boot_c12 += w_vec[j] * delta
        per_stratum[name] = {
            "bags": frame.height,
            "clusters": n_clu,
            "rr_a": mean_a,
            "rr_b": mean_b,
            "delta": float(delta),
            "se": se,
            "lo": float(lo),
            "hi": float(hi),
        }

    total_delta = float(w_vec @ diff_vec)
    c12_delta = float((w_vec * c12_mask) @ diff_vec)
    if boot_total is not None:
        t_lo, t_hi = np.quantile(boot_total, (0.025, 0.975))
        t_se = float(boot_total.std(ddof=1))
        c12_lo, c12_hi = np.quantile(boot_c12, (0.025, 0.975))
        c12_se = float(boot_c12.std(ddof=1))
    else:
        t_se, t_lo, t_hi = float("nan"), total_delta, total_delta
        c12_se, c12_lo, c12_hi = float("nan"), c12_delta, c12_delta

    adm_lo = adm_hi = float("nan")
    if a_fit is not None and y_fit is not None:
        adm_lo, adm_hi = admissible_interval(a_fit, y_fit, diff_vec, slack=slack, constraints=constraints)

    return {
        "shared_class_bags": j_class.height,
        "shared_all_bags": j_all.height,
        "shared_clusters": m,
        "delta": total_delta,
        "se": t_se,
        "ci95": [float(t_lo), float(t_hi)],
        "delta_c12": c12_delta,
        "se_c12": c12_se,
        "ci95_c12": [float(c12_lo), float(c12_hi)],
        "admissible_delta": [float(adm_lo), float(adm_hi)],
        "timstof_vs_pub_c2_gap": float(per_stratum["c2_other_lowlit"]["delta"] - per_stratum["c2_np_not_pc"]["delta"]),
        "diff_vector": [float(x) for x in diff_vec],
        "per_stratum": per_stratum,
    }


def _sensitivity_frames(j_class: pl.DataFrame, j_all: pl.DataFrame) -> dict[str, tuple[pl.DataFrame, bool]]:
    f_c1_np = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims"))
    f_c1_other = j_class.filter((pl.col("class") == 1) & (pl.col("kind") == "other") & pl.col("tims"))
    f_np_hi = pl.concat(
        [
            j_all.filter(
                (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") > MODLIT_THRESHOLD)
            ),
            j_all.filter(
                (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") > MODLIT_THRESHOLD)
            ),
        ],
        how="vertical",
    )
    f_np_mod = pl.concat(
        [
            j_all.filter(
                (pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") <= MODLIT_THRESHOLD)
            ),
            j_all.filter(
                (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_highlit") & (pl.col("literature") <= MODLIT_THRESHOLD)
            ),
        ],
        how="vertical",
    )
    f_np_lo = pl.concat(
        [
            j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit")),
            j_all.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & pl.col("tims") & (pl.col("cat_stratum") == "pc_lowlit")),
            j_all.filter(
                (pl.col("class") == 2) & (pl.col("kind") == "np") & (~pl.col("tims")) & pl.col("population").is_null() & (pl.col("cat_stratum") == "pc_lowlit")
            ),
        ],
        how="vertical",
    )
    f_not_pc = j_all.filter(pl.col("population") == panel.NOT_PUBCHEM)
    f_other_hi = j_all.filter((pl.col("class") == 2) & (pl.col("kind") == "other") & (~pl.col("tims")) & (pl.col("cat_stratum") == "pc_highlit"))
    f_other_lo = j_all.filter((pl.col("class") == 2) & (pl.col("cell") == "present|other|timstof") & (pl.col("cat_stratum") == "pc_lowlit"))
    return {
        "c1_np": (f_c1_np, False),
        "c1_other": (f_c1_other, False),
        "c2_np_highlit_pool": (f_np_hi, True),
        "c2_np_modlit_pool": (f_np_mod, True),
        "c2_np_lowlit_pool": (f_np_lo, True),
        "c2_np_not_pc": (f_not_pc, False),
        "c2_other_highlit": (f_other_hi, True),
        "c2_other_lowlit": (f_other_lo, False),
    }


def score_sensitivity_priors(
    annotated: pl.DataFrame,
    rr_class: pl.DataFrame,
    rr_all: pl.DataFrame,
    *,
    fold: int | None = None,
    priors: dict[str, dict[str, float]] = SENSITIVITY_PRIORS,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    j_class = base.join(rr_class.select("bag", "rr"), on="bag", how="inner")
    j_all = base.join(rr_all.select("bag", "rr"), on="bag", how="inner")
    sframes = _sensitivity_frames(j_class, j_all)
    strata: dict[str, dict] = {}
    for name in SENSITIVITY_STRATA:
        frame, eq_cell = sframes[name]
        if not frame.height:
            strata[name] = {"bags": 0, "clusters": 0, "rr": float("nan")}
            continue
        fw = _frame_weights(frame, equal_cell_weights=eq_cell, eq_fame3=False)
        rr = float((fw * frame["rr"].to_numpy().astype(np.float64)).sum() / max(float(fw.sum()), 1e-12))
        strata[name] = {"bags": frame.height, "clusters": int(frame["cluster"].n_unique()), "rr": rr}
    scores: dict[str, float] = {}
    for pname, wmap in priors.items():
        scores[pname] = float(sum(float(wmap[s]) * strata[s]["rr"] for s in SENSITIVITY_STRATA))
    fame_immune = float(sum(float(w) * strata[s]["rr"] for s, w in FAME_IMMUNE_WEIGHTS.items()))
    return {"strata": strata, "scores": scores, "min_score": float(min(scores.values())), "fame_immune": fame_immune}


def compare_sensitivity_priors(
    annotated: pl.DataFrame,
    rr_a_class: pl.DataFrame,
    rr_a_all: pl.DataFrame,
    rr_b_class: pl.DataFrame,
    rr_b_all: pl.DataFrame,
    *,
    fold: int | None = None,
    draws: int = 2000,
    seed: int = SEED,
    priors: dict[str, dict[str, float]] = SENSITIVITY_PRIORS,
) -> dict:
    base = annotated.filter(pl.col("fold") == fold) if fold is not None else annotated
    j_class = base.join(rr_a_class.select("bag", rr_a=pl.col("rr")), on="bag", how="inner").join(
        rr_b_class.select("bag", rr_b=pl.col("rr")), on="bag", how="inner"
    )
    j_all = base.join(rr_a_all.select("bag", rr_a=pl.col("rr")), on="bag", how="inner").join(
        rr_b_all.select("bag", rr_b=pl.col("rr")), on="bag", how="inner"
    )
    sframes = _sensitivity_frames(j_class, j_all)
    all_clusters = np.unique(
        np.concatenate([f["cluster"].to_numpy() for f, _ in sframes.values() if f.height] or [np.zeros(0, dtype=np.int64)])
    )
    m = len(all_clusters)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, m, size=(draws, m)) if (m >= 2 and draws > 0) else None

    per_stratum: dict[str, dict] = {}
    diff_by_s: dict[str, float] = {}
    boot_by_s: dict[str, np.ndarray] = {}
    for name in SENSITIVITY_STRATA:
        frame, eq_cell = sframes[name]
        if not frame.height:
            per_stratum[name] = {"bags": 0, "clusters": 0, "rr_a": float("nan"), "rr_b": float("nan"), "delta": 0.0, "se": float("nan")}
            diff_by_s[name] = 0.0
            if boot_idx is not None:
                boot_by_s[name] = np.zeros(draws, dtype=np.float64)
            continue
        fw = _frame_weights(frame, equal_cell_weights=eq_cell, eq_fame3=False)
        ra = frame["rr_a"].to_numpy().astype(np.float64)
        rb = frame["rr_b"].to_numpy().astype(np.float64)
        w_sum = max(float(fw.sum()), 1e-12)
        ma = float((fw * ra).sum() / w_sum)
        mb = float((fw * rb).sum() / w_sum)
        delta = mb - ma
        diff_by_s[name] = delta
        clu = frame["cluster"].to_numpy()
        n_clu = int(np.unique(clu).size)
        if boot_idx is not None and n_clu >= 2:
            pos = np.searchsorted(all_clusters, clu)
            cw = np.bincount(pos, weights=fw, minlength=m)
            cd = np.bincount(pos, weights=fw * (rb - ra), minlength=m)
            den = cw[boot_idx].sum(axis=1)
            bd = np.where(den > 1e-12, cd[boot_idx].sum(axis=1) / np.maximum(den, 1e-12), delta)
            boot_by_s[name] = bd
            se = float(bd.std(ddof=1))
        else:
            if boot_idx is not None:
                boot_by_s[name] = np.full(draws, delta, dtype=np.float64)
            se = float("nan")
        per_stratum[name] = {"bags": frame.height, "clusters": n_clu, "rr_a": ma, "rr_b": mb, "delta": delta, "se": se}

    scenarios: dict[str, dict] = {}
    for pname, wmap in priors.items():
        d_val = float(sum(float(wmap[s]) * diff_by_s[s] for s in SENSITIVITY_STRATA))
        if boot_idx is not None:
            bt = sum(float(wmap[s]) * boot_by_s[s] for s in SENSITIVITY_STRATA)
            lo, hi = np.quantile(bt, (0.025, 0.975))
            se_p = float(bt.std(ddof=1))
        else:
            lo, hi, se_p = d_val, d_val, float("nan")
        scenarios[pname] = {"delta": d_val, "se": se_p, "ci95": [float(lo), float(hi)]}

    fi_active = {s: float(w) for s, w in FAME_IMMUNE_WEIGHTS.items() if per_stratum[s]["bags"] > 0}
    fi_wsum = sum(fi_active.values())
    if fi_wsum > 0.0:
        fi_delta = float(sum(w * diff_by_s[s] for s, w in fi_active.items()) / fi_wsum)
        if boot_idx is not None:
            bt_fi = sum(w * boot_by_s[s] for s, w in fi_active.items()) / fi_wsum
            fi_lo, fi_hi = np.quantile(bt_fi, (0.025, 0.975))
            fi_se = float(bt_fi.std(ddof=1))
        else:
            fi_lo, fi_hi, fi_se = fi_delta, fi_delta, float("nan")
    else:
        fi_delta, fi_lo, fi_hi, fi_se = 0.0, 0.0, 0.0, float("nan")
    fc2_active = {s: float(w) for s, w in FAME_SENSITIVE_C2_WEIGHTS.items() if per_stratum[s]["bags"] > 0}
    fc2_wsum = sum(fc2_active.values())
    fc2_delta = float(sum(w * diff_by_s[s] for s, w in fc2_active.items()) / fc2_wsum) if fc2_wsum > 0.0 else 0.0
    min_delta = float(min(v["delta"] for v in scenarios.values()))
    min_ci_lo = float(min(v["ci95"][0] for v in scenarios.values()))
    fame_driven = bool(fc2_delta > 0.025 and fi_delta < 0.35 * fc2_delta)
    return {
        "shared_clusters": m,
        "scenarios": scenarios,
        "min_delta": min_delta,
        "min_ci95_lo": min_ci_lo,
        "fame_immune": {"delta": fi_delta, "se": fi_se, "ci95": [float(fi_lo), float(fi_hi)]},
        "fame_sensitive_c2_delta": fc2_delta,
        "fame_driven": fame_driven,
        "passes_gate": bool(min_ci_lo > 0.0 and fi_delta >= -0.005 and not fame_driven),
        "per_stratum": per_stratum,
    }


def evaluate_discounted_calibration(
    vectors: dict[str, list[float]],
    scores: dict[str, float],
    learned: dict[str, bool],
    *,
    families: dict[str, str] | None = None,
    constraints: LinearConstraints | None = None,
    ridge: float = DEFAULT_RIDGE,
    alpha_grid: tuple[float, ...] = tuple(round(0.40 + 0.01 * i, 2) for i in range(61)),
) -> dict:
    names = sorted(k for k in vectors if k in scores and np.all(np.isfinite(vectors[k])))
    if len(names) < 2:
        return {"systems": names, "skipped": "fewer than 2 finite systems"}
    a_raw = np.array([vectors[k] for k in names], dtype=np.float64)
    y = np.array([scores[k] for k in names], dtype=np.float64)
    is_l = np.array([bool(learned.get(k, False)) for k in names], dtype=bool)
    fams = {k: str(families.get(k, k)) if families is not None else k for k in names}
    c23_col = np.array([s not in ("c1_np", "c1_other") for s in STRATA], dtype=bool)

    def _scale_mat(mat: np.ndarray, l_mask: np.ndarray, alpha: float) -> np.ndarray:
        s_mat = np.ones_like(mat)
        s_mat[np.ix_(l_mask, c23_col)] = float(alpha)
        return mat * s_mat

    def _fit_alpha(a_k: np.ndarray, y_k: np.ndarray, l_k: np.ndarray, cons_k: LinearConstraints | None) -> tuple[float, float, np.ndarray]:
        ba, bs = 1.0, float("inf")
        bw = np.full(len(STRATA), 1.0 / len(STRATA), dtype=np.float64)
        grid_k = alpha_grid if bool(l_k.any()) else (1.0,)
        for alpha in grid_k:
            a_sk = _scale_mat(a_k, l_k, alpha)
            sm = min_feasible_slack(a_sk, y_k, constraints=cons_k)
            if sm < bs:
                bs = float(sm)
                ba = float(alpha)
                bw = fit_simplex(a_sk, y_k, constraints=cons_k, ridge=ridge)
        return ba, bs, bw

    best_alpha, best_slack, best_w = _fit_alpha(a_raw, y, is_l, constraints)
    a_best = _scale_mat(a_raw, is_l, best_alpha)
    pred = a_best @ best_w

    loo_pred = np.zeros(len(names), dtype=np.float64)
    for i, name in enumerate(names):
        keep = np.arange(len(names)) != i
        cons_i = constraints.excluding_systems({name}, {fams[name]}) if constraints is not None else None
        ba_i, _, bw_i = _fit_alpha(a_raw[keep], y[keep], is_l[keep], cons_i)
        a_i = _scale_mat(a_raw[i : i + 1], is_l[i : i + 1], ba_i)[0]
        loo_pred[i] = float(a_i @ bw_i)

    unique_fams = sorted(set(fams.values()))
    lofo_y: list[float] = []
    lofo_p: list[float] = []
    if len(unique_fams) >= 2:
        fam_fits: dict[str, tuple[float, np.ndarray]] = {}
        for fam in unique_fams:
            keep = np.array([fams[n] != fam for n in names], dtype=bool)
            if int(keep.sum()) < 2:
                continue
            cons_f = constraints.excluding_families({fam}) if constraints is not None else None
            ba_f, _, bw_f = _fit_alpha(a_raw[keep], y[keep], is_l[keep], cons_f)
            fam_fits[fam] = (ba_f, bw_f)
        for i, name in enumerate(names):
            fit = fam_fits.get(fams[name])
            if fit is None:
                continue
            ba_f, bw_f = fit
            a_i = _scale_mat(a_raw[i : i + 1], is_l[i : i + 1], ba_f)[0]
            lofo_y.append(float(y[i]))
            lofo_p.append(float(a_i @ bw_f))

    return {
        "systems": names,
        "best_alpha": best_alpha,
        "min_feasible_slack": best_slack,
        "weights": {s: float(best_w[j]) for j, s in enumerate(STRATA)},
        "in_sample": _regression_metrics(y, pred),
        "loo": _regression_metrics(y, loo_pred),
        "lofo": (
            _regression_metrics(np.array(lofo_y), np.array(lofo_p))
            if len(lofo_y) >= 2
            else {"skipped": "fewer than 2 leave-one-family-out predictions"}
        ),
        "residuals": {n: round(float(pred[i] - y[i]), 4) for i, n in enumerate(names)},
    }


def judge_issued(issued: pl.DataFrame, table: pl.DataFrame, wanted: pl.DataFrame) -> pl.DataFrame:
    if wanted.is_empty():
        raise ValueError("wanted panel bag set is empty")
    if issued.schema["key"] != table.schema["key"] or issued.schema["molecule_id"] != wanted.schema["molecule_id"]:
        raise TypeError(f"issued schema {issued.schema} mismatches roster/panel key or molecule_id")
    bad = issued.filter(~pl.col("molecule_id").is_in(wanted["molecule_id"].implode()))
    if bad.height:
        raise ValueError(f"issued contains {bad['molecule_id'].n_unique()} molecule_ids outside wanted panel bags")
    truth = wanted.select("bag", "molecule_id").join(table.select("bag", truth=pl.col("key")), on="bag")
    counts = issued.group_by("molecule_id", "rank").agg(pl.len().alias("n_at_rank")).sort("molecule_id", "rank")
    counts = counts.with_columns(better=(pl.col("n_at_rank").cum_sum().over("molecule_id") - pl.col("n_at_rank")).cast(pl.Int64))
    ranked = issued.join(counts, on=["molecule_id", "rank"], how="left").filter(pl.col("better") < MAX_RANK)
    hits = (
        ranked.join(truth, on="molecule_id")
        .filter(pl.col("key") == pl.col("truth"))
        .sort("bag", "better")
        .unique("bag", keep="first")
    )
    if hits.height:
        rr_vals = expected_rr(
            hits["better"].to_numpy(),
            hits["n_at_rank"].to_numpy().astype(np.int64) - 1,
        )
        hits = hits.select("bag").with_columns(rr=pl.Series(rr_vals, dtype=pl.Float64))
    else:
        hits = pl.DataFrame(schema={"bag": truth.schema["bag"], "rr": pl.Float64})
    return truth.select("bag").join(hits, on="bag", how="left").with_columns(pl.col("rr").fill_null(0.0))


def load_rr(
    rr_dir: Path,
    name: str,
    entry: dict,
    table: pl.DataFrame,
    panel_bags: pl.DataFrame,
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    p_cls = rr_dir / f"{name}__class.parquet"
    p_all = rr_dir / f"{name}__all.parquet"
    if p_cls.exists() and p_all.exists():
        rr_cls = pl.read_parquet(p_cls)
        rr_all = pl.read_parquet(p_all)
    else:
        extra = entry.get("panel_issued")
        if not extra or "class" not in extra or "all" not in extra:
            return None, None
        fold_arg = entry.get("fold")
        wanted = panel_bags.filter(pl.col("fold") == fold_arg) if fold_arg is not None else panel_bags
        out = {}
        for arm in ("class", "all"):
            p = Path(extra[arm])
            if not p.is_absolute():
                p = panel.RUNS / p
            if not p.exists():
                return None, None
            issued = pl.read_parquet(p).select("molecule_id", "rank", "key")
            out[arm] = judge_issued(issued, table, wanted)
        rr_cls, rr_all = out["class"], out["all"]
    if set(rr_cls["bag"].to_list()) != set(rr_all["bag"].to_list()):
        raise ValueError(f"{name}: class ({rr_cls.height}) and all ({rr_all.height}) bag sets differ")
    return rr_cls, rr_all
