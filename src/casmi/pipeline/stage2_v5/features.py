"""Decoupled 4-engine (dual-writer v4+v5), domain-shift-invariant rank consensus & prior features for Stage2-v5.3.

Three strictly isolated feature arms (ZERO `pc_sids` across all arms — enforced at runtime):
  - ``noprov``: Pure 4-engine physics + acquisition context + 2-cut support (ZERO DB/catalogue/popularity).
    Core physics consensus (`core_phys_mean_pct`, `core_phys_min_pct`, `core_phys_std_pct`, `core_phys_mean_z`)
    is computed strictly over the 3 core spectral physics engines (`E2E`, `Forward`, `TreeCross`), keeping
    `Writer` completely isolated so writer missingness or domain shifts cannot hijack physics or starve
    `Forward` / `TreeCross`. `phys_max_z` is removed.
    With ``swap_clean=True`` (used on NP500 SwapGuard), replaces structural-prior-bearing ``writer_canon``
    and ``tc_bi`` with formula-prior-subtracted ``writer_pmi`` ONLY.
  - ``nopop``: ``noprov`` + curated DB membership flags + ``is_known_db``/``is_novel_only`` + intrinsic
    ``np_likeness`` + formula structure/DB aggregates (ZERO raw PubChem popularity or organism counts).
  - ``capped_prior``: ``nopop`` + monotone (+1) log-capped Kaggle-present popularity priors (`pc_literature`,
    `pc_synonyms`, `pc_patents`, `pc_n_cids`, `organisms`), their within-query/formula gaps & percentiles,
    and capped formula-level synonym/literature aggregates.

Uses ``PanelFeatureCache`` to precompute static per-panel arrays once across all 5 folds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

ARMS = ("noprov", "nopop", "capped_prior")
GRAPH_PREFIX = "graph_"
MASK_PREFIX = "masked_"

# Raw continuous engine scores that receive training-fold spread_floor standardization & within-query _pct ranks.
ENGINE_STD_COLS = (
    "e2e_rag",
    "e2e_norag",
    "fwd_ll",
    "tc_norag",
    "tc_rag",
    "tc_bi",
    "writer",
    "writer_pmi",
    "writer_v5",
    "writer_v5_pmi",
)

# Optional cheap non-neural Stage-1 shelf scores (used only when include_s1=True; NEVER legacy Stage-2 rankers).
S1_STD_COLS = (
    "s1_inv_max",
    "s1_lib_sim_max",
    "s1_lib_frag_max",
    "s1_ana_max",
    "s1_ana_wmean",
    "s1_fwd_ll",
)

# Strict isolation guards (verified in unit tests).
CURATED_FLAG_COLS = (
    "in_pubchem",
    "in_coconut",
    "in_lotus",
    "in_hmdb",
    "in_chebi",
    "in_lipidmaps",
    "in_npatlas",
    "in_library",
    "generated",
)

# Features cleared on non-NP training copies (exact analogue of casmi.rank.NP_DB).
NP_DB_CLEAR_COLS = (
    "in_coconut",
    "in_lotus",
    "in_hmdb",
    "in_chebi",
    "in_lipidmaps",
    "in_npatlas",
    "n_curated_dbs",
    "generated",
    "n_routes_log",
    "is_novel_only",
    "np_likeness",
    "cap_organisms",
    "formula_np_count",
)

RAW_POPULARITY_COLS = (
    "pc_literature",
    "pc_patents",
    "pc_synonyms",
    "pc_n_cids",
    "pc_sids",
    "coconut_organisms",
    "coconut_collections",
    "lotus_organisms",
    "seed_organisms",
    "seed_literature",
    "guided_seed_literature",
)

# Upper caps on log1p(count) for monotone capped_prior arm (prevents mega-popular drugs from crushing physics).
# Note: pc_sids is explicitly excluded (disallowed spectral-library depositors + absent from Kaggle DB).
POPULARITY_LOG1P_CAPS = {
    "pc_literature": 4.0,   # ~54 papers
    "pc_synonyms": 4.0,     # ~54 synonyms
    "pc_patents": 4.0,      # ~54 patents
    "pc_n_cids": 3.0,       # ~19 CIDs
    "organisms": 3.5,       # ~32 organisms (COCONUT + LOTUS)
}

ACQ_CONTEXT_COLS = (
    "physical_neutral_mass",
    "ce_present",
    "has_negative",
    "has_na",
    "has_cl",
    "max_two_cut_hit",
    "max_forward_explained",
    "n_scans",
    "median_peaks",
)

# Writer coverage/presence flags zeroed (not NaN) when writer is masked, matching an all-NaN writer query.
WRITER_ZERO_MASK_COLS = ("writer_any_finite", "writer_q_coverage")


@dataclass(frozen=True)
class FeatureSpec:
    names: tuple[str, ...]
    monotone: tuple[int, ...]
    arm: str
    include_s1: bool
    include_shelf_flag: bool
    swap_clean: bool = False


@dataclass(frozen=True)
class SpreadFloors:
    cols: tuple[str, ...]
    floors: np.ndarray

    def floor_for(self, col: str) -> float:
        try:
            return float(self.floors[self.cols.index(col)])
        except ValueError:
            return 0.0


@dataclass(frozen=True)
class PanelFeatureCache:
    """Static per-panel arrays shared across all 5 outer folds (zero fold-dependent state)."""

    n_rows: int
    n_q: int
    q_idx: np.ndarray
    q_counts: np.ndarray
    fg_ids: np.ndarray
    fg_counts: np.ndarray
    n_fg: int
    raw_engines: dict[str, np.ndarray]
    raw_s1: dict[str, np.ndarray]
    extra_f64: dict[str, np.ndarray]
    acq_rows: dict[str, np.ndarray]
    flags: dict[str, np.ndarray]
    pop_raw: dict[str, np.ndarray]
    graph: dict[str, np.ndarray]
    graph_writer_masked: dict[str, np.ndarray]

    @classmethod
    def from_panel(cls, rows: pl.DataFrame, queries: pl.DataFrame) -> PanelFeatureCache:
        q_idx, n_q = _query_index(rows, queries)
        fg_ids, fg_counts, n_fg = _formula_group_ids(rows, q_idx)
        q_counts = np.bincount(q_idx, minlength=n_q).astype(np.float64)

        raw_engines = {c: _col_f64(rows, c) for c in ENGINE_STD_COLS}
        raw_s1 = {c: _col_f64(rows, c) for c in S1_STD_COLS}
        extra_f64 = {
            c: _col_f64(rows, c)
            for c in ("e2e_p_absent", "fwd_explained", "two_cut_hit", "in_k128", "s1_fwd_explained", "n_routes", "np_likeness")
        }
        acq_rows = {c: _col_f64(queries, c)[q_idx] for c in ACQ_CONTEXT_COLS}
        flags = {}
        for c in CURATED_FLAG_COLS:
            v = _col_f64(rows, c)
            flags[c] = np.where(np.isfinite(v), (v > 0.0).astype(np.float64), 0.0)
        pop_raw = {
            c: np.maximum(np.nan_to_num(_col_f64(rows, c), nan=0.0), 0.0)
            for c in ("pc_literature", "pc_synonyms", "pc_patents", "pc_n_cids", "coconut_organisms", "lotus_organisms")
        }
        return cls(
            n_rows=len(rows),
            n_q=n_q,
            q_idx=q_idx,
            q_counts=q_counts,
            fg_ids=fg_ids,
            fg_counts=fg_counts,
            n_fg=n_fg,
            raw_engines=raw_engines,
            raw_s1=raw_s1,
            extra_f64=extra_f64,
            acq_rows=acq_rows,
            flags=flags,
            pop_raw=pop_raw,
            graph={c: _col_f64(rows, c) for c in rows.columns if c.startswith(GRAPH_PREFIX)},
            graph_writer_masked={
                c.removeprefix(MASK_PREFIX): _col_f64(rows, c)
                for c in rows.columns if c.startswith(MASK_PREFIX + GRAPH_PREFIX)
            },
        )


def _query_index(rows: pl.DataFrame, queries: pl.DataFrame) -> tuple[np.ndarray, int]:
    qids = queries["qid"].to_numpy()
    rq = rows["qid"].to_numpy()
    q_idx = np.searchsorted(qids, rq)
    if len(rq) and not np.array_equal(qids[q_idx], rq):
        raise ValueError("rows contain qids not present in sorted queries")
    return q_idx, len(qids)


def _col_f64(df: pl.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return df[name].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64, copy=False)


def _query_mean_std(vals: np.ndarray, q_idx: np.ndarray, n_q: int) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(vals)
    q = q_idx[good]
    x = vals[good]
    counts = np.bincount(q, minlength=n_q)
    sums = np.bincount(q, weights=x, minlength=n_q)
    means = np.divide(sums, counts, out=np.zeros(n_q, dtype=np.float64), where=counts > 0)
    centered = x - means[q]
    var = np.bincount(q, weights=centered * centered, minlength=n_q)
    stds = np.sqrt(np.divide(var, counts, out=np.zeros(n_q, dtype=np.float64), where=counts > 0))
    return means, stds


def fit_spread_floors(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    train_query_mask: np.ndarray,
    *,
    include_s1: bool = False,
    cache: PanelFeatureCache | None = None,
) -> SpreadFloors:
    """Compute per-engine median positive within-query std strictly over training queries."""
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    cols = ENGINE_STD_COLS + (S1_STD_COLS if include_s1 else ()) + tuple(cache.graph)
    floors = np.zeros(len(cols), dtype=np.float64)
    channels = cache.raw_engines | cache.raw_s1 | cache.graph
    for i, col in enumerate(cols):
        vals = channels[col]
        _, stds = _query_mean_std(vals, cache.q_idx, cache.n_q)
        pos = train_query_mask & (stds > 0.0)
        if np.any(pos):
            floors[i] = float(np.median(stds[pos]))
    return SpreadFloors(cols=cols, floors=floors)


def _standardize(vals: np.ndarray, q_idx: np.ndarray, n_q: int, floor: float) -> np.ndarray:
    good = np.isfinite(vals)
    if not np.any(good):
        return np.full_like(vals, np.nan)
    means, stds = _query_mean_std(vals, q_idx, n_q)
    denom = np.maximum(stds, floor)[q_idx]
    out = np.full_like(vals, np.nan)
    use = good & (denom > 0.0)
    out[use] = (vals[use] - means[q_idx[use]]) / denom[use]
    flat = good & (denom == 0.0)
    out[flat] = 0.0
    return out


def _query_pct(vals: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
    """Domain-shift-invariant within-query average-tie percentile rank in (0, 1]; NaNs remain NaN.

    Invariant to row ordering (ties receive the exact same average rank).
    """
    good = np.isfinite(vals)
    if not np.any(good):
        return np.full_like(vals, np.nan, dtype=np.float64)
    clean = np.where(good, vals, np.nan)
    df = pl.DataFrame({"q": q_idx, "v": pl.Series(clean, dtype=pl.Float64).fill_nan(None)})
    pct = (
        df.select(
            pl.when(pl.col("v").is_not_null())
            .then(pl.col("v").rank("average").over("q") / pl.col("v").count().over("q").cast(pl.Float64))
            .otherwise(None)
            .alias("pct")
        )["pct"]
        .fill_null(np.nan)
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    return pct


def _group_max_gap(vals: np.ndarray, group_ids: np.ndarray, n_groups: int) -> np.ndarray:
    good = np.isfinite(vals)
    if not np.any(good):
        return np.full_like(vals, np.nan)
    gmax = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(gmax, group_ids[good], vals[good])
    out = np.full_like(vals, np.nan)
    out[good] = vals[good] - gmax[group_ids[good]]
    return out


def _group_max(vals: np.ndarray, group_ids: np.ndarray, n_groups: int) -> np.ndarray:
    good = np.isfinite(vals)
    if not np.any(good):
        return np.full_like(vals, np.nan)
    gmax = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(gmax, group_ids[good], vals[good])
    out = gmax[group_ids]
    out[~np.isfinite(out)] = np.nan
    return out


def _group_sum(vals: np.ndarray, group_ids: np.ndarray, n_groups: int) -> np.ndarray:
    good = np.isfinite(vals)
    gsum = np.bincount(group_ids[good], weights=vals[good], minlength=n_groups) if np.any(good) else np.zeros(n_groups, dtype=np.float64)
    return gsum[group_ids]


def _formula_group_ids(rows: pl.DataFrame, q_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    f = rows["formula"].fill_null("__NONE__") if "formula" in rows.columns else pl.Series(["__NONE__"] * len(rows))
    df_g = pl.DataFrame({"q": q_idx, "f": f})
    codes = df_g.select(pl.struct(["q", "f"]).rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()
    n_g = int(codes.max()) + 1 if len(codes) else 0
    counts = np.bincount(codes, minlength=n_g) if n_g else np.zeros(0, dtype=np.int64)
    return codes, counts[codes] if n_g else np.zeros(0, dtype=np.int64), n_g


def _query_top_and_entropy(vals: np.ndarray, q_idx: np.ndarray, n_q: int) -> tuple[np.ndarray, np.ndarray]:
    tops = np.full(n_q, -1, dtype=np.int64)
    ent = np.full(n_q, np.nan, dtype=np.float64)
    bounds = np.searchsorted(q_idx, np.arange(n_q + 1))
    for q in range(n_q):
        lo, hi = int(bounds[q]), int(bounds[q + 1])
        if hi - lo < 2:
            continue
        seg = vals[lo:hi]
        fin = np.flatnonzero(np.isfinite(seg))
        if len(fin) < 2:
            continue
        s = seg[fin]
        tops[q] = lo + int(fin[int(np.argmax(s))])
        sd = float(np.std(s))
        logits = (s - float(np.max(s))) / sd if sd > 0.0 else np.zeros_like(s)
        p = np.exp(logits)
        p /= p.sum()
        ent[q] = float(-np.sum(p[p > 0.0] * np.log(p[p > 0.0])) / np.log(len(fin)))
    return tops, ent


def clear_np_db_features(X: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Return a copy of X with NP-DB / seed-generation annotations cleared (preserving PubChem & physics)."""
    Xc = X.copy()
    idx = {n: i for i, n in enumerate(spec.names)}
    for col in NP_DB_CLEAR_COLS:
        if col in idx:
            Xc[:, idx[col]] = np.nan if col == "np_likeness" else 0.0
    # Recompute is_known_db from surviving non-NP sources (in_pubchem | in_library).
    if "is_known_db" in idx and "in_pubchem" in idx and "in_library" in idx:
        Xc[:, idx["is_known_db"]] = np.maximum(Xc[:, idx["in_pubchem"]], Xc[:, idx["in_library"]])
    return Xc


def drop_writer_features(
    X: np.ndarray, spec: FeatureSpec, *, graph: np.ndarray | None = None,
) -> np.ndarray:
    """Return a copy of X with all Writer channels masked (matching an all-NaN writer query identically)."""
    Xc = X.copy()
    zero_cols = set(WRITER_ZERO_MASK_COLS)
    for i, name in enumerate(spec.names):
        if name in zero_cols:
            Xc[:, i] = 0.0
        elif name.startswith("writer_"):
            Xc[:, i] = np.nan
    if graph is not None:
        cols = [i for i, name in enumerate(spec.names) if name.startswith(GRAPH_PREFIX)]
        Xc[:, cols] = graph
    return Xc


def masked_graph_features(cache: PanelFeatureCache, floors: SpreadFloors) -> np.ndarray | None:
    """Standardize the graph recomputed with Writer absent for augmentation."""
    if not cache.graph:
        return None
    if cache.graph.keys() != cache.graph_writer_masked.keys():
        raise ValueError("Writer dropout requires a graph computed with Writer scores masked")
    return np.column_stack([
        _standardize(cache.graph_writer_masked[name], cache.q_idx, cache.n_q, floors.floor_for(name))
        for name in cache.graph
    ]).astype(np.float32)


def build_features(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    floors: SpreadFloors,
    *,
    arm: str,
    include_s1: bool = False,
    include_shelf_flag: bool = False,
    swap_clean: bool = False,
    cache: PanelFeatureCache | None = None,
) -> tuple[np.ndarray, FeatureSpec]:
    """Build dense float32 feature matrix and exact monotone constraints for Stage2-v5.3."""
    if arm not in ARMS:
        raise ValueError(f"unknown Stage2-v5 arm {arm!r}; expected one of {ARMS}")
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    q_idx, n_q = cache.q_idx, cache.n_q
    fg_ids, fg_counts, n_fg = cache.fg_ids, cache.fg_counts, cache.n_fg
    n_rows = cache.n_rows

    cols_list: list[tuple[str, int, np.ndarray]] = []

    def add(name: str, mono: int, arr: np.ndarray) -> None:
        cols_list.append((name, mono, np.asarray(arr, dtype=np.float64)))

    # --- 1. Standardized decoupled 4-engine channels + domain-shift-invariant within-query _pct ranks ---
    z: dict[str, np.ndarray] = {}
    pct: dict[str, np.ndarray] = {}
    for c in ENGINE_STD_COLS:
        z[c] = _standardize(cache.raw_engines[c], q_idx, n_q, floors.floor_for(c))
        pct[c] = _query_pct(cache.raw_engines[c], q_idx)

    # Engine A: E2E (rag, norag, pure donor delta, _pct ranks, isomer gap, query gap, p_absent)
    add("e2e_rag_z", 1, z["e2e_rag"])
    add("e2e_rag_pct", 1, pct["e2e_rag"])
    add("e2e_norag_z", 1, z["e2e_norag"])
    add("e2e_norag_pct", 1, pct["e2e_norag"])
    e2e_rag_delta = np.where(
        np.isfinite(z["e2e_rag"]) & np.isfinite(z["e2e_norag"]),
        z["e2e_rag"] - z["e2e_norag"],
        np.nan,
    )
    add("e2e_rag_delta", 0, e2e_rag_delta)
    add("e2e_rag_fgap", 1, _group_max_gap(z["e2e_rag"], fg_ids, n_fg))
    add("e2e_rag_qgap", 1, _group_max_gap(z["e2e_rag"], q_idx, n_q))
    add("e2e_p_absent", 0, cache.extra_f64["e2e_p_absent"])

    # Engine B: Forward (ll, _pct rank, isomer gap, query gap, explained, explained gap)
    add("fwd_ll_z", 1, z["fwd_ll"])
    add("fwd_ll_pct", 1, pct["fwd_ll"])
    add("fwd_ll_fgap", 1, _group_max_gap(z["fwd_ll"], fg_ids, n_fg))
    add("fwd_ll_qgap", 1, _group_max_gap(z["fwd_ll"], q_idx, n_q))
    fwd_exp = cache.extra_f64["fwd_explained"]
    add("fwd_explained", 1, fwd_exp)
    add("fwd_explained_qgap", 1, _group_max_gap(fwd_exp, q_idx, n_q))

    # Engine C: TreeCross (norag, rag, _pct ranks, pure donor delta, isomer gaps, query gap, optional bi)
    add("tc_norag_z", 1, z["tc_norag"])
    add("tc_norag_pct", 1, pct["tc_norag"])
    add("tc_rag_z", 1, z["tc_rag"])
    add("tc_rag_pct", 1, pct["tc_rag"])
    tc_rag_delta = np.where(
        np.isfinite(z["tc_rag"]) & np.isfinite(z["tc_norag"]),
        z["tc_rag"] - z["tc_norag"],
        np.nan,
    )
    add("tc_rag_delta", 0, tc_rag_delta)
    add("tc_norag_fgap", 1, _group_max_gap(z["tc_norag"], fg_ids, n_fg))
    add("tc_rag_fgap", 1, _group_max_gap(z["tc_rag"], fg_ids, n_fg))
    tc_primary = np.where(np.isfinite(z["tc_rag"]), z["tc_rag"], z["tc_norag"])
    tc_primary_pct = np.where(np.isfinite(pct["tc_rag"]), pct["tc_rag"], pct["tc_norag"])
    add("tc_primary_pct", 1, tc_primary_pct)
    add("tc_primary_qgap", 1, _group_max_gap(tc_primary, q_idx, n_q))
    if not swap_clean:
        # tc_bi carries a candidate structural prior (NP500 perm=0.120, rho=0.40); omit in swap_clean physics arm.
        add("tc_bi_z", 1, z["tc_bi"])

    # Engine D: Dual-Writer (kept strictly SEPARATE from core 3-engine physics consensus so it cannot hijack physics)
    if swap_clean:
        # Strict SwapGuard physics hygiene: use formula-prior-subtracted blind writer_pmi ONLY (perm <= 0.100).
        add("writer_pmi_z", 1, z["writer_pmi"])
        add("writer_pmi_pct", 1, pct["writer_pmi"])
        add("writer_pmi_fgap", 1, _group_max_gap(z["writer_pmi"], fg_ids, n_fg))
        add("writer_pmi_qgap", 1, _group_max_gap(z["writer_pmi"], q_idx, n_q))
        w_fin = np.isfinite(cache.raw_engines["writer_pmi"]).astype(np.float64)
    else:
        add("writer_z", 1, z["writer"])
        add("writer_pct", 1, pct["writer"])
        add("writer_fgap", 1, _group_max_gap(z["writer"], fg_ids, n_fg))
        add("writer_qgap", 1, _group_max_gap(z["writer"], q_idx, n_q))
        add("writer_pmi_z", 1, z["writer_pmi"])
        add("writer_pmi_fgap", 1, _group_max_gap(z["writer_pmi"], fg_ids, n_fg))
        add("writer_v5_z", 1, z["writer_v5"])
        add("writer_v5_pct", 1, pct["writer_v5"])
        add("writer_v5_fgap", 1, _group_max_gap(z["writer_v5"], fg_ids, n_fg))
        add("writer_v5_qgap", 1, _group_max_gap(z["writer_v5"], q_idx, n_q))
        add("writer_v5_pmi_z", 1, z["writer_v5_pmi"])
        add("writer_v5_pmi_fgap", 1, _group_max_gap(z["writer_v5_pmi"], fg_ids, n_fg))
        # Orthogonal v4+v5 consensus channel (z-blend + pct-blend).
        both_w = np.isfinite(z["writer"]) & np.isfinite(z["writer_v5"])
        w_blend = np.where(
            both_w,
            0.5 * (z["writer"] + z["writer_v5"]),
            np.where(np.isfinite(z["writer_v5"]), z["writer_v5"], z["writer"]),
        )
        both_wp = np.isfinite(pct["writer"]) & np.isfinite(pct["writer_v5"])
        wp_blend = np.where(
            both_wp,
            0.5 * (pct["writer"] + pct["writer_v5"]),
            np.where(np.isfinite(pct["writer_v5"]), pct["writer_v5"], pct["writer"]),
        )
        add("writer_v4v5_mean_z", 1, w_blend)
        add("writer_v4v5_mean_pct", 1, wp_blend)
        add("writer_v4v5_fgap", 1, _group_max_gap(w_blend, fg_ids, n_fg))
        w_fin = (np.isfinite(cache.raw_engines["writer"]) | np.isfinite(cache.raw_engines["writer_v5"])).astype(np.float64)

    # Explicit writer availability gating (zeroed by drop_writer_features to match all-NaN writer queries exactly).
    add("writer_any_finite", 0, w_fin)
    w_q_cov = np.bincount(q_idx, weights=w_fin, minlength=n_q) / np.maximum(cache.q_counts, 1.0)
    add("writer_q_coverage", 0, w_q_cov[q_idx])

    # --- 2. Core 3-Engine Physics Consensus (E2E + Forward + TreeCross ONLY; bounded rank consensus, NO phys_max_z) ---
    two_cut = cache.extra_f64["two_cut_hit"]
    add("two_cut_hit", 1, two_cut)
    add("two_cut_qgap", 1, _group_max_gap(two_cut, q_idx, n_q))

    core_z_mat = np.column_stack((z["e2e_rag"], z["fwd_ll"], tc_primary))
    fin_z = np.isfinite(core_z_mat)
    n_core = fin_z.sum(axis=1).astype(np.float64)
    sum_z = np.where(fin_z, core_z_mat, 0.0).sum(axis=1)
    mean_z = np.divide(sum_z, n_core, out=np.full(n_rows, np.nan), where=n_core > 0)
    var_z = np.where(fin_z, (core_z_mat - np.nan_to_num(mean_z, nan=0.0)[:, None]) ** 2, 0.0).sum(axis=1)
    std_z = np.sqrt(np.divide(var_z, n_core, out=np.full(n_rows, np.nan), where=n_core > 1))
    min_z = np.where(n_core > 0, np.min(np.where(fin_z, core_z_mat, np.inf), axis=1), np.nan)
    add("core_phys_mean_z", 1, mean_z)
    add("core_phys_min_z", 1, min_z)
    add("core_phys_std_z", 0, std_z)
    add("core_n_engines", 0, n_core)

    core_pct_mat = np.column_stack((pct["e2e_rag"], pct["fwd_ll"], tc_primary_pct))
    fin_p = np.isfinite(core_pct_mat)
    n_p = fin_p.sum(axis=1).astype(np.float64)
    sum_p = np.where(fin_p, core_pct_mat, 0.0).sum(axis=1)
    mean_p = np.divide(sum_p, n_p, out=np.full(n_rows, np.nan), where=n_p > 0)
    var_p = np.where(fin_p, (core_pct_mat - np.nan_to_num(mean_p, nan=0.0)[:, None]) ** 2, 0.0).sum(axis=1)
    std_p = np.sqrt(np.divide(var_p, n_p, out=np.full(n_rows, np.nan), where=n_p > 1))
    min_p = np.where(n_p > 0, np.min(np.where(fin_p, core_pct_mat, np.inf), axis=1), np.nan)
    add("core_phys_mean_pct", 1, mean_p)
    add("core_phys_min_pct", 1, min_p)
    add("core_phys_std_pct", 0, std_p)

    rag_agree = np.where(
        np.isfinite(e2e_rag_delta) & np.isfinite(tc_rag_delta),
        0.5 * (e2e_rag_delta + tc_rag_delta),
        np.nan,
    )
    add("rag_agree_delta", 0, rag_agree)

    if include_shelf_flag:
        in_k128 = cache.extra_f64["in_k128"]
        add("in_k128", 0, np.where(np.isfinite(in_k128), in_k128, 1.0))

    # --- 3. Optional cheap Stage-1 shelf signals (never legacy Stage-2 rankers!) ---
    if include_s1:
        for c in S1_STD_COLS:
            sc_z = _standardize(cache.raw_s1[c], q_idx, n_q, floors.floor_for(c))
            add(f"{c}_z", 1, sc_z)
            add(f"{c}_qgap", 1, _group_max_gap(sc_z, q_idx, n_q))
            if c in ("s1_inv_max", "s1_ana_max", "s1_ana_wmean", "s1_fwd_ll", "s1_lib_sim_max"):
                add(f"{c}_pct", 1, _query_pct(cache.raw_s1[c], q_idx))
        add("s1_fwd_explained", 1, cache.extra_f64["s1_fwd_explained"])

    # --- 4. Continuous acquisition-physics context (query-level, monotone 0) ---
    for c in ACQ_CONTEXT_COLS:
        add(c, 0, cache.acq_rows[c])

    e2e_top, e2e_ent = _query_top_and_entropy(z["e2e_rag"], q_idx, n_q)
    fwd_top, fwd_ent = _query_top_and_entropy(z["fwd_ll"], q_idx, n_q)
    tc_top, _ = _query_top_and_entropy(tc_primary, q_idx, n_q)
    add("e2e_fwd_top_agree", 0, ((e2e_top >= 0) & (fwd_top >= 0) & (e2e_top == fwd_top)).astype(np.float64)[q_idx])
    add("e2e_tc_top_agree", 0, ((e2e_top >= 0) & (tc_top >= 0) & (e2e_top == tc_top)).astype(np.float64)[q_idx])
    add("e2e_entropy", 0, e2e_ent[q_idx])
    add("fwd_entropy", 0, fwd_ent[q_idx])

    # --- 5. Curated DB membership, intrinsic NP-likeness & formula-level structure/DB aggregates (nopop & capped_prior ONLY) ---
    if arm in ("nopop", "capped_prior"):
        curated_sum = np.zeros(n_rows, dtype=np.float64)
        for c in CURATED_FLAG_COLS:
            v = cache.flags[c]
            mono = 1 if c == "in_pubchem" else 0
            add(c, mono, v)
            if c in ("in_coconut", "in_lotus", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"):
                curated_sum += v
        is_known = np.maximum.reduce(
            (cache.flags["in_pubchem"], cache.flags["in_coconut"], cache.flags["in_lotus"], cache.flags["in_library"])
        )
        is_novel_only = ((is_known <= 0.0) & (cache.flags["generated"] > 0.0)).astype(np.float64)
        add("is_known_db", 1, is_known)
        add("is_novel_only", 0, is_novel_only)
        add("n_curated_dbs", 1, curated_sum)
        n_routes = cache.extra_f64["n_routes"]
        add("n_routes_log", 0, np.log1p(np.maximum(np.where(np.isfinite(n_routes), n_routes, 0.0), 0.0)))
        add("np_likeness", 0, cache.extra_f64["np_likeness"])
        fg_cnt_f = fg_counts.astype(np.float64)
        add("log_formula_n_cands", 0, np.log1p(fg_cnt_f))
        add("formula_share", 0, fg_cnt_f / np.maximum(cache.q_counts[q_idx], 1.0))
        # Formula-level PubChem & NP counts (PubChem survives NP clearing; NP count is zeroed by clear_np_db_features).
        f_pub_sum = _group_sum(cache.flags["in_pubchem"], fg_ids, n_fg)
        add("formula_pub_share", 0, f_pub_sum / np.maximum(fg_cnt_f, 1.0))
        add("formula_pub_count", 0, np.log1p(f_pub_sum))
        any_np_flag = np.maximum(cache.flags["in_coconut"], cache.flags["in_lotus"])
        add("formula_np_count", 0, np.log1p(_group_sum(any_np_flag, fg_ids, n_fg)))

    # --- 6. Monotone log-capped popularity priors + _pct & formula aggregates (capped_prior ONLY; strictly Kaggle-present) ---
    if arm == "capped_prior":
        cap_lit = np.minimum(np.log1p(cache.pop_raw["pc_literature"]), POPULARITY_LOG1P_CAPS["pc_literature"])
        cap_syn = np.minimum(np.log1p(cache.pop_raw["pc_synonyms"]), POPULARITY_LOG1P_CAPS["pc_synonyms"])
        cap_pat = np.minimum(np.log1p(cache.pop_raw["pc_patents"]), POPULARITY_LOG1P_CAPS["pc_patents"])
        cap_cid = np.minimum(np.log1p(cache.pop_raw["pc_n_cids"]), POPULARITY_LOG1P_CAPS["pc_n_cids"])
        cap_org = np.minimum(
            np.log1p(cache.pop_raw["coconut_organisms"] + cache.pop_raw["lotus_organisms"]),
            POPULARITY_LOG1P_CAPS["organisms"],
        )
        add("cap_pc_literature", 1, cap_lit)
        add("cap_pc_synonyms", 1, cap_syn)
        add("cap_pc_patents", 1, cap_pat)
        add("cap_pc_n_cids", 1, cap_cid)
        add("cap_organisms", 1, cap_org)

        # Query-relative, formula-relative, and percentile popularity contrasts (domain-shift invariant).
        add("cap_syn_qgap", 1, _group_max_gap(cap_syn, q_idx, n_q))
        add("cap_syn_fgap", 1, _group_max_gap(cap_syn, fg_ids, n_fg))
        add("cap_syn_pct", 1, _query_pct(cap_syn, q_idx))
        add("cap_lit_qgap", 1, _group_max_gap(cap_lit, q_idx, n_q))
        add("cap_cid_qgap", 1, _group_max_gap(cap_cid, q_idx, n_q))

        # Balanced PubChem-driven composite popularity (consistent across NP clearing).
        comp = cap_lit + cap_syn + 0.5 * cap_pat + 0.5 * cap_cid
        q_means, _ = _query_mean_std(comp, q_idx, n_q)
        shrink = cache.q_counts / (cache.q_counts + 4.0)
        add("cap_pop_composite_delta", 1, (comp - q_means[q_idx]) * shrink[q_idx])
        add("cap_pop_composite_qgap", 1, _group_max_gap(comp, q_idx, n_q))
        add("cap_pop_composite_fgap", 1, _group_max_gap(comp, fg_ids, n_fg))
        add("cap_prior_pct", 1, _query_pct(comp, q_idx))

        # Capped formula-level synonym & literature evidence (bounded per-candidate before summing).
        add("cap_formula_syn_sum", 0, np.log1p(_group_sum(cap_syn, fg_ids, n_fg)))
        add("cap_formula_syn_max", 1, _group_max(cap_syn, fg_ids, n_fg))
        add("cap_formula_lit_sum", 0, np.log1p(_group_sum(cap_lit, fg_ids, n_fg)))

    for name, vals in cache.graph.items():
        add(name, 0, _standardize(vals, q_idx, n_q, floors.floor_for(name)))

    names = tuple(c[0] for c in cols_list)
    mono = tuple(c[1] for c in cols_list)
    X = np.column_stack([c[2] for c in cols_list]).astype(np.float32)

    # Hard runtime invariant: pc_sids is banned across ALL arms (disallowed depositors + absent in Kaggle DB).
    sid_leaked = [n for n in names if "sid" in n.lower()]
    if sid_leaked:
        raise AssertionError(f"pc_sids-derived features are disallowed: {sid_leaked}")

    # Hard runtime invariant: enforce zero raw popularity / DB leakage in noprov / nopop.
    if arm == "noprov":
        forbidden = (
            set(CURATED_FLAG_COLS)
            | set(RAW_POPULARITY_COLS)
            | {
                "np_likeness",
                "n_curated_dbs",
                "log_formula_n_cands",
                "formula_share",
                "formula_pub_share",
                "formula_pub_count",
                "formula_np_count",
                "is_known_db",
                "is_novel_only",
            }
        )
        leaked = forbidden.intersection(names) | {n for n in names if n.startswith("cap_")}
        if leaked:
            raise AssertionError(f"noprov arm leaked forbidden features: {sorted(leaked)}")
        if swap_clean and ({"writer_z", "writer_v5_z", "writer_pct", "writer_v5_pct", "tc_bi_z"} & set(names)):
            raise AssertionError("swap_clean noprov arm leaked structural-prior writer_canon or tc_bi")
    elif arm == "nopop":
        leaked = set(RAW_POPULARITY_COLS).intersection(names) | {n for n in names if n.startswith("cap_")}
        if leaked:
            raise AssertionError(f"nopop arm leaked popularity features: {sorted(leaked)}")

    return X, FeatureSpec(
        names=names,
        monotone=mono,
        arm=arm,
        include_s1=include_s1,
        include_shelf_flag=include_shelf_flag,
        swap_clean=swap_clean,
    )
