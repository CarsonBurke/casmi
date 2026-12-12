"""v12-CommonKey: ONE Common-Key Bayesian Posterior Issuer + Absolute Spectral-Fit Novelty Evidence.

Replaces Arm2's e180-skewed, self-inflated separate-channel issuer (`inc_rank_adv`, `z_within_hyp`-inflated
`h1_m_level`, 41% `e180` C3 training) with three clean, zero-leakage components:
  1. ``dedupe_to_common_keys``: merges proposal routes (`member`, `edit`, `written`) into EXACTLY ONE row
     per unique ``(qid, metric_key)``, aggregating route-blind physics scores and preserving multi-route
     provenance (`is_member`, `is_edit`, `is_written`, `n_routes_merged`).
  2. ``ConformalNoveltyModel`` (Claude B2): absolute goodness-of-fit of the best DB member measured via
     conformal-residualized pure-physics scores (`best_su_norag`, `best_tc_rag`, `best_su_fwd`,
     `best_tc_rag_lift`, `best_su_rag_lift`) matched against true W1 C2 (`np+pub`) hits at matched
     precursor mass, peak count, scan count, and candidate density.
  3. ``CommonKeyPosteriorModel``: puts ALL unique keys on ONE calibrated Bayesian posterior probability
     scale via the Law of Total Probability:
       P(k | S) = (1 - P_abs(S)) * p_in_m * P_M(k | S, DB)
                + P_abs(S)       * p_in_h * P_H(k | S, novel)
       P_outside(S) = (1 - P_abs(S)) * (1 - p_in_m) + P_abs(S) * (1 - p_in_h)
     where:
       - `P_abs(S)` is a 9-feature monotone absence classifier calibrated to board-matched W1 weights
         (`e180 = 0.14`, `np = 0.44`, `pub = 0.42`, `C1/C2/C3 = 0.18/0.57/0.25`) comparing the single top
         hypothesis `h1` against the query's DB slate using UNCORRUPTED `h1_mbase_lvl` (zero
         `z_within_hyp` self-inflation), aligned physics gaps (`h1_vs_m1_pq`, `h1_vs_m1_tc`), gated
         `h1_vs_mmax_s2_gated`, conformal `novelty_logit`, member entropy `mem_ent`, top-1 member margins
         (`u_m1_margin_z`, `s2_m1_margin_z`), and exact `C1PeakFormer v3 >= 0.80` protection (`c1_m1_prob`);
       - `P_M(k | S, DB)` preserves the within-formula Arm1 + FormulaHead member ordering (`u_ord`) via
         monotone-projected calibrated gaps (`ut_m`, `log rk_m`);
       - `P_H(k | S, novel)` scores hypotheses via Arm1b physics-upgraded `slotfill` (`ut_h`, `log rk_h`);
       - `(p_in_m, p_in_h)` explicitly account for open-world outside-slate novelty mass `P_outside(S)`,
         cleanly separating candidate ordering from search/generation budget!

Hard invariants:
  - ZERO H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids` (`assert_no_forbidden_features`),
  - Strict SwapGuard compliance on the route-blind `PurePhysicsModel`,
  - `dup_metric_key_qids == 0`, `nan_count == 0` on all emitted top-25 predictions.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.absent import slotfill
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.board_gate import DEFAULT_BOARD_CFG, BoardGateConfig, compute_board_w1_weights
from casmi.v8_unify.decision import (
    REGIME_ACQ_COLS,
    Arm1WithinFormulaModel,
    PurePhysicsModel,
    _fill_missing_formulas_by_smiles,
    _group_softmax_nll_and_grad,
    _harmonize_v11_slate_scores,
    _sigmoid,
    compute_formula_gap,
    make_family_folds,
    prepare_slot_fill_with_scored_slate,
    validate_required_physics_engines,
    z_within_group,
)
from casmi.v8_unify.replay import issue_top25_from_scores, resolve_metric_keys

# Verified domain-invariant absolute spectral-fit novelty signals (Claude B2):
# (column_name, novelty_sign) where higher sign * val means poorer DB fit (more novel).
DEFAULT_CONFORMAL_SIGNALS: tuple[tuple[str, float], ...] = (
    ("best_su_norag", -1.0),
    ("best_tc_rag", -1.0),
    ("best_su_fwd", -1.0),
    ("best_tc_rag_lift", -1.0),
    ("best_su_rag_lift", -1.0),
)

DEFAULT_NOVELTY_FEATURES: tuple[str, ...] = (
    "conf_best_su_norag",
    "conf_best_tc_rag",
    "conf_best_su_fwd",
    "conf_best_tc_rag_lift",
    "conf_best_su_rag_lift",
    "pq_m1_margin_z",
    "u_m1_margin_z",
    "c1_m1_prob",
)

# 100% RAG-free pure-physics conformal novelty signals & features (v12-Grand Smoking-Gun #1 fix):
# Zero `specuni_rag`, zero `tc_v3_rag`, zero RAG-enabled `e2e_score`, zero `*_rag_lift` so live
# `quarantine=False` library decoys can NEVER poison `P(C3 | S)` or `pi_slate(q)` (0.0 ULP immunity).
RAG_FREE_CONFORMAL_SIGNALS: tuple[tuple[str, float], ...] = (
    ("best_su_norag", -1.0),
    ("best_tc_norag", -1.0),
    ("best_su_fwd", -1.0),
    ("best_fwd5_bilat", -1.0),
)

RAG_FREE_NOVELTY_FEATURES: tuple[str, ...] = (
    "conf_best_su_norag",
    "conf_best_tc_norag",
    "conf_best_su_fwd",
    "conf_best_fwd5_bilat",
    "pq_m1_margin_z",
    "u_m1_margin_z",
    "c1_m1_prob",
)

_RAG_REGIME_FEATS: frozenset[str] = frozenset({"su_rag_span", "tc_rag_span", "rag_activity"})
_RAG_ONLY_ENGINES: frozenset[str] = frozenset({"e2e_score", "e2e_v11", "e2e_v2_score", "phys_e2e_tta"})


def _make_rag_free_physics_model(phys: PurePhysicsModel) -> PurePhysicsModel:
    """Return a strictly 100% RAG-free clone of `PurePhysicsModel`.

    Maps `specuni_eff`/`specuni_rag` -> `specuni_norag` and `tc_v3_rag_eff`/`tc_v3_rag` -> `tc_v3_norag`,
    drops RAG-enabled E2E engines (`e2e_score` etc.) since live serving scores E2E with `LibrarySidecar`,
    renormalizes the remaining RAG-free engine weights to sum to 1.0, and strips RAG regime features.
    """
    col_map = {"specuni_eff": "specuni_norag", "tc_v3_rag_eff": "tc_v3_norag", "specuni_rag": "specuni_norag", "tc_v3_rag": "tc_v3_norag"}
    mapped_cols = [col_map.get(c, c) for c in phys.engine_cols]
    keep_eng = [i for i, c in enumerate(mapped_cols) if c not in _RAG_ONLY_ENGINES]
    if not keep_eng:
        keep_eng = list(range(len(mapped_cols)))
    new_cols = tuple(mapped_cols[i] for i in keep_eng)
    raw_w = [float(phys.weights[i]) for i in keep_eng]
    w_sum = sum(raw_w)
    new_weights = tuple(w / w_sum for w in raw_w) if w_sum > 1e-12 else tuple(1.0 / len(keep_eng) for _ in keep_eng)

    new_reg_bias = phys.regime_bias
    if phys.regime_bias and len(phys.regime_bias) == len(phys.engine_cols):
        new_reg_bias = tuple(phys.regime_bias[i] for i in keep_eng)

    new_reg_feats = phys.regime_feature_names
    new_reg_w = phys.regime_weights
    if phys.regime_feature_names and phys.regime_weights:
        keep_f = [i for i, f in enumerate(phys.regime_feature_names) if f not in _RAG_REGIME_FEATS]
        new_reg_feats = tuple(phys.regime_feature_names[i] for i in keep_f)
        rows = [phys.regime_weights[i] for i in keep_eng] if len(phys.regime_weights) == len(phys.engine_cols) else list(phys.regime_weights)
        new_reg_w = tuple(tuple(row[j] for j in keep_f) for row in rows)
    return replace(
        phys,
        engine_cols=new_cols,
        weights=new_weights,
        regime_bias=new_reg_bias,
        regime_feature_names=new_reg_feats,
        regime_weights=new_reg_w,
    )

DEFAULT_ABSENCE_FEATURES: tuple[str, ...] = (
    "h1_mbase_lvl",
    "h1_vs_m1_pq",
    "h1_vs_m1_tc",
    "h1_vs_mmax_s2_gated",
    "novelty_logit",
    "mem_ent",
    "u_m1_margin_z",
    "s2_m1_margin_z",
    "c1_m1_prob",
)

# Strictly RAG-free, within-query scale-invariant & DB-anchored absence features for Stage-A-unscored
# Pass-2 written hypotheses (`IsoRefine v2`, `Modular NP v2`, `SpecGen v4` where Stage-A `f0`/`s2` are NULL).
# Excludes `novelty_logit` (sensitive to `_center_global_scale` cohort shift) and `h1_vs_mmax_tc`
# (TreeCross DB-domain bias on novel Pass-2 structures).
PASS2_ABSENCE_FEATURES: tuple[str, ...] = (
    "mem_ent",
    "pq_m1_margin_z",
    "u_m1_margin_z",
    "s2_m1_margin_z",
    "c1_m1_prob",
    "h1_vs_mmax_pq",
    "h1_vs_mmax_su",
    "h1_margin_pq",
    "h1_fh_gap_feat",
)

# Strictly RAG-free, within-query scale-invariant Pass-1 DB-only features for C3 gating (`P_db_abs(S)`).
# Immune to both `_center_global_scale` cohort shift (DB-only vs full slates) and 0%-CE Orbitrap shift (`H1`).
DEFAULT_C3_GATE_DB_FEATURES: tuple[str, ...] = (
    "mem_ent",
    "u_m1_margin_z",
    "c1_m1_prob",
)

_PASS2_WRITER_SOURCES: frozenset[str] = frozenset(
    {"specgen_v4", "isorefine_v2", "modular_np_v2", "pass2_writer"}
)

_PHYSICS_MAX_COLS: tuple[str, ...] = (
    "specuni_rag",
    "specuni_norag",
    "specuni_fwd",
    "specuni_score",
    "e2e_score",
    "tc_v3_rag",
    "tc_v3_norag",
    "tc_v3_bi",
    "tc_rag",
    "tc_norag",
    "fwd5_lce_bilat",
    "fwd5_stock_bilat",
    "fwd5_bilat",
    "fwd5_ll",
    "fwd5_explained",
    "fwd45_tta_ll",
    "fwd45_stock_ll",
    "fwd45_ll",
    "fwd40_bilat",
    "fwd40_ll",
    "c1_prob",
    "c1_max_n_matched",
    "c1_se_cos",
    "fh_logp",
    "fh_prob",
    "f0",
    "w5_q",
    "mean_explained",
    "smooth_log_m",
    "ana_s1",
    "ana_tan",
)
_PHYSICS_MIN_COLS: tuple[str, ...] = (
    "w_rank",
    "mean_unmatched",
    "fwd40_unm_sum",
    "fwd5_unmatched",
)
_PHYSICS_MEAN_COLS: tuple[str, ...] = (
    "specuni_p_absent",
    "su_basin_std",
    "iso_delta",
    "iso_gate",
    "iso_score",
    "iso_bilat",
    *REGIME_ACQ_COLS,
)


def _prepare_common_key_slots(slots: pl.DataFrame) -> pl.DataFrame:
    """Harmonize live `phys_*` columns and ensure required `slotfill.RAW` schema without fabricating `s2`.

    Allows `CommonKey` to score default native Kaggle slates (where `sanitize_v10_slots` stripped `s2`
    and `s`, and live engines emitted `phys_e2e_tta`, `phys_tc_tta_norag`, `phys_fwd40_bilat`,
    `phys_fwd45_tta`, etc.) while strictly preserving genuine `s2=NULL` rescue rows untouched.
    """
    if slots.is_empty():
        return slots
    work = _harmonize_v11_slate_scores(slots)
    exprs: list[pl.Expr] = []
    if "ik14" not in work.columns:
        exprs.append(pl.lit("", dtype=pl.String).alias("ik14"))
    if "release" not in work.columns:
        # Strictly prefer RAG-free columns when synthesizing fallback `release` so RAG spikes
        # can never leak into `um_ord_nov` / `s2_m1_margin_z` / `p2_m_stats` when `rag_free_novelty=True`.
        rel_cands = [
            c
            for c in (
                "specuni_norag",
                "tc_v3_norag",
                "fwd5_lce_bilat",
                "fwd5_bilat",
                "fwd5_ll",
                "fwd45_tta_ll",
                "fwd45_ll",
                "specuni_fwd",
            )
            if c in work.columns
        ]
        if rel_cands:
            exprs.append(
                pl.coalesce(
                    [pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None) for c in rel_cands]
                )
                .fill_null(0.0)
                .alias("release")
            )
        else:
            exprs.append(pl.lit(0.0, dtype=pl.Float64).alias("release"))
    for col in ("s", "q", "prior", "sampled", "w_rank", "f0", "a"):
        if col not in work.columns:
            exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))
    if "written" not in work.columns:
        exprs.append(pl.lit(False, dtype=pl.Boolean).alias("written"))
    if "member" not in work.columns:
        w_col = pl.col("written").fill_null(False) if "written" in work.columns else pl.lit(False)
        exprs.append((~w_col).alias("member"))
    if "generated" not in work.columns:
        exprs.append(pl.lit(False, dtype=pl.Boolean).alias("generated"))
    if exprs:
        work = work.with_columns(exprs)
    if "pmi" not in work.columns and "q" in work.columns and "prior" in work.columns:
        work = work.with_columns((pl.col("q").cast(pl.Float64) - pl.col("prior").cast(pl.Float64)).alias("pmi"))
    if "formula" not in work.columns or bool(work["formula"].is_null().any()):
        work = _fill_missing_formulas_by_smiles(work)
        if "formula" not in work.columns:
            work = work.with_columns(pl.lit("", dtype=pl.String).alias("formula"))
        else:
            work = work.with_columns(pl.col("formula").fill_null("").cast(pl.String).alias("formula"))
    if "f0" in work.columns:
        work = work.with_columns(
            pl.when(pl.col("f0").cast(pl.Float64).is_finite())
            .then(pl.col("f0").cast(pl.Float64))
            .otherwise(None)
            .alias("f0")
        )
    return work


def dedupe_to_common_keys(
    slots: pl.DataFrame,
    key_map: dict[str, str] | None = None,
    *,
    workers: int = 1,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Merge proposal routes (`member`, `edit`, `written`) into EXACTLY ONE row per `(qid, metric_key)`."""
    assert_no_forbidden_features(slots.columns, context="common-key-dedupe")
    if slots.is_empty():
        empty = slots.with_columns(
            pl.Series("metric_key", [], dtype=pl.String),
            pl.Series("is_member", [], dtype=pl.Boolean),
            pl.Series("is_edit", [], dtype=pl.Boolean),
            pl.Series("is_written", [], dtype=pl.Boolean),
            pl.Series("n_routes_merged", [], dtype=pl.Int32),
            pl.Series("route", [], dtype=pl.String),
        )
        return empty, (dict(key_map) if key_map is not None else {})

    km: dict[str, str] = {
        str(s): str(k)
        for s, k in (key_map or {}).items()
        if isinstance(k, str) and k and not k.startswith("~")
    }
    work = slots.with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String) if "ik14" in slots.columns else pl.lit("", dtype=pl.String).alias("ik14"),
    )

    # Always resolve canonical tautomer `metric_key` from `smiles` BEFORE route aggregation/dedup
    # so raw `ik14` or stale `metric_key` values on different tautomer drawings always merge cleanly.
    if "smiles" in work.columns:
        all_sm = [s for s in work["smiles"].drop_nulls().unique().to_list() if s]
        if all_sm:
            km = resolve_metric_keys(all_sm, km, workers=workers)
        if "metric_key" in work.columns:
            existing_mk = (
                pl.when(
                    pl.col("metric_key").is_not_null()
                    & (pl.col("metric_key").cast(pl.String) != "")
                    & (~pl.col("metric_key").cast(pl.String).str.starts_with("~"))
                )
                .then(pl.col("metric_key").cast(pl.String))
                .otherwise(pl.col("ik14"))
            )
        else:
            existing_mk = pl.col("ik14")
        work = (
            work.with_columns(pl.col("smiles").replace_strict(km, default="").alias("__mk_r"))
            .with_columns(
                pl.when(pl.col("__mk_r").str.len_bytes() > 0)
                .then(pl.col("__mk_r"))
                .otherwise(existing_mk)
                .alias("metric_key")
            )
            .drop("__mk_r")
        )
    elif "metric_key" not in work.columns:
        work = work.with_columns(pl.col("ik14").alias("metric_key"))

    # Never allow null or empty metric_key to silently collapse distinct candidates
    work = work.with_row_index("__dedupe_rid").with_columns(
        pl.when(pl.col("metric_key").is_null() | (pl.col("metric_key").cast(pl.String) == ""))
        .then(
            pl.when(pl.col("ik14").is_not_null() & (pl.col("ik14").cast(pl.String) != ""))
            .then(pl.col("ik14").cast(pl.String))
            .otherwise(pl.concat_str([pl.lit("__row_"), pl.col("__dedupe_rid").cast(pl.String)]))
        )
        .otherwise(pl.col("metric_key").cast(pl.String))
        .alias("metric_key")
    ).drop("__dedupe_rid")

    # Normalize null route flags (`written`, `member`, `hyp`, `generated`, `in_library`) to False
    # BEFORE branching on duplicates so BOTH duplicate and no-duplicate paths are strictly null-free.
    w_flag = pl.col("written").fill_null(False).cast(pl.Boolean) if "written" in work.columns else pl.lit(False)
    m_raw = pl.col("member").fill_null(False).cast(pl.Boolean) if "member" in work.columns else (~w_flag)
    flag_exprs: list[pl.Expr] = [
        w_flag.alias("written"),
        (m_raw & ~w_flag).alias("member"),
        (~(m_raw & ~w_flag)).alias("hyp"),
        (m_raw & ~w_flag).alias("is_member"),
        (~m_raw & ~w_flag).alias("is_edit"),
        w_flag.alias("is_written"),
    ]
    if "generated" in work.columns:
        flag_exprs.append(pl.col("generated").fill_null(False).cast(pl.Boolean).alias("generated"))
    if "in_library" in work.columns:
        flag_exprs.append(pl.col("in_library").fill_null(False).cast(pl.Boolean).alias("in_library"))
    if "pass2_written" in work.columns:
        flag_exprs.append(pl.col("pass2_written").fill_null(False).cast(pl.Boolean).alias("pass2_written"))
    work = work.with_columns(flag_exprs)

    if not work.select("qid", "metric_key").is_duplicated().any():
        return (
            work.with_columns(
                n_routes_merged=(
                    pl.col("is_member").cast(pl.Int32)
                    + pl.col("is_edit").cast(pl.Int32)
                    + pl.col("is_written").cast(pl.Int32)
                ).clip(lower_bound=1),
                route=pl.when("is_member")
                .then(pl.lit("member"))
                .when("is_edit")
                .then(pl.lit("edit"))
                .otherwise(pl.lit("written")),
            ),
            km,
        )

    # Deterministic, order-independent total tie-break for representative selection:
    #   route_prio asc (member < edit < written), release desc nulls_last, score desc nulls_last,
    #   s2 desc nulls_last, ik14 asc nulls_last, smiles asc nulls_last.
    rel_sort = (
        pl.when(pl.col("release").cast(pl.Float64).is_finite())
        .then(pl.col("release").cast(pl.Float64))
        .otherwise(None)
        if "release" in work.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    score_sort = (
        pl.when(pl.col("score").cast(pl.Float64).is_finite())
        .then(pl.col("score").cast(pl.Float64))
        .otherwise(None)
        if "score" in work.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    s2_sort = (
        pl.when(pl.col("s2").cast(pl.Float64).is_finite())
        .then(pl.col("s2").cast(pl.Float64))
        .otherwise(None)
        if "s2" in work.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    ik_sort = pl.col("ik14").cast(pl.String)
    smi_sort = pl.col("smiles").cast(pl.String) if "smiles" in work.columns else pl.lit("", dtype=pl.String)

    work = work.with_columns(
        __route_prio=pl.when("is_member").then(0).when("is_edit").then(1).otherwise(2),
        __rel_sort=rel_sort,
        __score_sort=score_sort,
        __s2_sort=s2_sort,
        __ik_sort=ik_sort,
        __smi_sort=smi_sort,
    ).sort(
        ["qid", "metric_key", "__route_prio", "__rel_sort", "__score_sort", "__s2_sort", "__ik_sort", "__smi_sort"],
        descending=[False, False, False, True, True, True, False, False],
        nulls_last=True,
    )

    max_set = set(_PHYSICS_MAX_COLS)
    min_set = set(_PHYSICS_MIN_COLS)
    mean_set = set(_PHYSICS_MEAN_COLS)
    aggs: list[pl.Expr] = [
        pl.col("is_member").any().alias("is_member"),
        pl.col("is_edit").any().alias("is_edit"),
        pl.col("is_written").any().alias("is_written"),
    ]
    skip = {
        "qid",
        "metric_key",
        "is_member",
        "is_edit",
        "is_written",
        "__route_prio",
        "__rel_sort",
        "__score_sort",
        "__s2_sort",
        "__ik_sort",
        "__smi_sort",
    }
    for c in work.columns:
        if c in skip:
            continue
        if c == "member":
            aggs.append(pl.col("is_member").any().alias("member"))
        elif c == "written":
            aggs.append((~pl.col("is_member").any() & ~pl.col("is_edit").any() & pl.col("is_written").any()).alias("written"))
        elif c == "generated":
            aggs.append(pl.col("generated").fill_null(False).any().alias("generated"))
        elif c == "hyp":
            aggs.append((~pl.col("is_member").any()).alias("hyp"))
        elif c == "in_library":
            aggs.append(pl.col("in_library").fill_null(False).any().alias("in_library"))
        elif c == "pass2_written":
            aggs.append(
                (~pl.col("is_member").any() & ~pl.col("is_edit").any() & pl.col("pass2_written").fill_null(False).all())
                .alias("pass2_written")
            )
        elif c in max_set:
            aggs.append(pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).max().alias(c))
        elif c in min_set:
            aggs.append(pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).min().alias(c))
        elif c in mean_set:
            aggs.append(pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).mean().alias(c))
        else:
            aggs.append(pl.col(c).first().alias(c))

    merged = (
        work.group_by(["qid", "metric_key"], maintain_order=True)
        .agg(aggs)
        .with_columns(
            n_routes_merged=(
                pl.col("is_member").cast(pl.Int32)
                + pl.col("is_edit").cast(pl.Int32)
                + pl.col("is_written").cast(pl.Int32)
            ).clip(lower_bound=1),
            route=pl.when("is_member")
            .then(pl.lit("member"))
            .when("is_edit")
            .then(pl.lit("edit"))
            .otherwise(pl.lit("written")),
        )
    )
    return merged, km


# ==============================================================================
# Absolute Spectral-Fit Novelty Evidence (Claude B2) + Conformal Calibration
# ==============================================================================


def extract_query_meta_from_store(queries_df: pl.DataFrame, spectra_store) -> pl.DataFrame:
    """Extract per-query context (`query_mass`, `median_peaks`, `scans`) directly from a `SpectrumStore`.

    Matches `diag_oracles_and_retrodiction._extract_query_meta_h1_np` bit-for-bit and handles empty scans safely.
    """
    pmz = np.asarray(spectra_store.precursor_mz, dtype=np.float64)
    npk = np.diff(np.asarray(spectra_store.peak_off, dtype=np.int64)).astype(np.float64)
    n_tot = len(pmz)
    rows: list[tuple[int, float, float, int]] = []
    for qid, sps in queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows():
        valid = [int(s) for s in (sps or ()) if 0 <= int(s) < n_tot]
        if not valid:
            rows.append((int(qid), 350.0, 40.0, 0))
            continue
        arr_m = pmz[valid]
        fin_m = arr_m[np.isfinite(arr_m) & (arr_m > 0.0)]
        qm = float(np.median(fin_m)) if len(fin_m) else 350.0
        mp = float(np.median(npk[valid]))
        rows.append((int(qid), qm, mp, int(len(valid))))
    return pl.DataFrame(
        rows,
        schema={"qid": pl.Int64, "query_mass": pl.Float64, "median_peaks": pl.Float64, "scans": pl.Int64},
        orient="row",
    )


def extract_query_novelty_inputs(
    common_slots: pl.DataFrame,
    *,
    p_phys_joint: np.ndarray,
    u_member: np.ndarray,
    query_meta: pl.DataFrame | None = None,
    c1_margin_gate: bool = False,
    c1_min_prob: float = 0.80,
    c1_margin_min_prob: float = 0.50,
    c1_margin_min_gap: float = 0.15,
    c1_margin_min_peaks: int = 3,
) -> pl.DataFrame:
    """Extract per-query best-DB-member absolute spectral-fit signals, margins, and context."""
    work = common_slots.with_columns(
        pl.Series("__pq", np.asarray(p_phys_joint, dtype=np.float64)).fill_nan(None),
        pl.Series("__um", np.asarray(u_member, dtype=np.float64)).fill_nan(None),
    )
    extra_cols = []
    if "specuni_rag" in work.columns and "specuni_norag" in work.columns:
        extra_cols.append((pl.col("specuni_rag") - pl.col("specuni_norag")).alias("__su_rag_lift"))
    if "tc_v3_rag" in work.columns and "tc_v3_norag" in work.columns:
        extra_cols.append((pl.col("tc_v3_rag") - pl.col("tc_v3_norag")).alias("__tc_rag_lift"))
    if "fwd5_lce_bilat" in work.columns and "fwd5_bilat" in work.columns:
        extra_cols.append(
            pl.coalesce(
                pl.when(pl.col("fwd5_lce_bilat").is_finite()).then(pl.col("fwd5_lce_bilat").cast(pl.Float64)).otherwise(None),
                pl.when(pl.col("fwd5_bilat").is_finite()).then(pl.col("fwd5_bilat").cast(pl.Float64)).otherwise(None),
            ).alias("__fwd5_best_bilat")
        )
    elif "fwd5_lce_bilat" in work.columns:
        extra_cols.append(pl.col("fwd5_lce_bilat").cast(pl.Float64).alias("__fwd5_best_bilat"))
    elif "fwd5_bilat" in work.columns:
        extra_cols.append(pl.col("fwd5_bilat").cast(pl.Float64).alias("__fwd5_best_bilat"))
    if extra_cols:
        work = work.with_columns(extra_cols)

    mem = work.filter(pl.col("is_member"))
    mem_u = mem.sort(["qid", "__um", "__pq"], descending=[False, True, True], nulls_last=True)
    mem_p = mem.sort(["qid", "__pq"], descending=[False, True], nulls_last=True)

    aggs: list[pl.Expr] = [
        pl.len().alias("n_members"),
        pl.col("formula").n_unique().alias("n_formulas"),
        pl.col("__um").first().alias("__um1"),
        pl.col("__um").slice(1, 1).first().alias("__um2"),
        pl.col("__um").head(25).std().fill_null(1.0).replace(0.0, 1.0).alias("__um_sd"),
    ]
    for src, alias in (
        ("specuni_norag", "best_su_norag"),
        ("specuni_rag", "best_su_rag"),
        ("specuni_fwd", "best_su_fwd"),
        ("__su_rag_lift", "best_su_rag_lift"),
        ("tc_v3_rag", "best_tc_rag"),
        ("tc_v3_norag", "best_tc_norag"),
        ("__tc_rag_lift", "best_tc_rag_lift"),
        ("__fwd5_best_bilat", "best_fwd5_bilat"),
        ("fwd5_ll", "best_fwd5_ll"),
        ("e2e_score", "best_e2e"),
        ("c1_prob", "best_c1_prob"),
    ):
        if src in mem_u.columns:
            aggs.append(
                pl.when(pl.col(src).is_finite()).then(pl.col(src).cast(pl.Float64)).otherwise(None).max().alias(alias)
            )
        else:
            aggs.append(pl.lit(None, dtype=pl.Float64).alias(alias))

    q_u = mem_u.group_by("qid", maintain_order=True).agg(aggs)
    q_p = mem_p.group_by("qid", maintain_order=True).agg(
        __pq1=pl.col("__pq").first(),
        __pq2=pl.col("__pq").slice(1, 1).first(),
        __pq_sd=pl.col("__pq").head(25).std().fill_null(1.0).replace(0.0, 1.0),
    )

    # Second-best C1 probability and top-1 matched peak count for margin-gated C1 acceptance
    has_c1_peaks = "c1_max_n_matched" in mem.columns
    if "c1_prob" in mem.columns:
        c1_sort_cols = ["qid", "__c1_p_clean"] + (["__c1_nm_clean"] if has_c1_peaks else [])
        c1_sort_desc = [False, True] + ([True] if has_c1_peaks else [])
        c1_work = mem.with_columns(
            pl.when(pl.col("c1_prob").cast(pl.Float64).is_finite())
            .then(pl.col("c1_prob").cast(pl.Float64))
            .otherwise(None)
            .alias("__c1_p_clean"),
            *(
                [
                    pl.when(pl.col("c1_max_n_matched").cast(pl.Float64).is_finite())
                    .then(pl.col("c1_max_n_matched").cast(pl.Float64))
                    .otherwise(0.0)
                    .alias("__c1_nm_clean")
                ]
                if has_c1_peaks
                else []
            ),
        ).sort(c1_sort_cols, descending=c1_sort_desc, nulls_last=True)
        q_c1_aggs: list[pl.Expr] = [
            pl.col("__c1_p_clean").slice(1, 1).first().fill_null(0.0).alias("second_c1_prob"),
        ]
        if has_c1_peaks:
            q_c1_aggs.append(pl.col("__c1_nm_clean").first().fill_null(0.0).alias("best_c1_n_matched"))
        else:
            q_c1_aggs.append(pl.lit(None, dtype=pl.Float64).alias("best_c1_n_matched"))
        q_c1 = c1_work.group_by("qid", maintain_order=True).agg(q_c1_aggs)
    else:
        q_c1 = pl.DataFrame(
            {
                "qid": pl.Series([], dtype=pl.Int64),
                "second_c1_prob": pl.Series([], dtype=pl.Float64),
                "best_c1_n_matched": pl.Series([], dtype=pl.Float64),
            }
        )

    q_parts = [work.select(pl.col("qid").cast(pl.Int64))]
    if query_meta is not None and not query_meta.is_empty() and "qid" in query_meta.columns:
        q_parts.append(query_meta.select(pl.col("qid").cast(pl.Int64)))
    q_all = pl.concat(q_parts, how="vertical").unique().sort("qid")
    q_df = q_all.join(q_u, on="qid", how="left").join(q_p, on="qid", how="left").join(q_c1, on="qid", how="left")

    if query_meta is not None:
        meta_cols = [c for c in ("query_mass", "median_peaks", "scans") if c in query_meta.columns]
        if meta_cols:
            q_df = q_df.join(
                query_meta.select(pl.col("qid").cast(pl.Int64), *meta_cols).unique("qid"),
                on="qid",
                how="left",
            )
    for col, default in (("query_mass", 350.0), ("median_peaks", 40.0), ("scans", 3.0)):
        if col not in q_df.columns:
            q_df = q_df.with_columns(pl.lit(default, dtype=pl.Float64).alias(col))
        else:
            q_df = q_df.with_columns(pl.col(col).cast(pl.Float64).fill_nan(None).fill_null(default).alias(col))

    c1_uncond = pl.col("best_c1_prob") >= float(c1_min_prob)
    if c1_margin_gate:
        c1_gap_ok = (pl.col("best_c1_prob") - pl.col("second_c1_prob").fill_null(0.0).fill_nan(0.0)) >= float(
            c1_margin_min_gap
        )
        c1_peaks_ok = (
            pl.col("best_c1_n_matched").fill_null(0.0) >= float(c1_margin_min_peaks)
            if has_c1_peaks
            else pl.lit(True)
        )
        c1_pass_expr = c1_uncond | (
            (pl.col("best_c1_prob") >= float(c1_margin_min_prob)) & c1_gap_ok & c1_peaks_ok
        )
    else:
        c1_pass_expr = c1_uncond

    return q_df.with_columns(
        n_members=pl.col("n_members").fill_null(0).cast(pl.Float64),
        n_formulas=pl.col("n_formulas").fill_null(1).cast(pl.Float64),
        second_c1_prob=pl.col("second_c1_prob").fill_null(0.0).fill_nan(0.0),
        u_m1_margin_z=((pl.col("__um1") - pl.col("__um2")) / pl.col("__um_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
        pq_m1_margin_z=((pl.col("__pq1") - pl.col("__pq2")) / pl.col("__pq_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
        c1_m1_prob=(
            pl.when(c1_pass_expr)
            .then(pl.col("best_c1_prob").clip(0.0, 1.0))
            .otherwise(0.0)
            .fill_null(0.0)
            .fill_nan(0.0)
        ),
    ).drop("__um1", "__um2", "__um_sd", "__pq1", "__pq2", "__pq_sd")


def _context_matrix(q_df: pl.DataFrame) -> np.ndarray:
    def _clean(col: str, default: float, lo: float, hi: float) -> np.ndarray:
        if col not in q_df.columns:
            return np.full(q_df.height, default, dtype=np.float64)
        arr = q_df[col].cast(pl.Float64).fill_nan(None).fill_null(default).to_numpy()
        arr = np.where(np.isfinite(arr), arr, default)
        return np.clip(arr, lo, hi)

    qm = np.log(_clean("query_mass", 350.0, 50.0, 2000.0))
    pk = np.log1p(_clean("median_peaks", 40.0, 1.0, 2000.0))
    sc = np.log1p(_clean("scans", 3.0, 1.0, 10.0))
    nm = np.log1p(_clean("n_members", 64.0, 0.0, 2000.0))
    nf = np.log1p(_clean("n_formulas", 5.0, 0.0, 500.0))
    return np.column_stack([np.ones(len(qm)), qm, pk, sc, nm, nf])


@dataclass(frozen=True)
class ConformalCalibrator:
    """Ridge-residualized conformal goodness-of-fit reference fit strictly on true C2 (np+pub) hits."""

    col: str
    sign: float
    beta: tuple[float, ...]
    resid_sd: float
    calib_quantiles: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ConformalCalibrator:
        return cls(
            col=str(d["col"]),
            sign=float(d["sign"]),
            beta=tuple(float(x) for x in d["beta"]),
            resid_sd=float(d["resid_sd"]),
            calib_quantiles=tuple(float(x) for x in d["calib_quantiles"]),
        )

    def transform(self, q_df: pl.DataFrame, X_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = q_df.height
        if self.col not in q_df.columns or n == 0:
            return np.zeros(n, dtype=np.float64), np.full(n, 0.5, dtype=np.float64)
        y = q_df[self.col].cast(pl.Float64).fill_nan(None).to_numpy()
        pred = X_ctx @ np.asarray(self.beta, dtype=np.float64)
        raw_resid = self.sign * (y - pred)
        raw_resid = np.where(np.isfinite(raw_resid) & (np.abs(raw_resid) <= 1e-11), 0.0, raw_resid)
        z = np.where(np.isfinite(y), raw_resid / max(self.resid_sd, 1e-6), 0.0)
        z = np.clip(np.nan_to_num(z, nan=0.0), -4.0, 4.0)
        qs = np.asarray(self.calib_quantiles, dtype=np.float64)
        # Finite-sample conformal upper-tail p-value counting ties (>=, with 1e-9 float tolerance):
        #   p_val = (1 + #{q in qs : q >= z - 1e-9}) / (N + 1) = 1 - #{q < z - 1e-9} / (N + 1)
        cdf = np.searchsorted(qs, z - 1e-9, side="left") / (max(len(qs), 1) + 1.0)
        cdf = np.where(np.isfinite(y), np.clip(cdf, 0.0, 1.0 - 1e-6), 0.5)
        return z, cdf


@dataclass(frozen=True)
class ConformalNoveltyModel:
    """Absolute spectral-fit novelty model + standalone calibrated ``P(absent | S)``."""

    calibrators: tuple[ConformalCalibrator, ...]
    feature_names: tuple[str, ...]
    p_absent_bias: float
    p_absent_weights: tuple[float, ...]

    def to_dict(self) -> dict:
        return {
            "calibrators": [c.to_dict() for c in self.calibrators],
            "feature_names": list(self.feature_names),
            "p_absent_bias": self.p_absent_bias,
            "p_absent_weights": list(self.p_absent_weights),
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConformalNoveltyModel:
        return cls(
            calibrators=tuple(ConformalCalibrator.from_dict(x) for x in d["calibrators"]),
            feature_names=tuple(str(x) for x in d["feature_names"]),
            p_absent_bias=float(d["p_absent_bias"]),
            p_absent_weights=tuple(float(x) for x in d["p_absent_weights"]),
        )

    def featurize(self, q_nov_df: pl.DataFrame) -> pl.DataFrame:
        X_ctx = _context_matrix(q_nov_df)
        cols: list[pl.Series] = []
        for cal in self.calibrators:
            z, cdf = cal.transform(q_nov_df, X_ctx)
            cols.append(pl.Series(f"conf_{cal.col}", z, dtype=pl.Float64))
            cols.append(pl.Series(f"conf_p_{cal.col}", 1.0 - cdf, dtype=pl.Float64))
        out = q_nov_df.with_columns(cols) if cols else q_nov_df
        if self.feature_names:
            X_mat = np.column_stack([
                np.nan_to_num(
                    out[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if c in out.columns
                else np.zeros(out.height, dtype=np.float64)
                for c in self.feature_names
            ])
            w = np.asarray(self.p_absent_weights, dtype=np.float64)
            logit = np.nan_to_num(self.p_absent_bias + X_mat @ w, nan=self.p_absent_bias, posinf=25.0, neginf=-25.0)
        else:
            logit = np.full(out.height, self.p_absent_bias, dtype=np.float64)
        p_abs = np.clip(_sigmoid(logit), 1e-5, 1.0 - 1e-5)
        return out.with_columns(
            pl.Series("novelty_logit", logit, dtype=pl.Float64),
            pl.Series("p_absent_conformal", p_abs, dtype=pl.Float64),
        )

    @classmethod
    def fit(
        cls,
        q_nov_df: pl.DataFrame,
        owners: pl.DataFrame,
        *,
        protocol_meta: pl.DataFrame | None = None,
        signals: Sequence[tuple[str, float]] = DEFAULT_CONFORMAL_SIGNALS,
        feature_names: Sequence[str] = DEFAULT_NOVELTY_FEATURES,
        board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
        l2_cal: float = 0.05,
        l2_logit: float = 0.005,
    ) -> ConformalNoveltyModel:
        """Fit conformal C2 reference curves on W1 C2 (np+pub) and calibrate standalone ``P(absent | S)``."""
        owner_cols = ["qid", "pool", "cls"] + (["family"] if "family" in owners.columns else [])
        j = owners.select(*owner_cols).join(q_nov_df, on="qid", how="left", maintain_order="left")
        X_ctx = _context_matrix(j)
        is_c2_nppub = ((j["cls"] == "C2") & (j["pool"] != "e180")).to_numpy()
        if int(is_c2_nppub.sum()) < 20:
            is_c2_nppub = (j["cls"] != "C3").to_numpy()

        fam_all = j["family"].to_numpy() if "family" in j.columns else j["qid"].to_numpy()
        cals: list[ConformalCalibrator] = []
        oof_z_by_col: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for col, sign in signals:
            if col not in j.columns:
                continue
            y = j[col].cast(pl.Float64).fill_nan(None).to_numpy()
            m = is_c2_nppub & np.isfinite(y)
            if int(m.sum()) < 5:
                continue
            Xt = X_ctx[m]
            yt = y[m]
            reg = np.eye(Xt.shape[1]) * l2_cal
            reg[0, 0] = 0.0
            beta = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ yt)

            # Use held-out family-grouped residuals for calibration scale & quantiles so
            # in-sample ridge shrinkage never makes out-of-sample exact matches look extreme.
            fams_m = fam_all[m]
            n_uniq_fams = len(np.unique(fams_m))
            if n_uniq_fams >= 2:
                k_cv = min(5, n_uniq_fams)
                cv_folds = make_family_folds(fams_m, n_folds=k_cv, seed=20261203)
                pred_oof = np.empty_like(yt)
                for cf in range(k_cv):
                    va_f = cv_folds == cf
                    tr_f = ~va_f
                    if int(tr_f.sum()) == 0:
                        pred_oof[va_f] = Xt[va_f] @ beta
                    else:
                        beta_f = np.linalg.solve(Xt[tr_f].T @ Xt[tr_f] + reg, Xt[tr_f].T @ yt[tr_f])
                        pred_oof[va_f] = Xt[va_f] @ beta_f
                resid_cal = sign * (yt - pred_oof)
            else:
                resid_cal = sign * (yt - Xt @ beta)

            resid_cal = np.where(np.abs(resid_cal) <= 1e-11, 0.0, resid_cal)
            sd = max(float(np.std(resid_cal)), 1e-6)
            z_tr = np.clip(resid_cal / sd, -4.0, 4.0)
            qs = np.quantile(z_tr, np.linspace(0.0, 1.0, 101))
            cals.append(
                ConformalCalibrator(
                    col=col,
                    sign=float(sign),
                    beta=tuple(float(v) for v in beta),
                    resid_sd=sd,
                    calib_quantiles=tuple(float(v) for v in qs),
                )
            )
            oof_z_by_col[col] = (m, z_tr)

        cal_cols: list[pl.Series] = []
        for cal in cals:
            z, _ = cal.transform(j, X_ctx)
            if cal.col in oof_z_by_col:
                m_cal, z_cal = oof_z_by_col[cal.col]
                z = z.copy()
                z[m_cal] = z_cal
            cal_cols.append(pl.Series(f"conf_{cal.col}", z, dtype=pl.Float64))
        jf = j.with_columns(cal_cols) if cal_cols else j

        active_names = tuple(c for c in feature_names if c in jf.columns)
        y_abs = (owners["cls"] == "C3").to_numpy().astype(np.float64)
        qw = compute_board_w1_weights(owners, protocol_meta, cfg=board_cfg)
        prior_bias = float(np.log(board_cfg.c3_weight / max(1.0 - board_cfg.c3_weight, 1e-6)))

        if not active_names:
            return cls(calibrators=tuple(cals), feature_names=(), p_absent_bias=prior_bias, p_absent_weights=())

        X = np.column_stack([
            np.nan_to_num(jf[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(), nan=0.0)
            for c in active_names
        ])
        bounds: list[tuple[float, float]] = [(-4.0, 1.0)]
        for nm in active_names:
            if nm.startswith("conf_"):
                bounds.append((0.0, 3.0))
            elif nm in ("pq_m1_margin_z", "u_m1_margin_z", "c1_m1_prob"):
                bounds.append((-4.0, 0.0))
            else:
                bounds.append((-2.5, 2.5))

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            b = p[0]
            w = p[1:]
            z = np.clip(b + X @ w, -25.0, 25.0)
            prob = _sigmoid(z)
            nll = -float(
                np.sum(
                    qw
                    * (
                        y_abs * np.log(np.clip(prob, 1e-12, 1.0))
                        + (1.0 - y_abs) * np.log(np.clip(1.0 - prob, 1e-12, 1.0))
                    )
                )
            )
            err = qw * (prob - y_abs)
            g_b = float(err.sum())
            g_w = X.T @ err
            loss = nll + 0.5 * l2_logit * (float(np.dot(w, w)) + (b - prior_bias) ** 2)
            grad = np.concatenate([[g_b + l2_logit * (b - prior_bias)], g_w + l2_logit * w])
            return loss, grad

        x0 = np.zeros(1 + len(active_names), dtype=np.float64)
        x0[0] = prior_bias
        res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
        return cls(
            calibrators=tuple(cals),
            feature_names=active_names,
            p_absent_bias=float(res.x[0]),
            p_absent_weights=tuple(float(v) for v in res.x[1:]),
        )


# ==============================================================================
# Pass-2 Written-Channel Calibration & RAG-Free DB-Only C3 Gate Model
# ==============================================================================


@dataclass(frozen=True)
class Pass2WrittenCalibration:
    """Strictly RAG-free, W1 5-fold OOF calibrated scoring for Stage-A-unscored Pass-2 written rows.

    Eliminates the spurious Stage-A `f0_missing=-6.0262` and NULL-`s2` penalty on live Pass-2
    written hypotheses (`IsoRefine v2`, `Modular NP v2`, `SpecGen v4`) while preserving exact
    `0.0 ULP` backward compatibility on all Stage-A / non-Pass-2 rows and `0.0 ULP` RAG-free
    novelty / `pi_slate` invariance.
    """

    enabled: bool = True
    abs_feature_names: tuple[str, ...] = PASS2_ABSENCE_FEATURES
    abs_bias: float = -1.722
    abs_weights: tuple[float, ...] = ()
    tau_h: float = 1.068
    gamma_h: float = 0.60
    p_in_h: float = 0.65  # exact Bayes Pass-2 coverage at c3_slate_prior=0.184 (board C3=0.25)
    w_fh_hyp: float = 0.25
    edit_align_slope: float = 3.0
    edit_align_offset: float = 4.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Pass2WrittenCalibration:
        valid = {
            k: tuple(v) if isinstance(v, list) else v
            for k, v in d.items()
            if k in cls.__dataclass_fields__
        }
        return cls(**valid)


@dataclass(frozen=True)
class C3GateDBModel:
    """Strictly RAG-free Pass-1 DB-only C3-gate absence probability model (`P_db_abs(S)`)."""

    feature_names: tuple[str, ...] = DEFAULT_C3_GATE_DB_FEATURES
    bias: float = -3.211
    weights: tuple[float, ...] = (1.039, -0.436, -1.223)
    min_prob: float = 0.22
    c1_exclude_prob: float = 0.80

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> C3GateDBModel:
        valid = {
            k: tuple(v) if isinstance(v, list) else v
            for k, v in d.items()
            if k in cls.__dataclass_fields__
        }
        return cls(**valid)

    def predict(self, q_nov_df: pl.DataFrame) -> pl.DataFrame:
        """Return `(qid, p_absent_db, db_gate_logit, c1_m1_prob)` strictly from RAG-free DB features."""
        if q_nov_df.is_empty():
            return pl.DataFrame(
                schema={
                    "qid": pl.Int64,
                    "p_absent_db": pl.Float64,
                    "db_gate_logit": pl.Float64,
                    "c1_m1_prob": pl.Float64,
                }
            )
        if self.feature_names and self.weights:
            X = np.column_stack([
                np.nan_to_num(
                    q_nov_df[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if c in q_nov_df.columns
                else np.zeros(q_nov_df.height, dtype=np.float64)
                for c in self.feature_names
            ])
            w = np.asarray(self.weights, dtype=np.float64)
            z = np.clip(float(self.bias) + X @ w, -25.0, 25.0)
        else:
            z = np.full(q_nov_df.height, float(self.bias), dtype=np.float64)
        p = np.clip(_sigmoid(z), 1e-6, 1.0 - 1e-6)
        c1 = (
            q_nov_df["c1_m1_prob"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
            if "c1_m1_prob" in q_nov_df.columns
            else np.zeros(q_nov_df.height, dtype=np.float64)
        )
        return pl.DataFrame(
            {
                "qid": q_nov_df["qid"].cast(pl.Int64),
                "p_absent_db": pl.Series(p, dtype=pl.Float64),
                "db_gate_logit": pl.Series(z, dtype=pl.Float64),
                "c1_m1_prob": pl.Series(c1, dtype=pl.Float64),
            }
        )

    @classmethod
    def fit(
        cls,
        q_nov_df: pl.DataFrame,
        owners: pl.DataFrame,
        *,
        protocol_meta: pl.DataFrame | None = None,
        feature_names: Sequence[str] = DEFAULT_C3_GATE_DB_FEATURES,
        board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
        l2: float = 0.005,
        min_prob: float = 0.22,
        c1_exclude_prob: float = 0.80,
    ) -> C3GateDBModel:
        """Fit board-weighted monotone RAG-free DB-only absence probability strictly on W1 training folds."""
        j = owners.select("qid", "cls").join(q_nov_df, on="qid", how="left", maintain_order="left")
        active = tuple(c for c in feature_names if c in j.columns)
        X = np.column_stack([
            np.nan_to_num(j[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(), nan=0.0)
            for c in active
        ])
        y = (j["cls"] == "C3").to_numpy().astype(np.float64)
        qw = compute_board_w1_weights(owners, protocol_meta, cfg=board_cfg)

        bounds: list[tuple[float, float]] = [(-5.0, 2.0)]
        for nm in active:
            if nm in ("pq_m1_margin_z", "u_m1_margin_z", "s2_m1_margin_z", "c1_m1_prob"):
                bounds.append((-4.0, 0.0))
            else:
                bounds.append((0.0, 4.0))

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(p[0] + X @ p[1:], -25.0, 25.0)
            pr = _sigmoid(z)
            nll = -float(
                np.sum(
                    qw
                    * (
                        y * np.log(np.clip(pr, 1e-12, 1.0))
                        + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))
                    )
                )
            )
            err = qw * (pr - y)
            loss = nll + 0.5 * l2 * float(np.dot(p[1:], p[1:]))
            grad = np.concatenate([[float(err.sum())], X.T @ err + l2 * p[1:]])
            return loss, grad

        res = minimize(obj, np.zeros(1 + len(active), dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
        return cls(
            feature_names=active,
            bias=float(res.x[0]),
            weights=tuple(float(v) for v in res.x[1:]),
            min_prob=float(min_prob),
            c1_exclude_prob=float(c1_exclude_prob),
        )


def _identify_pass2_written_mask(common_slots: pl.DataFrame) -> np.ndarray:
    """Identify Stage-A-unscored live Pass-2 written candidates cleanly without touching legacy Stage-A rows."""
    n = common_slots.height
    if n == 0:
        return np.zeros(0, dtype=bool)
    is_w = (
        common_slots["is_written"].fill_null(False)
        & (~common_slots["is_member"].fill_null(False))
        & (~common_slots["is_edit"].fill_null(False))
    )
    f0_null = (
        common_slots["f0"].cast(pl.Float64).fill_nan(None).is_null()
        if "f0" in common_slots.columns
        else pl.lit(True)
    )
    s2_null = (
        common_slots["s2"].cast(pl.Float64).fill_nan(None).is_null()
        if "s2" in common_slots.columns
        else pl.lit(True)
    )
    if "pass2_written" in common_slots.columns:
        tag = common_slots["pass2_written"].fill_null(False)
    else:
        src_cols = [c for c in ("specgen_source", "source") if c in common_slots.columns]
        if not src_cols:
            return np.zeros(n, dtype=bool)
        tag = pl.any_horizontal([pl.col(c).cast(pl.String).is_in(list(_PASS2_WRITER_SOURCES)).fill_null(False) for c in src_cols])
    return common_slots.select((tag & is_w & f0_null & s2_null).alias("__p2"))["__p2"].to_numpy().astype(bool)


def _align_pass2_hm(
    common_slots: pl.DataFrame,
    pq: np.ndarray,
    hm_base: np.ndarray,
    is_m: np.ndarray,
    is_h: np.ndarray,
    is_p2: np.ndarray,
    fh_gap: np.ndarray,
    p2_cal: Pass2WrittenCalibration,
) -> np.ndarray:
    """Compute calibrated within-hypothesis scores for Pass-2 written rows (`is_p2`), leaving all other rows 0.0 ULP unchanged.

    - On pure Pass-2 queries (no Stage-B-scored pure Stage-A hypotheses): rank Pass-2 rows cleanly by
      `pq + w_fh_hyp * fh_gap`.
    - On mixed queries that already have Stage-B-scored pure Stage-A hypotheses (`is_h & ~is_m & ~is_p2`):
      only align Pass-2 rows whose physics strictly beats the top Stage-A edit (`pq > e_pq_sc`), keeping
      weaker Pass-2 decoys below top-25 edits (`e_hm_sc - 8.0`) so they never shrink `hsd` or steal
      `P_H(h1)` mass from Stage-A edit #1.
    """
    if not bool(is_p2.any()):
        return hm_base
    hm_out = np.asarray(hm_base, dtype=np.float64).copy()
    pq_arr = np.asarray(pq, dtype=np.float64)
    fh_arr = np.asarray(fh_gap, dtype=np.float64)
    is_stagea_h = is_h & (~is_m) & (~is_p2)

    aux = pl.DataFrame(
        {
            "__rid": np.arange(common_slots.height, dtype=np.int64),
            "qid": common_slots["qid"].to_numpy().astype(np.int64),
            "ik14": common_slots["ik14"].cast(pl.String),
            "__pq": pq_arr,
            "__hm": hm_out,
            "__fh": fh_arr,
            "__is_sa": is_stagea_h,
            "__is_p2": is_p2,
        }
    ).with_columns(
        pl.when(pl.col("__pq").is_finite()).then(pl.col("__pq")).otherwise(None).alias("__pq"),
        pl.when(pl.col("__hm").is_finite()).then(pl.col("__hm")).otherwise(None).alias("__hm"),
        pl.when(pl.col("__fh").is_finite()).then(pl.col("__fh")).otherwise(None).alias("__fh"),
    )

    # Top Stage-B-scored pure Stage-A hypothesis per query (never anchor on unscored edits or DB members)
    sa_scored = (
        aux.filter(pl.col("__is_sa") & pl.col("__hm").is_not_null() & pl.col("__pq").is_not_null())
        .sort(["qid", "__hm", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg(
            __e_hm_sc=pl.col("__hm").first(),
            __e_pq_sc=pl.col("__pq").first(),
            __e_fh_sc=pl.col("__fh").first().fill_null(0.0),
        )
    )

    p2_sub = (
        aux.filter(pl.col("__is_p2"))
        .join(sa_scored, on="qid", how="left")
        .with_columns(
            __p2_raw=pl.col("__pq").fill_null(-5.0) + float(p2_cal.w_fh_hyp) * pl.col("__fh").fill_null(0.0),
            __e_fh_ref=pl.col("__e_fh_sc").fill_null(0.0),
        )
        .with_columns(
            __hm_new=pl.when(pl.col("__e_hm_sc").is_not_null())
            .then(
                pl.when(pl.col("__pq").is_not_null() & (pl.col("__pq") > pl.col("__e_pq_sc")))
                .then(
                    pl.col("__e_hm_sc")
                    + float(p2_cal.edit_align_slope) * (pl.col("__pq") - pl.col("__e_pq_sc"))
                    + float(p2_cal.w_fh_hyp) * (pl.col("__fh").fill_null(0.0) - pl.col("__e_fh_ref"))
                    - float(p2_cal.edit_align_offset)
                )
                .otherwise(
                    pl.col("__e_hm_sc") - 8.0 + 0.1 * (pl.col("__pq").fill_null(-5.0) - pl.col("__e_pq_sc")).clip(-5.0, 0.0)
                )
            )
            .otherwise(pl.col("__p2_raw"))
        )
    )
    p2_rids = p2_sub["__rid"].to_numpy()
    hm_out[p2_rids] = p2_sub["__hm_new"].to_numpy()
    return hm_out


# ==============================================================================
# Unified Common-Key Bayesian Posterior Issuer (Law of Total Probability)
# ==============================================================================


def _compute_member_ordering(
    common_slots: pl.DataFrame,
    mod_wf: pl.DataFrame,
    *,
    w_fh_member: float = 0.15,
) -> np.ndarray:
    """Compute within-formula reordered release + scaled FormulaHead cross-formula nudge on members."""
    is_m = common_slots["is_member"].to_numpy().astype(bool)
    rel = mod_wf["release"].cast(pl.Float64).fill_nan(-100.0).fill_null(-100.0).to_numpy()
    if w_fh_member == 0.0 or "fh_logp" not in mod_wf.columns or not is_m.any():
        return rel
    fh_g = np.zeros(common_slots.height, dtype=np.float64)
    sub = mod_wf.filter(pl.Series(is_m))
    fh_g[is_m] = compute_formula_gap(sub, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=-4.0)
    top_sd = (
        sub.select("qid", pl.col("release").cast(pl.Float64).fill_nan(None))
        .sort(["qid", "release"], descending=[False, True], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg(sd=pl.col("release").head(25).std().fill_null(1.0).replace(0.0, 1.0).clip(0.25, 5.0))
    )
    sd_arr = (
        common_slots.select("qid")
        .join(top_sd, on="qid", how="left", maintain_order="left")["sd"]
        .fill_null(1.0)
        .to_numpy()
    )
    return rel + sd_arr * (w_fh_member * fh_g)


def _compute_route_tables(
    common_slots: pl.DataFrame,
    arm1_wf: Arm1WithinFormulaModel,
    sf_weights: slotfill.Weights,
    *,
    query_meta: pl.DataFrame | None = None,
    w_fh_member: float = 0.15,
    w_phys_gap: float = 0.25,
    w_phys_q_gap: float = 0.36,
    w_fh_gap: float = 0.281,
    top_k_sd: int = 25,
    rag_free_novelty: bool = False,
    c1_margin_gate: bool = False,
    c1_min_prob: float = 0.80,
    c1_margin_min_prob: float = 0.50,
    c1_margin_min_gap: float = 0.15,
    c1_margin_min_peaks: int = 3,
    pass2_cal: Pass2WrittenCalibration | None = None,
    novelty_only: bool = False,
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """Run Arm1 (wf ordering + cf margin scale), compute uncorrupted mbase, and extract aligned query signals.

    When ``rag_free_novelty=True``, ALL cross-channel novelty / ``P(C3 | S)`` query features (`q_df`)
    are computed strictly from RAG-free pure physics (`specuni_norag`, `tc_v3_norag`, `fwd5_lce`,
    `fwd45`, `e2e_score`) so live ``quarantine=False`` library RAG decoys can NEVER contaminate
    ``pi_slate(q)`` (0.0 ULP invariance to `specuni_rag`/`tc_v3_rag` perturbations), while full RAG
    is preserved for within-channel DB member ranking (`rdict`).
    When ``novelty_only=True`` and ``rag_free_novelty=True``, skips the RAG-enabled pass and route
    rank sorting to compute `q_df` in <50% CPU time with exact 0.0 ULP parity.
    """
    assert_no_forbidden_features(common_slots.columns, context="common-key-route-tables")

    n_rows = common_slots.height
    is_m = common_slots["is_member"].to_numpy().astype(bool)
    is_h = (common_slots["is_edit"].fill_null(False) | common_slots["is_written"].fill_null(False)).to_numpy().astype(bool)
    # Fallback: any non-member row is treated as hypothesis
    is_h = is_h | (~is_m)
    use_p2_cal = pass2_cal is not None and bool(pass2_cal.enabled)
    is_p2_row = _identify_pass2_written_mask(common_slots) if use_p2_cal else np.zeros(n_rows, dtype=bool)
    has_p2_rows = bool(is_p2_row.any())

    skip_rag_pass = bool(novelty_only and rag_free_novelty)
    a1_diag: dict[str, float] = {}
    g_q_df = pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "g_c2": pl.Series([], dtype=pl.Float64)})
    if not skip_rag_pass:
        mod_wf, _, hm_wf, a1_diag = arm1_wf.apply_to_slots(
            common_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        arm1_gap = replace(
            arm1_wf,
            cross_formula_member=True,
            w_phys=w_phys_gap,
            w_phys_q=w_phys_q_gap,
            w_fh_m=w_fh_gap,
        )
        um_gap = np.full(n_rows, np.nan, dtype=np.float64)
        if is_m.any():
            mem_sub = common_slots.filter(pl.Series(is_m))
            u_sc, _, _ = arm1_gap.score_listed(mem_sub)
            um_gap[is_m] = u_sc
            d_m = arm1_gap._design_listed(mem_sub)
            g_row = _sigmoid(arm1_gap.gate_bias + d_m["R_c2"] @ np.asarray(arm1_gap.gate_weights, dtype=np.float64))
            g_q_df = (
                mem_sub.select("qid")
                .with_columns(pl.Series("g_c2", g_row, dtype=pl.Float64))
                .group_by("qid")
                .agg(pl.col("g_c2").first())
            )

        um_ord = _compute_member_ordering(common_slots, mod_wf, w_fh_member=w_fh_member)
        # If a query's member `release` slots are degenerate/constant (e.g., native slate without Stage-A release),
        # fall back on that query to Arm1's scored `um_gap` so ordering never collapses to alphabetical `ik14`!
        if is_m.any():
            mem_spread = (
                common_slots.filter(pl.Series(is_m))
                .select("qid", pl.Series("__uord", um_ord[is_m]))
                .group_by("qid")
                .agg(__ord_sd=pl.col("__uord").std().fill_null(0.0).fill_nan(0.0))
            )
            ord_sd_row = (
                common_slots.select("qid")
                .join(mem_spread, on="qid", how="left", maintain_order="left")["__ord_sd"]
                .fill_null(0.0)
                .to_numpy()
            )
            flat_m = is_m & (ord_sd_row <= 1e-12) & np.isfinite(um_gap)
            if bool(flat_m.any()):
                um_ord = np.where(flat_m, um_gap, um_ord)

        # Uncorrupted slotfill.score(feat) WITHOUT z_within_hyp self-inflation; align by unique __row_id!
        mod_with_rid = mod_wf.with_columns(pl.Series("__row_id", np.arange(n_rows, dtype=np.int64)))
        if "f0" in mod_with_rid.columns:
            mod_with_rid = mod_with_rid.with_columns(
                pl.when(pl.col("f0").cast(pl.Float64).is_finite())
                .then(pl.col("f0").cast(pl.Float64))
                .otherwise(None)
                .alias("f0")
            )
        feat = slotfill.features(mod_with_rid)
        mb_raw = slotfill.score(feat, sf_weights)
        feat_with_mb = feat.select("__row_id", "f0_gap", "f0_rank").with_columns(pl.Series("__mb", mb_raw, dtype=pl.Float64))
        al_mb = pl.DataFrame({"__row_id": np.arange(n_rows, dtype=np.int64)}).join(
            feat_with_mb, on="__row_id", how="left", validate="1:1", maintain_order="left"
        )
        mb_aligned = al_mb["__mb"].to_numpy()

        # Preserve hypothesis evidence for multi-route rows (`is_member & is_h`) where apply_to_slots returned NaN!
        hm_eff = np.asarray(hm_wf, dtype=np.float64).copy()
        multi_h = is_m & is_h & (~np.isfinite(hm_eff))
        if multi_h.any() and is_h.any():
            h_df = mod_wf.filter(pl.Series(is_h))
            z_pq_h = z_within_group(h_df, "__p_phys_q", group=("qid",), clip_val=3.5)
            full_z_pq_h = np.zeros(n_rows, dtype=np.float64)
            full_z_pq_h[is_h] = z_pq_h
            f0_g = al_mb["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
            f0_r = al_mb["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
            hm_fallback = (
                mb_aligned
                + arm1_wf.hyp_f0_extra * f0_g
                + arm1_wf.hyp_f0_rank_extra * f0_r
                + arm1_wf.hyp_phys_weight * full_z_pq_h
            )
            hm_eff = np.where(multi_h, hm_fallback, hm_eff)

        fh_gap_p2 = (
            compute_formula_gap(mod_wf, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=-4.0)
            if (has_p2_rows and "fh_logp" in mod_wf.columns)
            else np.zeros(n_rows, dtype=np.float64)
        )
        if has_p2_rows and pass2_cal is not None:
            hm_eff = _align_pass2_hm(
                common_slots,
                mod_wf["__p_phys_q"].cast(pl.Float64).fill_nan(None).to_numpy(),
                hm_eff,
                is_m,
                is_h,
                is_p2_row,
                fh_gap_p2,
                pass2_cal,
            )
    else:
        fh_gap_p2 = (
            compute_formula_gap(common_slots, "fh_logp", scale=5.0, clip_lo=-4.0, null_when_covered=-4.0)
            if (has_p2_rows and "fh_logp" in common_slots.columns)
            else np.zeros(n_rows, dtype=np.float64)
        )

    if rag_free_novelty:
        phys_nov = _make_rag_free_physics_model(arm1_wf.physics_model)
        arm1_nov = replace(arm1_wf, physics_model=phys_nov)
        mod_nov, _, hm_nov_raw, _ = arm1_nov.apply_to_slots(
            common_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
        )
        arm1_gap_nov = replace(
            arm1_nov,
            cross_formula_member=True,
            w_phys=w_phys_gap,
            w_phys_q=w_phys_q_gap,
            w_fh_m=w_fh_gap,
        )
        um_gap_nov = np.full(n_rows, np.nan, dtype=np.float64)
        if is_m.any():
            u_sc_nov, _, _ = arm1_gap_nov.score_listed(common_slots.filter(pl.Series(is_m)))
            um_gap_nov[is_m] = u_sc_nov
        um_ord_nov = _compute_member_ordering(common_slots, mod_nov, w_fh_member=w_fh_member)
        if is_m.any():
            mem_sp_nov = (
                common_slots.filter(pl.Series(is_m))
                .select("qid", pl.Series("__uord", um_ord_nov[is_m]))
                .group_by("qid")
                .agg(__ord_sd=pl.col("__uord").std().fill_null(0.0).fill_nan(0.0))
            )
            osd_nov = (
                common_slots.select("qid")
                .join(mem_sp_nov, on="qid", how="left", maintain_order="left")["__ord_sd"]
                .fill_null(0.0)
                .to_numpy()
            )
            flat_m_nov = is_m & (osd_nov <= 1e-12) & np.isfinite(um_gap_nov)
            if bool(flat_m_nov.any()):
                um_ord_nov = np.where(flat_m_nov, um_gap_nov, um_ord_nov)
        mod_nov_rid = mod_nov.with_columns(pl.Series("__row_id", np.arange(n_rows, dtype=np.int64)))
        if "f0" in mod_nov_rid.columns:
            mod_nov_rid = mod_nov_rid.with_columns(
                pl.when(pl.col("f0").cast(pl.Float64).is_finite()).then(pl.col("f0").cast(pl.Float64)).otherwise(None).alias("f0")
            )
        feat_nov = slotfill.features(mod_nov_rid)
        mb_nov_raw = slotfill.score(feat_nov, sf_weights)
        al_mb_nov = pl.DataFrame({"__row_id": np.arange(n_rows, dtype=np.int64)}).join(
            feat_nov.select("__row_id", "f0_gap", "f0_rank").with_columns(pl.Series("__mb", mb_nov_raw, dtype=pl.Float64)),
            on="__row_id",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        mb_nov = al_mb_nov["__mb"].to_numpy()
        hm_nov = np.asarray(hm_nov_raw, dtype=np.float64).copy()
        mh_nov = is_m & is_h & (~np.isfinite(hm_nov))
        if mh_nov.any() and is_h.any():
            h_df_n = mod_nov.filter(pl.Series(is_h))
            z_pq_hn = z_within_group(h_df_n, "__p_phys_q", group=("qid",), clip_val=3.5)
            fz_hn = np.zeros(n_rows, dtype=np.float64)
            fz_hn[is_h] = z_pq_hn
            hm_nov_fb = (
                mb_nov
                + arm1_wf.hyp_f0_extra * al_mb_nov["f0_gap"].fill_null(0.0).fill_nan(0.0).to_numpy()
                + arm1_wf.hyp_f0_rank_extra * al_mb_nov["f0_rank"].fill_null(0.0).fill_nan(0.0).to_numpy()
                + arm1_wf.hyp_phys_weight * fz_hn
            )
            hm_nov = np.where(mh_nov, hm_nov_fb, hm_nov)
        pq_nov_arr = mod_nov["__p_phys_q"].cast(pl.Float64).fill_nan(None).to_numpy()
        if has_p2_rows and pass2_cal is not None:
            hm_nov = _align_pass2_hm(
                common_slots,
                pq_nov_arr,
                hm_nov,
                is_m,
                is_h,
                is_p2_row,
                fh_gap_p2,
                pass2_cal,
            )
        qnov_in = extract_query_novelty_inputs(
            common_slots,
            p_phys_joint=pq_nov_arr,
            u_member=um_gap_nov,
            query_meta=query_meta,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        work = mod_nov.with_columns(
            pl.Series("__ord", um_ord_nov, dtype=pl.Float64).fill_nan(None),
            pl.Series("__hm", hm_nov, dtype=pl.Float64).fill_nan(None),
            pl.Series("__mb", mb_nov, dtype=pl.Float64).fill_nan(None),
            pl.Series("__is_m", is_m),
            pl.Series("__is_h", is_h),
            pl.Series("__is_p2", is_p2_row),
            pl.Series("__fh_gap_p2", fh_gap_p2, dtype=pl.Float64).fill_nan(None),
        )
        tc_col = "tc_v3_norag" if "tc_v3_norag" in work.columns else None
        su_col_nov = "specuni_norag" if "specuni_norag" in work.columns else None
    else:
        pq_arr = mod_wf["__p_phys_q"].cast(pl.Float64).fill_nan(None).to_numpy()
        qnov_in = extract_query_novelty_inputs(
            common_slots,
            p_phys_joint=pq_arr,
            u_member=um_gap,
            query_meta=query_meta,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        work = mod_wf.with_columns(
            pl.Series("__ord", um_ord, dtype=pl.Float64).fill_nan(None),
            pl.Series("__hm", hm_eff, dtype=pl.Float64).fill_nan(None),
            pl.Series("__mb", mb_aligned, dtype=pl.Float64).fill_nan(None),
            pl.Series("__is_m", is_m),
            pl.Series("__is_h", is_h),
            pl.Series("__is_p2", is_p2_row),
            pl.Series("__fh_gap_p2", fh_gap_p2, dtype=pl.Float64).fill_nan(None),
        )
        tc_col = "tc_v3_rag" if "tc_v3_rag" in work.columns else None
        su_col_nov = "specuni_rag" if "specuni_rag" in work.columns else ("specuni_norag" if "specuni_norag" in work.columns else None)

    s2_col = "s2" if "s2" in work.columns else None
    qsd_aggs: list[pl.Expr] = []
    if s2_col is not None:
        qsd_aggs.append(pl.col("s2").cast(pl.Float64).fill_nan(None).std().fill_null(1.0).replace(0.0, 1.0).alias("s2_sd"))
    else:
        qsd_aggs.append(pl.lit(1.0, dtype=pl.Float64).alias("s2_sd"))
    if tc_col is not None:
        qsd_aggs.append(pl.col(tc_col).cast(pl.Float64).fill_nan(None).std().fill_null(1.0).replace(0.0, 1.0).alias("tc_sd"))
    else:
        qsd_aggs.append(pl.lit(1.0, dtype=pl.Float64).alias("tc_sd"))
    qsd = work.group_by("qid").agg(qsd_aggs)

    m_aggs: list[pl.Expr] = [
        pl.col("__p_phys_q").cast(pl.Float64).fill_nan(None).first().alias("m1_pq"),
    ]
    if tc_col is not None:
        m_aggs.append(pl.col(tc_col).cast(pl.Float64).fill_nan(None).first().alias("m1_tc"))
    else:
        m_aggs.append(pl.lit(None, dtype=pl.Float64).alias("m1_tc"))
    if s2_col is not None:
        m_aggs.extend([
            pl.col("s2").cast(pl.Float64).fill_nan(None).max().alias("m_max_s2"),
            pl.col("s2").cast(pl.Float64).fill_nan(None).first().alias("s2_1"),
            pl.col("s2").cast(pl.Float64).fill_nan(None).slice(1, 1).first().alias("s2_2"),
            pl.col("s2").cast(pl.Float64).fill_nan(None).head(top_k_sd).std().fill_null(1.0).replace(0.0, 1.0).alias("s2_top_sd"),
        ])
    else:
        m_aggs.extend([
            pl.lit(None, dtype=pl.Float64).alias("m_max_s2"),
            pl.lit(None, dtype=pl.Float64).alias("s2_1"),
            pl.lit(None, dtype=pl.Float64).alias("s2_2"),
            pl.lit(1.0, dtype=pl.Float64).alias("s2_top_sd"),
        ])

    m_agg = (
        work.filter(pl.col("__is_m"))
        .sort(["qid", "__ord", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg(m_aggs)
    )

    h_aggs: list[pl.Expr] = [
        pl.len().alias("n_hyps"),
        pl.col("__p_phys_q").cast(pl.Float64).fill_nan(None).first().alias("h1_pq"),
        pl.col("__mb").first().alias("h1_mb"),
    ]
    if tc_col is not None:
        h_aggs.append(pl.col(tc_col).cast(pl.Float64).fill_nan(None).first().alias("h1_tc"))
    else:
        h_aggs.append(pl.lit(None, dtype=pl.Float64).alias("h1_tc"))
    if s2_col is not None:
        h_aggs.append(pl.col("s2").cast(pl.Float64).fill_nan(None).first().alias("h1_s2"))
    else:
        h_aggs.append(pl.lit(None, dtype=pl.Float64).alias("h1_s2"))

    h1_sort_cols = ["qid", "__hm", "ik14"] if rag_free_novelty else ["qid", "__hm", "release", "ik14"]
    h1_sort_desc = [False, True, False] if rag_free_novelty else [False, True, True, False]
    h1_top = (
        work.filter(pl.col("__is_h"))
        .sort(h1_sort_cols, descending=h1_sort_desc, nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg(h_aggs)
    )

    # Member physics Shannon entropy (top-25 DB members)
    ent_rows: list[tuple[int, float]] = []
    for (q,), grp in work.filter(pl.col("__is_m")).select("qid", "__p_phys_q").group_by("qid"):
        pq = grp["__p_phys_q"].drop_nulls().to_numpy()
        pq = pq[np.isfinite(pq)]
        if len(pq) >= 2:
            top = np.sort(pq)[::-1][:top_k_sd]
            ex = np.exp(1.5 * (top - top[0]))
            pr = ex / ex.sum()
            ent = float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0))))
        else:
            ent = 0.0
        ent_rows.append((int(q), ent))
    ent_df = (
        pl.DataFrame(ent_rows, schema={"qid": pl.Int64, "mem_ent": pl.Float64}, orient="row")
        if ent_rows
        else pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "mem_ent": pl.Series([], dtype=pl.Float64)})
    )

    # Optional calibrated IsoDiff-v2 cross-channel scalar: max_hyp(iso_gate * iso_delta) - max_mem(iso_gate * iso_delta)
    if "iso_delta" in common_slots.columns:
        if "iso_gate" in common_slots.columns:
            iso_gd_expr = (
                pl.when(
                    pl.col("iso_delta").cast(pl.Float64).is_finite()
                    & pl.col("iso_gate").cast(pl.Float64).is_finite()
                )
                .then(pl.col("iso_gate").cast(pl.Float64) * pl.col("iso_delta").cast(pl.Float64))
                .otherwise(None)
                .alias("__iso_gd")
            )
        else:
            iso_gd_expr = (
                pl.when(pl.col("iso_delta").cast(pl.Float64).is_finite())
                .then(pl.col("iso_delta").cast(pl.Float64))
                .otherwise(None)
                .alias("__iso_gd")
            )
        iso_q_df = (
            common_slots.select(pl.col("qid").cast(pl.Int64), pl.Series("__is_m_iso", is_m), iso_gd_expr)
            .group_by("qid")
            .agg(
                __iso_mem_max=pl.col("__iso_gd").filter(pl.col("__is_m_iso")).max(),
                __iso_hyp_max=pl.col("__iso_gd").filter(~pl.col("__is_m_iso")).max(),
            )
            .with_columns(
                iso_hyp_vs_mem_delta=(
                    pl.when(pl.col("__iso_hyp_max").is_finite() & pl.col("__iso_mem_max").is_finite())
                    .then((pl.col("__iso_hyp_max") - pl.col("__iso_mem_max")).clip(-4.0, 4.0))
                    .otherwise(0.0)
                )
            )
            .select("qid", "iso_hyp_vs_mem_delta")
        )
    else:
        iso_q_df = pl.DataFrame(
            {"qid": pl.Series([], dtype=pl.Int64), "iso_hyp_vs_mem_delta": pl.Series([], dtype=pl.Float64)}
        )

    q_df = (
        qnov_in.join(g_q_df, on="qid", how="left")
        .join(ent_df, on="qid", how="left")
        .join(qsd, on="qid", how="left")
        .join(m_agg, on="qid", how="left")
        .join(h1_top, on="qid", how="left")
        .join(iso_q_df, on="qid", how="left")
        .with_columns(
            n_hyps=pl.col("n_hyps").fill_null(0).cast(pl.Float64),
            g_c2=pl.col("g_c2").fill_null(0.5).fill_nan(0.5),
            mem_ent=pl.col("mem_ent").fill_null(0.0).fill_nan(0.0),
            iso_hyp_vs_mem_delta=pl.col("iso_hyp_vs_mem_delta").fill_null(0.0).fill_nan(0.0),
            s2_m1_margin_z=((pl.col("s2_1") - pl.col("s2_2")) / pl.col("s2_top_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
            h1_mbase_lvl=((pl.col("h1_mb") / 3.0) + 1.0).clip(-3.0, 3.0).fill_null(-1.5).fill_nan(-1.5),
            h1_vs_m1_pq=(pl.col("h1_pq") - pl.col("m1_pq")).clip(-3.0, 3.0).fill_null(-1.0).fill_nan(-1.0),
            h1_vs_m1_tc=((pl.col("h1_tc") - pl.col("m1_tc")) / pl.col("tc_sd")).clip(-3.0, 3.0).fill_null(-1.0).fill_nan(-1.0),
            h1_vs_mmax_s2=((pl.col("h1_s2") - pl.col("m_max_s2")) / pl.col("s2_sd")).clip(-4.0, 3.0).fill_null(-2.0).fill_nan(-2.0),
        )
        .with_columns(h1_vs_mmax_s2_gated=(pl.col("g_c2") * pl.col("h1_vs_mmax_s2")).fill_null(-1.0).fill_nan(-1.0))
    )

    if has_p2_rows:
        # Strictly RAG-free (when rag_free_novelty=True) DB-anchored Pass-2 cross-channel features.
        # Member stats use `work` sorted by `["qid", "__ord", "ik14"]` (RAG-free `um_ord_nov`) so
        # Pass-2 novelty & `pi_slate` are 0.0 ULP immune to `specuni_rag` / `tc_v3_rag` / `e2e_score`
        # AND invariant to the number of injected Pass-2 decoys.
        def _fin(col_name: str) -> pl.Expr:
            e = pl.col(col_name).cast(pl.Float64)
            return pl.when(e.is_finite()).then(e).otherwise(None)

        p2_m_aggs: list[pl.Expr] = [
            _fin("__p_phys_q").max().alias("__p2_m_max_pq"),
            _fin("__p_phys_q").head(top_k_sd).std().fill_null(0.5).clip(lower_bound=0.25).alias("__p2_m_sd_pq"),
        ]
        if su_col_nov is not None:
            p2_m_aggs.extend([
                _fin(su_col_nov).max().alias("__p2_m_max_su"),
                _fin(su_col_nov).head(top_k_sd).std().fill_null(1.0).clip(lower_bound=0.35).alias("__p2_m_sd_su"),
            ])
        else:
            p2_m_aggs.extend([
                pl.lit(None, dtype=pl.Float64).alias("__p2_m_max_su"),
                pl.lit(1.0, dtype=pl.Float64).alias("__p2_m_sd_su"),
            ])
        if tc_col is not None:
            p2_m_aggs.extend([
                _fin(tc_col).max().alias("__p2_m_max_tc"),
                _fin(tc_col).head(top_k_sd).std().fill_null(1.0).clip(lower_bound=0.50).alias("__p2_m_sd_tc"),
            ])
        else:
            p2_m_aggs.extend([
                pl.lit(None, dtype=pl.Float64).alias("__p2_m_max_tc"),
                pl.lit(1.0, dtype=pl.Float64).alias("__p2_m_sd_tc"),
            ])
        p2_m_stats = (
            work.filter(pl.col("__is_m"))
            .sort(["qid", "__ord", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .agg(p2_m_aggs)
        )
        p2_h_aggs: list[pl.Expr] = [
            pl.col("__is_p2").first().fill_null(False).alias("h1_is_pass2_written"),
            ((~pl.col("__is_p2")) & (~pl.col("__is_m")) & _fin("__hm").is_not_null() & _fin("__p_phys_q").is_not_null())
            .any()
            .alias("has_stagea_h"),
            _fin("__p_phys_q").first().alias("__p2_h1_pq"),
            _fin("__p_phys_q").slice(1, 1).first().alias("__p2_h2_pq"),
            _fin("__fh_gap_p2").first().alias("__p2_h1_fh"),
        ]
        if su_col_nov is not None:
            p2_h_aggs.append(_fin(su_col_nov).first().alias("__p2_h1_su"))
        else:
            p2_h_aggs.append(pl.lit(None, dtype=pl.Float64).alias("__p2_h1_su"))
        if tc_col is not None:
            p2_h_aggs.append(_fin(tc_col).first().alias("__p2_h1_tc"))
        else:
            p2_h_aggs.append(pl.lit(None, dtype=pl.Float64).alias("__p2_h1_tc"))
        p2_h_stats = (
            work.filter(pl.col("__is_h"))
            .sort(h1_sort_cols, descending=h1_sort_desc, nulls_last=True)
            .group_by("qid", maintain_order=True)
            .agg(p2_h_aggs)
        )
        q_df = (
            q_df.join(p2_m_stats, on="qid", how="left")
            .join(p2_h_stats, on="qid", how="left")
            .with_columns(
                h1_is_pass2_written=pl.col("h1_is_pass2_written").fill_null(False),
                has_stagea_h=pl.col("has_stagea_h").fill_null(False),
                h1_vs_mmax_pq=((pl.col("__p2_h1_pq") - pl.col("__p2_m_max_pq")) / pl.col("__p2_m_sd_pq")).clip(-3.0, 4.0).fill_null(-1.0).fill_nan(-1.0),
                h1_vs_mmax_su=((pl.col("__p2_h1_su") - pl.col("__p2_m_max_su")) / pl.col("__p2_m_sd_su")).clip(-3.0, 4.0).fill_null(-1.0).fill_nan(-1.0),
                h1_vs_mmax_tc=((pl.col("__p2_h1_tc") - pl.col("__p2_m_max_tc")) / pl.col("__p2_m_sd_tc")).clip(-3.0, 4.0).fill_null(-1.0).fill_nan(-1.0),
                h1_margin_pq=((pl.col("__p2_h1_pq") - pl.col("__p2_h2_pq")) / pl.col("__p2_m_sd_pq")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
                h1_fh_gap_feat=pl.col("__p2_h1_fh").clip(-4.0, 0.0).fill_null(-2.0).fill_nan(-2.0),
            )
            .drop(
                "__p2_m_max_pq",
                "__p2_m_sd_pq",
                "__p2_m_max_su",
                "__p2_m_sd_su",
                "__p2_m_max_tc",
                "__p2_m_sd_tc",
                "__p2_h1_pq",
                "__p2_h2_pq",
                "__p2_h1_fh",
                "__p2_h1_su",
                "__p2_h1_tc",
            )
        )

    if skip_rag_pass:
        return q_df, {}, a1_diag

    # Compute per-route normalized gaps & ranks (supports both disjoint and multi-route keys!)
    n = common_slots.height
    qid_arr = common_slots["qid"].to_numpy().astype(np.int64)
    ik_arr = common_slots["ik14"].to_numpy()
    rel_arr = common_slots["release"].cast(pl.Float64).fill_nan(None).to_numpy()

    ut_m = np.full(n, -8.0, dtype=np.float64)
    lr_m = np.full(n, 10.0, dtype=np.float64)
    rk_m = np.full(n, 9999, dtype=np.int32)
    if is_m.any():
        aux_m = pl.DataFrame({
            "__idx": np.arange(n, dtype=np.int64)[is_m],
            "qid": qid_arr[is_m],
            "ik14": ik_arr[is_m],
            "ord": um_ord[is_m],
            "gap": um_gap[is_m],
        }).with_columns(pl.col("ord").fill_nan(None), pl.col("gap").fill_nan(None))
        ms = aux_m.sort(["qid", "ord", "ik14"], descending=[False, True, False], nulls_last=True).with_columns(
            rk=pl.int_range(1, pl.len() + 1).over("qid")
        )
        msd = ms.filter(pl.col("rk") <= top_k_sd).group_by("qid", maintain_order=True).agg(
            sd=pl.col("gap").std().fill_null(1.0).replace(0.0, 1.0),
            top=pl.col("gap").first(),
        )
        ms = ms.join(msd, on="qid", how="left", maintain_order="left").with_columns(
            ut=((pl.col("gap") - pl.col("top")) / pl.col("sd")).clip(-8.0, 0.0).fill_null(-8.0).cum_min().over("qid"),
            lr=pl.col("rk").cast(pl.Float64).log(),
        )
        mi = ms["__idx"].to_numpy()
        ut_m[mi] = ms["ut"].to_numpy()
        lr_m[mi] = ms["lr"].to_numpy()
        rk_m[mi] = ms["rk"].to_numpy()

    ut_h = np.full(n, -8.0, dtype=np.float64)
    lr_h = np.full(n, 10.0, dtype=np.float64)
    rk_h = np.full(n, 9999, dtype=np.int32)
    if is_h.any():
        aux_h = pl.DataFrame({
            "__idx": np.arange(n, dtype=np.int64)[is_h],
            "qid": qid_arr[is_h],
            "ik14": ik_arr[is_h],
            "hm": hm_eff[is_h],
            "rel": rel_arr[is_h],
        }).with_columns(pl.col("hm").fill_nan(None), pl.col("rel").fill_nan(None))
        hs = aux_h.sort(["qid", "hm", "rel", "ik14"], descending=[False, True, True, False], nulls_last=True).with_columns(
            rk=pl.int_range(1, pl.len() + 1).over("qid")
        )
        hsd = hs.filter(pl.col("rk") <= top_k_sd).group_by("qid", maintain_order=True).agg(
            sd=pl.col("hm").std().fill_null(1.0).replace(0.0, 1.0),
            top=pl.col("hm").first(),
        )
        hs = hs.join(hsd, on="qid", how="left", maintain_order="left").with_columns(
            ut=((pl.col("hm") - pl.col("top")) / pl.col("sd")).clip(-8.0, 0.0).fill_null(-8.0),
            lr=pl.col("rk").cast(pl.Float64).log(),
        )
        hi = hs["__idx"].to_numpy()
        ut_h[hi] = hs["ut"].to_numpy()
        lr_h[hi] = hs["lr"].to_numpy()
        rk_h[hi] = hs["rk"].to_numpy()

    rdict = {
        "qid": qid_arr,
        "is_m": is_m,
        "is_h": is_h,
        "ut_m": ut_m,
        "lr_m": lr_m,
        "rk_m": rk_m,
        "ut_h": ut_h,
        "lr_h": lr_h,
        "rk_h": rk_h,
    }
    return q_df, rdict, a1_diag


def _normalized_route_logp(
    qid: np.ndarray,
    active_mask: np.ndarray,
    ut: np.ndarray,
    lr: np.ndarray,
    rk: np.ndarray,
    tau: float,
    gamma: float,
    *,
    k_norm: int = 25,
) -> np.ndarray:
    """Compute within-route conditional log-probabilities ``log P_route(k | S)`` normalized over all active rows."""
    lp = np.full(len(qid), -1e9, dtype=np.float64)
    idx = np.flatnonzero(active_mask)
    if len(idx) == 0:
        return lp
    raw = tau * ut[idx] - gamma * lr[idx]
    order = np.lexsort((rk[idx], qid[idx]))
    q_o = qid[idx[order]]
    raw_o = raw[order]
    lp_o = np.empty_like(raw_o)
    i = 0
    m = len(order)
    while i < m:
        j = i + 1
        qi = q_o[i]
        while j < m and q_o[j] == qi:
            j += 1
        seg = raw_o[i:j]
        mx = float(seg.max())
        lse = mx + float(np.log(float(np.exp(seg - mx).sum())))
        lp_o[i:j] = seg - lse
        i = j
    lp[idx[order]] = lp_o
    return lp


def _fit_conditional_route(
    rdict: dict[str, np.ndarray],
    truth_mask: np.ndarray,
    owners: pl.DataFrame,
    *,
    is_member_route: bool,
    protocol_meta: pl.DataFrame | None = None,
    board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
    gamma_floor: float = 0.30,
    k_norm: int = 25,
) -> tuple[float, float]:
    """Fit calibrated within-route conditional `(tau, gamma)` by board-weighted listwise softmax NLL."""
    qw_arr = compute_board_w1_weights(owners, protocol_meta, cfg=board_cfg) * owners.height
    qwm = {int(q): float(w) for q, w in zip(owners["qid"].to_list(), qw_arr.tolist(), strict=True)}
    if "cls" in owners.columns:
        event_qids = {
            int(q)
            for q, c in zip(owners["qid"].to_list(), owners["cls"].to_list(), strict=True)
            if ((str(c) != "C3") if is_member_route else (str(c) == "C3"))
        }
    else:
        event_qids = set(qwm.keys())
    q_set = set(qwm.keys()) & event_qids
    if not q_set:
        return 1.25, max(0.80, gamma_floor)
    if is_member_route:
        active = rdict["is_m"] & np.isin(rdict["qid"], list(q_set)) & ((rdict["rk_m"] <= k_norm) | truth_mask)
        rk = rdict["rk_m"]
        ut = rdict["ut_m"]
        lr = rdict["lr_m"]
    else:
        active = rdict["is_h"] & np.isin(rdict["qid"], list(q_set)) & ((rdict["rk_h"] <= k_norm) | truth_mask)
        rk = rdict["rk_h"]
        ut = rdict["ut_h"]
        lr = rdict["lr_h"]

    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return 1.25, max(0.80, gamma_floor)
    order = np.lexsort((rk[idx], rdict["qid"][idx]))
    sel = idx[order]
    q_o = rdict["qid"][sel]
    t_o = truth_mask[sel]

    starts: list[int] = []
    ends: list[int] = []
    t_idx: list[int] = []
    g_w: list[float] = []
    i = 0
    m = len(sel)
    while i < m:
        j = i + 1
        qi = q_o[i]
        while j < m and q_o[j] == qi:
            j += 1
        hits = np.flatnonzero(t_o[i:j])
        if j - i >= 2 and len(hits) >= 1 and qwm.get(int(qi), 0.0) > 0.0:
            starts.append(i)
            ends.append(j)
            t_idx.append(int(hits[0]))
            g_w.append(qwm[int(qi)])
        i = j

    if not starts:
        return 1.25, max(0.80, gamma_floor)

    act = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)])
    sel_a = sel[act]
    n_s = np.zeros(len(starts), dtype=np.int64)
    n_e = np.zeros(len(ends), dtype=np.int64)
    cur = 0
    for g in range(len(starts)):
        ln = ends[g] - starts[g]
        n_s[g] = cur
        n_e[g] = cur + ln
        cur += ln
    t_a = np.asarray(t_idx, dtype=np.int64)
    w_a = np.asarray(g_w, dtype=np.float64)
    F = np.column_stack([ut[sel_a], -lr[sel_a]])

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        loss, g_logits = _group_softmax_nll_and_grad(F @ p, n_s, n_e, t_a, w_a)
        reg_diff = p - 1.0
        return float(loss + 0.005 * np.dot(reg_diff, reg_diff)), F.T @ g_logits + 0.01 * reg_diff

    res = minimize(obj, np.array([1.2, max(1.0, gamma_floor)]), method="L-BFGS-B", jac=True, bounds=[(0.0, 4.0), (gamma_floor, 4.0)])
    return float(res.x[0]), float(res.x[1])


@dataclass(frozen=True)
class CommonKeyPosteriorModel:
    """Calibrated Bayesian Law-of-Total-Probability issuer over deduplicated unique ``metric_key``s.

    Computes ONE shared Bayesian posterior probability per unique key ``k``:
      P(k | S) = (1 - P_abs(S)) * p_in_m * P_M(k | S, DB)
               + P_abs(S)       * p_in_h * P_H(k | S, novel)
    and explicitly tracks outside-slate novelty mass:
      P_outside(S) = (1 - P_abs(S)) * (1 - p_in_m) + P_abs(S) * (1 - p_in_h).
    """

    tau_m: float
    gamma_m: float
    tau_h: float
    gamma_h: float
    abs_feature_names: tuple[str, ...]
    abs_bias: float
    abs_weights: tuple[float, ...]
    p_in_m: float = 0.96
    p_in_h: float = 0.3927272727272727  # exact Bayes coverage ratio => slate prior 0.12 at board C3=0.25
    w_fh_member: float = 0.15
    w_phys_gap: float = 0.25
    w_phys_q_gap: float = 0.36
    w_fh_gap: float = 0.281
    top_k_sd: int = 25
    k_norm: int = 25
    rag_free_novelty: bool = False
    c1_margin_gate: bool = False
    c1_min_prob: float = 0.80
    c1_margin_min_prob: float = 0.50
    c1_margin_min_gap: float = 0.15
    c1_margin_min_peaks: int = 3
    pass2_calibration: Pass2WrittenCalibration | None = None

    def to_dict(self) -> dict:
        out = asdict(self)
        if out.get("pass2_calibration") is None:
            out.pop("pass2_calibration", None)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> CommonKeyPosteriorModel:
        valid: dict[str, object] = {}
        for k, v in d.items():
            if k not in cls.__dataclass_fields__:
                continue
            if k == "pass2_calibration":
                valid[k] = Pass2WrittenCalibration.from_dict(v) if isinstance(v, dict) else v
            elif isinstance(v, list):
                valid[k] = tuple(v)
            else:
                valid[k] = v
        return cls(**valid)

    def predict_query_absence(
        self,
        q_df: pl.DataFrame,
        novelty_model: ConformalNoveltyModel,
    ) -> pl.DataFrame:
        """Compute calibrated ``p_absent``, ``p_outside_slate``, and ``pi_slate`` per query."""
        jf = novelty_model.featurize(q_df)
        if self.abs_feature_names:
            X = np.column_stack([
                np.nan_to_num(
                    jf[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if c in jf.columns
                else np.zeros(jf.height, dtype=np.float64)
                for c in self.abs_feature_names
            ])
            w = np.asarray(self.abs_weights, dtype=np.float64)
            z_abs = np.clip(self.abs_bias + X @ w, -25.0, 25.0)
        else:
            z_abs = np.full(jf.height, self.abs_bias, dtype=np.float64)
        p_abs = np.clip(_sigmoid(z_abs), 1e-6, 1.0 - 1e-6)

        p_in_h_eff = np.full(jf.height, float(np.clip(self.p_in_h, 1e-6, 1.0)), dtype=np.float64)
        p2 = self.pass2_calibration
        if (
            p2 is not None
            and p2.enabled
            and "h1_is_pass2_written" in jf.columns
            and jf.height > 0
        ):
            is_p2_q = jf["h1_is_pass2_written"].fill_null(False).to_numpy().astype(bool)
            if bool(is_p2_q.any()):
                if p2.abs_feature_names and p2.abs_weights:
                    X_p2 = np.column_stack([
                        np.nan_to_num(
                            jf[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        if c in jf.columns
                        else np.zeros(jf.height, dtype=np.float64)
                        for c in p2.abs_feature_names
                    ])
                    w_p2 = np.asarray(p2.abs_weights, dtype=np.float64)
                    z_p2 = np.clip(float(p2.abs_bias) + X_p2 @ w_p2, -25.0, 25.0)
                else:
                    z_p2 = np.full(jf.height, float(p2.abs_bias), dtype=np.float64)
                p_p2 = np.clip(_sigmoid(z_p2), 1e-6, 1.0 - 1e-6)
                has_sa_q = (
                    jf["has_stagea_h"].fill_null(False).to_numpy().astype(bool)
                    if "has_stagea_h" in jf.columns
                    else np.zeros(jf.height, dtype=bool)
                )
                # On mixed queries that already have Stage-B-scored Stage-A hypotheses, never let
                # Pass-2 calibration drop `p_absent` or `p_in_h` below Stage-A's detection floor.
                z_p2_eff = np.where(has_sa_q, np.maximum(z_abs, z_p2), z_p2)
                p_p2_eff = np.where(has_sa_q, np.maximum(p_abs, p_p2), p_p2)
                p_in_h_p2 = float(np.clip(p2.p_in_h, 1e-6, 1.0))
                p_in_h_p2_eff = np.where(has_sa_q, max(float(np.clip(self.p_in_h, 1e-6, 1.0)), p_in_h_p2), p_in_h_p2)
                z_abs = np.where(is_p2_q, z_p2_eff, z_abs)
                p_abs = np.where(is_p2_q, p_p2_eff, p_abs)
                p_in_h_eff = np.where(is_p2_q, p_in_h_p2_eff, p_in_h_eff)

        has_m = (
            jf["n_members"].fill_null(1).to_numpy() > 0
            if "n_members" in jf.columns
            else np.ones(jf.height, dtype=bool)
        )
        has_h = (
            jf["n_hyps"].fill_null(1).to_numpy() > 0
            if "n_hyps" in jf.columns
            else np.ones(jf.height, dtype=bool)
        )
        if p2 is not None and p2.enabled and "h1_is_pass2_written" in jf.columns and jf.height > 0:
            empty_db_p2 = (~has_m) & has_h & jf["h1_is_pass2_written"].fill_null(False).to_numpy().astype(bool)
            if bool(empty_db_p2.any()):
                z_abs = np.where(empty_db_p2, 13.815510557964274, z_abs)
                p_abs = np.where(empty_db_p2, 1.0 - 1e-6, p_abs)
        mass_m = np.where(has_m, (1.0 - p_abs) * float(np.clip(self.p_in_m, 1e-6, 1.0)), 0.0)
        mass_h = np.where(has_h, p_abs * p_in_h_eff, 0.0)
        p_outside = np.clip(1.0 - mass_m - mass_h, 0.0, 1.0)
        pi_slate = np.where(
            (mass_m + mass_h) > 1e-12,
            np.clip(mass_h / np.maximum(mass_m + mass_h, 1e-12), 1e-6, 1.0 - 1e-6),
            0.5,
        )
        return jf.with_columns(
            pl.Series("abs_logit", z_abs, dtype=pl.Float64),
            pl.Series("p_absent", p_abs, dtype=pl.Float64),
            pl.Series("p_in_h_eff", p_in_h_eff, dtype=pl.Float64),
            pl.Series("p_outside_slate", p_outside, dtype=pl.Float64),
            pl.Series("pi_slate", pi_slate, dtype=pl.Float64),
        )

    def score_from_tables(
        self,
        common_slots: pl.DataFrame,
        q_df: pl.DataFrame,
        rdict: dict[str, np.ndarray],
        novelty_model: ConformalNoveltyModel,
    ) -> tuple[np.ndarray, pl.DataFrame]:
        """Compute ONE shared Bayesian log-posterior ``log P(k | S)`` per unique `(qid, metric_key)`."""
        q_pred = self.predict_query_absence(q_df, novelty_model)
        sel_cols = ["qid", "p_absent", "p_in_h_eff"] + (
            ["h1_is_pass2_written"] if "h1_is_pass2_written" in q_pred.columns else []
        )
        joined = common_slots.select("qid").join(
            q_pred.select(sel_cols), on="qid", how="left", maintain_order="left"
        )
        p_abs_row = np.clip(joined["p_absent"].fill_null(0.25).fill_nan(0.25).to_numpy(), 1e-6, 1.0 - 1e-6)
        p_in_h_row = np.clip(
            joined["p_in_h_eff"].fill_null(float(self.p_in_h)).fill_nan(float(self.p_in_h)).to_numpy(),
            1e-6,
            1.0,
        )

        lp_m = _normalized_route_logp(
            rdict["qid"], rdict["is_m"], rdict["ut_m"], rdict["lr_m"], rdict["rk_m"],
            self.tau_m, self.gamma_m, k_norm=self.k_norm,
        )
        lp_h = _normalized_route_logp(
            rdict["qid"], rdict["is_h"], rdict["ut_h"], rdict["lr_h"], rdict["rk_h"],
            self.tau_h, self.gamma_h, k_norm=self.k_norm,
        )
        p2 = self.pass2_calibration
        if p2 is not None and p2.enabled and "h1_is_pass2_written" in joined.columns:
            is_p2_q_row = joined["h1_is_pass2_written"].fill_null(False).to_numpy().astype(bool)
            if bool(is_p2_q_row.any()):
                lp_h_p2 = _normalized_route_logp(
                    rdict["qid"], rdict["is_h"] & is_p2_q_row, rdict["ut_h"], rdict["lr_h"], rdict["rk_h"],
                    p2.tau_h, p2.gamma_h, k_norm=self.k_norm,
                )
                lp_h = np.where(is_p2_q_row, lp_h_p2, lp_h)

        log_w_m = np.log(1.0 - p_abs_row) + float(np.log(np.clip(self.p_in_m, 1e-6, 1.0)))
        log_w_h = np.log(p_abs_row) + np.log(p_in_h_row)

        comp_m = np.where(rdict["is_m"], log_w_m + lp_m, -1e9)
        comp_h = np.where(rdict["is_h"], log_w_h + lp_h, -1e9)

        both = rdict["is_m"] & rdict["is_h"]
        log_post = np.where(both, np.logaddexp(comp_m, comp_h), np.where(rdict["is_m"], comp_m, comp_h))
        log_post = np.nan_to_num(log_post, nan=-1e6, posinf=0.0, neginf=-1e6)
        return log_post, q_pred

    def score(
        self,
        common_slots: pl.DataFrame,
        arm1_wf: Arm1WithinFormulaModel,
        sf_weights: slotfill.Weights,
        novelty_model: ConformalNoveltyModel,
        *,
        query_meta: pl.DataFrame | None = None,
    ) -> tuple[np.ndarray, pl.DataFrame, dict[str, float]]:
        """Score deduplicated common-key slots end-to-end."""
        q_df, rdict, a1_diag = _compute_route_tables(
            common_slots,
            arm1_wf,
            sf_weights,
            query_meta=query_meta,
            w_fh_member=self.w_fh_member,
            w_phys_gap=self.w_phys_gap,
            w_phys_q_gap=self.w_phys_q_gap,
            w_fh_gap=self.w_fh_gap,
            top_k_sd=self.top_k_sd,
            rag_free_novelty=self.rag_free_novelty,
            c1_margin_gate=self.c1_margin_gate,
            c1_min_prob=self.c1_min_prob,
            c1_margin_min_prob=self.c1_margin_min_prob,
            c1_margin_min_gap=self.c1_margin_min_gap,
            c1_margin_min_peaks=self.c1_margin_min_peaks,
            pass2_cal=self.pass2_calibration,
        )
        log_post, q_pred = self.score_from_tables(common_slots, q_df, rdict, novelty_model)
        return log_post, q_pred, a1_diag

    @classmethod
    def fit_from_tables(
        cls,
        q_df: pl.DataFrame,
        rdict: dict[str, np.ndarray],
        truth_mask: np.ndarray,
        owners: pl.DataFrame,
        novelty_model: ConformalNoveltyModel,
        *,
        protocol_meta: pl.DataFrame | None = None,
        board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
        abs_feature_names: Sequence[str] = DEFAULT_ABSENCE_FEATURES,
        p_in_m: float = 0.96,
        c3_slate_prior: float = 0.12,
        gamma_h_floor: float = 0.80,
        l2_abs: float = 0.005,
        w_fh_member: float = 0.15,
        w_phys_gap: float = 0.25,
        w_phys_q_gap: float = 0.36,
        w_fh_gap: float = 0.281,
        top_k_sd: int = 25,
        k_norm: int = 25,
        rag_free_novelty: bool = False,
        c1_margin_gate: bool = False,
        c1_min_prob: float = 0.80,
        c1_margin_min_prob: float = 0.50,
        c1_margin_min_gap: float = 0.15,
        c1_margin_min_peaks: int = 3,
    ) -> CommonKeyPosteriorModel:
        """Fit conditional route models and board-weighted monotone absence classifier strictly on training folds."""
        tau_m, gamma_m = _fit_conditional_route(
            rdict, truth_mask, owners, is_member_route=True,
            protocol_meta=protocol_meta, board_cfg=board_cfg, gamma_floor=0.30, k_norm=k_norm,
        )
        tau_h, gamma_h = _fit_conditional_route(
            rdict, truth_mask, owners, is_member_route=False,
            protocol_meta=protocol_meta, board_cfg=board_cfg, gamma_floor=gamma_h_floor, k_norm=k_norm,
        )

        tr_qids = set(owners["qid"].to_list())
        jf = owners.select("qid", "cls").join(
            novelty_model.featurize(q_df.filter(pl.col("qid").is_in(list(tr_qids)))),
            on="qid",
            how="left",
            maintain_order="left",
        )
        active_names = tuple(c for c in abs_feature_names if c in jf.columns)
        X = np.column_stack([
            np.nan_to_num(jf[c].cast(pl.Float64).fill_nan(None).fill_null(0.0).to_numpy(), nan=0.0)
            for c in active_names
        ])
        y = (jf["cls"] == "C3").to_numpy().astype(np.float64)
        qw = compute_board_w1_weights(owners, protocol_meta, cfg=board_cfg)

        bounds: list[tuple[float, float]] = [(-5.0, 2.0)]
        for nm in active_names:
            if nm in ("pq_m1_margin_z", "u_m1_margin_z", "s2_m1_margin_z", "c1_m1_prob"):
                bounds.append((-4.0, 0.0))
            else:
                bounds.append((0.0, 4.0))

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(p[0] + X @ p[1:], -25.0, 25.0)
            pr = _sigmoid(z)
            nll = -float(
                np.sum(
                    qw
                    * (
                        y * np.log(np.clip(pr, 1e-12, 1.0))
                        + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))
                    )
                )
            )
            err = qw * (pr - y)
            loss = nll + 0.5 * l2_abs * float(np.dot(p[1:], p[1:]))
            grad = np.concatenate([[float(err.sum())], X.T @ err + l2_abs * p[1:]])
            return loss, grad

        res = minimize(obj, np.zeros(1 + len(active_names), dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)

        # Exact Bayes slate-coverage factor p_in_h matching c3_slate_prior at board C3=board_cfg.c3_weight:
        #   (c3_board * p_in_h) / ((1 - c3_board) * p_in_m) = c3_slate_prior / (1 - c3_slate_prior)
        board_odds = board_cfg.c3_weight / max(1.0 - board_cfg.c3_weight, 1e-6)
        slate_odds = c3_slate_prior / max(1.0 - c3_slate_prior, 1e-6)
        p_in_h = float(np.clip(p_in_m * (slate_odds / max(board_odds, 1e-6)), 1e-3, 1.0))

        return cls(
            tau_m=tau_m,
            gamma_m=gamma_m,
            tau_h=tau_h,
            gamma_h=gamma_h,
            abs_feature_names=active_names,
            abs_bias=float(res.x[0]),
            abs_weights=tuple(float(v) for v in res.x[1:]),
            p_in_m=float(p_in_m),
            p_in_h=p_in_h,
            w_fh_member=w_fh_member,
            w_phys_gap=w_phys_gap,
            w_phys_q_gap=w_phys_q_gap,
            w_fh_gap=w_fh_gap,
            top_k_sd=top_k_sd,
            k_norm=k_norm,
            rag_free_novelty=bool(rag_free_novelty),
            c1_margin_gate=bool(c1_margin_gate),
            c1_min_prob=float(c1_min_prob),
            c1_margin_min_prob=float(c1_margin_min_prob),
            c1_margin_min_gap=float(c1_margin_min_gap),
            c1_margin_min_peaks=int(c1_margin_min_peaks),
        )

    @classmethod
    def fit(
        cls,
        common_slots: pl.DataFrame,
        truth_mask: np.ndarray,
        owners: pl.DataFrame,
        arm1_wf: Arm1WithinFormulaModel,
        sf_weights: slotfill.Weights,
        *,
        query_meta: pl.DataFrame | None = None,
        protocol_meta: pl.DataFrame | None = None,
        board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
        abs_feature_names: Sequence[str] = DEFAULT_ABSENCE_FEATURES,
        c3_slate_prior: float = 0.12,
        gamma_h_floor: float = 0.80,
        l2_abs: float = 0.005,
        w_fh_member: float = 0.15,
        w_phys_gap: float = 0.25,
        w_phys_q_gap: float = 0.36,
        w_fh_gap: float = 0.281,
        rag_free_novelty: bool = False,
        c1_margin_gate: bool = False,
        c1_min_prob: float = 0.80,
        c1_margin_min_prob: float = 0.50,
        c1_margin_min_gap: float = 0.15,
        c1_margin_min_peaks: int = 3,
    ) -> tuple[ConformalNoveltyModel, CommonKeyPosteriorModel]:
        """Fit ``ConformalNoveltyModel`` and ``CommonKeyPosteriorModel`` jointly on training folds."""
        q_df, rdict, _ = _compute_route_tables(
            common_slots,
            arm1_wf,
            sf_weights,
            query_meta=query_meta,
            w_fh_member=w_fh_member,
            w_phys_gap=w_phys_gap,
            w_phys_q_gap=w_phys_q_gap,
            w_fh_gap=w_fh_gap,
            rag_free_novelty=rag_free_novelty,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        tr_qids = set(owners["qid"].to_list())
        nov = ConformalNoveltyModel.fit(
            q_df.filter(pl.col("qid").is_in(list(tr_qids))),
            owners,
            protocol_meta=protocol_meta,
            signals=RAG_FREE_CONFORMAL_SIGNALS if rag_free_novelty else DEFAULT_CONFORMAL_SIGNALS,
            feature_names=RAG_FREE_NOVELTY_FEATURES if rag_free_novelty else DEFAULT_NOVELTY_FEATURES,
            board_cfg=board_cfg,
        )
        post = cls.fit_from_tables(
            q_df,
            rdict,
            truth_mask,
            owners,
            nov,
            protocol_meta=protocol_meta,
            board_cfg=board_cfg,
            abs_feature_names=abs_feature_names,
            c3_slate_prior=c3_slate_prior,
            gamma_h_floor=gamma_h_floor,
            l2_abs=l2_abs,
            w_fh_member=w_fh_member,
            w_phys_gap=w_phys_gap,
            w_phys_q_gap=w_phys_q_gap,
            w_fh_gap=w_fh_gap,
            rag_free_novelty=rag_free_novelty,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        return nov, post


@dataclass(frozen=True)
class IsoDiffArbitrationConfig:
    """Opt-in Top-8 same-formula differential arbitration on CommonKey Bayesian posterior logits.

    Preserves exact Bayesian posterior mass conservation (`sum_{k} P(k | S) + P_outside(S) == 1.0`)
    and total probability mass of the Top-8 same-formula finalist subset (`M_8 = sum_{k in S_8} P_0(k | S)`).
    """

    enabled: bool = False
    alpha: float = 0.0
    mode: str = "bayes_renorm"  # "bayes_renorm" or "slot_reorder"
    score_col: str = "iso_gate_delta"  # "iso_gate_delta" (iso_gate * iso_delta) or "iso_delta"
    top_k: int = 8
    protect_c1: bool = True
    c1_min_prob: float = 0.80
    ckpt_tag: str = ""
    within_channel: bool = False
    channel_factored: bool = False
    cross_channel_min_pi: float | None = None
    cross_channel_min_gate: float = 0.85
    ce0_scale: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> IsoDiffArbitrationConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def select_top_k_same_formula_finalists(
    df: pl.DataFrame,
    scores: np.ndarray,
    *,
    top_roster: int = 25,
    top_k: int = 8,
) -> pl.DataFrame:
    """Select up to `top_k` same-formula finalists sharing Rank-1's formula within Top-`top_roster` per query.

    Uses exact issuance order (`scores DESC, ik14 ASC`), matching `export_v11_top8.py` and live `IsoDiff-v2`.
    Returns a DataFrame containing the selected rows with `sf_rank` (1..top_k) and original `__row_idx`.
    """
    if df.is_empty():
        return df.with_columns(
            pl.Series("__row_idx", [], dtype=pl.Int64),
            pl.Series("sf_rank", [], dtype=pl.Int32),
        )
    n = df.height
    work = df.with_columns(
        pl.Series("__row_idx", np.arange(n, dtype=np.int64)),
        pl.Series("__base_sc", np.asarray(scores, dtype=np.float64)).fill_nan(None),
    )
    if "ik14" not in work.columns:
        work = work.with_columns(pl.lit("", dtype=pl.String).alias("ik14"))
    if "formula" not in work.columns or bool(work["formula"].is_null().any()):
        work = _fill_missing_formulas_by_smiles(work)
        if "formula" not in work.columns:
            work = work.with_columns(pl.lit("", dtype=pl.String).alias("formula"))

    ordered = (
        work.sort(["qid", "__base_sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(__rk=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32))
        .filter(pl.col("__rk") <= int(top_roster))
    )
    top1_f = ordered.filter(pl.col("__rk") == 1).select("qid", pl.col("formula").alias("__top1_f"))
    return (
        ordered.join(top1_f, on="qid", how="left", maintain_order="left")
        .filter(
            pl.col("formula").is_not_null()
            & (pl.col("formula").cast(pl.String) != "")
            & (pl.col("formula") == pl.col("__top1_f"))
        )
        .with_columns(sf_rank=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32))
        .filter(pl.col("sf_rank") <= int(top_k))
        .drop("__base_sc", "__rk", "__top1_f")
    )


def apply_isodiff_v2_arbitration(
    common_slots: pl.DataFrame,
    base_log_post: np.ndarray,
    cfg: IsoDiffArbitrationConfig | None,
    *,
    q_pred: pl.DataFrame | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply mass-preserving Top-8 same-formula IsoDiff-v2 arbitration to CommonKey log-posteriors.

    Modes:
      - ``"bayes_renorm"``: re-normalizes `log P_0(k | S) + alpha * d_k` strictly inside the Top-8
        same-formula finalist set `S_8`, preserving exact subset probability mass
        `M_8 = sum_{k in S_8} P_0(k | S)` and total probability `sum_k P(k | S) + P_outside(S) == 1.0`.
      - ``"slot_reorder"``: permutes the exact multiset of `base_log_post[S_8]` values by
        `base_log_post[S_8] + alpha * d[S_8]` (also strictly mass-preserving).

    Channel factoring & cross-channel gating:
      - ``within_channel=True`` (with ``cross_channel_min_pi=None``): partitions `S_8` into
        `S_8 ∩ is_member` and `S_8 ∩ ~is_member` and arbitrates each channel subset separately,
        preserving exact per-channel mass (`M_8` and `H_8`) and `pi_slate(q)` to 0.0 ULP.
      - ``cross_channel_min_pi is not None``: permits pooled cross-channel flips ONLY on queries
        where `pi_slate(q) >= cross_channel_min_pi` AND `iso_gate(q) >= cross_channel_min_gate`;
        all other queries are arbitrated strictly within-channel.
      - ``ce0_scale != 1.0``: scales `alpha` by `ce0_scale` on 0%-CE queries (`q_ce_absent >= 0.5`).
    """
    lp = np.asarray(base_log_post, dtype=np.float64).copy()
    if cfg is None or not cfg.enabled or float(cfg.alpha) == 0.0 or common_slots.is_empty():
        return lp, {"enabled": bool(cfg is not None and cfg.enabled), "applied_queries": 0, "skipped_c1_queries": 0}
    if "iso_delta" not in common_slots.columns:
        return lp, {"enabled": True, "applied_queries": 0, "skipped_missing_col": True}

    alpha = float(cfg.alpha)
    iso_d = common_slots["iso_delta"].cast(pl.Float64).fill_nan(None).to_numpy()
    iso_g = (
        common_slots["iso_gate"].cast(pl.Float64).fill_nan(None).to_numpy()
        if "iso_gate" in common_slots.columns
        else None
    )
    if cfg.score_col == "iso_gate_delta":
        if iso_g is not None:
            sig_arr = np.where(np.isfinite(iso_d) & np.isfinite(iso_g), iso_g * iso_d, np.nan)
        else:
            sig_arr = np.where(np.isfinite(iso_d), iso_d, np.nan)
    elif cfg.score_col == "iso_delta":
        sig_arr = np.where(np.isfinite(iso_d), iso_d, np.nan)
    elif cfg.score_col in common_slots.columns:
        raw_s = common_slots[cfg.score_col].cast(pl.Float64).fill_nan(None).to_numpy()
        sig_arr = np.where(np.isfinite(raw_s), raw_s, np.nan)
    else:
        return lp, {"enabled": True, "applied_queries": 0, "skipped_missing_col": True}

    qids_all = common_slots["qid"].to_numpy()
    if "is_member" in common_slots.columns:
        is_m_arr = common_slots["is_member"].fill_null(False).to_numpy().astype(bool)
    elif "member" in common_slots.columns:
        is_m_arr = common_slots["member"].fill_null(False).to_numpy().astype(bool)
    elif "written" in common_slots.columns:
        is_m_arr = (~common_slots["written"].fill_null(False)).to_numpy().astype(bool)
    else:
        is_m_arr = np.ones(common_slots.height, dtype=bool)

    c1_protected_qids: set[int] = set()
    if cfg.protect_c1 and "c1_prob" in common_slots.columns:
        c1_q = common_slots.group_by("qid").agg(
            __c1m=pl.col("c1_prob").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).max()
        )
        c1_protected_qids = {
            int(q)
            for q, v in c1_q.select("qid", "__c1m").iter_rows()
            if v is not None and float(v) >= float(cfg.c1_min_prob)
        }

    ce0_qids: set[int] = set()
    ce0_scale = float(cfg.ce0_scale)
    if ce0_scale != 1.0:
        if "q_ce_absent" in common_slots.columns:
            ce_q = common_slots.group_by("qid").agg(
                __ce0=pl.col("q_ce_absent").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).max()
            )
            ce0_qids = {
                int(q)
                for q, v in ce_q.select("qid", "__ce0").iter_rows()
                if v is not None and float(v) >= 0.5
            }
        elif q_pred is not None and "q_ce_absent" in q_pred.columns:
            ce0_qids = {
                int(q)
                for q, v in q_pred.select("qid", "q_ce_absent").iter_rows()
                if v is not None and np.isfinite(float(v)) and float(v) >= 0.5
            }

    pi_by_qid: dict[int, float] = {}
    if cfg.cross_channel_min_pi is not None:
        if q_pred is not None and not q_pred.is_empty() and "pi_slate" in q_pred.columns:
            for q_v, p_v in q_pred.select("qid", "pi_slate").iter_rows():
                if p_v is not None and np.isfinite(float(p_v)):
                    pi_by_qid[int(q_v)] = float(p_v)
        else:
            # Infer empirical slate channel mass ratio sum_{H} P(k|S) / sum_{M+H} P(k|S) from base_log_post
            prob_df = pl.DataFrame(
                {
                    "qid": qids_all.astype(np.int64),
                    "__is_m": is_m_arr,
                    "__p": np.exp(np.clip(lp, -700.0, 0.0)),
                }
            ).group_by("qid").agg(
                __pm=pl.col("__p").filter(pl.col("__is_m")).sum(),
                __ph=pl.col("__p").filter(~pl.col("__is_m")).sum(),
            )
            for q_v, pm_v, ph_v in prob_df.select("qid", "__pm", "__ph").iter_rows():
                tot = float(pm_v or 0.0) + float(ph_v or 0.0)
                pi_by_qid[int(q_v)] = float(ph_v or 0.0) / tot if tot > 1e-15 else 0.0

    sf_df = select_top_k_same_formula_finalists(common_slots, lp, top_roster=25, top_k=int(cfg.top_k))
    if sf_df.is_empty():
        return lp, {"enabled": True, "applied_queries": 0, "skipped_c1_queries": 0}

    ik_arr = common_slots["ik14"].cast(pl.String).to_numpy() if "ik14" in common_slots.columns else np.full(common_slots.height, "")
    def _arbitrate_subset(sub_ridx: np.ndarray, alpha_eff: float) -> bool:
        if len(sub_ridx) < 2:
            return False
        lp0 = lp[sub_ridx]
        d0 = sig_arr[sub_ridx]
        if not np.any(np.abs(d0) > 1e-12):
            return False
        if cfg.mode == "slot_reorder":
            orig_vals = np.sort(lp0)[::-1]
            arb_key = lp0 + alpha_eff * d0
            perm = np.lexsort((ik_arr[sub_ridx], -arb_key))
            lp[sub_ridx[perm]] = orig_vals
        elif cfg.mode == "bayes_renorm":
            mx0 = float(lp0.max())
            log_m_sub = mx0 + float(np.log(float(np.exp(lp0 - mx0).sum())))
            logits = lp0 + alpha_eff * d0
            mxl = float(logits.max())
            lse_l = mxl + float(np.log(float(np.exp(logits - mxl).sum())))
            lp[sub_ridx] = log_m_sub + (logits - lse_l)
        else:
            raise ValueError(f"Unknown IsoDiffArbitrationConfig.mode={cfg.mode!r}")
        return True
    applied_q = 0
    skipped_c1 = 0
    rank1_flips = 0
    cross_channel_q = 0
    cross_channel_flips = 0
    ce0_attenuated_q = 0
    for (qid,), grp in sf_df.group_by("qid", maintain_order=True):
        q = int(qid)
        if q in c1_protected_qids:
            skipped_c1 += 1
            continue
        ridx = grp["__row_idx"].to_numpy()
        fin = np.isfinite(sig_arr[ridx]) & np.isfinite(lp[ridx])
        ridx = ridx[fin]
        if len(ridx) < 2:
            continue
        old_top = int(ridx[int(np.argmax(lp[ridx]))])
        old_top_is_m = bool(is_m_arr[old_top])

        use_within = bool(cfg.within_channel or cfg.channel_factored) or (cfg.cross_channel_min_pi is not None)
        allow_cross = False
        if cfg.cross_channel_min_pi is not None:
            pi_q = pi_by_qid.get(q, 0.0)
            if iso_g is not None:
                g_vals = iso_g[ridx]
                g_fin = g_vals[np.isfinite(g_vals)]
                gate_q = float(np.median(g_fin)) if len(g_fin) else 0.0
            else:
                gate_q = 1.0
            if pi_q >= float(cfg.cross_channel_min_pi) and gate_q >= float(cfg.cross_channel_min_gate):
                use_within = False
                allow_cross = True

        # In hybrid mode (`cross_channel_min_pi is not None`), `ce0_scale` attenuates ONLY
        # cross-channel queries on 0%-CE, preserving full within-channel 0%-CE arbitration (e.g. H1).
        apply_ce0 = (q in ce0_qids) and (allow_cross if cfg.cross_channel_min_pi is not None else True)
        alpha_q = alpha * ce0_scale if apply_ce0 else alpha
        if apply_ce0:
            ce0_attenuated_q += 1
        if abs(alpha_q) <= 1e-15:
            continue

        if use_within:
            m_sub = ridx[is_m_arr[ridx]]
            h_sub = ridx[~is_m_arr[ridx]]
            changed_m = _arbitrate_subset(m_sub, alpha_q)
            changed_h = _arbitrate_subset(h_sub, alpha_q)
            changed = changed_m or changed_h
        else:
            changed = _arbitrate_subset(ridx, alpha_q)
            if allow_cross and changed:
                cross_channel_q += 1

        if not changed:
            continue
        new_top = int(ridx[int(np.argmax(lp[ridx]))])
        if new_top != old_top:
            rank1_flips += 1
            if bool(is_m_arr[new_top]) != old_top_is_m:
                cross_channel_flips += 1
        applied_q += 1

    # Sanity: keep all finite
    lp = np.nan_to_num(lp, nan=-1e6, posinf=0.0, neginf=-1e6)
    return lp, {
        "enabled": True,
        "alpha": alpha,
        "mode": cfg.mode,
        "score_col": cfg.score_col,
        "top_k": int(cfg.top_k),
        "protect_c1": bool(cfg.protect_c1),
        "c1_min_prob": float(cfg.c1_min_prob),
        "within_channel": bool(cfg.within_channel),
        "cross_channel_min_pi": cfg.cross_channel_min_pi,
        "cross_channel_min_gate": float(cfg.cross_channel_min_gate),
        "ce0_scale": ce0_scale,
        "applied_queries": applied_q,
        "skipped_c1_queries": skipped_c1,
        "cross_channel_queries": cross_channel_q,
        "ce0_attenuated_queries": ce0_attenuated_q,
        "rank1_flips": rank1_flips,
        "cross_channel_flips": cross_channel_flips,
        "total_queries": int(len(np.unique(qids_all))),
    }


def is_common_key_bundle_path(path: Path) -> bool:
    """Detect whether a serialized bundle JSON is a `v12-CommonKey` (`CommonKeyBundle`) vs `v11-Unify` (`UnifiedBundle`)."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        return False
    fmt = str(raw.get("format", ""))
    ver = str(raw.get("version", ""))
    return (
        fmt == "v12_common_key_v1"
        or "common_key_posterior" in raw
        or ver.startswith(("v12_common_key", "v12-commonkey", "v12-grand"))
    )


@dataclass(frozen=True)
class CommonKeyBundle:
    """Serialized v12-CommonKey / v12-Grand serving bundle."""

    version: str
    pure_physics: PurePhysicsModel
    arm1_within_formula: Arm1WithinFormulaModel
    novelty_model: ConformalNoveltyModel
    common_key_posterior: CommonKeyPosteriorModel
    slot_fill_weights_rel: str
    isodiff_arbitration: IsoDiffArbitrationConfig | None = None
    require_fwd5_latent_ce: bool = False
    c3_gate_db_model: C3GateDBModel | None = None

    def to_dict(self) -> dict:
        out = {
            "format": "v12_common_key_v1",
            "version": self.version,
            "pure_physics": self.pure_physics.to_dict(),
            "arm1_within_formula": self.arm1_within_formula.to_dict(),
            "novelty_model": self.novelty_model.to_dict(),
            "common_key_posterior": self.common_key_posterior.to_dict(),
            "slot_fill_weights": self.slot_fill_weights_rel,
        }
        if self.isodiff_arbitration is not None:
            out["isodiff_arbitration"] = self.isodiff_arbitration.to_dict()
        if self.require_fwd5_latent_ce:
            out["require_fwd5_latent_ce"] = True
        if self.c3_gate_db_model is not None:
            out["c3_gate_db_model"] = self.c3_gate_db_model.to_dict()
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> CommonKeyBundle:
        raw = json.loads(Path(path).read_text())
        iso_raw = raw.get("isodiff_arbitration")
        iso_cfg = IsoDiffArbitrationConfig.from_dict(iso_raw) if isinstance(iso_raw, dict) else None
        gate_raw = raw.get("c3_gate_db_model")
        gate_mdl = C3GateDBModel.from_dict(gate_raw) if isinstance(gate_raw, dict) else None
        return cls(
            version=str(raw["version"]),
            pure_physics=PurePhysicsModel.from_dict(raw["pure_physics"]),
            arm1_within_formula=Arm1WithinFormulaModel.from_dict(raw["arm1_within_formula"]),
            novelty_model=ConformalNoveltyModel.from_dict(raw["novelty_model"]),
            common_key_posterior=CommonKeyPosteriorModel.from_dict(raw["common_key_posterior"]),
            slot_fill_weights_rel=str(raw["slot_fill_weights"]),
            isodiff_arbitration=iso_cfg,
            require_fwd5_latent_ce=bool(raw.get("require_fwd5_latent_ce", False)),
            c3_gate_db_model=gate_mdl,
        )


def _empty_slate_query_absence(
    bundle: CommonKeyBundle,
    query_meta: pl.DataFrame | None,
) -> pl.DataFrame:
    """Emit calibrated absence & `p_outside_slate=1.0` for queries present only in `query_meta`."""
    if query_meta is None or query_meta.is_empty() or "qid" not in query_meta.columns:
        return pl.DataFrame({
            "qid": pl.Series([], dtype=pl.Int64),
            "p_absent": pl.Series([], dtype=pl.Float64),
            "p_outside_slate": pl.Series([], dtype=pl.Float64),
            "pi_slate": pl.Series([], dtype=pl.Float64),
        })
    empty_slots = pl.DataFrame({
        "qid": pl.Series([], dtype=pl.Int64),
        "formula": pl.Series([], dtype=pl.String),
        "is_member": pl.Series([], dtype=pl.Boolean),
    })
    q_df = extract_query_novelty_inputs(
        empty_slots,
        p_phys_joint=np.zeros(0, dtype=np.float64),
        u_member=np.zeros(0, dtype=np.float64),
        query_meta=query_meta,
    ).with_columns(
        pl.lit(0.0, dtype=pl.Float64).alias("n_hyps"),
        pl.lit(0.5, dtype=pl.Float64).alias("g_c2"),
        pl.lit(0.0, dtype=pl.Float64).alias("mem_ent"),
        pl.lit(0.0, dtype=pl.Float64).alias("iso_hyp_vs_mem_delta"),
        pl.lit(0.0, dtype=pl.Float64).alias("s2_m1_margin_z"),
        pl.lit(-1.5, dtype=pl.Float64).alias("h1_mbase_lvl"),
        pl.lit(-1.0, dtype=pl.Float64).alias("h1_vs_m1_pq"),
        pl.lit(-1.0, dtype=pl.Float64).alias("h1_vs_m1_tc"),
        pl.lit(-2.0, dtype=pl.Float64).alias("h1_vs_mmax_s2"),
        pl.lit(-1.0, dtype=pl.Float64).alias("h1_vs_mmax_s2_gated"),
    )
    return bundle.common_key_posterior.predict_query_absence(q_df, bundle.novelty_model)


def score_common_key_bundle(
    slots: pl.DataFrame,
    bundle: CommonKeyBundle,
    slotfill_weights: slotfill.Weights,
    *,
    scored_slate: pl.DataFrame | None = None,
    query_meta: pl.DataFrame | None = None,
    key_map: dict[str, str] | None = None,
    k: int = 25,
    workers: int = 1,
    strict_required_engines: bool = False,
) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame, dict, dict[str, str]]:
    """Production entrypoint: harmonize live `phys_*` columns (and optional `scored_slate` join),
    deduplicate to ONE row per unique metric_key, score, and emit top-k."""
    assert_no_forbidden_features(slots.columns, context="v12-commonkey-score")
    work_in = slots
    km_in = key_map
    n_rescued = 0
    n_written_added = 0
    if scored_slate is not None:
        assert_no_forbidden_features(scored_slate.columns, context="v12-commonkey-slate")
        if work_in.is_empty() and scored_slate.is_empty():
            km_clean = {
                str(s): str(v)
                for s, v in (key_map or {}).items()
                if isinstance(v, str) and v and not v.startswith("~")
            }
            empty_top = pl.DataFrame(
                {"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))}
            )
            q_empty = _empty_slate_query_absence(bundle, query_meta)
            return (
                empty_top,
                np.zeros(0, dtype=np.float64),
                q_empty,
                {"dup_metric_key_qids": 0, "nan_count": 0, "rescued_rows_included": 0, "written_rows_included": 0},
                km_clean,
            )
        work_in, km_in, _, n_rescued, n_written_added = prepare_slot_fill_with_scored_slate(
            work_in,
            scored_slate,
            pure_physics=bundle.pure_physics,
            key_map=key_map,
            workers=workers,
            strict_required_engines=strict_required_engines,
            context="v12-commonkey-serve",
        )
    else:
        work_in = _prepare_common_key_slots(work_in)
        if strict_required_engines and not work_in.is_empty():
            validate_required_physics_engines(
                work_in, bundle.pure_physics, available_cols=slots.columns, context="v12-commonkey-serve"
            )

    common_df, km = dedupe_to_common_keys(work_in, key_map=km_in, workers=workers)
    if common_df.is_empty():
        empty_top = pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))})
        q_empty = _empty_slate_query_absence(bundle, query_meta)
        return empty_top, np.zeros(0, dtype=np.float64), q_empty, {"dup_metric_key_qids": 0, "nan_count": 0}, km

    if bundle.require_fwd5_latent_ce:
        if "fwd5_lce_bilat" not in common_df.columns:
            raise RuntimeError(
                f"v12-CommonKey bundle {bundle.version!r} has require_fwd5_latent_ce=True but "
                "'fwd5_lce_bilat' is missing from scored slate (refusing silent fallback to stock Forward-v5)"
            )
        n_fin_lce = int(common_df["fwd5_lce_bilat"].cast(pl.Float64).is_finite().sum())
        if n_fin_lce == 0:
            raise RuntimeError(
                f"v12-CommonKey bundle {bundle.version!r} has require_fwd5_latent_ce=True but "
                "'fwd5_lce_bilat' has 0 finite rows (refusing silent fallback to stock Forward-v5)"
            )

    scores, q_pred, a1_diag = bundle.common_key_posterior.score(
        common_df, bundle.arm1_within_formula, slotfill_weights, bundle.novelty_model, query_meta=query_meta
    )
    iso_diag: dict[str, object] | None = None
    if bundle.isodiff_arbitration is not None and bundle.isodiff_arbitration.enabled:
        scores, iso_diag = apply_isodiff_v2_arbitration(
            common_df, scores, bundle.isodiff_arbitration, q_pred=q_pred
        )
    if not np.isfinite(scores).all():
        n_bad = int((~np.isfinite(scores)).sum())
        raise RuntimeError(f"v12-CommonKey emitted {n_bad} non-finite scores")

    top25, km = issue_top25_from_scores(common_df, scores, key_map=km, k=k, workers=workers)

    dup_qids = 0
    for _, sm_list in top25.select("qid", "smiles").iter_rows():
        mkeys = [km.get(s, "") for s in sm_list if s]
        if len(set(mkeys)) != len(mkeys):
            dup_qids += 1
    if dup_qids > 0:
        raise RuntimeError(f"v12-CommonKey emitted duplicate metric_keys on {dup_qids} queries")

    p_abs = q_pred["p_absent"].to_numpy()
    p_out = q_pred["p_outside_slate"].to_numpy()
    pi_sl = q_pred["pi_slate"].to_numpy()
    diag = {
        **a1_diag,
        "bundle_format": "v12_common_key_v1",
        "bundle_version": bundle.version,
        "common_key_rows": int(common_df.height),
        "rescued_rows_included": int(n_rescued),
        "written_rows_included": int(n_written_added),
        "p_absent_p50": round(float(np.quantile(p_abs, 0.50)), 4),
        "p_absent_gt50": round(float((p_abs > 0.50).mean()), 4),
        "p_outside_slate_p50": round(float(np.quantile(p_out, 0.50)), 4),
        "pi_slate_p10": round(float(np.quantile(pi_sl, 0.10)), 4),
        "pi_slate_p50": round(float(np.quantile(pi_sl, 0.50)), 4),
        "pi_slate_p90": round(float(np.quantile(pi_sl, 0.90)), 4),
        "pi_slate_gt50": round(float((pi_sl > 0.50).mean()), 4),
        "pi_p50": round(float(np.quantile(pi_sl, 0.50)), 4),
        "dup_metric_key_qids": 0,
        "nan_count": 0,
    }
    if iso_diag is not None:
        diag["isodiff_v2"] = iso_diag
    if "h1_is_pass2_written" in q_pred.columns:
        diag["pass2_h1_queries"] = int(q_pred["h1_is_pass2_written"].fill_null(False).sum())
    return top25, scores, q_pred, diag, km


def score_pass1_c3_gate_db_prob(
    full_slots: pl.DataFrame,
    pass1_scored: pl.DataFrame,
    bundle: CommonKeyBundle,
    slotfill_weights: slotfill.Weights,
    *,
    query_meta: pl.DataFrame | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> pl.DataFrame:
    """Compute strictly RAG-free Pass-1 DB-only C3-gate probabilities `(qid, p_absent_db, c1_m1_prob)`.

    Guarantees 0.0 ULP immunity to `specuni_rag`, `tc_v3_rag`, and `e2e_score` by forcing
    `rag_free_novelty=True` and evaluating strictly DB-member conformal novelty + member entropy +
    Stage-A `s2` margin + exact C1 PeakFormer protection.
    """
    if bundle.c3_gate_db_model is None:
        return pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "p_absent_db": pl.Float64,
                "db_gate_logit": pl.Float64,
                "c1_m1_prob": pl.Float64,
            }
        )
    work_in, km_in, _, _, _ = prepare_slot_fill_with_scored_slate(
        full_slots,
        pass1_scored,
        pure_physics=bundle.pure_physics,
        key_map=key_map,
        workers=workers,
        strict_required_engines=False,
        context="v13-pass1-c3-gate",
    )
    work_in = _prepare_common_key_slots(work_in)
    common_df, km_out = dedupe_to_common_keys(work_in, key_map=km_in, workers=workers)
    if key_map is not None and km_out is not key_map:
        key_map.update(km_out)
    if common_df.is_empty():
        return pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "p_absent_db": pl.Float64,
                "db_gate_logit": pl.Float64,
                "c1_m1_prob": pl.Float64,
            }
        )
    ck = bundle.common_key_posterior
    q_df, _, _ = _compute_route_tables(
        common_df,
        bundle.arm1_within_formula,
        slotfill_weights,
        query_meta=query_meta,
        w_fh_member=ck.w_fh_member,
        w_phys_gap=ck.w_phys_gap,
        w_phys_q_gap=ck.w_phys_q_gap,
        w_fh_gap=ck.w_fh_gap,
        top_k_sd=ck.top_k_sd,
        rag_free_novelty=True,
        c1_margin_gate=ck.c1_margin_gate,
        c1_min_prob=ck.c1_min_prob,
        c1_margin_min_prob=ck.c1_margin_min_prob,
        c1_margin_min_gap=ck.c1_margin_min_gap,
        c1_margin_min_peaks=ck.c1_margin_min_peaks,
        pass2_cal=None,
        novelty_only=True,
    )
    q_nov = bundle.novelty_model.featurize(q_df)
    return bundle.c3_gate_db_model.predict(q_nov)


def fit_pass2_written_calibration(
    common_slots: pl.DataFrame,
    truth_mask: np.ndarray,
    owners: pl.DataFrame,
    arm1_wf: Arm1WithinFormulaModel,
    sf_weights: slotfill.Weights,
    novelty_model: ConformalNoveltyModel,
    *,
    query_meta: pl.DataFrame | None = None,
    protocol_meta: pl.DataFrame | None = None,
    board_cfg: BoardGateConfig = DEFAULT_BOARD_CFG,
    abs_feature_names: Sequence[str] = PASS2_ABSENCE_FEATURES,
    p_in_m: float = 0.96,
    c3_slate_prior: float = 0.184,
    gamma_h_floor: float = 0.60,
    w_fh_hyp: float = 0.25,
    edit_align_slope: float = 3.0,
    edit_align_offset: float = 4.0,
    w_fh_member: float = 0.15,
    w_phys_gap: float = 0.25,
    w_phys_q_gap: float = 0.36,
    w_fh_gap: float = 0.281,
    l2_abs: float = 0.005,
    c1_margin_gate: bool = False,
    c1_min_prob: float = 0.80,
    c1_margin_min_prob: float = 0.50,
    c1_margin_min_gap: float = 0.15,
    c1_margin_min_peaks: int = 3,
    only_hit_c3: bool = True,
) -> Pass2WrittenCalibration:
    """Fit `Pass2WrittenCalibration` strictly on W1 training folds by simulating `f0/s2`-absent scored hypotheses."""
    # Keep all DB members + only Stage-B-scored hypotheses (exact live Pass-2 regime) with Stage-A f0/a/q/s/s2 masked.
    has_phys = (
        pl.col("specuni_norag").cast(pl.Float64).is_finite()
        if "specuni_norag" in common_slots.columns
        else pl.lit(True)
    )
    keep_mask = (
        common_slots.select((pl.col("is_member").fill_null(False) | has_phys).alias("__keep"))["__keep"]
        .to_numpy()
        .astype(bool)
    )
    sim_df = common_slots.filter(pl.Series(keep_mask))
    sim_truth = np.asarray(truth_mask, dtype=bool)[keep_mask]

    is_h_expr = ~pl.col("is_member").fill_null(False)
    mask_exprs: list[pl.Expr] = [
        pl.when(is_h_expr).then(pl.lit(True)).otherwise(pl.col("is_written")).alias("is_written"),
        pl.when(is_h_expr).then(pl.lit(False)).otherwise(pl.col("is_edit")).alias("is_edit"),
        pl.when(is_h_expr).then(pl.lit(True)).otherwise(pl.col("written")).alias("written"),
        pl.when(is_h_expr).then(pl.lit(True)).otherwise(pl.lit(False)).alias("pass2_written"),
    ]
    for col in ("f0", "a", "q", "prior", "pmi", "s", "s2", "sampled"):
        if col in sim_df.columns:
            mask_exprs.append(pl.when(is_h_expr).then(pl.lit(None, dtype=pl.Float64)).otherwise(pl.col(col)).alias(col))
    sim_df = sim_df.with_columns(mask_exprs)

    seed_cal = Pass2WrittenCalibration(
        enabled=True,
        abs_feature_names=tuple(abs_feature_names),
        w_fh_hyp=float(w_fh_hyp),
        edit_align_slope=float(edit_align_slope),
        edit_align_offset=float(edit_align_offset),
    )
    q_p2, r_p2, _ = _compute_route_tables(
        sim_df,
        arm1_wf,
        sf_weights,
        query_meta=query_meta,
        w_fh_member=w_fh_member,
        w_phys_gap=w_phys_gap,
        w_phys_q_gap=w_phys_q_gap,
        w_fh_gap=w_fh_gap,
        rag_free_novelty=True,
        c1_margin_gate=c1_margin_gate,
        c1_min_prob=c1_min_prob,
        c1_margin_min_prob=c1_margin_min_prob,
        c1_margin_min_gap=c1_margin_min_gap,
        c1_margin_min_peaks=c1_margin_min_peaks,
        pass2_cal=seed_cal,
    )

    if only_hit_c3:
        hit_q = set(
            sim_df.select("qid")
            .with_columns(pl.Series("__h", r_p2["is_h"]), pl.Series("__t", sim_truth))
            .filter(pl.col("__h") & pl.col("__t"))["qid"]
            .unique()
            .to_list()
        )
        fit_owners = owners.filter((pl.col("cls") != "C3") | pl.col("qid").is_in(list(hit_q)))
        if int((fit_owners["cls"] == "C3").sum()) < 5:
            fit_owners = owners
    else:
        fit_owners = owners

    ck_p2 = CommonKeyPosteriorModel.fit_from_tables(
        q_p2,
        r_p2,
        sim_truth,
        fit_owners,
        novelty_model,
        protocol_meta=protocol_meta,
        board_cfg=board_cfg,
        abs_feature_names=abs_feature_names,
        p_in_m=p_in_m,
        c3_slate_prior=c3_slate_prior,
        gamma_h_floor=gamma_h_floor,
        l2_abs=l2_abs,
        w_fh_member=w_fh_member,
        w_phys_gap=w_phys_gap,
        w_phys_q_gap=w_phys_q_gap,
        w_fh_gap=w_fh_gap,
        rag_free_novelty=True,
    )
    return Pass2WrittenCalibration(
        enabled=True,
        abs_feature_names=ck_p2.abs_feature_names,
        abs_bias=float(ck_p2.abs_bias),
        abs_weights=ck_p2.abs_weights,
        tau_h=float(ck_p2.tau_h),
        gamma_h=float(ck_p2.gamma_h),
        p_in_h=float(ck_p2.p_in_h),
        w_fh_hyp=float(w_fh_hyp),
        edit_align_slope=float(edit_align_slope),
        edit_align_offset=float(edit_align_offset),
    )


def score_common_key_on_slot_fill(
    full_slots: pl.DataFrame,
    scored_slate: pl.DataFrame,
    bundle: CommonKeyBundle,
    slotfill_weights: slotfill.Weights,
    *,
    query_meta: pl.DataFrame | None = None,
    key_map: dict[str, str] | None = None,
    k: int = 25,
    workers: int = 4,
    strict_required_engines: bool = True,
) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame, dict, dict[str, str]]:
    """Production serving entrypoint for `v12-CommonKey`: merges live `scored_slate` onto full `slot_fill`."""
    return score_common_key_bundle(
        full_slots,
        bundle,
        slotfill_weights,
        scored_slate=scored_slate,
        query_meta=query_meta,
        key_map=key_map,
        k=k,
        workers=workers,
        strict_required_engines=strict_required_engines,
    )
