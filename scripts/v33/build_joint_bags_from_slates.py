#!/usr/bin/env python3
"""Fast CPU Slate-to-``JointBagSpec`` Converter & Compact ``PackedSpectra`` Builder for ``JointForwardPairformerV33``.

Converts ANY slate parquet or sharded directory (`eval_1012_v13cond`, `eval_1012`, `extra_2148`/`extra_2190`,
`pretrain_slates_20261211`, `pretrain_slates_80k_20261211`) into:
  1. Sharded ``JointBagSpec`` ``.pt`` files (`bags_shard_XXXX.pt`, or `train/bags_shard_XXXX.pt` +
     `val/bags_shard_XXXX.pt` when `--val-skeleton-fold` is enabled), carrying parallel ``bag_meta``
     for exact panel evaluation while remaining 100% compatible with ``scripts/v33/train_joint_v33.py``.
  2. Matching compact ``PackedSpectra`` store (`<out-dir>/spectra/` mmap dir or `spectra.npz`) with
     ZERO RDKit on the training/eval hot path (structures pre-resolved into shared ``mol_cache()``).
  3. ``train_truth_ik14.txt`` (unique train-split truth ``ik14`` keys for rival-bias audits) and
     ``meta.json`` (counts, leak-guard stats, skeleton-disjoint 0-overlap verification, timing, RSS).

Key Guarantees:
  - **C3 ``curated_missing`` leak guard**: strips any DB (`is_c3 == 0`) row matching truth's
    `ik14` / `metric_key` / `truth_aliases` on C3-regime bags BEFORE emitting `JointBagSpec`.
  - **Rule-5 hard lock**: `ctx_feat[:, 1]` (`np_likeness`) is strictly `0.0` on ALL `is_c3 == 1` rows.
  - **100% Label-blind candidate selection & shuffling**: `--top-k` ranks strictly by label-blind
    Pass-1/`s_ret` score (stratified across DB vs generated routes and top Pass-1 formula, NEVER
    reading `is_true` or truth formula). When `drop_missed_truth=True` (default for `top_k > 0`),
    bags whose truth fell outside the label-blind cut are DROPPED rather than force-included; every
    emitted bag is then deterministically shuffled by `sha256(query_id)` (updating `target`).
  - **Pure spectral-similarity template retrieval**: optional `--templates-store` + `--reflib-v2-dir`
    calls `retrieve_top_templates_pure_sim` with `eval_exclusions` on eval and same-`ik14`/own-scan
    exclusion on pretrain (zero hardcoded `|dM|` or `c1_share` quota).
  - **Owner- & skeleton-disjoint val split**: `--val-skeleton-fold <0..3>` routes via canonical
    `casmi.oof_folds` (`skeleton_disjoint_v1`) and asserts strictly `0` overlap on `owner_id`,
    `truth_ik14`, and `skeleton_id`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi import compile_cache  # noqa: E402
from casmi.chem import adduct_carrier, parse_adduct  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.forward.peak_comparative import compute_spec2fp_bit_agreement  # noqa: E402
from casmi.forward.serve_scorer import (  # noqa: E402
    ServeScanRecord,
    _map_domain_name,
    normalize_adduct_alias,
)
from casmi.molstore import mol_cache  # noqa: E402
from casmi.oof_folds import (  # noqa: E402
    OOF_SPLIT_MODE,
    norm_ik14_bytes,
    oof_folds_for_skel_and_ik14,
    resolve_ik14_to_skel,
)
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import MAX_CE_VALUES, AdductVocab, SpectrumStore  # noqa: E402
from casmi.structure import featurise  # noqa: E402
from casmi.v33.bilateral_packer import (  # noqa: E402
    DEFAULT_N_TEMPLATES,
    DEFAULT_SKETCH_DIM,
    TemplateSpectrum,
)
from casmi.v33.forward_scoring import (  # noqa: E402
    ReflibV10SketchStore,
    retrieve_top_templates_pure_sim,
)

CTX_DIM_V33: int = 24

DATA = _DATA_ROOT / "data"
DEFAULT_QUERIES = DATA / "splits/queries.parquet"
DEFAULT_EXTRA_MANIFEST = DATA / "tmp/set_attn_v3_extra_20261210/extra_queries.parquet"
DEFAULT_SPECTRA_STORE = DATA / "corpus/spectra_store"
DEFAULT_ISOMERS_DIR = DATA / "e2s/isomers"

# Exact 22-adduct vocabulary shared by SpectrumStore and Forward-v10.
CANONICAL_ADDUCT_VOCAB: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)

CAND_PHYS_EXTRA_DIM: int = 12

C3_ROUTE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ADM", "in_analog_delta_m"),
    ("BRICS", "in_brics"),
    ("move_regio", "in_move_regio"),
    ("beam2step", "in_beam2step"),
    ("guided", "in_guided"),
    ("isorefine", "in_isorefine"),
)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp, _use_new_zipfile_serialization=False)
    os.replace(tmp, path)


def _col_f32(g: pl.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name not in g.columns:
        return np.full(g.height, float(default), dtype=np.float32)
    arr = g[name].cast(pl.Float64, strict=False).fill_null(float(default)).to_numpy().astype(np.float32)
    return np.nan_to_num(arr, nan=float(default), posinf=float(default), neginf=float(default))


def _bag_shuffle_seed(bag_id: str) -> int:
    """Stable deterministic 64-bit seed derived from `sha256(bag_id)`."""
    return int.from_bytes(hashlib.sha256(str(bag_id).encode("utf-8")).digest()[:8], "little")


def strip_c3_curated_missing_leaks(
    df: pl.DataFrame,
    q_info_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Strip any DB (`is_c3 == 0`) candidate whose `ik14` or `metric_key` matches truth on a C3 bag."""
    if df.height == 0 or "is_c3" not in df.columns:
        return df, {"n_c3_leaked_rows_stripped": 0, "n_c3_leaked_bags": 0}

    has_ik14 = "ik14" in df.columns
    has_is_c3_q = "is_c3_query" in df.columns
    has_is_true = "is_true" in df.columns
    qids = df["query_id"].to_list()
    mks = df["metric_key"].to_list()
    iks = df["ik14"].to_list() if has_ik14 else [None] * df.height
    is_c3_arr = df["is_c3"].cast(pl.Int64, strict=False).fill_null(0).to_numpy()
    is_c3_q_arr = df["is_c3_query"].cast(pl.Int64, strict=False).fill_null(0).to_numpy() if has_is_c3_q else None
    is_true_arr = df["is_true"].cast(pl.Int64, strict=False).fill_null(0).to_numpy() if has_is_true else None

    c3_truth_keys: dict[str, set[str]] = {}
    c3_qids: set[str] = set()
    for i, q_raw in enumerate(qids):
        q = str(q_raw)
        qi = q_info_by_id.get(q, {})
        reg = str(qi.get("regime", "") or "").strip().upper()
        is_c3_bag = (reg == "C3") or bool(qi.get("is_c3_query", False))
        if is_c3_q_arr is not None and int(is_c3_q_arr[i]) != 0:
            is_c3_bag = True
        if not is_c3_bag:
            continue
        c3_qids.add(q)
        ks = c3_truth_keys.setdefault(q, set())
        for tk_field in ("truth_key", "truth_ik14"):
            v = qi.get(tk_field)
            if v:
                s = str(v).strip().upper()
                ks.add(s)
                if len(s) >= 14:
                    ks.add(s[:14])
        for al in qi.get("truth_aliases") or ():
            if al:
                s = str(al).strip().upper()
                ks.add(s)
                if len(s) >= 14:
                    ks.add(s[:14])
        if is_true_arr is not None and int(is_true_arr[i]) == 1:
            if mks[i]:
                s = str(mks[i]).strip().upper()
                ks.add(s)
                if len(s) >= 14:
                    ks.add(s[:14])
            if iks[i]:
                ks.add(str(iks[i]).strip().upper()[:14])

    if not c3_qids:
        return df, {"n_c3_leaked_rows_stripped": 0, "n_c3_leaked_bags": 0}

    keep = np.ones(df.height, dtype=np.bool_)
    leaked_bags: set[str] = set()
    n_stripped = 0
    for i, q_raw in enumerate(qids):
        q = str(q_raw)
        if q not in c3_qids or int(is_c3_arr[i]) != 0:
            continue
        tset = c3_truth_keys.get(q)
        if not tset:
            continue
        mk_u = str(mks[i] or "").strip().upper()
        ik_u = str(iks[i] or "").strip().upper()[:14]
        if (mk_u and (mk_u in tset or mk_u[:14] in tset)) or (ik_u and ik_u in tset):
            keep[i] = False
            leaked_bags.add(q)
            n_stripped += 1

    if n_stripped == 0:
        return df, {"n_c3_leaked_rows_stripped": 0, "n_c3_leaked_bags": 0}
    return df.filter(pl.Series("_keep", keep)), {
        "n_c3_leaked_rows_stripped": int(n_stripped),
        "n_c3_leaked_bags": int(len(leaked_bags)),
    }


def merge_extra_gen_candidates(base_df: pl.DataFrame, extra_df: pl.DataFrame) -> pl.DataFrame:
    """Merge union-generator negatives into base slate BEFORE scoring/packing (dedup on `(query_id, metric_key)`)."""
    if extra_df.height == 0:
        return base_df
    q_set = set(base_df["query_id"].unique().to_list())
    sub = extra_df.filter(pl.col("query_id").is_in(list(q_set)))
    if sub.height == 0:
        return base_df
    if "is_c3" not in sub.columns:
        sub = sub.with_columns(pl.lit(1, dtype=pl.Int64).alias("is_c3"))
    else:
        sub = sub.with_columns(pl.col("is_c3").fill_null(1).cast(pl.Int64))
    base_cols = list(base_df.columns)
    extra_cols = list(sub.columns)
    all_cols = base_cols + [c for c in extra_cols if c not in base_cols]
    b_exprs = [pl.lit(None).cast(sub.schema[c]).alias(c) for c in all_cols if c not in base_df.columns]
    e_exprs = [pl.lit(None).cast(base_df.schema[c]).alias(c) for c in all_cols if c not in sub.columns]
    b_aligned = base_df.with_columns(b_exprs).select(all_cols) if b_exprs else base_df.select(all_cols)
    e_aligned = sub.with_columns(e_exprs).select(all_cols) if e_exprs else sub.select(all_cols)
    merged = pl.concat([b_aligned, e_aligned], how="diagonal_relaxed")
    return merged.unique(subset=["query_id", "metric_key"], keep="first", maintain_order=True)


def build_ctx_feat_24(g: pl.DataFrame) -> np.ndarray:
    """Build exact 24-dim `ctx_feat` aligned with `BilateralPairformerConfig` + strict Rule-5 lock."""
    C = g.height
    ctx = np.zeros((C, CTX_DIM_V33), dtype=np.float32)
    if C == 0:
        return ctx

    is_c3 = (_col_f32(g, "is_c3", 0.0) > 0.5).astype(np.float32)
    is_db = 1.0 - is_c3

    ctx[:, 0] = is_c3
    # Rule 5 hard lock: np_likeness MUST be identically 0.0 on all generated (is_c3 == 1) candidates!
    ctx[:, 1] = np.where(is_c3 > 0.5, 0.0, _col_f32(g, "np_likeness", 0.0))

    in_coco = _col_f32(g, "in_coconut", 0.0)
    in_lot = _col_f32(g, "in_lotus", 0.0)
    in_np_any = _col_f32(g, "in_coconut_or_lotus", 0.0) if "in_coconut_or_lotus" in g.columns else np.maximum(in_coco, in_lot)
    ctx[:, 2] = is_db * np.clip(in_coco, 0.0, 1.0)
    ctx[:, 3] = is_db * np.clip(in_lot, 0.0, 1.0)
    ctx[:, 4] = is_db * np.clip(in_np_any, 0.0, 1.0)
    ctx[:, 5] = is_db * np.log1p(np.maximum(_col_f32(g, "n_curated_dbs", 0.0), 0.0))

    in_pc = _col_f32(g, "in_pubchem", 1.0) if "in_pubchem" in g.columns else is_db
    ctx[:, 6] = is_db * np.clip(in_pc, 0.0, 1.0)
    ctx[:, 7] = is_db * (_col_f32(g, "log1p_pc_lit", 0.0) if "log1p_pc_lit" in g.columns else np.log1p(np.maximum(_col_f32(g, "pc_lit", 0.0), 0.0)))
    ctx[:, 8] = is_db * (_col_f32(g, "log1p_synonyms", 0.0) if "log1p_synonyms" in g.columns else np.log1p(np.maximum(_col_f32(g, "synonyms", 0.0), 0.0)))
    ctx[:, 9] = is_db * (_col_f32(g, "log1p_n_cids", 0.0) if "log1p_n_cids" in g.columns else np.log1p(np.maximum(_col_f32(g, "n_cids", 0.0), 0.0)))
    ctx[:, 10] = is_db * (_col_f32(g, "log1p_organism_count", 0.0) if "log1p_organism_count" in g.columns else np.log1p(np.maximum(_col_f32(g, "organism_count", 0.0), 0.0)))
    ctx[:, 11] = is_db * (_col_f32(g, "log1p_patents", 0.0) if "log1p_patents" in g.columns else np.log1p(np.maximum(_col_f32(g, "patents", 0.0), 0.0)))

    c1_sim = _col_f32(g, "c1_sim_max", 0.0) if "c1_sim_max" in g.columns else _col_f32(g, "s_c1", 0.0)
    c1_nm = _col_f32(g, "c1_n_matched", 0.0) if "c1_n_matched" in g.columns else _col_f32(g, "c1_n_matched_peaks", 0.0)
    ctx[:, 12] = np.clip(c1_sim, 0.0, 1.0)
    ctx[:, 13] = np.clip(_col_f32(g, "c1_frag_max", 0.0), 0.0, 1.0)
    ctx[:, 14] = np.log1p(np.maximum(c1_nm, 0.0)) / 4.0
    ctx[:, 15] = np.clip(_col_f32(g, "c1_log_lr", 0.0), -10.0, 20.0)
    ctx[:, 16] = np.log1p(np.maximum(_col_f32(g, "c1_lib_n", 0.0), 0.0)) / 4.0
    ctx[:, 17] = np.log1p(np.maximum(_col_f32(g, "c1_isomer_density", 0.0), 0.0)) / 4.0

    ctx[:, 18] = is_c3 * np.clip(_col_f32(g, "in_isorefine", 0.0), 0.0, 1.0)
    ctx[:, 19] = is_c3 * np.clip(_col_f32(g, "in_analog_delta_m", 0.0), 0.0, 1.0)
    ctx[:, 20] = is_c3 * np.clip(_col_f32(g, "in_brics", 0.0), 0.0, 1.0)
    other_c3 = np.maximum(_col_f32(g, "in_move_regio", 0.0), 0.0) + np.maximum(_col_f32(g, "in_beam2step", 0.0), 0.0) + np.maximum(_col_f32(g, "in_guided", 0.0), 0.0)
    ctx[:, 21] = is_c3 * np.log1p(other_c3)
    ctx[:, 22] = is_c3 * np.clip(_col_f32(g, "c3_seed_sim", 0.0), 0.0, 1.0)

    is_alt = _col_f32(g, "is_alt_precursor_hyp", 0.0)
    if "hyp_log_prior" in g.columns:
        hp = np.clip(_col_f32(g, "hyp_log_prior", 0.0), -10.0, 0.0)
        ctx[:, 23] = np.where(np.abs(hp) > 1e-6, hp, -is_alt)
    else:
        ctx[:, 23] = -np.clip(is_alt, 0.0, 1.0)

    ctx[is_c3 > 0.5, 1] = 0.0
    return np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 1. Vectorized Top-K Candidate Selection (Preserves Truth + SF + C3, Label-Blind Order)
# ---------------------------------------------------------------------------


def _binary_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware binary AUROC via rank averaging (returns 0.5 if single-class)."""
    yb = np.asarray(y, dtype=np.bool_).reshape(-1)
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(yb.sum())
    n_neg = int(yb.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    yb_s = yb[order]
    n = sc_s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sc_s[j] == sc_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos = float(ranks[yb_s].sum())
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def select_topk_candidates(
    df: pl.DataFrame,
    top_k: int,
    *,
    gen_reserve_frac: float = 0.25,
    sf_reserve_frac: float = 0.50,
) -> pl.DataFrame:
    """100% LABEL-BLIND deduplication and top-K candidate selection (NEVER reads `is_true` or truth formula!).

    When `top_k <= 0`, keeps ALL unique `(query_id, metric_key)` candidates (for eval panels).
    When `top_k > 0`, ranks strictly by label-blind Pass-1 score (`pass1_score` / `ll_fwd` / `s_ret`,
    breaking ties by deterministic hash of `(query_id, metric_key)`):
      - Reserves up to `gen_reserve_frac * top_k` top-scoring generated (`is_c3 == 1`) candidates.
      - Reserves up to `sf_reserve_frac * top_k` top-scoring DB (`is_c3 == 0`) candidates sharing the
        label-blind top-1 Pass-1 formula in the bag (NEVER keyed on truth's formula!).
      - Fills all remaining slots up to `top_k` by descending label-blind score across all candidates.
    NEVER force-includes a truth candidate that falls outside the label-blind cut!
    """
    dedup = df.unique(subset=["query_id", "metric_key"], keep="first")
    k = int(top_k)
    if k <= 0 or dedup.height == 0:
        return dedup

    score_col = next((c for c in ("pass1_score", "ll_fwd", "s_ret") if c in dedup.columns), None)
    has_formula = "formula" in dedup.columns
    has_is_c3 = "is_c3" in dedup.columns

    work = dedup.with_columns(
        (
            pl.col(score_col).cast(pl.Float64, strict=False).fill_nan(-1e9).fill_null(-1e9)
            if score_col is not None
            else pl.lit(0.0, dtype=pl.Float64)
        ).alias("_score"),
        (
            (pl.col("is_c3").cast(pl.Int64, strict=False).fill_null(0) != 0)
            if has_is_c3
            else pl.lit(False)
        ).alias("_is_c3"),
        (
            pl.col("formula").cast(pl.String).fill_null("")
            if has_formula
            else pl.lit("")
        ).alias("_form"),
        pl.struct(["query_id", "metric_key"]).hash(seed=20261211).alias("_tie_h"),
    )

    # Sort descending strictly by label-blind score + deterministic hash tie-breaker.
    work = work.sort(["query_id", "_score", "_tie_h", "metric_key"], descending=[False, True, False, False])

    # Label-blind top-1 Pass-1 formula per query (first non-empty formula by descending _score).
    top1_form_expr = (
        pl.when(pl.col("_form") != "")
        .then(pl.col("_form"))
        .otherwise(None)
        .drop_nulls()
        .first()
        .fill_null("")
    )
    work = work.with_columns(top1_form_expr.over("query_id").alias("_top1_form"))
    work = work.with_columns(
        ((~pl.col("_is_c3")) & (pl.col("_form") != "") & (pl.col("_form") == pl.col("_top1_form"))).alias("_is_top1_sf")
    )

    k_gen_quota = max(1, int(round(k * float(gen_reserve_frac)))) if k >= 4 else 0
    k_sf_quota = max(1, int(round(k * float(sf_reserve_frac)))) if k >= 2 else k

    # Label-blind pool ranks (0 = generated, 1 = DB top-1 Pass-1 formula, 2 = other DB).
    work = work.with_columns(
        pl.when(pl.col("_is_c3"))
        .then(pl.lit(0, dtype=pl.Int8))
        .when(pl.col("_is_top1_sf"))
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(2, dtype=pl.Int8))
        .alias("_pool")
    )
    work = work.with_columns(
        pl.int_range(0, pl.len()).over(["query_id", "_pool"]).alias("_pool_rank")
    )
    # Tier 0: within label-blind stratified quotas; Tier 1: all remaining candidates ranked purely by _score desc!
    work = work.with_columns(
        pl.when(
            ((pl.col("_pool") == 0) & (pl.col("_pool_rank") < k_gen_quota))
            | ((pl.col("_pool") == 1) & (pl.col("_pool_rank") < k_sf_quota))
        )
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.lit(1, dtype=pl.Int8))
        .alias("_tier")
    )

    drop_tmp = ["_score", "_is_c3", "_form", "_tie_h", "_top1_form", "_is_top1_sf", "_pool", "_pool_rank", "_tier"]
    return (
        work.sort(["query_id", "_tier", "_score", "_tie_h", "metric_key"], descending=[False, False, True, False, False])
        .group_by("query_id", maintain_order=True)
        .head(k)
        .drop(drop_tmp)
    )


# ---------------------------------------------------------------------------
# 2. Exact `cand_phys_extra (C, 12)` Builder (Pairs with 4 Live Forward Scalars -> 16-dim)
# ---------------------------------------------------------------------------


def build_cand_phys_extra_12(
    g: pl.DataFrame,
    *,
    s2fp_prob: np.ndarray | None = None,
    cand_fp_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact 12-dim static physics features that concatenate after the 4 live Forward scalars.

    Layout (`cand_phys_dim = 4 + 12 = 16`):
      - `0`: `clip(log_p_ppm, -20, 5)`
      - `1`: `clip(log_p_iso, -20, 5)`
      - `2..7`: 6-dim `compute_spec2fp_bit_agreement(s2fp_prob, cand_bits)` (zeros if caches omitted)
      - `8`: `s_ret`
      - `9`: `c1_log_lr`
      - `10`: `clip(c1_sim_max or s_c1, 0, 1)`
      - `11`: `clip(c1_frag_max, 0, 1)`
    """
    C = g.height
    out = np.zeros((C, CAND_PHYS_EXTRA_DIM), dtype=np.float32)
    if C == 0:
        return out
    out[:, 0] = np.clip(_col_f32(g, "log_p_ppm", 0.0), -20.0, 5.0)
    out[:, 1] = np.clip(_col_f32(g, "log_p_iso", 0.0), -20.0, 5.0)
    if s2fp_prob is not None and cand_fp_u8 is not None and cand_fp_u8.shape == (C, 256):
        cand_bits = np.unpackbits(cand_fp_u8, axis=-1, bitorder="big").astype(np.float32)
        out[:, 2:8] = compute_spec2fp_bit_agreement(s2fp_prob, cand_bits)
    out[:, 8] = _col_f32(g, "s_ret", 0.0)
    out[:, 9] = _col_f32(g, "c1_log_lr", 0.0)
    c1_sim = _col_f32(g, "c1_sim_max", 0.0) if "c1_sim_max" in g.columns else _col_f32(g, "s_c1", 0.0)
    out[:, 10] = np.clip(c1_sim, 0.0, 1.0)
    out[:, 11] = np.clip(_col_f32(g, "c1_frag_max", 0.0), 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 3. Compact Streaming `PackedSpectra` Accumulator (Exact Serve Parity)
# ---------------------------------------------------------------------------


class CompactSpectraAccumulator:
    """Streaming builder for compact ``PackedSpectra`` matching ``serve_scorer._pack_scan_records``."""

    def __init__(
        self,
        adduct_vocab: Sequence[str] = CANONICAL_ADDUCT_VOCAB,
        *,
        max_peaks: int = 128,
        power: float = 0.5,
    ) -> None:
        self.adduct_vocab = tuple(str(a) for a in adduct_vocab)
        self.ad = AdductVocab(list(self.adduct_vocab))
        self.max_peaks = int(max_peaks)
        self.power = float(power)

        self._carrier_h_tbl = np.zeros(len(self.ad.names), dtype=np.int64)
        self._carrier_key_to_aid: dict[tuple[int, tuple[tuple[str, int], ...]], int] = {}
        for i, nm in enumerate(self.ad.names):
            _, carrier = adduct_carrier(nm)
            self._carrier_h_tbl[i] = int(carrier.get("H", 0)) if carrier else 0
            ckey = (
                int(self.ad.charge[i]),
                tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)),
            )
            self._carrier_key_to_aid.setdefault(ckey, i)
        self._pos_fallback = self.ad.index.get("[M+H]+", 0)
        self._neg_fallback = self.ad.index.get("[M-H]-", self._pos_fallback)

        self._key_to_sid: dict[Any, int] = {}
        self._mzs: list[np.ndarray] = []
        self._ws: list[np.ndarray] = []
        self._lens: list[int] = []
        self._adduct_id: list[int] = []
        self._lib_id: list[int] = []
        self._domain_id: list[int] = []
        self._ce: list[np.ndarray] = []
        self._pmz: list[float] = []
        self._charge: list[int] = []
        self._carrier_mass: list[float] = []
        self._carrier_h: list[int] = []

    def _resolve_adduct_id(self, raw_adduct: str) -> int:
        norm_ad = normalize_adduct_alias(raw_adduct)
        aid = self.ad.index.get(norm_ad)
        if aid is not None:
            return int(aid)
        try:
            parsed = parse_adduct(norm_ad)
            if parsed is not None:
                _, carrier = adduct_carrier(norm_ad)
                ckey = (
                    int(parsed.charge),
                    tuple(sorted((k, int(v)) for k, v in (carrier or {}).items() if int(v) != 0)),
                )
                aid = self._carrier_key_to_aid.get(ckey)
                if aid is not None:
                    return int(aid)
        except Exception:
            pass
        is_neg = norm_ad.endswith("-") or str(raw_adduct or "").strip().endswith("-")
        return int(self._neg_fallback if is_neg else self._pos_fallback)

    def add_scan(
        self,
        rec: ServeScanRecord,
        *,
        dedup_key: Any = None,
        lib_id: int = 0,
    ) -> int | None:
        """Add one scan to the accumulator and return its compact `scan_id`, or `None` if invalid."""
        if dedup_key is not None and dedup_key in self._key_to_sid:
            return self._key_to_sid[dedup_key]

        mz_raw = np.asarray(rec.mz, dtype=np.float64)
        it_raw = np.asarray(rec.intensity, dtype=np.float32)
        if mz_raw.size == 0 or mz_raw.shape != it_raw.shape:
            return None
        if rec.precursor_mz is None or not math.isfinite(float(rec.precursor_mz)) or float(rec.precursor_mz) <= 0.0:
            return None
        pmz_val = float(rec.precursor_mz)
        ok_p = np.isfinite(mz_raw) & np.isfinite(it_raw) & (it_raw > 0.0) & (mz_raw > 0.0) & (mz_raw <= pmz_val + 2.0)
        if not np.any(ok_p):
            return None
        mz_p = mz_raw[ok_p]
        it_p = it_raw[ok_p]
        if mz_p.size > self.max_peaks:
            top = np.argpartition(-it_p, self.max_peaks)[: self.max_peaks]
            mz_p = mz_p[top]
            it_p = it_p[top]
        if mz_p.size > 1 and np.any(np.diff(mz_p) < 0.0):
            ord_p = np.argsort(mz_p, kind="mergesort")
            mz_p = mz_p[ord_p]
            it_p = it_p[ord_p]
        w64 = it_p.astype(np.float64) ** self.power
        w_sum = float(w64.sum())
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            return None
        w32 = (w64 / w_sum).astype(np.float32)

        aid = self._resolve_adduct_id(str(rec.adduct))
        ce_row = np.full((MAX_CE_VALUES,), np.nan, dtype=np.float32)
        ce_arr = np.asarray(rec.ce, dtype=np.float32).reshape(-1)
        if ce_arr.size > 0:
            fin = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0)]
            if fin.size > 0:
                k_ce = min(MAX_CE_VALUES, int(fin.size))
                ce_row[:k_ce] = fin[:k_ce]

        sid = len(self._lens)
        self._mzs.append(mz_p)
        self._ws.append(w32)
        self._lens.append(int(mz_p.size))
        self._adduct_id.append(aid)
        self._lib_id.append(int(lib_id))
        self._domain_id.append(_map_domain_name(rec.domain))
        self._ce.append(ce_row)
        self._pmz.append(pmz_val)
        self._charge.append(int(self.ad.charge[aid]))
        self._carrier_mass.append(float(self.ad.carrier_mass[aid]))
        self._carrier_h.append(int(self._carrier_h_tbl[aid]))
        if dedup_key is not None:
            self._key_to_sid[dedup_key] = sid
        return sid

    def __len__(self) -> int:
        return len(self._lens)

    def build(self) -> PackedSpectra:
        n = len(self._lens)
        if n == 0:
            return PackedSpectra(
                mz=np.zeros(0, dtype=np.float64),
                w=np.zeros(0, dtype=np.float32),
                off=np.zeros(1, dtype=np.int64),
                feat=None,
                adduct_id=np.zeros(0, dtype=np.int64),
                lib_id=np.zeros(0, dtype=np.int64),
                domain_id=np.zeros(0, dtype=np.int64),
                ce=np.zeros((0, MAX_CE_VALUES), dtype=np.float32),
                precursor_mz=np.zeros(0, dtype=np.float64),
                charge=np.zeros(0, dtype=np.int64),
                carrier_mass=np.zeros(0, dtype=np.float64),
                carrier_h=np.zeros(0, dtype=np.int64),
                kept=np.zeros(0, dtype=np.bool_),
            )
        lens_arr = np.asarray(self._lens, dtype=np.int64)
        return PackedSpectra(
            mz=np.concatenate(self._mzs).astype(np.float64),
            w=np.concatenate(self._ws).astype(np.float32),
            off=np.concatenate(([0], np.cumsum(lens_arr))).astype(np.int64),
            feat=None,
            adduct_id=np.asarray(self._adduct_id, dtype=np.int64),
            lib_id=np.asarray(self._lib_id, dtype=np.int64),
            domain_id=np.asarray(self._domain_id, dtype=np.int64),
            ce=np.stack(self._ce, axis=0).astype(np.float32),
            precursor_mz=np.asarray(self._pmz, dtype=np.float64),
            charge=np.asarray(self._charge, dtype=np.int64),
            carrier_mass=np.asarray(self._carrier_mass, dtype=np.float64),
            carrier_h=np.asarray(self._carrier_h, dtype=np.int64),
            kept=np.ones(n, dtype=np.bool_),
        )


def save_packed_spectra(packed: PackedSpectra, out_dir: Path, fmt: str = "dir") -> Path:
    """Save ``PackedSpectra`` as an mmap directory (`spectra/`) or single `.npz` (`spectra.npz`)."""
    if fmt == "npz":
        target = out_dir / "spectra.npz"
        tmp = out_dir / f".spectra.tmp.{os.getpid()}.npz"
        arrays = {k: v for k, v in vars(packed).items() if v is not None}
        np.savez(tmp, **arrays)
        os.replace(tmp, target)
        return target
    target = out_dir / "spectra"
    packed.save(target)
    return target


# ---------------------------------------------------------------------------
# 4. Streaming Shard Writer + Optional Table Joins + Scan Helpers
# ---------------------------------------------------------------------------


class _BagShardWriter:
    """Flushes `bags_shard_XXXX.pt` every `bags_per_shard` bags to keep RSS strictly bounded."""

    def __init__(self, out_dir: Path, bags_per_shard: int = 512) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bags_per_shard = max(1, int(bags_per_shard))
        self._buf_bags: list[dict[str, Any]] = []
        self._buf_meta: list[dict[str, Any]] = []
        self.shard_paths: list[Path] = []
        self.n_bags: int = 0
        self.n_has_target: int = 0

    def add(self, bag_dict: dict[str, Any], meta_dict: dict[str, Any]) -> None:
        self._buf_bags.append(bag_dict)
        self._buf_meta.append(meta_dict)
        self.n_bags += 1
        if int(bag_dict.get("target", -1)) >= 0:
            self.n_has_target += 1
        if len(self._buf_bags) >= self.bags_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self._buf_bags:
            return
        idx = len(self.shard_paths)
        path = self.out_dir / f"bags_shard_{idx:04d}.pt"
        _atomic_torch_save({"bags": self._buf_bags, "bag_meta": self._buf_meta}, path)
        self.shard_paths.append(path)
        self._buf_bags = []
        self._buf_meta = []


def _join_optional_table(df: pl.DataFrame, table_path: Path, part_name: str | None = None) -> pl.DataFrame:
    src: Path | None = None
    if table_path.is_file():
        src = table_path
    elif table_path.is_dir() and part_name is not None:
        cand = table_path / part_name
        if cand.is_file():
            src = cand
    if src is None:
        return df
    aux = pl.read_parquet(src).unique(subset=["query_id", "metric_key"], keep="first")
    protected = {"query_id", "metric_key", "mol_id", "smiles", "formula", "is_true", "is_c3", "ik14"}
    aux_new = [c for c in aux.columns if c not in protected]
    if not aux_new:
        return df
    drop_from_df = [c for c in aux_new if c in df.columns]
    base = df.drop(drop_from_df) if drop_from_df else df
    return base.join(aux.select(["query_id", "metric_key", *aux_new]), on=["query_id", "metric_key"], how="left")


def _scans_from_store(
    store: SpectrumStore,
    spec_ids: Sequence[int],
) -> tuple[list[ServeScanRecord], list[np.ndarray], list[int]]:
    ad_names = store.adducts.names
    inv_dom = {v: k for k, v in DOMAIN_INDEX.items()}
    recs: list[ServeScanRecord] = []
    raw_mzs: list[np.ndarray] = []
    ext_sids: list[int] = []
    for sid in spec_ids:
        s = int(sid)
        if s < 0 or s >= len(store.adduct_id):
            continue
        aid = int(store.adduct_id[s])
        if aid < 0 or aid >= len(ad_names):
            continue
        mz, it = store.peaks(s)
        ce_raw = np.asarray(store.ce[s], dtype=np.float32).reshape(-1)
        ce_vals = tuple(float(x) for x in ce_raw if np.isfinite(x) and float(x) > 0.0)
        dom_s = inv_dom.get(int(store.domain_id[s]), "timstof")
        mz64 = np.asarray(mz, dtype=np.float64)
        it32 = np.asarray(it, dtype=np.float32)
        recs.append(
            ServeScanRecord(
                mz=mz64,
                intensity=it32,
                precursor_mz=float(store.precursor_mz[s]),
                adduct=str(ad_names[aid]),
                ce=ce_vals,
                domain=dom_s,
                base_peak_intensity=0.0,
            )
        )
        raw_mzs.append(mz64.astype(np.float32))
        ext_sids.append(s)
    return recs, raw_mzs, ext_sids


def _scans_from_pretrain_query_row(
    q: Mapping[str, Any],
) -> tuple[list[ServeScanRecord], list[np.ndarray], list[int | None]]:
    use_clean = ("scan_clean_mzs" in q) and (q["scan_clean_mzs"] is not None)
    obs_mzs = q["scan_clean_mzs"] if use_clean else q["scan_raw_mzs"]
    obs_ints = q["scan_clean_ints"] if use_clean else q["scan_raw_ints"]
    raw_mzs_in = q["scan_raw_mzs"]
    scan_ids_in = q.get("scan_ids") or [None] * len(obs_mzs)
    recs: list[ServeScanRecord] = []
    raw_mzs: list[np.ndarray] = []
    ext_sids: list[int | None] = []
    for idx_s, (mz, it, rmz, pmz, ad, ce, dom) in enumerate(
        zip(
            obs_mzs,
            obs_ints,
            raw_mzs_in,
            q["scan_precursor_mz"],
            q["scan_adduct"],
            q["scan_ce"],
            q["scan_instrument"],
            strict=True,
        )
    ):
        if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
            continue
        ce_vals = tuple(float(x) for x in (ce or ()) if x is not None and math.isfinite(float(x)) and float(x) > 0.0)
        recs.append(
            ServeScanRecord(
                mz=np.asarray(mz, dtype=np.float64),
                intensity=np.asarray(it, dtype=np.float32),
                precursor_mz=float(pmz),
                adduct=str(ad or "[M+H]+"),
                ce=ce_vals,
                domain=str(dom or "timstof"),
                base_peak_intensity=0.0,
            )
        )
        raw_mzs.append(np.asarray(rmz, dtype=np.float32))
        ext_sids.append(int(scan_ids_in[idx_s]) if idx_s < len(scan_ids_in) and scan_ids_in[idx_s] is not None else None)
    return recs, raw_mzs, ext_sids


def _build_reflib_ik14_set(reflib: Any) -> frozenset[bytes]:
    """Build an O(1) lookup set of normalized 14-char ASCII `ik14` keys present in `reflib.mol_ik14`."""
    raw = getattr(reflib, "mol_ik14", None)
    if raw is None:
        return frozenset()
    out: set[bytes] = set()
    for x in np.asarray(raw).tolist():
        nb = norm_ik14_bytes(x)
        if nb:
            out.add(nb)
    return frozenset(out)


def _retrieve_templates_for_bag(
    qid: str,
    scans: Sequence[ServeScanRecord],
    qinfo: Mapping[str, Any],
    *,
    reflib: Any,
    sketch_store: ReflibV10SketchStore,
    max_templates: int,
    sketch_dim: int,
    is_pretrain: bool,
    reflib_ik14_set: frozenset[bytes] | None = None,
) -> list[dict[str, Any]] | None:
    if not scans:
        return None
    from casmi.retrieval.reflib_v2 import Scan as RefScan

    r_scans = [
        RefScan(
            mz=s.mz,
            intensity=s.intensity,
            precursor_mz=float(s.precursor_mz),
            is_neg=normalize_adduct_alias(s.adduct).endswith("-"),
        )
        for s in scans
    ]
    # Collect ALL truth keys (truth_key, truth_ik14, truth_aliases) + uppercase normalized forms.
    truth_keys: list[str] = []
    seen_tk: set[str] = set()
    norm_ik14s: set[bytes] = set()

    def _add_tk(raw_val: Any) -> None:
        if raw_val is None:
            return
        s = str(raw_val).strip()
        if not s:
            return
        for cand_s in (s, s.upper()):
            if cand_s not in seen_tk:
                seen_tk.add(cand_s)
                truth_keys.append(cand_s)
        nb = norm_ik14_bytes(s)
        if nb:
            norm_ik14s.add(nb)
            nb_str = nb.decode("ascii", errors="ignore")
            if nb_str and nb_str not in seen_tk:
                seen_tk.add(nb_str)
                truth_keys.append(nb_str)

    for tk in ("truth_key", "truth_ik14"):
        _add_tk(qinfo.get(tk))
    for al in qinfo.get("truth_aliases") or ():
        _add_tk(al)

    if not truth_keys or not norm_ik14s or not any(len(b) >= 6 and b.isalnum() for b in norm_ik14s):
        raise RuntimeError(
            f"Fail-closed template exclusion: bag {qid!r} (is_pretrain={is_pretrain}) has missing or "
            f"unparseable truth_key/truth_ik14 ({truth_keys!r}); refusing to retrieve templates!"
        )

    # Fail-closed reflib.key_id check: allow key_id==None ONLY when truth_ik14 is verified absent from reflib.mol_ik14!
    if hasattr(reflib, "key_id"):
        resolved_kids = [kid for kid in (reflib.key_id(tk) for tk in truth_keys) if kid is not None]
        if not resolved_kids:
            ik_set = reflib_ik14_set if reflib_ik14_set is not None else _build_reflib_ik14_set(reflib)
            leaked_in_reflib = [b.decode("ascii", errors="ignore") for b in sorted(norm_ik14s) if b in ik_set]
            if leaked_in_reflib:
                raise RuntimeError(
                    f"Fail-closed template exclusion: bag {qid!r} truth_ik14 {leaked_in_reflib} EXISTS in "
                    f"reflib.mol_ik14, yet reflib.key_id({truth_keys!r}) returned None! "
                    f"Refusing to run eval_exclusions without exact structure exclusion!"
                )

    own_rows = qinfo.get("scan_ids") or ()
    # Unified exclusion + copy rule for BOTH C1 (withhold=False) and C2/C3 (withhold=True):
    # uses fast_structure_exclusions + unified reflib_v2.is_query_copy_mask inside retrieve_top_templates_pure_sim.
    withhold = not bool(qinfo.get("is_c1", False))
    if hasattr(reflib, "fast_structure_exclusions"):
        exclude = reflib.fast_structure_exclusions(
            truth_mk=truth_keys,
            own_rows=own_rows,
            withhold_structure=withhold,
        )
    else:
        exclude = reflib.eval_exclusions(
            r_scans,
            truth_mk=truth_keys,
            own_rows=own_rows,
            withhold_structure=withhold,
        )
    hits = retrieve_top_templates_pure_sim(
        reflib,
        r_scans,
        max_templates=max_templates,
        exclude=exclude,
        min_abs_dm=0.0,  # Zero hardcoded |dM| or c1_share quota!
        filter_query_copies=True,
    )
    if not hits:
        return None
    q_pmz = float(scans[0].precursor_mz)
    out: list[dict[str, Any]] = []
    for h in hits:
        ts: TemplateSpectrum | None = sketch_store.get_template_spectrum(
            int(h["spec"]),
            precursor_mz=float(h["precursor_mz"]),
            sim=float(h["sim"]),
            query_pmz=q_pmz,
            sketch_dim=sketch_dim,
        )
        if ts is not None:
            out.append(
                {
                    "mz": np.asarray(ts.mz, dtype=np.float64),
                    "intensity": np.asarray(ts.intensity, dtype=np.float32),
                    "precursor_mz": float(ts.precursor_mz),
                    "sim": float(ts.sim),
                    "dpmz": float(ts.dpmz) if ts.dpmz is not None else None,
                    "sketch": np.asarray(ts.sketch, dtype=np.float32) if ts.sketch is not None else None,
                }
            )
    return out if out else None


# ---------------------------------------------------------------------------
# 5. Canonical `skeleton_disjoint_v1` Fold & Skeleton Resolution
# ---------------------------------------------------------------------------


def resolve_skeleton_folds(
    ik14_by_qid: Mapping[str, str],
    skel_override_by_qid: Mapping[str, str] | None = None,
    fold_override_by_qid: Mapping[str, int] | None = None,
    *,
    isomers_dir: Path = DEFAULT_ISOMERS_DIR,
    n_folds: int = 4,
) -> tuple[dict[str, int], dict[str, str]]:
    """Resolve canonical 4-fold `skeleton_disjoint_v1` fold IDs and skeleton keys per `query_id`.

    Guarantees two queries sharing the same resolved skeleton key (or same `ik14`) ALWAYS receive
    the exact same fold ID.
    """
    qids = list(ik14_by_qid.keys())
    if not qids:
        return {}, {}

    ik_norm = [norm_ik14_bytes(str(ik14_by_qid[q] or q)).decode("ascii", errors="ignore") for q in qids]
    ik_arr = np.array([s.encode("ascii", errors="ignore") for s in ik_norm], dtype="S14")

    sk_u64: np.ndarray | None = None
    if isomers_dir.is_dir() and (isomers_dir / "ik14.npy").is_file() and (isomers_dir / "skel.npy").is_file():
        sk_u64 = resolve_ik14_to_skel([ik_arr], isomers_dir=isomers_dir)[0]

    skel_key_map: dict[str, str] = {}
    fold_map: dict[str, int] = {}

    # Compute canonical hash folds from (sk_u64, ik14) or provided string skeleton_id.
    canon_folds = oof_folds_for_skel_and_ik14(ik_arr, sk_u64, int(n_folds))
    for i, q in enumerate(qids):
        sk_str_ov = str(skel_override_by_qid.get(q) or "").strip() if skel_override_by_qid else ""
        sk_num = int(sk_u64[i]) if sk_u64 is not None else 0
        if sk_num != 0:
            sk_key = f"skel:{sk_num}"
        elif sk_str_ov:
            sk_key = f"skel_str:{sk_str_ov}"
        else:
            sk_key = f"ik14:{ik_norm[i] or q}"
        skel_key_map[q] = sk_key

        f_ov = fold_override_by_qid.get(q) if fold_override_by_qid else None
        if f_ov is not None and 0 <= int(f_ov) < int(n_folds):
            fold_map[q] = int(f_ov)
        elif sk_num != 0:
            fold_map[q] = int(canon_folds[i])
        elif sk_str_ov:
            # Hash string skeleton_id deterministically via oof_folds_for_skel_and_ik14 on its ASCII digest.
            import hashlib

            h = int.from_bytes(hashlib.sha256(sk_str_ov.encode("utf-8")).digest()[:8], "little") % int(n_folds)
            fold_map[q] = int(h)
        else:
            fold_map[q] = int(canon_folds[i])

    # Enforce strict consistency: if any skeleton_key ever maps to multiple folds, pin to canonical min fold.
    sk_to_fold: dict[str, int] = {}
    for q in qids:
        sk = skel_key_map[q]
        if sk not in sk_to_fold:
            sk_to_fold[sk] = fold_map[q]
        else:
            fold_map[q] = sk_to_fold[sk]

    return fold_map, skel_key_map


# ---------------------------------------------------------------------------
# 6. Core End-to-End Converter
# ---------------------------------------------------------------------------


def _load_adduct_vocab(adduct_vocab_ckpt: Path | None, spectra_store_path: Path | None) -> tuple[str, ...]:
    if adduct_vocab_ckpt is not None and adduct_vocab_ckpt.is_file():
        ck = torch.load(adduct_vocab_ckpt, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            cfg = ck.get("config") or {}
            ads = cfg.get("adducts") or (cfg.get("model") or {}).get("adducts")
            if ads:
                return tuple(str(a) for a in ads)
    if spectra_store_path is not None and spectra_store_path.is_dir() and (spectra_store_path / "adducts.json").is_file():
        try:
            st = SpectrumStore(spectra_store_path)
            if st.adducts.names:
                return tuple(str(a) for a in st.adducts.names)
        except Exception:
            pass
    return CANONICAL_ADDUCT_VOCAB


def _pack_one_bag(
    qid: str,
    g_raw: pl.DataFrame,
    *,
    qinfo: Mapping[str, Any],
    scan_ids_compact: np.ndarray,
    scan_raw_mzs: list[np.ndarray],
    scan_inst_ids: np.ndarray,
    smi_to_mc: Mapping[str, int],
    s2fp_prob: np.ndarray | None,
    fp_u8_map: Mapping[str, np.ndarray] | None,
    templates_serialized: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Convert one bag's candidate DataFrame into `(bag_dict, meta_dict)` with deterministic per-bag shuffle."""
    if g_raw.height == 0 or scan_ids_compact.size == 0:
        return None

    # Canonicalize by metric_key first, then apply a deterministic permutation seeded by sha256(qid)
    # so candidate ordering is 100% invariant to input parquet order AND truth is NEVER biased to slot 0!
    g = g_raw.sort("metric_key")
    smis = [str(s or "") for s in g["smiles"].to_list()]
    valid_mask = np.fromiter((s in smi_to_mc and int(smi_to_mc[s]) >= 0 for s in smis), dtype=np.bool_, count=g.height)
    if not np.all(valid_mask):
        g = g.filter(pl.Series("_ok", valid_mask))
        if g.height == 0:
            return None

    C = g.height
    perm = np.random.default_rng(_bag_shuffle_seed(qid)).permutation(C)
    g = g[perm.tolist()]

    smis = [str(s or "") for s in g["smiles"].to_list()]
    mks = [str(m) for m in g["metric_key"].to_list()]
    forms = [str(f or "") for f in g["formula"].to_list()] if "formula" in g.columns else [""] * C
    if "ik14" in g.columns:
        iks_raw = g["ik14"].to_list()
        cand_ik14 = tuple(str(x or mk)[:14].upper() for x, mk in zip(iks_raw, mks, strict=True))
    else:
        cand_ik14 = tuple(mk[:14].upper() for mk in mks)

    cand_mc_rows = np.fromiter((int(smi_to_mc[s]) for s in smis), dtype=np.int64, count=C)
    fmap: dict[str, int] = {}
    formula_ids = np.fromiter((fmap.setdefault(f, len(fmap)) for f in forms), dtype=np.int64, count=C)

    is_true_arr = (
        g["is_true"].cast(pl.Int64, strict=False).fill_null(0).to_numpy().astype(np.int8)
        if "is_true" in g.columns
        else np.zeros(C, dtype=np.int8)
    )
    t_pos = np.flatnonzero(is_true_arr == 1)
    target = int(t_pos[0]) if t_pos.size > 0 else -1

    is_c3_arr = (
        (g["is_c3"].cast(pl.Int64, strict=False).fill_null(0).to_numpy() != 0).astype(np.int8)
        if "is_c3" in g.columns
        else np.zeros(C, dtype=np.int8)
    )
    is_gen = is_c3_arr.astype(np.bool_)

    # Defensive C3 leak assertion: no DB (is_c3==0) candidate may match truth key on a C3 bag!
    if bool(qinfo.get("is_c3_query", False)) or str(qinfo.get("regime", "")).strip().upper() == "C3":
        t_keys: set[str] = set()
        for f_k in ("truth_key", "truth_ik14"):
            v = qinfo.get(f_k)
            if v:
                sv = str(v).strip().upper()
                t_keys.add(sv)
                if len(sv) >= 14:
                    t_keys.add(sv[:14])
        if 0 <= target < C:
            t_keys.add(mks[target].strip().upper())
            t_keys.add(cand_ik14[target])
        for ci in range(C):
            if is_c3_arr[ci] == 0 and (mks[ci].strip().upper() in t_keys or cand_ik14[ci] in t_keys):
                raise AssertionError(f"C3 curated_missing leak survived into _pack_one_bag for qid={qid!r}, mk={mks[ci]!r}")

    # Bag formula: truth formula if present, else query metadata, else most common formula.
    bag_formula = ""
    if 0 <= target < C and forms[target]:
        bag_formula = forms[target]
    elif qinfo.get("truth_formula"):
        bag_formula = str(qinfo["truth_formula"])
    elif forms and any(forms):
        bag_formula = max(set(forms), key=forms.count)

    # Optional Spec2FP bit agreement for cand_phys_extra[:, 2:8].
    cand_fp_u8: np.ndarray | None = None
    if s2fp_prob is not None and fp_u8_map is not None:
        fp_arr = np.zeros((C, 256), dtype=np.uint8)
        found_any = False
        for ci, sm in enumerate(smis):
            v = fp_u8_map.get(sm)
            if v is not None:
                fp_arr[ci] = v
                found_any = True
        if found_any:
            cand_fp_u8 = fp_arr

    cand_phys_extra = build_cand_phys_extra_12(g, s2fp_prob=s2fp_prob, cand_fp_u8=cand_fp_u8)
    ctx_feat = build_ctx_feat_24(g)
    # Defensive Rule-5 lock: np_likeness MUST be 0.0 for all generated rows!
    if np.any(is_gen):
        ctx_feat[is_gen, 1] = 0.0

    # Per-route C3 flags for panel evaluation (compact int8 arrays).
    c3_routes: dict[str, np.ndarray] = {}
    for route_name, col_name in C3_ROUTE_COLUMNS:
        if col_name in g.columns:
            arr_r = (g[col_name].cast(pl.Int64, strict=False).fill_null(0).to_numpy() > 0).astype(np.int8)
            c3_routes[route_name] = arr_r

    c1_sim_max = (
        _col_f32(g, "c1_sim_max", 0.0)
        if "c1_sim_max" in g.columns
        else _col_f32(g, "s_c1", 0.0)
    )

    owner_str = str(qinfo.get("owner_id") if qinfo.get("owner_id") not in (None, -1, "") else qid)
    weight = float(qinfo.get("sample_weight", 1.0))

    bag_dict: dict[str, Any] = {
        "cand_mc_rows": cand_mc_rows,
        "formula_ids": formula_ids,
        "scan_ids": np.asarray(scan_ids_compact, dtype=np.int64),
        "target": target,
        "cand_ik14": cand_ik14,
        "bag_formula": bag_formula,
        "owner_id": owner_str,
        "fold_id": int(qinfo.get("fold_id", -1)) if qinfo.get("fold_id") is not None else -1,
        "weight": weight,
        "cand_phys_extra": cand_phys_extra,
        "ctx_feat": ctx_feat,
        "is_gen": is_gen,
        "templates": templates_serialized,
        "scan_raw_mz": scan_raw_mzs,
        "scan_suppressed_mz": None,
        "scan_instrument_ids": np.asarray(scan_inst_ids, dtype=np.int64),
    }
    meta_dict: dict[str, Any] = {
        "query_id": qid,
        "mol_id": int(qinfo.get("mol_id", -1)) if qinfo.get("mol_id") is not None else -1,
        "owner_id": owner_str,
        "family_id": str(qinfo.get("family_id", qid)),
        "fold_id": int(qinfo.get("fold_id", -1)),
        "regime": str(qinfo.get("regime", "")),
        "is_c3_query": bool(qinfo.get("is_c3_query", False)),
        "is_c1": bool(qinfo.get("is_c1", False)),
        "truth_ik14": str(qinfo.get("truth_ik14") or (cand_ik14[target] if 0 <= target < C else "")),
        "metric_keys": mks,
        "smiles": smis,
        "formulas": forms,
        "is_true": is_true_arr,
        "is_c3": is_c3_arr,
        "c3_routes": c3_routes,
        "c1_sim_max": c1_sim_max,
    }
    return bag_dict, meta_dict


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Convert MS/MS candidate slates into sharded JointBagSpec .pt + compact PackedSpectra store"
    )
    ap.add_argument("--slates", type=Path, required=True, help="Slate parquet file or dir (`assembled_candidates.parquet` or `slates/part-*.parquet`)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for bags_shard_XXXX.pt, spectra/, train_truth_ik14.txt, meta.json")
    ap.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Max candidates per bag via 100%% label-blind selection (default: 128 for pretrain dir, 0=keep-all for eval)",
    )
    ap.add_argument(
        "--keep-missed-truth",
        action="store_true",
        help="Do NOT drop bags whose truth fell outside label-blind top_k (default: drop when top_k > 0, keep when top_k == 0)",
    )
    ap.add_argument("--c1-dir", type=Path, default=None, help="Optional c1_features parquet file or dir")
    ap.add_argument("--context-parquet", type=Path, default=None, help="Optional colleague context-token parquet file or dir")
    ap.add_argument("--extra-gen-parquet", type=Path, default=None, help="Optional colleague union-generator negatives parquet file or dir")
    ap.add_argument("--templates-store", type=Path, default=None, help="Optional reflib_v2 sketch store dir (e.g. data/cache/reflib_v2_v10_sketches)")
    ap.add_argument("--reflib-v2-dir", type=Path, default=DATA / "reflib_v2", help="Path to data/reflib_v2 (used with --templates-store)")
    ap.add_argument("--max-templates", type=int, default=DEFAULT_N_TEMPLATES)
    ap.add_argument("--sketch-dim", type=int, default=DEFAULT_SKETCH_DIM)
    ap.add_argument("--spec2fp-cache", type=Path, default=None, help="Optional spec2fp_query_cache.npz for cand_phys_extra[2..7]")
    ap.add_argument("--fp-cache", type=Path, default=None, help="Optional fp_cache.npz (2048-bit Morgan2) for cand_phys_extra[2..7]")
    ap.add_argument("--queries-parquet", type=Path, default=None, help="Optional queries parquet or dir (auto-detected)")
    ap.add_argument("--panel-meta", type=Path, default=None, help="Optional panel_meta.json (auto-detected next to --slates)")
    ap.add_argument("--mol-store", type=Path, default=None, help="Optional MolStore directory (defaults to shared mol_cache())")
    ap.add_argument("--spectra-store", type=Path, default=DEFAULT_SPECTRA_STORE, help="Source SpectrumStore dir for eval/extra queries")
    ap.add_argument("--isomers-dir", type=Path, default=DEFAULT_ISOMERS_DIR, help="Path to data/e2s/isomers for canonical skeleton_disjoint_v1")
    ap.add_argument("--adduct-vocab-ckpt", type=Path, default=None, help="Optional Forward ckpt to read adduct vocabulary from")
    ap.add_argument("--val-skeleton-fold", type=int, default=-1, help="Hold out canonical skeleton_disjoint_v1 fold (0..3) into out_dir/val/ (-1 disables)")
    ap.add_argument("--max-peaks", type=int, default=128, help="Max peaks per scan packed into PackedSpectra")
    ap.add_argument("--max-scans-per-bag", type=int, default=4, help="Max scans stored per bag")
    ap.add_argument("--bags-per-shard", type=int, default=512, help="Number of JointBagSpec bags per output .pt shard")
    ap.add_argument("--part-batch-size", type=int, default=64, help="Pretrain parquet parts batched per featurise.ensure call")
    ap.add_argument("--spectra-format", choices=("dir", "npz"), default="dir", help="PackedSpectra output format (dir=mmap .npy, npz=single .npz)")
    ap.add_argument("--workers", type=int, default=0, help="CPU workers for featurise.ensure (0 = auto min(grant, 8))")
    ap.add_argument("--max-parts", type=int, default=0, help="Optional cap on pretrain parts processed (0 = all)")
    return ap


def convert_slates_to_joint_bags(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(args.workers) if int(args.workers) > 0 else max(1, min(compile_cache.grant(), 8))

    val_fold = int(args.val_skeleton_fold)
    if val_fold >= 0 and val_fold not in (0, 1, 2, 3):
        raise ValueError(f"--val-skeleton-fold must be -1 or in 0..3, got {val_fold}")

    # Resolve input layout: pretrain sharded dir vs single assembled parquet (or dir containing assembled_candidates.parquet).
    slates_in = Path(args.slates)
    is_pretrain_dir = False
    slate_file: Path | None = None
    slates_dir: Path | None = None
    queries_dir: Path | None = None
    panel_meta_path: Path | None = args.panel_meta

    if slates_in.is_dir():
        if (slates_in / "assembled_candidates.parquet").is_file():
            slate_file = slates_in / "assembled_candidates.parquet"
            if panel_meta_path is None and (slates_in / "panel_meta.json").is_file():
                panel_meta_path = slates_in / "panel_meta.json"
        else:
            is_pretrain_dir = True
            slates_dir = slates_in / "slates" if (slates_in / "slates").is_dir() else slates_in
            queries_dir = args.queries_parquet if args.queries_parquet is not None else (slates_in / "queries")
    elif slates_in.is_file():
        slate_file = slates_in
        if panel_meta_path is None and (slates_in.parent / "panel_meta.json").is_file():
            panel_meta_path = slates_in.parent / "panel_meta.json"
    else:
        raise FileNotFoundError(f"--slates path does not exist: {slates_in}")

    top_k = int(args.top_k) if args.top_k is not None else (128 if is_pretrain_dir else 0)
    drop_missed_truth = (not bool(getattr(args, "keep_missed_truth", False))) and (top_k > 0)

    # Open/create GraphRecordCache (shared mol_cache() by default -> ZERO RDKit on training hot path).
    mc = mol_cache(Path(args.mol_store)) if args.mol_store is not None else mol_cache()
    adduct_vocab = _load_adduct_vocab(args.adduct_vocab_ckpt, args.spectra_store)
    spec_acc = CompactSpectraAccumulator(adduct_vocab=adduct_vocab, max_peaks=int(args.max_peaks))

    # Optional templates store + reflib_v2 (FAIL-CLOSED if explicitly requested but missing!).
    sketch_store: ReflibV10SketchStore | None = None
    reflib = None
    reflib_ik14_set: frozenset[bytes] | None = None
    if args.templates_store is not None:
        ts_p = Path(args.templates_store)
        rl_p = Path(args.reflib_v2_dir)
        if not ts_p.is_dir():
            raise FileNotFoundError(f"--templates-store directory does not exist: {ts_p}")
        if not rl_p.is_dir():
            raise FileNotFoundError(f"--reflib-v2-dir directory does not exist: {rl_p}")
        if (not is_pretrain_dir) and (panel_meta_path is None or not panel_meta_path.is_file()):
            raise RuntimeError(
                f"Fail-closed template exclusion: --templates-store on eval panel requires panel_meta.json "
                f"(checked {panel_meta_path}); refusing to run without eval_exclusions metadata!"
            )
        from casmi.retrieval.reflib_v2 import Reflib

        sketch_store = ReflibV10SketchStore(ts_p)
        reflib = Reflib(rl_p)
        reflib_ik14_set = _build_reflib_ik14_set(reflib)

    # Optional Spec2FP + FP caches for cand_phys_extra[:, 2:8].
    s2fp_map: dict[Any, np.ndarray] | None = None
    fp_u8_map: dict[str, np.ndarray] | None = None
    if args.spec2fp_cache is not None and Path(args.spec2fp_cache).is_file():
        s2 = np.load(args.spec2fp_cache, allow_pickle=True)
        z_r = np.asarray(s2["z_rank"], dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(z_r, -20.0, 20.0)))
        s2fp_map = {int(m): probs[i] for i, m in enumerate(s2["mol_ids"].tolist())}
    if args.fp_cache is not None and Path(args.fp_cache).is_file():
        fpz = np.load(args.fp_cache, allow_pickle=True)
        fp_u8_all = np.ascontiguousarray(fpz["fp_u8"], dtype=np.uint8)
        fp_u8_map = {str(s): fp_u8_all[i] for i, s in enumerate(fpz["smiles"].tolist())}

    # Output shard writers (flat if val_fold < 0, else train/ + val/).
    if val_fold >= 0:
        train_writer = _BagShardWriter(out_dir / "train", bags_per_shard=int(args.bags_per_shard))
        val_writer: _BagShardWriter | None = _BagShardWriter(out_dir / "val", bags_per_shard=int(args.bags_per_shard))
    else:
        train_writer = _BagShardWriter(out_dir, bags_per_shard=int(args.bags_per_shard))
        val_writer = None

    smi_to_mc: dict[str, int] = {}
    train_truth_ik14s: set[str] = set()
    val_truth_ik14s: set[str] = set()
    train_owners: set[str] = set()
    val_owners: set[str] = set()
    train_skels: set[str] = set()
    val_skels: set[str] = set()

    total_c3_leaked_rows = 0
    total_c3_leaked_bags = 0
    total_skipped_no_scans = 0
    total_cands_emitted = 0
    total_bags_before_topk_truth_filter = 0
    total_dropped_truth_outside_topk = 0
    total_absent_before_topk = 0

    # Streaming accumulators for s_ret rank -> is_true AUROC & slot-position AUROC audit!
    sret_bag_aurocs: list[float] = []
    pos_bag_aurocs: list[float] = []
    sret_pooled_scores: list[np.ndarray] = []
    sret_pooled_y: list[np.ndarray] = []

    def _ensure_smiles_cached(smis_needed: Sequence[str]) -> None:
        unseen = [s for s in set(smis_needed) if s and s not in smi_to_mc]
        if not unseen:
            return
        unseen.sort()
        idxs = np.asarray(
            featurise.ensure(pl.Series("smiles", unseen, dtype=pl.String), {"molstore": mc}, workers=workers)["molstore"],
            dtype=np.int64,
        )
        for s, idx in zip(unseen, idxs.tolist(), strict=True):
            smi_to_mc[s] = int(idx)

    def _filter_unit_df(
        df_unit: pl.DataFrame,
        q_info_by_id: Mapping[str, dict[str, Any]],
        *,
        part_name: str | None = None,
    ) -> pl.DataFrame:
        nonlocal total_c3_leaked_rows, total_c3_leaked_bags
        nonlocal total_bags_before_topk_truth_filter, total_dropped_truth_outside_topk, total_absent_before_topk
        if df_unit.height == 0:
            return df_unit
        df = df_unit
        if args.extra_gen_parquet is not None:
            eg_p = Path(args.extra_gen_parquet)
            src_eg: Path | None = None
            if eg_p.is_file():
                src_eg = eg_p
            elif eg_p.is_dir() and part_name is not None and (eg_p / part_name).is_file():
                src_eg = eg_p / part_name
            if src_eg is not None:
                df = merge_extra_gen_candidates(df, pl.read_parquet(src_eg))

        # C3 curated_missing leak guard BEFORE top-k & packing!
        df, leak_st = strip_c3_curated_missing_leaks(df, q_info_by_id)
        total_c3_leaked_rows += int(leak_st["n_c3_leaked_rows_stripped"])
        total_c3_leaked_bags += int(leak_st["n_c3_leaked_bags"])

        selected = select_topk_candidates(df, top_k=top_k)
        # Measure support after exclusion and before any target-dependent filtering.
        if "is_true" in df.columns:
            is_true = pl.col("is_true").cast(pl.Int64, strict=False) == 1
            present = df.select(pl.col("query_id").filter(is_true).n_unique()).item()
            kept = selected.select(pl.col("query_id").filter(is_true).unique())
            n_q = df["query_id"].n_unique()
            total_bags_before_topk_truth_filter += n_q
            total_absent_before_topk += n_q - present
            total_dropped_truth_outside_topk += present - kept.height
            if drop_missed_truth:
                selected = selected.join(kept, on="query_id", how="semi")
        return selected

    def _process_unit(
        df_unit: pl.DataFrame,
        q_scans_map: Mapping[str, tuple[list[ServeScanRecord], list[np.ndarray], list[int | None]]],
        q_info_by_id: Mapping[str, dict[str, Any]],
        *,
        is_pretrain: bool,
        part_name: str | None = None,
        fold_map: Mapping[str, int] | None = None,
        skel_map: Mapping[str, str] | None = None,
        dedup_scans_by_ext_sid: bool = False,
        already_filtered: bool = False,
    ) -> None:
        nonlocal total_skipped_no_scans, total_cands_emitted
        if df_unit.height == 0:
            return

        df = df_unit if already_filtered else _filter_unit_df(df_unit, q_info_by_id, part_name=part_name)
        if df.height == 0:
            return

        # Optional C1 feature table and/or colleague context-token table joins.
        if args.c1_dir is not None:
            df = _join_optional_table(df, Path(args.c1_dir), part_name=part_name)
        if args.context_parquet is not None:
            df = _join_optional_table(df, Path(args.context_parquet), part_name=part_name)

        # Resolve unseen SMILES into shared mol_cache() in one batched call (no-op if prefetched).
        _ensure_smiles_cached(df["smiles"].drop_nulls().unique().to_list())

        max_scans = max(1, int(args.max_scans_per_bag))
        unit_items: list[tuple[str, pl.DataFrame, dict[str, Any], list[int], list[np.ndarray], list[int], list[ServeScanRecord]]] = []
        for (qid_raw,), g in df.group_by("query_id", maintain_order=True):
            qid = str(qid_raw)
            scan_pack = q_scans_map.get(qid)
            if scan_pack is None:
                total_skipped_no_scans += 1
                continue
            recs_all, raw_mzs_all, ext_sids_all = scan_pack
            if not recs_all:
                total_skipped_no_scans += 1
                continue

            compact_sids: list[int] = []
            kept_raw_mzs: list[np.ndarray] = []
            kept_inst_ids: list[int] = []
            kept_recs: list[ServeScanRecord] = []
            for rec, rmz, ext_sid in zip(recs_all, raw_mzs_all, ext_sids_all, strict=True):
                if len(compact_sids) >= max_scans:
                    break
                dkey = ("ext", int(ext_sid)) if (dedup_scans_by_ext_sid and ext_sid is not None) else None
                csid = spec_acc.add_scan(rec, dedup_key=dkey)
                if csid is None:
                    continue
                compact_sids.append(csid)
                kept_raw_mzs.append(rmz)
                kept_inst_ids.append(_map_domain_name(rec.domain))
                kept_recs.append(rec)

            if not compact_sids:
                total_skipped_no_scans += 1
                continue

            qi = dict(q_info_by_id.get(qid, {}))
            if fold_map is not None and qid in fold_map:
                qi["fold_id"] = int(fold_map[qid])
            unit_items.append((qid, g, qi, compact_sids, kept_raw_mzs, kept_inst_ids, kept_recs))

        if not unit_items:
            return

        if sketch_store is not None and reflib is not None:
            def _fetch_one(item: tuple[str, pl.DataFrame, dict[str, Any], list[int], list[np.ndarray], list[int], list[ServeScanRecord]]) -> list[dict[str, Any]] | None:
                return _retrieve_templates_for_bag(
                    item[0],
                    item[6],
                    item[2],
                    reflib=reflib,
                    sketch_store=sketch_store,
                    max_templates=int(args.max_templates),
                    sketch_dim=int(args.sketch_dim),
                    is_pretrain=is_pretrain,
                    reflib_ik14_set=reflib_ik14_set,
                )

            # Run serially so Numba @njit(parallel=True) in _sims/_loss_sims uses granted CPUs without thread contention.
            tmpls_list = [_fetch_one(it) for it in unit_items]
        else:
            tmpls_list = [None] * len(unit_items)

        for (qid, g, qi, compact_sids, kept_raw_mzs, kept_inst_ids, _kept_recs), tmpls_ser in zip(
            unit_items, tmpls_list, strict=True
        ):

            s2fp_prob: np.ndarray | None = None
            if s2fp_map is not None:
                mid = qi.get("mol_id")
                if mid is not None and int(mid) in s2fp_map:
                    s2fp_prob = s2fp_map[int(mid)]
                elif qid in s2fp_map:
                    s2fp_prob = s2fp_map[qid]

            packed_res = _pack_one_bag(
                qid,
                g,
                qinfo=qi,
                scan_ids_compact=np.asarray(compact_sids, dtype=np.int64),
                scan_raw_mzs=kept_raw_mzs,
                scan_inst_ids=np.asarray(kept_inst_ids, dtype=np.int64),
                smi_to_mc=smi_to_mc,
                s2fp_prob=s2fp_prob,
                fp_u8_map=fp_u8_map,
                templates_serialized=tmpls_ser,
            )
            if packed_res is None:
                continue
            bag_d, meta_d = packed_res
            k_emitted = int(len(bag_d["cand_mc_rows"]))
            total_cands_emitted += k_emitted

            # Record s_ret rank -> is_true AUROC & slot-index AUROC audit on bags with a truth.
            t_idx = int(bag_d["target"])
            if 0 <= t_idx < k_emitted and k_emitted >= 2:
                y_b = np.zeros(k_emitted, dtype=np.bool_)
                y_b[t_idx] = True
                sret_b = np.asarray(bag_d["cand_phys_extra"][:, 8], dtype=np.float64)
                # Convert s_ret to within-bag percentile rank in [0, 1] (higher = higher s_ret).
                ord_s = np.argsort(sret_b, kind="mergesort")
                pct_rank = np.empty(k_emitted, dtype=np.float64)
                pct_rank[ord_s] = np.linspace(0.0, 1.0, k_emitted)
                sret_bag_aurocs.append(_binary_auroc(y_b, sret_b))
                pos_bag_aurocs.append(_binary_auroc(y_b, np.arange(k_emitted, dtype=np.float64)))
                if len(sret_pooled_y) < 4096:
                    sret_pooled_scores.append(pct_rank.astype(np.float32))
                    sret_pooled_y.append(y_b)

            f_id = int(qi.get("fold_id", -1))
            is_val = (val_writer is not None) and (f_id == val_fold)
            owner_key = str(bag_d["owner_id"])
            t_ik = str(meta_d.get("truth_ik14") or "").strip().upper()[:14]
            sk_key = skel_map.get(qid, t_ik or qid) if skel_map is not None else (t_ik or qid)

            if is_val:
                assert val_writer is not None
                val_writer.add(bag_d, meta_d)
                val_owners.add(owner_key)
                if t_ik:
                    val_truth_ik14s.add(t_ik)
                val_skels.add(sk_key)
            else:
                train_writer.add(bag_d, meta_d)
                train_owners.add(owner_key)
                if t_ik:
                    train_truth_ik14s.add(t_ik)
                train_skels.add(sk_key)

    # ------------------------------------------------------------------
    # Mode A: Sharded Pretrain Directory (`slates/part-*.parquet` + `queries/part-*.parquet`)
    # ------------------------------------------------------------------
    if is_pretrain_dir:
        assert slates_dir is not None and queries_dir is not None
        all_parts = sorted(slates_dir.glob("part-*.parquet"))
        if int(args.max_parts) > 0:
            all_parts = all_parts[: int(args.max_parts)]
        if not all_parts:
            raise FileNotFoundError(f"No part-*.parquet files found in {slates_dir}")

        # Pre-pass over tiny query parquets for canonical skeleton_disjoint_v1 resolution (if splitting).
        global_fold_map: dict[str, int] | None = None
        global_skel_map: dict[str, str] | None = None
        if val_fold >= 0:
            ik14_by_q: dict[str, str] = {}
            skel_ov_by_q: dict[str, str] = {}
            fold_ov_by_q: dict[str, int] = {}
            for pp in all_parts:
                qp = queries_dir / pp.name
                q_cols = set(pl.read_parquet_schema(qp).keys())
                sel_q = [c for c in ("query_id", "truth_ik14", "truth_key", "fold_id", "skeleton_id") if c in q_cols]
                qdf_s = pl.read_parquet(qp, columns=sel_q)
                for r in qdf_s.iter_rows(named=True):
                    q = str(r["query_id"])
                    tk = str(r.get("truth_ik14") or r.get("truth_key") or "")[:14].upper()
                    ik14_by_q[q] = tk
                    if r.get("skeleton_id"):
                        skel_ov_by_q[q] = str(r["skeleton_id"])
                    if r.get("fold_id") is not None and int(r["fold_id"]) in (0, 1, 2, 3):
                        fold_ov_by_q[q] = int(r["fold_id"])
                # Only fall back to reading slate skeleton_id if isomers store is unavailable.
                if not (Path(args.isomers_dir).is_dir() and (Path(args.isomers_dir) / "ik14.npy").is_file()):
                    s_cols = set(pl.read_parquet_schema(pp).keys())
                    if "skeleton_id" in s_cols:
                        sdf_s = pl.read_parquet(pp, columns=["query_id", "skeleton_id"]).unique("query_id", keep="first")
                        for r in sdf_s.iter_rows(named=True):
                            if r.get("skeleton_id"):
                                skel_ov_by_q[str(r["query_id"])] = str(r["skeleton_id"])
            global_fold_map, global_skel_map = resolve_skeleton_folds(
                ik14_by_q,
                skel_override_by_qid=skel_ov_by_q if skel_ov_by_q else None,
                fold_override_by_qid=fold_ov_by_q if fold_ov_by_q else None,
                isomers_dir=Path(args.isomers_dir),
                n_folds=4,
            )

        batch_sz = max(1, int(args.part_batch_size))
        for b0 in range(0, len(all_parts), batch_sz):
            sub_parts = all_parts[b0 : b0 + batch_sz]
            # Prefetch unseen SMILES across the whole part-batch in one parallel featurise.ensure call!
            batch_smis: set[str] = set()
            loaded_parts: list[tuple[Path, pl.DataFrame, pl.DataFrame]] = []
            for pp in sub_parts:
                qp = queries_dir / pp.name
                df_p = pl.read_parquet(pp)
                qdf_p = pl.read_parquet(qp)
                loaded_parts.append((pp, df_p, qdf_p))
                # Collect SMILES only after top-k? Wait: doing top-k per part first cuts SMILES 3-4x!
            # Better: run per-part C3 leak guard + top-k first, then ONE batched featurise.ensure!
            prepped: list[tuple[str, pl.DataFrame, dict[str, Any], dict[str, dict[str, Any]]]] = []
            for pp, df_p, qdf_p in loaded_parts:
                q_scans_m: dict[str, tuple[list[ServeScanRecord], list[np.ndarray], list[int | None]]] = {}
                q_info_m: dict[str, dict[str, Any]] = {}
                for r in qdf_p.iter_rows(named=True):
                    qid_s = str(r["query_id"])
                    q_scans_m[qid_s] = _scans_from_pretrain_query_row(r)
                    q_info_m[qid_s] = {
                        "owner_id": int(r["owner_id"]) if r.get("owner_id") is not None else qid_s,
                        "mol_id": int(r["owner_id"]) if r.get("owner_id") is not None else -1,
                        "family_id": str(r.get("family_id", qid_s)),
                        "fold_id": int(r["fold_id"]) if r.get("fold_id") is not None else -1,
                        "regime": str(r.get("regime", "")),
                        "is_c3_query": str(r.get("regime", "")).strip().upper() == "C3",
                        "is_c1": str(r.get("regime", "")).strip().upper() == "C1",
                        "sample_weight": float(r.get("sample_weight", 1.0)),
                        "truth_key": r.get("truth_key"),
                        "truth_ik14": r.get("truth_ik14"),
                        "truth_formula": r.get("truth_formula"),
                        "truth_aliases": r.get("truth_aliases") or (),
                        "scan_ids": r.get("scan_ids") or (),
                    }
                # Filter ONCE per part (C3 guard + label-blind top-k + drop missed truth)
                # so batch_smis has ZERO cache misses inside _process_unit (eliminates 368x featurise.ensure!).
                df_filt = _filter_unit_df(df_p, q_info_m, part_name=pp.name)
                if df_filt.height == 0:
                    continue
                batch_smis.update(s for s in df_filt["smiles"].drop_nulls().unique().to_list() if s not in smi_to_mc)
                prepped.append((pp.name, df_filt, q_scans_m, q_info_m))
            del loaded_parts

            if batch_smis:
                _ensure_smiles_cached(sorted(batch_smis))

            for pname, df_p, q_scans_m, q_info_m in prepped:
                _process_unit(
                    df_p,
                    q_scans_m,
                    q_info_m,
                    is_pretrain=True,
                    part_name=pname,
                    fold_map=global_fold_map,
                    skel_map=global_skel_map,
                    dedup_scans_by_ext_sid=False,
                    already_filtered=True,
                )
            del prepped
            gc.collect()

    # ------------------------------------------------------------------
    # Mode B: Single Assembled Parquet (`eval_1012_v13cond`, `eval_1012`, `extra_2148`, or custom)
    # ------------------------------------------------------------------
    else:
        assert slate_file is not None
        df_all = pl.read_parquet(slate_file)
        meta = json.loads(panel_meta_path.read_text(encoding="utf-8")) if (panel_meta_path is not None and panel_meta_path.is_file()) else {}

        all_qids = sorted(str(q) for q in df_all["query_id"].unique().to_list())
        uid_to_fam = meta.get("uid_to_family", {})
        uid_to_fold = meta.get("uid_to_fold", {})
        uid_is_c3 = meta.get("uid_is_c3_query", {})
        uid_is_c1 = meta.get("uid_is_c1", {})
        tk_map = meta.get("truth_key_by_uid", {})
        tik_map = meta.get("truth_ik14_by_uid", {})

        has_mol_id = "mol_id" in df_all.columns
        qid_to_mid: dict[str, int] = {}
        if has_mol_id:
            u_qm = df_all.select(["query_id", "mol_id"]).unique("query_id", keep="first")
            qid_to_mid = {str(q): int(m) for q, m in zip(u_qm["query_id"].to_list(), u_qm["mol_id"].to_list(), strict=True) if m is not None}

        # Pull optional per-query metadata columns directly from slate if present (for synthetic / custom slates).
        q_extra_cols = [c for c in ("owner_id", "family_id", "fold_id", "is_c3_query", "is_c1", "skeleton_id", "truth_ik14", "truth_key", "sample_weight") if c in df_all.columns]
        q_slate_meta: dict[str, dict[str, Any]] = {}
        if q_extra_cols:
            for r in df_all.select(["query_id", *q_extra_cols]).unique("query_id", keep="first").iter_rows(named=True):
                q_slate_meta[str(r["query_id"])] = r

        # Also extract truth_ik14 from is_true==1 rows as fallback when meta lacks truth_ik14_by_uid.
        t_ik_from_rows: dict[str, str] = {}
        if "is_true" in df_all.columns:
            t_cols = ["query_id", "metric_key"] + (["ik14"] if "ik14" in df_all.columns else []) + (["formula"] if "formula" in df_all.columns else [])
            for r in df_all.filter(pl.col("is_true") == 1).select(t_cols).unique("query_id", keep="first").iter_rows(named=True):
                q = str(r["query_id"])
                t_ik_from_rows[q] = str(r.get("ik14") or r.get("metric_key") or "")[:14].upper()

        q_info_by_id: dict[str, dict[str, Any]] = {}
        for q in all_qids:
            sm = q_slate_meta.get(q, {})
            is_c3_q = bool(uid_is_c3.get(q, bool(sm.get("is_c3_query", 0))))
            is_c1_q = bool(uid_is_c1.get(q, bool(sm.get("is_c1", 0))))
            t_ik = str(tik_map.get(q) or sm.get("truth_ik14") or t_ik_from_rows.get(q) or "")[:14].upper() or None
            t_k = tk_map.get(q) or sm.get("truth_key") or t_ik
            q_info_by_id[q] = {
                "mol_id": int(qid_to_mid.get(q, -1)),
                "owner_id": str(sm.get("owner_id")) if sm.get("owner_id") is not None else q,
                "family_id": str(uid_to_fam.get(q, sm.get("family_id", q))),
                "fold_id": int(uid_to_fold.get(q, sm.get("fold_id", -1) if sm.get("fold_id") is not None else -1)),
                "is_c3_query": is_c3_q,
                "is_c1": is_c1_q,
                "regime": "C3" if is_c3_q else ("C1" if is_c1_q else "C2"),
                "sample_weight": float(sm.get("sample_weight", 1.0) or 1.0),
                "truth_key": t_k,
                "truth_ik14": t_ik,
            }

        # Fail-closed upfront verification for eval template exclusions: every bag MUST resolve a truth key!
        if sketch_store is not None and reflib is not None:
            missing_truth = [q for q in all_qids if not (q_info_by_id[q].get("truth_key") or q_info_by_id[q].get("truth_ik14"))]
            if missing_truth:
                raise RuntimeError(
                    f"Fail-closed template exclusion: {len(missing_truth)}/{len(all_qids)} eval bags "
                    f"failed to resolve truth_key/truth_ik14 (first 5: {missing_truth[:5]}); "
                    f"check panel_meta.json ({panel_meta_path})!"
                )

        # Load query scans from --queries-parquet (pretrain-style or mol_id->spectra) or SpectrumStore.
        q_scans_map: dict[str, tuple[list[ServeScanRecord], list[np.ndarray], list[int | None]]] = {}
        dedup_ext = False
        if args.queries_parquet is not None and Path(args.queries_parquet).is_file():
            qdf = pl.read_parquet(args.queries_parquet)
            if "scan_raw_mzs" in qdf.columns:
                for r in qdf.iter_rows(named=True):
                    q = str(r["query_id"])
                    q_scans_map[q] = _scans_from_pretrain_query_row(r)
                    if q in q_info_by_id:
                        if r.get("scan_ids"):
                            q_info_by_id[q]["scan_ids"] = r["scan_ids"]
                        if r.get("truth_ik14") and not q_info_by_id[q].get("truth_ik14"):
                            q_info_by_id[q]["truth_ik14"] = str(r["truth_ik14"])
                        if r.get("truth_aliases"):
                            q_info_by_id[q]["truth_aliases"] = r["truth_aliases"]
                        if r.get("regime"):
                            q_info_by_id[q]["regime"] = str(r["regime"])
                            q_info_by_id[q]["is_c3_query"] = str(r["regime"]).strip().upper() == "C3"
            else:
                sstore = SpectrumStore(args.spectra_store)
                dedup_ext = True
                m2s = {int(r["mol_id"]): [int(x) for x in r["spectra"]] for r in qdf.iter_rows(named=True)}
                for q in all_qids:
                    sids = m2s[int(qid_to_mid[q])]
                    q_info_by_id[q]["scan_ids"] = sids
                    recs, rmzs, esids = _scans_from_store(sstore, sids)
                    q_scans_map[q] = (recs, rmzs, [int(x) for x in esids])
        else:
            sstore = SpectrumStore(args.spectra_store)
            dedup_ext = True
            w1 = read_queries(DEFAULT_QUERIES)
            m2s = {int(r["mol_id"]): [int(x) for x in r["spectra"]] for r in w1.iter_rows(named=True)}
            needed_mids = {int(qid_to_mid[q]) for q in all_qids if q in qid_to_mid}
            if not needed_mids.issubset(m2s.keys()) and DEFAULT_EXTRA_MANIFEST.is_file():
                ex = pl.read_parquet(DEFAULT_EXTRA_MANIFEST, columns=["mol_id", "spectra"])
                for r in ex.iter_rows(named=True):
                    m2s.setdefault(int(r["mol_id"]), [int(x) for x in r["spectra"]])
            for q in all_qids:
                if q in qid_to_mid and int(qid_to_mid[q]) in m2s:
                    sids = m2s[int(qid_to_mid[q])]
                    q_info_by_id[q]["scan_ids"] = sids
                    recs, rmzs, esids = _scans_from_store(sstore, sids)
                    q_scans_map[q] = (recs, rmzs, [int(x) for x in esids])

        fold_map_single: dict[str, int] | None = None
        skel_map_single: dict[str, str] | None = None
        if val_fold >= 0:
            ik14_by_q = {q: str(q_info_by_id[q].get("truth_ik14") or q) for q in all_qids}
            skel_ov = {q: str(q_slate_meta[q]["skeleton_id"]) for q in all_qids if q in q_slate_meta and q_slate_meta[q].get("skeleton_id")}
            fold_ov = {q: int(q_info_by_id[q]["fold_id"]) for q in all_qids if int(q_info_by_id[q].get("fold_id", -1)) in (0, 1, 2, 3)}
            fold_map_single, skel_map_single = resolve_skeleton_folds(
                ik14_by_q,
                skel_override_by_qid=skel_ov if skel_ov else None,
                fold_override_by_qid=fold_ov if fold_ov else None,
                isomers_dir=Path(args.isomers_dir),
                n_folds=4,
            )

        _process_unit(
            df_all,
            q_scans_map,
            q_info_by_id,
            is_pretrain=False,
            part_name=None,
            fold_map=fold_map_single,
            skel_map=skel_map_single,
            dedup_scans_by_ext_sid=dedup_ext,
        )

    # Flush trailing buffers & save compact PackedSpectra.
    train_writer.flush()
    if val_writer is not None:
        val_writer.flush()

    packed_spectra = spec_acc.build()
    spectra_out_path = save_packed_spectra(packed_spectra, out_dir, fmt=str(args.spectra_format))

    # Verify strictly 0 owner / ik14 / skeleton overlap when --val-skeleton-fold is active!
    split_verification: dict[str, Any] = {"val_skeleton_fold": val_fold}
    if val_writer is not None:
        ov_owner = train_owners & val_owners
        ov_ik14 = train_truth_ik14s & val_truth_ik14s
        ov_skel = train_skels & val_skels
        split_verification.update(
            {
                "oof_split_mode": OOF_SPLIT_MODE,
                "n_train_bags": train_writer.n_bags,
                "n_val_bags": val_writer.n_bags,
                "n_train_owners": len(train_owners),
                "n_val_owners": len(val_owners),
                "n_train_truth_ik14": len(train_truth_ik14s),
                "n_val_truth_ik14": len(val_truth_ik14s),
                "n_train_skels": len(train_skels),
                "n_val_skels": len(val_skels),
                "owner_overlap": len(ov_owner),
                "ik14_overlap": len(ov_ik14),
                "skel_overlap": len(ov_skel),
            }
        )
        if ov_owner or ov_ik14 or ov_skel:
            raise AssertionError(
                f"Skeleton/owner disjointness violated! owner_overlap={len(ov_owner)}, "
                f"ik14_overlap={len(ov_ik14)}, skel_overlap={len(ov_skel)}"
            )

    # Write train_truth_ik14.txt (strictly train-split truths only!).
    ik14_txt_path = out_dir / "train_truth_ik14.txt"
    ik14_txt_path.write_text("\n".join(sorted(train_truth_ik14s)) + ("\n" if train_truth_ik14s else ""), encoding="utf-8")

    # Compute s_ret rank -> is_true AUROC audit & label-blind top-k truth retention rate.
    supported = total_bags_before_topk_truth_filter - total_absent_before_topk
    retention_rate = round(1.0 - total_dropped_truth_outside_topk / supported, 4) if supported else None
    sret_rank_audit = {
        "n_bags_audited": len(sret_bag_aurocs),
        "per_bag_sret_auroc": round(float(np.mean(sret_bag_aurocs)), 4) if sret_bag_aurocs else 0.5,
        "pooled_sret_pct_rank_auroc": (
            round(_binary_auroc(np.concatenate(sret_pooled_y), np.concatenate(sret_pooled_scores)), 4)
            if sret_pooled_y
            else 0.5
        ),
        "per_bag_slot_index_auroc": round(float(np.mean(pos_bag_aurocs)), 4) if pos_bag_aurocs else 0.5,
    }

    meta_out: dict[str, Any] = {
        "slates": str(slates_in),
        "panel_meta": str(panel_meta_path) if panel_meta_path is not None and panel_meta_path.is_file() else None,
        "mol_cache_root": str(args.mol_store) if args.mol_store is not None else None,
        "mol_store_root": str(mc.root),
        "is_pretrain_dir": is_pretrain_dir,
        "top_k": top_k,
        "label_blind_topk": True,
        "drop_missed_truth": drop_missed_truth,
        "n_bags_before_topk_truth_filter": total_bags_before_topk_truth_filter,
        "n_truth_absent_before_topk": total_absent_before_topk,
        "n_dropped_truth_outside_topk": total_dropped_truth_outside_topk,
        "n_truth_retained_after_topk": supported - total_dropped_truth_outside_topk,
        "topk_truth_retention_rate": retention_rate,
        "sret_rank_audit": sret_rank_audit,
        "cand_phys_extra_dim": CAND_PHYS_EXTRA_DIM,
        "ctx_dim": CTX_DIM_V33,
        "rule5_c3_np_likeness_zeroed": True,
        "spectra_path": str(spectra_out_path),
        "spectra_format": str(args.spectra_format),
        "n_packed_spectra": len(spec_acc),
        "adduct_vocab": list(adduct_vocab),
        "train_truth_ik14_path": str(ik14_txt_path),
        "n_train_truth_ik14": len(train_truth_ik14s),
        "n_bags_train": train_writer.n_bags,
        "n_bags_val": val_writer.n_bags if val_writer is not None else 0,
        "n_bags_total": train_writer.n_bags + (val_writer.n_bags if val_writer is not None else 0),
        "n_has_target_train": train_writer.n_has_target,
        "n_has_target_val": val_writer.n_has_target if val_writer is not None else 0,
        "n_cands_total": total_cands_emitted,
        "n_unique_smiles_cached": len(smi_to_mc),
        "n_skipped_no_scans": total_skipped_no_scans,
        "n_c3_leaked_rows_stripped": total_c3_leaked_rows,
        "n_c3_leaked_bags": total_c3_leaked_bags,
        "templates_store": str(args.templates_store) if args.templates_store is not None else None,
        "train_shards": [str(p) for p in train_writer.shard_paths],
        "val_shards": [str(p) for p in val_writer.shard_paths] if val_writer is not None else [],
        "split_verification": split_verification,
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(
        f"[build_joint_bags] DONE in {meta_out['wall_s']}s | bags={meta_out['n_bags_total']} "
        f"(train={meta_out['n_bags_train']}, val={meta_out['n_bags_val']}) | "
        f"spectra={meta_out['n_packed_spectra']} | c3_leaks_stripped={total_c3_leaked_rows} | "
        f"rss={meta_out['peak_rss_mb']}MB | out={out_dir}",
        flush=True,
    )
    return meta_out


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    convert_slates_to_joint_bags(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
