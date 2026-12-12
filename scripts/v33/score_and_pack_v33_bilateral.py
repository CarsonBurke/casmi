#!/usr/bin/env python3
"""Production GPU Scorer & Bilateral Slate-Union Packer for `E-v33-full` (`BilateralPairformerV33`).

Turns ANY slate parquet or sharded directory (`eval_1012_v13cond`, `eval_1012`, `extra_2148`,
`pretrain_slates_25k`, `pretrain_slates_80k`) into compact, sparse-indexed `.npz` (or `.pt`) packs
directly consumable by `scripts/v33/train_e_v33.py`.

Key Guarantees:
  1. **Zero-leak 2-fold OOF routing** (`--oof-mode oof2fold`): fail-closed verification that `foldA`
     excludes skeleton folds `{0,1}` and `foldB` excludes `{2,3}`, routing bags via canonical
     `casmi.oof_folds` (`skeleton_disjoint_v1`). On eval/test (`--oof-mode ensemble_mean`),
     computes the exact 2-fold ensemble mean across both folds.
  2. **Single-pass GPU scoring** per unique `(smiles, adduct)` via `score_bags_v33_single_pass`,
     strictly preserving per-candidate adducts (`cand_adducts`, NEVER overwriting with `[M+H]+`),
     extracting `cand_phys_feat (C, 16)`, per-scan observed scores + 6-ch posterior attribution +
     `r1+r2` WL 32-dim sketch, AND sparse predicted-fragment pools (`p_pred >= 1e-3`) for
     disagreement-ranked `P_pred_absent` tested against RAW pre-denoising peaks!
  3. **C3 `curated_missing` leak guard**: on any bag with `regime == "C3"` or `is_c3_query == True`,
     explicitly strips any `is_c3 == 0` candidate whose `ik14` or `metric_key` matches truth BEFORE
     scoring/packing.
  4. **Pure spectral-similarity template retrieval** (`--templates-store` + `--reflib-v2-dir`):
     retrieves top `M=8` templates across ALL non-excluded `reflib_v2` spectra (strict
     `eval_exclusions` on eval + same-`ik14`/mirror exclusion on pretrain; NO hardcoded `c1_share`
     or `|dM|` cutoff; optional `--min-abs-dm` ablation flag defaulting to `0.0`). Graceful empty
     fallback when `--templates-store` is omitted.
  5. **Optional `--context-parquet`, `--extra-gen-parquet`, and `--export-pass1-ll-parquet`**:
     enforces strict Rule-5 `np_likeness == 0` on `is_c3 == 1` in all cases; optionally exports
     lean `(query_id, metric_key, ll_fwd)` parquet for downstream CPU union-generator seeding.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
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
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.forward.peak_comparative import CAND_PHYS_DIM_V32, compute_spec2fp_bit_agreement  # noqa: E402
from casmi.forward.serve_scorer import (  # noqa: E402
    ServeScanRecord,
    load_native_forward_v5,
    normalize_adduct_alias,
)
from casmi.molstore import Heavy3CutMolStore, MolStore, mol_cache  # noqa: E402
from casmi.oof_folds import norm_ik14_bytes, oof_folds_for_skel_and_ik14, resolve_ik14_to_skel  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.structure import featurise  # noqa: E402
from casmi.v33.bilateral_packer import (  # noqa: E402
    ATTRIB_DIM,
    DEFAULT_MAX_ABSENT_PEAKS,
    DEFAULT_MAX_OBS_PEAKS,
    DEFAULT_MAX_TMPL_PEAKS,
    DEFAULT_N_TEMPLATES,
    DEFAULT_SKETCH_DIM,
    BilateralPackConfig,
    ScanPeaks,
    TemplateSpectrum,
    build_bilateral_peak_grid,
)
from casmi.v33.forward_scoring import (  # noqa: E402
    ReflibV10SketchStore,
    normalize_subset_sketch_np,
    pack_frag_comp_sketch,
    retrieve_top_templates_pure_sim,
    route_fold_to_group,
    save_v33_pack_npz,
    score_bags_v33_single_pass,
    verify_oof_ckpt_excluded_folds,
)

DATA = _DATA_ROOT / "data"
DEFAULT_QUERIES = DATA / "splits/queries.parquet"
DEFAULT_EXTRA_MANIFEST = DATA / "tmp/set_attn_v3_extra_20261210/extra_queries.parquet"

CTX_DIM_V33: int = 24


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# ---------------------------------------------------------------------------
# 1. C3 `curated_missing` Leak Guard + Extra-Gen Merge + Adduct Extraction
# ---------------------------------------------------------------------------


def strip_c3_curated_missing_leaks(
    df: pl.DataFrame,
    q_info_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Strip any DB (`is_c3 == 0`) candidate whose `ik14` or `metric_key` matches truth on a C3 bag.

    Guards against the 43 `curated_missing` C3-regime leaked rows found in `pretrain_slates_20261211`.
    """
    if df.height == 0 or "is_c3" not in df.columns:
        return df, {"n_c3_leaked_rows_stripped": 0, "n_c3_leaked_bags": 0}

    has_ik14 = "ik14" in df.columns
    has_is_c3_q = "is_c3_query" in df.columns
    has_is_true = "is_true" in df.columns
    qids = df["query_id"].to_list()
    mks = df["metric_key"].to_list()
    iks = df["ik14"].to_list() if has_ik14 else [None] * df.height
    is_c3_arr = df["is_c3"].fill_null(0).to_numpy().astype(np.int64)
    is_c3_q_arr = df["is_c3_query"].fill_null(0).to_numpy().astype(np.int64) if has_is_c3_q else None
    is_true_arr = df["is_true"].fill_null(0).to_numpy().astype(np.int64) if has_is_true else None

    # Gather truth keys per C3 query from both q_info metadata and any is_true==1 rows.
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
                s = str(iks[i]).strip().upper()
                ks.add(s[:14])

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
    """Merge union-generator negatives into base slate BEFORE scoring (deduplicating on `(query_id, metric_key)`)."""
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
    # Align columns cleanly (preserve base schema + any new columns from extra).
    base_cols = list(base_df.columns)
    extra_cols = list(sub.columns)
    all_cols = base_cols + [c for c in extra_cols if c not in base_cols]
    b_exprs = [pl.lit(None).cast(sub.schema[c]).alias(c) for c in all_cols if c not in base_df.columns]
    e_exprs = [pl.lit(None).cast(base_df.schema[c]).alias(c) for c in all_cols if c not in sub.columns]
    b_aligned = base_df.with_columns(b_exprs).select(all_cols) if b_exprs else base_df.select(all_cols)
    e_aligned = sub.with_columns(e_exprs).select(all_cols) if e_exprs else sub.select(all_cols)
    # Cast compatible numeric types cleanly via diagonal_relaxed concat, keeping base rows first.
    merged = pl.concat([b_aligned, e_aligned], how="diagonal_relaxed")
    return merged.unique(subset=["query_id", "metric_key"], keep="first", maintain_order=True)


def extract_cand_adducts_from_df(df: pl.DataFrame) -> list[str | None] | None:
    """Preserve per-candidate adducts (`hyp_adduct` when `is_alt_precursor_hyp != 0`, or `cand_adduct`)."""
    cols = set(df.columns)
    if "is_alt_precursor_hyp" in cols and "hyp_adduct" in cols:
        out: list[str | None] = []
        any_alt = False
        for ia, ha in zip(df["is_alt_precursor_hyp"].to_list(), df["hyp_adduct"].to_list(), strict=True):
            if int(ia or 0) != 0 and ha:
                out.append(str(ha))
                any_alt = True
            else:
                out.append(None)
        return out if any_alt else None
    if "cand_adduct" in cols:
        vals = [str(a) if a else None for a in df["cand_adduct"].to_list()]
        return vals if any(v is not None for v in vals) else None
    return None


# ---------------------------------------------------------------------------
# 2. Exact `cand_phys_feat (C, 16)` & Rule-5-Clean `ctx_feat (C, 24)` Builders
# ---------------------------------------------------------------------------


def _col_f32(g: pl.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name not in g.columns:
        return np.full(g.height, float(default), dtype=np.float32)
    arr = g[name].cast(pl.Float64, strict=False).fill_null(float(default)).to_numpy().astype(np.float32)
    return np.nan_to_num(arr, nan=float(default), posinf=float(default), neginf=float(default))


def build_cand_phys_feat_16(
    g: pl.DataFrame,
    *,
    fwd_ll_obs: np.ndarray,
    fwd_unmatched_mass: np.ndarray,
    fwd_smooth_log_m: np.ndarray,
    s2fp_prob: np.ndarray | None = None,
    cand_fp_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact 16-dim `cand_phys_feat` matching `CAND_PHYS_DIM_V32` bit-for-bit."""
    C = g.height
    out = np.zeros((C, CAND_PHYS_DIM_V32), dtype=np.float32)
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
    c1_nm = _col_f32(g, "c1_n_matched", 0.0) if "c1_n_matched" in g.columns else _col_f32(g, "c1_n_matched_peaks", 0.0)
    out[:, 12] = np.log1p(np.maximum(c1_nm, 0.0)) / 4.0
    out[:, 13] = np.nan_to_num(np.asarray(fwd_ll_obs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-30.0)
    out[:, 14] = np.nan_to_num(np.asarray(fwd_unmatched_mass, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    out[:, 15] = np.nan_to_num(np.asarray(fwd_smooth_log_m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-30.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_ctx_feat_24(g: pl.DataFrame) -> np.ndarray:
    """Build exact 24-dim `ctx_feat` aligned with `BilateralPairformerConfig` + strict Rule-5 enforcement.

    Exact column indices (matching `scripts/v33/train_e_v33.py` defaults):
      - `0`: `is_c3` (`is_c3_col_idx = 0`)
      - `1`: `np_likeness` STRICTLY forced to `0.0` whenever `is_c3 == 1` (`np_likeness_col_idx = 1`)
      - `2..5` (`prior_clear_col_indices = (2, 3, 4, 5)`): DB membership / curated flags:
        `in_coconut`, `in_lotus`, `in_coconut_or_lotus`, `log1p(n_curated_dbs)` (DB-only)
      - `6..11`: DB-only popularity/occurrence priors: `in_pubchem`, `log1p(pc_lit)`, `log1p(synonyms)`,
        `log1p(n_cids)`, `log1p(organism_count)`, `log1p(patents)`
      - `12..17`: Continuous C1 library match context: `c1_sim_max`, `c1_frag_max`, `log1p(c1_n_matched)/4`,
        `c1_log_lr`, `log1p(c1_lib_n)/4`, `log1p(c1_isomer_density)/4`
      - `18..22`: C3 generator provenance indicators & seed sim: `in_isorefine`, `in_analog_delta_m`,
        `in_brics`, `log1p(in_move_regio + in_beam2step + in_guided)`, `c3_seed_sim`
      - `23`: Precursor hypothesis indicator (`is_alt_precursor_hyp` or `hyp_log_prior`)
    """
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

    # Final defensive Rule-5 assertion
    ctx[is_c3 > 0.5, 1] = 0.0
    return np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 3. Core Bilateral Bag Packer from Single-Pass (or 2-Fold Ensemble) Outputs
# ---------------------------------------------------------------------------


def _build_cand_spos_index(pp: Mapping[str, Any]) -> dict[tuple[int, int], int]:
    """Map `(cand_idx, scan_pos) -> instance_idx` for O(1) per-scan bilateral assembly."""
    ic = pp["inst_cand"]
    isp = pp["inst_spos"]
    return {(int(c), int(sp)): ii for ii, (c, sp) in enumerate(zip(ic.tolist(), isp.tolist(), strict=True))}


def pack_scored_bags_bilateral(
    df_bags: pl.DataFrame,
    *,
    q_to_qi: Mapping[str, int],
    pair_to_cidx: Mapping[tuple[str, str], int],
    scored_passes: Sequence[tuple[np.ndarray, Mapping[str, Any]]],
    q_raw_scans: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    q_templates: Mapping[str, Sequence[TemplateSpectrum]] | None = None,
    q_info_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    s2fp_by_qid_or_mid: Mapping[Any, np.ndarray] | None = None,
    fp_u8_by_smi: Mapping[str, np.ndarray] | None = None,
    pack_cfg: BilateralPackConfig | None = None,
    adduct_vocab_map: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Pack scored bags into complete v33 bilateral dicts using `build_bilateral_peak_grid`.

    `scored_passes` has length 1 (single / OOF fold) or length 2 (`ensemble_mean` of foldA + foldB);
    when length 2, averages `ll_fwd`, absence scalars, per-peak scores, 6-ch attribution, sketches,
    and performs exact probability-weighted Bayesian mixture over both folds' predicted-absent pools!
    """
    assert len(scored_passes) >= 1
    cfg = pack_cfg if pack_cfg is not None else BilateralPackConfig()
    n_passes = len(scored_passes)
    w_pass = 1.0 / float(n_passes)
    ad_map = adduct_vocab_map or {}
    inv_dom_map = {k: v for k, v in DOMAIN_INDEX.items()}

    cs_maps = [_build_cand_spos_index(st["per_peak"]) for _, st in scored_passes]
    ref_pp = scored_passes[0][1]["per_peak"]
    packed_sp0 = ref_pp["packed_sp"]
    q_valid_sids0 = ref_pp["q_valid_sids"]
    q_kept_scans0 = ref_pp["q_kept_scans"]

    bags: list[dict[str, Any]] = []
    for (qid_raw,), g_raw in df_bags.group_by("query_id", maintain_order=True):
        qid = str(qid_raw)
        if qid not in q_to_qi:
            continue
        qi = int(q_to_qi[qid])
        g = g_raw.sort("metric_key")
        mks = [str(m) for m in g["metric_key"].to_list()]
        smis = [str(s or "") for s in g["smiles"].to_list()]
        forms = [str(f or "") for f in g["formula"].to_list()]
        C = len(mks)
        if C == 0:
            continue

        cidxs = np.fromiter((int(pair_to_cidx[(qid, mk)]) for mk in mks), dtype=np.int64, count=C)
        fmap: dict[str, int] = {}
        fids = np.fromiter((fmap.setdefault(f, len(fmap)) for f in forms), dtype=np.int64, count=C)

        # Average candidate-level ll_fwd & absence scalars across passes (1 pass for OOF, 2 for ensemble).
        ll_fwd_c = np.zeros(C, dtype=np.float64)
        ll_obs_c = np.zeros(C, dtype=np.float64)
        unm_c = np.zeros(C, dtype=np.float64)
        slm_c = np.zeros(C, dtype=np.float64)
        cand_valid = np.ones(C, dtype=np.bool_)
        for ll_all, st in scored_passes:
            pp = st["per_peak"]
            ll_i = ll_all[cidxs]
            cand_valid &= np.isfinite(ll_i)
            ll_fwd_c += w_pass * np.nan_to_num(ll_i, nan=-30.0, posinf=0.0, neginf=-30.0)
            ll_obs_c += w_pass * pp["cand_ll_obs"][cidxs]
            unm_c += w_pass * pp["cand_unmatched_mass"][cidxs]
            slm_c += w_pass * pp["cand_smooth_log_m"][cidxs]

        # Build unmerged multi-scan ScanPeaks list for this bag.
        sids_q = q_valid_sids0[qi]
        kept_scans_q = q_kept_scans0[qi]
        raw_scans_q = q_raw_scans.get(qid) if q_raw_scans is not None else None
        scans_v33: list[ScanPeaks] = []

        for spos in range(len(sids_q)):
            sid0 = int(sids_q[spos])
            sp0, sp1 = int(packed_sp0.off[sid0]), int(packed_sp0.off[sid0 + 1])
            P_s = sp1 - sp0
            if P_s <= 0:
                continue
            mz_s = np.asarray(packed_sp0.mz[sp0:sp1], dtype=np.float64)
            in_s = np.asarray(packed_sp0.w[sp0:sp1], dtype=np.float32)
            pmz_s = float(packed_sp0.precursor_mz[sid0])
            ce_arr_s = np.asarray(packed_sp0.ce[sid0], dtype=np.float32).reshape(-1)
            fin_ce = [float(x) for x in ce_arr_s if math.isfinite(float(x)) and float(x) > 0.0]
            has_ce_s = len(fin_ce) > 0
            ce_norm_s = float(np.clip(np.mean(fin_ce) / 100.0, 0.0, 2.0)) if has_ce_s else 0.0
            ad_id_s = int(packed_sp0.adduct_id[sid0])
            inst_id_s = int(packed_sp0.domain_id[sid0])

            # Raw peaks & denoiser-suppressed peaks for exact physical absence check!
            raw_mz_s: np.ndarray | None = None
            raw_in_s: np.ndarray | None = None
            if raw_scans_q is not None and spos < len(raw_scans_q):
                raw_mz_s = np.asarray(raw_scans_q[spos][0], dtype=np.float64)
                raw_in_s = np.asarray(raw_scans_q[spos][1], dtype=np.float32)
            elif spos < len(kept_scans_q):
                raw_mz_s = np.asarray(kept_scans_q[spos].mz, dtype=np.float64)
                raw_in_s = np.asarray(kept_scans_q[spos].intensity, dtype=np.float32)

            obs_ll = np.zeros((C, P_s), dtype=np.float32)
            obs_exp = np.zeros((C, P_s), dtype=np.float32)
            obs_llr = np.zeros((C, P_s), dtype=np.float32)
            obs_mat = np.zeros((C, P_s), dtype=np.float32)
            obs_pp = np.zeros((C, P_s), dtype=np.float32)
            obs_attr = np.zeros((C, P_s, ATTRIB_DIM), dtype=np.float32)
            obs_f32 = np.zeros((C, P_s, 32), dtype=np.float32)
            obs_c32 = np.zeros((C, P_s, 32), dtype=np.float32)
            keep_mask_scan = np.ones(P_s, dtype=np.bool_)

            pred_rag_mz: list[list[np.ndarray]] = [[] for _ in range(C)]
            pred_rag_p: list[list[np.ndarray]] = [[] for _ in range(C)]
            pred_rag_attr: list[list[np.ndarray]] = [[] for _ in range(C)]
            pred_rag_sk: list[list[np.ndarray]] = [[] for _ in range(C)]

            for pi, (_, st) in enumerate(scored_passes):
                pp = st["per_peak"]
                cs_map = cs_maps[pi]
                pk_off = pp["inst_pk_off"]
                p_ll = pp["peak_ll"]
                p_exp = pp["peak_explained"]
                p_llr = pp["peak_llr"]
                p_mat = pp["peak_matched"]
                p_pp = pp["peak_p_pred"]
                p_attr = pp["peak_attrib"]
                p_fsk = pp["peak_frag_sk"]
                p_csk = pp["peak_comp_sk"]
                p_keep = pp["peak_keep"]
                psparse = pp.get("pred_sparse")

                for loc_c, ci_global in enumerate(cidxs.tolist()):
                    ii = cs_map.get((ci_global, spos))
                    if ii is None:
                        continue
                    pa, pb = int(pk_off[ii]), int(pk_off[ii + 1])
                    if (pb - pa) == P_s:
                        obs_ll[loc_c] += w_pass * p_ll[pa:pb]
                        obs_exp[loc_c] += w_pass * p_exp[pa:pb]
                        obs_llr[loc_c] += w_pass * p_llr[pa:pb]
                        obs_mat[loc_c] = np.maximum(obs_mat[loc_c], p_mat[pa:pb].astype(np.float32))
                        if p_pp is not None:
                            obs_pp[loc_c] += w_pass * p_pp[pa:pb]
                        if p_attr is not None:
                            obs_attr[loc_c] += w_pass * p_attr[pa:pb].astype(np.float32)
                        if p_fsk is not None:
                            obs_f32[loc_c] += w_pass * p_fsk[pa:pb].astype(np.float32)
                        if p_csk is not None:
                            obs_c32[loc_c] += w_pass * p_csk[pa:pb].astype(np.float32)
                        if pi == 0 and loc_c == 0 and p_keep is not None:
                            keep_mask_scan = p_keep[pa:pb].copy()

                    if psparse is not None:
                        pr0, pr1 = int(psparse["pred_off"][ii]), int(psparse["pred_off"][ii + 1])
                        if pr1 > pr0:
                            pred_rag_mz[loc_c].append(psparse["pred_mz"][pr0:pr1])
                            pred_rag_p[loc_c].append(psparse["pred_p"][pr0:pr1] * w_pass)
                            pred_rag_attr[loc_c].append(psparse["pred_attrib"][pr0:pr1].astype(np.float32))
                            if psparse["pred_frag_sk"] is not None and psparse["pred_comp_sk"] is not None:
                                sk_p = pack_frag_comp_sketch(
                                    psparse["pred_frag_sk"][pr0:pr1],
                                    psparse["pred_comp_sk"][pr0:pr1],
                                    sketch_dim=cfg.sketch_dim,
                                )
                                pred_rag_sk[loc_c].append(sk_p)
                            else:
                                pred_rag_sk[loc_c].append(np.zeros((pr1 - pr0, cfg.sketch_dim), dtype=np.float32))

            if n_passes > 1:
                obs_f32 = normalize_subset_sketch_np(obs_f32)
                obs_c32 = normalize_subset_sketch_np(obs_c32)
            obs_sketch = pack_frag_comp_sketch(obs_f32, obs_c32, sketch_dim=cfg.sketch_dim)

            sup_mz = mz_s[~keep_mask_scan] if np.any(~keep_mask_scan) else None
            # Keep denoised peaks in P_obs while keeping raw_mz_s + sup_mz for exact physical absence testing!
            if np.any(keep_mask_scan) and not np.all(keep_mask_scan):
                km = keep_mask_scan
                mz_obs = mz_s[km]
                in_obs = in_s[km]
                obs_ll = obs_ll[:, km]
                obs_exp = obs_exp[:, km]
                obs_llr = obs_llr[:, km]
                obs_mat = obs_mat[:, km]
                obs_pp = obs_pp[:, km]
                obs_attr = obs_attr[:, km, :]
                obs_sketch = obs_sketch[:, km, :]
            else:
                mz_obs = mz_s
                in_obs = in_s

            rag_mz_out = [np.concatenate(x) if x else np.zeros(0, dtype=np.float32) for x in pred_rag_mz]
            rag_p_out = [np.concatenate(x) if x else np.zeros(0, dtype=np.float32) for x in pred_rag_p]
            rag_attr_out = [np.concatenate(x, axis=0) if x else np.zeros((0, ATTRIB_DIM), dtype=np.float32) for x in pred_rag_attr]
            rag_sk_out = [np.concatenate(x, axis=0) if x else np.zeros((0, cfg.sketch_dim), dtype=np.float32) for x in pred_rag_sk]

            scans_v33.append(
                ScanPeaks(
                    mz=mz_obs,
                    intensity=in_obs,
                    precursor_mz=pmz_s,
                    obs_peak_ll=obs_ll,
                    obs_peak_explained=obs_exp,
                    obs_peak_llr=obs_llr,
                    obs_peak_matched=obs_mat,
                    obs_p_pred=obs_pp,
                    ce_norm=ce_norm_s,
                    has_ce=has_ce_s,
                    adduct_id=ad_id_s,
                    instrument_id=inst_id_s,
                    obs_attrib=obs_attr,
                    obs_sketch=obs_sketch,
                    raw_mz=raw_mz_s,
                    raw_intensity=raw_in_s,
                    suppressed_mz=sup_mz,
                    scan_id=spos,
                    pred_ragged_mz=rag_mz_out,
                    pred_ragged_p=rag_p_out,
                    pred_ragged_attrib=rag_attr_out,
                    pred_ragged_sketch=rag_sk_out,
                )
            )

        # Candidate physics (16d) and Rule-5-sanitized context (24d)
        qmeta = q_info_by_id.get(qid, {}) if q_info_by_id is not None else {}
        mol_id_q = int(qmeta.get("mol_id", qmeta.get("owner_id", g["mol_id"][0] if "mol_id" in g.columns else -1)))
        s2_p = None
        if s2fp_by_qid_or_mid is not None:
            s2_p = s2fp_by_qid_or_mid.get(qid, s2fp_by_qid_or_mid.get(mol_id_q))
        cand_fp_u8 = None
        if s2_p is not None and fp_u8_by_smi is not None:
            cand_fp_u8 = np.zeros((C, 256), dtype=np.uint8)
            for ci_loc, sm in enumerate(smis):
                fp_v = fp_u8_by_smi.get(sm)
                if fp_v is not None:
                    cand_fp_u8[ci_loc] = fp_v

        cand_phys = build_cand_phys_feat_16(
            g,
            fwd_ll_obs=ll_obs_c,
            fwd_unmatched_mass=unm_c,
            fwd_smooth_log_m=slm_c,
            s2fp_prob=s2_p,
            cand_fp_u8=cand_fp_u8,
        )
        ctx_feat = build_ctx_feat_24(g)
        is_gen = ctx_feat[:, 0] > 0.5

        is_true_arr = g["is_true"].fill_null(0).to_numpy().astype(np.int64) if "is_true" in g.columns else np.zeros(C, dtype=np.int64)
        tpos = np.flatnonzero(is_true_arr == 1)
        target_idx = int(tpos[0]) if len(tpos) > 0 else -1

        tmpls = q_templates.get(qid) if q_templates is not None else None
        bag = build_bilateral_peak_grid(
            scans_v33,
            ll_fwd=ll_fwd_c.astype(np.float32),
            cand_valid=cand_valid,
            formula_ids=fids,
            cand_phys_feat=cand_phys,
            ctx_feat=ctx_feat,
            is_gen=is_gen,
            templates=tmpls,
            target=target_idx,
            cfg=cfg,
        )
        bag["query_id"] = qid
        bag["mol_id"] = mol_id_q
        bag["family_id"] = str(qmeta.get("family_id", qid))
        bag["fold_id"] = int(qmeta.get("fold_id", -1))
        bag["regime"] = str(qmeta.get("regime", ""))
        bag["sample_weight"] = float(qmeta.get("sample_weight", 1.0))
        bag["metric_keys"] = mks
        bags.append(bag)

    return bags


# ---------------------------------------------------------------------------
# 4. Template Retrieval Helper (Pure Spectral Similarity, Strict Leak Exclusions)
# ---------------------------------------------------------------------------


def retrieve_templates_for_queries(
    qids: Sequence[str],
    q_scans_map: Mapping[str, list[ServeScanRecord]],
    q_info_by_id: Mapping[str, Mapping[str, Any]],
    *,
    reflib: Any,
    sketch_store: ReflibV10SketchStore,
    max_templates: int = DEFAULT_N_TEMPLATES,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    min_abs_dm: float = 0.0,
    is_pretrain: bool = False,
    allow_missing_truth: bool = False,
) -> dict[str, list[TemplateSpectrum]]:
    """Retrieve top-M templates per query via pure spectral similarity with strict leak exclusions."""
    from casmi.retrieval.reflib_v2 import Scan as RefScan

    out: dict[str, list[TemplateSpectrum]] = {}
    reflib_ik14_set: set[bytes] | None = None
    mol_ik14_arr = getattr(reflib, "mol_ik14", None)
    if mol_ik14_arr is not None:
        reflib_ik14_set = set()
        for raw_ik in np.asarray(mol_ik14_arr).tolist():
            if isinstance(raw_ik, (bytes, bytearray, np.bytes_)):
                b = bytes(raw_ik).rstrip(b"\x00").strip().upper()[:14]
            else:
                b = str(raw_ik).strip().upper()[:14].encode("ascii", errors="ignore")
            if b:
                reflib_ik14_set.add(b)

    for qid in qids:
        scans = q_scans_map.get(qid, [])
        if not scans:
            continue
        r_scans = [
            RefScan(
                mz=s.mz,
                intensity=s.intensity,
                precursor_mz=float(s.precursor_mz),
                is_neg=normalize_adduct_alias(s.adduct).endswith("-"),
            )
            for s in scans
        ]
        qinfo = q_info_by_id.get(qid, {})
        truth_ik14_raw = qinfo.get("truth_ik14")
        truth_ik14_s = str(truth_ik14_raw).strip() if truth_ik14_raw is not None else ""
        truth_keys: list[str] = []
        for tk in ("truth_key", "truth_ik14"):
            v = qinfo.get(tk)
            if v is not None and str(v).strip():
                truth_keys.append(str(v).strip())
        for al in qinfo.get("truth_aliases") or ():
            if al is not None and str(al).strip():
                truth_keys.append(str(al).strip())
        if not allow_missing_truth:
            if not truth_keys or not truth_ik14_s:
                raise RuntimeError(
                    f"FAIL-CLOSED: cannot resolve truth_key/truth_ik14 for query_id={qid!r} "
                    f"(truth_ik14={truth_ik14_s!r}, truth_keys={truth_keys!r}) during reflib_v2 template exclusion! "
                    "Provide authoritative panel_meta.json / truth metadata."
                )
            if reflib_ik14_set is not None and hasattr(reflib, "key_id"):
                tik_b = truth_ik14_s.upper()[:14].encode("ascii", errors="ignore")
                if tik_b in reflib_ik14_set:
                    resolved_ids = [reflib.key_id(tk) for tk in truth_keys]
                    if all(rid is None for rid in resolved_ids):
                        raise RuntimeError(
                            f"FAIL-CLOSED: query_id={qid!r} truth_ik14={truth_ik14_s!r} IS present in "
                            f"reflib.mol_ik14, but reflib.key_id() returned None for all truth_keys={truth_keys!r}! "
                            "Refusing to run template retrieval with broken key exclusion."
                        )
        own_rows = qinfo.get("scan_ids") or ()
        # Strict exclusions: on pretrain ALWAYS withhold truth structure (same-ik14 + mirrors + own scans);
        # on eval, follow exact eval_exclusions (withhold_structure on C2/C3, mirrors/copies on C1).
        withhold = True if is_pretrain else (not bool(qinfo.get("is_c1", False)))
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
            min_abs_dm=min_abs_dm,
        )
        q_pmz = float(scans[0].precursor_mz)
        t_list: list[TemplateSpectrum] = []
        for h in hits:
            ts = sketch_store.get_template_spectrum(
                int(h["spec"]),
                precursor_mz=float(h["precursor_mz"]),
                sim=float(h["sim"]),
                query_pmz=q_pmz,
                sketch_dim=sketch_dim,
            )
            if ts is not None:
                t_list.append(ts)
        if t_list:
            out[qid] = t_list
    return out


# ---------------------------------------------------------------------------
# 5. Slate / Query Loading, OOF Fold Resolution, and Multi-Shard Orchestration
# ---------------------------------------------------------------------------


def _scans_from_store(store: SpectrumStore, spec_ids: Sequence[int]) -> list[ServeScanRecord]:
    ad_names = store.adducts.names
    inv_dom = {v: k for k, v in DOMAIN_INDEX.items()}
    out: list[ServeScanRecord] = []
    for sid in spec_ids:
        s = int(sid)
        aid = int(store.adduct_id[s])
        if aid < 0 or aid >= len(ad_names):
            continue
        mz, it = store.peaks(s)
        ce_raw = np.asarray(store.ce[s], dtype=np.float32).reshape(-1)
        ce_vals = tuple(float(x) for x in ce_raw if np.isfinite(x) and float(x) > 0.0)
        dom_s = inv_dom.get(int(store.domain_id[s]), "timstof")
        out.append(
            ServeScanRecord(
                mz=np.asarray(mz, dtype=np.float64),
                intensity=np.asarray(it, dtype=np.float32),
                precursor_mz=float(store.precursor_mz[s]),
                adduct=str(ad_names[aid]),
                ce=ce_vals,
                domain=dom_s,
                base_peak_intensity=0.0,
            )
        )
    return out


def _scans_from_pretrain_query_row(q: Mapping[str, Any]) -> tuple[list[ServeScanRecord], list[tuple[np.ndarray, np.ndarray]]]:
    use_clean = ("scan_clean_mzs" in q) and (q["scan_clean_mzs"] is not None)
    obs_mzs = q["scan_clean_mzs"] if use_clean else q["scan_raw_mzs"]
    obs_ints = q["scan_clean_ints"] if use_clean else q["scan_raw_ints"]
    raw_mzs = q["scan_raw_mzs"]
    raw_ints = q["scan_raw_ints"]
    scans: list[ServeScanRecord] = []
    raw_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for mz, it, rmz, rit, pmz, ad, ce, dom in zip(
        obs_mzs, obs_ints, raw_mzs, raw_ints,
        q["scan_precursor_mz"], q["scan_adduct"], q["scan_ce"], q["scan_instrument"],
        strict=True,
    ):
        if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
            continue
        ce_vals = tuple(float(x) for x in (ce or ()) if x is not None and math.isfinite(float(x)) and float(x) > 0.0)
        scans.append(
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
        raw_pairs.append((np.asarray(rmz, dtype=np.float64), np.asarray(rit, dtype=np.float32)))
    return scans, raw_pairs


def resolve_bag_oof_folds(
    qids: Sequence[str],
    q_info_by_id: Mapping[str, Mapping[str, Any]],
    *,
    isomers_dir: Path = DATA / "e2s/isomers",
) -> dict[str, int]:
    """Resolve canonical 4-fold `skeleton_disjoint_v1` fold IDs for every bag."""
    out: dict[str, int] = {}
    need_resolve: list[str] = []
    need_ik14: list[bytes] = []
    for q in qids:
        qi = q_info_by_id.get(q, {})
        f = qi.get("fold_id")
        if f is not None and int(f) in (0, 1, 2, 3):
            out[q] = int(f)
        else:
            need_resolve.append(q)
            tk = qi.get("truth_ik14") or qi.get("truth_key") or q
            need_ik14.append(norm_ik14_bytes(str(tk)))
    if need_resolve:
        ik_arr = np.array(need_ik14, dtype="S14")
        try:
            sk_arr = resolve_ik14_to_skel([ik_arr], isomers_dir=isomers_dir)[0]
        except FileNotFoundError:
            sk_arr = None
        fids = oof_folds_for_skel_and_ik14(ik_arr, sk_arr, 4)
        for q, f in zip(need_resolve, fids.tolist(), strict=True):
            out[q] = int(f)
    return out


def _join_optional_table(df: pl.DataFrame, table_path: Path, part_name: str | None = None) -> pl.DataFrame:
    """Left-join an optional parquet file or matching shard from a directory on `(query_id, metric_key)`."""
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
    # Drop overlapping columns from df that aux explicitly provides (except keys and is_true/is_c3/smiles/formula).
    protected = {"query_id", "metric_key", "mol_id", "smiles", "formula", "is_true", "is_c3", "ik14"}
    aux_new = [c for c in aux.columns if c not in protected]
    drop_from_df = [c for c in aux_new if c in df.columns]
    base = df.drop(drop_from_df) if drop_from_df else df
    return base.join(aux.select(["query_id", "metric_key", *aux_new]), on=["query_id", "metric_key"], how="left")


def _select_topk_by_sret(df: pl.DataFrame, top_k: int) -> pl.DataFrame:
    if top_k <= 0 or "s_ret" not in df.columns:
        return df.unique(subset=["query_id", "metric_key"], keep="first")
    return (
        df.unique(subset=["query_id", "metric_key"], keep="first")
        .with_columns(pl.col("s_ret").cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).alias("_s1"))
        .sort(["query_id", "_s1", "metric_key"], descending=[False, True, False])
        .group_by("query_id", maintain_order=True)
        .head(int(top_k))
        .drop("_s1")
    )


def _save_shard_bags(out_path: Path, bags: Sequence[Mapping[str, Any]], out_format: str) -> None:
    if out_format == "npz":
        save_v33_pack_npz(out_path, bags)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        torch.save(list(bags), tmp, _use_new_zipfile_serialization=False)
        os.replace(tmp, out_path)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score & pack v33 bilateral `.npz` packs with Forward-v10 2-fold OOF")
    ap.add_argument("--slates", type=Path, required=True, help="Slate parquet file or pretrain dir (containing slates/ & queries/)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for packed `.npz`/`.pt` shards")
    ap.add_argument("--foldA-ckpt", type=Path, required=True, help="Forward-v10 foldA ckpt (excludes folds 0,1) or single ckpt")
    ap.add_argument("--foldB-ckpt", type=Path, default=None, help="Forward-v10 foldB ckpt (excludes folds 2,3)")
    ap.add_argument("--oof-mode", choices=("oof2fold", "ensemble_mean", "single"), default="oof2fold")
    ap.add_argument("--panel-meta", type=Path, default=None, help="Optional panel_meta.json (auto-detected next to --slates)")
    ap.add_argument("--queries-parquet", type=Path, default=None, help="Optional queries parquet/dir (auto-detected)")
    ap.add_argument("--context-parquet", type=Path, default=None, help="Optional colleague context-token parquet or dir")
    ap.add_argument("--c1-dir", type=Path, default=None, help="Optional separate C1 feature parquet or dir")
    ap.add_argument("--extra-gen-parquet", type=Path, default=None, help="Optional colleague union-generator negatives parquet or dir")
    ap.add_argument("--templates-store", type=Path, default=None, help="Optional reflib_v2 sketch store dir (`data/cache/reflib_v2_v10_sketches`)")
    ap.add_argument("--reflib-v2-dir", type=Path, default=DATA / "reflib_v2", help="Path to `data/reflib_v2` (used with --templates-store)")
    ap.add_argument("--min-abs-dm", type=float, default=0.0, help="Optional ablation cutoff on |dM| for template retrieval (default 0.0 = pure sim)")
    ap.add_argument("--spec2fp-cache", type=Path, default=None, help="Optional spec2fp_query_cache.npz for cand_phys_feat[2..7]")
    ap.add_argument("--fp-cache", type=Path, default=None, help="Optional fp_cache.npz (2048-bit Morgan2) for cand_phys_feat[2..7]")
    ap.add_argument("--export-pass1-ll-parquet", type=Path, default=None, help="Optional lean `(query_id, metric_key, ll_fwd)` parquet output")

    ap.add_argument("--top-k", type=int, default=0, help="Optional Stage-1 top-K cap by s_ret (0 = full slate, 128 for pretrain)")
    ap.add_argument("--max-obs-peaks", type=int, default=DEFAULT_MAX_OBS_PEAKS)
    ap.add_argument("--max-absent-peaks", type=int, default=DEFAULT_MAX_ABSENT_PEAKS)
    ap.add_argument("--max-peaks-score", type=int, default=128)
    ap.add_argument("--max-templates", type=int, default=DEFAULT_N_TEMPLATES)
    ap.add_argument("--max-tmpl-peaks", type=int, default=DEFAULT_MAX_TMPL_PEAKS)
    ap.add_argument("--sketch-dim", type=int, default=DEFAULT_SKETCH_DIM)
    ap.add_argument("--min-p-pred", type=float, default=1e-3)
    ap.add_argument("--top-k-pred", type=int, default=48)
    ap.add_argument("--chunk-queries", type=int, default=480, help="Queries per output shard when --slates is a single parquet")
    ap.add_argument("--super-batch-parts", type=int, default=4, help="Pretrain parts scored per GPU super-batch")
    ap.add_argument("--pair-budget", type=int, default=None)
    ap.add_argument("--out-format", choices=("npz", "pt"), default="npz")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-domain-em", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-oof-check", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        use_expandable_segments()
    workers = args.workers if args.workers > 0 else max(1, min(compile_cache.grant(), 8))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.oof_mode in ("oof2fold", "ensemble_mean") and args.foldB_ckpt is None:
        raise ValueError(f"--oof-mode {args.oof_mode} requires --foldB-ckpt")
    if args.oof_mode == "oof2fold" and not args.skip_oof_check:
        verify_oof_ckpt_excluded_folds(args.foldA_ckpt, {0, 1})
        verify_oof_ckpt_excluded_folds(args.foldB_ckpt, {2, 3})

    pack_cfg = BilateralPackConfig(
        max_obs_peaks=int(args.max_obs_peaks),
        max_absent_peaks=int(args.max_absent_peaks),
        max_templates=int(args.max_templates),
        max_tmpl_peaks=int(args.max_tmpl_peaks),
        sketch_dim=int(args.sketch_dim),
    )

    # Optional templates store + reflib_v2 (graceful fallback when omitted!)
    sketch_store: ReflibV10SketchStore | None = None
    reflib = None
    if args.templates_store is not None and args.templates_store.is_dir():
        from casmi.retrieval.reflib_v2 import Reflib

        sketch_store = ReflibV10SketchStore(args.templates_store)
        reflib = Reflib(args.reflib_v2_dir)
        print(f"[v33_pack] Loaded templates store={args.templates_store} (n_spec={sketch_store.n_spectra})", flush=True)
    else:
        print("[v33_pack] --templates-store omitted/absent -> emitting clean empty template arrays (tmpl_valid=False)", flush=True)

    # Optional Spec2FP + FP cache for cand_phys_feat[2..7]
    s2fp_map: dict[Any, np.ndarray] | None = None
    fp_u8_map: dict[str, np.ndarray] | None = None
    if args.spec2fp_cache is not None and args.spec2fp_cache.is_file():
        s2 = np.load(args.spec2fp_cache, allow_pickle=True)
        z_r = np.asarray(s2["z_rank"], dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(z_r, -20.0, 20.0)))
        s2fp_map = {int(m): probs[i] for i, m in enumerate(s2["mol_ids"].tolist())}
    if args.fp_cache is not None and args.fp_cache.is_file():
        fpz = np.load(args.fp_cache, allow_pickle=True)
        fp_u8_all = np.ascontiguousarray(fpz["fp_u8"], dtype=np.uint8)
        fp_u8_map = {str(s): fp_u8_all[i] for i, s in enumerate(fpz["smiles"].tolist())}

    mc = mol_cache()
    ms_heavy = Heavy3CutMolStore(mc, max_cache_bytes=512 << 20)
    use_domain_em = not bool(args.no_domain_em)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    # Model cache (loads ONE model onto GPU at a time to bound VRAM!)
    active_model_state: dict[str, Any] = {"ckpt": None, "model": None, "ad_vocab": None, "hwm": None}

    def _get_model(ckpt_p: Path) -> tuple[Any, tuple[str, ...]]:
        if active_model_state["ckpt"] != ckpt_p:
            if active_model_state["model"] is not None:
                del active_model_state["model"]
                active_model_state["model"] = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
            m, _c, adv = load_native_forward_v5(ckpt_p, device=device)
            active_model_state["ckpt"] = ckpt_p
            active_model_state["model"] = m
            active_model_state["ad_vocab"] = adv
            active_model_state["hwm"] = None
        return active_model_state["model"], active_model_state["ad_vocab"]

    def _score_and_pack_work_unit(
        unit_name: str,
        df_base: pl.DataFrame,
        q_scans_map: Mapping[str, list[ServeScanRecord]],
        q_raw_scans: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]] | None,
        q_info_by_id: Mapping[str, Mapping[str, Any]],
        *,
        out_path: Path,
        is_pretrain: bool,
        part_name: str | None = None,
    ) -> tuple[dict[str, Any], pl.DataFrame | None]:
        nonlocal ms_heavy
        t_u = time.perf_counter()

        # Track base-slate (query_id, metric_key) set for --export-pass1-ll-parquet.
        base_keys_df = df_base.select(["query_id", "metric_key"]).unique() if args.export_pass1_ll_parquet is not None else None

        # Optional extra union-generator negatives merged BEFORE scoring.
        df = df_base
        if args.extra_gen_parquet is not None:
            src_eg: Path | None = None
            if args.extra_gen_parquet.is_file():
                src_eg = args.extra_gen_parquet
            elif args.extra_gen_parquet.is_dir() and part_name is not None and (args.extra_gen_parquet / part_name).is_file():
                src_eg = args.extra_gen_parquet / part_name
            if src_eg is not None:
                df = merge_extra_gen_candidates(df, pl.read_parquet(src_eg))

        # C3 curated_missing leak guard BEFORE scoring/packing!
        df, leak_stats = strip_c3_curated_missing_leaks(df, q_info_by_id)
        if leak_stats["n_c3_leaked_rows_stripped"] > 0:
            print(
                f"[v33_pack:{unit_name}] C3_LEAK_GUARD stripped {leak_stats['n_c3_leaked_rows_stripped']} "
                f"DB-truth rows across {leak_stats['n_c3_leaked_bags']} C3 bags!",
                flush=True,
            )

        # Optional context tokens and/or C1 feature joins.
        if args.c1_dir is not None:
            df = _join_optional_table(df, args.c1_dir, part_name=part_name)
        if args.context_parquet is not None:
            df = _join_optional_table(df, args.context_parquet, part_name=part_name)

        qids_u = sorted(df["query_id"].unique().to_list())
        if not qids_u:
            _save_shard_bags(out_path, [], args.out_format)
            return {"unit": unit_name, "n_bags": 0, **leak_stats}, None

        # Ensure all unique SMILES are in mol_cache() and refresh Heavy3CutMolStore.
        uniq_smis = sorted(s for s in df["smiles"].drop_nulls().unique().to_list() if s)
        uniq_mc_idx = np.asarray(
            featurise.ensure(pl.Series("smiles", uniq_smis, dtype=pl.String), {"molstore": mc}, workers=workers)["molstore"],
            dtype=np.int64,
        )
        smi_to_mc = dict(zip(uniq_smis, uniq_mc_idx.tolist(), strict=True))
        if len(uniq_mc_idx) and int(uniq_mc_idx.max()) >= len(ms_heavy):
            fresh = Heavy3CutMolStore(mc, max_cache_bytes=512 << 20)
            if hasattr(ms_heavy, "_upgraded"):
                fresh._upgraded = ms_heavy._upgraded
                fresh._upgraded_sizes = ms_heavy._upgraded_sizes
                fresh._upgraded_bytes = ms_heavy._upgraded_bytes
            ms_heavy = fresh

        # Optional templates retrieval (pure spectral similarity across all non-excluded reflib_v2 spectra).
        q_templates = (
            retrieve_templates_for_queries(
                qids_u,
                q_scans_map,
                q_info_by_id,
                reflib=reflib,
                sketch_store=sketch_store,
                max_templates=pack_cfg.max_templates,
                sketch_dim=pack_cfg.sketch_dim,
                min_abs_dm=float(args.min_abs_dm),
                is_pretrain=is_pretrain,
            )
            if (sketch_store is not None and reflib is not None)
            else None
        )

        # Partition queries by fold routing if oof2fold, else score all together.
        if args.oof_mode == "oof2fold":
            fold_map = resolve_bag_oof_folds(qids_u, q_info_by_id)
            groups: list[tuple[str, list[str], list[Path]]] = []
            qA = [q for q in qids_u if route_fold_to_group(fold_map[q]) == "foldA"]
            qB = [q for q in qids_u if route_fold_to_group(fold_map[q]) == "foldB"]
            if qA:
                groups.append(("foldA", qA, [args.foldA_ckpt]))
            if qB:
                groups.append(("foldB", qB, [args.foldB_ckpt]))  # type: ignore[list-item]
        elif args.oof_mode == "ensemble_mean":
            groups = [("ensemble_mean", qids_u, [args.foldA_ckpt, args.foldB_ckpt])]  # type: ignore[list-item]
        else:
            groups = [("single", qids_u, [args.foldA_ckpt])]

        all_bags: list[dict[str, Any]] = []
        pass1_dfs: list[pl.DataFrame] = []

        for grp_lbl, grp_qids, ckpts in groups:
            sub_df = df.filter(pl.col("query_id").is_in(grp_qids))
            q_to_qi = {q: i for i, q in enumerate(grp_qids)}
            q_scans_list = [q_scans_map[q] for q in grp_qids]

            # Deduplicate scoring rows by (query_id, smiles, eff_cand_adduct) — preserving per-candidate adducts!
            sub_df = sub_df.with_columns(
                (
                    pl.when((pl.col("is_alt_precursor_hyp").fill_null(0) != 0) & pl.col("hyp_adduct").is_not_null())
                    .then(pl.col("hyp_adduct").cast(pl.String))
                    .otherwise(pl.lit(""))
                    if ("is_alt_precursor_hyp" in sub_df.columns and "hyp_adduct" in sub_df.columns)
                    else pl.lit("")
                ).alias("_eff_adduct")
            )
            sel_u = ["query_id", "smiles", "_eff_adduct"]
            if "is_alt_precursor_hyp" in sub_df.columns and "hyp_adduct" in sub_df.columns:
                sel_u.extend(["is_alt_precursor_hyp", "hyp_adduct"])
            uniq_p = sub_df.select(sel_u).unique(subset=["query_id", "smiles", "_eff_adduct"], keep="first").sort(["query_id", "smiles", "_eff_adduct"])

            u_qids = uniq_p["query_id"].to_list()
            u_smis = uniq_p["smiles"].to_list()
            u_ads = uniq_p["_eff_adduct"].to_list()
            cand_mol_idx = np.fromiter((int(smi_to_mc[str(s)]) for s in u_smis), dtype=np.int64, count=uniq_p.height)
            cand_q_idx = np.fromiter((int(q_to_qi[str(q)]) for q in u_qids), dtype=np.int64, count=uniq_p.height)
            cand_adducts = extract_cand_adducts_from_df(uniq_p)

            # Map (query_id, metric_key) -> deduplicated candidate score index.
            key_to_uidx = {(str(q), str(s), str(a)): i for i, (q, s, a) in enumerate(zip(u_qids, u_smis, u_ads, strict=True))}
            pair_to_cidx = {
                (str(r["query_id"]), str(r["metric_key"])): key_to_uidx[(str(r["query_id"]), str(r["smiles"]), str(r["_eff_adduct"]))]
                for r in sub_df.select(["query_id", "metric_key", "smiles", "_eff_adduct"]).iter_rows(named=True)
            }

            scored_passes: list[tuple[np.ndarray, dict[str, Any]]] = []
            for ckpt_p in ckpts:
                model, ad_vocab = _get_model(ckpt_p)
                ll_p, st_p = score_bags_v33_single_pass(
                    model,
                    ad_vocab,
                    ms_heavy,
                    cand_mol_idx,
                    cand_q_idx,
                    q_scans_list,
                    device=device,
                    amp_dtype=amp_dtype,
                    pair_budget=args.pair_budget,
                    max_peaks=int(args.max_peaks_score),
                    workers=max(1, min(workers, 4)),
                    use_domain_em=use_domain_em,
                    cand_adducts=cand_adducts,
                    need_per_peak=True,
                    need_attrib=True,
                    need_sketches=True,
                    need_pred_absent=(pack_cfg.max_absent_peaks > 0),
                    min_p_pred=float(args.min_p_pred),
                    top_k_pred=int(args.top_k_pred),
                    use_compile=(device.type == "cuda"),
                    min_shape=active_model_state["hwm"],
                    shape_headroom=1.25 if active_model_state["hwm"] is None else 1.0,
                )
                active_model_state["hwm"] = st_p.get("ragged_shape", active_model_state["hwm"])
                scored_passes.append((ll_p, st_p))

            bags_g = pack_scored_bags_bilateral(
                sub_df.drop("_eff_adduct"),
                q_to_qi=q_to_qi,
                pair_to_cidx=pair_to_cidx,
                scored_passes=scored_passes,
                q_raw_scans=q_raw_scans,
                q_templates=q_templates,
                q_info_by_id=q_info_by_id,
                s2fp_by_qid_or_mid=s2fp_map,
                fp_u8_by_smi=fp_u8_map,
                pack_cfg=pack_cfg,
            )
            all_bags.extend(bags_g)

            if base_keys_df is not None:
                ll_mean_u = np.mean([lp for lp, _ in scored_passes], axis=0).astype(np.float32)
                p1_rows = sub_df.select(["query_id", "metric_key"]).with_columns(
                    pl.Series(
                        "ll_fwd",
                        np.fromiter(
                            (float(ll_mean_u[pair_to_cidx[(str(q), str(mk))]]) for q, mk in zip(sub_df["query_id"].to_list(), sub_df["metric_key"].to_list(), strict=True)),
                            dtype=np.float32,
                            count=sub_df.height,
                        ),
                    )
                )
                pass1_dfs.append(p1_rows.join(base_keys_df, on=["query_id", "metric_key"], how="semi"))

        _save_shard_bags(out_path, all_bags, args.out_format)
        p1_out = pl.concat(pass1_dfs, rechunk=True) if pass1_dfs else None
        st_unit = {
            "unit": unit_name,
            "out_path": str(out_path),
            "n_bags": len(all_bags),
            "n_has_target": sum(1 for b in all_bags if int(b["target"]) >= 0),
            "mean_obs_peaks": round(float(np.mean([b["n_obs_peaks"] for b in all_bags])), 1) if all_bags else 0.0,
            "mean_abs_peaks": round(float(np.mean([b["n_absent_peaks"] for b in all_bags])), 1) if all_bags else 0.0,
            "wall_s": round(time.perf_counter() - t_u, 2),
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "rss_mb": round(_peak_rss_mb(), 1),
            **leak_stats,
        }
        print(f"[v33_pack:{unit_name}] {json.dumps(st_unit)}", flush=True)
        return st_unit, p1_out

    # Determine whether input is a sharded pretrain dir or a single assembled parquet.
    unit_reports: list[dict[str, Any]] = []
    pass1_all: list[pl.DataFrame] = []
    ext = ".npz" if args.out_format == "npz" else ".pt"

    if args.slates.is_dir():
        slates_dir = args.slates / "slates" if (args.slates / "slates").is_dir() else args.slates
        queries_dir = args.queries_parquet if args.queries_parquet is not None else (args.slates / "queries")
        all_parts = sorted(slates_dir.glob("part-*.parquet"))
        # Group foldA parts before foldB parts so we swap GPU checkpoints AT MOST ONCE per shard worker!
        if args.oof_mode == "oof2fold":
            all_parts.sort(key=lambda p: (0 if (p.stem.endswith("-f0") or p.stem.endswith("-f1")) else 1, p.name))
        my_parts = [p for i, p in enumerate(all_parts) if i % int(args.n_shards) == int(args.shard_idx)]
        print(
            f"[v33_pack] Pretrain dir mode: {len(my_parts)}/{len(all_parts)} parts "
            f"(shard {args.shard_idx}/{args.n_shards}, oof_mode={args.oof_mode})",
            flush=True,
        )
        for part_p in my_parts:
            out_p = args.out_dir / f"{part_p.stem}{ext}"
            if args.resume and out_p.is_file():
                print(f"[v33_pack:{part_p.stem}] RESUMED ({out_p.name})", flush=True)
                continue
            df_part = _select_topk_by_sret(pl.read_parquet(part_p), top_k=int(args.top_k))
            q_p = queries_dir / part_p.name
            qdf = pl.read_parquet(q_p)
            q_scans_map: dict[str, list[ServeScanRecord]] = {}
            q_raw_scans: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            q_info_by_id: dict[str, dict[str, Any]] = {}
            for r in qdf.iter_rows(named=True):
                qid_s = str(r["query_id"])
                sc, rp = _scans_from_pretrain_query_row(r)
                q_scans_map[qid_s] = sc
                q_raw_scans[qid_s] = rp
                q_info_by_id[qid_s] = {
                    "owner_id": int(r.get("owner_id", -1)),
                    "mol_id": int(r.get("owner_id", -1)),
                    "family_id": str(r.get("family_id", qid_s)),
                    "fold_id": int(r.get("fold_id", -1)) if r.get("fold_id") is not None else -1,
                    "regime": str(r.get("regime", "")),
                    "sample_weight": float(r.get("sample_weight", 1.0)),
                    "truth_key": r.get("truth_key"),
                    "truth_ik14": r.get("truth_ik14"),
                    "truth_aliases": r.get("truth_aliases") or (),
                    "scan_ids": r.get("scan_ids") or (),
                }
            st_u, p1_u = _score_and_pack_work_unit(
                part_p.stem,
                df_part,
                q_scans_map,
                q_raw_scans,
                q_info_by_id,
                out_path=out_p,
                is_pretrain=True,
                part_name=part_p.name,
            )
            unit_reports.append(st_u)
            if p1_u is not None:
                pass1_all.append(p1_u)
    else:
        # Single assembled slate parquet (eval_1012, eval_1012_v13cond, extra_2148, or custom).
        df_all = _select_topk_by_sret(pl.read_parquet(args.slates), top_k=int(args.top_k))
        meta_p = args.panel_meta if args.panel_meta is not None else (args.slates.parent / "panel_meta.json")
        if args.templates_store is not None and not meta_p.is_file():
            raise RuntimeError(
                f"FAIL-CLOSED: --templates-store requires panel_meta.json at {meta_p} "
                "so eval template retrieval has authoritative truth_key/truth_ik14/is_c1 exclusions!"
            )
        if args.panel_meta is not None and not meta_p.is_file():
            raise FileNotFoundError(f"Explicit --panel-meta file does not exist: {meta_p}")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}

        all_qids = sorted(df_all["query_id"].unique().to_list())
        q_info_by_id = {}
        uid_to_fam = meta.get("uid_to_family", {})
        uid_to_fold = meta.get("uid_to_fold", {})
        uid_is_c3 = meta.get("uid_is_c3_query", {})
        uid_is_c1 = meta.get("uid_is_c1", {})
        tk_map = meta.get("truth_key_by_uid", {})
        tik_map = meta.get("truth_ik14_by_uid", {})
        qid_to_mid = dict(
            zip(
                df_all.select(["query_id", "mol_id"]).unique("query_id")["query_id"].to_list(),
                df_all.select(["query_id", "mol_id"]).unique("query_id")["mol_id"].to_list(),
                strict=True,
            )
        )
        for q in all_qids:
            q_info_by_id[q] = {
                "mol_id": int(qid_to_mid[q]),
                "family_id": str(uid_to_fam.get(q, q)),
                "fold_id": int(uid_to_fold.get(q, -1)),
                "is_c3_query": bool(uid_is_c3.get(q, False)),
                "is_c1": bool(uid_is_c1.get(q, False)),
                "regime": "C3" if bool(uid_is_c3.get(q, False)) else ("C1" if bool(uid_is_c1.get(q, False)) else "C2"),
                "truth_key": tk_map.get(q),
                "truth_ik14": tik_map.get(q),
            }

        # Load query scans from --queries-parquet (if pretrain-style) or SpectrumStore.
        q_scans_map = {}
        q_raw_scans = {}
        if args.queries_parquet is not None and args.queries_parquet.is_file():
            qdf = pl.read_parquet(args.queries_parquet)
            if "scan_raw_mzs" in qdf.columns:
                for r in qdf.iter_rows(named=True):
                    sc, rp = _scans_from_pretrain_query_row(r)
                    q_scans_map[str(r["query_id"])] = sc
                    q_raw_scans[str(r["query_id"])] = rp
            else:
                sstore = SpectrumStore(DATA / "corpus/spectra_store")
                m2s = {int(r["mol_id"]): [int(x) for x in r["spectra"]] for r in qdf.iter_rows(named=True)}
                for q in all_qids:
                    sids = m2s[int(qid_to_mid[q])]
                    q_info_by_id[q]["scan_ids"] = sids
                    q_scans_map[q] = _scans_from_store(sstore, sids)
        else:
            sstore = SpectrumStore(DATA / "corpus/spectra_store")
            w1 = read_queries(DEFAULT_QUERIES)
            m2s = {int(r["mol_id"]): [int(x) for x in r["spectra"]] for r in w1.iter_rows(named=True)}
            needed_mids = {int(qid_to_mid[q]) for q in all_qids}
            if not needed_mids.issubset(m2s.keys()) and DEFAULT_EXTRA_MANIFEST.is_file():
                ex = pl.read_parquet(DEFAULT_EXTRA_MANIFEST, columns=["mol_id", "spectra"])
                for r in ex.iter_rows(named=True):
                    m2s.setdefault(int(r["mol_id"]), [int(x) for x in r["spectra"]])
            for q in all_qids:
                sids = m2s[int(qid_to_mid[q])]
                q_info_by_id[q]["scan_ids"] = sids
                q_scans_map[q] = _scans_from_store(sstore, sids)

        chunks = [all_qids[i : i + int(args.chunk_queries)] for i in range(0, len(all_qids), max(1, int(args.chunk_queries)))]
        for ci, ch_qids in enumerate(chunks):
            if ci % int(args.n_shards) != int(args.shard_idx):
                continue
            out_p = args.out_dir / f"chunk_{ci:03d}{ext}"
            if args.resume and out_p.is_file():
                print(f"[v33_pack:chunk_{ci:03d}] RESUMED ({out_p.name})", flush=True)
                continue
            sub_df = df_all.filter(pl.col("query_id").is_in(ch_qids))
            st_u, p1_u = _score_and_pack_work_unit(
                f"chunk_{ci:03d}",
                sub_df,
                q_scans_map,
                q_raw_scans if q_raw_scans else None,
                q_info_by_id,
                out_path=out_p,
                is_pretrain=False,
            )
            unit_reports.append(st_u)
            if p1_u is not None:
                pass1_all.append(p1_u)

    if args.export_pass1_ll_parquet is not None and pass1_all:
        p1_cat = pl.concat(pass1_all, rechunk=True).unique(subset=["query_id", "metric_key"], keep="first")
        p1_target = (
            args.export_pass1_ll_parquet
            if int(args.n_shards) == 1
            else args.export_pass1_ll_parquet.with_name(
                f"{args.export_pass1_ll_parquet.stem}_shard{args.shard_idx:03d}{args.export_pass1_ll_parquet.suffix}"
            )
        )
        p1_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_p1 = p1_target.with_name(f".{p1_target.name}.tmp.{os.getpid()}")
        p1_cat.write_parquet(tmp_p1)
        os.replace(tmp_p1, p1_target)
        print(f"[v33_pack] Exported pass-1 ll_fwd parquet -> {p1_target} ({p1_cat.height:,} rows)", flush=True)

    meta_out = {
        "slates": str(args.slates),
        "oof_mode": args.oof_mode,
        "foldA_ckpt": str(args.foldA_ckpt),
        "foldB_ckpt": str(args.foldB_ckpt) if args.foldB_ckpt else None,
        "templates_store": str(args.templates_store) if args.templates_store else None,
        "min_abs_dm": float(args.min_abs_dm),
        "out_format": args.out_format,
        "shard_idx": int(args.shard_idx),
        "n_shards": int(args.n_shards),
        "n_units": len(unit_reports),
        "n_bags_total": sum(u["n_bags"] for u in unit_reports),
        "n_c3_leaked_rows_stripped_total": sum(u.get("n_c3_leaked_rows_stripped", 0) for u in unit_reports),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "units": unit_reports,
    }
    meta_name = "meta.json" if int(args.n_shards) == 1 else f"meta_shard{args.shard_idx:03d}.json"
    (args.out_dir / meta_name).write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[v33_pack] DONE in {meta_out['total_wall_s']}s | bags={meta_out['n_bags_total']} | meta={args.out_dir / meta_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
