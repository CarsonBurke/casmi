"""T4-safe FP16 live serving adapter for `C1NeuralMatcher` (v2/v3) and `C1PeakFormer` (v1/v2).

Performs V4-clean candidate-anchored cross-instrument library matching against the
attached open spectral library (`TREE/data/corpus/{spectra_store,structures.parquet}`),
auto-detecting `C1NeuralMatcher` vs `C1PeakFormer` checkpoints and emitting the exact
same `(bag_id, row, key, c1_logit, c1_prob, ...)` schema for both additive live scoring
and `SpecUni` Stage-2b `C1CandidateStore` readout.

Strict zero-leakage & SwapGuard invariants:
  - Uses ONLY physical high-res open-library spectra (`n_peaks >= 2`, `adduct_id >= 0`),
    copy-quarantined against the query store (`quarantine_donors`) and excluding same-library
    acquisitions when query library metadata is present.
  - Emits exact `0.0` probability on 0-matched-peak decoys and exact `0.0` boost whenever
    `c1_max_n_matched < min_peaks` or `c1_prob < prob_thresh` (zero catalog-count prior,
    zero boost on unmatched/permuted spectra).
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit, prange

from casmi.chem import parse_adduct
from casmi.isoformer.c1_bag_graph import (
    C1BagGraphConfig,
    C1BagGraphMatcher,
    score_candidate_pairs_bag_graph,
)
from casmi.isoformer.c1_matcher import (
    DEFAULT_M_MAX,
    C1MatcherConfig,
    C1NeuralMatcher,
    score_candidate_pairs_neural,
)
from casmi.isoformer.c1_peakformer import (
    C1PeakFormer,
    C1PeakFormerConfig,
    score_candidate_pairs_peakformer,
)
from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.isoformer.library_copy import quarantine_donors
from casmi.isoformer.library_live import expand_exclusions_via_structures
from casmi.spectra import LIB_ALIASES, SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features


def _is_bag_graph_cfg(cfg_dict: dict) -> bool:
    """Return True iff `cfg_dict` belongs to a `C1BagGraphMatcher` (`C1PeakFormer v4`) checkpoint."""
    return "n_grid_layers" in cfg_dict or "s_q_max" in cfg_dict


def _is_peakformer_cfg(cfg_dict: dict) -> bool:
    """Return True iff `cfg_dict` belongs to a `C1PeakFormer` (v1/v2/v3) checkpoint."""
    return (not _is_bag_graph_cfg(cfg_dict)) and ("n_cross_layers" in cfg_dict or "p_max" in cfg_dict)


def load_c1_matcher_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[C1NeuralMatcher | C1PeakFormer | C1BagGraphMatcher, dict]:
    """Load a `C1NeuralMatcher`, `C1PeakFormer`, or `C1BagGraphMatcher` checkpoint onto `device` in eval mode."""
    p = check_unsealed(Path(ckpt_path))
    if not p.is_file():
        raise FileNotFoundError(f"C1 matcher checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg_raw = ck["cfg"]
    sd = ck["state_dict"] if "state_dict" in ck else ck["model"]
    if _is_bag_graph_cfg(cfg_raw):
        cfg_bg = C1BagGraphConfig.from_dict(cfg_raw)
        model_bg = C1BagGraphMatcher(cfg_bg).to(device)
        model_bg.load_state_dict(sd, strict=True)
        model_bg.eval()
        meta = {
            "arch": "c1_bag_graph",
            "arch_version": int(getattr(cfg_bg, "arch_version", 4)),
            "ckpt": str(p),
            "params": int(sum(param.numel() for param in model_bg.parameters())),
            "cal_temp": round(float(model_bg.cal_temp.item()), 4),
            "cal_bias": round(float(model_bg.cal_bias.item()), 4),
            "p_max": int(cfg_bg.p_max),
            "s_q_max": int(cfg_bg.s_q_max),
            "s_r_max": int(cfg_bg.s_r_max),
            "suppress_only": bool(cfg_bg.suppress_only),
        }
        return model_bg, meta
    if _is_peakformer_cfg(cfg_raw):
        cfg_pf = C1PeakFormerConfig.from_dict(cfg_raw)
        model: C1NeuralMatcher | C1PeakFormer | C1BagGraphMatcher = C1PeakFormer(cfg_pf).to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()
        meta = {
            "arch": "c1_peakformer",
            "ckpt": str(p),
            "params": int(sum(param.numel() for param in model.parameters())),
            "cal_temp": round(float(model.cal_temp.item()), 4),
            "cal_bias": round(float(model.cal_bias.item()), 4),
            "p_max": int(cfg_pf.p_max),
            "m_max": int(cfg_pf.m_max),
            "suppress_only": bool(cfg_pf.suppress_only),
        }
        return model, meta

    cfg_nm = C1MatcherConfig(**cfg_raw)
    model = C1NeuralMatcher(cfg_nm).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    meta = {
        "arch": "c1_neural_matcher",
        "ckpt": str(p),
        "params": int(sum(param.numel() for param in model.parameters())),
        "cal_temp": round(float(model.cal_temp.item()), 4),
        "cal_bias": round(float(model.cal_bias.item()), 4),
        "t_max": int(cfg_nm.t_max),
        "m_max": int(cfg_nm.m_max),
    }
    return model, meta


def _open_mol_store_for_c1(
    packed_dir: Path | None,
    mat_slate: pl.DataFrame | None,
    *,
    use_mol_cache_fallback: bool = True,
) -> tuple[object | None, object | None, dict[str, int] | None]:
    """Resolve zero-RDKit `MolStore`/`PackedStore` for `C1BagGraphMatcher` (preferring live `packed_dir`)."""
    if packed_dir is not None and mat_slate is not None and "row" in mat_slate.columns:
        p_raw = Path(packed_dir)
        p_dir: Path | None = None
        if (p_raw / "packed.json").is_file():
            p_dir = p_raw
        elif (p_raw / "packed" / "packed.json").is_file():
            p_dir = p_raw / "packed"
        if p_dir is None:
            # Fail closed when an explicit packed_dir was requested but has no valid packed store.
            return None, None, None
        from casmi.e2s.kpack import PackedStore

        ps = PackedStore(p_dir)
        status_arr = np.asarray(ps.status, dtype=np.int8)
        n_store = len(status_arr)
        key_to_row: dict[str, int] = {}
        for col_k in ("metric_key", "ik14"):
            if col_k in mat_slate.columns:
                for kv, rv in mat_slate.select(col_k, "row").drop_nulls().iter_rows():
                    ks = str(kv)
                    rv_i = int(rv)
                    if ks and ks not in key_to_row and 0 <= rv_i < n_store and int(status_arr[rv_i]) == 0:
                        key_to_row[ks] = rv_i
        return ps, None, key_to_row
    if use_mol_cache_fallback:
        try:
            from casmi.molstore import MolStore, mol_cache

            mc = mol_cache()
            return MolStore(mc), mc, None
        except Exception:
            return None, None, None
    return None, None, None


def _filter_pairs_by_exclusions(
    pairs: pl.DataFrame,
    *,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    id_col: str = "bag_id",
    key_col: str = "key",
) -> tuple[pl.DataFrame, int]:
    """Filter `(id_col, key_col)` rows against global + per-query donor exclusion masks."""
    if pairs.is_empty():
        return pairs, 0
    n_before = pairs.height
    out = pairs
    if exclude_keys:
        g_excl = sorted({str(k).strip()[:14] for k in exclude_keys if k and str(k).strip()})
        if g_excl:
            out = out.filter(
                ~pl.col(key_col).cast(pl.String).str.slice(0, 14).is_in(pl.Series(g_excl, dtype=pl.String).implode())
            )
    if per_qid_exclude_keys and not out.is_empty():
        pq_rows = [
            (int(q), str(k).strip()[:14])
            for q, ks in per_qid_exclude_keys.items()
            for k in ks
            if k and str(k).strip()
        ]
        if pq_rows:
            pq_df = pl.DataFrame(
                pq_rows,
                schema={"__pq_id": pl.Int64, "__pq_key": pl.String},
                orient="row",
            ).unique()
            out = (
                out.with_columns(
                    pl.col(id_col).cast(pl.Int64).alias("__pq_id"),
                    pl.col(key_col).cast(pl.String).str.slice(0, 14).alias("__pq_key"),
                )
                .join(pq_df, on=["__pq_id", "__pq_key"], how="anti")
                .drop("__pq_id", "__pq_key")
            )
    return out, n_before - out.height


def score_live_c1_pairs(
    pairs: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    model: C1NeuralMatcher | C1PeakFormer | C1BagGraphMatcher,
    device: torch.device,
    *,
    use_fp16: bool = True,
    ref_structures: pl.DataFrame | None = None,
    mol_store: object | None = None,
    mol_cache_obj: object | None = None,
    key_to_mol_row: dict[str, int] | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> pl.DataFrame:
    """Score live `(bag_id, row, key, query_row, lib_row)` pairs with `C1BagGraphMatcher`, `C1PeakFormer`, or `C1NeuralMatcher`."""
    eff_exclude_keys = exclude_keys
    eff_per_qid_exclude = per_qid_exclude_keys
    if exclude_keys or per_qid_exclude_keys:
        if ref_structures is not None:
            exp_g, exp_pq, _, _ = expand_exclusions_via_structures(
                ref_structures,
                exclude_keys=exclude_keys,
                per_qid_exclude_keys=per_qid_exclude_keys,
            )
            eff_exclude_keys = exp_g or None
            eff_per_qid_exclude = exp_pq or None
        pairs, _ = _filter_pairs_by_exclusions(
            pairs,
            exclude_keys=eff_exclude_keys,
            per_qid_exclude_keys=eff_per_qid_exclude,
            id_col="bag_id",
            key_col="key",
        )
    if isinstance(model, C1BagGraphMatcher):
        if mol_store is None and mol_cache_obj is None and key_to_mol_row is None and ref_structures is not None:
            mol_store, mol_cache_obj, key_to_mol_row = _open_mol_store_for_c1(None, None, use_mol_cache_fallback=True)
        return score_candidate_pairs_bag_graph(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            ref_structures=ref_structures,
            mol_store=mol_store,
            mol_cache_obj=mol_cache_obj,
            key_to_mol_row=key_to_mol_row,
            use_fp16=use_fp16,
            exclude_keys=eff_exclude_keys,
            per_qid_exclude_keys=eff_per_qid_exclude,
        )
    m_max = int(getattr(model.cfg, "m_max", DEFAULT_M_MAX))
    if isinstance(model, C1PeakFormer):
        return score_candidate_pairs_peakformer(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            m_max=m_max,
            use_fp16=use_fp16,
        )
    return score_candidate_pairs_neural(
        pairs,
        query_store,
        ref_store,
        model,
        device,
        m_max=m_max,
        use_fp16=use_fp16,
    )


def filter_compatible_precursor_pairs(
    df: pl.DataFrame,
    *,
    precursor_da: float = 0.05,
) -> pl.DataFrame:
    """Shared exact same-adduct precursor OR neutral-mass compatibility filter for serving & calibration.

    Handles same-adduct dimers/multimers (where monomer `q_neu`/`r_neu` is null/NaN) identically
    across both `build_live_c1_pairs` and `_fit_live_parity_calibration_v4`.
    """
    return df.filter(
        (
            pl.col("q_adduct").is_not_null()
            & pl.col("r_adduct").is_not_null()
            & (pl.col("q_adduct") == pl.col("r_adduct"))
            & pl.col("q_prec").is_finite()
            & pl.col("r_prec").is_finite()
            & ((pl.col("q_prec") - pl.col("r_prec")).abs() <= precursor_da)
        )
        | (
            pl.col("q_neu").is_finite()
            & pl.col("r_neu").is_finite()
            & ((pl.col("q_neu") - pl.col("r_neu")).abs() <= precursor_da)
        )
    )


def _adduct_neutral_offsets(adducts: pl.Series) -> dict[str, float]:
    """Map singly charged monomer adduct names to `neutral_mass(0)` offsets (`prec + offset = neutral_mass`)."""
    out: dict[str, float] = {}
    for name in adducts.drop_nulls().unique().to_list():
        s = str(name)
        if not s:
            continue
        ion = parse_adduct(s)
        if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
            out[s] = float(ion.neutral_mass(0.0))
    return out


@njit(parallel=True, cache=True)
def _infer_physical_high_res_kernel(
    rows: np.ndarray,
    mz_all: np.ndarray,
    off_all: np.ndarray,
    frac10_thresh: float = 0.05,
) -> np.ndarray:
    """Detect genuinely high-resolution spectra from m/z decimal precision when metadata `high_res` is False/null.

    Checks BOTH absolute m/z residuals `|mz * 10 - round(mz * 10)| > frac10_thresh` AND adjacent
    peak-difference residuals `|(mz[j] - mz[j-1]) * 10 - round((mz[j] - mz[j-1]) * 10)| > frac10_thresh`,
    so nominal-mass (1.0 Da), 0.1-Da low-res, AND constant-shifted unit-spaced spectra (`k + 0.04`) are
    all cleanly rejected while Q-TOF / Orbitrap / FT-ICR centroid spectra pass.
    """
    n = len(rows)
    out = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        r = int(rows[i])
        p0 = int(off_all[r])
        p1 = int(off_all[r + 1])
        m = p1 - p0
        if m < 2:
            continue
        above_abs = 0
        valid = 0
        above_diff = 0
        n_diff = 0
        prev_v = -1.0
        for j in range(p0, p1):
            v = float(mz_all[j])
            if np.isfinite(v) and v > 0.0:
                valid += 1
                s10 = v * 10.0
                if abs(s10 - math.floor(s10 + 0.5)) > frac10_thresh:
                    above_abs += 1
                if prev_v > 0.0:
                    d = abs(v - prev_v)
                    if d > 1e-6:
                        n_diff += 1
                        d10 = d * 10.0
                        if abs(d10 - math.floor(d10 + 0.5)) > frac10_thresh:
                            above_diff += 1
                prev_v = v
        if valid >= 2 and above_abs * 2 > valid and n_diff >= 1 and above_diff * 2 > n_diff:
            out[i] = True
    return out


def build_live_c1_pairs(
    cands: pl.DataFrame,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    ref_structures: pl.DataFrame,
    *,
    precursor_da: float = 0.05,
    quarantine: bool = True,
    quarantine_active_only: bool = False,
    exclude_same_lib: bool = True,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    allow_cross_polarity: bool = True,
    allow_inferred_high_res: bool = True,
    id_col: str = "qid",
) -> tuple[pl.DataFrame, dict]:
    """Build V4-clean candidate-anchored `(bag_id, row, key, query_row, lib_row)` pairs."""
    empty_schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "query_row": pl.Int64,
        "lib_row": pl.Int64,
    }
    key_col = "key" if "key" in ref_structures.columns else "metric_key"
    if key_col not in ref_structures.columns or "mol_id" not in ref_structures.columns:
        raise ValueError(f"ref_structures missing required columns (mol_id, key/metric_key): {ref_structures.columns}")

    # Match tautomer-canonical `metric_key` (or `key`) first (matches `library_open_v2/structures.parquet["key"]`),
    # falling back to raw `ik14` when canonical key is absent from `ref_structures` (e.g. non-canonical refs).
    canon_col = "metric_key" if "metric_key" in cands.columns else ("key" if "key" in cands.columns else None)
    has_canon = canon_col is not None
    has_ik = "ik14" in cands.columns
    if not has_canon and not has_ik:
        raise ValueError(f"cands missing metric_key/key/ik14 columns: {cands.columns}")
    ref_valid_keys = (
        ref_structures.select(pl.col(key_col).cast(pl.String).alias("key"))
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .unique()
    )
    q_id_col = id_col if id_col in queries_df.columns else "qid"
    if has_canon and has_ik:
        assert canon_col is not None
        mk_expr = pl.col(canon_col).cast(pl.String)
        ik_expr = pl.col("ik14").cast(pl.String)
        ref_key_series = ref_valid_keys["key"].implode()
        key_expr = (
            pl.when(mk_expr.is_not_null() & mk_expr.str.starts_with("~"))
            .then(mk_expr)
            .when(mk_expr.is_not_null() & (mk_expr.str.len_bytes() == 14) & mk_expr.is_in(ref_key_series))
            .then(mk_expr)
            .when(ik_expr.is_not_null() & (ik_expr.str.len_bytes() == 14))
            .then(ik_expr)
            .otherwise(mk_expr)
            .alias("key")
        )
    else:
        cand_key_col = canon_col if has_canon else "ik14"
        assert cand_key_col is not None
        key_expr = pl.col(cand_key_col).cast(pl.String).alias("key")
    # Expand raw global & per-query exclusions through reference owners' canonical keys & `train_ik14s`
    # BEFORE candidate pre-filtering and C1 owner pairing so raw tautomer keys never leak!
    exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols = expand_exclusions_via_structures(
        ref_structures,
        exclude_keys=exclude_keys,
        per_qid_exclude_keys=per_qid_exclude_keys,
    )
    eff_g_excl = exp_g_keys or None
    eff_pq_excl = exp_pq_keys or None

    # Pre-filter excluded candidates on BOTH canonical key and ik14 BEFORE pairing so tautomer aliases never slip through!
    cands_in = cands
    n_excluded_cands = 0
    if eff_g_excl or eff_pq_excl:
        if has_canon:
            assert canon_col is not None
            cands_in, n_ex_mk = _filter_pairs_by_exclusions(
                cands_in,
                exclude_keys=eff_g_excl,
                per_qid_exclude_keys=eff_pq_excl,
                id_col=id_col,
                key_col=canon_col,
            )
            n_excluded_cands += n_ex_mk
        if has_ik and not cands_in.is_empty():
            cands_in, n_ex_ik = _filter_pairs_by_exclusions(
                cands_in,
                exclude_keys=eff_g_excl,
                per_qid_exclude_keys=eff_pq_excl,
                id_col=id_col,
                key_col="ik14",
            )
            n_excluded_cands += n_ex_ik

    cand_keys = (
        cands_in.select(
            pl.col(id_col).cast(pl.Int64).alias("bag_id"),
            key_expr,
        )
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .unique(["bag_id", "key"])
        .sort(["bag_id", "key"])
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
    )
    if eff_g_excl or eff_pq_excl:
        cand_keys, n_ex_key = _filter_pairs_by_exclusions(
            cand_keys,
            exclude_keys=eff_g_excl,
            per_qid_exclude_keys=eff_pq_excl,
            id_col="bag_id",
            key_col="key",
        )
        n_excluded_cands += n_ex_key
    if cand_keys.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "n_cand_keys": 0,
            "n_excluded_cands": n_excluded_cands,
            "n_ref_scans": 0,
            "n_quarantined": 0,
            "n_pairs": 0,
        }

    wanted_keys = cand_keys.select("key").unique()
    ref_owners = (
        ref_structures.select(pl.col("mol_id").cast(pl.Int64), pl.col(key_col).cast(pl.String).alias("key"))
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .join(wanted_keys, on="key", how="semi")
    )
    if exp_g_keys:
        ref_owners = ref_owners.filter(
            ~pl.col("key").str.slice(0, 14).is_in(pl.Series(sorted(exp_g_keys), dtype=pl.String).implode())
        )
    if exp_g_mols:
        ref_owners = ref_owners.filter(
            ~pl.col("mol_id").is_in(pl.Series(sorted(exp_g_mols), dtype=pl.Int64).implode())
        )
    if ref_owners.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "n_cand_keys": cand_keys.height,
            "n_excluded_cands": n_excluded_cands,
            "n_ref_scans": 0,
            "n_quarantined": 0,
            "n_pairs": 0,
        }

    rmeta = ref_store.meta.with_row_index("lib_row").with_columns(
        pl.col("lib_row").cast(pl.Int64),
        pl.col("mol_id").cast(pl.Int64),
    )
    ref_filt = (
        rmeta.join(ref_owners, on="mol_id", how="inner")
        .filter(
            (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
    )
    if not ref_filt.is_empty():
        hr_meta = ref_filt["high_res"].fill_null(False).to_numpy().astype(np.bool_)
        if allow_inferred_high_res and not bool(hr_meta.all()):
            chk_idx = np.flatnonzero(~hr_meta)
            chk_rows = ref_filt["lib_row"].to_numpy().astype(np.int64)[chk_idx]
            inferred_hr = _infer_physical_high_res_kernel(
                chk_rows,
                np.asarray(ref_store.mz, dtype=np.float32),
                np.asarray(ref_store.peak_off, dtype=np.int64),
            )
            hr_keep = hr_meta.copy()
            hr_keep[chk_idx] = inferred_hr
        else:
            hr_keep = hr_meta
        ref_filt = ref_filt.filter(pl.Series(hr_keep))
    if "lib" in ref_filt.columns:
        ref_filt = ref_filt.with_columns(r_lib=pl.col("lib").cast(pl.String).replace(LIB_ALIASES))
    else:
        ref_filt = ref_filt.with_columns(r_lib=pl.lit(None, dtype=pl.String))
    ref_df = ref_filt.select(
        "mol_id",
        "key",
        "mode",
        pl.col("adduct").cast(pl.String).alias("r_adduct"),
        "lib_row",
        pl.col("precursor_mz").cast(pl.Float64).alias("r_prec"),
        "r_lib",
    )
    if ref_df.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "n_cand_keys": cand_keys.height,
            "n_ref_scans": 0,
            "n_quarantined": 0,
            "n_pairs": 0,
        }

    qmeta = query_store.meta.with_row_index("query_row").with_columns(pl.col("query_row").cast(pl.Int64))
    if "lib" in qmeta.columns:
        qmeta = qmeta.with_columns(q_lib=pl.col("lib").cast(pl.String).replace(LIB_ALIASES))
    else:
        qmeta = qmeta.with_columns(q_lib=pl.lit(None, dtype=pl.String))
    qmeta_sel = qmeta.select(
        "query_row",
        "mode",
        pl.col("adduct").cast(pl.String).alias("q_adduct"),
        pl.col("precursor_mz").cast(pl.Float64).alias("q_prec"),
        "q_lib",
    )

    q_df = (
        queries_df.select(pl.col(q_id_col).cast(pl.Int64).alias("bag_id"), "spectra")
        .join(cand_keys.select("bag_id").unique(), on="bag_id", how="semi")
        .explode("spectra", empty_as_null=False)
        .rename({"spectra": "query_row"})
        .with_columns(pl.col("query_row").cast(pl.Int64))
        .filter(pl.col("query_row").is_not_null())
        .join(qmeta_sel, on="query_row", how="left")
        .filter(pl.col("q_prec").is_finite() & (pl.col("q_prec") > 0.0))
    )
    if q_df.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "n_cand_keys": cand_keys.height,
            "n_ref_scans": ref_df.height,
            "n_quarantined": 0,
            "n_pairs": 0,
        }

    # Exact cross-adduct + same-adduct precursor/neutral mass matching
    ad_offsets = _adduct_neutral_offsets(pl.concat([q_df["q_adduct"], ref_df["r_adduct"]]))
    q_df = q_df.with_columns(
        q_neu=pl.col("q_prec") + pl.col("q_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
    )
    ref_df = ref_df.with_columns(
        r_neu=pl.col("r_prec") + pl.col("r_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
    )

    join_keys = ["key"] if allow_cross_polarity else ["key", "mode"]
    matched = filter_compatible_precursor_pairs(
        cand_keys.join(q_df, on="bag_id", how="inner").join(ref_df, on=join_keys, how="inner"),
        precursor_da=precursor_da,
    )
    if exclude_same_lib:
        matched = matched.filter(
            pl.col("q_lib").is_null() | pl.col("r_lib").is_null() | (pl.col("q_lib") != pl.col("r_lib"))
        )
    if exp_pq_mols and not matched.is_empty():
        pq_mol_rows = [(int(q), int(m)) for q, ms in exp_pq_mols.items() for m in ms]
        if pq_mol_rows:
            pq_mdf = pl.DataFrame(
                pq_mol_rows,
                schema={"__pq_bag": pl.Int64, "__pq_mid": pl.Int64},
                orient="row",
            ).unique()
            matched = (
                matched.with_columns(
                    pl.col("bag_id").cast(pl.Int64).alias("__pq_bag"),
                    pl.col("mol_id").cast(pl.Int64).alias("__pq_mid"),
                )
                .join(pq_mdf, on=["__pq_bag", "__pq_mid"], how="anti")
                .drop("__pq_bag", "__pq_mid")
            )

    pairs = matched.select("bag_id", "row", "key", "query_row", "lib_row").unique()
    n_quarantined = 0
    if quarantine and not pairs.is_empty():
        # By default (`quarantine_active_only=False`), quarantine against the FULL bound acquisition
        # store at any store size (matching `library_live.live_donors`). Callers doing offline eval
        # against a multi-million-scan library store may explicitly opt in to `quarantine_active_only=True`.
        if quarantine_active_only:
            # Quarantine against ALL scans across the full supplied `queries_df` (not just candidate-filtered rows),
            # preventing cross-query donor copy leaks without self-quarantining a 2M-scan offline library store.
            all_q = (
                queries_df.select("spectra")
                .explode("spectra", empty_as_null=False)["spectra"]
                .drop_nulls()
                .cast(pl.Int64)
                .unique()
                .to_numpy()
            )
        else:
            all_q = np.arange(len(query_store), dtype=np.int64)
        used_r = pairs["lib_row"].unique().to_numpy().astype(np.int64)
        veto = quarantine_donors(query_store, ref_store, all_q, used_r)
        if len(veto) > 0:
            n_quarantined = int(len(veto))
            pairs = pairs.filter(~pl.col("lib_row").is_in(pl.Series(veto, dtype=pl.Int64).implode()))

    return pairs, {
        "n_cand_keys": cand_keys.height,
        "n_excluded_cands": n_excluded_cands,
        "n_ref_scans": ref_df.height,
        "n_quarantined": n_quarantined,
        "n_pairs": pairs.height,
    }


def score_c1_matcher_live(
    ckpt_path: Path,
    slots: pl.DataFrame,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    corpus_dir: Path,
    device: torch.device,
    *,
    prob_thresh: float = 0.80,
    weight: float = 35.0,
    min_peaks: int = 2,
    use_fp16: bool = True,
    quarantine: bool = True,
    exclude_same_lib: bool = True,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    allow_cross_polarity: bool = True,
    packed_dir: Path | None = None,
    mat_slate: pl.DataFrame | None = None,
    allow_zero_weight: bool = False,
) -> tuple[np.ndarray, pl.DataFrame, dict]:
    """Run live FP16 `C1BagGraphMatcher` / `C1PeakFormer` / `C1NeuralMatcher` on `slots` against `corpus_dir`.

    Returns
    -------
    `(boost, c1_scores_df, telemetry)` where `boost` is a float64 array aligned 1:1 with `slots`
    (`0.0` for unmatched or below-threshold rows; strictly finite).
    """
    assert_no_forbidden_features(slots.columns, context="serve-c1-matcher-slots")
    t0 = time.monotonic()
    n_rows = slots.height
    zero_boost = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0 or (weight <= 0.0 and not allow_zero_weight):
        return zero_boost, pl.DataFrame(), {"wall_s": 0.0, "n_pairs": 0, "n_boosted_rows": 0, "n_boosted_qids": 0}

    ref_root = check_unsealed(Path(corpus_dir))
    ref_store_dir = ref_root / "spectra_store"
    ref_struct_p = ref_root / "structures.parquet"
    if not ref_store_dir.is_dir() or not ref_struct_p.is_file():
        raise FileNotFoundError(
            f"C1NeuralMatcher corpus missing spectra_store or structures.parquet in {ref_root}"
        )

    ref_store = SpectrumStore(ref_store_dir)
    ref_structs = pl.read_parquet(ref_struct_p)
    pairs, pair_stats = build_live_c1_pairs(
        slots,
        queries_df,
        query_store,
        ref_store,
        ref_structs,
        quarantine=quarantine,
        exclude_same_lib=exclude_same_lib,
        exclude_keys=exclude_keys,
        per_qid_exclude_keys=per_qid_exclude_keys,
        allow_cross_polarity=allow_cross_polarity,
    )
    if pairs.is_empty():
        empty_c1 = pl.DataFrame(
            schema={
                "bag_id": pl.Int64,
                "key": pl.String,
                "c1_prob": pl.Float64,
                "c1_max_n_matched": pl.Int32,
                "c1_boost": pl.Float64,
            }
        )
        return zero_boost, empty_c1, {
            "wall_s": round(time.monotonic() - t0, 3),
            **pair_stats,
            "n_cand_bags": 0,
            "n_boosted_rows": 0,
            "n_boosted_qids": 0,
            "prob_thresh": float(prob_thresh),
            "weight": float(weight),
            "min_peaks": int(min_peaks),
        }

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    model, meta = load_c1_matcher_checkpoint(ckpt_path, device)
    peak_vram_bytes = 0
    ms_obj, mc_obj, k2r = (
        _open_mol_store_for_c1(packed_dir, mat_slate, use_mol_cache_fallback=True)
        if isinstance(model, C1BagGraphMatcher)
        else (None, None, None)
    )
    try:
        c1_df = score_live_c1_pairs(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            use_fp16=use_fp16,
            ref_structures=ref_structs,
            mol_store=ms_obj,
            mol_cache_obj=mc_obj,
            key_to_mol_row=k2r,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
        )
        if device.type == "cuda":
            peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not c1_df.is_empty():
        for chk_col in ("c1_prob", "c1_logit"):
            if chk_col in c1_df.columns:
                arr_c = c1_df[chk_col].cast(pl.Float64).to_numpy()
                if not np.isfinite(arr_c).all():
                    raise RuntimeError(f"C1 matcher produced non-finite {chk_col} values")

    _extra_c1_agg = [
        pl.col(c).max().alias(c)
        for c in (
            "c1_logit",
            "c1_marg_logit",
            "c1_max_pair_logit",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_compat_ce_match_frac",
        )
        if c in c1_df.columns
    ]
    c1_boost = (
        c1_df.with_columns(
            pl.when((pl.col("c1_max_n_matched") >= min_peaks) & (pl.col("c1_prob") >= prob_thresh))
            .then((pl.col("c1_prob").cast(pl.Float64) - float(prob_thresh)) * float(weight))
            .otherwise(0.0)
            .alias("_c1_boost")
        )
        .group_by(["bag_id", "key"])
        .agg(
            pl.col("_c1_boost").max().alias("_c1_boost"),
            pl.col("c1_prob").max().alias("c1_prob"),
            pl.col("c1_max_n_matched").max().alias("c1_max_n_matched"),
            *_extra_c1_agg,
        )
        .with_columns(pl.col("bag_id").cast(pl.Int64).alias("qid"), pl.col("key").cast(pl.String).alias("__c1_key"))
    )

    has_mk = "metric_key" in slots.columns
    has_ik = "ik14" in slots.columns
    base_slots = slots.with_row_index("__slot_idx")
    if has_mk and has_ik:
        b_mk = (
            base_slots.select("__slot_idx", pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String).alias("__c1_key"))
            .join(c1_boost.select("qid", "__c1_key", "_c1_boost"), on=["qid", "__c1_key"], how="left", maintain_order="left")
            ["_c1_boost"]
        )
        b_ik = (
            base_slots.select("__slot_idx", pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String).alias("__c1_key"))
            .join(c1_boost.select("qid", "__c1_key", "_c1_boost"), on=["qid", "__c1_key"], how="left", maintain_order="left")
            ["_c1_boost"]
        )
        boost_arr = pl.DataFrame({"a": b_mk, "b": b_ik}).select(pl.coalesce("a", "b").fill_null(0.0))["a"].to_numpy().astype(np.float64, copy=True)
    else:
        cand_key_col = "metric_key" if has_mk else "ik14"
        aligned = (
            base_slots.select(pl.col("qid").cast(pl.Int64), pl.col(cand_key_col).cast(pl.String).alias("__c1_key"))
            .join(
                c1_boost.select("qid", "__c1_key", "_c1_boost"),
                on=["qid", "__c1_key"],
                how="left",
                maintain_order="left",
            )
        )
        boost_arr = aligned["_c1_boost"].fill_null(0.0).to_numpy().astype(np.float64, copy=True)
    if not np.isfinite(boost_arr).all():
        raise RuntimeError("C1NeuralMatcher live scoring produced non-finite boost values")

    n_boosted_rows = int((boost_arr > 0.0).sum())
    n_boosted_qids = int(c1_boost.filter(pl.col("_c1_boost") > 0.0)["qid"].n_unique())
    n_has_graph = (
        int(c1_df["c1_has_graph"].cast(pl.Boolean).fill_null(False).sum())
        if (not c1_df.is_empty() and "c1_has_graph" in c1_df.columns)
        else 0
    )
    frac_has_graph = round(float(n_has_graph) / max(1, int(c1_df.height)), 4) if not c1_df.is_empty() else 0.0
    telemetry = {
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_vram_gib": round(peak_vram_bytes / (1024**3), 4),
        "model": meta,
        **pair_stats,
        "n_cand_bags": int(c1_df.height),
        "n_has_graph": n_has_graph,
        "frac_has_graph": frac_has_graph,
        "n_boosted_rows": n_boosted_rows,
        "n_boosted_qids": n_boosted_qids,
        "max_boost": round(float(boost_arr.max()), 4) if n_rows else 0.0,
        "prob_thresh": float(prob_thresh),
        "weight": float(weight),
        "min_peaks": int(min_peaks),
        "use_fp16": bool(use_fp16),
    }
    return boost_arr, c1_boost, telemetry


def inject_specembed_c1_candidates(
    slate: pl.DataFrame,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    ref_structures: pl.DataFrame,
    specembed_index_dir: Path,
    *,
    specembed_ckpt: Path | None = None,
    device: torch.device | None = None,
    query_embeddings: np.ndarray | torch.Tensor | None = None,
    query_qids: np.ndarray | None = None,
    max_inject: int = 5,
    min_cos: float = 0.55,
    mass_ppm: float = 20.0,
    mass_min_da: float = 0.01,
    exclude_keys: set[str] | None = None,
    exclude_same_lib: bool = False,
    id_col: str = "qid",
    use_fp16: bool = True,
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Inject up to `max_inject` V4-clean `SpecEmbed-v2` mass-window library candidates into `slate`.

    Queries the precomputed `SpecEmbed-v2` library index (`embeddings.npy` + `keys.parquet`)
    strictly within `max(mass_ppm ppm, mass_min_da Da)` neutral mass around each query bag's
    adduct-corrected neutral mass(es), strictly enforces `exclude_keys` (V4 zero-exposure),
    attaches `c1_se_cos` to both existing and injected rows, and appends up to `max_inject`
    missing library keys with cosine `>= min_cos` so `build_live_c1_pairs` and downstream
    physics/C1 scorers evaluate them cleanly.
    """
    assert_no_forbidden_features(slate.columns, context="inject-specembed-c1-slate")
    t0 = time.monotonic()
    idx_dir = check_unsealed(Path(specembed_index_dir))
    emb_path = idx_dir / "embeddings.npy"
    keys_path = idx_dir / "keys.parquet"
    if not emb_path.is_file() or not keys_path.is_file():
        raise FileNotFoundError(f"SpecEmbed index missing embeddings.npy or keys.parquet in {idx_dir}")

    if slate.is_empty() or queries_df.is_empty():
        out_empty = (
            slate
            if "c1_se_cos" in slate.columns
            else slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("c1_se_cos"))
        )
        return out_empty, {
            "wall_s": round(time.monotonic() - t0, 3),
            "n_queries": 0,
            "n_injected_rows": 0,
            "n_injected_qids": 0,
            "v4_leak_check": 0,
        }

    q_id_col = id_col if id_col in queries_df.columns else "qid"
    active_qids = set(int(q) for q in slate[id_col].drop_nulls().unique().to_list())
    q_sub = queries_df.filter(pl.col(q_id_col).cast(pl.Int64).is_in(sorted(active_qids)))
    if q_sub.is_empty():
        out_empty = (
            slate
            if "c1_se_cos" in slate.columns
            else slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("c1_se_cos"))
        )
        return out_empty, {
            "wall_s": round(time.monotonic() - t0, 3),
            "n_queries": 0,
            "n_injected_rows": 0,
            "n_injected_qids": 0,
            "v4_leak_check": 0,
        }

    # 1. Obtain L2-normalized float32 query embeddings
    if query_embeddings is not None:
        z_arr = (
            query_embeddings.detach().float().cpu().numpy()
            if isinstance(query_embeddings, torch.Tensor)
            else np.asarray(query_embeddings, dtype=np.float32)
        )
        if z_arr.ndim != 2:
            raise ValueError(f"query_embeddings must be 2D (Q, D), got {z_arr.shape}")
        norms = np.linalg.norm(z_arr, axis=1, keepdims=True)
        z_q_np = np.where(norms > 1e-8, z_arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32, copy=False)
        qids_emb = (
            np.asarray(query_qids, dtype=np.int64)
            if query_qids is not None
            else q_sub[q_id_col].cast(pl.Int64).to_numpy()
        )
        if len(qids_emb) != z_q_np.shape[0]:
            raise ValueError(f"query_qids len {len(qids_emb)} != query_embeddings rows {z_q_np.shape[0]}")
    else:
        if specembed_ckpt is None:
            raise ValueError("inject_specembed_c1_candidates requires either query_embeddings or specembed_ckpt")
        from casmi.analogs_embed import (
            encode_query_bags_specembed,
            load_specembed_checkpoint,
            validate_specembed_index_compatibility,
        )

        dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, model_meta = load_specembed_checkpoint(check_unsealed(Path(specembed_ckpt)), dev)
        validate_specembed_index_compatibility(idx_dir, se_ckpt_path=specembed_ckpt, se_model_meta=model_meta)
        try:
            q_enc = q_sub.rename({q_id_col: "qid"}) if q_id_col != "qid" else q_sub
            z_q_t, qids_emb, _ = encode_query_bags_specembed(
                model, q_enc, query_store, dev, use_fp16=(use_fp16 and dev.type == "cuda")
            )
            z_q_np = z_q_t.float().cpu().numpy()
            del z_q_t
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    q_emb_idx = {int(q): i for i, q in enumerate(qids_emb.tolist())}

    # 2. Load read-only mmap SpecEmbed library embeddings & mass-indexed structure metadata
    keys_df = pl.read_parquet(keys_path, columns=["key"]).with_row_index("__emb_idx")
    emb_mm = np.load(emb_path, mmap_mode="r")
    if emb_mm.ndim != 2 or emb_mm.shape[0] != keys_df.height:
        raise ValueError(
            f"SpecEmbed index shape mismatch: embeddings {tuple(emb_mm.shape)} vs keys {keys_df.height}"
        )
    if z_q_np.shape[1] != emb_mm.shape[1]:
        raise ValueError(f"Query embedding dim {z_q_np.shape[1]} != library index dim {emb_mm.shape[1]}")

    key_col = "key" if "key" in ref_structures.columns else "metric_key"
    if key_col not in ref_structures.columns or "smiles" not in ref_structures.columns or "mass" not in ref_structures.columns:
        raise ValueError(
            f"ref_structures missing required columns (key/metric_key, smiles, mass): {ref_structures.columns}"
        )
    has_formula = "formula" in ref_structures.columns
    has_libs = "libs" in ref_structures.columns
    st_cols = [
        pl.col(key_col).cast(pl.String).alias("key"),
        pl.col("smiles").cast(pl.String),
        pl.col("mass").cast(pl.Float64),
    ]
    if has_formula:
        st_cols.append(pl.col("formula").cast(pl.String))
    if has_libs:
        st_cols.append(pl.col("libs"))
    st_clean = (
        ref_structures.select(st_cols)
        .filter(
            pl.col("key").is_not_null()
            & (pl.col("key").str.len_bytes() == 14)
            & pl.col("smiles").is_not_null()
            & (pl.col("smiles") != "")
            & pl.col("mass").is_finite()
            & (pl.col("mass") > 0.0)
        )
        .unique(subset=["key"], keep="first")
    )
    excl = set(str(k) for k in exclude_keys) if exclude_keys else set()
    lib_df = keys_df.join(st_clean, on="key", how="inner")
    if excl:
        lib_df = lib_df.filter(~pl.col("key").is_in(pl.Series(sorted(excl), dtype=pl.String).implode()))
    lib_df = lib_df.sort("mass")

    if lib_df.is_empty():
        out_empty = (
            slate
            if "c1_se_cos" in slate.columns
            else slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("c1_se_cos"))
        )
        return out_empty, {
            "wall_s": round(time.monotonic() - t0, 3),
            "n_queries": len(active_qids),
            "n_injected_rows": 0,
            "n_injected_qids": 0,
            "v4_leak_check": 0,
        }

    lib_masses = lib_df["mass"].to_numpy().astype(np.float64, copy=False)
    lib_emb_idx = lib_df["__emb_idx"].to_numpy().astype(np.int64, copy=False)
    lib_keys = lib_df["key"].to_list()
    lib_smiles = lib_df["smiles"].to_list()
    lib_formulas = lib_df["formula"].to_list() if has_formula else [""] * len(lib_keys)
    lib_libs_list = lib_df["libs"].to_list() if (exclude_same_lib and has_libs) else None

    # 3. Compute per-query neutral masses (and optional query library set)
    qmeta = query_store.meta
    q_adducts = qmeta["adduct"].cast(pl.String).to_list()
    q_pmz = np.asarray(query_store.precursor_mz, dtype=np.float64)
    q_libs_col = (
        qmeta["lib"].cast(pl.String).replace(LIB_ALIASES).to_list()
        if (exclude_same_lib and "lib" in qmeta.columns)
        else None
    )
    ad_offsets = _adduct_neutral_offsets(qmeta["adduct"].cast(pl.String))
    n_store = len(query_store)

    q_neus_by_qid: dict[int, list[float]] = {}
    q_libs_by_qid: dict[int, set[str]] = {}
    for q_val, sps in q_sub.select(pl.col(q_id_col).cast(pl.Int64), "spectra").iter_rows():
        qi = int(q_val)
        if qi not in q_emb_idx or not sps:
            continue
        neus: list[float] = []
        qlibs: set[str] = set()
        for r in sps:
            if r is None:
                continue
            ri = int(r)
            if 0 <= ri < n_store:
                pm = float(q_pmz[ri])
                off = ad_offsets.get(str(q_adducts[ri] or ""))
                if np.isfinite(pm) and pm > 0.0 and off is not None:
                    nm = pm + off
                    if nm > 0.0 and not any(abs(nm - prev) <= 1e-3 for prev in neus):
                        neus.append(nm)
                if q_libs_col is not None and q_libs_col[ri] is not None:
                    qlibs.add(str(q_libs_col[ri]))
        if neus:
            q_neus_by_qid[qi] = neus
            if qlibs:
                q_libs_by_qid[qi] = qlibs

    # 4. Existing (qid, key) membership for deduplication & existing-row c1_se_cos attachment
    has_mk = "metric_key" in slate.columns
    has_ik = "ik14" in slate.columns
    existing_keys_by_q: dict[int, set[str]] = {}
    sel_existing = [pl.col(id_col).cast(pl.Int64).alias("__q")]
    if has_mk:
        sel_existing.append(pl.col("metric_key").cast(pl.String).alias("__mk"))
    if has_ik:
        sel_existing.append(pl.col("ik14").cast(pl.String).alias("__ik"))
    for row_t in slate.select(sel_existing).iter_rows():
        qi = int(row_t[0])
        s_set = existing_keys_by_q.setdefault(qi, set())
        for kv in row_t[1:]:
            if kv:
                s_set.add(str(kv))

    # 5. Narrow mass-window SpecEmbed-v2 cosine search per query
    inj_rows: list[tuple[int, str, str, str, float]] = []
    existing_cos_rows: list[tuple[int, str, float]] = []
    n_injected_qids = 0
    v4_leaks = 0
    ppm_frac = float(mass_ppm) * 1e-6
    min_da_f = float(mass_min_da)
    min_cos_f = float(min_cos)
    cap_inj = max(0, int(max_inject))

    for qi in sorted(q_neus_by_qid.keys()):
        zq = z_q_np[q_emb_idx[qi]]
        if not np.isfinite(zq).all() or float(np.dot(zq, zq)) <= 1e-12:
            continue
        pos_chunks: list[np.ndarray] = []
        for nm in q_neus_by_qid[qi]:
            tol = max(ppm_frac * nm, min_da_f)
            lo = int(np.searchsorted(lib_masses, nm - tol, side="left"))
            hi = int(np.searchsorted(lib_masses, nm + tol, side="right"))
            if hi > lo:
                pos_chunks.append(np.arange(lo, hi, dtype=np.int64))
        if not pos_chunks:
            continue
        pos = pos_chunks[0] if len(pos_chunks) == 1 else np.unique(np.concatenate(pos_chunks))
        z_sub = np.asarray(emb_mm[lib_emb_idx[pos]], dtype=np.float32)
        sims = z_sub @ zq

        ex_set = existing_keys_by_q.get(qi, set())
        qlibs = q_libs_by_qid.get(qi, set()) if exclude_same_lib else set()
        new_cands: list[tuple[float, str, str, str]] = []
        for p_i, sim_v in zip(pos.tolist(), sims.tolist(), strict=True):
            if not np.isfinite(sim_v):
                continue
            k_str = lib_keys[p_i]
            if k_str in ex_set:
                if sim_v > 0.0:
                    existing_cos_rows.append((qi, k_str, float(sim_v)))
                continue
            if sim_v < min_cos_f or cap_inj == 0:
                continue
            if excl and k_str in excl:
                v4_leaks += 1
                continue
            if qlibs and lib_libs_list is not None:
                r_libs = lib_libs_list[p_i]
                if r_libs:
                    norm_r = {LIB_ALIASES.get(str(x), str(x)) for x in r_libs if x is not None}
                    if norm_r and norm_r.issubset(qlibs):
                        continue
            new_cands.append((float(sim_v), k_str, lib_smiles[p_i], lib_formulas[p_i] or ""))

        if new_cands:
            new_cands.sort(key=lambda t: (-t[0], t[1]))
            chosen = new_cands[:cap_inj]
            n_injected_qids += 1
            for sim_v, k_str, smi_str, form_str in chosen:
                if excl and k_str in excl:
                    v4_leaks += 1
                    continue
                inj_rows.append((qi, k_str, smi_str, form_str, sim_v))

    if v4_leaks > 0:
        raise RuntimeError(f"V4 leak violation in inject_specembed_c1_candidates: {v4_leaks} excluded keys leaked")

    # 6. Attach c1_se_cos onto existing slate rows
    base = slate.drop("c1_se_cos") if "c1_se_cos" in slate.columns else slate
    if existing_cos_rows:
        cos_df = (
            pl.DataFrame(
                existing_cos_rows,
                schema={id_col: pl.Int64, "__se_key": pl.String, "__se_cos": pl.Float64},
                orient="row",
            )
            .group_by([id_col, "__se_key"])
            .agg(pl.col("__se_cos").max())
        )
        base_idx = base.with_row_index("__se_ridx")
        if has_mk and has_ik:
            c_mk = (
                base_idx.select("__se_ridx", pl.col(id_col).cast(pl.Int64), pl.col("metric_key").cast(pl.String).alias("__se_key"))
                .join(cos_df, on=[id_col, "__se_key"], how="left", maintain_order="left")["__se_cos"]
            )
            c_ik = (
                base_idx.select("__se_ridx", pl.col(id_col).cast(pl.Int64), pl.col("ik14").cast(pl.String).alias("__se_key"))
                .join(cos_df, on=[id_col, "__se_key"], how="left", maintain_order="left")["__se_cos"]
            )
            se_col = pl.DataFrame({"a": c_mk, "b": c_ik}).select(pl.coalesce("a", "b").fill_null(0.0))["a"].rename("c1_se_cos")
            base = base.with_columns(se_col)
        else:
            kcol = "metric_key" if has_mk else "ik14"
            c_al = (
                base_idx.select(pl.col(id_col).cast(pl.Int64), pl.col(kcol).cast(pl.String).alias("__se_key"))
                .join(cos_df, on=[id_col, "__se_key"], how="left", maintain_order="left")["__se_cos"]
                .fill_null(0.0)
                .rename("c1_se_cos")
            )
            base = base.with_columns(c_al)
    else:
        base = base.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("c1_se_cos"))

    # 7. Append schema-aligned injected rows
    if inj_rows:
        n_inj = len(inj_rows)
        inj_data: dict[str, pl.Series] = {}
        max_existing_row = int(base["row"].max() or -1) if "row" in base.columns and base.height > 0 else -1
        for col_name, dtype in base.schema.items():
            if col_name == id_col:
                inj_data[col_name] = pl.Series(col_name, [r[0] for r in inj_rows], dtype=dtype)
            elif col_name == "smiles":
                inj_data[col_name] = pl.Series(col_name, [r[2] for r in inj_rows], dtype=dtype)
            elif col_name in ("ik14", "metric_key"):
                inj_data[col_name] = pl.Series(col_name, [r[1] for r in inj_rows], dtype=dtype)
            elif col_name == "formula":
                inj_data[col_name] = pl.Series(col_name, [r[3] for r in inj_rows], dtype=dtype)
            elif col_name in ("member", "is_member", "in_library"):
                inj_data[col_name] = pl.Series(col_name, [True] * n_inj, dtype=dtype)
            elif col_name in ("written", "generated", "hyp", "is_edit", "is_written"):
                inj_data[col_name] = pl.Series(col_name, [False] * n_inj, dtype=dtype)
            elif col_name == "c1_se_cos":
                inj_data[col_name] = pl.Series(col_name, [r[4] for r in inj_rows], dtype=pl.Float64)
            elif col_name == "row":
                inj_data[col_name] = pl.Series(
                    col_name,
                    [max_existing_row + 1 + idx for idx in range(n_inj)],
                    dtype=dtype,
                )
            else:
                inj_data[col_name] = pl.Series(col_name, [None] * n_inj, dtype=dtype)
        inj_df = pl.DataFrame(inj_data)
        out_slate = pl.concat([base, inj_df], how="vertical")
    else:
        out_slate = base

    telemetry: dict[str, object] = {
        "wall_s": round(time.monotonic() - t0, 3),
        "n_queries": len(q_neus_by_qid),
        "n_injected_rows": len(inj_rows),
        "n_injected_qids": n_injected_qids,
        "mean_injected_per_q": round(len(inj_rows) / max(1, len(q_neus_by_qid)), 4),
        "max_inject": cap_inj,
        "min_cos": min_cos_f,
        "mass_ppm": float(mass_ppm),
        "mass_min_da": min_da_f,
        "v4_leak_check": v4_leaks,
    }
    return out_slate, telemetry


def build_live_c1_store(
    ckpt_path: Path,
    mat_slate: pl.DataFrame,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    ref_structures: pl.DataFrame,
    device: torch.device,
    *,
    use_fp16: bool = True,
    quarantine: bool = True,
    exclude_same_lib: bool = True,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    allow_cross_polarity: bool = True,
    id_col: str = "qid",
    min_prob: float = 0.0,
    margin_gate: bool = False,
    margin_min_prob: float = 0.50,
    margin_min_gap: float = 0.15,
    margin_min_peaks: int = 3,
    precomputed_pairs: pl.DataFrame | None = None,
    precomputed_pair_stats: dict | None = None,
    c1_mapped_out: list[pl.DataFrame] | None = None,
    packed_dir: Path | None = None,
) -> tuple[C1CandidateStore, dict]:
    """Build a live V4-clean `C1CandidateStore` for `SpecUni` Stage-2b using `C1NeuralMatcher` or `C1PeakFormer`.

    Maps `(bag_id, key) -> (id_col, row)` onto `mat_slate`'s packed row IDs and returns
    `(c1_store, telemetry)`. Zero-pair shards return `C1CandidateStore.empty()` (never `None`) so
    downstream exact-donor gating fails closed. Zero-matched-peak candidates retain exact `0.0` probability.
    """
    assert_no_forbidden_features(mat_slate.columns, context="serve-c1-store-slate")
    t0 = time.monotonic()
    if precomputed_pairs is not None:
        exp_g, exp_pq, _, _ = expand_exclusions_via_structures(
            ref_structures,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
        )
        pairs, n_pre_excl = _filter_pairs_by_exclusions(
            precomputed_pairs,
            exclude_keys=exp_g or None,
            per_qid_exclude_keys=exp_pq or None,
            id_col="bag_id",
            key_col="key",
        )
        pair_stats = dict(precomputed_pair_stats or {"n_pairs": int(pairs.height)})
        if n_pre_excl:
            pair_stats["n_excluded_precomputed_pairs"] = n_pre_excl
            pair_stats["n_pairs"] = int(pairs.height)
    else:
        pairs, pair_stats = build_live_c1_pairs(
            mat_slate,
            queries_df,
            query_store,
            ref_store,
            ref_structures,
            quarantine=quarantine,
            exclude_same_lib=exclude_same_lib,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
            allow_cross_polarity=allow_cross_polarity,
            id_col=id_col,
        )
    if pairs.is_empty():
        return C1CandidateStore.empty(), {
            "wall_s": round(time.monotonic() - t0, 3),
            "peak_vram_gib": 0.0,
            "arch": None,
            "n_cand_bags": 0,
            "n_mapped_rows": 0,
            "n_active_c1": 0,
            "n_missing_graph": 0,
            **pair_stats,
        }

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    model, meta = load_c1_matcher_checkpoint(ckpt_path, device)
    peak_vram_bytes = 0
    ms_obj, mc_obj, k2r = (
        _open_mol_store_for_c1(packed_dir, mat_slate, use_mol_cache_fallback=True)
        if isinstance(model, C1BagGraphMatcher)
        else (None, None, None)
    )
    try:
        c1_df = score_live_c1_pairs(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            use_fp16=use_fp16,
            ref_structures=ref_structures,
            mol_store=ms_obj,
            mol_cache_obj=mc_obj,
            key_to_mol_row=k2r,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
        )
        if device.type == "cuda":
            peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    store: C1CandidateStore = C1CandidateStore.empty()
    n_mapped = 0
    n_active = 0
    n_ge_050 = 0
    n_ge_070 = 0
    n_ge_080 = 0
    n_missing_graph = 0
    if not c1_df.is_empty():
        if "c1_has_graph" in c1_df.columns:
            n_missing_graph = int((~c1_df["c1_has_graph"].fill_null(False)).sum())
        for chk_col in ("c1_prob", "c1_logit"):
            if chk_col in c1_df.columns:
                arr_c = c1_df[chk_col].cast(pl.Float64).to_numpy()
                if not np.isfinite(arr_c).all():
                    raise RuntimeError(f"build_live_c1_store produced non-finite {chk_col} values")
        key_parts: list[pl.DataFrame] = []
        if "metric_key" in mat_slate.columns:
            key_parts.append(
                mat_slate.select(
                    pl.col(id_col).cast(pl.Int64).alias(id_col),
                    pl.col("metric_key").cast(pl.String).alias("__c1_key"),
                    "row",
                    pl.lit(0, dtype=pl.Int8).alias("__key_prio"),
                )
            )
        if "ik14" in mat_slate.columns:
            key_parts.append(
                mat_slate.select(
                    pl.col(id_col).cast(pl.Int64).alias(id_col),
                    pl.col("ik14").cast(pl.String).alias("__c1_key"),
                    "row",
                    pl.lit(1, dtype=pl.Int8).alias("__key_prio"),
                )
            )
        slate_keys = (
            pl.concat(key_parts, how="vertical")
            .filter(pl.col("__c1_key").is_not_null())
            .sort([id_col, "row", "__key_prio"])
            .unique([id_col, "row", "__c1_key"], keep="first")
        )
        c1_mapped = (
            c1_df.drop("row")
            .with_columns(pl.col("bag_id").cast(pl.Int64), pl.col("key").cast(pl.String))
            .rename({"bag_id": id_col, "key": "__c1_key"})
            .join(slate_keys, on=[id_col, "__c1_key"], how="inner")
            .sort([id_col, "row", "__key_prio", "c1_prob"], descending=[False, False, False, True])
            .unique([id_col, "row"], keep="first")
            .drop("__key_prio")
            .rename({"__c1_key": "ik14"})
        )
        n_mapped = int(c1_mapped.height)
        if not c1_mapped.is_empty():
            if c1_mapped_out is not None:
                c1_mapped_out.append(c1_mapped)
            store = C1CandidateStore.from_dataframe(
                c1_mapped,
                id_col=id_col,
                min_prob=min_prob,
                margin_gate=margin_gate,
                margin_min_prob=margin_min_prob,
                margin_min_gap=margin_min_gap,
                margin_min_peaks=margin_min_peaks,
            )
            probs = c1_mapped["c1_prob"].to_numpy()
            n_ge_050 = int((probs >= 0.50).sum())
            n_ge_070 = int((probs >= 0.70).sum())
            n_ge_080 = int((probs >= 0.80).sum())
            n_active = int((store.feats[:, 4] > 0.5).sum())

    telemetry = {
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_vram_gib": round(peak_vram_bytes / (1024**3), 4),
        "arch": meta.get("arch"),
        "model": meta,
        "min_prob": float(min_prob),
        "margin_gate": bool(margin_gate),
        "margin_min_prob": float(margin_min_prob),
        "margin_min_gap": float(margin_min_gap),
        "margin_min_peaks": int(margin_min_peaks),
        "n_cand_bags": int(c1_df.height),
        "n_mapped_rows": n_mapped,
        "n_active_c1": n_active,
        "n_ge_050": n_ge_050,
        "n_ge_070": n_ge_070,
        "n_ge_080": n_ge_080,
        "n_missing_graph": n_missing_graph,
        **pair_stats,
    }
    return store, telemetry


def filter_h2_alias_closure(
    open_structs: pl.DataFrame,
    h2_drop: np.ndarray,
    *,
    workers: int = 1,
) -> tuple[pl.DataFrame, set[str], set[int], dict[str, int]]:
    """Apply full `casmi.chem.metric_keys()` + `train_ik14s` opaque-H2 alias-closure filtering.

    Matches `scripts/forward_v6/build_libopen2_epoch.py:filter_clean_libopen2_structures`:
      1. Builds `h2_alias_keys` from masked (`h2_drop == True`) rows' `key`, `train_ik14s`, AND
         canonical `metric_keys(smiles)`.
      2. Rejects any surviving (`~h2_drop`) owner whose `key`, `train_ik14s`, OR canonical
         `metric_keys(smiles)` hits `h2_alias_keys`.
      3. Returns `(clean_structs, h2_alias_keys, h2_blocked_mol_ids, stats)` with verified
         `h2_alias_closure_leak_check == 0`.
    """
    from casmi.specuni.expanded_data import canonical_metric_keys_for_smiles

    if open_structs.height != len(h2_drop):
        raise RuntimeError(f"structures height {open_structs.height} != h2_drop len {len(h2_drop)}")
    drop_arr = np.asarray(h2_drop, dtype=np.bool_)
    kcol = "key" if "key" in open_structs.columns else "metric_key"
    dropped_df = open_structs.filter(pl.Series(drop_arr))
    surv_df = open_structs.filter(pl.Series(~drop_arr))

    h2_alias_keys: set[str] = {str(k).strip()[:14] for k in dropped_df[kcol].drop_nulls().to_list() if k and str(k).strip()}
    if "train_ik14s" in dropped_df.columns:
        for al in dropped_df["train_ik14s"].drop_nulls().to_list():
            for a in al:
                s = str(a).strip()[:14]
                if s:
                    h2_alias_keys.add(s)
    if "smiles" in dropped_df.columns:
        drop_sm = [str(s) for s in dropped_df["smiles"].drop_nulls().to_list() if s]
        if drop_sm:
            h2_alias_keys.update(
                str(k).strip()[:14] for k in canonical_metric_keys_for_smiles(drop_sm, workers=workers) if k
            )

    n_surv = surv_df.height
    keep_mask = np.ones(n_surv, dtype=np.bool_)
    surv_keys = surv_df[kcol].to_list()
    surv_tiks = surv_df["train_ik14s"].to_list() if "train_ik14s" in surv_df.columns else [None] * n_surv
    surv_mkeys: list[str] = [""] * n_surv
    if "smiles" in surv_df.columns and n_surv > 0:
        surv_sm_all = surv_df["smiles"].to_list()
        non_empty_pos = [pos for pos, s in enumerate(surv_sm_all) if s and str(s).strip()]
        if non_empty_pos:
            mkeys = canonical_metric_keys_for_smiles(
                [str(surv_sm_all[p]) for p in non_empty_pos], workers=workers
            )
            for p_loc, mk in zip(non_empty_pos, mkeys, strict=True):
                if mk:
                    surv_mkeys[p_loc] = str(mk).strip()[:14]

    # Build per-owner alias set {stored_key, canonical_metric_key(smiles), *train_ik14s}
    row_aliases: list[set[str]] = []
    for i in range(n_surv):
        s_i: set[str] = set()
        kv = surv_keys[i]
        if kv:
            ks = str(kv).strip()[:14]
            if ks:
                s_i.add(ks)
        if surv_mkeys[i]:
            s_i.add(surv_mkeys[i])
        al = surv_tiks[i]
        if al:
            for a in al:
                sa = str(a).strip()[:14]
                if sa:
                    s_i.add(sa)
        row_aliases.append(s_i)

    # True fixed-point alias-closure loop (handles arbitrary multi-hop alias chains A -> B -> C)
    changed = True
    while changed:
        changed = False
        for i in range(n_surv):
            if keep_mask[i] and (row_aliases[i] & h2_alias_keys):
                keep_mask[i] = False
                h2_alias_keys.update(row_aliases[i])
                changed = True

    n_alias_dropped_post_mask = int((~keep_mask).sum())
    clean_structs = surv_df.filter(pl.Series(keep_mask))
    h2_blocked_mol_ids: set[int] = set()
    if "mol_id" in open_structs.columns:
        h2_blocked_mol_ids.update(int(x) for x in dropped_df["mol_id"].to_list())
        if n_alias_dropped_post_mask > 0:
            post_dropped = surv_df.filter(pl.Series(~keep_mask))
            h2_blocked_mol_ids.update(int(x) for x in post_dropped["mol_id"].to_list())

    # Explicit post-filter zero-leak check across ALL aliases of surviving owners
    leak_cnt = sum(1 for i in range(n_surv) if keep_mask[i] and (row_aliases[i] & h2_alias_keys))
    assert leak_cnt == 0, f"H2 alias-closure leak detected: {leak_cnt}"

    stats = {
        "n_structs_total": int(open_structs.height),
        "n_structs_h2_masked": int(drop_arr.sum()),
        "n_alias_dropped_post_mask": n_alias_dropped_post_mask,
        "n_structs_clean": int(clean_structs.height),
        "n_h2_alias_keys": int(len(h2_alias_keys)),
        "h2_alias_closure_leak_check": int(leak_cnt),
    }
    return clean_structs, h2_alias_keys, h2_blocked_mol_ids, stats


def build_same_precursor_derangement(
    bags_df: pl.DataFrame,
    qstore: SpectrumStore,
    *,
    id_col: str = "bag_id",
    precursor_da: float = 0.05,
    truth_keys: Mapping[int, str] | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Build a deterministic same-polarity, within-`precursor_da` fixed-point-free SwapGuard derangement.

    Pairs each query bag with a DIFFERENT query bag having the same dominant polarity and neutral mass
    within `precursor_da` (and different `truth_key` when provided), so SwapGuard stresses thousands of
    precursor-compatible foreign-spectrum pairs rather than failing precursor mass windows.
    """
    from casmi.isoformer.c1_matcher import build_adduct_carrier_table

    car_tbl, pol_tbl = build_adduct_carrier_table(qstore.adducts.names)
    ad_all = np.asarray(qstore.adduct_id, dtype=np.int64)
    pmz_all = np.asarray(qstore.precursor_mz, dtype=np.float64)

    items: list[tuple[int, float, int, str, frozenset[int]]] = []  # (pol, neutral_mass, bag_id, truth_key, scan_set)
    for bid_raw, sps in bags_df.select(id_col, "spectra").iter_rows():
        bid = int(bid_raw)
        rows = np.asarray([int(x) for x in sps if x is not None], dtype=np.int64)
        if len(rows) == 0:
            continue
        scan_set = frozenset(int(x) for x in rows.tolist())
        ads = ad_all[rows]
        ok = (ads >= 0) & (ads < len(car_tbl))
        if not ok.any():
            continue
        rows_ok = rows[ok]
        ads_ok = ads[ok]
        neu = pmz_all[rows_ok] - car_tbl[ads_ok]
        fin = np.isfinite(neu) & (neu > 20.0)
        if not fin.any():
            continue
        nm = float(np.median(neu[fin]))
        pols = pol_tbl[ads_ok[fin]]
        dom_pol = 1 if int((pols >= 0).sum()) >= int((pols < 0).sum()) else -1
        tk = str(truth_keys.get(bid, "")) if truth_keys is not None else ""
        items.append((dom_pol, nm, bid, tk, scan_set))

    items.sort(key=lambda t: (t[0], t[1], t[2]))
    shift_map: dict[int, int] = {}
    matched_dst_ids: set[int] = set()
    n_compat_swaps = 0

    # Group by polarity and form disjoint pairs / 3-cycles strictly within `precursor_da`,
    # requiring strictly DISJOINT scan sets (`scan_set_a.isdisjoint(scan_set_b)`)!
    by_pol: dict[int, list[tuple[float, int, str, frozenset[int]]]] = {}
    for pol, nm, bid, tk, sset in items:
        by_pol.setdefault(pol, []).append((nm, bid, tk, sset))

    for _pol, arr in by_pol.items():
        n = len(arr)
        used = [False] * n
        cycles: list[list[int]] = []
        for i in range(n):
            if used[i]:
                continue
            nm_i, bid_i, tk_i, sset_i = arr[i]
            # Find nearest unused neighbor j > i within precursor_da (different truth_key & strictly disjoint scans)
            best_j = -1
            for j in range(i + 1, n):
                if arr[j][0] - nm_i > precursor_da:
                    break
                if used[j]:
                    continue
                if tk_i and arr[j][2] and arr[j][2] == tk_i:
                    continue
                if not sset_i.isdisjoint(arr[j][3]):
                    continue
                best_j = j
                break
            if best_j >= 0:
                used[i] = True
                used[best_j] = True
                cycles.append([i, best_j])
            elif cycles:
                last_c = cycles[-1]
                if all(
                    abs(nm_i - arr[m][0]) <= precursor_da
                    and (not tk_i or arr[m][2] != tk_i)
                    and sset_i.isdisjoint(arr[m][3])
                    for m in last_c
                ):
                    used[i] = True
                    last_c.append(i)

        for cyc in cycles:
            m = len(cyc)
            for idx_c in range(m):
                src_bid = arr[cyc[idx_c]][1]
                dst_bid = arr[cyc[(idx_c + 1) % m]][1]
                shift_map[src_bid] = dst_bid
                matched_dst_ids.add(dst_bid)
                n_compat_swaps += 1

    # Fallback derangement for isolated bags (tracked separately via `sg_matched_precursor=False`!)
    all_bids = [int(x) for x in bags_df[id_col].sort().to_list()]
    unmapped = [b for b in all_bids if b not in shift_map]
    if len(unmapped) >= 2:
        for i, b in enumerate(unmapped):
            shift_map[b] = unmapped[(i + 1) % len(unmapped)]
    elif len(unmapped) == 1 and len(all_bids) >= 2:
        b0 = unmapped[0]
        partner = next(k for k in shift_map if k != b0)
        old_dst = shift_map[partner]
        shift_map[partner] = b0
        shift_map[b0] = old_dst
        matched_dst_ids.discard(b0)
        matched_dst_ids.discard(old_dst)

    perm_df = bags_df.with_columns(
        pl.col(id_col).cast(pl.Int64).replace_strict(shift_map).alias(id_col),
    ).with_columns(
        pl.col(id_col).is_in(sorted(matched_dst_ids)).alias("sg_matched_precursor"),
    )
    n_matched_final = int(perm_df["sg_matched_precursor"].sum())
    return perm_df, {
        "n_total_bags": int(bags_df.height),
        "n_same_precursor_deranged": n_matched_final,
        "n_unmatched_fallback": int(bags_df.height - n_matched_final),
        "n_fixed_points": int(sum(1 for k, v in shift_map.items() if k == v)),
    }
