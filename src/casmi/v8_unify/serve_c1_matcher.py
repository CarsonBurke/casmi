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
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import parse_adduct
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
from casmi.spectra import LIB_ALIASES, SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features


def _is_peakformer_cfg(cfg_dict: dict) -> bool:
    """Return True iff `cfg_dict` belongs to a `C1PeakFormer` checkpoint."""
    return "n_cross_layers" in cfg_dict or "p_max" in cfg_dict


def load_c1_matcher_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[C1NeuralMatcher | C1PeakFormer, dict]:
    """Load a `C1NeuralMatcher` or `C1PeakFormer` checkpoint onto `device` in strict eval mode."""
    p = check_unsealed(Path(ckpt_path))
    if not p.is_file():
        raise FileNotFoundError(f"C1 matcher checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg_raw = ck["cfg"]
    sd = ck["state_dict"] if "state_dict" in ck else ck["model"]
    if _is_peakformer_cfg(cfg_raw):
        cfg_pf = C1PeakFormerConfig.from_dict(cfg_raw)
        model: C1NeuralMatcher | C1PeakFormer = C1PeakFormer(cfg_pf).to(device)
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


def score_live_c1_pairs(
    pairs: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    model: C1NeuralMatcher | C1PeakFormer,
    device: torch.device,
    *,
    use_fp16: bool = True,
) -> pl.DataFrame:
    """Score live `(bag_id, row, key, query_row, lib_row)` pairs with `C1NeuralMatcher` or `C1PeakFormer`."""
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


def build_live_c1_pairs(
    cands: pl.DataFrame,
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    ref_structures: pl.DataFrame,
    *,
    precursor_da: float = 0.02,
    quarantine: bool = True,
    exclude_same_lib: bool = True,
    exclude_keys: set[str] | None = None,
    allow_cross_polarity: bool = True,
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

    # Match tautomer-canonical `metric_key` first (matches `library_open_v2/structures.parquet["key"]`),
    # falling back to raw `ik14` when `metric_key` is absent from `ref_structures` (e.g. non-canonical refs).
    has_mk = "metric_key" in cands.columns
    has_ik = "ik14" in cands.columns
    if not has_mk and not has_ik:
        raise ValueError(f"cands missing metric_key/ik14 columns: {cands.columns}")
    ref_valid_keys = (
        ref_structures.select(pl.col(key_col).cast(pl.String).alias("key"))
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .unique()
    )
    q_id_col = id_col if id_col in queries_df.columns else "qid"
    if has_mk and has_ik:
        mk_expr = pl.col("metric_key").cast(pl.String)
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
        cand_key_col = "metric_key" if has_mk else "ik14"
        key_expr = pl.col(cand_key_col).cast(pl.String).alias("key")
    cand_keys = (
        cands.select(
            pl.col(id_col).cast(pl.Int64).alias("bag_id"),
            key_expr,
        )
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .unique(["bag_id", "key"])
        .sort(["bag_id", "key"])
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
    )
    if exclude_keys:
        cand_keys = cand_keys.filter(~pl.col("key").is_in(pl.Series(sorted(exclude_keys), dtype=pl.String).implode()))
    if cand_keys.is_empty():
        return pl.DataFrame(schema=empty_schema), {"n_cand_keys": 0, "n_ref_scans": 0, "n_quarantined": 0, "n_pairs": 0}

    wanted_keys = cand_keys.select("key").unique()
    ref_owners = (
        ref_structures.select(pl.col("mol_id").cast(pl.Int64), pl.col(key_col).cast(pl.String).alias("key"))
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        .join(wanted_keys, on="key", how="semi")
    )
    if ref_owners.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "n_cand_keys": cand_keys.height,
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
            pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
    )
    if "lib" in ref_filt.columns:
        ref_filt = ref_filt.with_columns(r_lib=pl.col("lib").cast(pl.String).replace(LIB_ALIASES))
    else:
        ref_filt = ref_filt.with_columns(r_lib=pl.lit(None, dtype=pl.String))
    ref_df = ref_filt.select(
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
    matched = (
        cand_keys.join(q_df, on="bag_id", how="inner")
        .join(ref_df, on=join_keys, how="inner")
        .filter(
            ((pl.col("q_adduct") == pl.col("r_adduct")) & ((pl.col("q_prec") - pl.col("r_prec")).abs() <= precursor_da))
            | ((pl.col("q_neu") - pl.col("r_neu")).abs() <= precursor_da)
        )
    )
    if exclude_same_lib:
        matched = matched.filter(
            pl.col("q_lib").is_null() | pl.col("r_lib").is_null() | (pl.col("q_lib") != pl.col("r_lib"))
        )

    pairs = matched.select("bag_id", "row", "key", "query_row", "lib_row").unique()
    n_quarantined = 0
    if quarantine and not pairs.is_empty():
        used_q = pairs["query_row"].unique().to_numpy().astype(np.int64)
        used_r = pairs["lib_row"].unique().to_numpy().astype(np.int64)
        veto = quarantine_donors(query_store, ref_store, used_q, used_r)
        if len(veto) > 0:
            n_quarantined = int(len(veto))
            pairs = pairs.filter(~pl.col("lib_row").is_in(pl.Series(veto, dtype=pl.Int64).implode()))

    return pairs, {
        "n_cand_keys": cand_keys.height,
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
    exclude_keys: set[str] | None = None,
    allow_cross_polarity: bool = True,
) -> tuple[np.ndarray, pl.DataFrame, dict]:
    """Run live FP16 `C1NeuralMatcher v2` on `slots` against `corpus_dir` and return per-row additive boost.

    Returns
    -------
    `(boost, c1_scores_df, telemetry)` where `boost` is a float64 array aligned 1:1 with `slots`
    (`0.0` for unmatched or below-threshold rows; strictly finite).
    """
    assert_no_forbidden_features(slots.columns, context="serve-c1-matcher-slots")
    t0 = time.monotonic()
    n_rows = slots.height
    zero_boost = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0 or weight <= 0.0:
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
        allow_cross_polarity=allow_cross_polarity,
    )
    if pairs.is_empty():
        return zero_boost, pl.DataFrame(), {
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
    try:
        c1_df = score_live_c1_pairs(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            use_fp16=use_fp16,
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
    telemetry = {
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_vram_gib": round(peak_vram_bytes / (1024**3), 4),
        "model": meta,
        **pair_stats,
        "n_cand_bags": int(c1_df.height),
        "n_boosted_rows": n_boosted_rows,
        "n_boosted_qids": n_boosted_qids,
        "max_boost": round(float(boost_arr.max()), 4) if n_rows else 0.0,
        "prob_thresh": float(prob_thresh),
        "weight": float(weight),
        "min_peaks": int(min_peaks),
        "use_fp16": bool(use_fp16),
    }
    return boost_arr, c1_boost, telemetry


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
    exclude_keys: set[str] | None = None,
    allow_cross_polarity: bool = True,
    id_col: str = "qid",
    min_prob: float = 0.0,
    precomputed_pairs: pl.DataFrame | None = None,
    precomputed_pair_stats: dict | None = None,
    c1_mapped_out: list[pl.DataFrame] | None = None,
) -> tuple[C1CandidateStore | None, dict]:
    """Build a live V4-clean `C1CandidateStore` for `SpecUni` Stage-2b using `C1NeuralMatcher` or `C1PeakFormer`.

    Maps `(bag_id, key) -> (id_col, row)` onto `mat_slate`'s packed row IDs and returns
    `(c1_store, telemetry)`. Zero-matched-peak candidates retain exact `0.0` probability.
    """
    assert_no_forbidden_features(mat_slate.columns, context="serve-c1-store-slate")
    t0 = time.monotonic()
    if precomputed_pairs is not None:
        pairs = precomputed_pairs
        pair_stats = dict(precomputed_pair_stats or {"n_pairs": int(pairs.height)})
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
            allow_cross_polarity=allow_cross_polarity,
            id_col=id_col,
        )
    if pairs.is_empty():
        return None, {
            "wall_s": round(time.monotonic() - t0, 3),
            "peak_vram_gib": 0.0,
            "arch": None,
            "n_cand_bags": 0,
            "n_mapped_rows": 0,
            **pair_stats,
        }

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    model, meta = load_c1_matcher_checkpoint(ckpt_path, device)
    peak_vram_bytes = 0
    try:
        c1_df = score_live_c1_pairs(
            pairs,
            query_store,
            ref_store,
            model,
            device,
            use_fp16=use_fp16,
        )
        if device.type == "cuda":
            peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    store: C1CandidateStore | None = None
    n_mapped = 0
    n_active = 0
    n_ge_050 = 0
    n_ge_070 = 0
    n_ge_080 = 0
    if not c1_df.is_empty():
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
            store = C1CandidateStore.from_dataframe(c1_mapped, id_col=id_col, min_prob=min_prob)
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
        "n_cand_bags": int(c1_df.height),
        "n_mapped_rows": n_mapped,
        "n_active_c1": n_active,
        "n_ge_050": n_ge_050,
        "n_ge_070": n_ge_070,
        "n_ge_080": n_ge_080,
        **pair_stats,
    }
    return store, telemetry
