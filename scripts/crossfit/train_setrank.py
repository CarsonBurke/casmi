from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.metric import TIE_RTOL, expected_rr, grouped_rr, key_representatives
from casmi.pipeline.crossfit import folds, lgb_baseline, rankeval, roster
from casmi.pipeline.crossfit.setrank import (
    FactorizedTabMSetRanker,
    FeaturePreprocessor,
    SetRankConfig,
    _query_summary,
    hybrid_mrr_ce_loss,
    key_candidate_loss,
    key_listwise_loss,
    truncated_lambdarank_mrr_loss,
)
from casmi.pipeline.crossfit.setrank_serve import load_query_bits

_load_query_bits = load_query_bits

BLOCK_ROWS = lgb_baseline.BLOCK_ROWS
_DROP_PRIOR_COLS = frozenset({"n_cands", "log1p_n_cands", "n_formulas", "log1p_n_formulas"})
_NP_CLEAR_EXCLUDE = frozenset({"log1p_n_cids"})
_MONOTONE_DERIVED_SUFFIXES = ("_gap", "_pct", "_fgap", "_fmax_gap")
_MONOTONE_EXCLUDE_COLS = frozenset({"log1p_patents"})
_KNOWN_BINARY_PRIOR_COLS = frozenset({
    "in_coconut",
    "in_lotus",
    "in_coconut_or_lotus",
    "is_c3",
    "in_analog_delta_m",
    "in_brics",
    "in_move_regio",
    "in_beam2step",
    "in_isorefine",
    "in_guided",
})
_KEEP_BINARY_PRIOR_DERIVED = frozenset({"is_c3_fgap"})
_PREPROCESSOR_BUFFER_KEYS = frozenset({
    "spec_encoder.med",
    "spec_encoder.iqr",
    "spec_encoder.bin_lo",
    "spec_encoder.bin_inv_w",
    "spec_encoder.bin_active",
    "prior_tower.med",
    "prior_tower.iqr",
    "prior_tower.bin_lo",
    "prior_tower.bin_inv_w",
    "prior_tower.bin_active",
    "prior_tower.bin_hi_max",
    "prior_tower.mono_idx",
    "prior_tower.mono_all_idx",
})


def _detect_binary_prior_cols(
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    row_mask: np.ndarray | None = None,
) -> set[str]:
    binary = {c for c in schema.prior_cols if c in _KNOWN_BINARY_PRIOR_COLS}
    cat_set = set(schema.categorical_cols)
    sub = df.filter(pl.Series(row_mask)) if (row_mask is not None and row_mask.any()) else df
    for c in schema.prior_cols:
        if c in binary or c in cat_set or c not in sub.columns:
            continue
        dt = sub.schema[c]
        if dt == pl.Boolean:
            binary.add(c)
        elif dt.is_numeric():
            vals = sub[c].cast(pl.Float64).fill_nan(None).drop_nulls()
            if vals.len() > 0 and bool(((vals == 0.0) | (vals == 1.0)).all()):
                binary.add(c)
    return binary


def _select_feature_cols(
    feature_names: Sequence[str],
    group_map: Mapping[str, str],
    *,
    prune_binary_prior_derived: bool = True,
    binary_prior_cols: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> tuple[list[str], list[str]]:
    spec_cols = [
        c
        for c in feature_names
        if group_map[c] == "spectral" and not c.endswith("_fgap") and not c.endswith("_fmax_gap")
    ]
    if prune_binary_prior_derived:
        bin_set = (
            set(_KNOWN_BINARY_PRIOR_COLS)
            if binary_prior_cols is None
            else (set(_KNOWN_BINARY_PRIOR_COLS) | set(binary_prior_cols))
        )
        drop_derived = {
            f"{b}{sfx}" for b in bin_set for sfx in _MONOTONE_DERIVED_SUFFIXES
        } - _KEEP_BINARY_PRIOR_DERIVED
    else:
        drop_derived = set()
    prior_cols = [
        c
        for c in feature_names
        if group_map[c] in ("prior", "shape") and c not in _DROP_PRIOR_COLS and c not in drop_derived
    ]
    return spec_cols, prior_cols


def _select_monotone_indices(
    prior_cols: Sequence[str],
    monotone_prior_cols: Sequence[str],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    mono_raw = {c for c in monotone_prior_cols if c not in _MONOTONE_EXCLUDE_COLS}
    mono_prior_idx = tuple(i for i, c in enumerate(prior_cols) if c in mono_raw)
    mono_derived = set(mono_raw)
    for m in mono_raw:
        for sfx in _MONOTONE_DERIVED_SUFFIXES:
            mono_derived.add(f"{m}{sfx}")
    mono_all_idx = tuple(i for i, c in enumerate(prior_cols) if c in mono_derived)
    return mono_prior_idx, mono_all_idx


def _panel_trained_mask(
    outer_fit_mol: np.ndarray,
    bag_mol: np.ndarray,
    non_empty: np.ndarray,
    n_mols: int,
) -> np.ndarray:
    panel_mol_mask = np.zeros(n_mols, dtype=bool)
    if len(bag_mol) > 0:
        panel_mol_mask[bag_mol[non_empty]] = True
    return (outer_fit_mol & panel_mol_mask).copy()


def _json_default(obj: object) -> object:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _csv_ints(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    return vals or None


def _load_schema(path: Path) -> tuple[dict, lgb_baseline.FeatureSchema]:
    raw = json.loads(path.read_text())
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=tuple(raw["spectral_cols"]),
        prior_cols=tuple(raw["prior_cols"]),
        shape_cols=tuple(raw.get("shape_cols", ())),
        np_clear_cols=tuple(raw.get("np_clear_cols", ())),
        categorical_cols=tuple(raw.get("categorical_cols", ())),
        ppm_col=raw.get("ppm_col", "ppm"),
        bag_col=raw.get("bag_col", "bag"),
        formula_col=raw.get("formula_col", "formula"),
        truth_col=raw.get("truth_col", "is_true"),
        key_col=raw.get("key_col", "metric_key"),
        lit_col=raw.get("lit_col", "log1p_pc_literature"),
        np_flag_cols=tuple(raw.get("np_flag_cols", ("in_coconut", "in_lotus", "in_npatlas"))),
    )
    return raw, schema


def _resolve_fp_paths(panel_path: Path, fp_dir: Path | None) -> tuple[Path, Path] | None:
    base = panel_path.parent if fp_dir is None else fp_dir
    stem_u8 = base / f"{panel_path.stem}_fp_u8.npy"
    stem_pop = base / f"{panel_path.stem}_fp_pop.npy"
    if stem_u8.is_file() and stem_pop.is_file():
        return stem_u8, stem_pop
    def_u8 = base / "fp_u8.npy"
    def_pop = base / "fp_pop.npy"
    if def_u8.is_file() and def_pop.is_file():
        return def_u8, def_pop
    if fp_dir is not None:
        raise FileNotFoundError(f"fingerprint files not found in {base} for {panel_path.name}")
    return None


def _load_fps(panel_path: Path, fp_dir: Path | None, n_rows: int, use_tanimoto: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not use_tanimoto:
        return None, None
    paths = _resolve_fp_paths(panel_path, fp_dir)
    if paths is None:
        return None, None
    u8_raw = np.load(paths[0], mmap_mode="r")
    pop_raw = np.load(paths[1], mmap_mode="r")
    u8 = u8_raw if u8_raw.dtype == np.uint8 else np.asarray(u8_raw, dtype=np.uint8)
    pop = pop_raw if pop_raw.dtype == np.int16 else np.asarray(pop_raw, dtype=np.int16)
    if u8.ndim != 2 or u8.shape[0] != n_rows:
        raise ValueError(f"{paths[0]} shape {u8.shape} does not match panel height {n_rows}")
    if pop.ndim != 1 or pop.shape[0] != n_rows:
        raise ValueError(f"{paths[1]} shape {pop.shape} does not match panel height {n_rows}")
    n_pos = int((pop > 0).sum())
    if n_pos != len(pop):
        n_zero = len(pop) - n_pos
        raise ValueError(f"{paths[1]} has {n_zero}/{len(pop)} rows with fp_pop <= 0")
    if not u8.flags["C_CONTIGUOUS"]:
        u8 = np.ascontiguousarray(u8)
    if not pop.flags["C_CONTIGUOUS"]:
        pop = np.ascontiguousarray(pop)
    return u8, pop


@dataclass(frozen=True)
class PeakPaths:
    peak_cand: Path
    peak_cand_valid: Path
    peak_bag_ids: Path
    peak_bag_feat: Path
    ref_peak_cand: Path | None


@dataclass
class PeakData:
    peak_cand: np.ndarray
    peak_cand_valid: np.ndarray
    peak_bag_feat: np.ndarray
    bag_peak_idx: np.ndarray
    ref_peak_cand: np.ndarray | None
    n_peak_channels: int
    n_ref_peak_channels: int
    n_bag_peak_feats: int


def _resolve_peak_paths(panel_path: Path, fp_dir: Path | None) -> PeakPaths | None:
    search_dirs = [d for d in dict.fromkeys((fp_dir, panel_path.parent)) if d is not None]
    stem = panel_path.stem
    for base in search_dirs:
        p_cand = base / f"{stem}_peak_cand.npy"
        p_valid = base / f"{stem}_peak_cand_valid.npy"
        p_bids = base / f"{stem}_peak_bag_ids.npy"
        p_bfeat = base / f"{stem}_peak_bag_feat.npy"
        if p_cand.is_file() and p_valid.is_file() and p_bids.is_file() and p_bfeat.is_file():
            p_ref = base / f"{stem}_ref_peak_cand.npy"
            return PeakPaths(
                peak_cand=p_cand,
                peak_cand_valid=p_valid,
                peak_bag_ids=p_bids,
                peak_bag_feat=p_bfeat,
                ref_peak_cand=p_ref if p_ref.is_file() else None,
            )
        if stem == "panel" or not (base / "panel.parquet").is_file():
            d_cand = base / "peak_cand.npy"
            d_valid = base / "peak_cand_valid.npy"
            d_bids = base / "peak_bag_ids.npy"
            d_bfeat = base / "peak_bag_feat.npy"
            if d_cand.is_file() and d_valid.is_file() and d_bids.is_file() and d_bfeat.is_file():
                d_ref = base / "ref_peak_cand.npy"
                return PeakPaths(
                    peak_cand=d_cand,
                    peak_cand_valid=d_valid,
                    peak_bag_ids=d_bids,
                    peak_bag_feat=d_bfeat,
                    ref_peak_cand=d_ref if d_ref.is_file() else None,
                )
    return None


def _load_peaks(
    panel_path: Path,
    fp_dir: Path | None,
    n_rows: int,
    ubags: np.ndarray,
    use_peaks: bool,
) -> PeakData | None:
    if not use_peaks:
        return None
    paths = _resolve_peak_paths(panel_path, fp_dir)
    if paths is None:
        return None
    peak_cand = np.load(paths.peak_cand, mmap_mode="r")
    peak_cand_valid = np.load(paths.peak_cand_valid, mmap_mode="r")
    peak_bag_ids = np.asarray(np.load(paths.peak_bag_ids, mmap_mode="r"), dtype=np.int64)
    peak_bag_feat = np.load(paths.peak_bag_feat, mmap_mode="r")
    ref_peak_cand = np.load(paths.ref_peak_cand, mmap_mode="r") if paths.ref_peak_cand is not None else None

    if peak_cand.ndim != 3 or peak_cand.shape[0] != n_rows:
        raise ValueError(f"{paths.peak_cand} shape {peak_cand.shape} does not match panel height {n_rows}")
    if peak_cand_valid.ndim != 1 or peak_cand_valid.shape[0] != n_rows:
        raise ValueError(
            f"{paths.peak_cand_valid} shape {peak_cand_valid.shape} does not match panel height {n_rows}"
        )
    if peak_bag_ids.ndim != 1:
        raise ValueError(f"{paths.peak_bag_ids} must be 1D, got shape {peak_bag_ids.shape}")
    if (
        peak_bag_feat.ndim != 3
        or peak_bag_feat.shape[0] != len(peak_bag_ids)
        or peak_bag_feat.shape[1] != peak_cand.shape[1]
    ):
        raise ValueError(
            f"{paths.peak_bag_feat} shape {peak_bag_feat.shape} inconsistent with "
            f"bag_ids ({len(peak_bag_ids)}) and peak_cand ({peak_cand.shape})"
        )
    if ref_peak_cand is not None and (
        ref_peak_cand.ndim != 3
        or ref_peak_cand.shape[0] != n_rows
        or ref_peak_cand.shape[1] != peak_cand.shape[1]
    ):
        raise ValueError(
            f"{paths.ref_peak_cand} shape {ref_peak_cand.shape} inconsistent with peak_cand ({peak_cand.shape})"
        )

    ubags_i64 = np.asarray(ubags, dtype=np.int64)
    if len(ubags_i64) == 0:
        bag_peak_idx = np.zeros(0, dtype=np.int64)
    else:
        if len(peak_bag_ids) == 0:
            raise ValueError(f"{paths.peak_bag_ids} is empty while panel has {len(ubags_i64)} bags")
        is_sorted = bool(len(peak_bag_ids) <= 1 or np.all(peak_bag_ids[1:] >= peak_bag_ids[:-1]))
        if is_sorted:
            sorted_ids = peak_bag_ids
            p_order = None
        else:
            p_order = np.argsort(peak_bag_ids, kind="stable")
            sorted_ids = peak_bag_ids[p_order]
        pos = np.searchsorted(sorted_ids, ubags_i64)
        clipped = np.minimum(pos, len(sorted_ids) - 1)
        matched = (pos < len(sorted_ids)) & (sorted_ids[clipped] == ubags_i64)
        if not bool(matched.all()):
            n_miss = int((~matched).sum())
            raise ValueError(f"{paths.peak_bag_ids} missing {n_miss}/{len(ubags_i64)} panel bags")
        bag_peak_idx = pos.astype(np.int64) if p_order is None else p_order[pos].astype(np.int64)

    return PeakData(
        peak_cand=peak_cand,
        peak_cand_valid=peak_cand_valid,
        peak_bag_feat=peak_bag_feat,
        bag_peak_idx=bag_peak_idx,
        ref_peak_cand=ref_peak_cand,
        n_peak_channels=int(peak_cand.shape[2]),
        n_ref_peak_channels=int(ref_peak_cand.shape[2]) if ref_peak_cand is not None else 0,
        n_bag_peak_feats=int(peak_bag_feat.shape[2]),
    )


def _engine_group_name(col: str) -> str:
    if col.startswith("ll_fwd") or col.startswith("fwd_"):
        return "fwd"
    if col.endswith("_mode_a"):
        return "analog_a"
    if col.endswith("_mode_b"):
        return "analog_b"
    if col == "s_c1" or col.startswith("c1_"):
        return "c1"
    if col == "log_p_iso" or col.startswith("iso_"):
        return "iso"
    if col == "s_ret" or col.startswith("ret_"):
        return "ret"
    return col


def _build_engine_groups(
    spec_cols: Sequence[str],
    raw_spectral_cols: Sequence[str],
    core_engine_cols: Sequence[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    suffixes = ("", "_gap", "_pct", "_fgap", "_fmax_gap", "_fmean")
    col_to_group: dict[str, str] = {}
    group_names: list[str] = []
    for raw_c in raw_spectral_cols:
        g = _engine_group_name(raw_c)
        if g not in group_names:
            group_names.append(g)
        for sfx in suffixes:
            col_to_group[f"{raw_c}{sfx}"] = g
    g_index = {g: i for i, g in enumerate(group_names)}
    n_g = len(group_names)
    spec_mask = np.zeros((n_g, len(spec_cols)), dtype=bool)
    for j, name in enumerate(spec_cols):
        g = col_to_group.get(name)
        if g is not None:
            spec_mask[g_index[g], j] = True
    eng_mask = np.zeros((n_g, len(core_engine_cols)), dtype=bool)
    for j, name in enumerate(core_engine_cols):
        g = col_to_group.get(name, _engine_group_name(name))
        if g in g_index:
            eng_mask[g_index[g], j] = True
    keep = spec_mask.any(axis=1)
    group_names = [g for g, k in zip(group_names, keep.tolist(), strict=True) if k]
    return group_names, spec_mask[keep], eng_mask[keep]


@dataclass(frozen=True)
class DerivedSpec:
    spec_raw: tuple[int, ...]
    spec_gap: tuple[int, ...]
    spec_pct: tuple[int, ...]
    spec_fgap: tuple[int, ...]
    spec_fmax_gap: tuple[int, ...]
    spec_fmean: tuple[int, ...]
    prior_raw: tuple[int, ...]
    prior_gap: tuple[int, ...]
    prior_pct: tuple[int, ...]
    prior_fgap: tuple[int, ...]
    prior_fmax_gap: tuple[int, ...]
    idx_n_cands: int
    idx_log1p_n_cands: int
    idx_n_formulas: int
    idx_log1p_n_formulas: int
    idx_formula_isomers: int
    idx_log1p_formula_isomers: int
    idx_formula_share: int
    idx_formula_lit: int
    idx_lit_raw: int
    idx_formula_np: int
    idx_np_in_prior: tuple[int, ...]
    idx_np_clear_num: tuple[int, ...]
    idx_np_clear_cat: tuple[int, ...]
    prior_extra_gap_raw: tuple[int, ...] = ()
    prior_extra_gap: tuple[int, ...] = ()
    prior_extra_pct_raw: tuple[int, ...] = ()
    prior_extra_pct: tuple[int, ...] = ()
    prior_extra_fgap_raw: tuple[int, ...] = ()
    prior_extra_fgap: tuple[int, ...] = ()
    prior_extra_fmax_gap_raw: tuple[int, ...] = ()
    prior_extra_fmax_gap: tuple[int, ...] = ()


def _build_derived_spec(
    spec_cols: Sequence[str],
    prior_cols: Sequence[str],
    schema: lgb_baseline.FeatureSchema,
) -> DerivedSpec:
    s_idx = {c: i for i, c in enumerate(spec_cols)}
    p_idx = {c: i for i, c in enumerate(prior_cols)}
    cat_set = set(schema.categorical_cols)

    s_raw, s_gap, s_pct, s_fgap, s_fmg, s_fm = [], [], [], [], [], []
    for c in schema.spectral_cols:
        if c not in cat_set and c in s_idx and f"{c}_gap" in s_idx and f"{c}_pct" in s_idx:
            s_raw.append(s_idx[c])
            s_gap.append(s_idx[f"{c}_gap"])
            s_pct.append(s_idx[f"{c}_pct"])
            if f"{c}_fgap" in s_idx:
                s_fgap.append(s_idx[f"{c}_fgap"])
            if f"{c}_fmax_gap" in s_idx:
                s_fmg.append(s_idx[f"{c}_fmax_gap"])
            if f"{c}_fmean" in s_idx:
                s_fm.append(s_idx[f"{c}_fmean"])
    if len(s_fgap) != len(s_raw):
        s_fgap = []
    if len(s_fmg) != len(s_raw):
        s_fmg = []
    if len(s_fm) != len(s_raw):
        s_fm = []

    p_raw, p_gap, p_pct, p_fgap, p_fmg = [], [], [], [], []
    for c in schema.prior_cols:
        if c not in cat_set and c in p_idx and f"{c}_gap" in p_idx and f"{c}_pct" in p_idx:
            p_raw.append(p_idx[c])
            p_gap.append(p_idx[f"{c}_gap"])
            p_pct.append(p_idx[f"{c}_pct"])
            if f"{c}_fgap" in p_idx:
                p_fgap.append(p_idx[f"{c}_fgap"])
            if f"{c}_fmax_gap" in p_idx:
                p_fmg.append(p_idx[f"{c}_fmax_gap"])
    if len(p_fgap) != len(p_raw):
        p_fgap = []
    if len(p_fmg) != len(p_raw):
        p_fmg = []

    p_gap_set = set(p_gap)
    p_pct_set = set(p_pct)
    p_fgap_set = set(p_fgap)
    p_fmg_set = set(p_fmg)
    pe_gap_raw, pe_gap = [], []
    pe_pct_raw, pe_pct = [], []
    pe_fgap_raw, pe_fgap = [], []
    pe_fmg_raw, pe_fmg = [], []
    for c in schema.prior_cols:
        if c in cat_set or c not in p_idx:
            continue
        ri = p_idx[c]
        gi = p_idx.get(f"{c}_gap", -1)
        if gi >= 0 and gi not in p_gap_set:
            pe_gap_raw.append(ri)
            pe_gap.append(gi)
        pi = p_idx.get(f"{c}_pct", -1)
        if pi >= 0 and pi not in p_pct_set:
            pe_pct_raw.append(ri)
            pe_pct.append(pi)
        fi = p_idx.get(f"{c}_fgap", -1)
        if fi >= 0 and fi not in p_fgap_set:
            pe_fgap_raw.append(ri)
            pe_fgap.append(fi)
        fmi = p_idx.get(f"{c}_fmax_gap", -1)
        if fmi >= 0 and fmi not in p_fmg_set:
            pe_fmg_raw.append(ri)
            pe_fmg.append(fmi)

    np_in_prior = tuple(p_idx[c] for c in schema.np_flag_cols if c in p_idx)
    np_clear_num = tuple(
        p_idx[c]
        for c in schema.np_clear_cols
        if c in p_idx and c not in cat_set and c not in _NP_CLEAR_EXCLUDE
    )
    np_clear_cat = tuple(p_idx[c] for c in schema.np_clear_cols if c in p_idx and c in cat_set)

    return DerivedSpec(
        spec_raw=tuple(s_raw),
        spec_gap=tuple(s_gap),
        spec_pct=tuple(s_pct),
        spec_fgap=tuple(s_fgap),
        spec_fmax_gap=tuple(s_fmg),
        spec_fmean=tuple(s_fm),
        prior_raw=tuple(p_raw),
        prior_gap=tuple(p_gap),
        prior_pct=tuple(p_pct),
        prior_fgap=tuple(p_fgap),
        prior_fmax_gap=tuple(p_fmg),
        idx_n_cands=p_idx.get("n_cands", -1),
        idx_log1p_n_cands=p_idx.get("log1p_n_cands", -1),
        idx_n_formulas=p_idx.get("n_formulas", -1),
        idx_log1p_n_formulas=p_idx.get("log1p_n_formulas", -1),
        idx_formula_isomers=p_idx.get("formula_isomers", -1),
        idx_log1p_formula_isomers=p_idx.get("log1p_formula_isomers", -1),
        idx_formula_share=p_idx.get("formula_share", -1),
        idx_formula_lit=p_idx.get("formula_literature", -1),
        idx_lit_raw=p_idx.get(schema.lit_col, -1) if schema.lit_col is not None else -1,
        idx_formula_np=p_idx.get("formula_np", -1),
        idx_np_in_prior=np_in_prior,
        idx_np_clear_num=np_clear_num,
        idx_np_clear_cat=np_clear_cat,
        prior_extra_gap_raw=tuple(pe_gap_raw),
        prior_extra_gap=tuple(pe_gap),
        prior_extra_pct_raw=tuple(pe_pct_raw),
        prior_extra_pct=tuple(pe_pct),
        prior_extra_fgap_raw=tuple(pe_fgap_raw),
        prior_extra_fgap=tuple(pe_fgap),
        prior_extra_fmax_gap_raw=tuple(pe_fmg_raw),
        prior_extra_fmax_gap=tuple(pe_fmg),
    )


class _DeviceDerivedSpec:
    def __init__(self, spec: DerivedSpec, device: torch.device) -> None:
        self.spec = spec
        self.spec_raw = torch.tensor(spec.spec_raw, dtype=torch.long, device=device)
        self.spec_gap = torch.tensor(spec.spec_gap, dtype=torch.long, device=device)
        self.spec_pct = torch.tensor(spec.spec_pct, dtype=torch.long, device=device)
        self.spec_fgap = torch.tensor(spec.spec_fgap, dtype=torch.long, device=device)
        self.spec_fmax_gap = torch.tensor(spec.spec_fmax_gap, dtype=torch.long, device=device)
        self.spec_fmean = torch.tensor(spec.spec_fmean, dtype=torch.long, device=device)
        self.prior_raw = torch.tensor(spec.prior_raw, dtype=torch.long, device=device)
        self.prior_gap = torch.tensor(spec.prior_gap, dtype=torch.long, device=device)
        self.prior_pct = torch.tensor(spec.prior_pct, dtype=torch.long, device=device)
        self.prior_fgap = torch.tensor(spec.prior_fgap, dtype=torch.long, device=device)
        self.prior_fmax_gap = torch.tensor(spec.prior_fmax_gap, dtype=torch.long, device=device)
        self.prior_extra_gap_raw = torch.tensor(spec.prior_extra_gap_raw, dtype=torch.long, device=device)
        self.prior_extra_gap = torch.tensor(spec.prior_extra_gap, dtype=torch.long, device=device)
        self.prior_extra_pct_raw = torch.tensor(spec.prior_extra_pct_raw, dtype=torch.long, device=device)
        self.prior_extra_pct = torch.tensor(spec.prior_extra_pct, dtype=torch.long, device=device)
        self.prior_extra_fgap_raw = torch.tensor(spec.prior_extra_fgap_raw, dtype=torch.long, device=device)
        self.prior_extra_fgap = torch.tensor(spec.prior_extra_fgap, dtype=torch.long, device=device)
        self.prior_extra_fmax_gap_raw = torch.tensor(spec.prior_extra_fmax_gap_raw, dtype=torch.long, device=device)
        self.prior_extra_fmax_gap = torch.tensor(spec.prior_extra_fmax_gap, dtype=torch.long, device=device)
        self.np_clear_num = torch.tensor(spec.idx_np_clear_num, dtype=torch.long, device=device)
        self.np_clear_cat = torch.tensor(spec.idx_np_clear_cat, dtype=torch.long, device=device)
        self.np_in_prior = torch.tensor(spec.idx_np_in_prior, dtype=torch.long, device=device)


def _recompute_block_derived_gpu(
    x: torch.Tensor,
    valid: torch.Tensor,
    fid: torch.Tensor,
    f_max: int,
    raw_idx: torch.Tensor,
    gap_idx: torch.Tensor,
    pct_idx: torch.Tensor,
    fgap_idx: torch.Tensor | None,
    fmax_gap_idx: torch.Tensor | None,
    fmean_idx: torch.Tensor | None,
) -> torch.Tensor:
    if raw_idx.numel() == 0:
        return x
    b, n, _ = x.shape
    m = raw_idx.numel()
    raw = x.index_select(2, raw_idx)
    val_3d = valid.unsqueeze(-1)
    ok = val_3d & torch.isfinite(raw)
    neg_inf = torch.tensor(float("-inf"), device=x.device, dtype=torch.float32)
    pos_inf = torch.tensor(float("inf"), device=x.device, dtype=torch.float32)
    nan_v = torch.tensor(float("nan"), device=x.device, dtype=torch.float32)

    raw_neg = torch.where(ok, raw, neg_inf)
    bmax = raw_neg.max(dim=1, keepdim=True).values
    bmax_ok = torch.isfinite(bmax)
    gap = torch.where(ok & bmax_ok, raw - bmax, nan_v)

    raw_pos = torch.where(ok, raw, pos_inf)
    vals, order = raw_pos.sort(dim=1)
    pos = torch.arange(1, n + 1, device=x.device, dtype=torch.float32).view(1, n, 1)
    diff_l = torch.ones((b, n, m), device=x.device, dtype=torch.bool)
    diff_r = torch.ones((b, n, m), device=x.device, dtype=torch.bool)
    if n > 1:
        diff_l[:, 1:, :] = vals[:, 1:, :] != vals[:, :-1, :]
        diff_r[:, :-1, :] = vals[:, :-1, :] != vals[:, 1:, :]
    first_pos = torch.where(diff_l, pos, torch.zeros_like(pos)).cummax(dim=1).values
    last_pos = torch.where(diff_r, pos, pos_inf).flip(1).cummin(dim=1).values.flip(1)
    avg_rank = 0.5 * (first_pos + last_pos)
    ranks = torch.empty_like(avg_rank)
    ranks.scatter_(1, order, avg_rank)
    bag_len = valid.sum(dim=1, keepdim=True).unsqueeze(-1).float().clamp_min(1.0)
    pct = torch.where(ok, ranks / bag_len, nan_v)

    has_fgap = fgap_idx is not None and fgap_idx.numel() > 0
    has_fmax_gap = fmax_gap_idx is not None and fmax_gap_idx.numel() > 0
    has_fmean = fmean_idx is not None and fmean_idx.numel() > 0
    fid_exp = fid.unsqueeze(-1).expand(b, n, m) if (has_fgap or has_fmax_gap or has_fmean) else None

    out = x.clone()
    out.index_copy_(2, gap_idx, gap)
    out.index_copy_(2, pct_idx, pct)

    if (has_fgap or has_fmax_gap) and fid_exp is not None:
        fmax_buf = torch.full((b, f_max, m), float("-inf"), device=x.device, dtype=torch.float32)
        fmax_buf = fmax_buf.scatter_reduce(1, fid_exp, raw_neg, reduce="amax", include_self=True)
        fmax_row = fmax_buf.gather(1, fid_exp)
        fmax_ok = torch.isfinite(fmax_row)
        if has_fgap and fgap_idx is not None:
            fgap = torch.where(ok & fmax_ok, raw - fmax_row, nan_v)
            out.index_copy_(2, fgap_idx, fgap)
        if has_fmax_gap and fmax_gap_idx is not None:
            fmax_gap = torch.where(val_3d & fmax_ok & bmax_ok, fmax_row - bmax, nan_v)
            out.index_copy_(2, fmax_gap_idx, fmax_gap)

    if has_fmean and fmean_idx is not None and fid_exp is not None:
        fsum = torch.zeros((b, f_max, m), device=x.device, dtype=torch.float32)
        fsum.scatter_add_(1, fid_exp, torch.where(ok, raw, torch.zeros_like(raw)))
        fcnt = torch.zeros((b, f_max, m), device=x.device, dtype=torch.float32)
        fcnt.scatter_add_(1, fid_exp, ok.float())
        fmean_row = (fsum / fcnt.clamp_min(1.0)).gather(1, fid_exp)
        fcnt_row = fcnt.gather(1, fid_exp)
        fmean = torch.where(val_3d & (fcnt_row > 0.0), fmean_row, nan_v)
        out.index_copy_(2, fmean_idx, fmean)
    return out


def _recompute_derived_gpu(
    x_spec: torch.Tensor,
    x_prior: torch.Tensor,
    valid: torch.Tensor,
    formula_id: torch.Tensor,
    other_np: torch.Tensor | None,
    dspec: _DeviceDerivedSpec,
    recompute_spec: bool = True,
    recompute_prior: bool = True,
    f_max: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not recompute_spec and not recompute_prior:
        return x_spec, x_prior
    b, n = valid.shape
    if f_max is None:
        f_max = int(formula_id.masked_fill(~valid, 0).max().item()) + 1 if valid.any() else 1
    fid = formula_id.clamp(0, f_max - 1)

    if recompute_spec:
        x_s = _recompute_block_derived_gpu(
            x_spec,
            valid,
            fid,
            f_max,
            dspec.spec_raw,
            dspec.spec_gap,
            dspec.spec_pct,
            dspec.spec_fgap,
            dspec.spec_fmax_gap,
            dspec.spec_fmean,
        )
    else:
        x_s = x_spec

    if not recompute_prior:
        return x_s, x_prior

    x_p = _recompute_block_derived_gpu(
        x_prior,
        valid,
        fid,
        f_max,
        dspec.prior_raw,
        dspec.prior_gap,
        dspec.prior_pct,
        dspec.prior_fgap,
        dspec.prior_fmax_gap,
        None,
    )

    has_extra_prior = (
        dspec.prior_extra_gap_raw.numel() > 0
        or dspec.prior_extra_pct_raw.numel() > 0
        or dspec.prior_extra_fgap_raw.numel() > 0
        or dspec.prior_extra_fmax_gap_raw.numel() > 0
    )
    if has_extra_prior:
        if x_p is x_prior:
            x_p = x_prior.clone()
        val_3d = valid.unsqueeze(-1)
        neg_inf = torch.tensor(float("-inf"), device=x_p.device, dtype=torch.float32)
        pos_inf = torch.tensor(float("inf"), device=x_p.device, dtype=torch.float32)
        nan_t = torch.tensor(float("nan"), device=x_p.device, dtype=torch.float32)
        if dspec.prior_extra_gap_raw.numel() > 0:
            raw_e = x_p.index_select(2, dspec.prior_extra_gap_raw)
            ok_e = val_3d & torch.isfinite(raw_e)
            bmax_e = torch.where(ok_e, raw_e, neg_inf).max(dim=1, keepdim=True).values
            x_p.index_copy_(2, dspec.prior_extra_gap, torch.where(ok_e & torch.isfinite(bmax_e), raw_e - bmax_e, nan_t))
        if dspec.prior_extra_pct_raw.numel() > 0:
            raw_e = x_p.index_select(2, dspec.prior_extra_pct_raw)
            m_e = raw_e.shape[2]
            ok_e = val_3d & torch.isfinite(raw_e)
            vals_e, order_e = torch.where(ok_e, raw_e, pos_inf).sort(dim=1)
            pos_e = torch.arange(1, n + 1, device=x_p.device, dtype=torch.float32).view(1, n, 1)
            dl_e = torch.ones((b, n, m_e), device=x_p.device, dtype=torch.bool)
            dr_e = torch.ones((b, n, m_e), device=x_p.device, dtype=torch.bool)
            if n > 1:
                dl_e[:, 1:, :] = vals_e[:, 1:, :] != vals_e[:, :-1, :]
                dr_e[:, :-1, :] = vals_e[:, :-1, :] != vals_e[:, 1:, :]
            fp_e = torch.where(dl_e, pos_e, torch.zeros_like(pos_e)).cummax(dim=1).values
            lp_e = torch.where(dr_e, pos_e, pos_inf).flip(1).cummin(dim=1).values.flip(1)
            rk_e = torch.empty_like(fp_e)
            rk_e.scatter_(1, order_e, 0.5 * (fp_e + lp_e))
            bl_e = valid.sum(dim=1, keepdim=True).unsqueeze(-1).float().clamp_min(1.0)
            x_p.index_copy_(2, dspec.prior_extra_pct, torch.where(ok_e, rk_e / bl_e, nan_t))
        if dspec.prior_extra_fgap_raw.numel() > 0:
            raw_e = x_p.index_select(2, dspec.prior_extra_fgap_raw)
            m_e = raw_e.shape[2]
            ok_e = val_3d & torch.isfinite(raw_e)
            raw_neg_e = torch.where(ok_e, raw_e, neg_inf)
            fid_e = fid.unsqueeze(-1).expand(b, n, m_e)
            fmax_e = torch.full((b, f_max, m_e), float("-inf"), device=x_p.device, dtype=torch.float32)
            fmax_e = fmax_e.scatter_reduce(1, fid_e, raw_neg_e, reduce="amax", include_self=True).gather(1, fid_e)
            x_p.index_copy_(
                2,
                dspec.prior_extra_fgap,
                torch.where(ok_e & torch.isfinite(fmax_e), raw_e - fmax_e, nan_t),
            )
        if dspec.prior_extra_fmax_gap_raw.numel() > 0:
            raw_e = x_p.index_select(2, dspec.prior_extra_fmax_gap_raw)
            m_e = raw_e.shape[2]
            ok_e = val_3d & torch.isfinite(raw_e)
            raw_neg_e = torch.where(ok_e, raw_e, neg_inf)
            bmax_e = raw_neg_e.max(dim=1, keepdim=True).values
            fid_e = fid.unsqueeze(-1).expand(b, n, m_e)
            fmax_e = torch.full((b, f_max, m_e), float("-inf"), device=x_p.device, dtype=torch.float32)
            fmax_e = fmax_e.scatter_reduce(1, fid_e, raw_neg_e, reduce="amax", include_self=True).gather(1, fid_e)
            x_p.index_copy_(
                2,
                dspec.prior_extra_fmax_gap,
                torch.where(val_3d & torch.isfinite(fmax_e) & torch.isfinite(bmax_e), fmax_e - bmax_e, nan_t),
            )

    spec = dspec.spec
    has_shape_updates = (
        spec.idx_n_cands >= 0
        or spec.idx_log1p_n_cands >= 0
        or spec.idx_n_formulas >= 0
        or spec.idx_log1p_n_formulas >= 0
        or spec.idx_formula_isomers >= 0
        or spec.idx_log1p_formula_isomers >= 0
        or spec.idx_formula_share >= 0
        or (spec.idx_formula_lit >= 0 and spec.idx_lit_raw >= 0)
        or spec.idx_formula_np >= 0
    )
    if has_shape_updates and x_p is x_prior:
        x_p = x_prior.clone()
    nan_v = torch.tensor(float("nan"), device=x_p.device, dtype=torch.float32)
    bag_len = valid.sum(dim=1, keepdim=True).float()
    form_cnt = torch.zeros((b, f_max), device=x_p.device, dtype=torch.float32)
    form_cnt.scatter_add_(1, fid, valid.float())
    n_forms = (form_cnt > 0.0).sum(dim=1, keepdim=True).float()
    form_len = form_cnt.gather(1, fid)
    log1p_bag = torch.log1p(bag_len).expand(b, n)
    log1p_forms = torch.log1p(n_forms).expand(b, n)
    log1p_iso = torch.log1p(form_len)
    f_share = form_len / bag_len.clamp_min(1.0)

    if spec.idx_n_cands >= 0:
        x_p[:, :, spec.idx_n_cands] = torch.where(valid, log1p_bag, nan_v)
    if spec.idx_log1p_n_cands >= 0:
        x_p[:, :, spec.idx_log1p_n_cands] = torch.where(valid, log1p_bag, nan_v)
    if spec.idx_n_formulas >= 0:
        x_p[:, :, spec.idx_n_formulas] = torch.where(valid, n_forms.expand(b, n), nan_v)
    if spec.idx_log1p_n_formulas >= 0:
        x_p[:, :, spec.idx_log1p_n_formulas] = torch.where(valid, log1p_forms, nan_v)
    if spec.idx_formula_isomers >= 0:
        x_p[:, :, spec.idx_formula_isomers] = torch.where(valid, log1p_iso, nan_v)
    if spec.idx_log1p_formula_isomers >= 0:
        x_p[:, :, spec.idx_log1p_formula_isomers] = torch.where(valid, log1p_iso, nan_v)
    if spec.idx_formula_share >= 0:
        x_p[:, :, spec.idx_formula_share] = torch.where(valid, f_share, nan_v)

    if spec.idx_formula_lit >= 0 and spec.idx_lit_raw >= 0:
        lit_raw = x_p[:, :, spec.idx_lit_raw]
        lit_v = torch.where(valid & torch.isfinite(lit_raw), lit_raw.clamp_min(0.0), torch.zeros_like(lit_raw))
        flit = torch.zeros((b, f_max), device=x_p.device, dtype=torch.float32).scatter_add_(1, fid, lit_v)
        x_p[:, :, spec.idx_formula_lit] = torch.where(valid, torch.log1p(flit.gather(1, fid)), nan_v)

    if spec.idx_formula_np >= 0:
        any_np = other_np.bool().clone() if other_np is not None else torch.zeros((b, n), device=x_p.device, dtype=torch.bool)
        if dspec.np_in_prior.numel() > 0:
            np_vals = x_p.index_select(2, dspec.np_in_prior)
            any_np = any_np | (torch.isfinite(np_vals) & (np_vals > 0.0)).any(dim=-1)
        fnp = torch.zeros((b, f_max), device=x_p.device, dtype=torch.float32).scatter_add_(1, fid, (valid & any_np).float())
        x_p[:, :, spec.idx_formula_np] = torch.where(valid, torch.log1p(fnp.gather(1, fid)), nan_v)

    return x_s, x_p


def _compute_bag_ids(df: pl.DataFrame, schema: lgb_baseline.FeatureSchema) -> tuple[np.ndarray, np.ndarray]:
    if df.height == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    fid = (
        df.select(
            pl.col(schema.bag_col).alias("_b"),
            pl.col(schema.formula_col).cast(pl.String).fill_null("__null__").alias("_f"),
        )
        .select((pl.col("_f").rank("dense").over("_b") - 1).cast(pl.Int32).alias("_fid"))["_fid"]
        .to_numpy()
    )
    is_null_k = pl.col(schema.key_col).is_null()
    kid_expr = (
        pl.when(is_null_k)
        .then(pl.format("__null_{}", pl.int_range(pl.len())))
        .otherwise(pl.col(schema.key_col).cast(pl.String))
    )
    kid = (
        df.select(pl.col(schema.bag_col).alias("_b"), kid_expr.alias("_k"))
        .select((pl.col("_k").rank("dense").over("_b") - 1).cast(pl.Int32).alias("_kid"))["_kid"]
        .to_numpy()
    )
    return np.ascontiguousarray(fid, dtype=np.int32), np.ascontiguousarray(kid, dtype=np.int32)


def _extract_raw_engines(df: pl.DataFrame, core_engine_cols: Sequence[str]) -> np.ndarray | None:
    if not core_engine_cols:
        return None
    if df.height == 0:
        return np.zeros((0, len(core_engine_cols)), dtype=np.float32)
    exprs = [pl.col(c).cast(pl.Float32).fill_nan(None).alias(c) for c in core_engine_cols]
    return np.ascontiguousarray(df.select(exprs).to_numpy(), dtype=np.float32)


def _extract_split_features(
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    starts: np.ndarray,
    ends: np.ndarray,
    spec_idx: Sequence[int],
    prior_idx: Sequence[int],
    enums: Mapping[str, pl.Enum],
) -> tuple[np.ndarray, np.ndarray]:
    n = df.height
    x_spec = np.empty((n, len(spec_idx)), dtype=np.float32)
    x_prior = np.empty((n, len(prior_idx)), dtype=np.float32)
    if n == 0:
        return x_spec, x_prior
    sizes = ends - starts
    s_arr = np.asarray(spec_idx, dtype=np.int64)
    p_arr = np.asarray(prior_idx, dtype=np.int64)
    for b0, b1 in lgb_baseline._bag_blocks(sizes, BLOCK_ROWS):
        r0, r1 = int(starts[b0]), int(ends[b1 - 1])
        m = lgb_baseline.build_features(df.slice(r0, r1 - r0), schema, cat_enums=enums)[0].to_numpy()
        x_spec[r0:r1] = m[:, s_arr]
        x_prior[r0:r1] = m[:, p_arr]
    return x_spec, x_prior


@dataclass
class BatchTensors:
    bag_indices: np.ndarray
    lengths: np.ndarray
    x_spec: torch.Tensor
    x_prior: torch.Tensor
    valid: torch.Tensor
    formula_id: torch.Tensor
    key_id: torch.Tensor
    is_true: torch.Tensor
    raw_eng: torch.Tensor | None
    fp_u8: torch.Tensor | None
    fp_pop: torch.Tensor | None
    np_truth_bag: torch.Tensor
    other_np: torch.Tensor | None
    f_max: int = 1
    peak_cand: torch.Tensor | None = None
    peak_cand_valid: torch.Tensor | None = None
    bag_peak_feat: torch.Tensor | None = None
    ref_peak_cand: torch.Tensor | None = None
    query_z_rank: torch.Tensor | None = None
    query_z_rank_valid: torch.Tensor | None = None
    fp_u8_spec: torch.Tensor | None = None

    def to(self, device: torch.device, non_blocking: bool = False) -> BatchTensors:
        return BatchTensors(
            bag_indices=self.bag_indices,
            lengths=self.lengths,
            x_spec=self.x_spec.to(device, non_blocking=non_blocking),
            x_prior=self.x_prior.to(device, non_blocking=non_blocking),
            valid=self.valid.to(device, non_blocking=non_blocking),
            formula_id=self.formula_id.to(device, non_blocking=non_blocking),
            key_id=self.key_id.to(device, non_blocking=non_blocking),
            is_true=self.is_true.to(device, non_blocking=non_blocking),
            raw_eng=None if self.raw_eng is None else self.raw_eng.to(device, non_blocking=non_blocking),
            fp_u8=None if self.fp_u8 is None else self.fp_u8.to(device, non_blocking=non_blocking),
            fp_pop=None if self.fp_pop is None else self.fp_pop.to(device, non_blocking=non_blocking),
            np_truth_bag=self.np_truth_bag.to(device, non_blocking=non_blocking),
            other_np=None if self.other_np is None else self.other_np.to(device, non_blocking=non_blocking),
            f_max=self.f_max,
            peak_cand=None if self.peak_cand is None else self.peak_cand.to(device, non_blocking=non_blocking),
            peak_cand_valid=(
                None if self.peak_cand_valid is None else self.peak_cand_valid.to(device, non_blocking=non_blocking)
            ),
            bag_peak_feat=(
                None if self.bag_peak_feat is None else self.bag_peak_feat.to(device, non_blocking=non_blocking)
            ),
            ref_peak_cand=(
                None if self.ref_peak_cand is None else self.ref_peak_cand.to(device, non_blocking=non_blocking)
            ),
            query_z_rank=(
                None if self.query_z_rank is None else self.query_z_rank.to(device, non_blocking=non_blocking)
            ),
            query_z_rank_valid=(
                None
                if self.query_z_rank_valid is None
                else self.query_z_rank_valid.to(device, non_blocking=non_blocking)
            ),
            fp_u8_spec=None if self.fp_u8_spec is None else self.fp_u8_spec.to(device, non_blocking=non_blocking),
        )


def _pad_len(max_len: int) -> int:
    for cap in (32, 64, 128, 256, 384, 576, 768, 1024):
        if max_len <= cap:
            return cap
    return ((max_len + 63) // 64) * 64


def _bucket_fmax(raw_fmax: int) -> int:
    for cap in (32, 64, 128, 256, 512):
        if raw_fmax <= cap:
            return cap
    return ((raw_fmax + 63) // 64) * 64


def _to_tensor(arr: np.ndarray, pin: bool) -> torch.Tensor:
    with torch.inference_mode(False):
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t


class BucketedLoader:
    def __init__(
        self,
        bag_indices: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        x_spec: np.ndarray,
        x_prior: np.ndarray,
        formula_id: np.ndarray,
        key_id: np.ndarray,
        is_true: np.ndarray,
        raw_eng: np.ndarray | None,
        fp_u8: np.ndarray | None,
        fp_pop: np.ndarray | None,
        np_truth_bag: np.ndarray,
        other_np: np.ndarray | None,
        batch_size: int,
        pin: bool = False,
        *,
        peak_cand: np.ndarray | None = None,
        peak_cand_valid: np.ndarray | None = None,
        peak_bag_feat: np.ndarray | None = None,
        bag_peak_idx: np.ndarray | None = None,
        peak_row_idx: np.ndarray | None = None,
        ref_peak_cand: np.ndarray | None = None,
        query_z_rank: np.ndarray | None = None,
        query_z_rank_valid: np.ndarray | None = None,
        bag_qbit_idx: np.ndarray | None = None,
        fp_u8_spec: np.ndarray | None = None,
        fixed_f_max: int | None = None,
        min_pad_n: int = 0,
        cache_batches: bool = False,
    ) -> None:
        self.starts = starts
        self.ends = ends
        self.x_spec = x_spec
        self.x_prior = x_prior
        self.formula_id = formula_id
        self.key_id = key_id
        self.is_true = is_true
        self.raw_eng = raw_eng
        self.fp_u8 = fp_u8
        self.fp_pop = fp_pop
        self.np_truth_bag = np_truth_bag
        self.other_np = other_np
        self.pin = pin
        self.peak_cand = peak_cand
        self.peak_cand_valid = peak_cand_valid
        self.peak_bag_feat = peak_bag_feat
        self.bag_peak_idx = bag_peak_idx
        self.peak_row_idx = peak_row_idx
        self.ref_peak_cand = ref_peak_cand
        self.query_z_rank = query_z_rank
        self.query_z_rank_valid = query_z_rank_valid
        self.bag_qbit_idx = bag_qbit_idx
        self.fp_u8_spec = fp_u8_spec
        self.fixed_f_max = fixed_f_max
        self.min_pad_n = max(0, int(min_pad_n))
        self._has_qbits = (
            query_z_rank is not None
            and query_z_rank_valid is not None
            and bag_qbit_idx is not None
        )
        self._has_peaks = (
            peak_cand is not None
            and peak_cand_valid is not None
            and peak_bag_feat is not None
            and bag_peak_idx is not None
        )
        if self._has_peaks:
            assert peak_cand is not None
            if peak_row_idx is None:
                self._peak_identity = True
            else:
                self._peak_identity = bool(
                    len(peak_row_idx) == peak_cand.shape[0]
                    and np.array_equal(peak_row_idx, np.arange(len(peak_row_idx), dtype=np.int64))
                )
        else:
            self._peak_identity = False
        self.groups: list[tuple[np.ndarray, np.ndarray]] = []
        if len(bag_indices) == 0:
            return
        lengths_all = ends[bag_indices] - starts[bag_indices]
        order = np.argsort(lengths_all, kind="stable")
        sorted_bags = bag_indices[order]
        sorted_lens = lengths_all[order]
        max_padded_rows = max(batch_size * 512, 16384)
        i = 0
        total = len(sorted_bags)
        while i < total:
            j = i + 1
            while j < total and (j - i) < batch_size:
                cand_max = int(sorted_lens[j])
                if (j - i + 1) * cand_max > max_padded_rows:
                    break
                j += 1
            self.groups.append((sorted_bags[i:j], sorted_lens[i:j]))
            i = j
        row_bytes = (
            4 * (x_spec.shape[1] + x_prior.shape[1] + (0 if raw_eng is None else raw_eng.shape[1]))
            + 20
            + (0 if fp_u8 is None else fp_u8.shape[1])
            + (0 if fp_u8_spec is None else fp_u8_spec.shape[1])
            + (0 if not self._has_peaks or peak_cand is None else peak_cand.shape[1] * peak_cand.shape[2] * peak_cand.dtype.itemsize)
            + (0 if not self._has_peaks or ref_peak_cand is None else ref_peak_cand.shape[1] * ref_peak_cand.shape[2] * ref_peak_cand.dtype.itemsize)
        )
        total_padded_rows = sum(len(g_b) * _pad_len(max(int(g_l.max()), self.min_pad_n)) for g_b, g_l in self.groups)
        qbit_bytes = (
            len(bag_indices) * query_z_rank.shape[1] * 4
            if (self._has_qbits and query_z_rank is not None)
            else 0
        )
        self._use_cache = bool(cache_batches and (total_padded_rows * row_bytes + qbit_bytes) <= 2_500_000_000)
        if self._use_cache:
            self.pin = False
        self._cache: list[BatchTensors | None] = [None] * len(self.groups)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> BatchTensors:
        if self._use_cache:
            cached = self._cache[idx]
            if cached is not None:
                return cached
        g_bags, g_lens = self.groups[idx]
        bsz = len(g_bags)
        pad_n = _pad_len(max(int(g_lens.max()), self.min_pad_n))
        n_spec = self.x_spec.shape[1]
        n_prior = self.x_prior.shape[1]
        n_eng = 0 if self.raw_eng is None else self.raw_eng.shape[1]
        fp_w = 0 if self.fp_u8 is None else self.fp_u8.shape[1]
        xs = np.full((bsz, pad_n, n_spec), np.nan, dtype=np.float32)
        xp = np.full((bsz, pad_n, n_prior), np.nan, dtype=np.float32)
        val = np.zeros((bsz, pad_n), dtype=bool)
        fid = np.zeros((bsz, pad_n), dtype=np.int64)
        kid = np.zeros((bsz, pad_n), dtype=np.int64)
        itr = np.zeros((bsz, pad_n), dtype=bool)
        re = np.full((bsz, pad_n, n_eng), np.nan, dtype=np.float32) if self.raw_eng is not None else None
        fu = np.zeros((bsz, pad_n, fp_w), dtype=np.uint8) if self.fp_u8 is not None else None
        fp = np.zeros((bsz, pad_n), dtype=np.int16) if self.fp_pop is not None else None
        fus = (
            np.zeros((bsz, pad_n, self.fp_u8_spec.shape[1]), dtype=np.uint8)
            if self.fp_u8_spec is not None
            else None
        )
        onp = np.zeros((bsz, pad_n), dtype=bool) if self.other_np is not None else None
        pc: np.ndarray | None = None
        pcv: np.ndarray | None = None
        bpf: np.ndarray | None = None
        rpc: np.ndarray | None = None
        if self._has_peaks:
            assert self.peak_cand is not None and self.peak_bag_feat is not None
            p_len = int(self.peak_cand.shape[1])
            c_pk = int(self.peak_cand.shape[2])
            f_bag = int(self.peak_bag_feat.shape[2])
            pc = np.zeros((bsz, pad_n, p_len, c_pk), dtype=self.peak_cand.dtype)
            pcv = np.zeros((bsz, pad_n), dtype=bool)
            bpf = np.zeros((bsz, p_len, f_bag), dtype=self.peak_bag_feat.dtype)
            if self.ref_peak_cand is not None:
                c_ref = int(self.ref_peak_cand.shape[2])
                rpc = np.zeros((bsz, pad_n, p_len, c_ref), dtype=self.ref_peak_cand.dtype)
        for bi, (bag_i, length) in enumerate(zip(g_bags.tolist(), g_lens.tolist(), strict=True)):
            s, e = int(self.starts[bag_i]), int(self.ends[bag_i])
            xs[bi, :length] = self.x_spec[s:e]
            xp[bi, :length] = self.x_prior[s:e]
            val[bi, :length] = True
            fid[bi, :length] = self.formula_id[s:e]
            kid[bi, :length] = self.key_id[s:e]
            itr[bi, :length] = self.is_true[s:e]
            if re is not None and self.raw_eng is not None:
                re[bi, :length] = self.raw_eng[s:e]
            if fu is not None and self.fp_u8 is not None:
                fu[bi, :length] = self.fp_u8[s:e]
            if fp is not None and self.fp_pop is not None:
                fp[bi, :length] = self.fp_pop[s:e]
            if fus is not None and self.fp_u8_spec is not None:
                fus[bi, :length] = self.fp_u8_spec[s:e]
            if onp is not None and self.other_np is not None:
                onp[bi, :length] = self.other_np[s:e]
            if pc is not None and pcv is not None and bpf is not None:
                assert (
                    self.peak_cand is not None
                    and self.peak_cand_valid is not None
                    and self.peak_bag_feat is not None
                    and self.bag_peak_idx is not None
                )
                bpf[bi] = self.peak_bag_feat[int(self.bag_peak_idx[bag_i])]
                if self._peak_identity:
                    pc[bi, :length] = self.peak_cand[s:e]
                    pcv[bi, :length] = self.peak_cand_valid[s:e]
                    if rpc is not None and self.ref_peak_cand is not None:
                        rpc[bi, :length] = self.ref_peak_cand[s:e]
                else:
                    assert self.peak_row_idx is not None
                    r_idx = self.peak_row_idx[s:e]
                    pc[bi, :length] = self.peak_cand[r_idx]
                    pcv[bi, :length] = self.peak_cand_valid[r_idx]
                    if rpc is not None and self.ref_peak_cand is not None:
                        rpc[bi, :length] = self.ref_peak_cand[r_idx]
        raw_fmax = int(fid.max()) + 1 if val.any() else 1
        f_max_val = max(self.fixed_f_max, raw_fmax) if self.fixed_f_max is not None else _bucket_fmax(raw_fmax)
        qz: np.ndarray | None = None
        qzv: np.ndarray | None = None
        if self._has_qbits:
            assert (
                self.query_z_rank is not None
                and self.query_z_rank_valid is not None
                and self.bag_qbit_idx is not None
            )
            q_idx = self.bag_qbit_idx[g_bags]
            qz = np.ascontiguousarray(self.query_z_rank[q_idx], dtype=np.float32)
            qzv = np.ascontiguousarray(self.query_z_rank_valid[q_idx], dtype=np.bool_)
        batch = BatchTensors(
            bag_indices=g_bags,
            lengths=g_lens,
            x_spec=_to_tensor(xs, self.pin),
            x_prior=_to_tensor(xp, self.pin),
            valid=_to_tensor(val, self.pin),
            formula_id=_to_tensor(fid, self.pin),
            key_id=_to_tensor(kid, self.pin),
            is_true=_to_tensor(itr, self.pin),
            raw_eng=None if re is None else _to_tensor(re, self.pin),
            fp_u8=None if fu is None else _to_tensor(fu, self.pin),
            fp_pop=None if fp is None else _to_tensor(fp, self.pin),
            np_truth_bag=_to_tensor(self.np_truth_bag[g_bags].astype(bool, copy=True), self.pin),
            other_np=None if onp is None else _to_tensor(onp, self.pin),
            f_max=f_max_val,
            peak_cand=None if pc is None else _to_tensor(pc, self.pin),
            peak_cand_valid=None if pcv is None else _to_tensor(pcv, self.pin),
            bag_peak_feat=None if bpf is None else _to_tensor(bpf, self.pin),
            ref_peak_cand=None if rpc is None else _to_tensor(rpc, self.pin),
            query_z_rank=None if qz is None else _to_tensor(qz, self.pin),
            query_z_rank_valid=None if qzv is None else _to_tensor(qzv, self.pin),
            fp_u8_spec=None if fus is None else _to_tensor(fus, self.pin),
        )
        if self._use_cache:
            self._cache[idx] = batch
        return batch

    def __iter__(self):
        for i in range(len(self.groups)):
            yield self[i]


def _build_bucketed_batches(
    bag_indices: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    x_spec: np.ndarray,
    x_prior: np.ndarray,
    formula_id: np.ndarray,
    key_id: np.ndarray,
    is_true: np.ndarray,
    raw_eng: np.ndarray | None,
    fp_u8: np.ndarray | None,
    fp_pop: np.ndarray | None,
    np_truth_bag: np.ndarray,
    other_np: np.ndarray | None,
    batch_size: int,
    pin: bool,
    *,
    peak_cand: np.ndarray | None = None,
    peak_cand_valid: np.ndarray | None = None,
    peak_bag_feat: np.ndarray | None = None,
    bag_peak_idx: np.ndarray | None = None,
    peak_row_idx: np.ndarray | None = None,
    ref_peak_cand: np.ndarray | None = None,
    query_z_rank: np.ndarray | None = None,
    query_z_rank_valid: np.ndarray | None = None,
    bag_qbit_idx: np.ndarray | None = None,
    fp_u8_spec: np.ndarray | None = None,
    fixed_f_max: int | None = None,
    min_pad_n: int = 0,
    cache_batches: bool = False,
) -> BucketedLoader:
    return BucketedLoader(
        bag_indices,
        starts,
        ends,
        x_spec,
        x_prior,
        formula_id,
        key_id,
        is_true,
        raw_eng,
        fp_u8,
        fp_pop,
        np_truth_bag,
        other_np,
        batch_size=batch_size,
        pin=pin,
        peak_cand=peak_cand,
        peak_cand_valid=peak_cand_valid,
        peak_bag_feat=peak_bag_feat,
        bag_peak_idx=bag_peak_idx,
        peak_row_idx=peak_row_idx,
        ref_peak_cand=ref_peak_cand,
        query_z_rank=query_z_rank,
        query_z_rank_valid=query_z_rank_valid,
        bag_qbit_idx=bag_qbit_idx,
        fp_u8_spec=fp_u8_spec,
        fixed_f_max=fixed_f_max,
        min_pad_n=min_pad_n,
        cache_batches=cache_batches,
    )


def _apply_train_augmentations(
    batch: BatchTensors,
    cfg: SetRankConfig,
    dspec: _DeviceDerivedSpec,
    eng_group_spec: torch.Tensor,
    eng_group_raw: torch.Tensor,
    *,
    fwd_group_idx: int = -1,
    c1_group_idx: int = -1,
    ret_group_idx: int = -1,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    device = batch.x_spec.device
    b, n = batch.valid.shape
    x_spec = batch.x_spec
    x_prior = batch.x_prior
    valid = batch.valid
    is_true = batch.is_true
    raw_eng = batch.raw_eng
    peak_cand_valid = batch.peak_cand_valid
    ref_peak_cand = batch.ref_peak_cand
    query_z_rank = batch.query_z_rank
    query_z_rank_valid = batch.query_z_rank_valid

    changed_structure = False

    if cfg.rival_keep_min < 1.0:
        keep_p = torch.empty((b, 1), device=device, dtype=torch.float32).uniform_(cfg.rival_keep_min, 1.0)
        keep_cand = torch.rand((b, n), device=device) < keep_p
        new_valid = valid & (is_true | keep_cand)
        emptied = valid.any(dim=1) & ~new_valid.any(dim=1)
        first_idx = valid.float().argmax(dim=1)
        new_valid = new_valid | (emptied.unsqueeze(1) & F.one_hot(first_idx, n).bool())
        valid = new_valid
        changed_structure = True

    if cfg.withhold_prob > 0.0:
        has_true = (valid & is_true).any(dim=1)
        has_neg = (valid & ~is_true).any(dim=1)
        withhold = (torch.rand(b, device=device) < cfg.withhold_prob) & has_true & has_neg
        if changed_structure or withhold.any():
            drop_true = withhold.unsqueeze(1) & is_true
            valid = valid & ~drop_true
            is_true = is_true & ~drop_true
            changed_structure = True

    cleared_np = False
    if cfg.non_np_share > 0.0 and (dspec.np_clear_num.numel() > 0 or dspec.np_clear_cat.numel() > 0):
        use_clear = (torch.rand(b, device=device) < cfg.non_np_share) & batch.np_truth_bag & (valid & is_true).any(dim=1)
        if use_clear.any():
            x_prior = x_prior.clone()
            clear_rows = use_clear.unsqueeze(1) & is_true & valid
            if dspec.np_clear_num.numel() > 0:
                sub = x_prior.index_select(2, dspec.np_clear_num)
                sub = torch.where(clear_rows.unsqueeze(-1), torch.zeros_like(sub), sub)
                x_prior.index_copy_(2, dspec.np_clear_num, sub)
            if dspec.np_clear_cat.numel() > 0:
                sub_c = x_prior.index_select(2, dspec.np_clear_cat)
                nan_t = torch.tensor(float("nan"), device=device, dtype=torch.float32)
                sub_c = torch.where(clear_rows.unsqueeze(-1), nan_t, sub_c)
                x_prior.index_copy_(2, dspec.np_clear_cat, sub_c)
            cleared_np = True

    if changed_structure or cleared_np:
        x_spec, x_prior = _recompute_derived_gpu(
            x_spec,
            x_prior,
            valid,
            batch.formula_id,
            batch.other_np,
            dspec,
            recompute_spec=changed_structure,
            recompute_prior=True,
            f_max=batch.f_max,
        )

    m_spec = (~valid.unsqueeze(-1)) | ~torch.isfinite(x_spec)
    m_prior = (~valid.unsqueeze(-1)) | ~torch.isfinite(x_prior)
    eff_prior_dropout = 0.0 if cfg.residual_prior else cfg.prior_dropout
    if eff_prior_dropout > 0.0:
        drop_prior = torch.rand((b,), device=device) < eff_prior_dropout
        m_prior = m_prior | drop_prior[:, None, None]
    eng_valid = None if raw_eng is None else (valid.unsqueeze(-1) & torch.isfinite(raw_eng))
    if peak_cand_valid is not None:
        peak_cand_valid = peak_cand_valid & valid

    n_groups = eng_group_spec.shape[0]
    if cfg.engine_dropout > 0.0 and n_groups >= 2:
        drop_g = torch.rand((b, n_groups), device=device) < cfg.engine_dropout
        all_dropped = drop_g.all(dim=1)
        keep_g = torch.randint(0, n_groups, (b,), device=device)
        drop_g = drop_g & ~(all_dropped.unsqueeze(1) & F.one_hot(keep_g, n_groups).bool())
        spec_drop = (drop_g.float() @ eng_group_spec) > 0.5
        m_spec = m_spec | spec_drop.unsqueeze(1)
        if eng_valid is not None and eng_group_raw.shape[1] > 0:
            eng_drop = (drop_g.float() @ eng_group_raw) > 0.5
            eng_valid = eng_valid & ~eng_drop.unsqueeze(1)
        if peak_cand_valid is not None and fwd_group_idx >= 0:
            peak_cand_valid = peak_cand_valid & ~drop_g[:, fwd_group_idx].unsqueeze(1)
        if ref_peak_cand is not None and c1_group_idx >= 0:
            ref_peak_cand = torch.where(
                drop_g[:, c1_group_idx][:, None, None, None],
                torch.zeros_like(ref_peak_cand),
                ref_peak_cand,
            )
        if ret_group_idx >= 0:
            ret_drop = drop_g[:, ret_group_idx]
            if query_z_rank_valid is not None:
                query_z_rank_valid = query_z_rank_valid & ~ret_drop
            if query_z_rank is not None:
                query_z_rank = torch.where(
                    ret_drop.unsqueeze(-1),
                    torch.zeros_like(query_z_rank),
                    query_z_rank,
                )

    return (
        x_spec,
        m_spec,
        x_prior,
        m_prior,
        valid,
        is_true,
        eng_valid,
        peak_cand_valid,
        ref_peak_cand,
        query_z_rank,
        query_z_rank_valid,
    )


def _ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), model.parameters(), strict=True):
            if p_ema.is_floating_point() and p_src.requires_grad:
                p_ema.lerp_(p_src, 1.0 - decay)


@torch.inference_mode()
def _predict_batches(
    model: nn.Module,
    batches: Sequence[BatchTensors],
    starts: np.ndarray,
    ends: np.ndarray,
    n_rows: int,
    n_bags: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    oof_row = np.full(n_rows, np.nan, dtype=np.float64)
    zp_row = np.full(n_rows, np.nan, dtype=np.float64)
    oof_null = np.full(n_bags, np.nan, dtype=np.float64)
    zp_null = np.full(n_bags, np.nan, dtype=np.float64)
    nb = device.type == "cuda"

    for cpu_batch in batches:
        batch = cpu_batch.to(device, non_blocking=nb)
        m_spec = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_spec)
        m_prior = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_prior)
        eng_valid = None if batch.raw_eng is None else (batch.valid.unsqueeze(-1) & torch.isfinite(batch.raw_eng))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                x_spec=batch.x_spec,
                m_spec=m_spec,
                x_prior=batch.x_prior,
                m_prior=m_prior,
                valid=batch.valid,
                formula_id=batch.formula_id,
                raw_eng=batch.raw_eng,
                eng_valid=eng_valid,
                key_id=batch.key_id,
                fp_bits=batch.fp_u8,
                fp_pop=batch.fp_pop,
                f_max=batch.f_max,
                peak_cand=batch.peak_cand,
                peak_cand_valid=batch.peak_cand_valid,
                bag_peak_feat=batch.bag_peak_feat,
                ref_peak_cand=batch.ref_peak_cand,
                query_z_rank=batch.query_z_rank,
                query_z_rank_valid=batch.query_z_rank_valid,
                fp_bits_spec=batch.fp_u8_spec,
            )
        oof_b = out["logits"].mean(dim=1).float().cpu().numpy()
        zp_b = out["spec_logits"].mean(dim=1).float().cpu().numpy()
        nl_b = out["null_logit"].mean(dim=1).float().cpu().numpy()
        nls_b = out["null_logit_spec"].mean(dim=1).float().cpu().numpy()
        for idx_i, (bi, length) in enumerate(zip(batch.bag_indices.tolist(), batch.lengths.tolist(), strict=True)):
            s, e = int(starts[bi]), int(ends[bi])
            oof_row[s:e] = oof_b[idx_i, :length]
            zp_row[s:e] = zp_b[idx_i, :length]
            oof_null[bi] = float(nl_b[idx_i])
            zp_null[bi] = float(nls_b[idx_i])
    return oof_row, zp_row, oof_null, zp_null


def _calibrate_bag_temperature(
    scores_row: np.ndarray,
    null_bag: np.ndarray,
    is_true: np.ndarray,
    keys: Sequence[str | None],
    starts: np.ndarray,
    ends: np.ndarray,
    bag_indices: np.ndarray,
) -> float:
    scores_by_bag: list[np.ndarray] = []
    truth_idx_by_bag: list[int] = []
    for bi in bag_indices.tolist():
        s, e = int(starts[bi]), int(ends[bi])
        sc = scores_row[s:e]
        tr = is_true[s:e]
        nl = float(null_bag[bi])
        if len(sc) == 0 or not np.isfinite(sc).all() or not np.isfinite(nl):
            continue
        k_slice = keys[s:e]
        keep = key_representatives(np.array([0], dtype=np.int64), k_slice, sc)
        d_sc = sc[keep]
        d_tr = tr[keep]
        ext = np.append(d_sc, nl)
        if d_tr.any():
            true_pos = np.flatnonzero(d_tr)
            t_idx = int(true_pos[int(np.argmax(d_sc[true_pos]))])
        else:
            t_idx = len(d_sc)
        scores_by_bag.append(ext)
        truth_idx_by_bag.append(t_idx)
    if not scores_by_bag:
        return 1.0
    return rankeval.calibrate_temperature(scores_by_bag, truth_idx_by_bag)


def _batch_rr_counts(
    scores: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    k_max: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n = scores.shape
    device = scores.device
    if b == 0:
        return (
            torch.zeros(0, device=device, dtype=torch.int64),
            torch.zeros(0, device=device, dtype=torch.int64),
            torch.zeros(0, device=device, dtype=torch.bool),
        )
    if n == 0:
        return (
            torch.zeros(b, device=device, dtype=torch.int64),
            torch.zeros(b, device=device, dtype=torch.int64),
            torch.zeros(b, device=device, dtype=torch.bool),
        )
    val_b = valid.bool()
    true_b = is_true.bool()
    s_f64 = scores.double()
    if k_max is None:
        k_max = int(key_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1
    kid = key_id.long().clamp(0, k_max - 1)

    key_true_cnt = torch.zeros((b, k_max), device=device, dtype=torch.int64)
    key_true_cnt.scatter_add_(1, kid, (val_b & true_b).long())
    key_true = key_true_cnt > 0
    has_true = key_true.any(dim=1)

    row_scored = val_b & ~torch.isnan(s_f64)
    key_scored_cnt = torch.zeros((b, k_max), device=device, dtype=torch.int64)
    key_scored_cnt.scatter_add_(1, kid, row_scored.long())
    key_counted = key_scored_cnt > 0

    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
    s_clean = torch.where(row_scored, s_f64, neg_inf)
    key_score = torch.full((b, k_max), float("-inf"), device=device, dtype=torch.float64)
    key_score = key_score.scatter_reduce(1, kid, s_clean, reduce="amax", include_self=True)

    true_key_scores = torch.where(key_true, key_score, neg_inf)
    st = true_key_scores.max(dim=1).values
    st_finite = torch.isfinite(st)
    st_safe = torch.where(st_finite, st, torch.zeros_like(st))
    tol = torch.where(
        st_finite,
        TIE_RTOL * torch.maximum(torch.ones_like(st_safe), st_safe.abs()),
        torch.zeros_like(st_safe),
    )

    st_col = st.unsqueeze(1)
    tol_col = tol.unsqueeze(1)
    is_tied = (key_score == st_col) | ((key_score - st_col).abs() <= tol_col)
    is_above = (key_score > st_col) & ~is_tied
    neg_key = key_counted & ~key_true
    better = (neg_key & is_above).sum(dim=1, dtype=torch.int64)
    tied = (neg_key & is_tied).sum(dim=1, dtype=torch.int64)
    ok = has_true & st_finite
    return better, tied, ok


def _eval_subset_rr_fast(
    scores: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    k_max: int | None = None,
) -> np.ndarray:
    better, tied, ok = _batch_rr_counts(scores, valid, key_id, is_true, k_max=k_max)
    better_np = better.detach().cpu().numpy()
    tied_np = tied.detach().cpu().numpy()
    ok_np = ok.detach().cpu().numpy()
    return np.where(ok_np, expected_rr(better_np, tied_np), 0.0)


@torch.inference_mode()
def _eval_subset_rr_gpu(
    model: nn.Module,
    batches: Sequence[BatchTensors],
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.eval()
    nb = device.type == "cuda"
    better_list: list[torch.Tensor] = []
    tied_list: list[torch.Tensor] = []
    ok_list: list[torch.Tensor] = []
    for cpu_batch in batches:
        batch = cpu_batch.to(device, non_blocking=nb)
        m_spec = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_spec)
        m_prior = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_prior)
        eng_valid = None if batch.raw_eng is None else (batch.valid.unsqueeze(-1) & torch.isfinite(batch.raw_eng))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                x_spec=batch.x_spec,
                m_spec=m_spec,
                x_prior=batch.x_prior,
                m_prior=m_prior,
                valid=batch.valid,
                formula_id=batch.formula_id,
                raw_eng=batch.raw_eng,
                eng_valid=eng_valid,
                key_id=batch.key_id,
                fp_bits=batch.fp_u8,
                fp_pop=batch.fp_pop,
                f_max=batch.f_max,
                peak_cand=batch.peak_cand,
                peak_cand_valid=batch.peak_cand_valid,
                bag_peak_feat=batch.bag_peak_feat,
                ref_peak_cand=batch.ref_peak_cand,
                query_z_rank=batch.query_z_rank,
                query_z_rank_valid=batch.query_z_rank_valid,
                fp_bits_spec=batch.fp_u8_spec,
            )
        scores = out["logits"].mean(dim=1).float()
        better_b, tied_b, ok_b = _batch_rr_counts(
            scores, batch.valid, batch.key_id, batch.is_true, k_max=int(batch.x_spec.shape[1])
        )
        better_list.append(better_b)
        tied_list.append(tied_b)
        ok_list.append(ok_b)
    if not better_list:
        return 0.0
    better_np = torch.cat(better_list).cpu().numpy()
    tied_np = torch.cat(tied_list).cpu().numpy()
    ok_np = torch.cat(ok_list).cpu().numpy()
    rr = np.where(ok_np, expected_rr(better_np, tied_np), 0.0)
    return float(np.mean(rr)) if len(rr) else 0.0


def _compute_ranking_loss(
    logits: torch.Tensor,
    null_logit: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    cfg: SetRankConfig,
    k_max: int,
) -> torch.Tensor:
    if cfg.loss_mode == "hybrid_mrr":
        return hybrid_mrr_ce_loss(
            logits,
            null_logit,
            is_true,
            key_id,
            valid,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            label_smoothing=cfg.label_smoothing,
            k_max=k_max,
        )
    return key_listwise_loss(
        logits,
        null_logit,
        valid,
        key_id,
        is_true,
        label_smoothing=cfg.label_smoothing,
        k_max=k_max,
    )


def _compute_prior_loss(
    out: Mapping[str, torch.Tensor],
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    cfg: SetRankConfig,
    k_max: int,
) -> torch.Tensor:
    if cfg.residual_prior:
        return _compute_ranking_loss(
            out["spec_logits"].detach() + out["prior_logits"],
            out["null_logit"].detach(),
            valid,
            key_id,
            is_true,
            cfg,
            k_max,
        )
    return key_candidate_loss(
        out["prior_aux_logits"],
        valid,
        key_id,
        is_true,
        label_smoothing=cfg.label_smoothing,
        k_max=k_max,
    )


def _extract_is_c3(
    x_prior: torch.Tensor,
    m_prior: torch.Tensor,
    c3_prior_col_idx: int,
) -> torch.Tensor | None:
    if c3_prior_col_idx < 0:
        return None
    c3_col = x_prior[..., c3_prior_col_idx].float()
    c3_ok = ~m_prior[..., c3_prior_col_idx].bool() & torch.isfinite(c3_col)
    return ((c3_col > 0.5) & c3_ok).float()


def _compute_n_formulas(
    formula_id: torch.Tensor,
    valid: torch.Tensor,
    f_max: int,
) -> torch.Tensor:
    val_b = valid.bool()
    fid = formula_id.clamp(0, f_max - 1)
    f_cnt = torch.zeros((formula_id.shape[0], f_max), device=formula_id.device, dtype=torch.int64)
    f_cnt.scatter_add_(1, fid, val_b.long())
    return (f_cnt > 0).sum(dim=1)


def _compute_step_loss(
    model: FactorizedTabMSetRanker,
    out: Mapping[str, torch.Tensor],
    x_prior: torch.Tensor,
    m_prior: torch.Tensor,
    valid: torch.Tensor,
    formula_id: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    f_max: int,
    cfg: SetRankConfig,
    k_max: int,
) -> torch.Tensor:
    loss_zp = _compute_ranking_loss(
        out["spec_logits"],
        out["null_logit_spec"],
        valid,
        key_id,
        is_true,
        cfg,
        k_max,
    )
    if cfg.residual_prior:
        is_c3 = _extract_is_c3(x_prior, m_prior, cfg.c3_prior_col_idx)
        spec_det = out["spec_logits"].detach()
        if model.training and (cfg.spec_att_lo < 1.0 or cfg.spec_att_hi < 1.0 or cfg.spec_noise_std > 0.0):
            s_att = torch.empty(
                (spec_det.shape[0], 1, 1),
                device=spec_det.device,
                dtype=spec_det.dtype,
            ).uniform_(cfg.spec_att_lo, cfg.spec_att_hi)
            spec_for_fuse = spec_det * s_att
            if cfg.spec_noise_std > 0.0:
                spec_for_fuse = spec_for_fuse + torch.randn_like(spec_for_fuse) * cfg.spec_noise_std
        else:
            spec_for_fuse = spec_det
        has_prior = valid.bool() & (~m_prior.bool()).any(dim=-1)
        res_logits = model.fuse_detached(
            spec_for_fuse,
            out["prior_logits"],
            valid,
            formula_id,
            f_max=f_max,
            is_c3=is_c3,
            prior_basis=out.get("prior_basis"),
            h_spec=out.get("h_spec"),
            has_prior=has_prior,
        )
        with torch.autocast(device_type=res_logits.device.type, enabled=False):
            n_formulas = _compute_n_formulas(formula_id, valid, f_max)
            sum_res = _query_summary(res_logits, valid, n_formulas)
            res_null_logit = model.null_mlp(sum_res).squeeze(-1).float()
        loss_res = _compute_ranking_loss(
            res_logits,
            res_null_logit,
            valid,
            key_id,
            is_true,
            cfg,
            k_max,
        )
        loss_prior = key_candidate_loss(
            out["prior_logits"],
            valid,
            key_id,
            is_true,
            label_smoothing=cfg.label_smoothing,
            k_max=k_max,
        )
        return loss_zp + loss_res + cfg.prior_loss_weight * loss_prior
    loss_joint = _compute_ranking_loss(
        out["logits"],
        out["null_logit"],
        valid,
        key_id,
        is_true,
        cfg,
        k_max,
    )
    is_c3 = _extract_is_c3(x_prior, m_prior, cfg.c3_prior_col_idx)
    has_prior = valid.bool() & (~m_prior.bool()).any(dim=-1)
    res_logits = model.fuse_detached(
        out["spec_logits"],
        out["prior_logits"],
        valid,
        formula_id,
        f_max=f_max,
        is_c3=is_c3,
        prior_basis=out.get("prior_basis"),
        h_spec=out.get("h_spec"),
        has_prior=has_prior,
    )
    loss_res_aux = _compute_ranking_loss(
        res_logits,
        out["null_logit"].detach(),
        valid,
        key_id,
        is_true,
        cfg,
        k_max,
    )
    loss_prior = _compute_prior_loss(out, valid, key_id, is_true, cfg, k_max)
    return loss_joint + cfg.zp_loss_weight * loss_zp + cfg.prior_loss_weight * (0.5 * loss_prior + 0.5 * loss_res_aux)


def _eval_cached_fusion_rr(
    fusion: nn.Module,
    cached: Sequence[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            int,
        ]
    ],
) -> float:
    better_list: list[torch.Tensor] = []
    tied_list: list[torch.Tensor] = []
    ok_list: list[torch.Tensor] = []
    with torch.no_grad():
        for spec_l, prior_l, prior_b, h_s, has_p, val_b, fid_b, kid_b, true_b, c3_b, f_max_b in cached:
            fused = fusion(
                spec_l,
                prior_l,
                val_b,
                fid_b,
                f_max=f_max_b,
                is_c3=c3_b,
                prior_basis=prior_b,
                h_spec=h_s,
                has_prior=has_p,
            )
            scores = fused.mean(dim=1).float()
            better_b, tied_b, ok_b = _batch_rr_counts(
                scores, val_b, kid_b, true_b, k_max=int(spec_l.shape[2])
            )
            better_list.append(better_b)
            tied_list.append(tied_b)
            ok_list.append(ok_b)
    if not better_list:
        return 0.0
    better_np = torch.cat(better_list).cpu().numpy()
    tied_np = torch.cat(tied_list).cpu().numpy()
    ok_np = torch.cat(ok_list).cpu().numpy()
    rr = np.where(ok_np, expected_rr(better_np, tied_np), 0.0)
    return float(np.mean(rr)) if len(rr) else 0.0


def _calibrate_fusion_head(
    ema_model: FactorizedTabMSetRanker,
    val_batches: Sequence[BatchTensors],
    cfg: SetRankConfig,
    device: torch.device,
    use_bf16: bool,
    *,
    n_steps: int = 60,
    lr: float = 0.01,
    prox_weight: float = 0.10,
) -> tuple[float, float, dict[str, torch.Tensor]]:
    fusion = ema_model.fusion_head
    if fusion is None or len(val_batches) == 0:
        return 0.0, 0.0, {}
    ema_model.eval()
    nb = device.type == "cuda"
    cached: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            int,
        ]
    ] = []
    with torch.no_grad():
        for cpu_batch in val_batches:
            batch = cpu_batch.to(device, non_blocking=nb)
            m_spec = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_spec)
            m_prior = (~batch.valid.unsqueeze(-1)) | ~torch.isfinite(batch.x_prior)
            eng_valid = None if batch.raw_eng is None else (batch.valid.unsqueeze(-1) & torch.isfinite(batch.raw_eng))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = ema_model(
                    x_spec=batch.x_spec,
                    m_spec=m_spec,
                    x_prior=batch.x_prior,
                    m_prior=m_prior,
                    valid=batch.valid,
                    formula_id=batch.formula_id,
                    raw_eng=batch.raw_eng,
                    eng_valid=eng_valid,
                    key_id=batch.key_id,
                    fp_bits=batch.fp_u8,
                    fp_pop=batch.fp_pop,
                    f_max=batch.f_max,
                    peak_cand=batch.peak_cand,
                    peak_cand_valid=batch.peak_cand_valid,
                    bag_peak_feat=batch.bag_peak_feat,
                    ref_peak_cand=batch.ref_peak_cand,
                    query_z_rank=batch.query_z_rank,
                    query_z_rank_valid=batch.query_z_rank_valid,
                    fp_bits_spec=batch.fp_u8_spec,
                )
            is_c3 = _extract_is_c3(batch.x_prior, m_prior, cfg.c3_prior_col_idx)
            has_prior = batch.valid.bool() & (~m_prior.bool()).any(dim=-1)
            prior_b = out.get("prior_basis")
            h_s = out.get("h_spec")
            cached.append(
                (
                    out["spec_logits"].detach().float().clone(),
                    out["prior_logits"].detach().float().clone(),
                    None if prior_b is None else prior_b.detach().float().clone(),
                    None if h_s is None else h_s.detach().float().clone(),
                    has_prior.detach().clone(),
                    batch.valid.detach().clone(),
                    batch.formula_id.detach().clone(),
                    batch.key_id.detach().clone(),
                    batch.is_true.detach().clone(),
                    None if is_c3 is None else is_c3.detach().clone(),
                    batch.f_max,
                )
            )
    rr_before = _eval_cached_fusion_rr(fusion, cached)
    init_state = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
    best_state = {k: v.clone() for k, v in init_state.items()}
    best_rr = rr_before

    gate_last = fusion.gate_mlp[-1]
    c3_last = fusion.c3_mlp[-1]
    assert isinstance(gate_last, nn.Linear) and isinstance(c3_last, nn.Linear)
    free_params = [gate_last.bias]
    prox_params = [gate_last.weight, c3_last.weight, c3_last.bias, fusion.log_tau_s]
    cal_params = free_params + prox_params
    prox_init = [p.detach().clone() for p in prox_params]

    try:
        for p in ema_model.parameters():
            p.requires_grad_(False)
        for p in cal_params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(cal_params, lr=lr)
        for step_i in range(1, n_steps + 1):
            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            total_bags = 0
            for spec_l, prior_l, prior_b, h_s, has_p, val_b, fid_b, kid_b, true_b, c3_b, f_max_b in cached:
                n_listed = int((val_b.bool() & true_b.bool()).any(dim=1).sum().item())
                if n_listed == 0:
                    continue
                fused = fusion(
                    spec_l,
                    prior_l,
                    val_b,
                    fid_b,
                    f_max=f_max_b,
                    is_c3=c3_b,
                    prior_basis=prior_b,
                    h_spec=h_s,
                    has_prior=has_p,
                )
                k_max = int(spec_l.shape[2])
                l_mrr = truncated_lambdarank_mrr_loss(
                    fused,
                    true_b,
                    kid_b,
                    val_b,
                    tau=cfg.mrr_tau,
                    k_max=k_max,
                )
                l_ce = key_candidate_loss(
                    fused,
                    val_b,
                    kid_b,
                    true_b,
                    label_smoothing=cfg.label_smoothing,
                    k_max=k_max,
                )
                total_loss = total_loss + (l_mrr + 0.35 * l_ce) * float(n_listed)
                total_bags += n_listed
            loss = total_loss / float(max(total_bags, 1))
            if prox_weight > 0.0:
                prox = torch.zeros((), device=device, dtype=torch.float32)
                for p, p0 in zip(prox_params, prox_init, strict=True):
                    prox = prox + (p.float() - p0.float()).pow(2).sum()
                loss = loss + float(prox_weight) * prox
            loss.backward()
            opt.step()
            if step_i % 5 == 0 or step_i == n_steps:
                rr_now = _eval_cached_fusion_rr(fusion, cached)
                if rr_now > best_rr:
                    best_rr = rr_now
                    best_state = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
        fusion.load_state_dict(best_state)
    finally:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    return rr_before, best_rr, {k: v.detach().cpu().clone() for k, v in best_state.items()}


def _load_warm_start_state(
    model: FactorizedTabMSetRanker,
    ckpt_path: Path,
    *,
    spec_cols: Sequence[str] | None = None,
    prior_cols: Sequence[str] | None = None,
    core_engine_cols: Sequence[str] | None = None,
) -> tuple[int, int]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"warm-start checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = ckpt["model_state_dict"] if isinstance(ckpt, Mapping) and "model_state_dict" in ckpt else ckpt
    if not isinstance(src_state, Mapping):
        raise ValueError(f"invalid checkpoint format in {ckpt_path}")
    skip_prefixes: list[str] = []
    if isinstance(ckpt, Mapping):
        src_cfg = ckpt.get("cfg")
        if isinstance(src_cfg, Mapping):
            if src_cfg.get("n_bins") != model.cfg.n_bins:
                skip_prefixes.extend(("spec_encoder.", "prior_tower."))
            src_pk = (
                src_cfg.get("use_peaks"),
                src_cfg.get("n_peak_channels"),
                src_cfg.get("n_ref_peak_channels"),
                src_cfg.get("n_bag_peak_feats"),
            )
            dst_pk = (
                model.cfg.use_peaks,
                model.cfg.n_peak_channels,
                model.cfg.n_ref_peak_channels,
                model.cfg.n_bag_peak_feats,
            )
            if src_pk != dst_pk:
                skip_prefixes.append("peak_block.")
            if bool(src_cfg.get("use_substructure_consensus", False)) != model.cfg.use_substructure_consensus:
                skip_prefixes.extend(("substruct_consensus.", "substruct_norm.", "substruct_proj."))
            if bool(src_cfg.get("use_prior_set_context", False)) != model.cfg.use_prior_set_context:
                skip_prefixes.extend(("prior_tower.ctx_norm.", "prior_tower.ctx_proj."))
            if (
                bool(src_cfg.get("use_bayesian_fusion", False)) != model.cfg.use_bayesian_fusion
                or (int(src_cfg.get("c3_prior_col_idx", -1)) >= 0) != (model.cfg.c3_prior_col_idx >= 0)
                or int(src_cfg.get("n_fusion_basis", 0)) != model.cfg.n_fusion_basis
                or (
                    model.cfg.n_fusion_basis > 0
                    and int(src_cfg.get("d_fusion_spec", 16)) != model.cfg.d_fusion_spec
                )
            ):
                skip_prefixes.append("fusion_head.")
            if int(src_cfg.get("n_fusion_basis", 0)) != model.cfg.n_fusion_basis:
                skip_prefixes.append("prior_tower.basis_head.")
            if (
                bool(src_cfg.get("use_query_bits", False)) != model.cfg.use_query_bits
                or int(src_cfg.get("d_qbit", 48)) != model.cfg.d_qbit
            ):
                skip_prefixes.extend(("query_bit_unary.", "query_bit_rival."))
        if spec_cols is not None and "spec_cols" in ckpt and list(ckpt["spec_cols"]) != list(spec_cols):
            skip_prefixes.append("spec_encoder.")
        if prior_cols is not None and "prior_cols" in ckpt and list(ckpt["prior_cols"]) != list(prior_cols):
            skip_prefixes.append("prior_tower.")
        if (
            core_engine_cols is not None
            and "core_engine_cols" in ckpt
            and list(ckpt["core_engine_cols"]) != list(core_engine_cols)
        ):
            skip_prefixes.extend(("tanimoto_consensus.", "consensus_proj.", "wf_eng_norm.", "wf_eng_proj."))
    dst_state = model.state_dict()
    for prefix, probe_key in (
        ("peak_block.", "peak_block.peak_mlp.0.weight"),
        ("prior_tower.ctx_", "prior_tower.ctx_proj.weight"),
        ("prior_tower.basis_head.", "prior_tower.basis_head.weight"),
        ("fusion_head.gate_mlp.", "fusion_head.gate_mlp.0.weight"),
        ("fusion_head.gate_mlp.", "fusion_head.gate_mlp.3.weight"),
        ("fusion_head.c3_mlp.", "fusion_head.c3_mlp.0.weight"),
        ("fusion_head.cand_spec_proj.", "fusion_head.cand_spec_proj.2.weight"),
        ("fusion_head.bag_spec_proj.", "fusion_head.bag_spec_proj.2.weight"),
        ("query_bit_unary.", "query_bit_unary.net.1.weight"),
        ("query_bit_rival.", "query_bit_rival.net.1.weight"),
    ):
        if probe_key in dst_state:
            s_t = src_state.get(probe_key)
            if s_t is None or s_t.shape != dst_state[probe_key].shape:
                skip_prefixes.append(prefix)
    skip_tuple = tuple(skip_prefixes)
    n_loaded = 0
    n_skipped = 0
    for name, dst_t in dst_state.items():
        if name in _PREPROCESSOR_BUFFER_KEYS or (skip_tuple and name.startswith(skip_tuple)):
            n_skipped += 1
            continue
        src_t = src_state.get(name)
        if src_t is not None and src_t.shape == dst_t.shape and src_t.dtype == dst_t.dtype:
            dst_state[name] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
            n_loaded += 1
        else:
            n_skipped += 1
    model.load_state_dict(dst_state)
    return n_loaded, n_skipped


def _eval_subset_rr(
    scores_row: np.ndarray,
    is_true: np.ndarray,
    keys: Sequence[str | None],
    starts: np.ndarray,
    ends: np.ndarray,
    bag_indices: np.ndarray,
) -> float:
    if len(bag_indices) == 0:
        return 0.0
    row_slices = [np.arange(int(starts[bi]), int(ends[bi]), dtype=np.int64) for bi in bag_indices.tolist()]
    row_idx = np.concatenate(row_slices)
    sizes = ends[bag_indices] - starts[bag_indices]
    sub_starts = np.r_[0, np.cumsum(sizes[:-1])].astype(np.int64)
    sub_keys = [keys[i] for i in row_idx.tolist()]
    rr = grouped_rr(sub_starts, is_true[row_idx], scores_row[row_idx], keys=sub_keys)
    return float(np.mean(np.nan_to_num(rr, nan=0.0))) if len(rr) else 0.0


def _seed_all(seed: int) -> None:
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_for_step(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.01 + 0.99 * cosine)


def _train_model(
    n_spec: int,
    n_prior: int,
    n_engines: int,
    monotone_prior_idx: Sequence[int],
    monotone_all_idx: Sequence[int] | None,
    cfg: SetRankConfig,
    spec_prep: FeaturePreprocessor,
    prior_prep: FeaturePreprocessor,
    train_batches: Sequence[BatchTensors],
    dspec: _DeviceDerivedSpec,
    eng_group_spec: torch.Tensor,
    eng_group_raw: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    epochs: int,
    seed: int,
    *,
    val_batches: Sequence[BatchTensors] | None = None,
    val_bag_indices: np.ndarray | None = None,
    starts: np.ndarray | None = None,
    ends: np.ndarray | None = None,
    n_rows: int = 0,
    n_bags: int = 0,
    is_true: np.ndarray | None = None,
    keys: Sequence[str | None] | None = None,
    compiled_slot: list[tuple[FactorizedTabMSetRanker, nn.Module]] | None = None,
    patience: int = 0,
    fwd_group_idx: int = -1,
    c1_group_idx: int = -1,
    ret_group_idx: int = -1,
    init_ckpt_path: Path | None = None,
    spec_cols: Sequence[str] | None = None,
    prior_cols: Sequence[str] | None = None,
    core_engine_cols: Sequence[str] | None = None,
    frozen_fusion_state: Mapping[str, torch.Tensor] | None = None,
) -> tuple[FactorizedTabMSetRanker, dict[int, float], int, tuple[np.ndarray, np.ndarray] | None]:
    del val_bag_indices, is_true, keys
    if patience < 0:
        raise ValueError(f"patience must be >= 0, got {patience}")
    _seed_all(seed)
    if compiled_slot is not None and len(compiled_slot) > 0:
        model, train_mod = compiled_slot[0]
        init_model = FactorizedTabMSetRanker(
            n_spec=n_spec,
            n_prior=n_prior,
            n_engines=n_engines,
            monotone_prior_idx=monotone_prior_idx,
            monotone_all_idx=monotone_all_idx,
            cfg=cfg,
            spec_preprocessor=spec_prep,
            prior_preprocessor=prior_prep,
        )
        if init_ckpt_path is not None:
            _load_warm_start_state(
                init_model,
                init_ckpt_path,
                spec_cols=spec_cols,
                prior_cols=prior_cols,
                core_engine_cols=core_engine_cols,
            )
        model.load_state_dict(init_model.state_dict())
        model.zero_grad(set_to_none=True)
        del init_model
    else:
        model = FactorizedTabMSetRanker(
            n_spec=n_spec,
            n_prior=n_prior,
            n_engines=n_engines,
            monotone_prior_idx=monotone_prior_idx,
            monotone_all_idx=monotone_all_idx,
            cfg=cfg,
            spec_preprocessor=spec_prep,
            prior_preprocessor=prior_prep,
        )
        if init_ckpt_path is not None:
            _load_warm_start_state(
                model,
                init_ckpt_path,
                spec_cols=spec_cols,
                prior_cols=prior_cols,
                core_engine_cols=core_engine_cols,
            )
        model = model.to(device)
        train_mod = torch.compile(model, dynamic=True) if use_compile else model
        if compiled_slot is not None:
            compiled_slot.append((model, train_mod))

    if model.fusion_head is not None:
        if frozen_fusion_state is not None:
            model.fusion_head.load_state_dict(
                {k: v.to(device=device) for k, v in frozen_fusion_state.items()}
            )
            for p in model.fusion_head.parameters():
                p.requires_grad_(False)
        else:
            for p in model.fusion_head.parameters():
                p.requires_grad_(True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        model.parameter_groups(),
        lr=cfg.lr,
        fused=(device.type == "cuda"),
    )

    n_batches = len(train_batches)
    total_steps = max(1, epochs * n_batches)
    rng = np.random.default_rng(seed)
    nb = device.type == "cuda"
    mono_pen_cols = model.prior_tower.monotone_prior_idx
    step = 0

    history: dict[int, float] = {}
    best_epoch = epochs
    best_rr = -1.0
    best_ema_state: dict[str, torch.Tensor] | None = None
    best_val_pair: tuple[np.ndarray, np.ndarray] | None = None
    has_val = val_batches is not None and len(val_batches) > 0
    stale_epochs = 0
    min_stop_epoch = max(4, patience) if patience > 0 else 0
    min_best_epoch = min(max(1, patience // 2), epochs) if patience > 0 else 1

    for epoch in range(1, epochs + 1):
        train_mod.train()
        order = rng.permutation(n_batches)
        for bi in order.tolist():
            lr_now = _lr_for_step(step, total_steps, cfg.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            batch = train_batches[bi].to(device, non_blocking=nb)
            x_s, m_s, x_p, m_p, val_m, tr_m, eng_v, pk_val_m, ref_pk_m, qz_m, qzv_m = _apply_train_augmentations(
                batch,
                cfg,
                dspec,
                eng_group_spec,
                eng_group_raw,
                fwd_group_idx=fwd_group_idx,
                c1_group_idx=c1_group_idx,
                ret_group_idx=ret_group_idx,
            )

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = train_mod(
                    x_spec=x_s,
                    m_spec=m_s,
                    x_prior=x_p,
                    m_prior=m_p,
                    valid=val_m,
                    formula_id=batch.formula_id,
                    raw_eng=batch.raw_eng,
                    eng_valid=eng_v,
                    key_id=batch.key_id,
                    fp_bits=batch.fp_u8,
                    fp_pop=batch.fp_pop,
                    f_max=batch.f_max,
                    peak_cand=batch.peak_cand,
                    peak_cand_valid=pk_val_m,
                    bag_peak_feat=batch.bag_peak_feat,
                    ref_peak_cand=ref_pk_m,
                    query_z_rank=qz_m,
                    query_z_rank_valid=qzv_m,
                    fp_bits_spec=batch.fp_u8_spec,
                )
            k_max = int(batch.x_spec.shape[1])
            loss = _compute_step_loss(
                model,
                out,
                x_p,
                m_p,
                val_m,
                batch.formula_id,
                batch.key_id,
                tr_m,
                batch.f_max,
                cfg,
                k_max,
            )
            if cfg.mono_penalty > 0.0 and len(mono_pen_cols) > 0 and (step % 2 == 0):
                m_col = int(mono_pen_cols[int(rng.integers(len(mono_pen_cols)))])
                delta = torch.empty((), device=device, dtype=torch.float32).uniform_(0.25, 1.5)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss_mono = model.prior_tower.monotonicity_penalty(
                        x_p,
                        m_p,
                        val_m,
                        out["prior_logits"],
                        m_col,
                        delta,
                        formula_id=batch.formula_id,
                        f_max=batch.f_max,
                    )
                loss = loss + (2.0 * cfg.mono_penalty) * loss_mono
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            step += 1
            eff_decay = min(cfg.ema_decay, 1.0 - 1.0 / float(step + 1))
            _ema_update(ema_model, model, eff_decay)

        if has_val and val_batches is not None:
            rr = _eval_subset_rr_gpu(ema_model, val_batches, device, use_bf16)
            history[epoch] = rr
            if epoch >= min_best_epoch:
                if rr > best_rr:
                    best_rr = rr
                    best_epoch = epoch
                    best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            if patience > 0 and epoch >= min_stop_epoch and stale_epochs >= patience:
                break

    if best_ema_state is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
        if (
            val_batches is not None
            and starts is not None
            and ends is not None
            and n_rows > 0
            and n_bags > 0
        ):
            v_oof, _, v_nl, _ = _predict_batches(
                ema_model, val_batches, starts, ends, n_rows, n_bags, device, use_bf16
            )
            best_val_pair = (v_oof, v_nl)

    if compiled_slot is None and use_compile:
        torch.compiler.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ema_model, history, best_epoch, best_val_pair


def _bag_summary(bags_df: pl.DataFrame) -> dict:
    if bags_df.height == 0:
        return {"bags": 0}
    listed = bags_df["listed"].cast(pl.Boolean).fill_null(False).to_numpy()
    out: dict[str, object] = {
        "bags": int(bags_df.height),
        "listed_share": float(listed.mean()),
        "rr": float(bags_df["rr"].mean()),
        "top1": float(bags_df["top1"].mean()),
        "recall_at_25": float(bags_df["recall_at_25"].mean()),
    }
    for col in ("wf_rr", "xf_rr", "nll_raw", "nll_cal"):
        if col in bags_df.columns:
            arr = bags_df[col].to_numpy().astype(np.float64)
            fin = arr[np.isfinite(arr)]
            out[col] = float(fin.mean()) if len(fin) else None
    return out


def _reduce_by_fold(
    work: pl.DataFrame,
    row_fold: np.ndarray,
    scores: np.ndarray,
    null_row: np.ndarray,
    fold_temps: dict[int, float],
    schema: lgb_baseline.FeatureSchema,
) -> pl.DataFrame:
    has_c3 = "is_c3" in work.columns
    keep_cols = [schema.bag_col, schema.key_col, schema.truth_col]
    if schema.formula_col in work.columns and schema.formula_col not in keep_cols:
        keep_cols.append(schema.formula_col)
    if has_c3 and "is_c3" not in keep_cols:
        keep_cols.append("is_c3")
    parts: list[pl.DataFrame] = []
    for k in sorted(fold_temps):
        mask = row_fold == k
        if not mask.any():
            continue
        sub_scores = scores[mask]
        sub_null = null_row[mask]
        if not np.isfinite(sub_scores).all() or not np.isfinite(sub_null).all():
            raise ValueError(f"fold {k}: non-finite predictions in evaluated fold")
        sub = work.filter(pl.Series(mask)).select(keep_cols)
        if schema.bag_col != "bag":
            sub = sub.rename({schema.bag_col: "bag"})
        sub = sub.with_columns(
            pl.Series("_score", sub_scores),
            pl.Series("null_logit", sub_null),
        )
        parts.append(
            rankeval.reduce_candidates(
                sub,
                temperature=float(fold_temps[k]),
                key_col=schema.key_col,
                formula_col=schema.formula_col,
                score_col="_score",
                truth_col=schema.truth_col,
                generated_col="is_c3" if has_c3 else None,
                null_logit_col="null_logit",
            )
        )
    if not parts:
        empty_schema: dict[str, pl.DataType] = {
            "bag": pl.Int64,
            schema.key_col: pl.String,
            "_score": pl.Float64,
            schema.truth_col: pl.Boolean,
            "null_logit": pl.Float64,
        }
        if has_c3:
            empty_schema["is_c3"] = pl.Boolean
        return rankeval.reduce_candidates(
            pl.DataFrame(schema=empty_schema),
            key_col=schema.key_col,
            formula_col=schema.formula_col,
            score_col="_score",
            truth_col=schema.truth_col,
            generated_col="is_c3" if has_c3 else None,
            null_logit_col="null_logit",
        )
    return pl.concat(parts, how="vertical_relaxed").sort("bag")


def _prepare_panel(
    panel_path: Path,
    fp_dir: Path | None,
    schema: lgb_baseline.FeatureSchema,
    use_tanimoto: bool,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    raw_df = pl.read_parquet(panel_path)
    for col in (schema.bag_col, schema.formula_col, schema.truth_col, schema.key_col):
        if col not in raw_df.columns:
            raise ValueError(f"{panel_path} missing required column {col!r}")
    fp_u8, fp_pop = _load_fps(panel_path, fp_dir, raw_df.height, use_tanimoto)
    if not raw_df[schema.bag_col].is_sorted():
        work = raw_df.with_row_index("_orig_row").sort(schema.bag_col, maintain_order=True)
        orig_row = work["_orig_row"].to_numpy()
        work = work.drop("_orig_row")
        if fp_u8 is not None and fp_pop is not None:
            fp_u8 = np.ascontiguousarray(fp_u8[orig_row])
            fp_pop = np.ascontiguousarray(fp_pop[orig_row])
    else:
        work = raw_df
        orig_row = np.arange(raw_df.height, dtype=np.int64)

    n_rows = work.height
    bags = work[schema.bag_col].to_numpy()
    starts = np.flatnonzero(np.r_[True, bags[1:] != bags[:-1]]) if n_rows else np.zeros(0, dtype=np.int64)
    ends = np.r_[starts[1:], n_rows] if n_rows else np.zeros(0, dtype=np.int64)
    ubags = bags[starts]
    bag_idx = np.repeat(np.arange(len(ubags), dtype=np.int64), ends - starts) if n_rows else np.zeros(0, dtype=np.int64)
    return work, orig_row, starts, ends, ubags, bag_idx, fp_u8, fp_pop


def _permute_spectral_with_src(
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    seed: int,
    *,
    include_ppm: bool,
) -> tuple[pl.DataFrame, np.ndarray]:
    if schema.bag_col not in df.columns:
        raise ValueError(f"missing required column {schema.bag_col!r}")
    src = lgb_baseline.spectral_derangement(df, schema, seed=seed)
    cols = [c for c in schema.spectral_cols if c in df.columns]
    if include_ppm and schema.ppm_col is not None and schema.ppm_col in df.columns and schema.ppm_col not in cols:
        cols.append(schema.ppm_col)
    if not cols or df.height == 0:
        return df.clone(), src
    gather_idx = pl.Series(src)
    return df.with_columns(pl.col(c).gather(gather_idx).alias(c) for c in cols), src


def _score_swap_variant(
    model: nn.Module,
    eval_df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    spec_idx: Sequence[int],
    prior_idx: Sequence[int],
    core_engine_cols: Sequence[str],
    enums: Mapping[str, pl.Enum],
    eval_starts: np.ndarray,
    eval_ends: np.ndarray,
    eval_fid: np.ndarray,
    eval_kid: np.ndarray,
    eval_true: np.ndarray,
    eval_fp_u8: np.ndarray | None,
    eval_fp_pop: np.ndarray | None,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
    include_ppm: bool,
    *,
    eval_peak_cand: np.ndarray | None = None,
    eval_peak_cand_valid: np.ndarray | None = None,
    eval_peak_bag_feat: np.ndarray | None = None,
    eval_bag_peak_idx: np.ndarray | None = None,
    eval_peak_orig_row: np.ndarray | None = None,
    eval_ref_peak_cand: np.ndarray | None = None,
    eval_query_z_rank: np.ndarray | None = None,
    eval_query_z_rank_valid: np.ndarray | None = None,
    eval_bag_qbit_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    zp_df = lgb_baseline.clear_all_priors(eval_df, schema)
    perm_df, src = _permute_spectral_with_src(zp_df, schema, seed=seed, include_ppm=include_ppm)
    x_s, x_p = _extract_split_features(perm_df, schema, eval_starts, eval_ends, spec_idx, prior_idx, enums)
    raw_e = _extract_raw_engines(perm_df, core_engine_cols)
    n_ebags = len(eval_starts)
    ebag_ids = np.arange(n_ebags, dtype=np.int64)
    perm_peak_row_idx = None if eval_peak_orig_row is None else eval_peak_orig_row[src]
    perm_fp_u8_spec = None if eval_fp_u8 is None else np.ascontiguousarray(eval_fp_u8[src], dtype=np.uint8)
    batches = _build_bucketed_batches(
        ebag_ids,
        eval_starts,
        eval_ends,
        x_s,
        x_p,
        eval_fid,
        eval_kid,
        eval_true,
        raw_e,
        eval_fp_u8,
        eval_fp_pop,
        np.zeros(n_ebags, dtype=bool),
        None,
        batch_size=max(batch_size, 64),
        pin=(device.type == "cuda"),
        peak_cand=eval_peak_cand,
        peak_cand_valid=eval_peak_cand_valid,
        peak_bag_feat=eval_peak_bag_feat,
        bag_peak_idx=eval_bag_peak_idx,
        peak_row_idx=perm_peak_row_idx,
        ref_peak_cand=eval_ref_peak_cand,
        query_z_rank=eval_query_z_rank,
        query_z_rank_valid=eval_query_z_rank_valid,
        bag_qbit_idx=eval_bag_qbit_idx,
        fp_u8_spec=perm_fp_u8_spec,
    )
    _, zp_row, _, zp_null = _predict_batches(
        model, batches, eval_starts, eval_ends, eval_df.height, n_ebags, device, use_bf16
    )
    return zp_row, zp_null


def _evaluate_zeroshot(
    args: argparse.Namespace,
    schema: lgb_baseline.FeatureSchema,
    spec_idx: Sequence[int],
    prior_idx: Sequence[int],
    core_engine_cols: Sequence[str],
    fold_models: Mapping[int, FactorizedTabMSetRanker],
    fold_enums: Mapping[int, Mapping[str, pl.Enum]],
    fold_temps: Mapping[int, float],
    component_trained: Mapping[int, np.ndarray],
    all_folds: Sequence[int],
    cfg: SetRankConfig,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    zs_panel = Path(args.zeroshot_panel)
    zs_out = Path(args.zeroshot_out_dir) if args.zeroshot_out_dir else Path(args.out_dir) / "zeroshot"
    zs_out.mkdir(parents=True, exist_ok=True)

    zs_work, zs_orig_row, zs_starts, zs_ends, zs_ubags, zs_bag_idx, zs_fp_u8, zs_fp_pop = _prepare_panel(
        zs_panel, args.zeroshot_fp_dir, schema, cfg.use_tanimoto or cfg.use_query_bits
    )
    n_rows = zs_work.height
    n_bags = len(zs_starts)
    zs_peaks = _load_peaks(zs_panel, args.zeroshot_fp_dir, n_rows, zs_ubags, cfg.use_peaks)
    zs_qbits = _load_query_bits(
        zs_panel, args.zeroshot_fp_dir, zs_ubags, cfg.use_query_bits, required=cfg.use_query_bits
    )
    if cfg.use_query_bits:
        assert zs_qbits is not None
        if zs_fp_u8 is None:
            raise FileNotFoundError(
                f"fingerprint files required for zeroshot panel {zs_panel} because model has use_query_bits=True"
            )
        if zs_qbits.query_z_rank.shape[1] != zs_fp_u8.shape[1] * 8:
            raise ValueError(
                f"zeroshot query_z_rank width {zs_qbits.query_z_rank.shape[1]} != fp_u8 bits {zs_fp_u8.shape[1] * 8}"
            )
    zs_ref_peak_cand: np.ndarray | None = None
    if cfg.use_peaks:
        if zs_peaks is None:
            raise FileNotFoundError(
                f"peak tensors required for zeroshot panel {zs_panel} because model has use_peaks=True"
            )
        if zs_peaks.n_peak_channels != cfg.n_peak_channels:
            raise ValueError(
                f"zeroshot peak channels {zs_peaks.n_peak_channels} != model {cfg.n_peak_channels}"
            )
        if zs_peaks.n_bag_peak_feats != cfg.n_bag_peak_feats:
            raise ValueError(
                f"zeroshot bag peak feats {zs_peaks.n_bag_peak_feats} != model {cfg.n_bag_peak_feats}"
            )
        if cfg.n_ref_peak_channels > 0 and zs_peaks.ref_peak_cand is not None:
            if zs_peaks.n_ref_peak_channels != cfg.n_ref_peak_channels:
                raise ValueError(
                    f"zeroshot ref peak channels {zs_peaks.n_ref_peak_channels} != model {cfg.n_ref_peak_channels}"
                )
            zs_ref_peak_cand = zs_peaks.ref_peak_cand

    zs_true = lgb_baseline._propagated_truth(zs_work, schema)
    zs_fid, zs_kid = _compute_bag_ids(zs_work, schema)
    zs_raw_eng = _extract_raw_engines(zs_work, core_engine_cols)
    all_ebags = np.arange(n_bags, dtype=np.int64)

    zp_df = lgb_baseline.clear_all_priors(zs_work, schema)
    swap_df, swap_src = _permute_spectral_with_src(zp_df, schema, seed=cfg.seed, include_ppm=False)
    swap_ppm_df, swap_ppm_src = _permute_spectral_with_src(zp_df, schema, seed=cfg.seed, include_ppm=True)
    swap_raw_eng = _extract_raw_engines(swap_df, core_engine_cols)
    swap_ppm_raw_eng = _extract_raw_engines(swap_ppm_df, core_engine_cols)

    pin_mem = device.type == "cuda"
    plain_peak_kw = (
        {}
        if zs_peaks is None
        else {
            "peak_cand": zs_peaks.peak_cand,
            "peak_cand_valid": zs_peaks.peak_cand_valid,
            "peak_bag_feat": zs_peaks.peak_bag_feat,
            "bag_peak_idx": zs_peaks.bag_peak_idx,
            "peak_row_idx": zs_orig_row,
            "ref_peak_cand": zs_ref_peak_cand,
        }
    )
    swap_peak_kw = (
        {}
        if zs_peaks is None
        else {
            "peak_cand": zs_peaks.peak_cand,
            "peak_cand_valid": zs_peaks.peak_cand_valid,
            "peak_bag_feat": zs_peaks.peak_bag_feat,
            "bag_peak_idx": zs_peaks.bag_peak_idx,
            "peak_row_idx": zs_orig_row[swap_src],
            "ref_peak_cand": zs_ref_peak_cand,
        }
    )
    swap_ppm_peak_kw = (
        {}
        if zs_peaks is None
        else {
            "peak_cand": zs_peaks.peak_cand,
            "peak_cand_valid": zs_peaks.peak_cand_valid,
            "peak_bag_feat": zs_peaks.peak_bag_feat,
            "bag_peak_idx": zs_peaks.bag_peak_idx,
            "peak_row_idx": zs_orig_row[swap_ppm_src],
            "ref_peak_cand": zs_ref_peak_cand,
        }
    )
    zs_qbit_kw = (
        {}
        if zs_qbits is None
        else {
            "query_z_rank": zs_qbits.query_z_rank,
            "query_z_rank_valid": zs_qbits.query_z_rank_valid,
            "bag_qbit_idx": zs_qbits.bag_qbit_idx,
        }
    )
    swap_fp_spec = None if zs_fp_u8 is None else np.ascontiguousarray(zs_fp_u8[swap_src], dtype=np.uint8)
    swap_ppm_fp_spec = None if zs_fp_u8 is None else np.ascontiguousarray(zs_fp_u8[swap_ppm_src], dtype=np.uint8)

    text_cats = [c for c in schema.categorical_cols if zs_work.schema[c] in (pl.String, pl.Categorical)]
    cached_plain = None
    cached_swap = None
    cached_swap_ppm = None
    if not text_cats:
        xs, xp = _extract_split_features(zs_work, schema, zs_starts, zs_ends, spec_idx, prior_idx, {})
        cached_plain = _build_bucketed_batches(
            all_ebags, zs_starts, zs_ends, xs, xp, zs_fid, zs_kid, zs_true, zs_raw_eng,
            zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
            batch_size=max(cfg.batch_size, 64), pin=pin_mem, **plain_peak_kw, **zs_qbit_kw,
        )
        xs_sw, xp_sw = _extract_split_features(swap_df, schema, zs_starts, zs_ends, spec_idx, prior_idx, {})
        cached_swap = _build_bucketed_batches(
            all_ebags, zs_starts, zs_ends, xs_sw, xp_sw, zs_fid, zs_kid, zs_true, swap_raw_eng,
            zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
            batch_size=max(cfg.batch_size, 64), pin=pin_mem, fp_u8_spec=swap_fp_spec,
            **swap_peak_kw, **zs_qbit_kw,
        )
        xs_sp, xp_sp = _extract_split_features(swap_ppm_df, schema, zs_starts, zs_ends, spec_idx, prior_idx, {})
        cached_swap_ppm = _build_bucketed_batches(
            all_ebags, zs_starts, zs_ends, xs_sp, xp_sp, zs_fid, zs_kid, zs_true, swap_ppm_raw_eng,
            zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
            batch_size=max(cfg.batch_size, 64), pin=pin_mem, fp_u8_spec=swap_ppm_fp_spec,
            **swap_ppm_peak_kw, **zs_qbit_kw,
        )

    oof_acc = np.zeros(n_rows, dtype=np.float64)
    zp_acc = np.zeros(n_rows, dtype=np.float64)
    swap_acc = np.zeros(n_rows, dtype=np.float64)
    swap_ppm_acc = np.zeros(n_rows, dtype=np.float64)
    oof_nl_acc = np.zeros(n_bags, dtype=np.float64)
    zp_nl_acc = np.zeros(n_bags, dtype=np.float64)
    swap_nl_acc = np.zeros(n_bags, dtype=np.float64)
    swap_ppm_nl_acc = np.zeros(n_bags, dtype=np.float64)

    trained_folds = sorted(fold_models)
    for k in trained_folds:
        model_k = fold_models[k].to(device)
        enums_k = fold_enums[k]
        if cached_plain is not None and cached_swap is not None and cached_swap_ppm is not None:
            b_plain, b_swap, b_swap_ppm = cached_plain, cached_swap, cached_swap_ppm
        else:
            xs, xp = _extract_split_features(zs_work, schema, zs_starts, zs_ends, spec_idx, prior_idx, enums_k)
            b_plain = _build_bucketed_batches(
                all_ebags, zs_starts, zs_ends, xs, xp, zs_fid, zs_kid, zs_true, zs_raw_eng,
                zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
                batch_size=max(cfg.batch_size, 64), pin=pin_mem, **plain_peak_kw, **zs_qbit_kw,
            )
            xs_sw, xp_sw = _extract_split_features(swap_df, schema, zs_starts, zs_ends, spec_idx, prior_idx, enums_k)
            b_swap = _build_bucketed_batches(
                all_ebags, zs_starts, zs_ends, xs_sw, xp_sw, zs_fid, zs_kid, zs_true, swap_raw_eng,
                zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
                batch_size=max(cfg.batch_size, 64), pin=pin_mem, fp_u8_spec=swap_fp_spec,
                **swap_peak_kw, **zs_qbit_kw,
            )
            xs_sp, xp_sp = _extract_split_features(swap_ppm_df, schema, zs_starts, zs_ends, spec_idx, prior_idx, enums_k)
            b_swap_ppm = _build_bucketed_batches(
                all_ebags, zs_starts, zs_ends, xs_sp, xp_sp, zs_fid, zs_kid, zs_true, swap_ppm_raw_eng,
                zs_fp_u8, zs_fp_pop, np.zeros(n_bags, dtype=bool), None,
                batch_size=max(cfg.batch_size, 64), pin=pin_mem, fp_u8_spec=swap_ppm_fp_spec,
                **swap_ppm_peak_kw, **zs_qbit_kw,
            )
        o_r, z_r, o_n, z_n = _predict_batches(model_k, b_plain, zs_starts, zs_ends, n_rows, n_bags, device, use_bf16)
        _, sw_r, _, sw_n = _predict_batches(model_k, b_swap, zs_starts, zs_ends, n_rows, n_bags, device, use_bf16)
        _, sp_r, _, sp_n = _predict_batches(model_k, b_swap_ppm, zs_starts, zs_ends, n_rows, n_bags, device, use_bf16)
        oof_acc += o_r
        zp_acc += z_r
        swap_acc += sw_r
        swap_ppm_acc += sp_r
        oof_nl_acc += o_n
        zp_nl_acc += z_n
        swap_nl_acc += sw_n
        swap_ppm_nl_acc += sp_n
        model_k.cpu()

    inv_n = 1.0 / float(len(trained_folds))
    oof_s = oof_acc * inv_n
    zp_s = zp_acc * inv_n
    swap_s = swap_acc * inv_n
    swap_ppm_s = swap_ppm_acc * inv_n
    oof_nl = (oof_nl_acc * inv_n)[zs_bag_idx]
    zp_nl = (zp_nl_acc * inv_n)[zs_bag_idx]
    swap_nl = (swap_nl_acc * inv_n)[zs_bag_idx]
    swap_ppm_nl = (swap_ppm_nl_acc * inv_n)[zs_bag_idx]

    zs_temp = float(np.exp(np.mean(np.log([max(float(fold_temps[k]), 1e-6) for k in trained_folds]))))
    dummy_fold = np.zeros(n_rows, dtype=np.int64)
    t_map = {0: zs_temp}
    oof_bags = _reduce_by_fold(zs_work, dummy_fold, oof_s, oof_nl, t_map, schema)
    zp_bags = _reduce_by_fold(zs_work, dummy_fold, zp_s, zp_nl, t_map, schema)
    swap_bags = _reduce_by_fold(zs_work, dummy_fold, swap_s, swap_nl, t_map, schema)
    swap_ppm_bags = _reduce_by_fold(zs_work, dummy_fold, swap_ppm_s, swap_ppm_nl, t_map, schema)

    base_cols = [schema.bag_col, schema.key_col, schema.truth_col]
    eval_base = zs_work.select(base_cols)
    if schema.bag_col != "bag":
        eval_base = eval_base.rename({schema.bag_col: "bag"})
    m_swap = rankeval.swapguard_metrics(
        eval_base.with_columns(pl.Series("_score", zp_s)),
        eval_base.with_columns(pl.Series("_score", swap_s)),
        key_col=schema.key_col,
        score_col="_score",
        truth_col=schema.truth_col,
        mode="zp_swap",
    )
    m_swap_ppm = rankeval.swapguard_metrics(
        eval_base.with_columns(pl.Series("_score", zp_s)),
        eval_base.with_columns(pl.Series("_score", swap_ppm_s)),
        key_col=schema.key_col,
        score_col="_score",
        truth_col=schema.truth_col,
        mode="zp_swap_ppm",
    )

    oof_bags.write_parquet(zs_out / "oof.parquet")
    zp_bags.write_parquet(zs_out / "zp.parquet")
    union_trained = np.logical_or.reduce([np.asarray(component_trained[k], dtype=bool) for k in trained_folds])
    np.savez_compressed(
        zs_out / "component_trained.npz",
        **{f"fold_{int(f)}": union_trained for f in all_folds},
    )
    swap_payload = {
        **m_swap,
        "zp_swap": m_swap,
        "zp_swap_ppm": m_swap_ppm,
        "reduced": {
            "swap": _bag_summary(swap_bags),
            "swap_ppm": _bag_summary(swap_ppm_bags),
        },
    }
    _write_json(zs_out / "swap.json", swap_payload)
    zs_meta = {
        "model": "FactorizedTabMSetRanker",
        "panel": str(zs_panel),
        "source_out_dir": str(Path(args.out_dir)),
        "folds_ensembled": trained_folds,
        "temperature": zs_temp,
        "oof_summary": _bag_summary(oof_bags),
        "zp_summary": _bag_summary(zp_bags),
        "swap_perm_rr": m_swap["perm_rr"],
        "swap_rho": m_swap["median_rho"],
        "swap_ppm_perm_rr": m_swap_ppm["perm_rr"],
        "swap_ppm_rho": m_swap_ppm["median_rho"],
    }
    _write_json(zs_out / "meta.json", zs_meta)
    return zs_meta


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    schema_json, schema = _load_schema(Path(args.schema))
    panel_path = Path(args.panel)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_compile = not args.no_compile
    want_tanimoto = not args.no_tanimoto

    work, orig_row, starts, ends, ubags, bag_idx, fp_u8, fp_pop = _prepare_panel(
        panel_path, args.fp_dir, schema, want_tanimoto or args.use_query_bits
    )
    use_tanimoto = want_tanimoto and (fp_u8 is not None) and (fp_pop is not None)
    n_rows = work.height
    n_bags = len(ubags)
    peaks = _load_peaks(panel_path, args.fp_dir, n_rows, ubags, args.use_peaks)
    use_peaks = bool(args.use_peaks and peaks is not None)
    qbits = _load_query_bits(panel_path, args.fp_dir, ubags, args.use_query_bits, required=False)
    use_query_bits = bool(args.use_query_bits and qbits is not None and fp_u8 is not None)
    if not use_query_bits:
        qbits = None
    else:
        assert qbits is not None and fp_u8 is not None
        if qbits.query_z_rank.shape[1] != fp_u8.shape[1] * 8:
            raise ValueError(
                f"query_z_rank width {qbits.query_z_rank.shape[1]} != fp_u8 bits {fp_u8.shape[1] * 8}"
            )

    if args.patience < 0:
        raise ValueError(f"patience must be >= 0, got {args.patience}")

    folds_df = folds.load().sort("mol_id")
    mol_ids = folds_df["mol_id"].to_numpy()
    if not np.array_equal(mol_ids, np.arange(len(mol_ids))):
        raise ValueError("folds_df mol_id must be contiguous 0..N-1")
    fold_arr = folds_df["fold"].to_numpy().astype(np.int64)
    buf_arr = folds_df["buffer"].to_numpy().astype(np.uint8)
    all_folds = tuple(sorted(int(f) for f in np.unique(fold_arr).tolist()))

    if "mol_id" in work.columns:
        row_mol = work["mol_id"].to_numpy().astype(np.int64)
        bag_mol = row_mol[starts]
        if n_rows and not np.array_equal(row_mol, bag_mol[bag_idx]):
            raise ValueError("mol_id must be constant within each bag")
    else:
        r = roster.load().select("bag", "mol_id")
        b2m = dict(zip(r["bag"].to_list(), r["mol_id"].to_list(), strict=True))
        bag_mol = np.array([int(b2m[int(b)]) for b in ubags.tolist()], dtype=np.int64)
    bag_fold = fold_arr[bag_mol] if n_bags else np.zeros(0, dtype=np.int64)
    row_fold = bag_fold[bag_idx] if n_rows else np.zeros(0, dtype=np.int64)

    panel_folds = tuple(sorted(int(f) for f in np.unique(bag_fold).tolist()))
    req_folds = _csv_ints(args.folds)
    target_folds = panel_folds if req_folds is None else req_folds
    if not target_folds or not set(target_folds) <= set(all_folds):
        raise ValueError(f"requested folds {target_folds} must be a non-empty subset of {all_folds}")

    bag_sizes = ends - starts
    non_empty = bag_sizes > 0
    train_union_bags = np.zeros(n_bags, dtype=bool)
    for k in target_folds:
        train_union_bags |= non_empty & folds.fit_mask(fold_arr, buf_arr, (k,))[bag_mol]
    train_row_mask = train_union_bags[bag_idx] if n_rows else None
    binary_prior_cols = (
        sorted(_detect_binary_prior_cols(work, schema, row_mask=train_row_mask))
        if args.prune_binary_prior_derived
        else []
    )

    _, feature_names, group_map = lgb_baseline.build_features(work.head(0), schema)
    spec_cols, prior_cols = _select_feature_cols(
        feature_names,
        group_map,
        prune_binary_prior_derived=args.prune_binary_prior_derived,
        binary_prior_cols=binary_prior_cols,
    )
    if not spec_cols or not prior_cols:
        raise ValueError("both spectral and prior feature blocks must be non-empty")
    c3_prior_col_idx = prior_cols.index("is_c3") if "is_c3" in prior_cols else -1
    cfg = SetRankConfig(
        d_model=args.d_model,
        d_prior=args.d_prior,
        k_ens=args.k_ens,
        top_k=args.top_k,
        prior_col_dropout=args.prior_col_dropout,
        prior_loss_weight=args.prior_loss_weight,
        mono_penalty=args.mono_penalty,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        use_tanimoto=use_tanimoto,
        use_substructure_consensus=args.use_substructure_consensus,
        use_prior_set_context=args.use_prior_set_context,
        use_bayesian_fusion=args.use_bayesian_fusion,
        n_fusion_basis=args.n_fusion_basis,
        d_fusion_spec=args.d_fusion_spec,
        fusion_dropout=args.fusion_dropout,
        c3_prior_col_idx=c3_prior_col_idx,
        spec_asinh_clip=args.spec_asinh_clip,
        residual_prior=args.residual_prior,
        use_peaks=use_peaks,
        n_peak_channels=peaks.n_peak_channels if peaks is not None else 4,
        n_ref_peak_channels=peaks.n_ref_peak_channels if peaks is not None else 0,
        n_bag_peak_feats=peaks.n_bag_peak_feats if peaks is not None else 12,
        d_peak=args.d_peak,
        n_peak_heads=args.n_peak_heads,
        use_query_bits=use_query_bits,
        d_qbit=args.d_qbit,
        spec_att_lo=args.spec_att_lo,
        spec_att_hi=args.spec_att_hi,
        spec_noise_std=args.spec_noise_std,
        loss_mode=args.loss_mode,
        mrr_loss_weight=args.mrr_loss_weight,
        ce_present_weight=args.ce_present_weight,
        ce_absent_weight=args.ce_absent_weight,
        mrr_tau=args.mrr_tau,
    )
    spec_idx = [feature_names.index(c) for c in spec_cols]
    prior_idx = [feature_names.index(c) for c in prior_cols]

    monotone_prior_idx, monotone_all_idx = _select_monotone_indices(
        prior_cols, schema_json.get("monotone_prior_cols", ())
    )
    core_engine_cols = tuple(c for c in schema_json.get("core_engine_cols", ()) if c in work.columns)
    n_engines = len(core_engine_cols)

    eng_group_names, eng_spec_mask_np, eng_raw_mask_np = _build_engine_groups(
        spec_cols, schema.spectral_cols, core_engine_cols
    )
    eng_group_spec = torch.from_numpy(eng_spec_mask_np.astype(np.float32)).to(device)
    eng_group_raw = torch.from_numpy(eng_raw_mask_np.astype(np.float32)).to(device)
    fwd_group_idx = eng_group_names.index("fwd") if "fwd" in eng_group_names else -1
    c1_group_idx = eng_group_names.index("c1") if "c1" in eng_group_names else -1
    ret_group_idx = eng_group_names.index("ret") if "ret" in eng_group_names else -1

    derived_spec = _build_derived_spec(spec_cols, prior_cols, schema)
    dspec = _DeviceDerivedSpec(derived_spec, device)

    is_true = lgb_baseline._propagated_truth(work, schema)
    has_pos = np.logical_or.reduceat(is_true, starts) if n_rows else np.zeros(0, dtype=bool)
    keys = work[schema.key_col].to_list()
    formula_id, key_id = _compute_bag_ids(work, schema)
    raw_eng = _extract_raw_engines(work, core_engine_cols)

    present_np = [c for c in schema.np_flag_cols if c in work.columns]
    if present_np and n_rows:
        row_np = (
            work.select(
                pl.any_horizontal([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) > 0.0 for c in present_np])
            )
            .to_series()
            .to_numpy()
        )
        np_truth_bag = np.logical_or.reduceat(is_true & row_np, starts)
    else:
        np_truth_bag = np.zeros(n_bags, dtype=bool)

    other_np_cols = [c for c in present_np if c not in prior_cols]
    if other_np_cols and n_rows:
        other_np_row: np.ndarray | None = (
            work.select(
                pl.any_horizontal([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) > 0.0 for c in other_np_cols])
            )
            .to_series()
            .to_numpy()
        )
    else:
        other_np_row = None

    text_cats = [c for c in schema.categorical_cols if work.schema[c] in (pl.String, pl.Categorical)]
    enum_cats = {
        c: list(work.schema[c].categories)
        for c in schema.categorical_cols
        if isinstance(work.schema[c], pl.Enum)
    }

    cached_x_spec: np.ndarray | None = None
    cached_x_prior: np.ndarray | None = None
    if not text_cats:
        cached_x_spec, cached_x_prior = _extract_split_features(work, schema, starts, ends, spec_idx, prior_idx, {})

    def _fit_enums(bag_mask: np.ndarray) -> tuple[dict[str, pl.Enum], dict[str, list[str]]]:
        if not text_cats:
            return {}, {c: list(cats) for c, cats in enum_cats.items()}
        sub_df = work.select(text_cats).filter(pl.Series(bag_mask[bag_idx]))
        enums: dict[str, pl.Enum] = {}
        cats_map: dict[str, list[str]] = {c: list(cats) for c, cats in enum_cats.items()}
        for c in text_cats:
            cats = sorted(sub_df[c].cast(pl.String).drop_nulls().unique().to_list())
            enums[c] = pl.Enum(cats)
            cats_map[c] = cats
        return enums, cats_map

    def _get_features(enums: Mapping[str, pl.Enum]) -> tuple[np.ndarray, np.ndarray]:
        if cached_x_spec is not None and cached_x_prior is not None:
            return cached_x_spec, cached_x_prior
        return _extract_split_features(work, schema, starts, ends, spec_idx, prior_idx, enums)

    oof_scores = np.full(n_rows, np.nan, dtype=np.float64)
    zp_scores = np.full(n_rows, np.nan, dtype=np.float64)
    swap_scores = np.full(n_rows, np.nan, dtype=np.float64)
    swap_ppm_scores = np.full(n_rows, np.nan, dtype=np.float64)
    oof_null_row = np.full(n_rows, np.nan, dtype=np.float64)
    zp_null_row = np.full(n_rows, np.nan, dtype=np.float64)
    swap_null_row = np.full(n_rows, np.nan, dtype=np.float64)
    swap_ppm_null_row = np.full(n_rows, np.nan, dtype=np.float64)

    fold_epochs: dict[int, int] = {}
    fold_temps: dict[int, float] = {}
    fold_fusion_cal: dict[int, dict[str, float]] = {}
    fold_cat_categories: dict[int, dict[str, list[str]]] = {}
    inner_history: dict[int, dict[int, float]] = {}
    component_trained: dict[int, np.ndarray] = {}
    fold_models_cpu: dict[int, FactorizedTabMSetRanker] = {}
    fold_enums_map: dict[int, dict[str, pl.Enum]] = {}

    pin_mem = device.type == "cuda"
    init_from_dir = None if args.init_from_dir is None else Path(args.init_from_dir)
    panel_f_max = _bucket_fmax(int(formula_id.max()) + 1 if n_rows else 1)
    train_min_pad = int(cfg.top_k) if use_compile else 0
    peak_kw = (
        {}
        if peaks is None
        else {
            "peak_cand": peaks.peak_cand,
            "peak_cand_valid": peaks.peak_cand_valid,
            "peak_bag_feat": peaks.peak_bag_feat,
            "bag_peak_idx": peaks.bag_peak_idx,
            "peak_row_idx": orig_row,
            "ref_peak_cand": peaks.ref_peak_cand,
        }
    )
    qbit_kw = (
        {}
        if qbits is None
        else {
            "query_z_rank": qbits.query_z_rank,
            "query_z_rank_valid": qbits.query_z_rank_valid,
            "bag_qbit_idx": qbits.bag_qbit_idx,
        }
    )
    compiled_slot: list[tuple[FactorizedTabMSetRanker, nn.Module]] = []

    try:
        for k in target_folds:
            fk_t0 = time.time()
            fold_init_ckpt = None if init_from_dir is None else init_from_dir / f"fold{k}.pt"
            j = all_folds[(all_folds.index(k) + 1) % len(all_folds)]
            outer_fit_mol = folds.fit_mask(fold_arr, buf_arr, (k,))
            inner_train_mol = folds.fit_mask(fold_arr, buf_arr, (k, j))
            inner_val_mol = folds.label_mask(fold_arr, buf_arr, k, j)

            inner_train_mask = non_empty & inner_train_mol[bag_mol]
            inner_val_bags = np.flatnonzero(non_empty & inner_val_mol[bag_mol])
            n_val_listed = int(has_pos[inner_val_bags].sum()) if len(inner_val_bags) else 0
            reuse_inner = False
            inner_ema: FactorizedTabMSetRanker | None = None
            inner_enums_saved: dict[str, pl.Enum] = {}
            inner_cats_saved: dict[str, list[str]] = {}
            inner_spec_prep_saved: FeaturePreprocessor | None = None
            inner_prior_prep_saved: FeaturePreprocessor | None = None
            cal_fusion_state: dict[str, torch.Tensor] | None = None

            if n_val_listed >= 10 and inner_train_mask.any():
                inner_enums, inner_cats = _fit_enums(inner_train_mask)
                in_xs, in_xp = _get_features(inner_enums)
                in_train_bags = np.flatnonzero(inner_train_mask)
                in_train_idx = np.flatnonzero(inner_train_mask[bag_idx])
                if len(in_train_idx) > 400_000:
                    in_train_idx = in_train_idx[:: max(1, len(in_train_idx) // 400_000)]
                in_spec_prep = FeaturePreprocessor(n_bins=cfg.n_bins).fit(in_xs[in_train_idx])
                in_prior_prep = FeaturePreprocessor(n_bins=cfg.n_bins).fit(in_xp[in_train_idx])

                in_train_batches = _build_bucketed_batches(
                    in_train_bags, starts, ends, in_xs, in_xp, formula_id, key_id, is_true, raw_eng,
                    fp_u8, fp_pop, np_truth_bag, other_np_row, batch_size=cfg.batch_size, pin=pin_mem,
                    fixed_f_max=panel_f_max, min_pad_n=train_min_pad, cache_batches=True, **peak_kw, **qbit_kw,
                )
                in_val_batches = _build_bucketed_batches(
                    inner_val_bags, starts, ends, in_xs, in_xp, formula_id, key_id, is_true, raw_eng,
                    fp_u8, fp_pop, np_truth_bag, other_np_row, batch_size=max(cfg.batch_size, 64), pin=pin_mem,
                    fixed_f_max=panel_f_max, min_pad_n=train_min_pad, cache_batches=True, **peak_kw, **qbit_kw,
                )
                in_ema, hist, best_ep, best_val_pair = _train_model(
                    len(spec_cols),
                    len(prior_cols),
                    n_engines,
                    monotone_prior_idx,
                    monotone_all_idx,
                    cfg,
                    in_spec_prep,
                    in_prior_prep,
                    in_train_batches,
                    dspec,
                    eng_group_spec,
                    eng_group_raw,
                    device,
                    use_bf16,
                    use_compile,
                    epochs=cfg.epochs,
                    seed=cfg.seed + 1000 * k + 1,
                    val_batches=in_val_batches,
                    val_bag_indices=inner_val_bags,
                    starts=starts,
                    ends=ends,
                    n_rows=n_rows,
                    n_bags=n_bags,
                    is_true=is_true,
                    keys=keys,
                    compiled_slot=compiled_slot,
                    patience=args.patience,
                    fwd_group_idx=fwd_group_idx,
                    c1_group_idx=c1_group_idx,
                    ret_group_idx=ret_group_idx,
                    init_ckpt_path=fold_init_ckpt,
                    spec_cols=spec_cols,
                    prior_cols=prior_cols,
                    core_engine_cols=core_engine_cols,
                )
                if (
                    cfg.use_bayesian_fusion
                    and cfg.residual_prior
                    and args.calibrate_fusion
                    and in_ema.fusion_head is not None
                ):
                    cal_rr_before, cal_rr_after, cal_fusion_state = _calibrate_fusion_head(
                        in_ema,
                        in_val_batches,
                        cfg,
                        device,
                        use_bf16,
                    )
                    gate_last = in_ema.fusion_head.gate_mlp[-1]
                    assert isinstance(gate_last, nn.Linear)
                    gate_bias = float(gate_last.bias[0].detach().cpu().item())
                    fold_fusion_cal[k] = {
                        "rr_before": float(cal_rr_before),
                        "rr_after": float(cal_rr_after),
                        "gate_bias": gate_bias,
                    }
                    print(
                        f"fold={k} fusion_cal rr={cal_rr_before:.4f}->{cal_rr_after:.4f} gate_bias={gate_bias:+.3f}",
                        flush=True,
                    )
                    v_oof_c, _, v_nl_c, _ = _predict_batches(
                        in_ema, in_val_batches, starts, ends, n_rows, n_bags, device, use_bf16
                    )
                    best_val_pair = (v_oof_c, v_nl_c)
                inner_history[k] = hist
                fold_epochs[k] = best_ep
                if best_val_pair is not None:
                    v_oof, v_nl = best_val_pair
                    fold_temps[k] = _calibrate_bag_temperature(v_oof, v_nl, is_true, keys, starts, ends, inner_val_bags)
                else:
                    fold_temps[k] = 1.0
                if not args.refit:
                    reuse_inner = True
                    inner_ema = in_ema
                    inner_enums_saved = inner_enums
                    inner_cats_saved = inner_cats
                    inner_spec_prep_saved = in_spec_prep
                    inner_prior_prep_saved = in_prior_prep
                else:
                    del in_ema
                del in_train_batches, in_val_batches, best_val_pair
                if text_cats and not reuse_inner:
                    del in_xs, in_xp
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                inner_history[k] = {}
                fold_epochs[k] = cfg.epochs
                fold_temps[k] = 1.0

            if reuse_inner:
                assert inner_ema is not None and inner_spec_prep_saved is not None and inner_prior_prep_saved is not None
                outer_enums = inner_enums_saved
                outer_cats = inner_cats_saved
                fold_cat_categories[k] = outer_cats
                fold_enums_map[k] = outer_enums
                out_xs, out_xp = _get_features(outer_enums)
                out_spec_prep = inner_spec_prep_saved
                out_prior_prep = inner_prior_prep_saved
                ema_model = inner_ema
                fit_mol_used = inner_train_mol
            else:
                outer_train_mask = non_empty & outer_fit_mol[bag_mol]
                if not outer_train_mask.any():
                    raise ValueError(f"fold {k}: no active outer training bags")
                outer_enums, outer_cats = _fit_enums(outer_train_mask)
                fold_cat_categories[k] = outer_cats
                fold_enums_map[k] = outer_enums
                out_xs, out_xp = _get_features(outer_enums)
                out_train_bags = np.flatnonzero(outer_train_mask)
                out_train_idx = np.flatnonzero(outer_train_mask[bag_idx])
                if len(out_train_idx) > 400_000:
                    out_train_idx = out_train_idx[:: max(1, len(out_train_idx) // 400_000)]
                out_spec_prep = FeaturePreprocessor(n_bins=cfg.n_bins).fit(out_xs[out_train_idx])
                out_prior_prep = FeaturePreprocessor(n_bins=cfg.n_bins).fit(out_xp[out_train_idx])

                out_train_batches = _build_bucketed_batches(
                    out_train_bags, starts, ends, out_xs, out_xp, formula_id, key_id, is_true, raw_eng,
                    fp_u8, fp_pop, np_truth_bag, other_np_row, batch_size=cfg.batch_size, pin=pin_mem,
                    fixed_f_max=panel_f_max, min_pad_n=train_min_pad, cache_batches=True, **peak_kw, **qbit_kw,
                )
                ema_model, _, _, _ = _train_model(
                    len(spec_cols),
                    len(prior_cols),
                    n_engines,
                    monotone_prior_idx,
                    monotone_all_idx,
                    cfg,
                    out_spec_prep,
                    out_prior_prep,
                    out_train_batches,
                    dspec,
                    eng_group_spec,
                    eng_group_raw,
                    device,
                    use_bf16,
                    use_compile,
                    epochs=fold_epochs[k],
                    seed=cfg.seed + 1000 * k + 2,
                    compiled_slot=compiled_slot,
                    fwd_group_idx=fwd_group_idx,
                    c1_group_idx=c1_group_idx,
                    ret_group_idx=ret_group_idx,
                    init_ckpt_path=fold_init_ckpt,
                    spec_cols=spec_cols,
                    prior_cols=prior_cols,
                    core_engine_cols=core_engine_cols,
                    frozen_fusion_state=cal_fusion_state,
                )
                del out_train_batches
                fit_mol_used = outer_fit_mol
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            ckpt = {
                "fold": int(k),
                "best_epoch": int(fold_epochs[k]),
                "temperature": float(fold_temps[k]),
                "cfg": asdict(cfg),
                "spec_cols": spec_cols,
                "prior_cols": prior_cols,
                "core_engine_cols": list(core_engine_cols),
                "monotone_prior_idx": list(monotone_prior_idx),
                "monotone_all_idx": list(monotone_all_idx),
                "spec_preprocessor": out_spec_prep.state_dict(),
                "prior_preprocessor": out_prior_prep.state_dict(),
                "cat_categories": outer_cats,
                "model_state_dict": {name: t.detach().cpu() for name, t in ema_model.state_dict().items()},
            }
            torch.save(ckpt, out_dir / f"fold{k}.pt")
            fold_mask = _panel_trained_mask(fit_mol_used, bag_mol, non_empty, len(mol_ids))
            if init_from_dir is not None:
                init_tr_path = init_from_dir / "component_trained.npz"
                if init_tr_path.is_file():
                    with np.load(init_tr_path) as init_tr:
                        if f"fold_{k}" in init_tr:
                            src_mask = np.asarray(init_tr[f"fold_{k}"], dtype=bool)
                            if src_mask.shape == fold_mask.shape:
                                fold_mask = fold_mask | src_mask
            component_trained[k] = fold_mask

            eval_bags = np.flatnonzero(non_empty & (bag_fold == k))
            if len(eval_bags) > 0:
                eval_batches = _build_bucketed_batches(
                    eval_bags, starts, ends, out_xs, out_xp, formula_id, key_id, is_true, raw_eng,
                    fp_u8, fp_pop, np_truth_bag, other_np_row, batch_size=max(cfg.batch_size, 64), pin=pin_mem,
                    **peak_kw, **qbit_kw,
                )
                f_oof, f_zp, f_oof_nl, f_zp_nl = _predict_batches(
                    ema_model, eval_batches, starts, ends, n_rows, n_bags, device, use_bf16
                )
                eval_df, eval_rows, eval_starts, eval_ends = lgb_baseline._gather_bag_slice(work, starts, ends, eval_bags)
                eval_sizes = eval_ends - eval_starts
                eval_bag_of_row = np.repeat(np.arange(len(eval_bags), dtype=np.int64), eval_sizes)

                oof_scores[eval_rows] = f_oof[eval_rows]
                zp_scores[eval_rows] = f_zp[eval_rows]
                oof_null_row[eval_rows] = f_oof_nl[eval_bags][eval_bag_of_row]
                zp_null_row[eval_rows] = f_zp_nl[eval_bags][eval_bag_of_row]

                eval_fp_u8 = None if fp_u8 is None else np.ascontiguousarray(fp_u8[eval_rows])
                eval_fp_pop = None if fp_pop is None else np.ascontiguousarray(fp_pop[eval_rows])
                eval_fid = formula_id[eval_rows]
                eval_kid = key_id[eval_rows]
                eval_true = is_true[eval_rows]
                eval_peak_kw = (
                    {}
                    if peaks is None
                    else {
                        "eval_peak_cand": peaks.peak_cand,
                        "eval_peak_cand_valid": peaks.peak_cand_valid,
                        "eval_peak_bag_feat": peaks.peak_bag_feat,
                        "eval_bag_peak_idx": peaks.bag_peak_idx[eval_bags],
                        "eval_peak_orig_row": orig_row[eval_rows],
                        "eval_ref_peak_cand": peaks.ref_peak_cand,
                    }
                )
                eval_qbit_kw = (
                    {}
                    if qbits is None
                    else {
                        "eval_query_z_rank": qbits.query_z_rank,
                        "eval_query_z_rank_valid": qbits.query_z_rank_valid,
                        "eval_bag_qbit_idx": qbits.bag_qbit_idx[eval_bags],
                    }
                )

                sw_r, sw_nl = _score_swap_variant(
                    ema_model, eval_df, schema, spec_idx, prior_idx, core_engine_cols, outer_enums,
                    eval_starts, eval_ends, eval_fid, eval_kid, eval_true, eval_fp_u8, eval_fp_pop,
                    cfg.batch_size, device, use_bf16, seed=cfg.seed + k, include_ppm=False,
                    **eval_peak_kw, **eval_qbit_kw,
                )
                sp_r, sp_nl = _score_swap_variant(
                    ema_model, eval_df, schema, spec_idx, prior_idx, core_engine_cols, outer_enums,
                    eval_starts, eval_ends, eval_fid, eval_kid, eval_true, eval_fp_u8, eval_fp_pop,
                    cfg.batch_size, device, use_bf16, seed=cfg.seed + k, include_ppm=True,
                    **eval_peak_kw, **eval_qbit_kw,
                )
                swap_scores[eval_rows] = sw_r
                swap_ppm_scores[eval_rows] = sp_r
                swap_null_row[eval_rows] = sw_nl[eval_bag_of_row]
                swap_ppm_null_row[eval_rows] = sp_nl[eval_bag_of_row]

                fold_rr = _eval_subset_rr(oof_scores, is_true, keys, starts, ends, eval_bags)
                fold_zp = _eval_subset_rr(zp_scores, is_true, keys, starts, ends, eval_bags)
                print(
                    f"fold={k} best_epoch={fold_epochs[k]} temp={fold_temps[k]:.3f} "
                    f"oof_rr={fold_rr:.4f} zp_rr={fold_zp:.4f} wall={time.time() - fk_t0:.1f}s",
                    flush=True,
                )
                del eval_batches, eval_df, eval_fp_u8, eval_fp_pop

            if args.zeroshot_panel is not None:
                fold_models_cpu[k] = ema_model.cpu()
            del ema_model
            if text_cats:
                del out_xs, out_xp
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        compiled_slot.clear()
        if use_compile:
            torch.compiler.reset()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_bags = _reduce_by_fold(work, row_fold, oof_scores, oof_null_row, fold_temps, schema)
    zp_bags = _reduce_by_fold(work, row_fold, zp_scores, zp_null_row, fold_temps, schema)
    swap_bags = _reduce_by_fold(work, row_fold, swap_scores, swap_null_row, fold_temps, schema)
    swap_ppm_bags = _reduce_by_fold(work, row_fold, swap_ppm_scores, swap_ppm_null_row, fold_temps, schema)

    base_cols = [schema.bag_col, schema.key_col, schema.truth_col]
    eval_mask = np.isin(row_fold, sorted(fold_temps))
    eval_base = work.filter(pl.Series(eval_mask)).select(base_cols)
    if schema.bag_col != "bag":
        eval_base = eval_base.rename({schema.bag_col: "bag"})
    m_swap = rankeval.swapguard_metrics(
        eval_base.with_columns(pl.Series("_score", zp_scores[eval_mask])),
        eval_base.with_columns(pl.Series("_score", swap_scores[eval_mask])),
        key_col=schema.key_col,
        score_col="_score",
        truth_col=schema.truth_col,
        mode="zp_swap",
    )
    m_swap_ppm = rankeval.swapguard_metrics(
        eval_base.with_columns(pl.Series("_score", zp_scores[eval_mask])),
        eval_base.with_columns(pl.Series("_score", swap_ppm_scores[eval_mask])),
        key_col=schema.key_col,
        score_col="_score",
        truth_col=schema.truth_col,
        mode="zp_swap_ppm",
    )

    oof_bags.write_parquet(out_dir / "oof.parquet")
    zp_bags.write_parquet(out_dir / "zp.parquet")
    np.savez_compressed(
        out_dir / "component_trained.npz",
        **{f"fold_{k}": np.asarray(v, dtype=bool) for k, v in sorted(component_trained.items())},
    )
    swap_payload = {
        **m_swap,
        "zp_swap": m_swap,
        "zp_swap_ppm": m_swap_ppm,
        "reduced": {
            "swap": _bag_summary(swap_bags),
            "swap_ppm": _bag_summary(swap_ppm_bags),
        },
    }
    _write_json(out_dir / "swap.json", swap_payload)

    oof_sum = _bag_summary(oof_bags)
    zp_sum = _bag_summary(zp_bags)
    meta_payload: dict[str, object] = {
        "model": "FactorizedTabMSetRanker",
        "panel": str(panel_path),
        "schema_path": str(Path(args.schema)),
        "fp_dir": None if args.fp_dir is None else str(Path(args.fp_dir)),
        "init_from_dir": None if init_from_dir is None else str(init_from_dir),
        "use_tanimoto": use_tanimoto,
        "use_peaks": use_peaks,
        "use_query_bits": use_query_bits,
        "calibrate_fusion": bool(args.calibrate_fusion),
        "prune_binary_prior_derived": bool(args.prune_binary_prior_derived),
        "binary_prior_cols": binary_prior_cols,
        "patience": int(args.patience),
        "eval_folds": list(sorted(fold_epochs)),
        "config": asdict(cfg),
        "schema": asdict(schema),
        "feature_names": feature_names,
        "group_map": group_map,
        "spec_cols": spec_cols,
        "prior_cols": prior_cols,
        "core_engine_cols": list(core_engine_cols),
        "monotone_prior_idx": list(monotone_prior_idx),
        "monotone_all_idx": list(monotone_all_idx),
        "engine_groups": eng_group_names,
        "fold_epochs": {str(k): int(v) for k, v in sorted(fold_epochs.items())},
        "fold_temps": {str(k): float(v) for k, v in sorted(fold_temps.items())},
        "fold_fusion_cal": {str(k): v for k, v in sorted(fold_fusion_cal.items())},
        "fold_cat_categories": {
            str(k): {col: list(cats) for col, cats in sorted(cmap.items())}
            for k, cmap in sorted(fold_cat_categories.items())
        },
        "inner_history": {
            str(k): {str(ep): float(val) for ep, val in sorted(hist.items())}
            for k, hist in sorted(inner_history.items())
        },
        "oof_summary": oof_sum,
        "zp_summary": zp_sum,
        "wall_s": round(time.time() - t0, 2),
    }

    if args.zeroshot_panel is not None:
        del (
            _fit_enums,
            _get_features,
            work,
            cached_x_spec,
            cached_x_prior,
            fp_u8,
            fp_pop,
            peaks,
            peak_kw,
            qbits,
            qbit_kw,
            raw_eng,
            eval_base,
            oof_bags,
            zp_bags,
            swap_bags,
            swap_ppm_bags,
        )
        gc.collect()
        zs_meta = _evaluate_zeroshot(
            args,
            schema,
            spec_idx,
            prior_idx,
            core_engine_cols,
            fold_models_cpu,
            fold_enums_map,
            fold_temps,
            component_trained,
            all_folds,
            cfg,
            device,
            use_bf16,
        )
        meta_payload["zeroshot"] = zs_meta

    _write_json(out_dir / "meta.json", meta_payload)
    summary = pl.DataFrame(
        [
            {
                "bags": oof_sum["bags"],
                "oof_rr": oof_sum.get("rr"),
                "zp_rr": zp_sum.get("rr"),
                "swap_perm_rr": m_swap["perm_rr"],
                "swap_rho": m_swap["median_rho"],
                "swap_ppm_perm_rr": m_swap_ppm["perm_rr"],
                "swap_ppm_rho": m_swap_ppm["median_rho"],
                "epochs": ",".join(f"{k}:{v}" for k, v in sorted(fold_epochs.items())),
                "wall_s": meta_payload["wall_s"],
            }
        ]
    )
    with pl.Config(tbl_rows=10, tbl_cols=20, fmt_str_lengths=48, tbl_width_chars=240):
        print(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="train_setrank")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--schema", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fp-dir", type=Path, default=None)
    ap.add_argument("--no-tanimoto", action="store_true")
    ap.add_argument("--spec-asinh-clip", type=float, default=8.0)
    ap.add_argument("--use-substructure-consensus", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-prior-set-context", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-bayesian-fusion", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-fusion-basis", type=int, default=8)
    ap.add_argument("--d-fusion-spec", type=int, default=16)
    ap.add_argument("--fusion-dropout", type=float, default=0.20)
    ap.add_argument("--use-peaks", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--d-peak", type=int, default=48)
    ap.add_argument("--n-peak-heads", type=int, default=4)
    ap.add_argument("--use-query-bits", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--d-qbit", type=int, default=48)
    ap.add_argument("--prune-binary-prior-derived", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--loss-mode", choices=("hybrid_mrr", "ce"), default="hybrid_mrr")
    ap.add_argument("--mrr-loss-weight", type=float, default=1.0)
    ap.add_argument("--ce-present-weight", type=float, default=0.50)
    ap.add_argument("--ce-absent-weight", type=float, default=1.0)
    ap.add_argument("--mrr-tau", type=float, default=1.0)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--d-prior", type=int, default=64)
    ap.add_argument("--k-ens", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--prior-col-dropout", type=float, default=0.08)
    ap.add_argument("--prior-loss-weight", type=float, default=0.15)
    ap.add_argument("--mono-penalty", type=float, default=0.08)
    ap.add_argument("--spec-att-lo", type=float, default=0.55)
    ap.add_argument("--spec-att-hi", type=float, default=0.85)
    ap.add_argument("--spec-noise-std", type=float, default=0.30)
    ap.add_argument("--calibrate-fusion", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--residual-prior", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--refit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--init-from-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--zeroshot-panel", type=Path, default=None)
    ap.add_argument("--zeroshot-fp-dir", type=Path, default=None)
    ap.add_argument("--zeroshot-out-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
