from __future__ import annotations

import contextlib
import gc
import importlib
import inspect
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi.core import device as casmi_device
from casmi.core.cache import random_access
from casmi.core.chem import (
    ELECTRON,
    PROTON,
    formula_mass,
    formula_vector,
    metric_key,
    metric_keys_chunk,
    mol_formula_and_mass,
    normalize_adduct_alias,
    parse_adduct,
    parse_formula,
)
from casmi.core.data.domains import instrument_domain
from casmi.core.isotopes import DEFAULT_TOL_DA, _extract_scan
from casmi.core.metric import MAX_RANK
from casmi.core.runtime import deadline_exceeded, rss_stats_mb, shard_workers
from casmi.core.spectra import AdductVocab
from casmi.pipeline.crossfit import ROOT, c1_gate, c3_gate, catalogue, entropy, pack, scorer
from casmi.pipeline.crossfit.pipeline_cfg import BAG_MAX_SCANS, SHIFT_POLICIES, PipelineConfig
from casmi.pipeline.crossfit.serve import (
    FALLBACK_SMILES,
    _domain_of,
    _find_unique,
    _load_smiles_lookup,
    _resolve_catalogue,
    _resolve_ident_path,
)

_gc_collect = gc.collect
_CE_NUM_RE = re.compile(r"(?:(?<![0-9A-Za-z.])[-+])?\d+(?:\.\d+)?")
_LOW_VRAM_BYTES = 20 * (1024**3)
_LOW_VRAM_ISO_PAIR_BUDGET = 250_000
_C3_OOF_CAT_TOPK = 64
_MASSBANK_EXTLIB_COLS = frozenset(
    {
        "inchikey",
        "smiles",
        "precursor_mz",
        "exact_mass",
        "adduct",
        "ion_mode",
        "ms_type",
        "instrument_type",
        "collision_energy",
        "num_peaks",
        "mzs",
        "intensities",
    }
)


def _find_optional_unique(roots: list[Path], predicate, label: str) -> Path | None:
    found: dict[Path, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames.clear()
                continue
            seen_dirs.add(key)
            dirnames.sort()
            base = Path(dirpath)
            for name in sorted(filenames):
                p = base / name
                if predicate(p):
                    found.setdefault(p.resolve(), p)
    unique = list(found.values())
    if not unique:
        return None
    if len(unique) > 1:
        raise FileNotFoundError(f"expected at most 1 {label} under {roots}, found {len(unique)}: {unique[:5]}")
    return unique[0]


def _find_in_roots_ordered(roots: list[Path], predicate, label: str) -> Path | None:
    for root in roots:
        hit = _find_optional_unique([root], predicate, label)
        if hit is not None:
            return hit
    return None


def _is_massbank_extlib_parquet(p: Path) -> bool:
    if not p.is_file() or p.name not in ("ext_massbank.parquet", "spectra.parquet"):
        return False
    try:
        cols = set(pq.read_schema(p).names)
    except Exception:
        return False
    return _MASSBANK_EXTLIB_COLS.issubset(cols)


_METRIC_KEY_CACHE: dict[str, str] = {}
_METRIC_KEY_CACHE_MAX = 524_288
_metric_keys_chunk = metric_keys_chunk


def _cached_metric_key(smi: str) -> str:
    if not smi:
        return ""
    got = _METRIC_KEY_CACHE.get(smi)
    if got is not None:
        return got
    mk = metric_key(smi)
    val = mk.decode("utf-8") if isinstance(mk, bytes) else (mk or smi)
    if len(_METRIC_KEY_CACHE) >= _METRIC_KEY_CACHE_MAX:
        _METRIC_KEY_CACHE.clear()
    _METRIC_KEY_CACHE[smi] = val
    return val


def _batch_metric_keys(smis: list[str], *, workers: int | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    miss: dict[str, None] = {}
    for smi in smis:
        if not smi or smi in out:
            continue
        got = _METRIC_KEY_CACHE.get(smi)
        if got is not None:
            out[smi] = got
        else:
            miss[smi] = None
    if miss:
        unique_misses = list(miss.keys())
        n_miss = len(unique_misses)
        eff_w = shard_workers(min(4, os.cpu_count() or 1)) if workers is None else max(1, int(workers))
        if eff_w > 1 and n_miss >= 64:
            chunk = max(32, min(512, (n_miss + eff_w * 4 - 1) // (eff_w * 4)))
            chunks = [unique_misses[i : i + chunk] for i in range(0, n_miss, chunk)]
            with ProcessPoolExecutor(
                max_workers=min(eff_w, len(chunks)), mp_context=mp.get_context("forkserver")
            ) as ex:
                parts = list(ex.map(_metric_keys_chunk, chunks))
            resolved_keys = [k for part in parts for k in part]
        else:
            resolved_keys = _metric_keys_chunk(unique_misses)
        resolved_map = dict(zip(unique_misses, resolved_keys, strict=True))
        if len(_METRIC_KEY_CACHE) + len(resolved_map) > _METRIC_KEY_CACHE_MAX:
            _METRIC_KEY_CACHE.clear()
        _METRIC_KEY_CACHE.update(resolved_map)
        out.update(resolved_map)
    return out


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_peak_pair(mzs, intens) -> tuple[np.ndarray, np.ndarray]:
    if mzs is None or intens is None:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m_arr = np.asarray(mzs, dtype=np.float64).reshape(-1)
    i_arr = np.asarray(intens, dtype=np.float64).reshape(-1)
    k = min(len(m_arr), len(i_arr))
    if k == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return m_arr[:k], i_arr[:k]


def resolve_amp_dtype(device: torch.device | str = "cuda") -> torch.dtype:
    return casmi_device.amp_dtype(device)


def _force_stage_gpu() -> bool:
    return os.environ.get("CASMI_FORCE_STAGE_GPU", "").strip().lower() in ("1", "true", "yes")


def _is_low_vram_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if _force_stage_gpu():
        return True
    if not torch.cuda.is_available():
        return False
    return int(torch.cuda.get_device_properties(device).total_memory) < _LOW_VRAM_BYTES


def _should_stage_gpu(cfg: PipelineConfig, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if cfg.stage_gpu_models == "true":
        return True
    if cfg.stage_gpu_models == "false":
        return False
    return _is_low_vram_cuda(device)


def _effective_iso_pair_budget(cfg: PipelineConfig, device: torch.device) -> int:
    if _is_low_vram_cuda(device):
        return min(int(cfg.iso_pair_budget), _LOW_VRAM_ISO_PAIR_BUDGET)
    return int(cfg.iso_pair_budget)


def _clear_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cuda_peak_mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
    resv = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 1)
    return alloc, resv


@contextlib.contextmanager
def _staged_on_device(models: list[object | None], device: torch.device, stage_gpu: bool):
    if not stage_gpu or device.type != "cuda":
        yield
        return
    moved: list[object] = []
    for m in models:
        if m is None:
            continue
        to_fn = getattr(m, "to", None)
        if callable(to_fn):
            to_fn(device)
            moved.append(m)
    try:
        yield
    finally:
        for m in moved:
            to_fn = getattr(m, "to", None)
            if callable(to_fn):
                to_fn(torch.device("cpu"))
        _clear_cuda_cache(device)


def _select_iso_topk(
    base_sc: np.ndarray,
    prior_sc: np.ndarray,
    *,
    w_bag: float,
    alpha_prior: float,
    iso_topk: int,
    both_top: bool,
    pre_frac: float = 0.5,
    an_scores: np.ndarray | None = None,
    w_an: float = 0.0,
    an_topk_reserve: int = 8,
) -> np.ndarray:
    n_c = len(base_sc)
    if iso_topk <= 0 or n_c <= iso_topk:
        return np.arange(n_c, dtype=np.int64)
    pre_sc = float(w_bag) * base_sc + float(alpha_prior) * prior_sc
    an_arr = (
        np.asarray(an_scores, dtype=np.float64)
        if (an_scores is not None and len(an_scores) == n_c)
        else None
    )
    if an_arr is not None and float(w_an) != 0.0:
        pre_sc = pre_sc + float(w_an) * np.where(np.isfinite(an_arr), an_arr, 0.0)
    ord_pre = np.argsort(-pre_sc, kind="stable")
    an_reserved: list[int] = []
    if an_arr is not None and int(an_topk_reserve) > 0:
        pos_an = np.flatnonzero(np.isfinite(an_arr) & (an_arr > 0.0))
        if len(pos_an) > 0:
            k_an = min(int(an_topk_reserve), len(pos_an), iso_topk)
            ord_an_pos = pos_an[np.argsort(-an_arr[pos_an], kind="stable")]
            an_reserved = ord_an_pos[:k_an].tolist()
    if not an_reserved and not (both_top and alpha_prior != 0.0):
        return ord_pre[:iso_topk]
    chosen: list[int] = []
    seen: set[int] = set()
    for p in an_reserved:
        if p not in seen:
            seen.add(p)
            chosen.append(p)
    rem = iso_topk - len(chosen)
    if rem > 0:
        if both_top and alpha_prior != 0.0:
            ord_spec = np.argsort(-base_sc, kind="stable")
            k_pre = max(0, min(rem, int(math.floor(rem * float(pre_frac) + 0.5))))
            k_spec = rem - k_pre
            added_pre = 0
            for p in ord_pre.tolist():
                if added_pre >= k_pre:
                    break
                if p not in seen:
                    seen.add(p)
                    chosen.append(p)
                    added_pre += 1
            added_spec = 0
            for p in ord_spec.tolist():
                if added_spec >= k_spec:
                    break
                if p not in seen:
                    seen.add(p)
                    chosen.append(p)
                    added_spec += 1
        for p in ord_pre.tolist():
            if len(chosen) >= iso_topk:
                break
            if p not in seen:
                seen.add(p)
                chosen.append(p)
    sel = np.asarray(chosen[:iso_topk], dtype=np.int64)
    return sel[np.argsort(-pre_sc[sel], kind="stable")]


def _unpack_iso_component(
    res: dict,
    key: str,
    sel: np.ndarray,
    n_c: int,
    valid_iso: np.ndarray,
    *,
    impute_minus_two: bool,
) -> np.ndarray | None:
    raw = res.get(key)
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if len(arr) != len(sel):
        return None
    valid_k = valid_iso & np.isfinite(arr) & (arr > -1e8)
    if not valid_k.any():
        return None
    fill = (float(np.min(arr[valid_k])) - 2.0) if impute_minus_two else 0.0
    clean = np.where(valid_k, arr, fill)
    full = np.full(n_c, fill, dtype=np.float64)
    full[sel] = clean
    return full


def _compute_iso_fusion_term(
    cfg: PipelineConfig,
    cand_iso_i: np.ndarray,
    cand_iso_ll_gen_i: np.ndarray | None,
    cand_iso_bilat_i: np.ndarray | None,
    cand_iso_slate_i: np.ndarray | None,
    cand_iso_valid_i: np.ndarray | None,
) -> np.ndarray:
    if not cfg.has_iso_component_weights():
        return cfg.w_iso * cand_iso_i
    n_c = len(cand_iso_i)
    has_ll = cand_iso_ll_gen_i is not None and len(cand_iso_ll_gen_i) == n_c
    has_bil = cand_iso_bilat_i is not None and len(cand_iso_bilat_i) == n_c
    has_sl = cand_iso_slate_i is not None and len(cand_iso_slate_i) == n_c
    if not (has_ll or has_bil or has_sl):
        return cfg.w_iso * cand_iso_i
    w_ll = float(cfg.w_iso if cfg.w_iso_ll_gen is None else cfg.w_iso_ll_gen)
    w_bil = float(cfg.w_iso if cfg.w_iso_bilat is None else cfg.w_iso_bilat)
    w_sl = float(cfg.w_iso if cfg.w_iso_slate is None else cfg.w_iso_slate)
    if w_ll == 0.0 and w_bil == 0.0 and w_sl == 0.0:
        return np.zeros(n_c, dtype=np.float64)
    ll = cand_iso_ll_gen_i if has_ll else np.zeros(n_c, dtype=np.float64)
    bil = cand_iso_bilat_i if has_bil else np.zeros(n_c, dtype=np.float64)
    sl = cand_iso_slate_i if has_sl else np.zeros(n_c, dtype=np.float64)
    assert ll is not None and bil is not None and sl is not None
    term = w_ll * ll + w_bil * bil + w_sl * sl
    w_scale = max(abs(w_ll), abs(w_bil), abs(w_sl))
    if (
        cand_iso_valid_i is not None
        and len(cand_iso_valid_i) == n_c
        and bool(cand_iso_valid_i.any())
        and not bool(cand_iso_valid_i.all())
    ):
        fill = float(np.min(term[cand_iso_valid_i])) - 2.0 * w_scale
        term = np.where(cand_iso_valid_i, term, fill)
    return term


def _compute_candidate_scores(
    cfg: PipelineConfig,
    base_i: np.ndarray,
    cand_prior_i: np.ndarray,
    cand_iso_i: np.ndarray,
    cand_an_i: np.ndarray,
    *,
    has_iso_i: bool,
    has_an_i: bool,
    cand_iso_ll_gen_i: np.ndarray | None = None,
    cand_iso_bilat_i: np.ndarray | None = None,
    cand_iso_slate_i: np.ndarray | None = None,
    cand_iso_valid_i: np.ndarray | None = None,
    cat_keys: list[str] | None = None,
) -> np.ndarray:
    n_c = len(base_i)
    if n_c == 0:
        return np.zeros(0, dtype=np.float64)
    base_clean = np.nan_to_num(base_i, nan=0.0, posinf=0.0, neginf=0.0)
    prior_clean = np.nan_to_num(cand_prior_i, nan=0.0, posinf=0.0, neginf=0.0)
    iso_clean = np.nan_to_num(cand_iso_i, nan=0.0, posinf=0.0, neginf=0.0) if has_iso_i else cand_iso_i
    an_clean = np.nan_to_num(cand_an_i, nan=0.0, posinf=0.0, neginf=0.0) if has_an_i else cand_an_i
    if not cfg.has_iso_component_weights() and cfg.prior_margin_scale == 0.0:
        sc = cfg.w_bag * base_clean + cfg.alpha_prior * prior_clean
        if has_iso_i:
            sc = sc + cfg.w_iso * iso_clean
        if has_an_i:
            sc = sc + cfg.w_an * an_clean
        return np.nan_to_num(sc, nan=0.0, posinf=0.0, neginf=0.0)
    spec_sc = cfg.w_bag * base_clean
    if has_iso_i:
        spec_sc = spec_sc + _compute_iso_fusion_term(
            cfg,
            iso_clean,
            cand_iso_ll_gen_i,
            cand_iso_bilat_i,
            cand_iso_slate_i,
            cand_iso_valid_i,
        )
    if has_an_i:
        spec_sc = spec_sc + cfg.w_an * an_clean
    spec_sc = np.nan_to_num(spec_sc, nan=0.0, posinf=0.0, neginf=0.0)
    eff_alpha = float(cfg.alpha_prior)
    if cfg.prior_margin_scale > 0.0 and eff_alpha != 0.0 and n_c >= 2:
        vals = spec_sc
        if cat_keys is not None and len(cat_keys) == n_c:
            best_by_k: dict[str, float] = {}
            for k_c, s_c in zip(cat_keys, spec_sc.tolist(), strict=True):
                if not k_c or not math.isfinite(s_c):
                    continue
                prev = best_by_k.get(k_c)
                if prev is None or s_c > prev:
                    best_by_k[k_c] = s_c
            if best_by_k:
                vals = np.fromiter(best_by_k.values(), dtype=np.float64, count=len(best_by_k))
        vals = vals[np.isfinite(vals)]
        if len(vals) >= 2:
            top2 = np.partition(vals, -2)[-2:]
            spec_margin = float(max(top2[0], top2[1]) - min(top2[0], top2[1]))
            if not math.isfinite(spec_margin) or spec_margin < 0.0:
                spec_margin = 0.0
            eff_alpha = eff_alpha / (1.0 + spec_margin / float(cfg.prior_margin_scale))
    return np.nan_to_num(spec_sc + eff_alpha * prior_clean, nan=0.0, posinf=0.0, neginf=0.0)


def _shift_mzs_pos(mzs, delta: float):
    if delta == 0.0 or mzs is None:
        return mzs
    arr = np.asarray(mzs, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        return arr
    pos = np.isfinite(arr) & (arr > 0.0)
    if not pos.any():
        return arr
    out = arr.copy()
    out[pos] -= delta
    return out


def clean_ms2_peaks(
    mzs,
    intens,
    pmz,
    *,
    max_peaks: int | None = 96,
    above_precursor_da: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    if max_peaks is not None and max_peaks < 1:
        raise ValueError(f"max_peaks must be >= 1, got {max_peaks}")
    if above_precursor_da < 0.0 or not math.isfinite(float(above_precursor_da)):
        raise ValueError(f"above_precursor_da must be finite >= 0, got {above_precursor_da}")
    m_arr, i_arr = _safe_peak_pair(mzs, intens)
    if len(m_arr) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    valid = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0.0) & (i_arr > 0.0)
    if not valid.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    m_arr, i_arr = m_arr[valid], i_arr[valid]
    pmz_f = _safe_float(pmz, float("nan")) if pmz is not None else float("nan")
    has_pmz = math.isfinite(pmz_f) and pmz_f > 0.0
    if has_pmz:
        under = m_arr <= (pmz_f + float(above_precursor_da))
        if under.any():
            m_arr, i_arr = m_arr[under], i_arr[under]
    if max_peaks is not None and len(m_arr) > max_peaks:
        if has_pmz:
            iso_mask = (m_arr >= (pmz_f - 0.05)) & (m_arr <= (pmz_f + float(above_precursor_da)))
            iso_idx = np.flatnonzero(iso_mask)
            if len(iso_idx) > 0:
                max_iso = min(12, max(1, max_peaks // 4))
                iso_keep = (
                    iso_idx
                    if len(iso_idx) <= max_iso
                    else iso_idx[np.argsort(-i_arr[iso_idx], kind="stable")[:max_iso]]
                )
                other_idx = np.flatnonzero(~iso_mask)
                rem = max_peaks - len(iso_keep)
                if len(other_idx) >= rem:
                    other_keep = other_idx[np.argsort(-i_arr[other_idx], kind="stable")[:rem]]
                    keep = np.concatenate([iso_keep, other_keep])
                else:
                    taken = np.zeros(len(m_arr), dtype=np.bool_)
                    taken[iso_keep] = True
                    taken[other_idx] = True
                    extra_idx = np.flatnonzero(~taken)
                    extra_rem = max_peaks - len(iso_keep) - len(other_idx)
                    extra_keep = extra_idx[np.argsort(-i_arr[extra_idx], kind="stable")[:extra_rem]]
                    keep = np.concatenate([iso_keep, other_idx, extra_keep])
            else:
                keep = np.argsort(-i_arr, kind="stable")[:max_peaks]
        else:
            keep = np.argsort(-i_arr, kind="stable")[:max_peaks]
        m_arr, i_arr = m_arr[keep], i_arr[keep]
    order = np.argsort(m_arr, kind="mergesort")
    m_arr, i_arr = m_arr[order], i_arr[order]
    top = float(i_arr.max())
    i_norm = np.clip(i_arr / top, 0.0, 1.0).astype(np.float32)
    return m_arr.astype(np.float64, copy=False), i_norm


def parse_ce_list(val) -> list[float]:
    if val is None or isinstance(val, bool):
        return []
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        return [v] if (math.isfinite(v) and v > 0.0) else []
    if isinstance(val, str):
        out: list[float] = []
        for tok in _CE_NUM_RE.findall(val):
            v = float(tok)
            if math.isfinite(v) and v > 0.0:
                out.append(v)
        return out
    if isinstance(val, (list, tuple, np.ndarray, pl.Series)):
        out = []
        for item in val:
            out.extend(parse_ce_list(item))
        return out
    return []


def parse_ce_stats(val) -> tuple[float, float, float, bool]:
    vals = parse_ce_list(val)
    if not vals:
        return 0.0, 0.0, 0.0, False
    return min(vals), sum(vals) / len(vals), max(vals), True


@dataclass(frozen=True)
class ReferenceMask:
    removed_rows: np.ndarray | None = None
    removed_keys: set[str] | None = None
    per_mol_removed_keys: dict[str, set[str]] | None = None


@dataclass
class PredictionResult:
    ranked_smiles: dict[str, list[str]]
    ranked_keys: dict[str, list[str]]
    report: dict
    intermediates: dict | None = None
    c3_oof_rows: list[dict[str, object]] | None = None
    s2_packs: dict[str, dict] | None = None


def _extract_scan_selection_cols(df: pl.DataFrame) -> dict[str, list]:
    n = df.height
    return {
        "adduct": df["adduct"].to_list() if "adduct" in df.columns else [None] * n,
        "mode": df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * n,
        "ce": df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * n,
        "pmz": df["precursor_mz"].to_list() if "precursor_mz" in df.columns else [None] * n,
        "has_pmz": "precursor_mz" in df.columns,
        "mzs": df["ms2_mzs"].to_list() if "ms2_mzs" in df.columns else [None] * n,
        "its": df["ms2_normalized_intensities"].to_list() if "ms2_normalized_intensities" in df.columns else [None] * n,
        "bpi": df["base_peak_intensity"].to_list() if "base_peak_intensity" in df.columns else [None] * n,
    }


def _select_bag_scans(
    df: pl.DataFrame,
    grp: list[int],
    max_scans: int,
    *,
    _cols: dict[str, list] | None = None,
) -> list[int]:
    if max_scans < 1:
        raise ValueError(f"max_scans must be >= 1, got {max_scans}")
    if len(grp) <= max_scans:
        return list(grp)
    cols = _cols if _cols is not None else _extract_scan_selection_cols(df)
    add_col = cols["adduct"]
    mode_col = cols["mode"]
    ce_col = cols["ce"]
    pmz_col = cols["pmz"]
    has_pmz_col = bool(cols["has_pmz"])
    mzs_col = cols["mzs"]
    its_col = cols["its"]
    bpi_col = cols["bpi"]

    items: list[tuple[int, int, str, int, tuple[float, ...], int, float]] = []
    single_ces: dict[tuple[str, int], set[float]] = {}
    for pos, r in enumerate(grp):
        pol, _add_raw, add_norm, _pa, _is_pos = _resolve_scan_adduct_pol(mode_col[r], add_col[r])
        ce_vals = tuple(sorted({round(v, 3) for v in parse_ce_list(ce_col[r])}))
        m_arr, i_arr = _safe_peak_pair(mzs_col[r], its_col[r])
        n_peaks = (
            int(np.count_nonzero(np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0.0) & (i_arr > 0.0)))
            if len(m_arr)
            else 0
        )
        pmz_ok = (not has_pmz_col) or (
            math.isfinite(_safe_float(pmz_col[r], float("nan"))) and _safe_float(pmz_col[r], 0.0) > 0.0
        )
        if len(ce_vals) == 1 and n_peaks > 0 and pmz_ok:
            single_ces.setdefault((add_norm, pol), set()).add(ce_vals[0])
        bpi = _safe_float(bpi_col[r], 0.0)
        items.append((pos, r, add_norm, pol, ce_vals, n_peaks, bpi))

    kept = [
        it
        for it in items
        if not (len(it[4]) > 1 and all(c in single_ces.get((it[2], it[3]), ()) for c in it[4]))
    ]
    if not kept:
        kept = items
    if len(kept) <= max_scans:
        return [it[1] for it in kept]

    remaining = list(kept)
    chosen: list[tuple[int, int, str, int, tuple[float, ...], int, float]] = []
    seen_pol: set[int] = set()
    seen_add: set[tuple[int, str]] = set()
    seen_ce: set[tuple[int, str, tuple[float, ...]]] = set()
    pol_cnt: dict[int, int] = {}
    add_cnt: dict[tuple[int, str], int] = {}

    for _ in range(max_scans):
        best_idx = max(
            range(len(remaining)),
            key=lambda idx: (
                1 if (remaining[idx][3] != 0 and remaining[idx][3] not in seen_pol) else 0,
                1 if (remaining[idx][3], remaining[idx][2]) not in seen_add else 0,
                1 if (remaining[idx][4] and (remaining[idx][3], remaining[idx][2], remaining[idx][4]) not in seen_ce) else 0,
                -pol_cnt.get(remaining[idx][3], 0) if remaining[idx][3] != 0 else -10**9,
                -add_cnt.get((remaining[idx][3], remaining[idx][2]), 0),
                remaining[idx][5],
                remaining[idx][6],
                -remaining[idx][0],
            ),
        )
        pick = remaining.pop(best_idx)
        chosen.append(pick)
        if pick[3] != 0:
            seen_pol.add(pick[3])
            pol_cnt[pick[3]] = pol_cnt.get(pick[3], 0) + 1
        seen_add.add((pick[3], pick[2]))
        add_cnt[(pick[3], pick[2])] = add_cnt.get((pick[3], pick[2]), 0) + 1
        if pick[4]:
            seen_ce.add((pick[3], pick[2], pick[4]))

    chosen.sort(key=lambda it: it[0])
    return [it[1] for it in chosen]


def _build_c1_removed_rows(
    c1_lib: c1_gate.LibraryIndex,
    removed_rows: np.ndarray | None,
    removed_keys: set[str] | None,
    candidate_rows: set[int] | None = None,
) -> np.ndarray | None:
    parts: list[np.ndarray] = []
    if removed_rows is not None and len(removed_rows):
        arr = np.asarray(removed_rows, dtype=np.int64).reshape(-1)
        arr = arr[(arr >= 0) & (arr < c1_lib.n_train)]
        if len(arr):
            parts.append(arr)
    if removed_keys:
        key_idx = c1_lib.indices_for_keys(removed_keys)
        if len(key_idx):
            parts.append(key_idx)
        if candidate_rows:
            hit_r: list[int] = []
            for r in candidate_rows:
                if 0 <= r < c1_lib.n:
                    smi_r = c1_lib.smiles[r]
                    if smi_r and _cached_metric_key(smi_r) in removed_keys:
                        hit_r.append(r)
            if hit_r:
                parts.append(np.asarray(hit_r, dtype=np.int64))
    if not parts:
        return None
    return np.unique(np.concatenate(parts))


def _as_shift_mask(shift_pos: bool | np.ndarray, n: int) -> np.ndarray:
    if isinstance(shift_pos, (bool, np.bool_)):
        return np.full(n, bool(shift_pos), dtype=np.bool_)
    arr = np.asarray(shift_pos, dtype=np.bool_).reshape(-1)
    if len(arr) != n:
        raise ValueError(f"shift mask length {len(arr)} != dataframe height {n}")
    return arr


def _row_instrument_groups(df: pl.DataFrame) -> list[str]:
    if df.height == 0:
        return []
    if "instrument_type" not in df.columns:
        return ["unknown"] * df.height
    vals = df["instrument_type"].to_list()
    cache_inst: dict[object, str] = {}
    out: list[str] = []
    for v in vals:
        g = cache_inst.get(v)
        if g is None:
            g = instrument_domain(str(v) if v is not None else None)
            cache_inst[v] = g
        out.append(g)
    return out


def _decide_electron_shift(err_raw: list[float], err_sh: list[float]) -> bool | None:
    if len(err_raw) < 5:
        return None
    return bool(float(np.median(err_sh)) < float(np.median(err_raw)) - 1.5e-4)


def _probe_electron_shift_errors(
    df: pl.DataFrame,
    c1_lib: c1_gate.LibraryIndex,
    row_insts: list[str],
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol_ppm: float = 0.0,
    centroid_da: float = 0.0,
) -> tuple[list[float], list[float], dict[str, list[float]], dict[str, list[float]]]:
    eff_rem = _build_c1_removed_rows(c1_lib, removed_rows, removed_keys)
    ok: np.ndarray | None = None
    if eff_rem is not None and len(eff_rem):
        ok = np.ones(c1_lib.n, dtype=np.bool_)
        ok[eff_rem] = False

    has_mode = "ionization_mode" in df.columns
    mids_col = df["molecule_id"].cast(pl.String).to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    mode_col = df["ionization_mode"].to_list() if has_mode else [None] * df.height
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()

    q_pol = np.array([c1_gate.polarity_code(m, a) for m, a in zip(mode_col, add_col, strict=True)], dtype=np.int8)
    q_dimer = np.array([c1_gate.is_dimer_adduct(a) for a in add_col], dtype=np.bool_)
    q_neutral = np.array(
        [
            c1_gate.query_neutral_mass(p, a, hidden_electron_shift=False, pol=int(pl_))
            for p, a, pl_ in zip(pmz_col, add_col, q_pol.tolist(), strict=True)
        ],
        dtype=np.float64,
    )

    q_refs: list[np.ndarray] = []
    need: set[int] = set()
    for i in range(df.height):
        if q_pol[i] <= 0:
            q_refs.append(np.zeros(0, dtype=np.int64))
            continue
        pmz_v = pmz_col[i]
        pmz_f = float(pmz_v) if pmz_v is not None else float("nan")
        qn_f = float(q_neutral[i])
        ref_m = max(pmz_f if np.isfinite(pmz_f) else 0.0, qn_f if np.isfinite(qn_f) else 0.0)
        fetch_window = c1_gate.search_window_da(ref_m if ref_m > 0.0 else None, c1_gate.WINDOW_DA) + ELECTRON
        refs = c1_lib.candidates(
            qn_f,
            int(q_pol[i]),
            bool(q_dimer[i]),
            window_da=fetch_window,
            ok=ok,
            precursor_mz=pmz_v,
        )
        q_refs.append(refs)
        if len(refs):
            need.update(refs.tolist())

    if not need:
        return [], [], {}, {}

    shared_peaks = getattr(c1_lib, "_peaks_cache", None)
    peaks = peaks_cache if peaks_cache is not None else (shared_peaks if shared_peaks is not None else {})
    c1_lib.load_peaks(need, peaks)

    mzs_l: list[np.ndarray] = []
    its_l: list[np.ndarray] = []
    lens_l: list[int] = []
    where: dict[tuple[str, int], int] = {}
    clean_ref_fn = getattr(c1_lib, "clean_ref_peaks", None)

    def slot(tag: tuple[str, int], mz_a: np.ndarray, it_a: np.ndarray, pmz_val: float) -> int:
        got = where.get(tag)
        if got is not None:
            return got
        a, b = entropy.clean(mz_a, it_a, pmz_val, centroid_da=centroid_da)
        idx = len(lens_l)
        where[tag] = idx
        mzs_l.append(a)
        its_l.append(b)
        lens_l.append(len(a))
        return idx

    def ref_slot(r: int) -> int:
        tag = ("r", r)
        got = where.get(tag)
        if got is not None:
            return got
        if callable(clean_ref_fn):
            a, b = clean_ref_fn(r, peaks, centroid_da=centroid_da)
        else:
            mz_r, it_r = peaks[r]
            a, b = entropy.clean(mz_r, it_r, float(c1_lib.precursor[r]), centroid_da=centroid_da)
        idx = len(lens_l)
        where[tag] = idx
        mzs_l.append(a)
        its_l.append(b)
        lens_l.append(len(a))
        return idx

    qs: list[int] = []
    rs: list[int] = []
    q_row_idx: list[int] = []
    r_row_idx: list[int] = []
    has_canon_arr = getattr(c1_lib, "has_canon_key", None)
    for i, refs in enumerate(q_refs):
        if not len(refs):
            continue
        pmz_raw = pmz_col[i]
        if pmz_raw is None or not np.isfinite(float(pmz_raw)):
            continue
        qn_i = float(q_neutral[i])
        if not np.isfinite(qn_i):
            continue
        mid = str(mids_col[i])
        mol_ban = per_mol_removed_keys.get(mid) if per_mol_removed_keys else None
        q_m, q_i = _safe_peak_pair(mzs_col[i], its_col[i])
        q_s = slot(("q", i), q_m, q_i, float(pmz_raw))
        for r in refs.tolist():
            ik_r = c1_lib.ik14[r]
            if not ik_r:
                continue
            if removed_keys or mol_ban:
                if removed_keys and c1_lib.row_matches_keys(r, removed_keys):
                    continue
                if mol_ban and c1_lib.row_matches_keys(r, mol_ban):
                    continue
                if not (has_canon_arr is not None and has_canon_arr[r] and c1_lib.key[r]):
                    smi_r = c1_lib.smiles[r]
                    mk_r = _cached_metric_key(smi_r) if smi_r else ik_r
                    if (removed_keys and mk_r in removed_keys) or (mol_ban and mk_r in mol_ban):
                        continue
            r_s = ref_slot(r)
            qs.append(q_s)
            rs.append(r_s)
            q_row_idx.append(i)
            r_row_idx.append(r)

    if not qs:
        return [], [], {}, {}

    off_a = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
    mz_a = np.concatenate(mzs_l) if mzs_l else np.zeros(0, dtype=np.float32)
    it_a = np.concatenate(its_l) if its_l else np.zeros(0, dtype=np.float32)
    sims_a = entropy.score_pairs(
        np.array(qs, dtype=np.int64), np.array(rs, dtype=np.int64), mz_a, it_a, off_a, entropy.TOL, tol_ppm
    )
    best_by_mol: dict[str, tuple[float, int, int]] = {}
    best_by_mol_inst: dict[tuple[str, str], tuple[float, int, int]] = {}
    for qi, ri, sim in zip(q_row_idx, r_row_idx, sims_a.tolist(), strict=True):
        mid = str(mids_col[qi])
        prev = best_by_mol.get(mid)
        if prev is None or sim > prev[0]:
            best_by_mol[mid] = (float(sim), qi, ri)
        inst_k = (mid, row_insts[qi])
        prev_i = best_by_mol_inst.get(inst_k)
        if prev_i is None or sim > prev_i[0]:
            best_by_mol_inst[inst_k] = (float(sim), qi, ri)

    err_raw: list[float] = []
    err_sh: list[float] = []
    for sim_b, qi_b, ri_b in best_by_mol.values():
        if sim_b < 0.80 or q_pol[qi_b] <= 0:
            continue
        qn_b = float(q_neutral[qi_b])
        qn_sh_b = c1_gate.query_neutral_mass(
            pmz_col[qi_b], add_col[qi_b], hidden_electron_shift=True, pol=int(q_pol[qi_b])
        )
        rm_b = float(c1_lib.mass[ri_b])
        if np.isfinite(qn_b) and np.isfinite(qn_sh_b) and np.isfinite(rm_b):
            err_raw.append(abs(qn_b - rm_b))
            err_sh.append(abs(qn_sh_b - rm_b))

    inst_raw: dict[str, list[float]] = {}
    inst_sh: dict[str, list[float]] = {}
    for (_, inst_g), (sim_b, qi_b, ri_b) in best_by_mol_inst.items():
        if sim_b < 0.80 or q_pol[qi_b] <= 0:
            continue
        qn_b = float(q_neutral[qi_b])
        qn_sh_b = c1_gate.query_neutral_mass(
            pmz_col[qi_b], add_col[qi_b], hidden_electron_shift=True, pol=int(q_pol[qi_b])
        )
        rm_b = float(c1_lib.mass[ri_b])
        if np.isfinite(qn_b) and np.isfinite(qn_sh_b) and np.isfinite(rm_b):
            inst_raw.setdefault(inst_g, []).append(abs(qn_b - rm_b))
            inst_sh.setdefault(inst_g, []).append(abs(qn_sh_b - rm_b))

    return err_raw, err_sh, inst_raw, inst_sh


def _resolve_electron_shift_mask_with_support(
    policy: str | bool,
    df: pl.DataFrame,
    c1_lib: c1_gate.LibraryIndex | None = None,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol_ppm: float = 0.0,
    centroid_da: float = 0.0,
) -> tuple[np.ndarray, dict[str, bool], dict[str, int]]:
    explicit: bool | None
    if isinstance(policy, (bool, np.bool_)):
        explicit = bool(policy)
    elif isinstance(policy, str):
        low_p = policy.strip().lower()
        if low_p in ("true", "on"):
            explicit = True
        elif low_p in ("false", "off"):
            explicit = False
        elif low_p == "auto":
            explicit = None
        else:
            raise ValueError(f"hidden_electron_shift must be one of {SHIFT_POLICIES}, got {policy!r}")
    else:
        raise ValueError(f"hidden_electron_shift must be one of {SHIFT_POLICIES}, got {policy!r}")

    row_insts = _row_instrument_groups(df)
    uniq_insts = sorted(set(row_insts))
    if explicit is not None:
        return (
            np.full(df.height, explicit, dtype=np.bool_),
            {g: explicit for g in uniq_insts},
            {g: 0 for g in uniq_insts},
        )
    if c1_lib is None or df.height == 0:
        return (
            np.zeros(df.height, dtype=np.bool_),
            {g: False for g in uniq_insts},
            {g: 0 for g in uniq_insts},
        )

    err_raw, err_sh, inst_raw, inst_sh = _probe_electron_shift_errors(
        df,
        c1_lib,
        row_insts,
        removed_rows=removed_rows,
        removed_keys=removed_keys,
        per_mol_removed_keys=per_mol_removed_keys,
        peaks_cache=peaks_cache,
        tol_ppm=tol_ppm,
        centroid_da=centroid_da,
    )
    global_dec = _decide_electron_shift(err_raw, err_sh)
    global_fallback = bool(global_dec) if global_dec is not None else False
    by_inst: dict[str, bool] = {}
    support_by_inst: dict[str, int] = {}
    for g in uniq_insts:
        raw_g = inst_raw.get(g, [])
        support_by_inst[g] = len(raw_g)
        dec_g = _decide_electron_shift(raw_g, inst_sh.get(g, []))
        by_inst[g] = bool(dec_g) if dec_g is not None else global_fallback
    mask = np.array([by_inst[g] for g in row_insts], dtype=np.bool_)
    return mask, by_inst, support_by_inst


def resolve_electron_shift_mask(
    policy: str | bool,
    df: pl.DataFrame,
    c1_lib: c1_gate.LibraryIndex | None = None,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol_ppm: float = 0.0,
    centroid_da: float = 0.0,
) -> tuple[np.ndarray, dict[str, bool]]:
    mask, by_inst, _ = _resolve_electron_shift_mask_with_support(
        policy,
        df,
        c1_lib,
        removed_rows=removed_rows,
        removed_keys=removed_keys,
        per_mol_removed_keys=per_mol_removed_keys,
        peaks_cache=peaks_cache,
        tol_ppm=tol_ppm,
        centroid_da=centroid_da,
    )
    return mask, by_inst


def resolve_electron_shift(
    policy: str,
    df: pl.DataFrame,
    c1_lib: c1_gate.LibraryIndex | None = None,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol_ppm: float = 0.0,
    centroid_da: float = 0.0,
) -> bool:
    if policy not in SHIFT_POLICIES:
        raise ValueError(f"hidden_electron_shift must be one of {SHIFT_POLICIES}, got {policy!r}")
    if policy == "true":
        return True
    if policy == "false":
        return False
    if c1_lib is None or df.height == 0:
        return False
    row_insts = _row_instrument_groups(df)
    err_raw, err_sh, _, _ = _probe_electron_shift_errors(
        df,
        c1_lib,
        row_insts,
        removed_rows=removed_rows,
        removed_keys=removed_keys,
        per_mol_removed_keys=per_mol_removed_keys,
        peaks_cache=peaks_cache,
        tol_ppm=tol_ppm,
        centroid_da=centroid_da,
    )
    return bool(_decide_electron_shift(err_raw, err_sh) or False)


def _dedup_top_k_with_keys(
    smiles_iter,
    k: int = MAX_RANK,
    *,
    key_by_smi: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    out_smis: list[str] = []
    out_keys: list[str] = []
    seen: set[str] = set()
    kmap = key_by_smi or {}
    for smi in smiles_iter:
        if not smi:
            continue
        key = kmap.get(smi) or _cached_metric_key(smi)
        if key not in seen:
            seen.add(key)
            out_smis.append(smi)
            out_keys.append(key)
            if len(out_smis) >= k:
                return out_smis, out_keys
    for smi in FALLBACK_SMILES:
        key = kmap.get(smi) or _cached_metric_key(smi)
        if key not in seen:
            seen.add(key)
            out_smis.append(smi)
            out_keys.append(key)
            if len(out_smis) >= k:
                break
    return out_smis, out_keys


def _resolve_scan_adduct_pol(mode_val, add_val) -> tuple[int, str, str, object | None, bool]:
    pol_meta = c1_gate.polarity_code(mode_val, add_val)
    default_add = "[M-H]-" if pol_meta < 0 else "[M+H]+"
    add_raw = str(add_val or default_add)
    add_norm = normalize_adduct_alias(add_raw) or default_add
    pa = parse_adduct(add_norm)
    if pa is not None and pa.charge != 0:
        is_pos = pa.charge > 0
        pol = 1 if is_pos else -1
    elif add_norm.endswith("-"):
        pol, is_pos = -1, False
    elif add_norm.endswith("+"):
        pol, is_pos = 1, True
    else:
        pol = pol_meta
        is_pos = pol >= 0
    return pol, add_raw, add_norm, pa, is_pos


def _pack_crossfit_scans(
    frame: pl.DataFrame,
    adduct_vocab: dict[str, int],
    *,
    max_peaks: int,
    above_precursor_da: float,
    shift_pos: bool | np.ndarray = False,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n = frame.height
    shift_mask = _as_shift_mask(shift_pos, n)
    mz = np.zeros((n, max_peaks), np.float32)
    inten = np.zeros((n, max_peaks), np.float16)
    count = np.zeros(n, np.int16)
    precursor = np.zeros(n, np.float64)
    neutral = np.full(n, np.nan, np.float64)
    adduct = np.zeros(n, np.int16)
    ce = np.zeros((n, 3), np.float32)
    has_ce = np.zeros(n, np.bool_)

    mzs_col = frame["ms2_mzs"].to_list()
    its_col = frame["ms2_normalized_intensities"].to_list()
    pmz_col = frame["precursor_mz"].to_list()
    add_col = frame["adduct"].to_list()
    mode_col = frame["ionization_mode"].to_list() if "ionization_mode" in frame.columns else [None] * n
    ce_col = frame["collision_energy_ev"].to_list() if "collision_energy_ev" in frame.columns else [None] * n

    for i in range(n):
        pol_i, add_raw, add_norm, pa, is_pos = _resolve_scan_adduct_pol(mode_col[i], add_col[i])
        shift_i = ELECTRON if (bool(shift_mask[i]) and pol_i > 0) else 0.0
        pmz_f = _safe_float(pmz_col[i], float("nan"))
        pmz_s = pmz_f - shift_i if (math.isfinite(pmz_f) and pmz_f > 0.0) else float("nan")
        pmz_val = pmz_s if (math.isfinite(pmz_s) and pmz_s > 0.0) else None
        cmz, cit = clean_ms2_peaks(
            _shift_mzs_pos(mzs_col[i], shift_i),
            its_col[i],
            pmz_val,
            max_peaks=max_peaks,
            above_precursor_da=above_precursor_da,
        )
        if len(cmz) > 0:
            mz[i, : len(cmz)] = cmz.astype(np.float32)
            inten[i, : len(cit)] = cit.astype(np.float16)
            count[i] = len(cmz)
        if pmz_val is not None:
            precursor[i] = pmz_val
            fallback_add = "[M+H]+" if is_pos else "[M-H]-"
            if add_raw in adduct_vocab:
                adduct[i] = adduct_vocab[add_raw]
            elif add_norm in adduct_vocab:
                adduct[i] = adduct_vocab[add_norm]
            elif fallback_add in adduct_vocab:
                adduct[i] = adduct_vocab[fallback_add]
            nm = (
                float(pa.neutral_mass(pmz_val))
                if pa is not None
                else (pmz_val + PROTON if pol_i < 0 else pmz_val - PROTON)
            )
            if math.isfinite(nm) and nm > 0.0:
                neutral[i] = nm
        c0, c1, c2, ok = parse_ce_stats(ce_col[i])
        ce[i] = (c0, c1, c2)
        has_ce[i] = ok

    packed = {
        "mz": mz,
        "inten": inten,
        "count": count,
        "precursor": precursor,
        "adduct": adduct,
        "ce": ce,
        "has_ce": has_ce,
    }
    return packed, neutral


def _pack_bag_scans(
    frame: pl.DataFrame,
    adduct_names: list[str],
    *,
    max_peaks: int,
    above_precursor_da: float,
    shift_pos: bool | np.ndarray = False,
) -> tuple[SimpleNamespace, np.ndarray]:
    n = frame.height
    shift_mask = _as_shift_mask(shift_pos, n)
    width = pack.PEAKS
    adduct_vocab = {name: i for i, name in enumerate(adduct_names)}
    mz = np.zeros((n, width), np.float32)
    inten = np.zeros((n, width), np.float32)
    count = np.zeros(n, np.int64)
    precursor = np.zeros(n, np.float64)
    neutral = np.full(n, np.nan, np.float64)
    adduct = np.zeros(n, np.int64)
    positive = np.ones(n, np.bool_)
    ce = np.zeros((n, 3), np.float32)
    has_ce = np.zeros(n, np.bool_)
    raw_iso_table = np.zeros((n, 6), np.float32)

    vocab = AdductVocab(adduct_names)
    charge = np.array([max(1, abs(int(c))) for c in vocab.charge.tolist()], dtype=np.int64)
    deltas = np.stack(
        [
            np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
            for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)
        ]
    )
    mzs_col = frame["ms2_mzs"].to_list()
    its_col = frame["ms2_normalized_intensities"].to_list()
    pmz_col = frame["precursor_mz"].to_list()
    add_col = frame["adduct"].to_list()
    mode_col = frame["ionization_mode"].to_list() if "ionization_mode" in frame.columns else [None] * n
    ce_col = frame["collision_energy_ev"].to_list() if "collision_energy_ev" in frame.columns else [None] * n

    for i in range(n):
        pol_i, add_raw, add_norm, pa, is_pos = _resolve_scan_adduct_pol(mode_col[i], add_col[i])
        shift_i = ELECTRON if (bool(shift_mask[i]) and pol_i > 0) else 0.0
        pmz_f = _safe_float(pmz_col[i], float("nan"))
        pmz_s = pmz_f - shift_i if (math.isfinite(pmz_f) and pmz_f > 0.0) else float("nan")
        pmz_val = pmz_s if (math.isfinite(pmz_s) and pmz_s > 0.0) else None
        shifted_mzs = _shift_mzs_pos(mzs_col[i], shift_i)
        if pmz_val is not None:
            precursor[i] = pmz_val
            fallback_add = "[M+H]+" if is_pos else "[M-H]-"
            aid = adduct_vocab.get(
                add_raw,
                adduct_vocab.get(add_norm, adduct_vocab.get(fallback_add, adduct_vocab.get("[M+H]+", 0))),
            )
            adduct[i] = aid
            positive[i] = bool(is_pos)
            nm = (
                float(pa.neutral_mass(pmz_val))
                if pa is not None
                else (pmz_val + PROTON if pol_i < 0 else pmz_val - PROTON)
            )
            if math.isfinite(nm) and nm > 0.0:
                neutral[i] = nm
            raw_m, raw_i = _safe_peak_pair(shifted_mzs, its_col[i])
            if len(raw_m) > 0:
                raw_m = np.ascontiguousarray(raw_m, dtype=np.float64)
                raw_i = np.ascontiguousarray(raw_i, dtype=np.float64)
                raw_iso_table[i] = _extract_scan(
                    pmz_val,
                    raw_m,
                    raw_i,
                    0,
                    len(raw_m),
                    DEFAULT_TOL_DA,
                    int(charge[aid]),
                )
        cmz, cit = clean_ms2_peaks(
            shifted_mzs,
            its_col[i],
            pmz_val,
            max_peaks=min(max_peaks, width),
            above_precursor_da=above_precursor_da,
        )
        if len(cmz) > 0:
            mz[i, : len(cmz)] = cmz.astype(np.float32)
            inten[i, : len(cit)] = cit
            count[i] = len(cmz)
        c0, c1, c2, ok = parse_ce_stats(ce_col[i])
        ce[i] = (c0, c1, c2)
        has_ce[i] = ok

    spectra = SimpleNamespace(
        mz=mz,
        inten=inten,
        count=count,
        precursor=precursor,
        neutral=neutral,
        adduct=adduct,
        positive=positive,
        ce=ce,
        has_ce=has_ce,
        names=adduct_names,
        deltas=deltas,
        charge=charge,
        raw_iso_table=raw_iso_table,
    )
    return spectra, neutral


def _extract_raw_scans_clean(
    df: pl.DataFrame,
    scan_groups: list[list[int]],
    indices: list[int],
    *,
    max_scans: int,
    max_peaks: int | None,
    above_precursor_da: float,
    shift_pos: bool | np.ndarray = False,
    sel_cols: dict[str, list] | None = None,
) -> list[list[dict]]:
    shift_mask = _as_shift_mask(shift_pos, df.height)
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    mode_col = df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * df.height
    ce_col = df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * df.height
    eff_sel_cols = sel_cols if sel_cols is not None else _extract_scan_selection_cols(df)
    out: list[list[dict]] = []
    for qi in indices:
        grp = _select_bag_scans(df, scan_groups[qi], max_scans, _cols=eff_sel_cols)
        bag_s: list[dict] = []
        for r in grp:
            pol_r, _add_raw, add_norm, _pa, _is_pos = _resolve_scan_adduct_pol(mode_col[r], add_col[r])
            shift_r = ELECTRON if (bool(shift_mask[r]) and pol_r > 0) else 0.0
            pmz_f = _safe_float(pmz_col[r], float("nan"))
            if not math.isfinite(pmz_f) or pmz_f <= 0.0:
                continue
            pmz_s = pmz_f - shift_r
            if not math.isfinite(pmz_s) or pmz_s <= 0.0:
                continue
            cmz, cit = clean_ms2_peaks(
                _shift_mzs_pos(mzs_col[r], shift_r),
                its_col[r],
                pmz_s,
                max_peaks=max_peaks,
                above_precursor_da=above_precursor_da,
            )
            ce_vals = parse_ce_list(ce_col[r])
            bag_s.append(
                {
                    "mz": cmz,
                    "intensity": cit,
                    "precursor_mz": pmz_s,
                    "adduct": add_norm,
                    "ce": ce_vals if ce_vals else None,
                }
            )
        out.append(bag_s)
    return out


def _load_c3_candidates(art_dir: Path) -> dict[str, list[dict]]:
    p_pq = art_dir / "c3_candidates.parquet"
    p_js = art_dir / "c3_candidates.json"
    if p_pq.is_file():
        df_c3 = pl.read_parquet(p_pq)
        out: dict[str, list[dict]] = {}
        for row in df_c3.iter_rows(named=True):
            mid = str(row["molecule_id"])
            out.setdefault(mid, []).append(dict(row))
        return out
    if p_js.is_file():
        raw = json.loads(p_js.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"c3_candidates.json must be a mapping, got {type(raw).__name__}")
        return {str(k): list(v) for k, v in raw.items()}
    raise FileNotFoundError(f"cfg.use_c3=True but missing c3_candidates.parquet or c3_candidates.json in {art_dir}")


def _decode_row_smiles(
    rows: np.ndarray,
    is_ext: np.ndarray,
    store_smi: tuple[np.ndarray, np.ndarray] | None,
    ext_smi: list[str],
) -> list[str]:
    heap, off = store_smi if store_smi is not None else (None, None)
    out: list[str] = []
    for rid, ex in zip(rows.tolist(), is_ext.tolist(), strict=True):
        if ex:
            out.append(ext_smi[rid])
        else:
            out.append(bytes(heap[int(off[rid]) : int(off[rid + 1])]).decode("utf-8"))
    return out


def _load_store_key_lookup(
    store_dir: Path,
    cat: catalogue.Catalogue,
    roots: list[Path] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, list[str]]:
    ik_p: Path | None = (store_dir / "ik14.npy") if (store_dir / "ik14.npy").is_file() else None
    if ik_p is None and roots:
        ik_p = _find_in_roots_ordered(roots, lambda p: p.is_file() and p.name == "ik14.npy", "ik14.npy")
    store_ik14 = np.load(ik_p, mmap_mode="r") if ik_p is not None else None
    if store_ik14 is not None and (store_ik14.ndim != 1 or len(store_ik14) != cat.n):
        raise ValueError(f"ik14.npy shape {store_ik14.shape} incompatible with store_rows {cat.n}: {ik_p}")
    kr_p: Path | None = None
    k_p: Path | None = None
    if (store_dir / "key_rows.npy").is_file() and (store_dir / "key.npy").is_file():
        kr_p = store_dir / "key_rows.npy"
        k_p = store_dir / "key.npy"
    elif roots:
        pair_kr = _find_in_roots_ordered(
            roots,
            lambda p: p.is_file() and p.name == "key_rows.npy" and (p.parent / "key.npy").is_file(),
            "key_rows.npy + key.npy",
        )
        if pair_kr is not None:
            kr_p = pair_kr
            k_p = pair_kr.parent / "key.npy"
    if kr_p is not None and k_p is not None:
        store_key_rows = np.load(kr_p, mmap_mode="r")
        store_key = np.load(k_p, mmap_mode="r")
        if store_key_rows.ndim != 1 or store_key.ndim != 1:
            raise ValueError(
                f"key_rows.npy {store_key_rows.shape} and key.npy {store_key.shape} must be 1D"
            )
        if len(store_key_rows) != len(store_key):
            raise ValueError(f"key_rows.npy length {len(store_key_rows)} != key.npy length {len(store_key)}")
        if len(store_key_rows) > cat.n:
            raise ValueError(f"key_rows.npy length {len(store_key_rows)} exceeds store_rows {cat.n}")
        if len(store_key_rows) > 0:
            kr_min = int(store_key_rows.min())
            kr_max = int(store_key_rows.max())
            if kr_min < 0 or kr_max >= cat.n:
                raise ValueError(
                    f"key_rows.npy bounds [{kr_min}, {kr_max}] out of range for store_rows {cat.n}"
                )
    else:
        store_key_rows = None
        store_key = None
    for arr in (store_ik14, store_key_rows, store_key):
        if arr is not None:
            random_access(arr)
    ext_keys: list[str] = []
    if cat.x > 0 and "metric_key" in cat.ext.columns:
        ext_keys = [str(k or "") for k in cat.ext["metric_key"].to_list()]
    return store_ik14, store_key_rows, store_key, ext_keys


def _decode_b14(raw: object) -> str:
    if isinstance(raw, (bytes, np.bytes_)):
        return raw.decode("ascii", errors="ignore")
    return str(raw)


def _decode_row_keys_batch(
    rows_list: list[np.ndarray],
    is_ext_list: list[np.ndarray],
    smis_list: list[list[str]],
    assets: InferenceAssets,
    *,
    workers: int | None = None,
) -> list[list[str]]:
    n_q = len(rows_list)
    if n_q == 0:
        return []
    lens = [len(sl) for sl in smis_list]
    total = sum(lens)
    if total == 0:
        return [[] for _ in range(n_q)]

    ext_keys = assets.ext_keys
    store_kr = assets.store_key_rows
    store_k = assets.store_key
    has_store_keys = store_kr is not None and store_k is not None and len(store_kr) > 0

    flat_rows = np.concatenate([np.asarray(r, dtype=np.int64) for r in rows_list])
    flat_ext = np.concatenate([np.asarray(e, dtype=np.bool_) for e in is_ext_list])
    flat_smis = [s for sl in smis_list for s in sl]
    flat_out = [""] * total

    if has_store_keys:
        store_pos = np.flatnonzero((~flat_ext) & (flat_rows >= 0))
        if len(store_pos) > 0:
            s_rids = flat_rows[store_pos]
            at = np.searchsorted(store_kr, s_rids)
            in_bounds = at < len(store_kr)
            matched = np.zeros(len(s_rids), dtype=np.bool_)
            if in_bounds.any():
                matched[in_bounds] = store_kr[at[in_bounds]] == s_rids[in_bounds]
            for hit_idx in np.flatnonzero(matched).tolist():
                got = _decode_b14(store_k[int(at[hit_idx])])
                if got:
                    flat_out[int(store_pos[hit_idx])] = got

    if ext_keys:
        n_ek = len(ext_keys)
        for pos in np.flatnonzero(flat_ext).tolist():
            rid = int(flat_rows[pos])
            if 0 <= rid < n_ek and ext_keys[rid]:
                flat_out[pos] = ext_keys[rid]

    miss_positions: list[int] = []
    miss_smis: dict[str, None] = {}
    for pos in range(total):
        if flat_out[pos]:
            continue
        smi = flat_smis[pos]
        if not smi:
            continue
        cached = _METRIC_KEY_CACHE.get(smi)
        if cached is not None:
            flat_out[pos] = cached
        else:
            miss_positions.append(pos)
            miss_smis[smi] = None

    if miss_smis:
        unique_misses = list(miss_smis.keys())
        n_miss = len(unique_misses)
        eff_w = shard_workers(min(4, os.cpu_count() or 1)) if workers is None else max(1, int(workers))
        if eff_w > 1 and n_miss >= 64:
            chunk = max(32, min(512, (n_miss + eff_w * 4 - 1) // (eff_w * 4)))
            chunks = [unique_misses[i : i + chunk] for i in range(0, n_miss, chunk)]
            with ProcessPoolExecutor(
                max_workers=min(eff_w, len(chunks)), mp_context=mp.get_context("forkserver")
            ) as ex:
                parts = list(ex.map(_metric_keys_chunk, chunks))
            resolved_keys = [k for part in parts for k in part]
        else:
            resolved_keys = _metric_keys_chunk(unique_misses)
        resolved_map = dict(zip(unique_misses, resolved_keys, strict=True))
        if len(_METRIC_KEY_CACHE) + len(resolved_map) > _METRIC_KEY_CACHE_MAX:
            _METRIC_KEY_CACHE.clear()
        _METRIC_KEY_CACHE.update(resolved_map)
        for pos in miss_positions:
            flat_out[pos] = resolved_map[flat_smis[pos]]

    out: list[list[str]] = []
    cursor = 0
    for ln in lens:
        out.append(flat_out[cursor : cursor + ln])
        cursor += ln
    return out


def _decode_row_keys(
    rows: np.ndarray,
    is_ext: np.ndarray,
    smis: list[str],
    assets: InferenceAssets,
) -> list[str]:
    return _decode_row_keys_batch([rows], [is_ext], [smis], assets, workers=1)[0]


def _score_crossfit_candidates(
    model: scorer.Scorer,
    prior_model: scorer.Prior | None,
    q: torch.Tensor,
    mass_t: torch.Tensor,
    cat: catalogue.Catalogue,
    store_rows: np.ndarray,
    ext_rows: np.ndarray,
    device: torch.device,
    chunk_size: int,
    amp_dt: torch.dtype,
    use_prior: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scale = model.scale.exp().float()
    q_f = q.float()
    cand_amp = amp_dt if amp_dt == torch.bfloat16 else None
    all_base: list[np.ndarray] = []
    all_pr: list[np.ndarray] = []
    all_is_ext: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []

    for start in range(0, len(store_rows), chunk_size):
        rows = store_rows[start : start + chunk_size]
        g = np.searchsorted(cat.group_off, rows, side="right") - 1
        fp_t = torch.from_numpy(np.ascontiguousarray(cat.fp[rows]).view(np.int64)).to(device)
        form_t = torch.from_numpy(np.ascontiguousarray(cat.group_formula[g])).to(device)
        rm_t = torch.from_numpy(np.ascontiguousarray(cat.group_mass[g])).to(device)
        with casmi_device.cuda_autocast(device, cand_amp):
            cand_emb = model.candidate(fp_t, form_t)
        ppm_err = ((rm_t - mass_t) / mass_t * 1e6).float()
        sc = scale * (q_f @ cand_emb.float().T).squeeze(0) + model.mass_term(ppm_err)
        if not torch.isfinite(sc).all():
            raise ValueError("non-finite candidate scores")
        if use_prior and prior_model is not None:
            pr_t = torch.from_numpy(np.ascontiguousarray(cat.prior[rows], dtype=np.float32)).to(device)
            pr_v = prior_model(pr_t)
            if not torch.isfinite(pr_v).all():
                raise ValueError("non-finite prior scores")
            all_pr.append(pr_v.cpu().numpy().astype(np.float64))
        else:
            all_pr.append(np.zeros(len(rows), dtype=np.float64))
        all_base.append(sc.cpu().numpy().astype(np.float64))
        all_is_ext.append(np.zeros(len(rows), dtype=np.bool_))
        all_ids.append(rows)

    for start in range(0, len(ext_rows), chunk_size):
        rows = ext_rows[start : start + chunk_size]
        fp_t = torch.from_numpy(np.ascontiguousarray(cat.ext_fp[rows]).view(np.int64)).to(device)
        form_t = torch.from_numpy(np.ascontiguousarray(cat.ext_formula[rows])).to(device)
        rm_t = torch.from_numpy(np.ascontiguousarray(cat.ext_mass[rows])).to(device)
        with casmi_device.cuda_autocast(device, cand_amp):
            cand_emb = model.candidate(fp_t, form_t)
        ppm_err = ((rm_t - mass_t) / mass_t * 1e6).float()
        sc = scale * (q_f @ cand_emb.float().T).squeeze(0) + model.mass_term(ppm_err)
        if not torch.isfinite(sc).all():
            raise ValueError("non-finite candidate scores")
        if use_prior and prior_model is not None:
            pr_t = torch.from_numpy(np.ascontiguousarray(cat.prior[cat.n + rows], dtype=np.float32)).to(device)
            pr_v = prior_model(pr_t)
            if not torch.isfinite(pr_v).all():
                raise ValueError("non-finite prior scores")
            all_pr.append(pr_v.cpu().numpy().astype(np.float64))
        else:
            all_pr.append(np.zeros(len(rows), dtype=np.float64))
        all_base.append(sc.cpu().numpy().astype(np.float64))
        all_is_ext.append(np.ones(len(rows), dtype=np.bool_))
        all_ids.append(rows)

    return (
        np.concatenate(all_base),
        np.concatenate(all_pr),
        np.concatenate(all_is_ext),
        np.concatenate(all_ids),
    )


def _rebuild_c1_hit_stats(hits: list[dict], *, rank_mode: str = "v1") -> list[dict]:
    return c1_gate.rebuild_hit_rank_stats(hits, rank_mode=rank_mode)


def _search_c1_masked(
    df: pl.DataFrame,
    c1_lib: c1_gate.LibraryIndex,
    cfg: PipelineConfig,
    mask: ReferenceMask | None,
    resolved_shift: bool | np.ndarray,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    rank_mode: str = "v1",
) -> dict[str, list[dict]]:
    removed_rows = mask.removed_rows if mask is not None else None
    removed_keys = mask.removed_keys if mask is not None else None
    per_mol = mask.per_mol_removed_keys if mask is not None else None
    extra_k = max((len(v) for v in per_mol.values()), default=0) if per_mol else 0
    eff_tol = c1_gate.TOL_V2 if rank_mode == "v2" else None
    eff_tol_ppm = (
        (cfg.c1_tol_ppm if cfg.c1_tol_ppm > 0.0 else c1_gate.TOL_PPM_V2)
        if rank_mode == "v2"
        else cfg.c1_tol_ppm
    )

    raw_hits = c1_gate.search_library(
        df,
        c1_lib,
        removed_rows=removed_rows,
        removed_keys=removed_keys,
        per_mol_removed_keys=per_mol,
        top_k=cfg.c1_top_k + extra_k,
        hidden_electron_shift=resolved_shift,
        peaks_cache=peaks_cache,
        tol=eff_tol,
        tol_ppm=eff_tol_ppm,
        centroid_da=cfg.c1_centroid_da,
        rank_mode=rank_mode,
    )
    if not removed_keys and not per_mol:
        return {mid: hits[: cfg.c1_top_k] for mid, hits in raw_hits.items()}

    out: dict[str, list[dict]] = {}
    for mid, hits in raw_hits.items():
        mol_ban = per_mol.get(mid) if per_mol else None
        if removed_keys or mol_ban:
            kept = [
                h
                for h in hits
                if not (
                    (removed_keys and (h.get("key") in removed_keys or h.get("ik14") in removed_keys))
                    or (mol_ban and (h.get("key") in mol_ban or h.get("ik14") in mol_ban))
                )
            ]
        else:
            kept = hits
        kept = kept[: cfg.c1_top_k]
        if not kept:
            continue
        if len(kept) != len(hits):
            out[mid] = _rebuild_c1_hit_stats(kept, rank_mode=rank_mode)
        else:
            out[mid] = kept
    return out


def _build_spectral_ext_index(
    cat: object,
) -> tuple[dict[str, tuple[int, ...]], dict[int, frozenset[str]]]:
    x = int(getattr(cat, "x", 0) or 0)
    if x <= 0:
        return {}, {}
    ext_df = getattr(cat, "ext", None)
    if ext_df is None or not isinstance(ext_df, pl.DataFrame) or ext_df.is_empty():
        return {}, {}
    if "primary_source" not in ext_df.columns or "metric_key" not in ext_df.columns:
        return {}, {}
    srcs = ext_df["primary_source"].to_list()
    mks = ext_df["metric_key"].to_list()
    iks = ext_df["ik14"].to_list() if "ik14" in ext_df.columns else [None] * len(mks)
    key_to_rows_mut: dict[str, list[int]] = {}
    row_to_keys: dict[int, frozenset[str]] = {}
    for ei, (src, mk, ik) in enumerate(zip(srcs, mks, iks, strict=True)):
        if not catalogue.is_spectral_lib_ext_source(src):
            continue
        ks: set[str] = set()
        if mk:
            ks.add(str(mk))
        if ik:
            ks.add(str(ik))
        if not ks:
            continue
        row_to_keys[ei] = frozenset(ks)
        for k in ks:
            key_to_rows_mut.setdefault(k, []).append(ei)
    key_to_rows = {k: tuple(v) for k, v in key_to_rows_mut.items()}
    return key_to_rows, row_to_keys


@contextlib.contextmanager
def _masked_spectral_ext_ok(
    cat: object,
    removed_keys: set[str] | None,
    spec_ext_map: dict[str, tuple[int, ...]],
    *,
    mask_all: bool = False,
):
    if (not removed_keys and not mask_all) or not spec_ext_map:
        yield 0
        return
    orig = getattr(cat, "ext_ok", None)
    if orig is None or len(orig) == 0:
        yield 0
        return
    bad_rows: set[int] = set()
    if mask_all:
        for rows in spec_ext_map.values():
            bad_rows.update(rows)
    elif removed_keys:
        for k in removed_keys:
            rows = spec_ext_map.get(k)
            if rows:
                bad_rows.update(rows)
    if not bad_rows:
        yield 0
        return
    idx = np.fromiter((r for r in bad_rows if 0 <= r < len(orig)), dtype=np.int64)
    if len(idx) == 0:
        yield 0
        return
    orig_arr = np.asarray(orig, dtype=bool)
    n_active = int(np.count_nonzero(orig_arr[idx]))
    if n_active == 0:
        yield 0
        return
    masked = orig_arr.copy()
    masked[idx] = False
    cat.ext_ok = masked
    try:
        yield n_active
    finally:
        cat.ext_ok = orig


def _lookup_catalogue_row_for_smiles(
    smi: str,
    key: str,
    q_mass: float,
    assets: InferenceAssets,
    cfg: PipelineConfig,
    ext_key_map: dict[str, int],
) -> int:
    cat = assets.cat
    if key and ext_key_map:
        ext_idx = ext_key_map.get(key)
        if ext_idx is not None:
            ext_ok = getattr(cat, "ext_ok", None)
            if ext_ok is None or (0 <= int(ext_idx) < len(ext_ok) and bool(ext_ok[int(ext_idx)])):
                return int(cat.n) + int(ext_idx)
    if getattr(cat, "group_mass", None) is None or getattr(cat, "group_off", None) is None:
        return -1

    f_vec: np.ndarray | None = None
    m_smi: float | None = None
    raw_ik14_b = b""
    mol = None
    if smi:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            try:
                raw_ik14_b = Chem.MolToInchiKey(mol)[:14].encode("ascii", errors="ignore")
            except Exception:
                raw_ik14_b = b""
            try:
                form_s, _m_val = mol_formula_and_mass(mol)
                counts = parse_formula(form_s)
                m_val = formula_mass(counts)
                if math.isfinite(m_val) and m_val > 0.0:
                    m_smi = float(m_val)
                f_vec = formula_vector(counts)
            except Exception:
                f_vec = None

    group_mass = cat.group_mass
    group_formula = getattr(cat, "group_formula", None)
    if m_smi is not None:
        g_lo = int(np.searchsorted(group_mass, m_smi - 2e-3, "left"))
        g_hi = int(np.searchsorted(group_mass, m_smi + 2e-3, "right"))
        if f_vec is not None and group_formula is not None and group_formula.ndim == 2 and group_formula.shape[1] == len(f_vec):
            groups = [g for g in range(g_lo, g_hi) if bool((group_formula[g] == f_vec).all())]
        else:
            groups = list(range(g_lo, g_hi))
    elif math.isfinite(q_mass) and q_mass > 0.0:
        w_ppm = max(float(cfg.ppm), float(cfg.ppm_fallback), 15.0)
        g_lo = int(np.searchsorted(group_mass, q_mass * (1.0 - w_ppm * 1e-6), "left"))
        g_hi = int(np.searchsorted(group_mass, q_mass * (1.0 + w_ppm * 1e-6), "right"))
        groups = list(range(g_lo, g_hi))
    else:
        groups = []

    key_b = key.encode("ascii", errors="ignore")[:14] if key else b""
    store_kr = assets.store_key_rows
    store_k = assets.store_key
    store_ik14 = assets.store_ik14
    ident = cat.ident
    for g in groups:
        a = int(cat.group_off[g])
        b = int(cat.group_off[g + 1])
        if b <= a:
            continue
        if store_kr is not None and store_k is not None and len(store_kr) > 0 and key_b:
            lo_k = int(np.searchsorted(store_kr, a, "left"))
            hi_k = int(np.searchsorted(store_kr, b, "left"))
            if hi_k > lo_k:
                hits_k = np.flatnonzero(store_k[lo_k:hi_k] == key_b)
                if len(hits_k):
                    rid = int(store_kr[lo_k + int(hits_k[0])])
                    return int(ident[rid])
        if store_ik14 is not None and key_b:
            sl_ik = store_ik14[a:b]
            mask_ik = sl_ik == key_b
            if raw_ik14_b and raw_ik14_b != key_b:
                mask_ik = mask_ik | (sl_ik == raw_ik14_b)
            hits_ik = np.flatnonzero(mask_ik)
            if len(hits_ik):
                rid = a + int(hits_ik[0])
                return int(ident[rid])
        if mol is not None and store_ik14 is not None and (b - a) <= 32 and assets.store_smi is not None:
            raw_r = np.arange(a, b, dtype=np.int64)
            rep_r = raw_r[np.asarray(ident[a:b]) == raw_r]
            heap, off = assets.store_smi
            for rid in rep_r.tolist():
                s_r = bytes(heap[int(off[rid]) : int(off[rid + 1])]).decode("utf-8")
                if s_r and _cached_metric_key(s_r) == key:
                    return int(rid)
    return -1


def _lookup_catalogue_prior_scores(
    inj_q_idx: list[int],
    inj_smis_list: list[list[str]],
    inj_keys_list: list[list[str]],
    query_mass: list[float],
    assets: InferenceAssets,
    cfg: PipelineConfig,
) -> tuple[list[list[float]], list[np.ndarray]]:
    want_prior = cfg.alpha_prior != 0.0 and getattr(assets.cat, "prior", None) is not None
    p_mean: np.ndarray | None = None
    p_spread: np.ndarray | None = None
    p_weight: np.ndarray | None = None
    cf_prior: scorer.Prior | None = None
    cf_dev: torch.device | None = None
    if want_prior:
        if cfg.stage1_kind == "bag":
            if assets.bag_prior is not None and "weight" in assets.bag_prior:
                p_weight = np.asarray(assets.bag_prior["weight"], dtype=np.float64)
                p_mean = np.asarray(assets.bag_prior.get("mean", np.zeros_like(p_weight)), dtype=np.float64)
                p_spread = np.asarray(assets.bag_prior.get("spread", np.ones_like(p_weight)), dtype=np.float64)
        elif cfg.stage1_kind == "crossfit" and assets.crossfit_prior is not None:
            cf_prior = assets.crossfit_prior
            cf_dev = next(cf_prior.parameters()).device

    ext_key_map: dict[str, int] = {}
    if getattr(assets.cat, "x", 0) > 0 and assets.ext_keys:
        ext_key_map = {k: idx for idx, k in enumerate(assets.ext_keys) if k}

    score_cache: dict[tuple[str, str], tuple[float, bool]] = {}
    out_scores: list[list[float]] = []
    out_in_cat: list[np.ndarray] = []
    for q_i, smis_q, keys_q in zip(inj_q_idx, inj_smis_list, inj_keys_list, strict=True):
        q_m = query_mass[q_i]
        row_scores: list[float] = []
        row_in_cat: list[bool] = []
        for smi_j, key_j in zip(smis_q, keys_q, strict=True):
            ck = (smi_j, key_j)
            cached = score_cache.get(ck)
            if cached is not None:
                row_scores.append(cached[0])
                row_in_cat.append(cached[1])
                continue
            cat_row = _lookup_catalogue_row_for_smiles(smi_j, key_j, q_m, assets, cfg, ext_key_map)
            in_cat = cat_row >= 0
            val = 0.0
            if in_cat and want_prior and 0 <= cat_row < len(assets.cat.prior):
                feat = np.asarray(assets.cat.prior[cat_row], dtype=np.float32)
                if p_weight is not None and p_mean is not None and p_spread is not None:
                    v = float(((feat.astype(np.float64) - p_mean) / p_spread) @ p_weight)
                    if math.isfinite(v):
                        val = v
                elif cf_prior is not None and cf_dev is not None:
                    with torch.no_grad():
                        v = float(cf_prior(torch.from_numpy(feat[None, :]).to(cf_dev)).item())
                    if math.isfinite(v):
                        val = v
            score_cache[ck] = (val, in_cat)
            row_scores.append(val)
            row_in_cat.append(in_cat)
        out_scores.append(row_scores)
        out_in_cat.append(np.asarray(row_in_cat, dtype=np.bool_))
    return out_scores, out_in_cat


def _score_c1_slate_chunked(
    bag_model: object,
    bag_spectra_ref: object,
    bag_scans_by_mid: dict[str, np.ndarray],
    mol_ids: list[str],
    query_mass: list[float],
    inj_q_idx: list[int],
    inj_smis_list: list[list[str]],
    inj_keys_list: list[list[str]],
    valid_inj: list[int],
    cand_smis: list[list[str]],
    cand_keys: list[list[str]],
    cand_base: list[np.ndarray],
    cand_prior: list[np.ndarray],
    c1_injected_pos: dict[int, list[int]],
    errors: list[str],
    device: torch.device,
    *,
    stage_gpu: bool,
    w_cross: float,
    strict: bool,
    w_cross_post: float | None = None,
    cand_cross: list[np.ndarray] | None = None,
    inj_priors_list: list[list[float]] | None = None,
    chunk_size: int = 256,
    score_fn: object | None = None,
) -> None:
    if not valid_inj:
        return
    models = list(bag_model) if isinstance(bag_model, (list, tuple)) else [bag_model]
    if not models:
        return
    bag_smi_score = importlib.import_module("casmi.models.inverse.bag.smiles_score") if score_fn is None else None
    eff_w_cross_post = float(w_cross if w_cross_post is None else w_cross_post)
    use_cross = bool(
        (w_cross != 0.0 or eff_w_cross_post != 0.0) and any(getattr(m, "cross", None) is not None for m in models)
    )
    n_workers = shard_workers(4)

    def _apply_chunk_results(ch_pos: list[int], s1_inj: list[np.ndarray], x_inj: list[np.ndarray]) -> None:
        for out_j, pos in enumerate(ch_pos):
            q_i = inj_q_idx[pos]
            s1_a = np.asarray(s1_inj[out_j], dtype=np.float64)
            x_a = np.asarray(x_inj[out_j], dtype=np.float64)
            pr_src = inj_priors_list[pos] if inj_priors_list is not None else None
            keep_smis: list[str] = []
            keep_keys: list[str] = []
            keep_base: list[float] = []
            keep_cross: list[float] = []
            keep_prior: list[float] = []
            for p_j, (smi_j, key_j) in enumerate(zip(inj_smis_list[pos], inj_keys_list[pos], strict=True)):
                if p_j < len(s1_a) and np.isfinite(s1_a[p_j]) and s1_a[p_j] > -1e8:
                    xv = float(x_a[p_j]) if (p_j < len(x_a) and np.isfinite(x_a[p_j]) and x_a[p_j] > -1e8) else 0.0
                    keep_smis.append(smi_j)
                    keep_keys.append(key_j)
                    if cand_cross is not None:
                        keep_base.append(float(s1_a[p_j]))
                        keep_cross.append(xv)
                    else:
                        keep_base.append(float(s1_a[p_j]) + (w_cross * xv if w_cross != 0.0 else 0.0))
                    keep_prior.append(float(pr_src[p_j]) if (pr_src is not None and p_j < len(pr_src)) else 0.0)
            if keep_smis:
                start_p = len(cand_smis[q_i])
                cand_smis[q_i] = cand_smis[q_i] + keep_smis
                cand_keys[q_i] = cand_keys[q_i] + keep_keys
                cand_base[q_i] = np.concatenate([cand_base[q_i], np.asarray(keep_base, dtype=np.float64)])
                if cand_cross is not None:
                    cand_cross[q_i] = np.concatenate([cand_cross[q_i], np.asarray(keep_cross, dtype=np.float64)])
                cand_prior[q_i] = np.concatenate([cand_prior[q_i], np.asarray(keep_prior, dtype=np.float64)])
                c1_injected_pos[q_i] = list(range(start_p, start_p + len(keep_smis)))

    if len(models) == 1:
        single_fn = score_fn if score_fn is not None else bag_smi_score.score_smiles_candidates
        with _staged_on_device([models[0]], device, stage_gpu):
            for ch_a in range(0, len(valid_inj), chunk_size):
                ch_pos = valid_inj[ch_a : ch_a + chunk_size]
                ch_scans = np.stack([bag_scans_by_mid[mol_ids[inj_q_idx[pos]]] for pos in ch_pos], axis=0)
                ch_mass = np.array([query_mass[inj_q_idx[pos]] for pos in ch_pos], dtype=np.float64)
                ch_smis = [inj_smis_list[pos] for pos in ch_pos]
                try:
                    s1_inj, x_inj = single_fn(
                        models[0],
                        bag_spectra_ref,
                        ch_scans,
                        ch_mass,
                        ch_smis,
                        device,
                        workers=n_workers,
                        score_cross=use_cross,
                    )
                except Exception as exc:
                    if strict:
                        raise
                    errors.append(f"c1_slate: {exc}")
                    _clear_cuda_cache(device)
                    continue
                _apply_chunk_results(ch_pos, s1_inj, x_inj)
                _clear_cuda_cache(device)
        return

    for ch_a in range(0, len(valid_inj), chunk_size):
        ch_pos = valid_inj[ch_a : ch_a + chunk_size]
        ch_scans = np.stack([bag_scans_by_mid[mol_ids[inj_q_idx[pos]]] for pos in ch_pos], axis=0)
        ch_mass = np.array([query_mass[inj_q_idx[pos]] for pos in ch_pos], dtype=np.float64)
        ch_smis = [inj_smis_list[pos] for pos in ch_pos]
        try:
            if score_fn is None:
                s1_inj, x_inj = bag_smi_score.score_smiles_candidates_ensemble(
                    models,
                    bag_spectra_ref,
                    ch_scans,
                    ch_mass,
                    ch_smis,
                    device,
                    workers=n_workers,
                    score_cross=use_cross,
                    stage_gpu=stage_gpu,
                )
            else:
                s1_sum = [np.zeros(len(sl), dtype=np.float64) for sl in ch_smis]
                s1_cnt = [np.zeros(len(sl), dtype=np.int64) for sl in ch_smis]
                x_sum = [np.zeros(len(sl), dtype=np.float64) for sl in ch_smis]
                x_cnt = [np.zeros(len(sl), dtype=np.int64) for sl in ch_smis]
                for m in models:
                    has_x = bool(use_cross and getattr(m, "cross", None) is not None)
                    with _staged_on_device([m], device, stage_gpu):
                        s1_m, x_m = score_fn(
                            m,
                            bag_spectra_ref,
                            ch_scans,
                            ch_mass,
                            ch_smis,
                            device,
                            workers=n_workers,
                            score_cross=has_x,
                        )
                    for j_c in range(len(ch_smis)):
                        a1 = np.asarray(s1_m[j_c], dtype=np.float64)
                        v1 = np.isfinite(a1) & (a1 > -1e8)
                        s1_sum[j_c] += np.where(v1, a1, 0.0)
                        s1_cnt[j_c] += v1.astype(np.int64)
                        if has_x:
                            ax = np.asarray(x_m[j_c], dtype=np.float64)
                            vx = np.isfinite(ax) & (ax > -1e8)
                            x_sum[j_c] += np.where(vx, ax, 0.0)
                            x_cnt[j_c] += vx.astype(np.int64)
                s1_inj = [
                    np.where(s1_cnt[j_c] > 0, s1_sum[j_c] / np.maximum(s1_cnt[j_c], 1), -1e9)
                    for j_c in range(len(ch_smis))
                ]
                x_inj = [
                    np.where(x_cnt[j_c] > 0, x_sum[j_c] / np.maximum(x_cnt[j_c], 1), 0.0)
                    for j_c in range(len(ch_smis))
                ]
        except Exception as exc:
            if strict:
                raise
            errors.append(f"c1_slate: {exc}")
            _clear_cuda_cache(device)
            continue
        _apply_chunk_results(ch_pos, s1_inj, x_inj)
        _clear_cuda_cache(device)


def _prepare_analog_frame(df: pl.DataFrame) -> pl.DataFrame:
    if "ionization_mode" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("ionization_mode"))
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    clean_m: list[list[float]] = []
    clean_i: list[list[float]] = []
    for m_v, i_v in zip(mzs_col, its_col, strict=True):
        ma, ia = _safe_peak_pair(m_v, i_v)
        clean_m.append(ma.tolist())
        clean_i.append(ia.tolist())
    return df.with_columns(
        pl.Series("ms2_mzs", clean_m, dtype=pl.List(pl.Float64)),
        pl.Series("ms2_normalized_intensities", clean_i, dtype=pl.List(pl.Float64)),
    )


def _expand_analog_removed_keys(analog_index, removed_keys: set[str] | None, mk_map_cache: dict[str, set[str]] | None) -> set[str] | None:
    if not removed_keys:
        return None
    expanded = set(removed_keys)
    if mk_map_cache is not None:
        for k in removed_keys:
            aliases = mk_map_cache.get(k)
            if aliases:
                expanded |= aliases
    return expanded


def _resolve_writer_adduct_vocab(
    writer_model: object,
    writer_saved: dict,
    bag_adduct_names: list[str] | None,
    isophys_model: object | None,
    adduct_vocab: dict[str, int] | None,
) -> AdductVocab:
    n_adducts = int(getattr(getattr(writer_model, "config", None), "adducts", 22))
    saved_names = writer_saved.get("adduct_names") or writer_saved.get("adducts")
    if isinstance(saved_names, (list, tuple)) and len(saved_names) == n_adducts:
        return AdductVocab([str(x) for x in saved_names])
    if bag_adduct_names is not None and len(bag_adduct_names) == n_adducts:
        return AdductVocab(list(bag_adduct_names))
    if isophys_model is not None:
        iso_adds = getattr(getattr(isophys_model, "cfg", None), "adducts", None)
        if iso_adds is not None and len(iso_adds) == n_adducts:
            return AdductVocab(list(iso_adds))
    iso_cfg_mod = importlib.import_module("casmi.models.isophys.config")
    default_adducts = list(iso_cfg_mod.DEFAULT_ADDUCTS)
    if len(default_adducts) == n_adducts:
        return AdductVocab(default_adducts)
    if adduct_vocab:
        inv = {int(v): str(k) for k, v in adduct_vocab.items() if 0 <= int(v) < n_adducts}
        if inv:
            base = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"]
            names = [inv.get(i, base[i % len(base)]) for i in range(n_adducts)]
            return AdductVocab(names)
    priority = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"]
    pool = priority + [a for a in default_adducts if a not in priority]
    return AdductVocab([pool[i % len(pool)] for i in range(n_adducts)])


def _is_neg_pol(pol: object, add: str) -> bool:
    if isinstance(pol, (int, np.integer)) and int(pol) != 0:
        return int(pol) < 0
    if isinstance(pol, str):
        low = pol.strip().lower()
        if low in ("neg", "negative", "-1", "-"):
            return True
        if low in ("pos", "positive", "1", "+1", "+"):
            return False
    return add.rstrip().endswith("-")


def _build_writer_analog_lookup(analog_index: object, writer_adduct_vocab: AdductVocab):
    by_pol = getattr(analog_index, "by_pol", None)
    if not by_pol:
        return None
    writer_ann = importlib.import_module("casmi.models.writer.annotate")
    ad_carrier = writer_ann.adduct_carrier_table(writer_adduct_vocab.names)
    ad_index = writer_adduct_vocab.index
    ref_smiles: dict[str, str] = getattr(analog_index, "ref_smiles", {})
    add_cache: dict[str, tuple[str, int]] = {}
    best_by_key_pol: dict[tuple[str, bool], tuple[int, tuple[object, int, int, str, bool]]] = {}
    best_any: dict[str, tuple[int, tuple[object, int, int, str, bool]]] = {}
    for pol, pidx in by_pol.items():
        n_rep = len(pidx.keys)
        for j in range(n_rep):
            rk = str(pidx.keys[j])
            ik = str(pidx.ik14s[j])
            smi = ref_smiles.get(rk) or ref_smiles.get(ik, "")
            if not smi:
                continue
            a = int(pidx.off[j])
            b = int(pidx.off[j + 1])
            n_pk = b - a
            if n_pk <= 0:
                continue
            add_raw = str(pidx.adducts[j] or "")
            cached_ac = add_cache.get(add_raw)
            if cached_ac is None:
                add_norm = normalize_adduct_alias(add_raw) or add_raw
                if add_norm in ad_index:
                    add_v = sys.intern(add_norm)
                    carrier_v = int(ad_carrier[ad_index[add_norm]])
                elif add_raw in ad_index:
                    add_v = sys.intern(add_raw)
                    carrier_v = int(ad_carrier[ad_index[add_raw]])
                else:
                    add_v = sys.intern(add_norm)
                    carrier_v = int(writer_ann.carrier_of_adduct(add_norm)) if add_norm else -1
                cached_ac = (add_v, carrier_v)
                add_cache[add_raw] = cached_ac
            add, carrier = cached_ac
            is_neg = _is_neg_pol(pol, add)
            rk_i = sys.intern(rk)
            ik_i = sys.intern(ik) if ik else ""
            prev_pol = best_by_key_pol.get((rk_i, is_neg))
            prev_any = best_any.get(rk_i)
            need_pol = prev_pol is None or n_pk > prev_pol[0]
            need_any = prev_any is None or n_pk > prev_any[0]
            need_ik_pol = bool(ik_i and ik_i != rk_i and (ik_i, is_neg) not in best_by_key_pol)
            need_ik_any = bool(ik_i and ik_i != rk_i and ik_i not in best_any)
            if need_pol or need_any or need_ik_pol or need_ik_any:
                entry = (pol, j, carrier, add, is_neg)
                if need_pol:
                    best_by_key_pol[(rk_i, is_neg)] = (n_pk, entry)
                if need_ik_pol:
                    best_by_key_pol[(ik_i, is_neg)] = (n_pk, entry)
                if need_any:
                    best_any[rk_i] = (n_pk, entry)
                if need_ik_any:
                    best_any[ik_i] = (n_pk, entry)
    lookup_pol = {k: v[1] for k, v in best_by_key_pol.items()}
    lookup_any = {k: v[1] for k, v in best_any.items()}

    def _materialize(entry: tuple[object, int, int, str, bool]) -> dict:
        pol_e, j_e, carrier_e, add_e, is_neg_e = entry
        pidx_e = by_pol[pol_e]
        rk_e = str(pidx_e.keys[j_e])
        ik_e = str(pidx_e.ik14s[j_e])
        smi_e = ref_smiles.get(rk_e) or ref_smiles.get(ik_e, "")
        a_e = int(pidx_e.off[j_e])
        b_e = int(pidx_e.off[j_e + 1])
        mz_a = np.array(pidx_e.mz[a_e:b_e], dtype=np.float32, copy=True)
        in_a = np.asarray(pidx_e.inten[a_e:b_e], dtype=np.float32)
        mx = float(in_a.max()) if len(in_a) else 0.0
        w_a = np.sqrt(np.maximum(in_a, 0.0) / max(mx, 1e-12)).astype(np.float32)
        return {"smiles": smi_e, "mz": mz_a, "w": w_a, "adduct": add_e, "carrier": carrier_e, "is_neg": is_neg_e}

    def _lookup(key_or_smi: str, is_neg: bool | None = None) -> dict | None:
        if is_neg is not None:
            got = lookup_pol.get((key_or_smi, bool(is_neg)))
            if got is None:
                got = lookup_pol.get((key_or_smi, not bool(is_neg)))
            return _materialize(got) if got is not None else None
        got = lookup_any.get(key_or_smi)
        return _materialize(got) if got is not None else None

    return _lookup


def _wrap_writer_cuda_graph_fallback(
    extra_fn,
    provider: object,
    device: torch.device,
):
    def _safe_extra_fn(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        should_retry = False
        try:
            return extra_fn(bag_ctx, seeds_ctx)
        except RuntimeError as exc:
            if not getattr(provider, "use_cuda_graph", False):
                raise
            msg = str(exc).lower()
            if "cuda" not in msg and "graph" not in msg and "captur" not in msg:
                raise
            should_retry = True
        if should_retry:
            clear_ws = getattr(provider, "clear_workspaces", None)
            if callable(clear_ws):
                clear_ws()
            provider.use_cuda_graph = False
            gc.collect()
            _clear_cuda_cache(device)
            return extra_fn(bag_ctx, seeds_ctx)
        return []

    clear_ws = getattr(extra_fn, "clear_workspaces", None)
    if callable(clear_ws):
        _safe_extra_fn.clear_workspaces = clear_ws
    return _safe_extra_fn


@dataclass
class InferenceAssets:
    device: torch.device
    stage1_kind: str
    cat: catalogue.Catalogue
    store_smi: tuple[np.ndarray, np.ndarray] | None
    ext_smi: list[str]
    crossfit_model: scorer.Scorer | None = None
    crossfit_prior: scorer.Prior | None = None
    adduct_vocab: dict[str, int] | None = None
    bag_model: object | None = None
    bag_models: tuple[object, ...] = ()
    bag_adduct_names: list[str] | None = None
    bag_prior: dict | None = None
    bag_mols: object | None = None
    isophys_model: object | None = None
    iso_models: tuple[object, ...] = ()
    isophys_analog_index: object | None = None
    c1_gate_model: c1_gate.C1Gate | None = None
    c1_lib: c1_gate.LibraryIndex | None = None
    has_c1_extlib: bool = False
    analog_index: object | None = None
    has_analog_extlib: bool = False
    analog_mk_aliases: dict[str, set[str]] | None = None
    c3_candidates: dict[str, list[dict]] | None = None
    c3_params: c3_gate.PostFusionSpliceParams = c3_gate.DEFAULT_SPLICE_PARAMS
    c3_bayesian_params: c3_gate.BayesianInterleaveParams = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE
    c3_bayesian_params_custom: bool | None = None
    c3_online_engine: object | None = None
    c3_writer_model: object | None = None
    s2v6_model: object | None = None
    iso_resolver: object | None = None
    iso_analog_gpu_tables: dict[str, torch.Tensor] | None = None
    iso_analog_lookup_cache: dict[tuple[int, int], dict] | None = None
    store_ik14: np.ndarray | None = None
    store_key_rows: np.ndarray | None = None
    store_key: np.ndarray | None = None
    ext_keys: list[str] | None = None

    def effective_bag_models(self) -> list[object]:
        if self.bag_models:
            return list(self.bag_models)
        return [self.bag_model] if self.bag_model is not None else []

    def effective_iso_models(self) -> list[object]:
        if self.iso_models:
            return list(self.iso_models)
        return [self.isophys_model] if self.isophys_model is not None else []

    @classmethod
    def load(
        cls,
        bundle: Path,
        static_root: Path,
        cfg: PipelineConfig,
        device_name: str = "auto",
        strict: bool = False,
    ) -> InferenceAssets:
        del strict
        bundle = Path(bundle)
        static_root = Path(static_root)
        art_dir = bundle / "artifacts"
        device = torch.device(
            "cuda"
            if (device_name == "auto" and torch.cuda.is_available())
            else ("cpu" if device_name == "auto" else device_name)
        )
        stage_gpu = _should_stage_gpu(cfg, device)
        load_dev = torch.device("cpu") if stage_gpu else device

        crossfit_model = None
        crossfit_prior = None
        adduct_vocab = None
        bag_model = None
        bag_models: tuple[object, ...] = ()
        bag_adduct_names = None
        bag_prior = None
        bag_mols = None

        if cfg.stage1_kind == "crossfit":
            ckpt_path = art_dir / "scorer.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"missing crossfit checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=load_dev, weights_only=False)
            cfg_dict = ckpt.get("config") or {}
            s_cfg = scorer.Config(**{k: v for k, v in cfg_dict.items() if k in scorer.Config.__dataclass_fields__})
            adduct_vocab = ckpt.get("adduct_vocab")
            if not isinstance(adduct_vocab, dict) or not adduct_vocab:
                raise ValueError("checkpoint missing adduct_vocab")
            if any(not isinstance(v, int) or v < 0 or v >= s_cfg.adducts for v in adduct_vocab.values()):
                raise ValueError(f"checkpoint adduct_vocab index out of bounds for cfg.adducts={s_cfg.adducts}")
            crossfit_model = scorer.Scorer(s_cfg).to(load_dev).eval()
            crossfit_model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])
            if "prior" in ckpt:
                w = ckpt["prior"]["weight"]
                crossfit_prior = scorer.Prior(len(w)).to(load_dev).eval()
                crossfit_prior.load_state_dict(ckpt["prior"])
            elif cfg.alpha_prior != 0.0:
                raise ValueError(f"cfg.alpha_prior={cfg.alpha_prior} requires 'prior' weights in {ckpt_path}")
            store_dir, cat_dir, fp_path = _resolve_catalogue(static_root, bundle)
            ident_path = _resolve_ident_path(store_dir, cat_dir, [art_dir, static_root])
            cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=fp_path, ident_path=ident_path)
            if crossfit_prior is not None:
                if len(crossfit_prior.weight) != cat.prior.shape[1]:
                    raise ValueError(
                        f"prior weight dim {len(crossfit_prior.weight)} != catalogue prior dim {cat.prior.shape[1]}"
                    )
                ckpt_names = ckpt.get("prior_names")
                if ckpt_names is not None and list(ckpt_names) != list(cat.manifest["prior"]):
                    raise ValueError(
                        f"checkpoint prior_names {list(ckpt_names)} != catalogue prior {list(cat.manifest['prior'])}"
                    )
            store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
            store_ik14, store_key_rows, store_key, ext_keys = _load_store_key_lookup(
                store_dir, cat, roots=[art_dir, static_root]
            )
        elif cfg.stage1_kind == "bag":
            bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
            ckpt_paths = [art_dir / rel for rel in cfg.bag_ckpts] if cfg.bag_ckpts else [art_dir / "bag_model.pt"]
            loaded_bags: list[object] = []
            embedded_prior = None
            for cp in ckpt_paths:
                if not cp.is_file():
                    raise FileNotFoundError(f"missing bag checkpoint: {cp}")
                bm, _rec, bm_adds, bm_prior = bag_serve.load_bag_checkpoint(cp, load_dev)
                if bag_adduct_names is None:
                    bag_adduct_names = bm_adds
                elif bm_adds != bag_adduct_names:
                    raise ValueError(f"bag checkpoint {cp} adduct_names mismatch with {ckpt_paths[0]}")
                if embedded_prior is None and bm_prior is not None:
                    embedded_prior = bm_prior
                loaded_bags.append(bm)
            bag_models = tuple(loaded_bags)
            bag_model = bag_models[0]
            prior_json = art_dir / "prior_f0.json"
            for prior_name in ("prior_f0.json", "prior.json"):
                cand_prior = art_dir / prior_name
                if cand_prior.is_file():
                    bag_prior = json.loads(cand_prior.read_text(encoding="utf-8"))
                    break
            if bag_prior is None and art_dir.is_dir():
                extra_priors = sorted(p for p in art_dir.glob("prior*.json") if p.is_file())
                if len(extra_priors) == 1:
                    bag_prior = json.loads(extra_priors[0].read_text(encoding="utf-8"))
            if bag_prior is None and embedded_prior is not None:
                bag_prior = embedded_prior
            if cfg.alpha_prior != 0.0 and bag_prior is None:
                raise FileNotFoundError(
                    f"cfg.alpha_prior={cfg.alpha_prior} requires prior in {ckpt_paths[0]} or {prior_json}"
                )
            store_dir, cat_dir, fp_path, db_row_path, shard_root = bag_serve._resolve_assets(static_root, bundle)
            ident_path = _resolve_ident_path(store_dir, cat_dir, [art_dir, static_root])
            cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=fp_path, ident_path=ident_path)
            if cfg.alpha_prior != 0.0 and bag_prior is not None:
                if len(bag_prior["weight"]) != cat.prior.shape[1]:
                    raise ValueError(
                        f"bag prior weight dim {len(bag_prior['weight'])} != catalogue prior dim {cat.prior.shape[1]}"
                    )
                pr_names = bag_prior.get("prior_names")
                if pr_names is not None and list(pr_names) != list(cat.manifest["prior"]):
                    raise ValueError(
                        f"bag prior_names {list(pr_names)} != catalogue prior {list(cat.manifest['prior'])}"
                    )
            bag_mols = bag_serve.ShardMolecules(cat, db_row_path, shard_root)
            store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
            store_ik14, store_key_rows, store_key, ext_keys = _load_store_key_lookup(
                store_dir, cat, roots=[art_dir, static_root]
            )
        else:
            raise ValueError(f"unsupported stage1_kind: {cfg.stage1_kind!r}")

        isophys_model = None
        iso_models: tuple[object, ...] = ()
        isophys_analog_index = None
        if cfg.use_isophys:
            iso_paths = [art_dir / rel for rel in cfg.iso_ckpts] if cfg.iso_ckpts else [art_dir / "isophys.pt"]
            iso_score = importlib.import_module("casmi.models.isophys.score")
            loaded_isos: list[object] = []
            for ip in iso_paths:
                if not ip.is_file():
                    raise FileNotFoundError(f"cfg.use_isophys=True but missing artifact: {ip}")
                loaded_isos.append(iso_score.load_isophys_checkpoint(ip, load_dev, use_ema=True))
            iso_models = tuple(loaded_isos)
            isophys_model = iso_models[0]
            iso_an_npz = art_dir / "isophys_analog_idx.npz"
            iso_an_mmap = art_dir / "isophys_analog_idx.mmap"
            iso_an_target: Path | None = None
            if iso_an_npz.is_file() or (iso_an_mmap.is_dir() and (iso_an_mmap / "schema.txt").is_file()):
                iso_an_target = iso_an_npz
            else:
                iso_an_found = _find_optional_unique(
                    [static_root],
                    lambda p: (p.is_file() and p.name == "isophys_analog_idx.npz")
                    or (p.is_file() and p.name == "schema.txt" and p.parent.name == "isophys_analog_idx.mmap"),
                    "isophys_analog_idx",
                )
                if iso_an_found is not None:
                    iso_an_target = (
                        iso_an_found.parent.with_suffix(".npz")
                        if iso_an_found.name == "schema.txt"
                        else iso_an_found
                    )
            if iso_an_target is not None:
                iso_analog_mod = importlib.import_module("casmi.models.isophys.analog")
                isophys_analog_index = iso_analog_mod.AnalogIndex.load(iso_an_target)

        train_path: Path | None = None
        if cfg.use_c1_gate or cfg.use_analog:
            train_path = _find_unique(
                [art_dir, static_root],
                lambda p: p.is_file() and p.name == "train.parquet",
                "train.parquet",
            )

        c1_gate_model = None
        c1_lib = None
        has_c1_extlib = False
        if cfg.use_c1_gate:
            gate_path = art_dir / "c1_gate.json"
            if not gate_path.is_file():
                raise FileNotFoundError(f"cfg.use_c1_gate=True but missing artifact: {gate_path}")
            gate = c1_gate.C1Gate.load(gate_path)
            gate_updates: dict[str, float] = {}
            if cfg.c1_absent_floor is not None:
                gate_updates["absent_floor"] = float(cfg.c1_absent_floor)
            if cfg.c1_neural_temp is not None:
                gate_updates["neural_temp"] = float(cfg.c1_neural_temp)
            if cfg.c1_neural_rerank_w is not None:
                gate_updates["neural_rerank_w"] = float(cfg.c1_neural_rerank_w)
            c1_gate_model = replace(gate, **gate_updates) if gate_updates else gate
            if c1_gate_model.needs_neural_c1 and (cfg.stage1_kind != "bag" or not bag_models):
                raise ValueError("C1Gate v4 neural features require stage1_kind='bag' with at least one BagModel")
            assert train_path is not None
            ext_lib_dir: Path | None = None
            if cfg.use_c1_extlib:
                ext_lib_marker = _find_optional_unique(
                    [art_dir, static_root],
                    lambda p: p.is_file()
                    and p.name == "library.json"
                    and p.parent.name == "library_open_v2"
                    and (p.parent / "spectra.parquet").is_file()
                    and (p.parent / "structures.parquet").is_file(),
                    "C1 external library (library_open_v2)",
                )
                if ext_lib_marker is None:
                    ext_lib_marker = _find_unique(
                        [art_dir, static_root],
                        lambda p: p.is_file()
                        and p.name == "library.json"
                        and (p.parent / "spectra.parquet").is_file()
                        and (p.parent / "structures.parquet").is_file(),
                        "C1 external library (library.json + spectra.parquet + structures.parquet)",
                    )
                ext_lib_dir = ext_lib_marker.parent
            extra_ms2_parquets: list[Path] = []
            if cfg.use_c1_extlib and cfg.use_c1_massbank2026:
                mb26 = _find_optional_unique(
                    [art_dir],
                    lambda p: p.is_file() and p.name == "massbank_2026_11_netnew_ms2_hr.parquet",
                    "MassBank 2026 net-new HR MS2 parquet",
                )
                if mb26 is None:
                    mb26 = _find_optional_unique(
                        [static_root],
                        lambda p: p.is_file() and p.name == "massbank_2026_11_netnew_ms2_hr.parquet",
                        "MassBank 2026 net-new HR MS2 parquet",
                    )
                if mb26 is None:
                    for fallback_mb in (
                        static_root / "external/massbank_2026_11/massbank_2026_11_netnew_ms2_hr.parquet",
                        static_root / "raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet",
                    ):
                        if fallback_mb.is_file():
                            mb26 = fallback_mb
                            break
                if mb26 is not None:
                    extra_ms2_parquets.append(mb26)
            c1_lib = c1_gate.LibraryIndex(
                train_path,
                ext_lib_dir=ext_lib_dir,
                extra_ms2_parquets=extra_ms2_parquets or None,
            )
            if cfg.use_c1_extlib and getattr(c1_lib, "n_ext", 0) <= 0:
                raise ValueError("cfg.use_c1_extlib=True but external C1 library yielded 0 valid spectra")
            has_c1_extlib = bool(cfg.use_c1_extlib and getattr(c1_lib, "n_ext", 0) > 0)
        elif cfg.use_analog and cfg.hidden_electron_shift == "auto":
            assert train_path is not None
            c1_lib = c1_gate.LibraryIndex(train_path)

        analog_index = None
        has_analog_extlib = False
        if cfg.use_analog:
            analog_engine = importlib.import_module("casmi.pipeline.crossfit.analog_engine")
            assert train_path is not None
            ext_gnps_dir: Path | None = None
            ext_mb_path: Path | None = None
            ext_canon_cache: Path | None = None
            if cfg.use_analog_extlib:
                gnps_meta = _find_optional_unique(
                    [art_dir, static_root],
                    lambda p: p.is_file()
                    and p.name == "ext_meta.parquet"
                    and (p.parent / "ext_mz.npy").is_file()
                    and (p.parent / "ext_in.npy").is_file(),
                    "GNPS extlib (ext_meta.parquet + ext_mz.npy + ext_in.npy)",
                )
                if gnps_meta is not None:
                    ext_gnps_dir = gnps_meta.parent
                ext_mb_path = _find_optional_unique(
                    [art_dir, static_root],
                    _is_massbank_extlib_parquet,
                    "MassBank extlib (ext_massbank.parquet / spectra.parquet)",
                )
                if ext_gnps_dir is None and ext_mb_path is None:
                    raise FileNotFoundError(
                        f"cfg.use_analog_extlib=True but neither GNPS extlib (ext_meta.parquet + ext_mz.npy + ext_in.npy) "
                        f"nor MassBank extlib (ext_massbank.parquet / spectra.parquet) found under {[art_dir, static_root]}"
                    )
                ext_canon_cache = _find_optional_unique(
                    [art_dir, static_root],
                    lambda p: p.is_file() and p.name == "extlib_canon_keys_v1.parquet",
                    "extlib_canon_keys_v1.parquet",
                )
            analog_index = analog_engine.AnalogIndex(
                train_path,
                device=str(device),
                ext_gnps_dir=ext_gnps_dir,
                ext_mb_path=ext_mb_path,
                ext_canon_cache=ext_canon_cache,
                write_ext_canon_cache=False,
                offload_coo=bool(cfg.analog_offload_coo or stage_gpu),
                use_own_map=False,
            )
            if not getattr(analog_index, "own_map", None) and not (c1_lib is not None and getattr(c1_lib, "ik14_to_canon", None)):
                st_cand: Path | None = None
                for base_d in (art_dir, static_root):
                    for rel_p in ("library_open_v2/structures.parquet", "corpus/structures.parquet"):
                        cand_p = base_d / rel_p
                        if cand_p.is_file():
                            st_cand = cand_p
                            break
                    if st_cand is not None:
                        break
                if st_cand is None:
                    def_tr = ROOT / "data/raw/competition/train.parquet"
                    def_st = ROOT / "data/corpus/structures.parquet"
                    if def_st.is_file() and def_tr.is_file():
                        try:
                            if Path(train_path).resolve() == def_tr.resolve():
                                st_cand = def_st
                        except OSError:
                            pass
                if st_cand is not None:
                    analog_index.own_map = c1_gate._load_structures_canon_map(st_cand)
            if cfg.use_analog_extlib and getattr(analog_index, "n_ext_reps", 0) <= 0:
                raise ValueError("cfg.use_analog_extlib=True but external libraries yielded 0 valid spectra")
            has_analog_extlib = bool(cfg.use_analog_extlib and getattr(analog_index, "n_ext_reps", 0) > 0)

        c3_mode = cfg.effective_c3_mode()
        c3_interleave = cfg.effective_c3_interleave()
        c3_candidates = None
        c3_params = replace(c3_gate.DEFAULT_SPLICE_PARAMS, interleave_cap=int(cfg.c3_max_inject))
        c3_bayesian_params = c3_gate.DEFAULT_BAYESIAN_INTERLEAVE
        c3_bayesian_params_custom = False
        if c3_mode != "off":
            if c3_mode == "static":
                c3_candidates = _load_c3_candidates(art_dir)
            c3_params_path = art_dir / "c3_gate.json"
            if c3_params_path.is_file():
                p_dict = json.loads(c3_params_path.read_text(encoding="utf-8"))
                if not isinstance(p_dict, dict):
                    raise ValueError(f"c3_gate.json must be a JSON object, got {type(p_dict).__name__}")
                if c3_interleave == "bayesian":
                    bayes_keys = set(c3_gate.BayesianInterleaveParams.__dataclass_fields__.keys())
                    unknown = sorted(set(p_dict.keys()) - bayes_keys)
                    if unknown:
                        raise ValueError(
                            f"c3_gate.json incompatible with c3_interleave='bayesian': unknown fields {unknown}"
                        )
                    c3_bayesian_params = c3_gate.BayesianInterleaveParams(**p_dict)
                    c3_bayesian_params_custom = True
                else:
                    splice_keys = set(c3_gate.PostFusionSpliceParams.__dataclass_fields__.keys())
                    unknown = sorted(set(p_dict.keys()) - splice_keys)
                    if unknown:
                        raise ValueError(
                            f"c3_gate.json incompatible with c3_interleave='splice': unknown fields {unknown}"
                        )
                    c3_params = replace(c3_gate.PostFusionSpliceParams(**p_dict), interleave_cap=int(cfg.c3_max_inject))
            elif c3_interleave == "bayesian":
                c3_bayesian_params = _scale_bayesian_for_cfg(
                    c3_gate.DEFAULT_BAYESIAN_INTERLEAVE, cfg, c1_gate_model
                )

        c3_writer_model = None
        c3_writer_extra_fn = None
        if c3_mode == "online" and cfg.c3_writer_ckpt:
            writer_path: Path | None = None
            if cfg.c3_writer_ckpt == "auto":
                cand_wp = art_dir / "c3_writer.pt"
                if cand_wp.is_file():
                    writer_path = cand_wp
            else:
                wp_in = Path(cfg.c3_writer_ckpt)
                writer_path = wp_in if wp_in.is_absolute() else (art_dir / wp_in)
                if not writer_path.is_file():
                    raise FileNotFoundError(f"cfg.c3_writer_ckpt={cfg.c3_writer_ckpt!r} not found: {writer_path}")
            if writer_path is not None:
                writer_decode = importlib.import_module("casmi.models.writer.decode")
                c3_writer_model, writer_vocab, writer_saved = writer_decode.load_writer_checkpoint(
                    writer_path, device=load_dev
                )
                writer_adduct_vocab = _resolve_writer_adduct_vocab(
                    c3_writer_model, writer_saved, bag_adduct_names, isophys_model, adduct_vocab
                )
                writer_recipe = writer_saved.get("recipe") if isinstance(writer_saved, dict) else None
                writer_trained_db = (
                    bool(writer_recipe.get("use_synth", False) or writer_recipe.get("use_struct_nbrs", False))
                    if isinstance(writer_recipe, dict)
                    else False
                )
                provider = writer_decode.WriterCandidateProvider(
                    c3_writer_model,
                    writer_vocab,
                    writer_adduct_vocab,
                    preset=cfg.c3_writer_preset,
                    total_draws=cfg.c3_writer_draws,
                    temp_scale=cfg.c3_writer_temp,
                    max_candidates=cfg.c3_writer_top_k,
                    use_compile=False,
                    use_cuda_graph=True,
                    trained_db=writer_trained_db,
                )
                writer_analog_lookup = (
                    _build_writer_analog_lookup(analog_index, writer_adduct_vocab)
                    if analog_index is not None
                    else None
                )
                raw_writer_extra_fn = writer_decode.make_extra_candidates_fn(
                    provider,
                    analog_lookup=writer_analog_lookup,
                    max_formulas=cfg.c3_writer_max_formulas,
                    max_candidates=cfg.c3_writer_top_k,
                )
                c3_writer_extra_fn = _wrap_writer_cuda_graph_fallback(raw_writer_extra_fn, provider, device)

        s2v6_model: object | None = None
        if cfg.s2v6_ckpt:
            s2_in = Path(cfg.s2v6_ckpt)
            s2_path = s2_in if s2_in.is_absolute() else (art_dir / s2_in)
            if not s2_path.is_file():
                s2_alt = static_root / s2_in
                if s2_alt.is_file():
                    s2_path = s2_alt
            if not s2_path.is_file():
                raise FileNotFoundError(f"cfg.s2v6_ckpt={cfg.s2v6_ckpt!r} not found: {s2_path}")
            s2_serve = importlib.import_module("casmi.models.s2v6.serve")
            s2v6_model, _ = s2_serve.load_s2v6_checkpoint(s2_path, load_dev, use_ema=True)

        assets_obj = cls(
            device=device,
            stage1_kind=cfg.stage1_kind,
            cat=cat,
            store_smi=store_smi,
            ext_smi=ext_smi,
            crossfit_model=crossfit_model,
            crossfit_prior=crossfit_prior,
            adduct_vocab=adduct_vocab,
            bag_model=bag_model,
            bag_models=bag_models,
            bag_adduct_names=bag_adduct_names,
            bag_prior=bag_prior,
            bag_mols=bag_mols,
            isophys_model=isophys_model,
            iso_models=iso_models,
            isophys_analog_index=isophys_analog_index,
            c1_gate_model=c1_gate_model,
            c1_lib=c1_lib,
            has_c1_extlib=has_c1_extlib,
            analog_index=analog_index,
            has_analog_extlib=has_analog_extlib,
            c3_candidates=c3_candidates,
            c3_params=c3_params,
            c3_bayesian_params=c3_bayesian_params,
            c3_bayesian_params_custom=c3_bayesian_params_custom,
            c3_writer_model=c3_writer_model,
            s2v6_model=s2v6_model,
            store_ik14=store_ik14,
            store_key_rows=store_key_rows,
            store_key=store_key,
            ext_keys=ext_keys,
        )
        if c3_mode == "online":
            c3_online = importlib.import_module("casmi.pipeline.crossfit.c3_online")
            vocab_p, bank_p = c3_online.resolve_c3_vocab_paths([art_dir, static_root], cfg.c3_vocab_dir)
            assets_obj.c3_online_engine = c3_online.OnlineC3Engine(
                assets_obj,
                vocab_path=vocab_p,
                bank_path=bank_p,
                gate_c1_max=cfg.c3_gate_c1_max,
                gate_iso_max=cfg.c3_gate_iso_max,
                gate_ll_gen_max=cfg.c3_gate_ll_gen_max,
                gate_iso_metric=cfg.c3_gate_iso_metric,
                max_iso_cands=cfg.c3_max_iso_cands,
                extra_candidates_fn=c3_writer_extra_fn,
                extra_candidates_model=c3_writer_model,
            )
        return assets_obj


def _scale_bayesian_for_cfg(
    base: c3_gate.BayesianInterleaveParams,
    cfg: PipelineConfig,
    c1_gate_model: object | None,
) -> c3_gate.BayesianInterleaveParams:
    eff_w_iso = float(cfg.w_iso) if cfg.use_isophys else 0.0
    is_anchor4 = eff_w_iso == 4.0 or (eff_w_iso == 0.0 and float(cfg.w_bag) == 1.0)
    nt_val = (
        float(c1_gate_model.neural_temp)
        if (cfg.use_c1_gate and c1_gate_model is not None and not is_anchor4)
        else None
    )
    return c3_gate.scale_bayesian_params(
        base,
        w_bag=cfg.w_bag,
        w_iso=eff_w_iso,
        w_an=cfg.w_an,
        alpha_prior=cfg.alpha_prior,
        neural_temp=nt_val,
    )


def _resolve_bayesian_params(
    assets: InferenceAssets,
    cfg: PipelineConfig,
) -> c3_gate.BayesianInterleaveParams:
    if assets.c3_bayesian_params_custom is True:
        return assets.c3_bayesian_params
    if assets.c3_bayesian_params_custom is None and assets.c3_bayesian_params != c3_gate.DEFAULT_BAYESIAN_INTERLEAVE:
        return assets.c3_bayesian_params
    return _scale_bayesian_for_cfg(c3_gate.DEFAULT_BAYESIAN_INTERLEAVE, cfg, assets.c1_gate_model)


def _get_analog_mk_aliases(assets: InferenceAssets) -> dict[str, set[str]]:
    if assets.analog_mk_aliases is not None:
        return assets.analog_mk_aliases
    an_idx = assets.analog_index
    if an_idx is None:
        assets.analog_mk_aliases = {}
        return assets.analog_mk_aliases

    by_canon: dict[str, set[str]] = {}

    def _add_pair(canon_k: str, raw_k: str) -> None:
        if canon_k and raw_k and canon_k != raw_k:
            grp = by_canon.setdefault(canon_k, {canon_k})
            grp.add(raw_k)

    by_pol = getattr(an_idx, "by_pol", None)
    has_by_pol = False
    if isinstance(by_pol, dict) and by_pol:
        for pidx in by_pol.values():
            ks = getattr(pidx, "keys", None)
            iks = getattr(pidx, "ik14s", None)
            if ks is None or iks is None or len(ks) == 0:
                continue
            has_by_pol = True
            ks_l = ks.tolist() if isinstance(ks, np.ndarray) else ks
            iks_l = iks.tolist() if isinstance(iks, np.ndarray) else iks
            for k, ik in zip(ks_l, iks_l, strict=True):
                if k != ik and k and ik:
                    _add_pair(str(k), str(ik))

    own_map = getattr(an_idx, "own_map", None)
    has_own_map = bool(isinstance(own_map, dict) and own_map)
    if has_own_map:
        for raw_ik, ck in own_map.items():
            if ck != raw_ik and ck and raw_ik:
                _add_pair(str(ck), str(raw_ik))

    c1_canon = getattr(assets.c1_lib, "ik14_to_canon", None)
    has_c1_canon = bool(isinstance(c1_canon, dict) and c1_canon)
    if has_c1_canon:
        for raw_ik, ck in c1_canon.items():
            if ck != raw_ik and ck and raw_ik:
                _add_pair(str(ck), str(raw_ik))

    keys_already_canon = bool(getattr(an_idx, "use_own_map", True)) or has_own_map or has_c1_canon
    if not has_by_pol or not keys_already_canon:
        ref_smiles_map: dict[str, str] = getattr(an_idx, "ref_smiles", {})
        items = [(str(rk), str(rs)) for rk, rs in ref_smiles_map.items() if rs]
        if len(items) <= 10_000:
            for rkey, rsmi in items:
                mk = _cached_metric_key(rsmi)
                if mk and mk != rkey:
                    _add_pair(mk, rkey)
        else:
            smis = [rs for _, rs in items]
            mk_map = _batch_metric_keys(smis, workers=shard_workers(8))
            for rkey, rsmi in items:
                mk = mk_map.get(rsmi, "")
                if mk and mk != rkey:
                    _add_pair(mk, rkey)

    aliases: dict[str, set[str]] = {}
    for grp in by_canon.values():
        if len(grp) <= 1:
            continue
        for member in grp:
            others = grp - {member}
            if others:
                aliases.setdefault(member, set()).update(others)

    assets.analog_mk_aliases = aliases
    return aliases


def _empty_c3_oof_row(mid: str) -> dict[str, object]:
    return {
        "molecule_id": str(mid),
        "cat_keys": [],
        "cat_scores": [],
        "cat_iso": [],
        "cat_iso_ll_gen": [],
        "cat_iso_bilat": [],
        "cat_iso_slate": [],
        "cat_iso_explained": [],
        "cat_s1": [],
        "cat_cross": [],
        "cat_prior": [],
        "cat_an": [],
        "cat_an_tan": [],
        "cat_top1_ll_gen": None,
        "cat_top1_prior": 0.0,
        "cat_anchor_iso_joint": None,
        "cat_anchor_ll_gen": None,
        "c1_prob": 0.0,
        "c1_hits_json": "[]",
        "has_iso": False,
        "gen_cands": "[]",
    }


def _build_c3_oof_row(
    mid: str,
    cat_keys: list[str],
    sc: np.ndarray,
    cand_s1_i: np.ndarray,
    cand_cross_i: np.ndarray,
    cand_prior_i: np.ndarray,
    cand_iso_i: np.ndarray,
    cand_iso_gen_i: np.ndarray,
    cand_an_i: np.ndarray,
    *,
    has_iso_i: bool,
    has_an_i: bool,
    c3_cat_ll_gen_mid: float | None,
    c1_prob: float,
    ghits: list[dict] | None,
    c1_hit_probs: list[float] | None,
    c1_top_lib: int,
    gen_cands: list[dict] | None,
    use_bayesian: bool,
    b_params: c3_gate.BayesianInterleaveParams,
    c3_params: c3_gate.PostFusionSpliceParams,
    c3_splice_score: float | None,
    top_k: int = _C3_OOF_CAT_TOPK,
    cand_iso_ll_gen_i: np.ndarray | None = None,
    cand_iso_bilat_i: np.ndarray | None = None,
    cand_iso_slate_i: np.ndarray | None = None,
    cand_iso_explained_i: np.ndarray | None = None,
    cand_an_tan_i: np.ndarray | None = None,
) -> dict[str, object]:
    n_c = len(cat_keys)
    cat_best_by_k: dict[str, tuple[float, int]] = {}
    for idx_c in range(n_c):
        ck_c = cat_keys[idx_c]
        if not ck_c:
            continue
        sc_c = _safe_float(sc[idx_c], 0.0)
        prev_c = cat_best_by_k.get(ck_c)
        if prev_c is None or sc_c > prev_c[0]:
            cat_best_by_k[ck_c] = (sc_c, idx_c)
    if cat_best_by_k:
        ks_all = list(cat_best_by_k.keys())
        ss_all = np.array([cat_best_by_k[k][0] for k in ks_all], dtype=np.float64)
        ord_k = np.argsort(-ss_all, kind="stable")[:top_k]
        oof_cat_keys: list[str] = []
        oof_cat_scores: list[float] = []
        oof_cat_iso: list[float] = []
        oof_cat_iso_ll_gen: list[float] = []
        oof_cat_iso_bilat: list[float] = []
        oof_cat_iso_slate: list[float] = []
        oof_cat_iso_explained: list[float] = []
        oof_cat_s1: list[float] = []
        oof_cat_cross: list[float] = []
        oof_cat_prior: list[float] = []
        oof_cat_an: list[float] = []
        oof_cat_an_tan: list[float] = []
        has_s1_i = len(cand_s1_i) == n_c
        has_cr_i = len(cand_cross_i) == n_c
        has_pr_i = len(cand_prior_i) == n_c
        has_ll_i = has_iso_i and cand_iso_ll_gen_i is not None and len(cand_iso_ll_gen_i) == n_c
        has_bil_i = has_iso_i and cand_iso_bilat_i is not None and len(cand_iso_bilat_i) == n_c
        has_sl_i = has_iso_i and cand_iso_slate_i is not None and len(cand_iso_slate_i) == n_c
        has_exp_i = has_iso_i and cand_iso_explained_i is not None and len(cand_iso_explained_i) == n_c
        has_tan_i = has_an_i and cand_an_tan_i is not None and len(cand_an_tan_i) == n_c
        for p in ord_k.tolist():
            k_p = ks_all[p]
            orig_idx = cat_best_by_k[k_p][1]
            oof_cat_keys.append(k_p)
            oof_cat_scores.append(cat_best_by_k[k_p][0])
            oof_cat_iso.append(_safe_float(cand_iso_i[orig_idx], 0.0) if has_iso_i else 0.0)
            oof_cat_iso_ll_gen.append(
                _safe_float(cand_iso_ll_gen_i[orig_idx], 0.0) if (has_ll_i and cand_iso_ll_gen_i is not None) else 0.0
            )
            oof_cat_iso_bilat.append(
                _safe_float(cand_iso_bilat_i[orig_idx], 0.0) if (has_bil_i and cand_iso_bilat_i is not None) else 0.0
            )
            oof_cat_iso_slate.append(
                _safe_float(cand_iso_slate_i[orig_idx], 0.0) if (has_sl_i and cand_iso_slate_i is not None) else 0.0
            )
            oof_cat_iso_explained.append(
                _safe_float(cand_iso_explained_i[orig_idx], 0.0)
                if (has_exp_i and cand_iso_explained_i is not None)
                else 0.0
            )
            oof_cat_s1.append(_safe_float(cand_s1_i[orig_idx], 0.0) if has_s1_i else 0.0)
            oof_cat_cross.append(_safe_float(cand_cross_i[orig_idx], 0.0) if has_cr_i else 0.0)
            oof_cat_prior.append(_safe_float(cand_prior_i[orig_idx], 0.0) if has_pr_i else 0.0)
            oof_cat_an.append(_safe_float(cand_an_i[orig_idx], 0.0) if has_an_i else 0.0)
            oof_cat_an_tan.append(
                _safe_float(cand_an_tan_i[orig_idx], 0.0) if (has_tan_i and cand_an_tan_i is not None) else 0.0
            )
    else:
        oof_cat_keys = []
        oof_cat_scores = []
        oof_cat_iso = []
        oof_cat_iso_ll_gen = []
        oof_cat_iso_bilat = []
        oof_cat_iso_slate = []
        oof_cat_iso_explained = []
        oof_cat_s1 = []
        oof_cat_cross = []
        oof_cat_prior = []
        oof_cat_an = []
        oof_cat_an_tan = []

    top_cat_idx = int(np.argmax(sc)) if n_c > 0 else -1
    cat_top1_prior = (
        _safe_float(cand_prior_i[top_cat_idx], 0.0)
        if (top_cat_idx >= 0 and len(cand_prior_i) == n_c)
        else 0.0
    )
    cat_top1_ll_gen: float | None = (
        float(c3_cat_ll_gen_mid)
        if (c3_cat_ll_gen_mid is not None and math.isfinite(float(c3_cat_ll_gen_mid)))
        else None
    )
    if (
        cat_top1_ll_gen is None
        and top_cat_idx >= 0
        and has_iso_i
        and len(cand_iso_gen_i) == n_c
    ):
        lg_c = float(cand_iso_gen_i[top_cat_idx])
        if math.isfinite(lg_c):
            cat_top1_ll_gen = lg_c

    cat_anchor_iso_joint: float | None = None
    cat_anchor_ll_gen: float | None = None
    oof_gen_cands: list[dict[str, object]] = []
    valid_gen_iso = False
    if gen_cands:
        w_pms3_sp = float(getattr(c3_params, "w_pms3_rank", 0.0))
        w_prior_sp = float(getattr(c3_params, "w_prior_rank", 0.0))
        for gc in gen_cands:
            if cat_anchor_iso_joint is None and gc.get("cat_anchor_iso_joint") is not None:
                anc_v = _safe_float(gc.get("cat_anchor_iso_joint"), float("nan"))
                if math.isfinite(anc_v):
                    cat_anchor_iso_joint = anc_v
            if cat_anchor_ll_gen is None:
                raw_anc_lg = gc.get("cat_anchor_ll_gen_joint")
                if raw_anc_lg is None:
                    raw_anc_lg = gc.get("cat_anchor_ll_gen")
                if raw_anc_lg is not None:
                    anc_lg = _safe_float(raw_anc_lg, float("nan"))
                    if math.isfinite(anc_lg):
                        cat_anchor_ll_gen = anc_lg
            gsmi = str(gc.get("smiles") or "")
            if not gsmi:
                continue
            gk = str(gc.get("key") or "") or _cached_metric_key(gsmi)
            s1_v = _safe_float(gc.get("s1"), 0.0)
            cr_v = _safe_float(gc.get("cross"), 0.0)
            isok_v = bool(gc.get("iso_valid", True))
            iso_v = _safe_float(gc.get("iso"), 0.0) if isok_v else 0.0
            lg_raw = gc.get("ll_gen")
            lg_v = _safe_float(lg_raw, float("nan")) if (isok_v and lg_raw is not None) else float("nan")
            an_v = _safe_float(gc.get("an"), 0.0)
            pms3_v = _safe_float(gc.get("pms3"), 0.0)
            pr_v = _safe_float(gc.get("prior"), 0.0)
            if c3_splice_score is not None:
                if use_bayesian:
                    w_iso_chk = b_params.w_iso_rank if (has_iso_i and isok_v) else 0.0
                    rank_sc = (
                        b_params.w_s1_rank * s1_v
                        + b_params.w_cross_rank * cr_v
                        + w_iso_chk * iso_v
                        + b_params.w_an_rank * an_v
                        + b_params.w_pms3_rank * pms3_v
                        + b_params.w_prior_rank * pr_v
                    )
                else:
                    rank_sc = (
                        s1_v
                        + c3_params.w_cross_rank * cr_v
                        + c3_params.w_iso_rank * iso_v
                        + c3_params.w_an_rank * an_v
                        + w_pms3_sp * pms3_v
                        + w_prior_sp * pr_v
                    )
                if rank_sc < c3_splice_score:
                    continue
            if isok_v and math.isfinite(iso_v):
                valid_gen_iso = True
            oof_gen_cands.append(
                {
                    "key": gk,
                    "s1": s1_v,
                    "cross": cr_v,
                    "iso": iso_v,
                    "ll_gen": lg_v if math.isfinite(lg_v) else None,
                    "an": an_v,
                    "pms3": pms3_v,
                    "prior": pr_v,
                    "iso_valid": isok_v,
                }
            )
    oof_has_iso = bool(has_iso_i and valid_gen_iso) if oof_gen_cands else bool(has_iso_i)

    c1_hits_summary: list[dict[str, object]] = []
    if ghits:
        for h_idx, h in enumerate(ghits[:c1_top_lib]):
            smi_h = str(h.get("smiles") or "")
            key_h = str(h.get("key") or "") or (_cached_metric_key(smi_h) if smi_h else "")
            prob_h = (
                _safe_float(c1_hit_probs[h_idx], 0.0)
                if (c1_hit_probs is not None and h_idx < len(c1_hit_probs))
                else 0.0
            )
            c1_hits_summary.append(
                {
                    "key": key_h,
                    "s1": _safe_float(h.get("s1"), 0.0),
                    "s_noprec": _safe_float(h.get("s_noprec"), 0.0),
                    "modcos_nl": _safe_float(h.get("modcos_nl"), 0.0),
                    "rank_score": _safe_float(h.get("rank_score"), 0.0),
                    "prob": prob_h,
                }
            )

    return {
        "molecule_id": str(mid),
        "cat_keys": oof_cat_keys,
        "cat_scores": oof_cat_scores,
        "cat_iso": oof_cat_iso,
        "cat_iso_ll_gen": oof_cat_iso_ll_gen,
        "cat_iso_bilat": oof_cat_iso_bilat,
        "cat_iso_slate": oof_cat_iso_slate,
        "cat_iso_explained": oof_cat_iso_explained,
        "cat_s1": oof_cat_s1,
        "cat_cross": oof_cat_cross,
        "cat_prior": oof_cat_prior,
        "cat_an": oof_cat_an,
        "cat_an_tan": oof_cat_an_tan,
        "cat_top1_ll_gen": cat_top1_ll_gen,
        "cat_top1_prior": cat_top1_prior,
        "cat_anchor_iso_joint": cat_anchor_iso_joint,
        "cat_anchor_ll_gen": cat_anchor_ll_gen,
        "c1_prob": _safe_float(c1_prob, 0.0),
        "c1_hits_json": json.dumps(c1_hits_summary, allow_nan=False, separators=(",", ":")),
        "has_iso": oof_has_iso,
        "gen_cands": json.dumps(oof_gen_cands, allow_nan=False, separators=(",", ":")),
    }


def predict_dataframe(
    df: pl.DataFrame,
    assets: InferenceAssets,
    cfg: PipelineConfig,
    *,
    mask: ReferenceMask | None = None,
    strict: bool = False,
    return_intermediates: bool = False,
    return_c3_oof: bool = False,
    return_s2_pack: bool = False,
    release_transient_assets: bool | None = None,
    keep_present_keys_by_mid: dict[str, str] | None = None,
) -> PredictionResult:
    t0 = time.perf_counter()
    eff_release_transient = (mask is None) if release_transient_assets is None else bool(release_transient_assets)
    if assets.stage1_kind != cfg.stage1_kind:
        raise ValueError(f"assets.stage1_kind={assets.stage1_kind!r} != cfg.stage1_kind={cfg.stage1_kind!r}")
    bag_models = assets.effective_bag_models()
    iso_models = assets.effective_iso_models()
    if cfg.use_isophys and not iso_models:
        raise ValueError("cfg.use_isophys=True but assets.isophys_model is None")
    if cfg.use_c1_gate and (assets.c1_gate_model is None or assets.c1_lib is None):
        raise ValueError("cfg.use_c1_gate=True but assets.c1_gate_model or assets.c1_lib is None")
    if (
        cfg.use_c1_gate
        and assets.c1_gate_model is not None
        and assets.c1_gate_model.needs_neural_c1
        and (cfg.stage1_kind != "bag" or not bag_models)
    ):
        raise ValueError("C1Gate v4 neural features require stage1_kind='bag' with at least one BagModel")
    if cfg.use_c1_gate and cfg.use_c1_extlib and not assets.has_c1_extlib:
        raise ValueError("cfg.use_c1_extlib=True but assets.has_c1_extlib is False")
    if cfg.use_analog and assets.analog_index is None:
        raise ValueError("cfg.use_analog=True but assets.analog_index is None")
    if cfg.use_analog and cfg.use_analog_extlib and not assets.has_analog_extlib:
        raise ValueError("cfg.use_analog_extlib=True but assets.has_analog_extlib is False")
    c3_mode = cfg.effective_c3_mode()
    c3_interleave = cfg.effective_c3_interleave()
    if c3_mode == "static" and assets.c3_candidates is None:
        raise ValueError("c3_mode='static' requires assets.c3_candidates")
    if c3_mode == "online" and assets.c3_online_engine is None:
        raise ValueError("c3_mode='online' requires assets.c3_online_engine")

    has_c3_flag = bool(
        (c3_mode == "static" and assets.c3_candidates is not None)
        or (c3_mode == "online" and assets.c3_online_engine is not None)
    )
    device = assets.device
    stage_gpu = _should_stage_gpu(cfg, device)
    eff_iso_pair_budget = _effective_iso_pair_budget(cfg, device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    resolved_amp_dtype = resolve_amp_dtype(device)
    amp_report = "float32" if device.type != "cuda" else str(resolved_amp_dtype).removeprefix("torch.")

    if df.height == 0:
        _shift_mask, shift_by_inst, shift_support_by_inst = _resolve_electron_shift_mask_with_support(
            cfg.hidden_electron_shift,
            df,
            assets.c1_lib,
            tol_ppm=cfg.c1_tol_ppm,
            centroid_da=cfg.c1_centroid_da,
        )
        resolved_shift_flag = bool(cfg.hidden_electron_shift in ("true", "on"))
        peak_alloc_mb, peak_resv_mb = _cuda_peak_mem_mb(device)
        report = {
            "schema": cfg.schema,
            "stage1_kind": cfg.stage1_kind,
            "n_queries": 0,
            "n_fallbacks": 0,
            "fallback_rate": 0.0,
            "deadline_degraded_queries": 0,
            "has_isophys": bool(cfg.use_isophys and iso_models),
            "has_isophys_analog": bool(cfg.use_isophys and iso_models and assets.isophys_analog_index is not None),
            "used_isophys_analog": False,
            "n_bag_models": len(bag_models) if cfg.stage1_kind == "bag" else 0,
            "n_iso_models": len(iso_models) if cfg.use_isophys else 0,
            "has_c3_writer": bool(c3_mode == "online" and assets.c3_writer_model is not None),
            "ppm": float(cfg.ppm),
            "ppm_fallback": float(cfg.ppm_fallback),
            "iso_skipped_deadline": False,
            "iso_partial_deadline_queries": 0,
            "has_c1_gate": bool(cfg.use_c1_gate and assets.c1_gate_model is not None),
            "has_c1_neural": bool(
                cfg.use_c1_gate and assets.c1_gate_model is not None and assets.c1_gate_model.needs_neural_c1
            ),
            "has_c1_extlib": bool(
                cfg.use_c1_gate and cfg.use_c1_extlib and assets.c1_lib is not None and assets.has_c1_extlib
            ),
            "has_c1_massbank2026": bool(assets.c1_lib is not None and getattr(assets.c1_lib, "n_extra", 0) > 0),
            "c1_n_extra": int(getattr(assets.c1_lib, "n_extra", 0)) if assets.c1_lib is not None else 0,
            "has_analog": bool(cfg.use_analog and assets.analog_index is not None),
            "has_analog_extlib": bool(
                cfg.use_analog and cfg.use_analog_extlib and assets.analog_index is not None and assets.has_analog_extlib
            ),
            "has_c3": has_c3_flag,
            "c3_mode": c3_mode,
            "c3_interleave": c3_interleave,
            "staged_gpu_models": stage_gpu,
            "masked_spectral_ext_rows": 0,
            "effective_iso_pair_budget": eff_iso_pair_budget,
            "peak_cuda_allocated_mb": peak_alloc_mb,
            "peak_cuda_reserved_mb": peak_resv_mb,
            "resolved_electron_shift": resolved_shift_flag,
            "electron_shift_by_instrument": dict(shift_by_inst),
            "electron_shift_support_by_instrument": dict(shift_support_by_inst),
            "amp_dtype": amp_report,
            "force_fp16": casmi_device.force_fp16(),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "rss_mb": rss_stats_mb(),
            "cuda_peak_alloc_mb": 0.0,
            "cuda_peak_reserved_mb": 0.0,
            "errors": [],
            "device": str(device),
        }
        return PredictionResult(
            ranked_smiles={},
            ranked_keys={},
            report=report,
            intermediates={} if return_intermediates else None,
            c3_oof_rows=[] if return_c3_oof else None,
        )

    if df["molecule_id"].null_count() > 0:
        raise ValueError("input dataframe contains null molecule_id")
    mids_col = df["molecule_id"].cast(pl.String).to_list()
    by_mol: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids_col):
        by_mol.setdefault(mid, []).append(idx)
    mol_ids = list(by_mol.keys())
    scan_groups = [by_mol[m] for m in mol_ids]
    sel_cols = _extract_scan_selection_cols(df)
    selected_groups = [_select_bag_scans(df, grp, cfg.max_scans, _cols=sel_cols) for grp in scan_groups]
    eff_iso_max_scans = cfg.effective_iso_max_scans()
    iso_selected_groups = (
        selected_groups
        if eff_iso_max_scans == cfg.max_scans
        else [_select_bag_scans(df, grp, eff_iso_max_scans, _cols=sel_cols) for grp in scan_groups]
    )
    n_mols = len(mol_ids)

    shared_peaks = getattr(assets.c1_lib, "_peaks_cache", None) if assets.c1_lib is not None else None
    own_peaks_cache = shared_peaks is None
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | c1_gate._PeakStore = (
        (c1_gate._PeakStore(assets.c1_lib.n) if assets.c1_lib is not None else {})
        if own_peaks_cache
        else shared_peaks
    )
    if (
        own_peaks_cache
        and cfg.use_c1_gate
        and assets.c1_gate_model is not None
        and assets.c1_lib is not None
        and isinstance(cfg.hidden_electron_shift, str)
        and cfg.hidden_electron_shift.strip().lower() == "auto"
    ):
        cand_fn = getattr(assets.c1_lib, "candidate_rows_for_df", None)
        if callable(cand_fn):
            pre_need = cand_fn(
                df,
                removed_rows=mask.removed_rows if mask is not None else None,
                removed_keys=mask.removed_keys if mask is not None else None,
                include_electron_shift=True,
            )
            if pre_need:
                assets.c1_lib.load_peaks(pre_need, peaks_cache)
    resolved_shift, shift_by_inst, shift_support_by_inst = _resolve_electron_shift_mask_with_support(
        cfg.hidden_electron_shift,
        df,
        assets.c1_lib,
        removed_rows=mask.removed_rows if mask is not None else None,
        removed_keys=mask.removed_keys if mask is not None else None,
        per_mol_removed_keys=mask.per_mol_removed_keys if mask is not None else None,
        peaks_cache=peaks_cache,
        tol_ppm=cfg.c1_tol_ppm,
        centroid_da=cfg.c1_centroid_da,
    )

    eff_w_cross_post = cfg.effective_w_cross_post()
    need_s2 = bool(return_s2_pack or (assets.s2v6_model is not None and cfg.s2v6_ckpt))
    cand_smis: list[list[str]] = [[] for _ in range(n_mols)]
    cand_keys: list[list[str]] = [[] for _ in range(n_mols)]
    cand_ext_ids: list[np.ndarray | None] = [None] * n_mols
    cand_cat_rows: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_mols)]
    cand_bag_rich: list[dict[str, np.ndarray] | None] = [None] * n_mols
    cand_s1: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_cross: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_prior: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso_gen: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso_valid: list[np.ndarray] = [np.zeros(0, dtype=np.bool_) for _ in range(n_mols)]
    cand_iso_ll_gen: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso_bilat: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso_slate: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_iso_explained: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_an: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    cand_an_tan: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(n_mols)]
    query_mass: list[float] = [float("nan")] * n_mols
    bag_spectra_ref: object | None = None
    bag_scans_by_mid: dict[str, np.ndarray] | None = None
    raw_bags_by_idx: dict[int, list[dict]] = {}
    degraded_flags = [False] * n_mols
    error_msgs: dict[int, str] = {}
    errors: list[str] = []
    c1_is_v3 = bool(assets.c1_gate_model is not None and assets.c1_gate_model.is_v3)
    c1_needs_neural = bool(
        cfg.use_c1_gate
        and assets.c1_gate_model is not None
        and assets.c1_gate_model.needs_neural_c1
    )
    eff_c1_neural_rerank_w = (
        float(cfg.c1_neural_rerank_w)
        if cfg.c1_neural_rerank_w is not None
        else (float(assets.c1_gate_model.neural_rerank_w) if assets.c1_gate_model is not None else 0.0)
    )
    c1_rank_mode = "v2" if c1_is_v3 else "v1"
    c1_top_lib = (
        int(cfg.c1_top_lib_hits)
        if cfg.c1_top_lib_hits is not None
        else (8 if c1_is_v3 else 3)
    )
    c1_inject = (
        bool(cfg.c1_inject_in_slate)
        if cfg.c1_inject_in_slate is not None
        else c1_is_v3
    )
    c1_hits_map: dict[str, list[dict]] = {}
    if cfg.use_c1_gate and assets.c1_gate_model is not None and assets.c1_lib is not None:
        if c1_rank_mode == "v1":
            c1_hits_map = _search_c1_masked(
                df,
                assets.c1_lib,
                cfg,
                mask,
                resolved_shift,
                peaks_cache,
            )
        else:
            c1_hits_map = _search_c1_masked(
                df,
                assets.c1_lib,
                cfg,
                mask,
                resolved_shift,
                peaks_cache,
                rank_mode=c1_rank_mode,
            )
    if not c1_needs_neural and own_peaks_cache:
        peaks_cache.clear()

    spec_ext_map, spec_ext_row_keys = (
        _build_spectral_ext_index(assets.cat) if mask is not None else ({}, {})
    )
    mask_rem_keys_for_ext = mask.removed_keys if mask is not None else None
    mask_all_spec_ext = bool(
        mask is not None
        and mask.removed_rows is not None
        and len(mask.removed_rows) > 0
        and not mask.removed_keys
        and not mask.per_mol_removed_keys
    )
    n_masked_spec_ext = 0

    if cfg.stage1_kind == "crossfit":
        assert assets.crossfit_model is not None and assets.adduct_vocab is not None
        packed, neutral = _pack_crossfit_scans(
            df,
            assets.adduct_vocab,
            max_peaks=cfg.max_peaks,
            above_precursor_da=cfg.above_precursor_da,
            shift_pos=resolved_shift,
        )
        spectra = scorer.Spectra(packed, device)
        insts = df["instrument_type"].to_list() if "instrument_type" in df.columns else [None] * df.height
        use_prior = cfg.alpha_prior != 0.0 and assets.crossfit_prior is not None
        cf_key_q: list[int] = []
        cf_key_rows: list[np.ndarray] = []
        cf_key_ext: list[np.ndarray] = []
        cf_key_smis: list[list[str]] = []
        with (
            _staged_on_device([assets.crossfit_model, assets.crossfit_prior], device, stage_gpu),
            torch.no_grad(),
            _masked_spectral_ext_ok(
                assets.cat, mask_rem_keys_for_ext, spec_ext_map, mask_all=mask_all_spec_ext
            ) as _n_m_ext,
        ):
            n_masked_spec_ext = int(_n_m_ext)
            for i, mid in enumerate(mol_ids):
                if not strict and deadline_exceeded():
                    degraded_flags[i] = True
                    continue
                try:
                    use = selected_groups[i]
                    padded = np.full(cfg.max_scans, -1, dtype=np.int64)
                    padded[: len(use)] = use
                    masses_in = neutral[np.asarray(use, dtype=np.int64)]
                    finite_masses = masses_in[np.isfinite(masses_in) & (masses_in > 0.0)]
                    if len(finite_masses) == 0:
                        raise ValueError("no finite positive precursor mass")
                    mass_val = float(np.median(finite_masses))
                    query_mass[i] = mass_val
                    dom_val = _domain_of(insts[use[0]])
                    scans_t = torch.from_numpy(padded[None, :]).to(device)
                    mass_t = torch.tensor([mass_val], dtype=torch.float64, device=device)
                    dom_t = torch.tensor([dom_val], dtype=torch.int64, device=device)
                    with casmi_device.cuda_autocast(device, resolved_amp_dtype):
                        q, _, _ = assets.crossfit_model.query(spectra, scans_t, mass_t, dom_t)

                    s_lo, s_hi, e_lo, e_hi = assets.cat.window(np.array([mass_val]), cfg.ppm)
                    a, b, ea, eb = int(s_lo[0]), int(s_hi[0]), int(e_lo[0]), int(e_hi[0])
                    if b > a:
                        raw_rows = np.arange(a, b, dtype=np.int64)
                        store_rows = raw_rows[np.asarray(assets.cat.ident[a:b]) == raw_rows]
                    else:
                        store_rows = np.zeros(0, dtype=np.int64)
                    if eb > ea:
                        ok_e = np.asarray(assets.cat.ext_ok[ea:eb], dtype=bool)
                        ext_rows = np.arange(ea, eb, dtype=np.int64)[ok_e]
                    else:
                        ext_rows = np.zeros(0, dtype=np.int64)
                    if (
                        cfg.ppm_fallback > cfg.ppm
                        and cfg.ppm_fallback_min_cands > 0
                        and (len(store_rows) + len(ext_rows)) < cfg.ppm_fallback_min_cands
                    ):
                        s_lo, s_hi, e_lo, e_hi = assets.cat.window(np.array([mass_val]), cfg.ppm_fallback)
                        a, b, ea, eb = int(s_lo[0]), int(s_hi[0]), int(e_lo[0]), int(e_hi[0])
                        if b > a:
                            raw_rows = np.arange(a, b, dtype=np.int64)
                            store_rows = raw_rows[np.asarray(assets.cat.ident[a:b]) == raw_rows]
                        else:
                            store_rows = np.zeros(0, dtype=np.int64)
                        if eb > ea:
                            ok_e = np.asarray(assets.cat.ext_ok[ea:eb], dtype=bool)
                            ext_rows = np.arange(ea, eb, dtype=np.int64)[ok_e]
                        else:
                            ext_rows = np.zeros(0, dtype=np.int64)
                    if len(store_rows) == 0 and len(ext_rows) == 0:
                        continue

                    base_sc, pr_sc, is_ext, ids = _score_crossfit_candidates(
                        assets.crossfit_model,
                        assets.crossfit_prior,
                        q,
                        mass_t,
                        assets.cat,
                        store_rows,
                        ext_rows,
                        device,
                        cfg.chunk_size,
                        resolved_amp_dtype,
                        use_prior,
                    )
                    comb_sc = cfg.w_bag * base_sc + cfg.alpha_prior * pr_sc
                    if len(comb_sc) > cfg.topk:
                        ord_comb = np.argsort(-comb_sc, kind="stable")[: cfg.topk]
                        if cfg.both_top and use_prior:
                            ord_base = np.argsort(-base_sc, kind="stable")[: cfg.topk]
                            sel = np.unique(np.concatenate([ord_comb, ord_base]))
                            sel = sel[np.argsort(-comb_sc[sel], kind="stable")]
                        else:
                            sel = ord_comb
                    else:
                        sel = np.argsort(-comb_sc, kind="stable")
                    sel_ids = ids[sel]
                    sel_ext = is_ext[sel]
                    smis_sel = _decode_row_smiles(sel_ids, sel_ext, assets.store_smi, assets.ext_smi)
                    cand_smis[i] = smis_sel
                    cf_key_q.append(i)
                    cf_key_rows.append(sel_ids)
                    cf_key_ext.append(sel_ext)
                    cf_key_smis.append(smis_sel)
                    if spec_ext_row_keys:
                        cand_ext_ids[i] = np.where(sel_ext, sel_ids, -1).astype(np.int64, copy=False)
                    cand_s1[i] = base_sc[sel]
                    cand_cross[i] = np.zeros(len(sel), dtype=np.float64)
                    cand_prior[i] = pr_sc[sel]
                except Exception as exc:
                    if strict:
                        raise
                    error_msgs[i] = f"{mid}: {exc}"
        if cf_key_q:
            cf_decoded = _decode_row_keys_batch(cf_key_rows, cf_key_ext, cf_key_smis, assets)
            for q_i, ks in zip(cf_key_q, cf_decoded, strict=True):
                cand_keys[q_i] = ks
        _clear_cuda_cache(device)
    else:
        bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
        assert bag_models and assets.bag_adduct_names is not None and assets.bag_mols is not None
        spectra_bag, neutral = _pack_bag_scans(
            df,
            assets.bag_adduct_names,
            max_peaks=cfg.max_peaks,
            above_precursor_da=cfg.above_precursor_da,
            shift_pos=resolved_shift,
        )
        scans = np.full((n_mols, BAG_MAX_SCANS), -1, np.int32)
        mass = np.zeros(n_mols, np.float64)
        valid_q = np.zeros(n_mols, np.bool_)
        for i, use in enumerate(selected_groups):
            if not strict and deadline_exceeded():
                degraded_flags[i] = True
                continue
            scans[i, : len(use)] = use
            ms = neutral[np.asarray(use, np.int64)]
            ms = ms[np.isfinite(ms) & (ms > 0.0)]
            if len(ms):
                mass[i] = float(np.median(ms))
                query_mass[i] = mass[i]
                valid_q[i] = True
            else:
                if strict:
                    raise ValueError(f"{mol_ids[i]}: no finite positive precursor mass")
                error_msgs[i] = f"{mol_ids[i]}: no finite positive precursor mass"
        bag_spectra_ref = spectra_bag
        bag_scans_by_mid = {mol_ids[i]: scans[i] for i in range(n_mols) if valid_q[i]}
        v_idx = np.flatnonzero(valid_q)
        if len(v_idx):
            use_prior = assets.bag_prior if cfg.alpha_prior != 0.0 else None
            eff_alpha = (cfg.alpha_prior / cfg.w_bag) if (cfg.w_bag > 0.0 and cfg.alpha_prior != 0.0) else cfg.alpha_prior
            bag_amp = resolved_amp_dtype if device.type == "cuda" else torch.float32
            if len(bag_models) == 1:
                with (
                    _staged_on_device([bag_models[0]], device, stage_gpu),
                    _masked_spectral_ext_ok(
                        assets.cat, mask_rem_keys_for_ext, spec_ext_map, mask_all=mask_all_spec_ext
                    ) as _n_m_ext,
                ):
                    n_masked_spec_ext = int(_n_m_ext)
                    engine = bag_serve.ServeEngine(bag_models[0], assets.bag_mols, spectra_bag, device)
                    engine.amp_dtype = bag_amp
                    try:
                        q_res = bag_serve.score_queries(
                            engine,
                            assets.cat,
                            scans[v_idx],
                            mass[v_idx],
                            ppm=cfg.ppm,
                            ppm_fallback=cfg.ppm_fallback,
                            ppm_fallback_min_cands=cfg.ppm_fallback_min_cands,
                            prior_model=use_prior,
                            alpha_prior=eff_alpha,
                            both_top=cfg.both_top,
                            topk=cfg.topk,
                            return_rich=need_s2,
                        )
                        if need_s2:
                            r_rows, r_s1, r_x, r_pr, r_rich = q_res
                        else:
                            r_rows, r_s1, r_x, r_pr = q_res
                            r_rich = None
                    except Exception as exc:
                        if strict:
                            raise
                        for q_i in v_idx.tolist():
                            error_msgs[q_i] = f"{mol_ids[q_i]}: {exc}"
                        r_rows = []
                        r_s1 = []
                        r_x = []
                        r_pr = []
                        r_rich = None
                    finally:
                        engine.pool.shutdown(wait=True)
                    if c1_needs_neural and c1_hits_map and assets.c1_lib is not None:
                        try:
                            c1_gate.score_c1_neural_from_query_spectra(
                                [bag_models[0]],
                                spectra_bag,
                                bag_scans_by_mid,
                                {mol_ids[q_i]: float(mass[q_i]) for q_i in v_idx.tolist()},
                                assets.c1_lib,
                                c1_hits_map,
                                device,
                                max_hits=min(c1_top_lib, 8),
                                min_classical_sim=0.40,
                                adduct_names=assets.bag_adduct_names,
                                peaks_cache=peaks_cache,
                                max_peaks=cfg.max_peaks,
                                above_precursor_da=cfg.above_precursor_da,
                                rerank_w=eff_c1_neural_rerank_w,
                                amp_dtype=bag_amp,
                                stage_gpu=False,
                            )
                        except Exception as exc:
                            if strict:
                                raise
                            errors.append(f"c1_neural: {exc}")
            else:
                try:
                    with _masked_spectral_ext_ok(
                        assets.cat, mask_rem_keys_for_ext, spec_ext_map, mask_all=mask_all_spec_ext
                    ) as _n_m_ext:
                        n_masked_spec_ext = int(_n_m_ext)
                        q_res = bag_serve.score_queries_ensemble(
                            bag_models,
                            assets.bag_mols,
                            spectra_bag,
                            assets.cat,
                            scans[v_idx],
                            mass[v_idx],
                            device,
                            ppm=cfg.ppm,
                            ppm_fallback=cfg.ppm_fallback,
                            ppm_fallback_min_cands=cfg.ppm_fallback_min_cands,
                            prior_model=use_prior,
                            alpha_prior=eff_alpha,
                            both_top=cfg.both_top,
                            topk=cfg.topk,
                            stage_gpu=stage_gpu,
                            amp_dtype=bag_amp,
                            return_rich=need_s2,
                        )
                        if need_s2:
                            r_rows, r_s1, r_x, r_pr, r_rich = q_res
                        else:
                            r_rows, r_s1, r_x, r_pr = q_res
                            r_rich = None
                except Exception as exc:
                    if strict:
                        raise
                    for q_i in v_idx.tolist():
                        error_msgs[q_i] = f"{mol_ids[q_i]}: {exc}"
                    r_rows = []
                    r_s1 = []
                    r_x = []
                    r_pr = []
                    r_rich = None
                if c1_needs_neural and c1_hits_map and assets.c1_lib is not None:
                    try:
                        c1_gate.score_c1_neural_from_query_spectra(
                            bag_models,
                            spectra_bag,
                            bag_scans_by_mid,
                            {mol_ids[q_i]: float(mass[q_i]) for q_i in v_idx.tolist()},
                            assets.c1_lib,
                            c1_hits_map,
                            device,
                            max_hits=min(c1_top_lib, 8),
                            min_classical_sim=0.40,
                            adduct_names=assets.bag_adduct_names,
                            peaks_cache=peaks_cache,
                            max_peaks=cfg.max_peaks,
                            above_precursor_da=cfg.above_precursor_da,
                            rerank_w=eff_c1_neural_rerank_w,
                            amp_dtype=bag_amp,
                            stage_gpu=stage_gpu,
                        )
                    except Exception as exc:
                        if strict:
                            raise
                        errors.append(f"c1_neural: {exc}")
            if own_peaks_cache:
                peaks_cache.clear()
                _gc_collect()
            _clear_cuda_cache(device)
            heap, off = assets.store_smi if assets.store_smi is not None else (None, None)
            bag_key_q: list[int] = []
            bag_key_rows: list[np.ndarray] = []
            bag_key_ext: list[np.ndarray] = []
            bag_key_smis: list[list[str]] = []
            for k_pos, q_i in enumerate(v_idx.tolist()):
                if k_pos >= len(r_rows):
                    break
                rows = r_rows[k_pos]
                if len(rows) == 0:
                    continue
                is_ext = rows >= assets.cat.n
                local_ids = np.where(is_ext, rows - assets.cat.n, rows)
                smis_sel = _decode_row_smiles(
                    local_ids, is_ext, (heap, off) if heap is not None else None, assets.ext_smi
                )
                cand_smis[q_i] = smis_sel
                cand_cat_rows[q_i] = np.asarray(rows, dtype=np.int64)
                bag_key_q.append(q_i)
                bag_key_rows.append(local_ids)
                bag_key_ext.append(is_ext)
                bag_key_smis.append(smis_sel)
                if spec_ext_row_keys:
                    cand_ext_ids[q_i] = np.where(is_ext, local_ids, -1).astype(np.int64, copy=False)
                cand_s1[q_i] = np.asarray(r_s1[k_pos], dtype=np.float64)
                cand_cross[q_i] = np.asarray(r_x[k_pos], dtype=np.float64)
                cand_prior[q_i] = np.asarray(r_pr[k_pos], dtype=np.float64)
                if r_rich is not None and k_pos < len(r_rich):
                    cand_bag_rich[q_i] = r_rich[k_pos]
            if bag_key_q:
                bag_decoded = _decode_row_keys_batch(bag_key_rows, bag_key_ext, bag_key_smis, assets)
                for q_i, ks in zip(bag_key_q, bag_decoded, strict=True):
                    cand_keys[q_i] = ks

    if own_peaks_cache:
        peaks_cache.clear()
        _gc_collect()
    del peaks_cache

    n_per_mol_masked_spec_ext = 0
    if mask is not None and mask.per_mol_removed_keys and spec_ext_row_keys:
        for q_i in range(n_mols):
            pm_keys = mask.per_mol_removed_keys.get(mol_ids[q_i])
            if not pm_keys or not cand_smis[q_i]:
                continue
            ext_ids_q = cand_ext_ids[q_i]
            if ext_ids_q is None:
                continue
            keep_pos: list[int] = []
            dropped = 0
            for pos, eid in enumerate(ext_ids_q.tolist()):
                if eid >= 0:
                    row_ks = spec_ext_row_keys.get(eid)
                    if row_ks is not None and (pm_keys & row_ks):
                        dropped += 1
                        continue
                keep_pos.append(pos)
            if dropped:
                n_per_mol_masked_spec_ext += dropped
                idx_arr = np.asarray(keep_pos, dtype=np.int64)
                cand_smis[q_i] = [cand_smis[q_i][p] for p in keep_pos]
                cand_keys[q_i] = [cand_keys[q_i][p] for p in keep_pos]
                cand_ext_ids[q_i] = ext_ids_q[idx_arr]
                if len(cand_cat_rows[q_i]) == len(ext_ids_q):
                    cand_cat_rows[q_i] = cand_cat_rows[q_i][idx_arr]
                cand_s1[q_i] = cand_s1[q_i][idx_arr]
                cand_cross[q_i] = cand_cross[q_i][idx_arr]
                cand_prior[q_i] = cand_prior[q_i][idx_arr]
                if cand_bag_rich[q_i] is not None:
                    cand_bag_rich[q_i] = {bk: bv[idx_arr] for bk, bv in cand_bag_rich[q_i].items()}

    c1_injected_pos: dict[int, list[int]] = {}
    inj_absent_by_q: dict[int, set[str]] = {}
    if c1_inject and c1_hits_map:
        inj_q_idx: list[int] = []
        inj_smis_list: list[list[str]] = []
        inj_keys_list: list[list[str]] = []
        for i in range(n_mols):
            if degraded_flags[i] or i in error_msgs:
                continue
            gh = c1_hits_map.get(mol_ids[i])
            if not gh:
                continue
            existing_ks = set(cand_keys[i])
            add_smis: list[str] = []
            add_keys: list[str] = []
            for h in gh[:c1_top_lib]:
                best_sim = max(
                    float(h["s1"]),
                    float(h.get("s_noprec", 0.0)),
                    float(h.get("modcos_nl", 0.0)),
                )
                if best_sim < cfg.c1_slate_min_sim:
                    continue
                smi_h = str(h.get("smiles") or "").strip()
                if not smi_h:
                    continue
                key_h = str(h.get("key") or "") or _cached_metric_key(smi_h)
                if not key_h or key_h in existing_ks:
                    continue
                existing_ks.add(key_h)
                add_smis.append(smi_h)
                add_keys.append(key_h)
            if add_smis:
                inj_q_idx.append(i)
                inj_smis_list.append(add_smis)
                inj_keys_list.append(add_keys)
        if inj_q_idx:
            with _masked_spectral_ext_ok(
                assets.cat, mask_rem_keys_for_ext, spec_ext_map, mask_all=mask_all_spec_ext
            ):
                inj_priors_list, inj_in_cat_list = _lookup_catalogue_prior_scores(
                    inj_q_idx,
                    inj_smis_list,
                    inj_keys_list,
                    query_mass,
                    assets,
                    cfg,
                )
            for pos, q_i in enumerate(inj_q_idx):
                abs_ks = {
                    key_j
                    for key_j, in_cat_j in zip(inj_keys_list[pos], inj_in_cat_list[pos].tolist(), strict=True)
                    if not in_cat_j and key_j
                }
                if abs_ks:
                    inj_absent_by_q[q_i] = abs_ks
            if (
                cfg.stage1_kind == "bag"
                and bag_models
                and bag_spectra_ref is not None
                and bag_scans_by_mid is not None
            ):
                valid_inj = [
                    pos
                    for pos, q_i in enumerate(inj_q_idx)
                    if mol_ids[q_i] in bag_scans_by_mid and np.isfinite(query_mass[q_i]) and query_mass[q_i] > 0.0
                ]
                _score_c1_slate_chunked(
                    bag_models,
                    bag_spectra_ref,
                    bag_scans_by_mid,
                    mol_ids,
                    query_mass,
                    inj_q_idx,
                    inj_smis_list,
                    inj_keys_list,
                    valid_inj,
                    cand_smis,
                    cand_keys,
                    cand_s1,
                    cand_prior,
                    c1_injected_pos,
                    errors,
                    device,
                    stage_gpu=stage_gpu,
                    w_cross=cfg.w_cross,
                    w_cross_post=eff_w_cross_post,
                    cand_cross=cand_cross,
                    inj_priors_list=inj_priors_list,
                    strict=strict,
                )
            else:
                for q_i, add_smis, add_keys, add_priors in zip(
                    inj_q_idx, inj_smis_list, inj_keys_list, inj_priors_list, strict=True
                ):
                    start_p = len(cand_smis[q_i])
                    s1_fill = float(np.median(cand_s1[q_i])) if len(cand_s1[q_i]) > 0 else 0.0
                    x_fill = float(np.median(cand_cross[q_i])) if len(cand_cross[q_i]) > 0 else 0.0
                    cand_smis[q_i] = cand_smis[q_i] + add_smis
                    cand_keys[q_i] = cand_keys[q_i] + add_keys
                    cand_s1[q_i] = np.concatenate([cand_s1[q_i], np.full(len(add_smis), s1_fill, dtype=np.float64)])
                    cand_cross[q_i] = np.concatenate([cand_cross[q_i], np.full(len(add_smis), x_fill, dtype=np.float64)])
                    cand_prior[q_i] = np.concatenate([cand_prior[q_i], np.asarray(add_priors, dtype=np.float64)])
                    c1_injected_pos[q_i] = list(range(start_p, start_p + len(add_smis)))

    c1_only_injected_keys: dict[int, set[str]] = {}
    for q_i, pos_list in c1_injected_pos.items():
        if not pos_list:
            continue
        abs_ks = inj_absent_by_q.get(q_i)
        if not abs_ks:
            continue
        kept_abs = {
            cand_keys[q_i][pos]
            for pos in pos_list
            if 0 <= pos < len(cand_keys[q_i]) and cand_keys[q_i][pos] in abs_ks
        }
        if kept_abs:
            c1_only_injected_keys[q_i] = kept_abs

    analog_rich_by_mol: dict[int, dict] = {}
    analog_neighbors_by_mol: dict[str, list[dict]] = {}
    if cfg.use_analog and assets.analog_index is not None:
        analog_score = importlib.import_module("casmi.pipeline.crossfit.analog_score")
        q_df_an = _prepare_analog_frame(df)
        rem_rows = (
            np.asarray(mask.removed_rows, dtype=np.int64)
            if (mask is not None and mask.removed_rows is not None)
            else np.zeros(0, dtype=np.int64)
        )
        rem_keys_raw = set(mask.removed_keys) if (mask is not None and mask.removed_keys) else None
        per_mol_raw = mask.per_mol_removed_keys if (mask is not None and mask.per_mol_removed_keys) else None
        mk_aliases = _get_analog_mk_aliases(assets) if (rem_keys_raw or per_mol_raw) else None
        rem_keys_eff = _expand_analog_removed_keys(assets.analog_index, rem_keys_raw, mk_aliases)
        per_mol = (
            {
                m_k: (_expand_analog_removed_keys(assets.analog_index, set(ks), mk_aliases) or set())
                for m_k, ks in per_mol_raw.items()
            }
            if per_mol_raw
            else None
        )
        extra_k = max((len(v) for v in per_mol.values()), default=0) if per_mol else 0
        try:
            raw_an = assets.analog_index.search_batch(
                q_df_an,
                rem_rows,
                removed_keys=rem_keys_eff,
                top_k=128 + extra_k,
                hidden_electron_shift=resolved_shift,
            )
        except torch.cuda.OutOfMemoryError as exc:
            _clear_cuda_cache(device)
            if strict:
                raise
            errors.append(f"analog_oom: {type(exc).__name__}: {exc}")
            raw_an = []
        if eff_release_transient and hasattr(assets.analog_index, "release_coo"):
            assets.analog_index.release_coo()
        ref_smiles_map: dict[str, str] = getattr(assets.analog_index, "ref_smiles", {})
        own_map_raw = getattr(assets.analog_index, "own_map", None)
        own_map_d = own_map_raw if isinstance(own_map_raw, dict) else {}
        c1_canon_raw = getattr(assets.c1_lib, "ik14_to_canon", None)
        c1_canon_d = c1_canon_raw if isinstance(c1_canon_raw, dict) else {}
        ext_smiles_raw = getattr(assets.analog_index, "ext_smiles", None)
        ext_smiles_d = ext_smiles_raw if isinstance(ext_smiles_raw, dict) else {}
        an_already_canon = bool(getattr(assets.analog_index, "use_own_map", False)) and bool(own_map_d)
        kept_an: list[tuple[dict, str, str, str, str | None]] = []
        miss_rsmi: dict[str, None] = {}
        for row in raw_an:
            mid = str(row["molecule_id"])
            rkey = str(row["ref_key"])
            rik = str(row["ref_ik14"])
            mol_ban = per_mol.get(mid) if per_mol else None
            if (rem_keys_eff and (rkey in rem_keys_eff or rik in rem_keys_eff)) or (
                mol_ban and (rkey in mol_ban or rik in mol_ban)
            ):
                continue
            rsmi = ref_smiles_map.get(rkey, "")
            rmk: str | None = own_map_d.get(rik) or c1_canon_d.get(rik)
            if not rmk:
                if (an_already_canon and ext_smiles_d and rkey in ext_smiles_d) or not rsmi:
                    rmk = rkey
                else:
                    rmk = _METRIC_KEY_CACHE.get(rsmi)
                    if rmk is None:
                        miss_rsmi[rsmi] = None
            kept_an.append((row, mid, rkey, rsmi, rmk))
        resolved_an_mk = _batch_metric_keys(list(miss_rsmi.keys())) if miss_rsmi else {}
        dedup_an: dict[str, dict[str, dict]] = {}
        for row, mid, rkey, rsmi, rmk in kept_an:
            eff_rmk = rmk if rmk is not None else resolved_an_mk.get(rsmi, rkey)
            mol_ban = per_mol.get(mid) if per_mol else None
            if (rem_keys_eff and eff_rmk in rem_keys_eff) or (mol_ban and eff_rmk in mol_ban):
                continue
            by_k = dedup_an.setdefault(mid, {})
            prev = by_k.get(eff_rmk)
            if prev is None or float(row["sim_joint"]) > float(prev["sim_joint"]):
                rec = dict(row)
                rec["ref_smiles"] = rsmi
                rec["ref_metric_key"] = eff_rmk
                by_k[eff_rmk] = rec
        for mid, by_k in dedup_an.items():
            ranked_nb = sorted(by_k.values(), key=lambda r: -float(r["sim_joint"]))[:128]
            analog_neighbors_by_mol[mid] = ranked_nb

        uniq_smis_set: dict[str, int] = {}
        for i, mid in enumerate(mol_ids):
            if degraded_flags[i] or i in error_msgs or not cand_smis[i]:
                continue
            nbs = analog_neighbors_by_mol.get(mid)
            if not nbs:
                continue
            for s in cand_smis[i]:
                if s and s not in uniq_smis_set:
                    uniq_smis_set[s] = len(uniq_smis_set)
            for nb in nbs:
                rs = nb["ref_smiles"]
                if rs and rs not in uniq_smis_set:
                    uniq_smis_set[rs] = len(uniq_smis_set)

        if uniq_smis_set:
            uniq_smis = list(uniq_smis_set.keys())
            fp_workers = 1 if len(uniq_smis) < 512 else shard_workers(8)
            packed_fp, forms_fp, _ = analog_score.compute_multi_fp(uniq_smis, workers=fp_workers)
            packed_fp_dev = (
                torch.from_numpy(np.ascontiguousarray(packed_fp)).to(device)
                if device.type == "cuda" and packed_fp.nbytes <= 256 * 1024 * 1024
                else None
            )
            an_work_items: list[tuple[int, list[dict], list[int], np.ndarray, np.ndarray]] = []
            for i, mid in enumerate(mol_ids):
                if degraded_flags[i] or i in error_msgs or not cand_smis[i]:
                    continue
                nbs = [nb for nb in analog_neighbors_by_mol.get(mid, ()) if nb["ref_smiles"] in uniq_smis_set]
                if not nbs:
                    continue
                valid_c_pos = [p for p, s in enumerate(cand_smis[i]) if s in uniq_smis_set]
                if not valid_c_pos:
                    continue
                c_idx = np.array([uniq_smis_set[cand_smis[i][p]] for p in valid_c_pos], dtype=np.int64)
                r_idx = np.array([uniq_smis_set[nb["ref_smiles"]] for nb in nbs], dtype=np.int64)
                an_work_items.append((i, nbs, valid_c_pos, c_idx, r_idx))
            if an_work_items:
                src_fp = packed_fp_dev if packed_fp_dev is not None else packed_fp
                tan_pairs = analog_score.multi_fp_tanimoto_batch(
                    src_fp,
                    [it[3] for it in an_work_items],
                    [it[4] for it in an_work_items],
                    device=device,
                )
                for (i, nbs, valid_c_pos, c_idx, r_idx), (t_m2, t_multi) in zip(
                    an_work_items, tan_pairs, strict=True
                ):
                    exp_dm = np.array([float(nb["delta_mass"]) for nb in nbs], dtype=np.float64)
                    f_cons = analog_score.formula_consistency_matrix(
                        forms_fp[c_idx], forms_fp[r_idx], expected_delta_mass=exp_dm
                    )
                    c_keys = [
                        cand_keys[i][p] if p < len(cand_keys[i]) and cand_keys[i][p] else _cached_metric_key(cand_smis[i][p])
                        for p in valid_c_pos
                    ]
                    r_keys = [str(nb["ref_metric_key"]) for nb in nbs]
                    an_res = analog_score.neighbor_propagation_scores(
                        t_m2,
                        t_multi,
                        f_cons,
                        c_keys,
                        r_keys,
                        np.array([float(nb["sim_joint"]) for nb in nbs], dtype=np.float32),
                        np.array([float(nb["sim_unshifted"]) for nb in nbs], dtype=np.float32),
                        np.array([float(nb["sim_shifted"]) for nb in nbs], dtype=np.float32),
                        np.array([int(nb["n_unshifted"]) for nb in nbs], dtype=np.int32),
                        np.array([int(nb["n_shifted"]) for nb in nbs], dtype=np.int32),
                        np.array([bool(nb["is_plausible_edit"]) for nb in nbs], dtype=np.bool_),
                        np.array([int(nb["n_spec_hits"]) for nb in nbs], dtype=np.int32),
                        withhold_own=cfg.analog_withhold_own,
                    )
                    valid_pos_arr = np.asarray(valid_c_pos, dtype=np.int64)
                    full_an = np.zeros(len(cand_smis[i]), dtype=np.float64)
                    full_an[valid_pos_arr] = an_res["joint_chem"].astype(np.float64)
                    cand_an[i] = full_an
                    raw_an_tan = an_res.get("top1_tanimoto")
                    if raw_an_tan is not None:
                        full_an_tan = np.zeros(len(cand_smis[i]), dtype=np.float64)
                        full_an_tan[valid_pos_arr] = np.asarray(raw_an_tan, dtype=np.float64)
                        cand_an_tan[i] = full_an_tan
                    if need_s2:
                        n_c_an = len(cand_smis[i])
                        r_cap = min(len(nbs), 32)
                        prop_full: dict[str, np.ndarray] = {}
                        for pk_nm in ("classic_max", "joint_m2", "joint_multi", "joint_chem", "top1_tanimoto"):
                            arr_p = np.zeros(n_c_an, dtype=np.float32)
                            if pk_nm in an_res:
                                arr_p[valid_pos_arr] = np.asarray(an_res[pk_nm], dtype=np.float32)
                            prop_full[pk_nm] = arr_p
                        tm2_full = np.zeros((n_c_an, r_cap), dtype=np.float16)
                        tmu_full = np.zeros((n_c_an, r_cap), dtype=np.float16)
                        fco_full = np.zeros((n_c_an, r_cap), dtype=np.float16)
                        tm2_full[valid_pos_arr] = np.asarray(t_m2[:, :r_cap], dtype=np.float16)
                        tmu_full[valid_pos_arr] = np.asarray(t_multi[:, :r_cap], dtype=np.float16)
                        fco_full[valid_pos_arr] = np.asarray(f_cons[:, :r_cap], dtype=np.float16)
                        analog_rich_by_mol[i] = {
                            "prop": prop_full,
                            "refs": nbs[:r_cap],
                            "t_m2": tm2_full,
                            "t_multi": tmu_full,
                            "f_cons": fco_full,
                        }
            del packed_fp_dev
        _clear_cuda_cache(device)

    iso_skipped_deadline = False
    iso_partial_deadline = 0
    used_isophys_analog = False
    iso_sel_by_mol: dict[int, np.ndarray] = {}
    iso_res_by_mol: dict[int, dict[str, np.ndarray]] = {}
    if cfg.use_isophys and iso_models:
        if not strict and deadline_exceeded(margin_s=300.0):
            iso_skipped_deadline = True
        else:
            iso_score = importlib.import_module("casmi.models.isophys.score")
            active_idx = [i for i in range(n_mols) if not degraded_flags[i] and i not in error_msgs and len(cand_smis[i]) > 0]
            if active_idx:
                iso_sel_pre: list[np.ndarray] = []
                kept_active: list[int] = []
                for q_i in active_idx:
                    cand_base_pre = cand_s1[q_i] + cfg.w_cross * cand_cross[q_i]
                    has_an_q = cfg.use_analog and len(cand_an[q_i]) == len(cand_smis[q_i])
                    sel = _select_iso_topk(
                        cand_base_pre,
                        cand_prior[q_i],
                        w_bag=cfg.w_bag,
                        alpha_prior=cfg.alpha_prior,
                        iso_topk=cfg.iso_topk,
                        both_top=cfg.both_top,
                        pre_frac=cfg.iso_pre_frac,
                        an_scores=cand_an[q_i] if has_an_q else None,
                        w_an=cfg.w_an if has_an_q else 0.0,
                        an_topk_reserve=8 if cfg.w_an > 0.0 else 0,
                    )
                    inj_p = c1_injected_pos.get(q_i)
                    if inj_p:
                        sel = np.unique(np.concatenate([sel, np.asarray(inj_p, dtype=np.int64)]))
                    if keep_present_keys_by_mid is not None:
                        tk_req = keep_present_keys_by_mid.get(mol_ids[q_i])
                        if tk_req is not None:
                            ks_i = cand_keys[q_i]
                            if not any(int(p) < len(ks_i) and ks_i[int(p)] == tk_req for p in sel.tolist()):
                                continue
                    kept_active.append(q_i)
                    iso_sel_pre.append(sel)
                active_idx = kept_active
            if active_idx:
                iso_any_pre_dn = any(
                    bool(getattr(getattr(m, "cfg", None), "pre_denoise_abc_iso", False)) for m in iso_models
                )
                iso_mpk = (
                    None
                    if iso_any_pre_dn
                    else max(int(getattr(getattr(m, "cfg", None), "eval_max_peaks", cfg.max_peaks)) for m in iso_models)
                )
                raw_bags = _extract_raw_scans_clean(
                    df,
                    iso_selected_groups,
                    active_idx,
                    max_scans=eff_iso_max_scans,
                    max_peaks=iso_mpk,
                    above_precursor_da=cfg.above_precursor_da,
                    shift_pos=resolved_shift,
                    sel_cols=sel_cols,
                )
                for q_i, rb in zip(active_idx, raw_bags, strict=True):
                    raw_bags_by_idx[q_i] = rb
                iso_sel = iso_sel_pre
                iso_smis: list[list[str]] = []
                iso_cand_keys_map: dict[str, str] = {}
                for q_i, sel in zip(active_idx, iso_sel, strict=True):
                    sm_i = cand_smis[q_i]
                    ks_i = cand_keys[q_i]
                    has_k_i = len(ks_i) == len(sm_i)
                    sel_smis: list[str] = []
                    for p in sel.tolist():
                        p_i = int(p)
                        s_p = sm_i[p_i]
                        sel_smis.append(s_p)
                        if has_k_i and s_p and ks_i[p_i] and s_p not in iso_cand_keys_map:
                            iso_cand_keys_map[s_p] = ks_i[p_i]
                    iso_smis.append(sel_smis)
                eff_iso_workers = shard_workers(8 if not _is_low_vram_cuda(device) else 4)
                if assets.iso_resolver is None:
                    use_disk_cache = False
                    try:
                        from casmi.core.molstore import mol_cache as _iso_mol_cache

                        mc_obj = _iso_mol_cache()
                        mc_root = getattr(mc_obj, "root", mc_obj)
                        use_disk_cache = bool(
                            (mc_root / "frag_off.bin").is_file() and (mc_root / "index").is_dir()
                        )
                    except Exception:
                        use_disk_cache = False
                    assets.iso_resolver = iso_score.SmilesRecordResolver(
                        heavy_3cut=True,
                        workers=eff_iso_workers,
                        use_cache=use_disk_cache,
                        max_mem=8192,
                    )
                iso_kwargs: dict[str, object] = {
                    "use_cache": bool(getattr(assets.iso_resolver, "use_cache", False)),
                    "workers": eff_iso_workers,
                    "pair_budget": eff_iso_pair_budget,
                    "use_bilateral": True,
                }
                iso_fn = (
                    iso_score.score_raw_bags_candidates
                    if len(iso_models) == 1
                    else iso_score.score_raw_bags_candidates_ensemble
                )
                sig_params = inspect.signature(iso_fn).parameters
                if "resolver" in sig_params:
                    iso_kwargs["resolver"] = assets.iso_resolver
                if "chunk_bags" in sig_params:
                    iso_kwargs["chunk_bags"] = 64
                if iso_cand_keys_map and "cand_keys_map" in sig_params:
                    iso_kwargs["cand_keys_map"] = iso_cand_keys_map
                if strict and "deadline_margin_s" in sig_params:
                    iso_kwargs["deadline_margin_s"] = -1e9
                if "pre_denoise_abc_iso" in sig_params:
                    iso_kwargs["pre_denoise_abc_iso"] = bool(
                        getattr(getattr(iso_models[0], "cfg", None), "pre_denoise_abc_iso", False)
                    )
                if "tta_ppm_grid" in sig_params:
                    iso_kwargs["tta_ppm_grid"] = cfg.iso_tta_ppm
                if "tta_ce_grid" in sig_params:
                    iso_kwargs["tta_ce_grid"] = cfg.iso_tta_ce
                if need_s2 and "return_rich" in sig_params:
                    iso_kwargs["return_rich"] = True
                if need_s2 and "rich_max_peaks" in sig_params:
                    iso_kwargs["rich_max_peaks"] = int(cfg.s2v6_max_peaks)
                has_key_mask = mask is not None and (bool(mask.removed_keys) or bool(mask.per_mol_removed_keys))
                row_only_mask = bool(
                    mask is not None
                    and mask.removed_rows is not None
                    and len(mask.removed_rows) > 0
                    and not has_key_mask
                )
                has_mask = has_key_mask or row_only_mask
                if "analog_index" in sig_params and not row_only_mask:
                    iso_an = (
                        assets.isophys_analog_index
                        if assets.isophys_analog_index is not None
                        else (
                            assets.analog_index
                            if (assets.analog_index is not None and hasattr(assets.analog_index, "to_gpu_tables"))
                            else None
                        )
                    )
                    if iso_an is not None:
                        if not has_mask:
                            iso_kwargs["analog_index"] = iso_an
                            used_isophys_analog = True
                        elif "excl_ik14_hashes" in sig_params:
                            iso_an_mod = importlib.import_module("casmi.models.isophys.analog")
                            hash_fn = iso_an_mod.hash_ik14_bytes
                            iso_mk_aliases = _get_analog_mk_aliases(assets) if assets.analog_index is not None else None
                            raw_rk = set(mask.removed_keys) if (mask is not None and mask.removed_keys) else None
                            exp_rk = (
                                _expand_analog_removed_keys(assets.analog_index, raw_rk, iso_mk_aliases)
                                if (raw_rk and assets.analog_index is not None)
                                else raw_rk
                            )
                            excl_glob = (
                                {int(hash_fn(str(k).encode("ascii", errors="ignore"))) for k in exp_rk if k}
                                if exp_rk
                                else None
                            )
                            excl_per_bag: list[set[int] | None] | None = None
                            if mask is not None and mask.per_mol_removed_keys:
                                excl_per_bag = []
                                for q_i in active_idx:
                                    pm_raw = mask.per_mol_removed_keys.get(mol_ids[q_i], ())
                                    if pm_raw and assets.analog_index is not None:
                                        pm_exp = _expand_analog_removed_keys(
                                            assets.analog_index, set(pm_raw), iso_mk_aliases
                                        ) or set()
                                    else:
                                        pm_exp = set(pm_raw) if pm_raw else set()
                                    excl_per_bag.append(
                                        {int(hash_fn(str(k).encode("ascii", errors="ignore"))) for k in pm_exp if k}
                                        or None
                                    )
                            iso_kwargs["analog_index"] = iso_an
                            iso_kwargs["excl_ik14_hashes"] = excl_glob or None
                            if "per_bag_excl_ik14_hashes" in sig_params and excl_per_bag is not None:
                                iso_kwargs["per_bag_excl_ik14_hashes"] = excl_per_bag
                            used_isophys_analog = True
                        if used_isophys_analog:
                            if not stage_gpu and "analog_gpu_tables" in sig_params:
                                if assets.iso_analog_gpu_tables is None:
                                    assets.iso_analog_gpu_tables = iso_an.to_gpu_tables(device)
                                iso_kwargs["analog_gpu_tables"] = assets.iso_analog_gpu_tables
                            if "analog_lookup_cache" in sig_params:
                                has_eff_excl = bool(iso_kwargs.get("excl_ik14_hashes")) or bool(
                                    iso_kwargs.get("per_bag_excl_ik14_hashes")
                                    and any(iso_kwargs["per_bag_excl_ik14_hashes"])
                                )
                                k_ret = 32 if has_eff_excl else 16
                                if assets.iso_analog_lookup_cache is None:
                                    assets.iso_analog_lookup_cache = {}
                                iso_kwargs["analog_lookup_cache"] = assets.iso_analog_lookup_cache.setdefault(
                                    (id(iso_an), k_ret), {}
                                )
                iso_out = None
                for _iso_try in range(2):
                    try:
                        if len(iso_models) == 1:
                            with _staged_on_device([iso_models[0]], device, stage_gpu):
                                iso_out = iso_score.score_raw_bags_candidates(
                                    iso_models[0],
                                    raw_bags,
                                    iso_smis,
                                    device,
                                    **iso_kwargs,
                                )
                        else:
                            iso_out = iso_score.score_raw_bags_candidates_ensemble(
                                iso_models,
                                raw_bags,
                                iso_smis,
                                device,
                                stage_gpu=stage_gpu,
                                **iso_kwargs,
                            )
                        break
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                        if (
                            isinstance(exc, RuntimeError)
                            and not isinstance(exc, torch.cuda.OutOfMemoryError)
                            and "out of memory" not in str(exc).lower()
                        ):
                            raise
                        _clear_cuda_cache(device)
                        if _iso_try == 0 and "pair_budget" in iso_kwargs:
                            iso_kwargs["pair_budget"] = max(32_000, int(iso_kwargs["pair_budget"]) // 2)
                            continue
                        if strict:
                            raise
                        errors.append(f"isophys_oom: {type(exc).__name__}: {exc}")
                        iso_out = None
                _clear_cuda_cache(device)
                if iso_out is None:
                    iso_partial_deadline += len(active_idx)
                    iso_iter: list = []
                else:
                    iso_iter = list(zip(active_idx, iso_sel, iso_out, strict=True))
                for q_i, sel, res in iso_iter:
                    if need_s2:
                        iso_sel_by_mol[q_i] = sel
                        iso_res_by_mol[q_i] = res
                    n_c = len(cand_smis[q_i])
                    arr = np.asarray(res["score"], dtype=np.float64)
                    raw_valid = res.get("valid")
                    res_valid = (
                        np.asarray(raw_valid, dtype=np.bool_)
                        if raw_valid is not None
                        else np.ones(len(arr), dtype=np.bool_)
                    )
                    valid_iso = res_valid & np.isfinite(arr) & (arr > -1e8)
                    if not valid_iso.any():
                        iso_partial_deadline += 1
                        continue
                    fill = float(np.min(arr[valid_iso])) - 2.0
                    clean_arr = np.where(valid_iso, arr, fill)
                    full_arr = np.full(n_c, fill, dtype=np.float64)
                    full_arr[sel] = clean_arr
                    cand_iso[q_i] = full_arr
                    full_v = np.zeros(n_c, dtype=np.bool_)
                    full_v[sel] = valid_iso
                    cand_iso_valid[q_i] = full_v
                    raw_ll_gen = res.get("ll_gen")
                    if raw_ll_gen is not None:
                        arr_g = np.asarray(raw_ll_gen, dtype=np.float64)
                        valid_g = valid_iso & np.isfinite(arr_g) & (arr_g > -1e8)
                        if valid_g.any():
                            full_g = np.full(n_c, -np.inf, dtype=np.float32)
                            clean_g = np.where(valid_g, arr_g, -np.inf).astype(np.float32)
                            full_g[sel] = clean_g
                            cand_iso_gen[q_i] = full_g
                    ll_full = _unpack_iso_component(res, "ll_gen", sel, n_c, valid_iso, impute_minus_two=True)
                    if ll_full is not None:
                        cand_iso_ll_gen[q_i] = ll_full
                    bil_full = _unpack_iso_component(res, "r_bilat", sel, n_c, valid_iso, impute_minus_two=False)
                    if bil_full is not None:
                        cand_iso_bilat[q_i] = bil_full
                    sl_full = _unpack_iso_component(res, "r_slate", sel, n_c, valid_iso, impute_minus_two=False)
                    if sl_full is not None:
                        cand_iso_slate[q_i] = sl_full
                    exp_full = _unpack_iso_component(res, "explained", sel, n_c, valid_iso, impute_minus_two=False)
                    if exp_full is not None:
                        cand_iso_explained[q_i] = exp_full
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    s2_packs_out: dict[str, dict] | None = {} if return_s2_pack else None
    cand_s2_score: list[np.ndarray | None] = [None] * n_mols
    s2_absent_logit: np.ndarray = np.zeros(n_mols, dtype=np.float64)
    s2_skip_deadline = (not return_s2_pack) and (
        (cfg.use_isophys and iso_skipped_deadline) or ((not strict) and deadline_exceeded(margin_s=180.0))
    )
    if need_s2 and not s2_skip_deadline:
        s2_pack_mod = importlib.import_module("casmi.models.s2v6.pack")
        iso_ran = bool(cfg.use_isophys and iso_models and not iso_skipped_deadline)
        s2_active = [
            i
            for i in range(n_mols)
            if not degraded_flags[i]
            and i not in error_msgs
            and len(cand_smis[i]) > 0
            and (
                keep_present_keys_by_mid is None
                or (mol_ids[i] not in keep_present_keys_by_mid)
                or (i in iso_sel_by_mol if iso_ran else keep_present_keys_by_mid[mol_ids[i]] in cand_keys[i])
            )
        ]
        if s2_active:
            max_c_s2 = int(cfg.s2v6_max_cands)
            ext_key_map_s2: dict[str, int] = (
                {k: idx for idx, k in enumerate(assets.ext_keys) if k}
                if (getattr(assets.cat, "x", 0) > 0 and assets.ext_keys)
                else {}
            )
            s2_stream_chunk = 512
            s2_serve_mod = (
                importlib.import_module("casmi.models.s2v6.serve")
                if (assets.s2v6_model is not None and cfg.s2v6_ckpt)
                else None
            )
            for st_lo in range(0, len(s2_active), s2_stream_chunk):
                if (not return_s2_pack) and (not strict) and deadline_exceeded(margin_s=120.0):
                    break
                ch_active = s2_active[st_lo : st_lo + s2_stream_chunk]
                sel_idx_list: list[np.ndarray] = []
                iso_keep_loc: list[np.ndarray | None] = []
                sel_smis_list: list[list[str]] = []
                sel_keys_list: list[list[str]] = []
                sel_rows_list: list[np.ndarray] = []
                for q_i in ch_active:
                    n_c = len(cand_smis[q_i])
                    has_iso_q = cfg.use_isophys and not iso_skipped_deadline and len(cand_iso[q_i]) == n_c
                    has_an_q = cfg.use_analog and len(cand_an[q_i]) == n_c
                    eff_wx_q = eff_w_cross_post if has_iso_q else cfg.w_cross
                    base_q = cand_s1[q_i] + eff_wx_q * cand_cross[q_i]
                    ks_q = (
                        cand_keys[q_i]
                        if len(cand_keys[q_i]) == n_c
                        else [_cached_metric_key(s) for s in cand_smis[q_i]]
                    )
                    rank_q = _compute_candidate_scores(
                        cfg,
                        base_q,
                        cand_prior[q_i],
                        cand_iso[q_i],
                        cand_an[q_i],
                        has_iso_i=has_iso_q,
                        has_an_i=has_an_q,
                        cand_iso_valid_i=cand_iso_valid[q_i],
                        cat_keys=ks_q,
                        cand_iso_ll_gen_i=cand_iso_ll_gen[q_i],
                        cand_iso_bilat_i=cand_iso_bilat[q_i],
                        cand_iso_slate_i=cand_iso_slate[q_i],
                    )
                    if q_i in iso_sel_by_mol:
                        iso_s = iso_sel_by_mol[q_i]
                        if len(iso_s) <= max_c_s2:
                            sel = iso_s
                            iso_keep_loc.append(None)
                        else:
                            inj_set = set(c1_injected_pos.get(q_i, ()))
                            inj_loc = [j for j, p in enumerate(iso_s.tolist()) if int(p) in inj_set]
                            oth_loc = [j for j, p in enumerate(iso_s.tolist()) if int(p) not in inj_set]
                            oth_ord = sorted(oth_loc, key=lambda j: float(rank_q[int(iso_s[j])]), reverse=True)
                            keep_l = np.asarray((inj_loc + oth_ord)[:max_c_s2], dtype=np.int64)
                            keep_l.sort()
                            sel = iso_s[keep_l]
                            iso_keep_loc.append(keep_l)
                    else:
                        sel = np.argsort(-rank_q, kind="stable")[:max_c_s2]
                        iso_keep_loc.append(None)
                    sel_idx_list.append(sel)
                    s_smis = [cand_smis[q_i][int(p)] for p in sel.tolist()]
                    sel_smis_list.append(s_smis)
                    s_keys = [ks_q[int(p)] for p in sel.tolist()]
                    sel_keys_list.append(s_keys)
                    cr_q = cand_cat_rows[q_i]
                    if len(cr_q) < n_c:
                        cr_q = np.concatenate([cr_q, np.full(n_c - len(cr_q), -1, dtype=np.int64)])
                    cr_sel_q = cr_q[sel].copy()
                    qm_q = query_mass[q_i]
                    for ci in np.flatnonzero(cr_sel_q < 0).tolist():
                        cr_sel_q[ci] = _lookup_catalogue_row_for_smiles(
                            s_smis[ci], s_keys[ci], qm_q, assets, cfg, ext_key_map_s2
                        )
                    sel_rows_list.append(cr_sel_q)

                bag_rich_list: list[dict[str, np.ndarray] | None] = [None] * len(ch_active)
                miss_loc_idx: list[int] = []
                miss_pos_in_sel: list[np.ndarray] = []
                miss_smis_list: list[list[str]] = []
                for loc_i, q_i in enumerate(ch_active):
                    sel = sel_idx_list[loc_i]
                    br_q = cand_bag_rich[q_i]
                    cand_bag_rich[q_i] = None
                    if br_q is not None:
                        n_br = int(br_q["s1_terms"].shape[0])
                        in_br = sel < n_br
                        if in_br.all():
                            bag_rich_list[loc_i] = {bk: bv[sel] for bk, bv in br_q.items()}
                        else:
                            k_i = len(sel)
                            d_m: dict[str, np.ndarray] = {}
                            for bk, bv in br_q.items():
                                arr = np.zeros((k_i, *bv.shape[1:]), dtype=bv.dtype)
                                if in_br.any():
                                    arr[in_br] = bv[sel[in_br]]
                                d_m[bk] = arr
                            bag_rich_list[loc_i] = d_m
                            miss_p = np.flatnonzero(~in_br)
                            miss_loc_idx.append(loc_i)
                            miss_pos_in_sel.append(miss_p)
                            miss_smis_list.append([sel_smis_list[loc_i][int(j)] for j in miss_p.tolist()])
                    elif bag_models and bag_spectra_ref is not None and bag_scans_by_mid is not None:
                        miss_loc_idx.append(loc_i)
                        miss_pos_in_sel.append(np.arange(len(sel), dtype=np.int64))
                        miss_smis_list.append(sel_smis_list[loc_i])

                if miss_loc_idx and bag_models and bag_spectra_ref is not None and bag_scans_by_mid is not None:
                    sm_mod = importlib.import_module("casmi.models.inverse.bag.smiles_score")
                    s2_chunk = 128
                    for ch_lo in range(0, len(miss_loc_idx), s2_chunk):
                        ch_hi = min(ch_lo + s2_chunk, len(miss_loc_idx))
                        ch_locs = miss_loc_idx[ch_lo:ch_hi]
                        ch_q = [ch_active[li] for li in ch_locs]
                        sel_scans = np.stack([bag_scans_by_mid[mol_ids[q_i]] for q_i in ch_q], axis=0)
                        sel_mass = np.array([query_mass[q_i] for q_i in ch_q], dtype=np.float64)
                        _, _, br_out = sm_mod.score_smiles_candidates_ensemble(
                            bag_models,
                            bag_spectra_ref,
                            sel_scans,
                            sel_mass,
                            miss_smis_list[ch_lo:ch_hi],
                            device,
                            workers=shard_workers(4),
                            score_cross=True,
                            stage_gpu=stage_gpu,
                            return_rich=True,
                        )
                        for li, mp_arr, br_d in zip(
                            ch_locs, miss_pos_in_sel[ch_lo:ch_hi], br_out, strict=True
                        ):
                            cur = bag_rich_list[li]
                            if cur is None:
                                bag_rich_list[li] = br_d
                            else:
                                for bk, bv in br_d.items():
                                    if bk in cur:
                                        cur[bk][mp_arr] = bv
                        _clear_cuda_cache(device)

                words_for_tan = [
                    (
                        br["words"]
                        if (br is not None and "words" in br)
                        else np.zeros((len(sel_idx_list[li]), 0), dtype=np.uint64)
                    )
                    for li, br in enumerate(bag_rich_list)
                ]
                try:
                    tan7_list = s2_pack_mod.seven_bank_tanimoto_gpu_batch(words_for_tan, device)
                except torch.cuda.OutOfMemoryError:
                    _clear_cuda_cache(device)
                    tan7_list = [s2_pack_mod.seven_bank_tanimoto_np(w) for w in words_for_tan]

                flat_smis = [s for sl in sel_smis_list for s in sl]
                flat_md, flat_forms = s2_pack_mod.compute_intrinsic_mol_desc_and_formulas(
                    flat_smis, workers=shard_workers(8 if not _is_low_vram_cuda(device) else 4)
                )
                built_packs: list[dict[str, np.ndarray]] = []
                off_s = 0
                for loc_i, q_i in enumerate(ch_active):
                    sel = sel_idx_list[loc_i]
                    k_i = len(sel)
                    md_i = flat_md[off_s : off_s + k_i]
                    forms_i = flat_forms[off_s : off_s + k_i]
                    off_s += k_i
                    f_map: dict[str, int] = {}
                    fids_i = np.empty(k_i, dtype=np.int64)
                    for ci, fs in enumerate(forms_i):
                        if not fs:
                            fids_i[ci] = -(ci + 1)
                        else:
                            fid = f_map.get(fs)
                            if fid is None:
                                fid = len(f_map)
                                f_map[fs] = fid
                            fids_i[ci] = fid
                    cr_sel = sel_rows_list[loc_i]
                    has_cat = (cr_sel >= 0) & (cr_sel < assets.cat.prior.shape[0])
                    cat_pr_i = np.zeros((k_i, assets.cat.prior.shape[1]), dtype=np.float32)
                    if has_cat.any():
                        cat_pr_i[has_cat] = np.asarray(assets.cat.prior[cr_sel[has_cat]], dtype=np.float32)
                    bio_i = s2_pack_mod.extract_bio_prior(cat_pr_i, has_cat, md_i)

                    iso_sub: dict[str, np.ndarray] | None = None
                    ir_full = iso_res_by_mol.pop(q_i, None)
                    if ir_full is not None:
                        kl = iso_keep_loc[loc_i]
                        if kl is None:
                            iso_sub = ir_full
                        else:
                            n_full = len(iso_sel_by_mol[q_i])
                            iso_sub = {
                                k_: (v_[kl] if isinstance(v_, np.ndarray) and v_.shape[0] == n_full else v_)
                                for k_, v_ in ir_full.items()
                                if k_ != "rich"
                            }
                            if isinstance(ir_full.get("rich"), dict):
                                iso_sub["rich"] = {
                                    rk_: (
                                        rv_[kl]
                                        if (
                                            isinstance(rv_, np.ndarray)
                                            and rk_ not in ("peak_bag", "iso_models_score", "iso_models_ll_gen")
                                            and rv_.shape[0] == n_full
                                        )
                                        else (
                                            rv_[:, kl]
                                            if (
                                                isinstance(rv_, np.ndarray)
                                                and rk_ in ("iso_models_score", "iso_models_ll_gen")
                                                and rv_.shape[1] == n_full
                                            )
                                            else rv_
                                        )
                                    )
                                    for rk_, rv_ in ir_full["rich"].items()
                                }

                    an_prop_i = an_refs_i = an_tm2_i = an_tmu_i = an_fco_i = None
                    ar_d = analog_rich_by_mol.pop(q_i, None)
                    if ar_d is not None:
                        an_prop_i = {pk_nm: pv[sel] for pk_nm, pv in ar_d["prop"].items()}
                        an_refs_i = ar_d["refs"]
                        an_tm2_i = ar_d["t_m2"][sel]
                        an_tmu_i = ar_d["t_multi"][sel]
                        an_fco_i = ar_d["f_cons"][sel]

                    pk = s2_pack_mod.pack_bag_s2v6(
                        cand_keys=sel_keys_list[loc_i],
                        formula_ids=fids_i,
                        bag_s1=cand_s1[q_i][sel],
                        bag_cross=cand_cross[q_i][sel],
                        bag_rich=bag_rich_list[loc_i],
                        iso_res=iso_sub,
                        analog_prop=an_prop_i,
                        analog_refs=an_refs_i,
                        analog_t_m2=an_tm2_i,
                        analog_t_multi=an_tmu_i,
                        analog_f_cons=an_fco_i,
                        mol_desc=md_i,
                        bio_prior=bio_i,
                        withhold_own_analog=cfg.analog_withhold_own,
                        max_peaks=int(cfg.s2v6_max_peaks),
                        tan7_precomputed=tan7_list[loc_i],
                        query_mass=float(query_mass[q_i]),
                        n_cands_raw=len(cand_smis[q_i]),
                        formulas=forms_i,
                    )
                    built_packs.append(pk)
                    if s2_packs_out is not None:
                        s2_packs_out[mol_ids[q_i]] = {
                            "pack": pk,
                            "cand_keys": sel_keys_list[loc_i],
                            "cand_smis": sel_smis_list[loc_i],
                            "sel_pos": sel,
                        }

                if s2_serve_mod is not None and assets.s2v6_model is not None and built_packs:
                    s2_scored = False
                    s2_j: list[np.ndarray] = []
                    s2_ab = np.zeros(len(built_packs), dtype=np.float64)
                    for try_bs in (0, 16):
                        try:
                            with _staged_on_device([assets.s2v6_model], device, stage_gpu):
                                s2_j, _, s2_ab = s2_serve_mod.score_s2v6_packs(
                                    assets.s2v6_model,
                                    built_packs,
                                    device,
                                    batch_bags=try_bs,
                                    alpha_bio=cfg.s2v6_alpha_bio,
                                    zero_prior=cfg.s2v6_zero_prior,
                                )
                            s2_scored = True
                            break
                        except torch.cuda.OutOfMemoryError as exc:
                            _clear_cuda_cache(device)
                            if try_bs == 16:
                                if strict:
                                    raise
                                errors.append(f"s2v6_oom: {type(exc).__name__}: {exc}")
                    _clear_cuda_cache(device)
                    if s2_scored:
                        for loc_i, q_i in enumerate(ch_active):
                            sel = sel_idx_list[loc_i]
                            n_c = len(cand_smis[q_i])
                            sc_sel = np.asarray(s2_j[loc_i], dtype=np.float64)
                            fill_v = (float(np.min(sc_sel)) - 20.0) if len(sc_sel) > 0 else -40.0
                            full_s2 = np.full(n_c, fill_v, dtype=np.float64)
                            full_s2[sel] = sc_sel
                            cand_s2_score[q_i] = full_s2
                            s2_absent_logit[q_i] = float(s2_ab[loc_i])
                del bag_rich_list, built_packs, words_for_tan, tan7_list
    cand_bag_rich.clear()
    iso_res_by_mol.clear()
    analog_rich_by_mol.clear()

    online_c3_cands: dict[str, list[dict]] = {}
    c3_online_stats: dict | None = None
    c3_cat_ll_gen: dict[str, float | None] = {}
    if c3_mode == "online" and cfg.c3_max_inject > 0 and assets.c3_online_engine is not None:
        c3_active_idx = [i for i in range(n_mols) if not degraded_flags[i] and i not in error_msgs]
        if c3_active_idx:
            missing_rb_idx = [i for i in c3_active_idx if i not in raw_bags_by_idx]
            if missing_rb_idx:
                c3_any_pre_dn = any(
                    bool(getattr(getattr(m, "cfg", None), "pre_denoise_abc_iso", False)) for m in iso_models
                )
                c3_mpk = (
                    None
                    if c3_any_pre_dn
                    else (
                        max(int(getattr(getattr(m, "cfg", None), "eval_max_peaks", cfg.max_peaks)) for m in iso_models)
                        if iso_models
                        else cfg.max_peaks
                    )
                )
                extra_rb = _extract_raw_scans_clean(
                    df,
                    iso_selected_groups,
                    missing_rb_idx,
                    max_scans=eff_iso_max_scans,
                    max_peaks=c3_mpk,
                    above_precursor_da=cfg.above_precursor_da,
                    shift_pos=resolved_shift,
                    sel_cols=sel_cols,
                )
                for q_i, rb in zip(missing_rb_idx, extra_rb, strict=True):
                    raw_bags_by_idx[q_i] = rb
            c3_mids = [mol_ids[i] for i in c3_active_idx]
            c3_q_scans = {mol_ids[i]: raw_bags_by_idx.get(i, []) for i in c3_active_idx}
            c3_q_mass = {mol_ids[i]: query_mass[i] for i in c3_active_idx}
            c3_c1_s1: dict[str, float] = {}
            c3_cat_iso: dict[str, float | None] = {}
            c3_cat_top_smis: dict[str, list[str]] = {}
            c3_cat_keys: dict[str, set[str]] = {}
            c3_cat_smi_to_key: dict[str, str] = {}
            for i in c3_active_idx:
                mid = mol_ids[i]
                gh = c1_hits_map.get(mid)
                if gh:
                    if cfg.use_c1_gate and assets.c1_gate_model is not None:
                        c3_c1_s1[mid] = max(
                            (float(assets.c1_gate_model.predict_prob(h)) for h in gh[:c1_top_lib]),
                            default=0.0,
                        )
                    else:
                        c3_c1_s1[mid] = (
                            max(
                                (
                                    max(float(h["s1"]), float(h.get("s_noprec", 0.0)), float(h.get("modcos_nl", 0.0)))
                                    for h in gh[:c1_top_lib]
                                ),
                                default=0.0,
                            )
                            if c1_is_v3
                            else float(gh[0]["s1"])
                        )
                else:
                    c3_c1_s1[mid] = 0.0
                smis_i = cand_smis[i]
                keys_i = cand_keys[i] if len(cand_keys[i]) == len(smis_i) else [_cached_metric_key(s) for s in smis_i]
                n_c = len(smis_i)
                if n_c > 0:
                    has_iso_i = cfg.use_isophys and not iso_skipped_deadline and len(cand_iso[i]) == n_c
                    has_an_i = cfg.use_analog and len(cand_an[i]) == n_c
                    eff_wx_i = eff_w_cross_post if has_iso_i else cfg.w_cross
                    base_i = cand_s1[i] + eff_wx_i * cand_cross[i]
                    if cand_s2_score[i] is not None:
                        sc_i = cand_s2_score[i]
                    else:
                        sc_i = _compute_candidate_scores(
                            cfg,
                            base_i,
                            cand_prior[i],
                            cand_iso[i],
                            cand_an[i],
                            has_iso_i=has_iso_i,
                            has_an_i=has_an_i,
                            cand_iso_ll_gen_i=cand_iso_ll_gen[i],
                            cand_iso_bilat_i=cand_iso_bilat[i],
                            cand_iso_slate_i=cand_iso_slate[i],
                            cand_iso_valid_i=cand_iso_valid[i],
                            cat_keys=keys_i,
                        )
                    ord_i = np.argsort(-sc_i, kind="stable")
                    top_i = int(ord_i[0])
                    has_iso_gen_i = has_iso_i and len(cand_iso_gen[i]) == n_c
                    if has_iso_gen_i:
                        top_lg = float(cand_iso_gen[i][top_i])
                        if math.isfinite(top_lg):
                            c3_cat_ll_gen[mid] = top_lg
                            c3_cat_iso[mid] = float(cand_iso[i][top_i])
                        else:
                            c3_cat_ll_gen[mid] = None
                            c3_cat_iso[mid] = None
                    else:
                        c3_cat_ll_gen[mid] = None
                        c3_cat_iso[mid] = float(cand_iso[i][top_i]) if has_iso_i else None
                    top_pos = [int(p) for p in ord_i[:16].tolist() if smis_i[int(p)]]
                    c3_cat_top_smis[mid] = [smis_i[p] for p in top_pos]
                    for p in top_pos:
                        if keys_i[p] and smis_i[p] not in c3_cat_smi_to_key:
                            c3_cat_smi_to_key[smis_i[p]] = keys_i[p]
                    c3_cat_keys[mid] = {k for k in keys_i if k}
                else:
                    c3_cat_iso[mid] = None
                    c3_cat_ll_gen[mid] = None
                    c3_cat_top_smis[mid] = []
                    c3_cat_keys[mid] = set()
            c3_rem_rows = mask.removed_rows if mask is not None else None
            c3_rem_keys_raw = set(mask.removed_keys) if (mask is not None and mask.removed_keys) else None
            need_aliases = assets.analog_index is not None and (
                bool(c3_rem_keys_raw) or bool(mask is not None and mask.per_mol_removed_keys)
            )
            c3_mk_aliases = _get_analog_mk_aliases(assets) if need_aliases else None
            c3_rem_keys = _expand_analog_removed_keys(assets.analog_index, c3_rem_keys_raw, c3_mk_aliases)
            c3_per_mol: dict[str, set[str]] | None = None
            if mask is not None and mask.per_mol_removed_keys:
                c3_per_mol = {
                    m_k: (_expand_analog_removed_keys(assets.analog_index, set(ks), c3_mk_aliases) or set())
                    for m_k, ks in mask.per_mol_removed_keys.items()
                }
            try:
                c3_gen_kw: dict[str, object] = {
                    "c1_s1_by_mid": c3_c1_s1,
                    "cat_top1_iso_by_mid": c3_cat_iso,
                    "cat_top1_ll_gen_by_mid": c3_cat_ll_gen,
                    "cat_top_smis_by_mid": c3_cat_top_smis,
                    "cat_keys_by_mid": c3_cat_keys,
                    "analog_neighbors_by_mid": analog_neighbors_by_mol,
                    "bag_spectra": bag_spectra_ref,
                    "bag_scans_by_mid": bag_scans_by_mid,
                    "removed_rows": c3_rem_rows,
                    "removed_keys": c3_rem_keys,
                    "per_mol_removed_keys": c3_per_mol,
                    "strict": strict,
                    "iso_tta_ppm": cfg.iso_tta_ppm,
                    "iso_tta_ce": cfg.iso_tta_ce,
                    "iso_pair_budget": eff_iso_pair_budget,
                    "stage_gpu": stage_gpu,
                }
                c3_gen_sig = inspect.signature(assets.c3_online_engine.generate_and_score).parameters
                if c3_cat_smi_to_key and "cat_smi_to_key" in c3_gen_sig:
                    c3_gen_kw["cat_smi_to_key"] = c3_cat_smi_to_key
                online_c3_cands, c3_online_stats = assets.c3_online_engine.generate_and_score(
                    c3_mids,
                    c3_q_scans,
                    c3_q_mass,
                    **c3_gen_kw,
                )
            except Exception as exc:
                if strict:
                    raise
                errors.append(f"c3_online: {exc}")
                online_c3_cands = {}
                c3_online_stats = {"failed": True, "error": str(exc)}

    ranked_smiles: dict[str, list[str]] = {}
    ranked_keys: dict[str, list[str]] = {}
    n_fallbacks = 0
    deadline_degraded = 0
    inter_mols: dict[str, dict] = {}
    c3_oof_rows: list[dict[str, object]] | None = [] if return_c3_oof else None

    for i, mid in enumerate(mol_ids):
        if degraded_flags[i]:
            deadline_degraded += 1
            smis_25, keys_25 = _dedup_top_k_with_keys((), k=MAX_RANK)
            ranked_smiles[mid] = smis_25
            ranked_keys[mid] = keys_25
            if return_intermediates:
                inter_mols[mid] = {
                    "cand_keys": [],
                    "cand_scores": [],
                    "c1_hits": [],
                    "analog_neighbors": [],
                    "status": "deadline_degraded",
                }
            if c3_oof_rows is not None:
                c3_oof_rows.append(_empty_c3_oof_row(mid))
            continue
        if i in error_msgs:
            n_fallbacks += 1
            errors.append(error_msgs[i])
            smis_25, keys_25 = _dedup_top_k_with_keys((), k=MAX_RANK)
            ranked_smiles[mid] = smis_25
            ranked_keys[mid] = keys_25
            if return_intermediates:
                inter_mols[mid] = {
                    "cand_keys": [],
                    "cand_scores": [],
                    "c1_hits": [],
                    "analog_neighbors": [],
                    "status": "error",
                }
            if c3_oof_rows is not None:
                c3_oof_rows.append(_empty_c3_oof_row(mid))
            continue

        try:
            smis = cand_smis[i]
            ghits = c1_hits_map.get(mid)
            if c3_mode == "online":
                gen_cands = online_c3_cands.get(mid)
            elif c3_mode == "static" and assets.c3_candidates is not None:
                gen_cands = assets.c3_candidates.get(mid)
            else:
                gen_cands = None
            if not smis and not ghits and not gen_cands:
                n_fallbacks += 1
                smis_25, keys_25 = _dedup_top_k_with_keys((), k=MAX_RANK)
                ranked_smiles[mid] = smis_25
                ranked_keys[mid] = keys_25
                if return_intermediates:
                    inter_mols[mid] = {
                        "cand_keys": [],
                        "cand_scores": [],
                        "c1_hits": [],
                        "analog_neighbors": analog_neighbors_by_mol.get(mid, []),
                        "status": "fallback",
                    }
                if c3_oof_rows is not None:
                    c3_oof_rows.append(_empty_c3_oof_row(mid))
                continue

            n_c = len(smis)
            cat_keys = cand_keys[i] if len(cand_keys[i]) == n_c else [_cached_metric_key(s) for s in smis]
            has_iso_i = cfg.use_isophys and not iso_skipped_deadline and len(cand_iso[i]) == n_c and n_c > 0
            has_an_i = cfg.use_analog and len(cand_an[i]) == n_c and n_c > 0
            eff_wx_i = eff_w_cross_post if has_iso_i else cfg.w_cross
            base_i = cand_s1[i] + eff_wx_i * cand_cross[i]
            if cand_s2_score[i] is not None:
                sc = cand_s2_score[i]
            else:
                sc = _compute_candidate_scores(
                    cfg,
                    base_i,
                    cand_prior[i],
                    cand_iso[i],
                    cand_an[i],
                    has_iso_i=has_iso_i,
                    has_an_i=has_an_i,
                    cand_iso_ll_gen_i=cand_iso_ll_gen[i],
                    cand_iso_bilat_i=cand_iso_bilat[i],
                    cand_iso_slate_i=cand_iso_slate[i],
                    cand_iso_valid_i=cand_iso_valid[i],
                    cat_keys=cat_keys,
                )
            key_to_smi: dict[str, str] = {}
            smi_to_key: dict[str, str] = {}
            for k_s, s in zip(cat_keys, smis, strict=True):
                if s:
                    key_to_smi.setdefault(k_s, s)
                    smi_to_key.setdefault(s, k_s)

            c1_prob = 0.0
            c1_hit_probs: list[float] | None = None
            if cfg.use_c1_gate and assets.c1_gate_model is not None and ghits:
                if return_c3_oof:
                    c1_hit_probs = [float(assets.c1_gate_model.predict_prob(h)) for h in ghits[:c1_top_lib]]
                    c1_prob = max(c1_hit_probs, default=0.0)
                else:
                    c1_prob = max(
                        (float(assets.c1_gate_model.predict_prob(h)) for h in ghits[:c1_top_lib]),
                        default=0.0,
                    )

            use_bayesian = c3_interleave == "bayesian"
            ran_bayes_c3 = False
            ranked_keys_pre: list[str] = []
            ranked_smis_pre: list[str] = []

            b_params = _resolve_bayesian_params(assets, cfg) if use_bayesian else assets.c3_bayesian_params
            if use_bayesian and cand_s2_score[i] is not None and assets.c3_bayesian_params_custom is not True:
                b_params = replace(
                    b_params,
                    margin_scale=float(c3_gate.DEFAULT_BAYESIAN_INTERLEAVE.margin_scale),
                    temp_cat=1.0,
                )
            oof_row = (
                _build_c3_oof_row(
                    mid,
                    cat_keys,
                    sc,
                    cand_s1[i],
                    cand_cross[i],
                    cand_prior[i],
                    cand_iso[i],
                    cand_iso_gen[i],
                    cand_an[i],
                    has_iso_i=has_iso_i,
                    has_an_i=has_an_i,
                    c3_cat_ll_gen_mid=c3_cat_ll_gen.get(mid),
                    c1_prob=c1_prob,
                    ghits=ghits,
                    c1_hit_probs=c1_hit_probs,
                    c1_top_lib=c1_top_lib,
                    gen_cands=gen_cands,
                    use_bayesian=use_bayesian,
                    b_params=b_params,
                    c3_params=assets.c3_params,
                    c3_splice_score=cfg.c3_splice_score,
                    cand_iso_ll_gen_i=cand_iso_ll_gen[i],
                    cand_iso_bilat_i=cand_iso_bilat[i],
                    cand_iso_slate_i=cand_iso_slate[i],
                    cand_iso_explained_i=cand_iso_explained[i],
                    cand_an_tan_i=cand_an_tan[i],
                )
                if return_c3_oof
                else None
            )
            if (
                c3_mode != "off"
                and cfg.c3_max_inject > 0
                and gen_cands
                and use_bayesian
                and float(c1_prob) < b_params.c1_veto
            ):
                top_cat_idx = int(np.argmax(sc)) if n_c > 0 else -1
                cat_top1_prior = (
                    float(cand_prior[i][top_cat_idx])
                    if (top_cat_idx >= 0 and len(cand_prior[i]) == n_c)
                    else 0.0
                )
                cat_top1_ll_gen: float | None = c3_cat_ll_gen.get(mid)
                if (
                    cat_top1_ll_gen is None
                    and top_cat_idx >= 0
                    and has_iso_i
                    and len(cand_iso_gen[i]) == n_c
                ):
                    lg_c = float(cand_iso_gen[i][top_cat_idx])
                    if math.isfinite(lg_c):
                        cat_top1_ll_gen = lg_c
                cat_top1_explained_v: float | None = None
                if top_cat_idx >= 0 and has_iso_i and len(cand_iso_explained[i]) == n_c:
                    exp_c = float(cand_iso_explained[i][top_cat_idx])
                    if math.isfinite(exp_c):
                        cat_top1_explained_v = exp_c
                cat_top1_bag_v: float | None = None
                if top_cat_idx >= 0 and len(cand_s1[i]) == n_c:
                    s1_c = float(cand_s1[i][top_cat_idx])
                    cr_c = float(cand_cross[i][top_cat_idx]) if len(cand_cross[i]) == n_c else 0.0
                    if math.isfinite(s1_c):
                        cat_top1_bag_v = s1_c + (cr_c if math.isfinite(cr_c) else 0.0)
                cat_top1_an_v: float | None = None
                if top_cat_idx >= 0 and has_an_i and len(cand_an[i]) == n_c:
                    an_c = float(cand_an[i][top_cat_idx])
                    if math.isfinite(an_c):
                        cat_top1_an_v = an_c
                g_keys: list[str] = []
                g_s1: list[float] = []
                g_cr: list[float] = []
                g_iso: list[float] = []
                g_ll_gen: list[float] = []
                g_an: list[float] = []
                g_pms3: list[float] = []
                g_prior: list[float] = []
                g_iso_ok: list[bool] = []
                cat_anchor_iso_joint: float | None = None
                cat_anchor_ll_gen_joint: float | None = None
                for gc in gen_cands:
                    if cat_anchor_iso_joint is None and gc.get("cat_anchor_iso_joint") is not None:
                        anc_v = _safe_float(gc.get("cat_anchor_iso_joint"), float("nan"))
                        if math.isfinite(anc_v):
                            cat_anchor_iso_joint = anc_v
                    if cat_anchor_ll_gen_joint is None and gc.get("cat_anchor_ll_gen_joint") is not None:
                        anc_lg = _safe_float(gc.get("cat_anchor_ll_gen_joint"), float("nan"))
                        if math.isfinite(anc_lg):
                            cat_anchor_ll_gen_joint = anc_lg
                    gsmi = str(gc.get("smiles") or "")
                    if not gsmi:
                        continue
                    gk = str(gc.get("key") or "") or _cached_metric_key(gsmi)
                    s1_v = _safe_float(gc.get("s1"), 0.0)
                    cr_v = _safe_float(gc.get("cross"), 0.0)
                    isok_v = bool(gc.get("iso_valid", True))
                    iso_v = _safe_float(gc.get("iso"), 0.0) if isok_v else 0.0
                    lg_raw = gc.get("ll_gen")
                    lg_v = _safe_float(lg_raw, float("nan")) if (isok_v and lg_raw is not None) else float("nan")
                    an_v = _safe_float(gc.get("an"), 0.0)
                    pms3_v = _safe_float(gc.get("pms3"), 0.0)
                    pr_v = _safe_float(gc.get("prior"), 0.0)
                    if cfg.c3_splice_score is not None:
                        w_iso_chk = b_params.w_iso_rank if (has_iso_i and isok_v) else 0.0
                        rank_sc = (
                            b_params.w_s1_rank * s1_v
                            + b_params.w_cross_rank * cr_v
                            + w_iso_chk * iso_v
                            + b_params.w_an_rank * an_v
                            + b_params.w_pms3_rank * pms3_v
                            + b_params.w_prior_rank * pr_v
                        )
                        if rank_sc < cfg.c3_splice_score:
                            continue
                    key_to_smi.setdefault(gk, gsmi)
                    smi_to_key.setdefault(gsmi, gk)
                    g_keys.append(gk)
                    g_s1.append(s1_v)
                    g_cr.append(cr_v)
                    g_iso.append(iso_v)
                    g_ll_gen.append(lg_v)
                    g_an.append(an_v)
                    g_pms3.append(pms3_v)
                    g_prior.append(pr_v)
                    g_iso_ok.append(isok_v)
                if g_keys:
                    valid_isos = [v for v, ok_v in zip(g_iso, g_iso_ok, strict=True) if ok_v and np.isfinite(v)]
                    c3_has_iso = bool(has_iso_i and valid_isos)
                    if c3_has_iso and not all(g_iso_ok):
                        iso_floor = float(min(valid_isos)) - 1.0
                        g_iso = [v if ok_v else iso_floor for v, ok_v in zip(g_iso, g_iso_ok, strict=True)]
                    cat_best_by_k: dict[str, tuple[float, float]] = {}
                    for idx_c in range(n_c):
                        ck_c = cat_keys[idx_c]
                        sc_c = float(sc[idx_c])
                        iso_c = float(cand_iso[i][idx_c]) if has_iso_i else 0.0
                        prev_c = cat_best_by_k.get(ck_c)
                        if prev_c is None or sc_c > prev_c[0]:
                            cat_best_by_k[ck_c] = (sc_c, iso_c)
                    cat_k_b = list(cat_best_by_k.keys())
                    cat_s_b = np.array([cat_best_by_k[k][0] for k in cat_k_b], dtype=np.float64)
                    cat_i_b = np.array([cat_best_by_k[k][1] for k in cat_k_b], dtype=np.float64)
                    g_pms3_arr = np.asarray(g_pms3, dtype=np.float64) if any(v != 0.0 for v in g_pms3) else None
                    g_prior_arr = np.asarray(g_prior, dtype=np.float64) if any(v != 0.0 for v in g_prior) else None
                    g_ll_gen_arr = (
                        np.asarray(g_ll_gen, dtype=np.float64) if any(math.isfinite(v) for v in g_ll_gen) else None
                    )
                    need_c1_fuse = bool(cfg.use_c1_gate and assets.c1_gate_model is not None and ghits)
                    c2c3_max_rank = max(MAX_RANK, len(cat_k_b) + len(g_keys)) if need_c1_fuse else MAX_RANK
                    c2c3_probs = c3_gate.interleave_c3_bayesian_probs(
                        cat_k_b,
                        cat_s_b,
                        cat_i_b,
                        g_keys,
                        np.asarray(g_s1, dtype=np.float64),
                        np.asarray(g_cr, dtype=np.float64),
                        np.asarray(g_iso, dtype=np.float64),
                        np.asarray(g_an, dtype=np.float64),
                        gen_pms3=g_pms3_arr,
                        gen_prior=g_prior_arr,
                        c1_prob=c1_prob,
                        cat_top1_prior=cat_top1_prior,
                        cat_anchor_iso_joint=cat_anchor_iso_joint,
                        cat_top1_ll_gen=cat_top1_ll_gen,
                        gen_ll_gen=g_ll_gen_arr,
                        cat_anchor_ll_gen=cat_anchor_ll_gen_joint,
                        cat_top1_explained=cat_top1_explained_v,
                        cat_top1_bag=cat_top1_bag_v,
                        cat_top1_an=cat_top1_an_v,
                        has_iso=c3_has_iso,
                        max_inject=cfg.c3_max_inject,
                        max_rank=c2c3_max_rank,
                        params=b_params,
                    )
                    if need_c1_fuse and assets.c1_gate_model is not None:
                        nt = max(float(assets.c1_gate_model.neural_temp), 1e-12)
                        k_c2c3 = [k_p for k_p, _ in c2c3_probs]
                        s_c2c3 = np.log(
                            np.maximum(np.array([p_p for _, p_p in c2c3_probs], dtype=np.float64), 1e-30)
                        ) / nt
                        smis_c2c3 = [key_to_smi.get(k_p, "") for k_p in k_c2c3]
                        fused = c1_gate.fuse_bayes(
                            k_c2c3,
                            s_c2c3,
                            ghits,
                            assets.c1_gate_model,
                            max_rank=MAX_RANK,
                            cat_smiles=smis_c2c3,
                            top_lib_hits=c1_top_lib,
                            mode=cfg.c1_mode,
                            eps_cat=cfg.c1_eps_cat,
                            scored_in_slate=bool(c1_injected_pos.get(i)),
                            c1_only_keys=c1_only_injected_keys.get(i),
                        )
                        for k_f, s_f, _p_f in fused:
                            if s_f:
                                key_to_smi.setdefault(k_f, s_f)
                                smi_to_key.setdefault(s_f, k_f)
                                ranked_keys_pre.append(k_f)
                                ranked_smis_pre.append(s_f)
                    else:
                        for k_p, _ in c2c3_probs:
                            s_p = key_to_smi.get(k_p)
                            if s_p:
                                ranked_keys_pre.append(k_p)
                                ranked_smis_pre.append(s_p)
                    ran_bayes_c3 = True

            if not ran_bayes_c3:
                if cfg.use_c1_gate and assets.c1_gate_model is not None:
                    fused = c1_gate.fuse_bayes(
                        cat_keys,
                        sc,
                        ghits,
                        assets.c1_gate_model,
                        max_rank=MAX_RANK,
                        cat_smiles=smis,
                        top_lib_hits=c1_top_lib,
                        mode=cfg.c1_mode,
                        eps_cat=cfg.c1_eps_cat,
                        scored_in_slate=bool(c1_injected_pos.get(i)),
                        c1_only_keys=c1_only_injected_keys.get(i),
                    )
                    for k_f, s_f, _p_f in fused:
                        if s_f:
                            key_to_smi.setdefault(k_f, s_f)
                            smi_to_key.setdefault(s_f, k_f)
                            ranked_keys_pre.append(k_f)
                            ranked_smis_pre.append(s_f)
                else:
                    ord_c = np.argsort(-sc, kind="stable") if n_c > 0 else np.zeros(0, dtype=np.int64)
                    seen_k: set[str] = set()
                    for p in ord_c.tolist():
                        s_p = smis[p]
                        if not s_p:
                            continue
                        k_p = cat_keys[p]
                        if k_p not in seen_k:
                            seen_k.add(k_p)
                            ranked_keys_pre.append(k_p)
                            ranked_smis_pre.append(s_p)

                if c3_mode != "off" and cfg.c3_max_inject > 0 and gen_cands and not use_bayesian:
                    top_cat_idx = int(np.argmax(sc)) if n_c > 0 else -1
                    cat_top1_sc = float(sc[top_cat_idx]) if top_cat_idx >= 0 else 0.0
                    cat_top1_iso = float(cand_iso[i][top_cat_idx]) if (has_iso_i and top_cat_idx >= 0) else 0.0
                    g_keys = []
                    g_s1 = []
                    g_cr = []
                    g_iso = []
                    g_an = []
                    g_pms3 = []
                    g_prior = []
                    g_iso_ok = []
                    w_pms3 = float(getattr(assets.c3_params, "w_pms3_rank", 0.0))
                    w_prior_r = float(getattr(assets.c3_params, "w_prior_rank", 0.0))
                    for gc in gen_cands:
                        gsmi = str(gc.get("smiles") or "")
                        if not gsmi:
                            continue
                        gk = str(gc.get("key") or "") or _cached_metric_key(gsmi)
                        s1_v = _safe_float(gc.get("s1"), 0.0)
                        cr_v = _safe_float(gc.get("cross"), 0.0)
                        isok_v = bool(gc.get("iso_valid", True))
                        iso_v = _safe_float(gc.get("iso"), 0.0) if isok_v else 0.0
                        an_v = _safe_float(gc.get("an"), 0.0)
                        pms3_v = _safe_float(gc.get("pms3"), 0.0)
                        pr_v = _safe_float(gc.get("prior"), 0.0)
                        if cfg.c3_splice_score is not None:
                            rank_sc = (
                                s1_v
                                + assets.c3_params.w_cross_rank * cr_v
                                + assets.c3_params.w_iso_rank * iso_v
                                + assets.c3_params.w_an_rank * an_v
                                + w_pms3 * pms3_v
                                + w_prior_r * pr_v
                            )
                            if rank_sc < cfg.c3_splice_score:
                                continue
                        key_to_smi.setdefault(gk, gsmi)
                        smi_to_key.setdefault(gsmi, gk)
                        g_keys.append(gk)
                        g_s1.append(s1_v)
                        g_cr.append(cr_v)
                        g_iso.append(iso_v)
                        g_an.append(an_v)
                        g_pms3.append(pms3_v)
                        g_prior.append(pr_v)
                        g_iso_ok.append(isok_v)
                    if g_keys:
                        c3_has_iso = bool(has_iso_i and all(g_iso_ok))
                        c3_params_eff = (
                            replace(assets.c3_params, promote_max=0)
                            if (cfg.use_isophys and not c3_has_iso)
                            else assets.c3_params
                        )
                        splice_kw: dict[str, object] = {
                            "w_bag": cfg.w_bag,
                            "w_cross": eff_w_cross_post if has_iso_i else cfg.w_cross,
                            "w_iso": cfg.w_iso if c3_has_iso else 0.0,
                            "w_an": cfg.w_an if has_an_i else 0.0,
                            "c1_prob": c1_prob,
                            "max_rank": MAX_RANK,
                            "params": c3_params_eff,
                        }
                        if any(v != 0.0 for v in g_pms3):
                            splice_kw["gen_pms3"] = np.asarray(g_pms3, dtype=np.float64)
                        if any(v != 0.0 for v in g_prior):
                            splice_kw["gen_prior"] = np.asarray(g_prior, dtype=np.float64)
                        spliced_keys = c3_gate.splice_c3_post_fusion(
                            ranked_keys_pre,
                            cat_top1_sc,
                            cat_top1_iso,
                            g_keys,
                            np.asarray(g_s1, dtype=np.float64),
                            np.asarray(g_cr, dtype=np.float64),
                            np.asarray(g_iso, dtype=np.float64),
                            np.asarray(g_an, dtype=np.float64),
                            **splice_kw,
                        )
                        ranked_smis_pre = [key_to_smi[k_s] for k_s in spliced_keys if k_s in key_to_smi]

            if not ranked_smis_pre:
                n_fallbacks += 1
            smis_25, keys_25 = _dedup_top_k_with_keys(ranked_smis_pre, k=MAX_RANK, key_by_smi=smi_to_key)
            ranked_smiles[mid] = smis_25
            ranked_keys[mid] = keys_25
            if return_intermediates:
                inter_mols[mid] = {
                    "cand_keys": cat_keys,
                    "cand_scores": sc.tolist(),
                    "c1_hits": ghits or [],
                    "analog_neighbors": analog_neighbors_by_mol.get(mid, []),
                    "s2_absent_logit": float(s2_absent_logit[i]) if cand_s2_score[i] is not None else None,
                    "status": "ok" if ranked_smis_pre else "fallback",
                }
            if c3_oof_rows is not None and oof_row is not None:
                c3_oof_rows.append(oof_row)
        except Exception as exc:
            if strict:
                raise
            n_fallbacks += 1
            errors.append(f"{mid}: {exc}")
            smis_25, keys_25 = _dedup_top_k_with_keys((), k=MAX_RANK)
            ranked_smiles[mid] = smis_25
            ranked_keys[mid] = keys_25
            if return_intermediates:
                inter_mols[mid] = {
                    "cand_keys": [],
                    "cand_scores": [],
                    "c1_hits": [],
                    "analog_neighbors": [],
                    "status": "error",
                }
            if c3_oof_rows is not None:
                c3_oof_rows.append(_empty_c3_oof_row(mid))

    peak_alloc_mb, peak_resv_mb = _cuda_peak_mem_mb(device)
    report = {
        "schema": cfg.schema,
        "stage1_kind": cfg.stage1_kind,
        "n_queries": n_mols,
        "n_fallbacks": n_fallbacks,
        "fallback_rate": n_fallbacks / max(n_mols, 1),
        "deadline_degraded_queries": deadline_degraded,
        "has_isophys": bool(cfg.use_isophys and iso_models),
        "has_isophys_analog": bool(cfg.use_isophys and iso_models and assets.isophys_analog_index is not None),
        "used_isophys_analog": bool(used_isophys_analog),
        "n_bag_models": len(bag_models) if cfg.stage1_kind == "bag" else 0,
        "n_iso_models": len(iso_models) if cfg.use_isophys else 0,
        "has_c3_writer": bool(c3_mode == "online" and assets.c3_writer_model is not None),
        "has_s2v6": bool(assets.s2v6_model is not None and cfg.s2v6_ckpt),
        "ppm": float(cfg.ppm),
        "ppm_fallback": float(cfg.ppm_fallback),
        "iso_skipped_deadline": bool(iso_skipped_deadline),
        "iso_partial_deadline_queries": int(iso_partial_deadline),
        "has_c1_gate": bool(cfg.use_c1_gate and assets.c1_gate_model is not None),
        "has_c1_neural": bool(c1_needs_neural),
        "has_c1_extlib": bool(
            cfg.use_c1_gate and cfg.use_c1_extlib and assets.c1_lib is not None and assets.has_c1_extlib
        ),
        "has_c1_massbank2026": bool(assets.c1_lib is not None and getattr(assets.c1_lib, "n_extra", 0) > 0),
        "c1_n_extra": int(getattr(assets.c1_lib, "n_extra", 0)) if assets.c1_lib is not None else 0,
        "has_analog": bool(cfg.use_analog and assets.analog_index is not None),
        "has_analog_extlib": bool(
            cfg.use_analog and cfg.use_analog_extlib and assets.analog_index is not None and assets.has_analog_extlib
        ),
        "has_c3": has_c3_flag,
        "c3_mode": c3_mode,
        "c3_interleave": c3_interleave,
        "staged_gpu_models": stage_gpu,
        "masked_spectral_ext_rows": int(n_masked_spec_ext + n_per_mol_masked_spec_ext),
        "effective_iso_pair_budget": eff_iso_pair_budget,
        "peak_cuda_allocated_mb": peak_alloc_mb,
        "peak_cuda_reserved_mb": peak_resv_mb,
        "resolved_electron_shift": bool(resolved_shift.any()),
        "electron_shift_by_instrument": dict(shift_by_inst),
        "electron_shift_support_by_instrument": dict(shift_support_by_inst),
        "amp_dtype": amp_report,
        "force_fp16": casmi_device.force_fp16(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rss_mb": rss_stats_mb(),
        "cuda_peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0,
        "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0,
        "errors": errors[:20],
        "device": str(device),
    }
    if c3_online_stats is not None:
        report["c3_online_stats"] = c3_online_stats
    return PredictionResult(
        ranked_smiles=ranked_smiles,
        ranked_keys=ranked_keys,
        report=report,
        intermediates=inter_mols if return_intermediates else None,
        c3_oof_rows=c3_oof_rows,
        s2_packs=s2_packs_out,
    )
