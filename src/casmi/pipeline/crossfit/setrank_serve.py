from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import folds, lgb_baseline, roster
from casmi.pipeline.crossfit.serve import FALLBACK_SMILES
from casmi.pipeline.crossfit.setrank import (
    FactorizedTabMSetRanker,
    FeaturePreprocessor,
    SetRankConfig,
)

BLOCK_ROWS = lgb_baseline.BLOCK_ROWS
_FOLD_CKPT_RE = re.compile(r"^fold(\d+)\.pt$")


@dataclass
class LoadedSetRankFold:
    fold: int
    model: FactorizedTabMSetRanker
    cfg: SetRankConfig
    spec_cols: list[str]
    prior_cols: list[str]
    core_engine_cols: list[str]
    cat_categories: dict[str, list[str]]
    temperature: float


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
    peak_bag_ids: np.ndarray | None = None
    peak_row_idx: np.ndarray | None = None


@dataclass(frozen=True)
class QueryBitPaths:
    query_z_rank: Path
    query_z_rank_bag_ids: Path
    query_z_rank_valid: Path


@dataclass
class QueryBitData:
    query_z_rank: np.ndarray
    query_z_rank_valid: np.ndarray
    query_z_rank_bag_ids: np.ndarray
    bag_qbit_idx: np.ndarray


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_schema(path: Path) -> tuple[dict, lgb_baseline.FeatureSchema]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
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
    base = panel_path.parent if fp_dir is None else Path(fp_dir)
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


def load_fps(
    panel_path: Path,
    fp_dir: Path | None,
    n_rows: int,
    use_tanimoto: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not use_tanimoto:
        return None, None
    paths = _resolve_fp_paths(Path(panel_path), fp_dir)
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


def _resolve_peak_paths(panel_path: Path, fp_dir: Path | None) -> PeakPaths | None:
    search_dirs = [Path(d) for d in dict.fromkeys((fp_dir, panel_path.parent)) if d is not None]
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


def _match_bag_peak_idx(peak_bag_ids: np.ndarray, ubags: np.ndarray, label: str = "peak_bag_ids") -> np.ndarray:
    ubags_i64 = np.asarray(ubags, dtype=np.int64)
    if len(ubags_i64) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(peak_bag_ids) == 0:
        raise ValueError(f"{label} is empty while panel has {len(ubags_i64)} bags")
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
        raise ValueError(f"{label} missing {n_miss}/{len(ubags_i64)} panel bags")
    return pos.astype(np.int64) if p_order is None else p_order[pos].astype(np.int64)


def load_peaks(
    panel_path: Path,
    fp_dir: Path | None,
    n_rows: int,
    ubags: np.ndarray,
    use_peaks: bool,
) -> PeakData | None:
    if not use_peaks:
        return None
    paths = _resolve_peak_paths(Path(panel_path), fp_dir)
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

    bag_peak_idx = _match_bag_peak_idx(peak_bag_ids, ubags, label=str(paths.peak_bag_ids))
    return PeakData(
        peak_cand=peak_cand,
        peak_cand_valid=peak_cand_valid,
        peak_bag_feat=peak_bag_feat,
        bag_peak_idx=bag_peak_idx,
        ref_peak_cand=ref_peak_cand,
        n_peak_channels=int(peak_cand.shape[2]),
        n_ref_peak_channels=int(ref_peak_cand.shape[2]) if ref_peak_cand is not None else 0,
        n_bag_peak_feats=int(peak_bag_feat.shape[2]),
        peak_bag_ids=peak_bag_ids,
    )


def _resolve_query_bit_paths(panel_path: Path, fp_dir: Path | None) -> QueryBitPaths | None:
    search_dirs = [Path(d) for d in dict.fromkeys((fp_dir, panel_path.parent)) if d is not None]
    stem = panel_path.stem
    for base in search_dirs:
        p_z = base / f"{stem}_query_z_rank.npy"
        p_bids = base / f"{stem}_query_z_rank_bag_ids.npy"
        p_valid = base / f"{stem}_query_z_rank_valid.npy"
        if p_z.is_file() and p_bids.is_file() and p_valid.is_file():
            return QueryBitPaths(
                query_z_rank=p_z,
                query_z_rank_bag_ids=p_bids,
                query_z_rank_valid=p_valid,
            )
        if stem == "panel" or not (base / "panel.parquet").is_file():
            d_z = base / "query_z_rank.npy"
            d_bids = base / "query_z_rank_bag_ids.npy"
            d_valid = base / "query_z_rank_valid.npy"
            if d_z.is_file() and d_bids.is_file() and d_valid.is_file():
                return QueryBitPaths(
                    query_z_rank=d_z,
                    query_z_rank_bag_ids=d_bids,
                    query_z_rank_valid=d_valid,
                )
    return None


def load_query_bits(
    panel_path: Path,
    fp_dir: Path | None,
    ubags: np.ndarray,
    use_query_bits: bool,
    *,
    required: bool = True,
) -> QueryBitData | None:
    if not use_query_bits:
        return None
    paths = _resolve_query_bit_paths(Path(panel_path), fp_dir)
    if paths is None:
        if required:
            raise FileNotFoundError(
                f"query_z_rank files not found for {panel_path} (fp_dir={fp_dir})"
            )
        return None
    z_raw = np.load(paths.query_z_rank, mmap_mode="r")
    query_z_rank = z_raw if z_raw.dtype == np.float32 else np.asarray(z_raw, dtype=np.float32)
    query_z_rank_bag_ids = np.asarray(np.load(paths.query_z_rank_bag_ids, mmap_mode="r"), dtype=np.int64)
    v_raw = np.load(paths.query_z_rank_valid, mmap_mode="r")
    query_z_rank_valid = v_raw if v_raw.dtype == np.bool_ else np.asarray(v_raw, dtype=np.bool_)

    if query_z_rank_bag_ids.ndim != 1:
        raise ValueError(
            f"{paths.query_z_rank_bag_ids} must be 1D, got shape {query_z_rank_bag_ids.shape}"
        )
    if (
        query_z_rank.ndim != 2
        or query_z_rank.shape[0] != len(query_z_rank_bag_ids)
        or query_z_rank.shape[1] < 1
    ):
        raise ValueError(
            f"{paths.query_z_rank} shape {query_z_rank.shape} inconsistent with "
            f"bag_ids ({len(query_z_rank_bag_ids)})"
        )
    if query_z_rank_valid.ndim != 1 or query_z_rank_valid.shape[0] != len(query_z_rank_bag_ids):
        raise ValueError(
            f"{paths.query_z_rank_valid} shape {query_z_rank_valid.shape} inconsistent with "
            f"bag_ids ({len(query_z_rank_bag_ids)})"
        )

    bag_qbit_idx = _match_bag_peak_idx(query_z_rank_bag_ids, ubags, label=str(paths.query_z_rank_bag_ids))
    return QueryBitData(
        query_z_rank=query_z_rank,
        query_z_rank_valid=query_z_rank_valid,
        query_z_rank_bag_ids=query_z_rank_bag_ids,
        bag_qbit_idx=bag_qbit_idx,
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
    if schema.key_col in df.columns:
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
    else:
        kid = (
            df.select(pl.col(schema.bag_col).alias("_b"))
            .select((pl.int_range(pl.len()).over("_b")).cast(pl.Int32).alias("_kid"))["_kid"]
            .to_numpy()
        )
    return np.ascontiguousarray(fid, dtype=np.int32), np.ascontiguousarray(kid, dtype=np.int32)


def _extract_raw_engines(df: pl.DataFrame, core_engine_cols: Sequence[str]) -> np.ndarray | None:
    if not core_engine_cols:
        return None
    missing = [c for c in core_engine_cols if c not in df.columns]
    if missing:
        raise ValueError(f"panel missing core_engine_cols: {missing}")
    if df.height == 0:
        return np.zeros((0, len(core_engine_cols)), dtype=np.float32)
    exprs = [pl.col(c).cast(pl.Float32).fill_nan(None).alias(c) for c in core_engine_cols]
    return np.ascontiguousarray(df.select(exprs).to_numpy(), dtype=np.float32)


def _build_cat_enums(
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    cat_categories: Mapping[str, Sequence[str]],
) -> dict[str, pl.Enum]:
    enums: dict[str, pl.Enum] = {}
    cat_set = set(schema.categorical_cols)
    for col, cats in cat_categories.items():
        if col in cat_set and col in df.columns:
            dt = df.schema[col]
            if isinstance(dt, pl.Enum) or dt in (pl.String, pl.Categorical, pl.Null):
                enums[col] = pl.Enum([str(v) for v in cats])
    return enums


def _extract_split_features(
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    starts: np.ndarray,
    ends: np.ndarray,
    spec_cols: Sequence[str],
    prior_cols: Sequence[str],
    enums: Mapping[str, pl.Enum],
) -> tuple[np.ndarray, np.ndarray]:
    _, feature_names, _ = lgb_baseline.build_features(df.head(0), schema, cat_enums=enums)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    missing_spec = [c for c in spec_cols if c not in name_to_idx]
    missing_prior = [c for c in prior_cols if c not in name_to_idx]
    if missing_spec or missing_prior:
        raise ValueError(f"panel features missing spec={missing_spec} prior={missing_prior}")
    s_arr = np.asarray([name_to_idx[c] for c in spec_cols], dtype=np.int64)
    p_arr = np.asarray([name_to_idx[c] for c in prior_cols], dtype=np.int64)
    n = df.height
    x_spec = np.empty((n, len(s_arr)), dtype=np.float32)
    x_prior = np.empty((n, len(p_arr)), dtype=np.float32)
    if n == 0:
        return x_spec, x_prior
    sizes = ends - starts
    for b0, b1 in lgb_baseline._bag_blocks(sizes, BLOCK_ROWS):
        r0, r1 = int(starts[b0]), int(ends[b1 - 1])
        m = lgb_baseline.build_features(df.slice(r0, r1 - r0), schema, cat_enums=enums)[0].to_numpy()
        x_spec[r0:r1] = m[:, s_arr]
        x_prior[r0:r1] = m[:, p_arr]
    return x_spec, x_prior


def _build_cfg_from_ckpt(ckpt: Mapping[str, object], state_dict: Mapping[str, torch.Tensor]) -> SetRankConfig:
    raw_cfg = ckpt.get("cfg")
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("checkpoint missing valid 'cfg' mapping")
    merged = dict(raw_cfg)
    if "use_substructure_consensus" not in merged:
        merged["use_substructure_consensus"] = "substruct_proj.weight" in state_dict
    if "use_prior_set_context" not in merged:
        merged["use_prior_set_context"] = "prior_tower.ctx_proj.weight" in state_dict
    if "use_bayesian_fusion" not in merged:
        merged["use_bayesian_fusion"] = "fusion_head.log_tau_s" in state_dict
    if "spec_asinh_clip" not in merged:
        merged["spec_asinh_clip"] = 6.0
    if "use_query_bits" not in merged:
        merged["use_query_bits"] = "query_bit_unary.net.3.weight" in state_dict
    if "d_qbit" not in merged:
        qbit_w = state_dict.get("query_bit_unary.net.1.weight")
        merged["d_qbit"] = int(qbit_w.shape[0]) if isinstance(qbit_w, torch.Tensor) else 48
    if "spec_att_lo" not in merged:
        merged["spec_att_lo"] = 0.55
    if "spec_att_hi" not in merged:
        merged["spec_att_hi"] = 0.85
    if "spec_noise_std" not in merged:
        merged["spec_noise_std"] = 0.30
    if "n_fusion_basis" not in merged:
        basis_w = state_dict.get("prior_tower.basis_head.weight")
        merged["n_fusion_basis"] = int(basis_w.shape[0]) if isinstance(basis_w, torch.Tensor) else 0
    if "d_fusion_spec" not in merged:
        cand_w = state_dict.get("fusion_head.cand_spec_proj.2.weight")
        if isinstance(cand_w, torch.Tensor):
            merged["d_fusion_spec"] = int(cand_w.shape[0])
        elif merged["n_fusion_basis"] > 0:
            merged["d_fusion_spec"] = 0
        else:
            merged["d_fusion_spec"] = 16
    if "fusion_dropout" not in merged:
        merged["fusion_dropout"] = 0.20
    valid_fields = SetRankConfig.__dataclass_fields__
    filtered = {k: v for k, v in merged.items() if k in valid_fields}
    return SetRankConfig(**filtered)


def load_setrank_fold(ckpt_path: Path, device: torch.device | str) -> LoadedSetRankFold:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"SetRank checkpoint not found: {path}")
    dev = torch.device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping) or "model_state_dict" not in ckpt:
        raise ValueError(f"invalid SetRank checkpoint format in {path}")
    state_dict = ckpt["model_state_dict"]
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"invalid model_state_dict in {path}")

    cfg = _build_cfg_from_ckpt(ckpt, state_dict)
    spec_cols = [str(c) for c in ckpt["spec_cols"]]
    prior_cols = [str(c) for c in ckpt["prior_cols"]]
    core_engine_cols = [str(c) for c in ckpt.get("core_engine_cols", ())]
    monotone_prior_idx = [int(i) for i in ckpt.get("monotone_prior_idx", ())]
    mono_all_raw = ckpt.get("monotone_all_idx")
    monotone_all_idx = None if mono_all_raw is None else [int(i) for i in mono_all_raw]

    spec_prep_raw = ckpt.get("spec_preprocessor")
    prior_prep_raw = ckpt.get("prior_preprocessor")
    spec_prep = FeaturePreprocessor.from_state_dict(spec_prep_raw) if isinstance(spec_prep_raw, Mapping) else None
    prior_prep = FeaturePreprocessor.from_state_dict(prior_prep_raw) if isinstance(prior_prep_raw, Mapping) else None

    model = FactorizedTabMSetRanker(
        n_spec=len(spec_cols),
        n_prior=len(prior_cols),
        n_engines=len(core_engine_cols),
        monotone_prior_idx=monotone_prior_idx,
        monotone_all_idx=monotone_all_idx,
        cfg=cfg,
        spec_preprocessor=spec_prep,
        prior_preprocessor=prior_prep,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(dev).eval()

    raw_cats = ckpt.get("cat_categories") or {}
    cat_categories = {str(k): [str(v) for v in vals] for k, vals in dict(raw_cats).items()}
    return LoadedSetRankFold(
        fold=int(ckpt.get("fold", -1)),
        model=model,
        cfg=cfg,
        spec_cols=spec_cols,
        prior_cols=prior_cols,
        core_engine_cols=core_engine_cols,
        cat_categories=cat_categories,
        temperature=float(ckpt.get("temperature", 1.0)),
    )


def _sort_panel_by_bag(df: pl.DataFrame, bag_col: str) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if bag_col not in df.columns:
        raise ValueError(f"panel missing required bag column {bag_col!r}")
    if not df[bag_col].is_sorted():
        work = df.with_row_index("_orig_row").sort(bag_col, maintain_order=True)
        orig_row = work["_orig_row"].to_numpy().astype(np.int64, copy=False)
        work = work.drop("_orig_row")
    else:
        work = df
        orig_row = np.arange(df.height, dtype=np.int64)
    n_rows = work.height
    bags = work[bag_col].to_numpy()
    starts = np.flatnonzero(np.r_[True, bags[1:] != bags[:-1]]) if n_rows else np.zeros(0, dtype=np.int64)
    ends = np.r_[starts[1:], n_rows] if n_rows else np.zeros(0, dtype=np.int64)
    ubags = bags[starts]
    bag_idx = np.repeat(np.arange(len(ubags), dtype=np.int64), ends - starts) if n_rows else np.zeros(0, dtype=np.int64)
    return work, orig_row, starts, ends, ubags, bag_idx


def _bucket_bag_groups(starts: np.ndarray, ends: np.ndarray, batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_bags = len(starts)
    if n_bags == 0:
        return []
    bag_indices = np.arange(n_bags, dtype=np.int64)
    lengths_all = ends - starts
    order = np.argsort(lengths_all, kind="stable")
    sorted_bags = bag_indices[order]
    sorted_lens = lengths_all[order]
    eff_bs = max(1, int(batch_size))
    max_padded_rows = max(eff_bs * 512, 16384)
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    i = 0
    total = len(sorted_bags)
    while i < total:
        j = i + 1
        while j < total and (j - i) < eff_bs:
            cand_max = int(sorted_lens[j])
            if (j - i + 1) * cand_max > max_padded_rows:
                break
            j += 1
        groups.append((sorted_bags[i:j], sorted_lens[i:j]))
        i = j
    return groups


@torch.inference_mode()
def score_panel_with_model(
    model: FactorizedTabMSetRanker,
    df: pl.DataFrame,
    schema: lgb_baseline.FeatureSchema,
    spec_cols: Sequence[str],
    prior_cols: Sequence[str],
    core_engine_cols: Sequence[str],
    cat_categories: Mapping[str, Sequence[str]],
    device: torch.device | str,
    *,
    fp_u8: np.ndarray | None = None,
    fp_pop: np.ndarray | None = None,
    peaks: PeakData | None = None,
    query_bits: QueryBitData | None = None,
    batch_size: int = 64,
    use_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if df.height == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    dev = torch.device(device)
    cfg = model.cfg
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != dev:
        model = model.to(dev)
    model.eval()

    work, orig_row, starts, ends, ubags, _ = _sort_panel_by_bag(df, schema.bag_col)
    n_rows = work.height
    n_bags = len(starts)

    if (cfg.use_tanimoto or cfg.use_query_bits) and fp_u8 is not None:
        if fp_u8.ndim != 2 or fp_u8.shape[0] != n_rows:
            raise ValueError(f"fp_u8 shape {fp_u8.shape} does not match df height {n_rows}")
        fp_u8_work: np.ndarray | None = np.ascontiguousarray(fp_u8[orig_row], dtype=np.uint8)
        if cfg.use_tanimoto and fp_pop is not None:
            if fp_pop.ndim != 1 or fp_pop.shape[0] != n_rows:
                raise ValueError(f"fp_pop shape {fp_pop.shape} does not match df height {n_rows}")
            fp_pop_work: np.ndarray | None = np.ascontiguousarray(fp_pop[orig_row], dtype=np.int16)
        else:
            fp_pop_work = None
    else:
        fp_u8_work = None
        fp_pop_work = None

    use_qbits_now = bool(cfg.use_query_bits)
    qbit_z: np.ndarray | None = None
    qbit_v: np.ndarray | None = None
    bag_qbit_idx: np.ndarray | None = None
    if use_qbits_now:
        if query_bits is None:
            raise ValueError("query_bits required because model has use_query_bits=True")
        if fp_u8_work is None:
            raise ValueError("fp_u8 required because model has use_query_bits=True")
        if query_bits.query_z_rank.shape[1] != fp_u8_work.shape[1] * 8:
            raise ValueError(
                f"query_z_rank width {query_bits.query_z_rank.shape[1]} != fp_u8 bits {fp_u8_work.shape[1] * 8}"
            )
        qbit_z = query_bits.query_z_rank
        qbit_v = query_bits.query_z_rank_valid
        bag_qbit_idx = _match_bag_peak_idx(query_bits.query_z_rank_bag_ids, ubags, label="query_z_rank_bag_ids")

    use_peaks_now = bool(cfg.use_peaks)
    peak_cand: np.ndarray | None = None
    peak_cand_valid: np.ndarray | None = None
    peak_bag_feat: np.ndarray | None = None
    bag_peak_idx: np.ndarray | None = None
    peak_row_idx: np.ndarray | None = None
    ref_peak_cand: np.ndarray | None = None
    if use_peaks_now:
        if peaks is None:
            raise ValueError("peaks required because model has use_peaks=True")
        if peaks.n_peak_channels != cfg.n_peak_channels:
            raise ValueError(f"peak channels {peaks.n_peak_channels} != model {cfg.n_peak_channels}")
        if peaks.n_bag_peak_feats != cfg.n_bag_peak_feats:
            raise ValueError(f"bag peak feats {peaks.n_bag_peak_feats} != model {cfg.n_bag_peak_feats}")
        peak_cand = peaks.peak_cand
        peak_cand_valid = peaks.peak_cand_valid
        peak_bag_feat = peaks.peak_bag_feat
        if len(peaks.bag_peak_idx) == n_bags:
            bag_peak_idx = peaks.bag_peak_idx
        elif peaks.peak_bag_ids is not None:
            bag_peak_idx = _match_bag_peak_idx(peaks.peak_bag_ids, ubags)
        else:
            raise ValueError(f"bag_peak_idx length {len(peaks.bag_peak_idx)} != panel bags {n_bags}")
        if peaks.peak_row_idx is not None:
            if len(peaks.peak_row_idx) != n_rows:
                raise ValueError(f"peak_row_idx length {len(peaks.peak_row_idx)} != df height {n_rows}")
            peak_row_idx = peaks.peak_row_idx[orig_row]
        else:
            if peak_cand.shape[0] != n_rows:
                raise ValueError(f"peak_cand rows {peak_cand.shape[0]} != df height {n_rows}")
            peak_row_idx = orig_row
        if cfg.n_ref_peak_channels > 0 and peaks.ref_peak_cand is not None:
            if peaks.n_ref_peak_channels != cfg.n_ref_peak_channels:
                raise ValueError(
                    f"ref peak channels {peaks.n_ref_peak_channels} != model {cfg.n_ref_peak_channels}"
                )
            ref_peak_cand = peaks.ref_peak_cand

    enums = _build_cat_enums(work, schema, cat_categories)
    x_spec, x_prior = _extract_split_features(work, schema, starts, ends, spec_cols, prior_cols, enums)
    formula_id, key_id = _compute_bag_ids(work, schema)
    raw_eng = _extract_raw_engines(work, core_engine_cols)

    peak_identity = False
    if use_peaks_now and peak_cand is not None and peak_row_idx is not None:
        peak_identity = bool(
            len(peak_row_idx) == peak_cand.shape[0]
            and np.array_equal(peak_row_idx, np.arange(len(peak_row_idx), dtype=np.int64))
        )

    oof_work = np.full(n_rows, np.nan, dtype=np.float64)
    zp_work = np.full(n_rows, np.nan, dtype=np.float64)
    null_bag = np.full(n_bags, np.nan, dtype=np.float64)

    n_spec = x_spec.shape[1]
    n_prior = x_prior.shape[1]
    n_eng = 0 if raw_eng is None else raw_eng.shape[1]
    fp_w = 0 if fp_u8_work is None else fp_u8_work.shape[1]
    groups = _bucket_bag_groups(starts, ends, batch_size)
    nb = dev.type == "cuda"

    for g_bags, g_lens in groups:
        bsz = len(g_bags)
        pad_n = _pad_len(int(g_lens.max()))
        xs = np.full((bsz, pad_n, n_spec), np.nan, dtype=np.float32)
        xp = np.full((bsz, pad_n, n_prior), np.nan, dtype=np.float32)
        val = np.zeros((bsz, pad_n), dtype=bool)
        fid = np.zeros((bsz, pad_n), dtype=np.int64)
        kid = np.zeros((bsz, pad_n), dtype=np.int64)
        re_arr = np.full((bsz, pad_n, n_eng), np.nan, dtype=np.float32) if raw_eng is not None else None
        fu_arr = np.zeros((bsz, pad_n, fp_w), dtype=np.uint8) if fp_u8_work is not None else None
        fp_arr = np.zeros((bsz, pad_n), dtype=np.int16) if fp_pop_work is not None else None

        pc: np.ndarray | None = None
        pcv: np.ndarray | None = None
        bpf: np.ndarray | None = None
        rpc: np.ndarray | None = None
        if use_peaks_now and peak_cand is not None and peak_cand_valid is not None and peak_bag_feat is not None:
            p_len = int(peak_cand.shape[1])
            c_pk = int(peak_cand.shape[2])
            f_bag = int(peak_bag_feat.shape[2])
            pc = np.zeros((bsz, pad_n, p_len, c_pk), dtype=peak_cand.dtype)
            pcv = np.zeros((bsz, pad_n), dtype=bool)
            bpf = np.zeros((bsz, p_len, f_bag), dtype=peak_bag_feat.dtype)
            if ref_peak_cand is not None:
                c_ref = int(ref_peak_cand.shape[2])
                rpc = np.zeros((bsz, pad_n, p_len, c_ref), dtype=ref_peak_cand.dtype)

        for bi, (bag_i, length) in enumerate(zip(g_bags.tolist(), g_lens.tolist(), strict=True)):
            s, e = int(starts[bag_i]), int(ends[bag_i])
            xs[bi, :length] = x_spec[s:e]
            xp[bi, :length] = x_prior[s:e]
            val[bi, :length] = True
            fid[bi, :length] = formula_id[s:e]
            kid[bi, :length] = key_id[s:e]
            if re_arr is not None and raw_eng is not None:
                re_arr[bi, :length] = raw_eng[s:e]
            if fu_arr is not None and fp_u8_work is not None:
                fu_arr[bi, :length] = fp_u8_work[s:e]
            if fp_arr is not None and fp_pop_work is not None:
                fp_arr[bi, :length] = fp_pop_work[s:e]
            if pc is not None and pcv is not None and bpf is not None:
                assert (
                    peak_cand is not None
                    and peak_cand_valid is not None
                    and peak_bag_feat is not None
                    and bag_peak_idx is not None
                )
                bpf[bi] = peak_bag_feat[int(bag_peak_idx[bag_i])]
                if peak_identity:
                    pc[bi, :length] = peak_cand[s:e]
                    pcv[bi, :length] = peak_cand_valid[s:e]
                    if rpc is not None and ref_peak_cand is not None:
                        rpc[bi, :length] = ref_peak_cand[s:e]
                else:
                    assert peak_row_idx is not None
                    r_idx = peak_row_idx[s:e]
                    pc[bi, :length] = peak_cand[r_idx]
                    pcv[bi, :length] = peak_cand_valid[r_idx]
                    if rpc is not None and ref_peak_cand is not None:
                        rpc[bi, :length] = ref_peak_cand[r_idx]

        raw_fmax = int(fid.max()) + 1 if val.any() else 1
        f_max_val = _bucket_fmax(raw_fmax)

        qz_arr: np.ndarray | None = None
        qzv_arr: np.ndarray | None = None
        if use_qbits_now and qbit_z is not None and qbit_v is not None and bag_qbit_idx is not None:
            q_idx = bag_qbit_idx[g_bags]
            qz_arr = np.ascontiguousarray(qbit_z[q_idx], dtype=np.float32)
            qzv_arr = np.ascontiguousarray(qbit_v[q_idx], dtype=np.bool_)

        xs_t = torch.from_numpy(xs).to(dev, non_blocking=nb)
        xp_t = torch.from_numpy(xp).to(dev, non_blocking=nb)
        val_t = torch.from_numpy(val).to(dev, non_blocking=nb)
        fid_t = torch.from_numpy(fid).to(dev, non_blocking=nb)
        kid_t = torch.from_numpy(kid).to(dev, non_blocking=nb)
        re_t = None if re_arr is None else torch.from_numpy(re_arr).to(dev, non_blocking=nb)
        fu_t = None if fu_arr is None else torch.from_numpy(fu_arr).to(dev, non_blocking=nb)
        fp_t = None if fp_arr is None else torch.from_numpy(fp_arr).to(dev, non_blocking=nb)
        pc_t = None if pc is None else torch.from_numpy(pc).to(dev, non_blocking=nb)
        pcv_t = None if pcv is None else torch.from_numpy(pcv).to(dev, non_blocking=nb)
        bpf_t = None if bpf is None else torch.from_numpy(bpf).to(dev, non_blocking=nb)
        rpc_t = None if rpc is None else torch.from_numpy(rpc).to(dev, non_blocking=nb)
        qz_t = None if qz_arr is None else torch.from_numpy(qz_arr).to(dev, non_blocking=nb)
        qzv_t = None if qzv_arr is None else torch.from_numpy(qzv_arr).to(dev, non_blocking=nb)

        m_spec = (~val_t.unsqueeze(-1)) | ~torch.isfinite(xs_t)
        m_prior = (~val_t.unsqueeze(-1)) | ~torch.isfinite(xp_t)
        eng_valid = None if re_t is None else (val_t.unsqueeze(-1) & torch.isfinite(re_t))

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bool(use_bf16)):
            out = model(
                x_spec=xs_t,
                m_spec=m_spec,
                x_prior=xp_t,
                m_prior=m_prior,
                valid=val_t,
                formula_id=fid_t,
                raw_eng=re_t,
                eng_valid=eng_valid,
                key_id=kid_t,
                fp_bits=fu_t,
                fp_pop=fp_t,
                f_max=f_max_val,
                peak_cand=pc_t,
                peak_cand_valid=pcv_t,
                bag_peak_feat=bpf_t,
                ref_peak_cand=rpc_t,
                query_z_rank=qz_t,
                query_z_rank_valid=qzv_t,
            )

        oof_b = out["logits"].mean(dim=1).float().cpu().numpy()
        zp_b = out["spec_logits"].mean(dim=1).float().cpu().numpy()
        nl_b = out["null_logit"].mean(dim=1).float().cpu().numpy()
        for idx_i, (bi, length) in enumerate(zip(g_bags.tolist(), g_lens.tolist(), strict=True)):
            s, e = int(starts[bi]), int(ends[bi])
            oof_work[s:e] = oof_b[idx_i, :length]
            zp_work[s:e] = zp_b[idx_i, :length]
            null_bag[bi] = float(nl_b[idx_i])

    oof_out = np.empty(n_rows, dtype=np.float64)
    zp_out = np.empty(n_rows, dtype=np.float64)
    oof_out[orig_row] = oof_work
    zp_out[orig_row] = zp_work
    return oof_out, zp_out, null_bag


def _discover_fold_checkpoints(run_dir: Path, folds_subset: Sequence[int] | None) -> list[tuple[int, Path]]:
    base = Path(run_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"run directory not found: {base}")
    if folds_subset is not None:
        target = sorted({int(k) for k in folds_subset})
        if not target:
            raise ValueError("folds_subset must be non-empty when provided")
        found: list[tuple[int, Path]] = []
        for k in target:
            p = base / f"fold{k}.pt"
            if not p.is_file():
                raise FileNotFoundError(f"missing checkpoint for fold {k}: {p}")
            found.append((k, p))
        return found
    discovered: list[tuple[int, Path]] = []
    for p in base.iterdir():
        if not p.is_file():
            continue
        m = _FOLD_CKPT_RE.match(p.name)
        if m is not None:
            discovered.append((int(m.group(1)), p))
    discovered.sort(key=lambda pair: pair[0])
    if not discovered:
        raise FileNotFoundError(f"no fold*.pt checkpoints found in {base}")
    return discovered


def _resolve_bag_folds(
    work: pl.DataFrame,
    starts: np.ndarray,
    ubags: np.ndarray,
    bag_idx: np.ndarray,
) -> np.ndarray:
    folds_df = folds.load().sort("mol_id")
    mol_ids = folds_df["mol_id"].to_numpy()
    if not np.array_equal(mol_ids, np.arange(len(mol_ids))):
        raise ValueError("folds_df mol_id must be contiguous 0..N-1")
    fold_arr = folds_df["fold"].to_numpy().astype(np.int64)
    n_bags = len(ubags)
    if n_bags == 0:
        return np.zeros(0, dtype=np.int64)
    if "mol_id" in work.columns:
        row_mol = work["mol_id"].to_numpy().astype(np.int64)
        bag_mol = row_mol[starts]
        if work.height and not np.array_equal(row_mol, bag_mol[bag_idx]):
            raise ValueError("mol_id must be constant within each bag")
    else:
        r = roster.load().select("bag", "mol_id")
        b2m = dict(zip(r["bag"].to_list(), r["mol_id"].to_list(), strict=True))
        bag_mol = np.array([int(b2m[int(b)]) for b in ubags.tolist()], dtype=np.int64)
    return fold_arr[bag_mol]


def score_panel_oof(
    run_dir: Path,
    panel_path: Path,
    schema_path: Path,
    *,
    device: torch.device | str = "cpu",
    fp_dir: Path | None = None,
    batch_size: int = 64,
    folds_subset: Sequence[int] | None = None,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    _, schema = load_schema(schema_path)
    p_path = Path(panel_path)
    raw_df = pl.read_parquet(p_path)
    n_raw = raw_df.height
    work, orig_row, starts, ends, ubags, bag_idx = _sort_panel_by_bag(raw_df, schema.bag_col)
    bag_fold = _resolve_bag_folds(work, starts, ubags, bag_idx)

    panel_folds = sorted(int(f) for f in np.unique(bag_fold).tolist())
    if folds_subset is not None:
        target_folds = sorted({int(f) for f in folds_subset})
        if not target_folds:
            raise ValueError("folds_subset must be non-empty when provided")
        keep_bags = np.flatnonzero(np.isin(bag_fold, target_folds))
        if len(keep_bags) == 0:
            empty_df = work.head(0)
            empty_arr = np.zeros(0, dtype=np.float64)
            return empty_df, empty_arr, empty_arr.copy()
        work, keep_rows, starts, ends = lgb_baseline._gather_bag_slice(work, starts, ends, keep_bags)
        orig_row = orig_row[keep_rows]
        ubags = ubags[keep_bags]
        bag_fold = bag_fold[keep_bags]
    else:
        target_folds = panel_folds

    n_rows = work.height
    if n_rows == 0:
        empty_arr = np.zeros(0, dtype=np.float64)
        return work, empty_arr, empty_arr.copy()

    ckpts = _discover_fold_checkpoints(Path(run_dir), target_folds)
    ckpt_map = dict(ckpts)

    fp_loaded = False
    fp_u8_work: np.ndarray | None = None
    fp_pop_work: np.ndarray | None = None
    peaks_loaded = False
    peaks_full: PeakData | None = None
    qbits_loaded = False
    qbits_full: QueryBitData | None = None

    oof_scores = np.full(n_rows, np.nan, dtype=np.float64)
    zp_scores = np.full(n_rows, np.nan, dtype=np.float64)

    for k in target_folds:
        eval_bags = np.flatnonzero(bag_fold == k)
        if len(eval_bags) == 0:
            continue
        loaded = load_setrank_fold(ckpt_map[k], dev)
        try:
            need_fp = bool(loaded.cfg.use_tanimoto or loaded.cfg.use_query_bits)
            if need_fp and not fp_loaded:
                raw_u8, raw_pop = load_fps(p_path, fp_dir, n_raw, True)
                if raw_u8 is not None and raw_pop is not None:
                    fp_u8_work = np.ascontiguousarray(raw_u8[orig_row], dtype=np.uint8)
                    fp_pop_work = np.ascontiguousarray(raw_pop[orig_row], dtype=np.int16)
                fp_loaded = True
            if loaded.cfg.use_peaks and not peaks_loaded:
                peaks_full = load_peaks(p_path, fp_dir, n_raw, ubags, True)
                if peaks_full is None:
                    raise FileNotFoundError(
                        f"peak tensors required for panel {p_path} because fold {k} has use_peaks=True"
                    )
                peaks_loaded = True
            if loaded.cfg.use_query_bits and not qbits_loaded:
                qbits_full = load_query_bits(p_path, fp_dir, ubags, True, required=True)
                qbits_loaded = True

            sub_df, sub_rows, _, _ = lgb_baseline._gather_bag_slice(work, starts, ends, eval_bags)
            sub_fp_u8 = (
                None
                if (not need_fp or fp_u8_work is None)
                else np.ascontiguousarray(fp_u8_work[sub_rows])
            )
            sub_fp_pop = (
                None
                if (not loaded.cfg.use_tanimoto or fp_pop_work is None)
                else np.ascontiguousarray(fp_pop_work[sub_rows])
            )
            sub_peaks: PeakData | None = None
            if loaded.cfg.use_peaks:
                assert peaks_full is not None
                sub_peaks = PeakData(
                    peak_cand=peaks_full.peak_cand,
                    peak_cand_valid=peaks_full.peak_cand_valid,
                    peak_bag_feat=peaks_full.peak_bag_feat,
                    bag_peak_idx=peaks_full.bag_peak_idx[eval_bags],
                    ref_peak_cand=peaks_full.ref_peak_cand,
                    n_peak_channels=peaks_full.n_peak_channels,
                    n_ref_peak_channels=peaks_full.n_ref_peak_channels,
                    n_bag_peak_feats=peaks_full.n_bag_peak_feats,
                    peak_bag_ids=peaks_full.peak_bag_ids,
                    peak_row_idx=orig_row[sub_rows],
                )
            sub_qbits: QueryBitData | None = None
            if loaded.cfg.use_query_bits:
                assert qbits_full is not None
                sub_qbits = QueryBitData(
                    query_z_rank=qbits_full.query_z_rank,
                    query_z_rank_valid=qbits_full.query_z_rank_valid,
                    query_z_rank_bag_ids=qbits_full.query_z_rank_bag_ids,
                    bag_qbit_idx=qbits_full.bag_qbit_idx[eval_bags],
                )

            f_oof, f_zp, _ = score_panel_with_model(
                loaded.model,
                sub_df,
                schema,
                loaded.spec_cols,
                loaded.prior_cols,
                loaded.core_engine_cols,
                loaded.cat_categories,
                dev,
                fp_u8=sub_fp_u8,
                fp_pop=sub_fp_pop,
                peaks=sub_peaks,
                query_bits=sub_qbits,
                batch_size=batch_size,
                use_bf16=use_bf16,
            )
            oof_scores[sub_rows] = f_oof
            zp_scores[sub_rows] = f_zp
        finally:
            loaded.model.cpu()
            del loaded

    return work, oof_scores, zp_scores


def score_panel_ensemble(
    run_dir: Path,
    panel_path: Path,
    schema_path: Path,
    *,
    device: torch.device | str = "cpu",
    fp_dir: Path | None = None,
    batch_size: int = 64,
    folds_subset: Sequence[int] | None = None,
    calibrate_temperature: bool = False,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    _, schema = load_schema(schema_path)
    p_path = Path(panel_path)
    raw_df = pl.read_parquet(p_path)
    n_raw = raw_df.height
    work, orig_row, _, _, ubags, _ = _sort_panel_by_bag(raw_df, schema.bag_col)
    n_rows = work.height
    if n_rows == 0:
        empty_arr = np.zeros(0, dtype=np.float64)
        return work, empty_arr, empty_arr.copy()

    ckpts = _discover_fold_checkpoints(Path(run_dir), folds_subset)

    fp_loaded = False
    fp_u8_work: np.ndarray | None = None
    fp_pop_work: np.ndarray | None = None
    peaks_loaded = False
    peaks_work: PeakData | None = None
    qbits_loaded = False
    qbits_work: QueryBitData | None = None

    oof_acc = np.zeros(n_rows, dtype=np.float64)
    zp_acc = np.zeros(n_rows, dtype=np.float64)

    for k, ckpt_path in ckpts:
        loaded = load_setrank_fold(ckpt_path, dev)
        try:
            need_fp = bool(loaded.cfg.use_tanimoto or loaded.cfg.use_query_bits)
            if need_fp and not fp_loaded:
                raw_u8, raw_pop = load_fps(p_path, fp_dir, n_raw, True)
                if raw_u8 is not None and raw_pop is not None:
                    fp_u8_work = np.ascontiguousarray(raw_u8[orig_row], dtype=np.uint8)
                    fp_pop_work = np.ascontiguousarray(raw_pop[orig_row], dtype=np.int16)
                fp_loaded = True
            if loaded.cfg.use_peaks and not peaks_loaded:
                loaded_pk = load_peaks(p_path, fp_dir, n_raw, ubags, True)
                if loaded_pk is None:
                    raise FileNotFoundError(
                        f"peak tensors required for panel {p_path} because fold {k} has use_peaks=True"
                    )
                peaks_work = PeakData(
                    peak_cand=loaded_pk.peak_cand,
                    peak_cand_valid=loaded_pk.peak_cand_valid,
                    peak_bag_feat=loaded_pk.peak_bag_feat,
                    bag_peak_idx=loaded_pk.bag_peak_idx,
                    ref_peak_cand=loaded_pk.ref_peak_cand,
                    n_peak_channels=loaded_pk.n_peak_channels,
                    n_ref_peak_channels=loaded_pk.n_ref_peak_channels,
                    n_bag_peak_feats=loaded_pk.n_bag_peak_feats,
                    peak_bag_ids=loaded_pk.peak_bag_ids,
                    peak_row_idx=orig_row,
                )
                peaks_loaded = True
            if loaded.cfg.use_query_bits and not qbits_loaded:
                qbits_work = load_query_bits(p_path, fp_dir, ubags, True, required=True)
                qbits_loaded = True

            f_oof, f_zp, _ = score_panel_with_model(
                loaded.model,
                work,
                schema,
                loaded.spec_cols,
                loaded.prior_cols,
                loaded.core_engine_cols,
                loaded.cat_categories,
                dev,
                fp_u8=fp_u8_work if need_fp else None,
                fp_pop=fp_pop_work if loaded.cfg.use_tanimoto else None,
                peaks=peaks_work if loaded.cfg.use_peaks else None,
                query_bits=qbits_work if loaded.cfg.use_query_bits else None,
                batch_size=batch_size,
                use_bf16=use_bf16,
            )
            if calibrate_temperature:
                inv_t = 1.0 / max(float(loaded.temperature), 1e-6)
                f_oof = f_oof * inv_t
                f_zp = f_zp * inv_t
            oof_acc += f_oof
            zp_acc += f_zp
        finally:
            loaded.model.cpu()
            del loaded

    inv_n = 1.0 / float(len(ckpts))
    return work, oof_acc * inv_n, zp_acc * inv_n


def rank_top_k_predictions(
    df: pl.DataFrame,
    scores: np.ndarray,
    *,
    id_col: str = "bag",
    smiles_col: str = "smiles",
    key_col: str = "metric_key",
    max_rank: int = MAX_RANK,
    fallback_smiles: Sequence[str] = FALLBACK_SMILES,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    for col in (id_col, smiles_col, key_col):
        if col not in df.columns:
            raise ValueError(f"dataframe missing required column {col!r}")
    scores_arr = np.asarray(scores, dtype=np.float64)
    if scores_arr.ndim != 1 or len(scores_arr) != df.height:
        raise ValueError(f"scores shape {scores_arr.shape} does not match df height {df.height}")

    key_cache: dict[str, str | None] = {}

    def to_key(smi: str) -> str | None:
        if smi not in key_cache:
            key_cache[smi] = metric_key(smi)
        return key_cache[smi]

    fb_pairs: list[tuple[str, str]] = []
    seen_fb: set[str] = set()
    for raw_fb in fallback_smiles:
        fb = str(raw_fb).strip()
        if not fb or ";" in fb:
            continue
        fk = to_key(fb)
        if fk is not None and fk not in seen_fb:
            seen_fb.add(fk)
            fb_pairs.append((fb, fk))

    qids = [str(v).strip() for v in df[id_col].to_list()]
    smiles_all = df[smiles_col].to_list()
    keys_all = df[key_col].to_list()

    by_qid: dict[str, list[int]] = {}
    for row_i, qid in enumerate(qids):
        by_qid.setdefault(qid, []).append(row_i)

    top_smiles: dict[str, list[str]] = {}
    top_keys: dict[str, list[str]] = {}

    def sort_key(r: int) -> tuple[int, float, str, int]:
        sc = float(scores_arr[r])
        k_raw = keys_all[r]
        k_str = "" if k_raw is None else str(k_raw)
        if math.isfinite(sc):
            return (0, -sc, k_str, r)
        if math.isnan(sc):
            return (2, 0.0, k_str, r)
        return (-1 if sc > 0.0 else 1, 0.0, k_str, r)

    for qid, idxs in by_qid.items():
        ordered = sorted(idxs, key=sort_key)
        sel_smiles: list[str] = []
        sel_keys: list[str] = []
        seen_smi_keys: set[str] = set()
        seen_row_keys: set[str] = set()

        for r in ordered:
            if len(sel_smiles) >= max_rank:
                break
            raw_k = keys_all[r]
            raw_k_str = None if raw_k is None else str(raw_k)
            if raw_k_str is not None and raw_k_str in seen_row_keys:
                continue
            smi_raw = smiles_all[r]
            if not isinstance(smi_raw, str):
                continue
            smi = smi_raw.strip()
            if not smi or ";" in smi:
                continue
            skey = to_key(smi)
            if skey is None or skey in seen_smi_keys:
                continue
            seen_smi_keys.add(skey)
            if raw_k_str is not None:
                seen_row_keys.add(raw_k_str)
            sel_smiles.append(smi)
            sel_keys.append(skey)

        if len(sel_smiles) < max_rank:
            for fb_smi, fb_key in fb_pairs:
                if fb_key not in seen_smi_keys:
                    seen_smi_keys.add(fb_key)
                    sel_smiles.append(fb_smi)
                    sel_keys.append(fb_key)
                    if len(sel_smiles) >= max_rank:
                        break

        top_smiles[qid] = sel_smiles
        top_keys[qid] = sel_keys

    return top_smiles, top_keys


def write_serve_csv(
    top_smiles: Mapping[str, Sequence[str]],
    out_csv: Path,
    *,
    max_rank: int = MAX_RANK,
) -> None:
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["molecule_id", "smiles"])
    seen_ids: set[str] = set()
    for raw_qid, smis in top_smiles.items():
        qid = str(raw_qid).strip()
        if qid in seen_ids:
            raise ValueError(f"duplicate molecule_id {qid!r} in top_smiles")
        seen_ids.add(qid)
        clean: list[str] = []
        for s in smis:
            st = str(s).strip()
            if not st:
                continue
            if ";" in st:
                raise ValueError(f"SMILES for {qid!r} contains semicolon delimiter: {st!r}")
            clean.append(st)
            if len(clean) >= max_rank:
                break
        writer.writerow([qid, ";".join(clean)])
    _atomic_write_text(Path(out_csv), buf.getvalue())


def write_offline_keys(top_keys: Mapping[str, Sequence[str]], out_json: Path) -> None:
    payload: dict[str, list[str]] = {}
    for raw_qid, keys in top_keys.items():
        qid = str(raw_qid).strip()
        if qid in payload:
            raise ValueError(f"duplicate molecule_id {qid!r} in top_keys")
        payload[qid] = [str(k) for k in keys]
    _atomic_write_text(Path(out_json), json.dumps(payload, indent=2) + "\n")
