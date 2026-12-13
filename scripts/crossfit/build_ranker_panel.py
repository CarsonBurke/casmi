from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numpy.lib.format import open_memmap
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.chem import MORGAN_BITS, MORGAN_RADIUS, morgan_fingerprints
from casmi.models.e2s.isomers import IsomerStore
from casmi.pipeline.crossfit import ROOT, folds, lgb_baseline, rankeval, roster

RDLogger.DisableLog("rdApp.*")

DEFAULT_V32_DIR = ROOT / "data/tmp/v32_full_run_20261211"
DEFAULT_PRETRAIN_DIR = ROOT / "data/tmp/pretrain_slates_20261211"
DEFAULT_ISOMERS_DIR = ROOT / "data/e2s/isomers"

LEAKED_COLS = (
    "is_alt_precursor_hyp",
    "c1_has_lib",
    "c1_lib_n",
    "c1_isomer_density",
)

V32_LOG1P_MAP = (
    ("pc_lit", "log1p_pc_literature"),
    ("synonyms", "log1p_synonyms"),
    ("n_cids", "log1p_n_cids"),
    ("patents", "log1p_patents"),
    ("coconut_organisms", "log1p_coconut_organisms"),
    ("lotus_organisms", "log1p_lotus_organisms"),
    ("organism_count", "log1p_organism_count"),
)

PRETRAIN_LOG1P_MAP = (
    ("pc_lit", "log1p_pc_literature"),
    ("synonyms", "log1p_synonyms"),
    ("n_cids", "log1p_n_cids"),
)

SHAPE_COLS = (
    "log1p_n_cands",
    "log1p_n_formulas",
    "log1p_formula_isomers",
    "formula_share",
)

V32_SPECTRAL_COLS = (
    "ll_fwd_sum",
    "ll_fwd_max",
    "ll_fwd_mh_mean",
    "ll_fwd_nonmh_mean",
    "ll_fwd_nom",
    "fwd_ll_obs",
    "fwd_unmatched_mass",
    "fwd_smooth_log_m",
    "log_p_iso",
    "s_ret",
    "s_analog_mode_a",
    "s_analog_max_mode_a",
    "max_sim_mode_a",
    "s_analog_mode_b",
    "s_analog_max_mode_b",
    "max_sim_mode_b",
    "s_c1",
    "c1_sim_max",
    "c1_sim_mean",
    "c1_frag_max",
    "c1_n_matched_peaks",
    "c1_log_lr",
)

V32_CORE_ENGINE_COLS = (
    "ll_fwd_sum",
    "ll_fwd_max",
    "fwd_ll_obs",
    "log_p_iso",
    "s_ret",
    "s_analog_mode_a",
    "s_analog_mode_b",
    "s_c1",
    "c1_log_lr",
)

V32_PRIOR_COLS = (
    "in_coconut",
    "in_lotus",
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "log1p_pc_literature",
    "log1p_synonyms",
    "log1p_n_cids",
    "log1p_patents",
    "log1p_coconut_organisms",
    "log1p_lotus_organisms",
    "log1p_organism_count",
    "np_likeness",
    "pathway_0",
    "pathway_1",
    "pathway_2",
    "pathway_3",
    "pathway_4",
    "pathway_5",
    "pathway_6",
    "is_c3",
    "in_analog_delta_m",
    "in_brics",
    "in_move_regio",
    "in_beam2step",
    "in_isorefine",
    "in_guided",
    "c3_seed_sim",
    "c3_op_prior",
    "c3_n_support",
    "c3_brics_synthon_freq",
    "c3_brics_core_retention",
    "c3_gen_score",
)

V32_NP_CLEAR_COLS = (
    "in_coconut",
    "in_lotus",
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "log1p_pc_literature",
    "log1p_synonyms",
    "log1p_n_cids",
    "log1p_patents",
    "log1p_coconut_organisms",
    "log1p_lotus_organisms",
    "log1p_organism_count",
)

V32_MONOTONE_PRIOR_COLS = tuple(c for c in V32_NP_CLEAR_COLS if c != "log1p_patents")

PRETRAIN_SLATE_COLS = (
    "query_id",
    "metric_key",
    "ik14",
    "smiles",
    "formula",
    "is_true",
    "is_c3",
    "log_p_ppm",
    "log_p_iso",
    "s_ret",
    "s_analog_mode_a",
    "s_analog_max_mode_a",
    "max_sim_mode_a",
    "s_analog_mode_b",
    "s_analog_max_mode_b",
    "max_sim_mode_b",
    "s_c1",
    "c1_n_matched_peaks",
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "pc_lit",
    "synonyms",
    "n_cids",
    "np_likeness",
)

PRETRAIN_SPECTRAL_COLS = (
    "ll_fwd",
    "fwd_ll_obs",
    "fwd_unmatched_mass",
    "fwd_smooth_log_m",
    "log_p_iso",
    "s_ret",
    "s_analog_mode_a",
    "s_analog_max_mode_a",
    "max_sim_mode_a",
    "s_analog_mode_b",
    "s_analog_max_mode_b",
    "max_sim_mode_b",
    "s_c1",
    "c1_n_matched_peaks",
)

PRETRAIN_CORE_ENGINE_COLS = (
    "ll_fwd",
    "fwd_ll_obs",
    "log_p_iso",
    "s_ret",
    "s_analog_mode_a",
    "s_analog_mode_b",
    "s_c1",
)

PRETRAIN_PRIOR_COLS = (
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "log1p_pc_literature",
    "log1p_synonyms",
    "log1p_n_cids",
    "np_likeness",
    "is_c3",
)

PRETRAIN_NP_CLEAR_COLS = (
    "in_coconut_or_lotus",
    "n_curated_dbs",
    "log1p_pc_literature",
    "log1p_synonyms",
    "log1p_n_cids",
)

PRETRAIN_MONOTONE_PRIOR_COLS = PRETRAIN_NP_CLEAR_COLS

PRETRAIN_PANEL_COLS = (
    "bag",
    "mol_id",
    "query_id",
    "metric_key",
    "ik14",
    "smiles",
    "formula",
    "is_true",
    "is_masked_c3",
    "fold",
    "cluster",
    "family",
    "domain",
    "stratum",
    "cell",
    "log_p_ppm",
    *PRETRAIN_SPECTRAL_COLS,
    "pc_lit",
    "synonyms",
    "n_cids",
    *PRETRAIN_PRIOR_COLS,
    *SHAPE_COLS,
)

DOM_PREF_TIMSTOF = ("timstof", "orbitrap", "qtof", "itft")
DOM_PREF_ORBITRAP = ("orbitrap", "qtof", "timstof", "itft")
DOM_PREF_NON_TIMSTOF = ("orbitrap", "qtof", "itft", "timstof")

POPCNT_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.int16)


def _json_default(obj: object) -> object:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, arr)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def pack_query_z_rank(
    panel_path: Path,
    cache_paths: Sequence[Path],
    *,
    require_all: bool = False,
    bag_col: str = "bag",
    mol_id_col: str = "mol_id",
) -> dict:
    panel_path = Path(panel_path)
    df_bags = pl.read_parquet(panel_path, columns=[bag_col, mol_id_col])
    if df_bags[bag_col].null_count() > 0:
        raise ValueError(f"{panel_path} contains null values in {bag_col}")
    bag_df = df_bags.unique(subset=[bag_col], keep="first", maintain_order=True)
    if df_bags.unique(subset=[bag_col, mol_id_col]).height != bag_df.height:
        raise ValueError(f"{panel_path} has multiple {mol_id_col} values for the same {bag_col}")

    ubags = bag_df[bag_col].to_numpy().astype(np.int64, copy=False)
    bag_mol_ids = bag_df[mol_id_col].to_list()
    n_bags = int(len(ubags))

    cache_map: dict[int, np.ndarray] = {}
    for raw_p in cache_paths:
        p = Path(raw_p)
        with np.load(p, allow_pickle=False) as z:
            if "mol_ids" not in z or "z_rank" not in z:
                raise ValueError(f"{p} must contain 'mol_ids' and 'z_rank' arrays")
            mids = np.asarray(z["mol_ids"], dtype=np.int64)
            z_ranks = np.asarray(z["z_rank"], dtype=np.float32)
        if mids.ndim != 1:
            raise ValueError(f"{p} mol_ids must be 1D, got shape {mids.shape}")
        if z_ranks.ndim != 2 or z_ranks.shape[1] != MORGAN_BITS:
            raise ValueError(f"{p} z_rank must have shape (N, {MORGAN_BITS}), got {z_ranks.shape}")
        if z_ranks.shape[0] != mids.shape[0]:
            raise ValueError(
                f"{p} mol_ids length ({mids.shape[0]}) does not match z_rank rows ({z_ranks.shape[0]})"
            )
        for i, mid_val in enumerate(mids.tolist()):
            mid = int(mid_val)
            vec = z_ranks[i]
            prev = cache_map.get(mid)
            if prev is not None:
                if not np.allclose(prev, vec, rtol=0.0, atol=1e-6, equal_nan=True):
                    raise ValueError(f"conflicting z_rank for duplicate mol_id={mid} in {p}")
                continue
            cache_map[mid] = vec

    query_z_rank = np.zeros((n_bags, MORGAN_BITS), dtype=np.float32)
    query_z_rank_bag_ids = np.ascontiguousarray(ubags, dtype=np.int64)
    query_z_rank_valid = np.zeros(n_bags, dtype=np.bool_)

    for bi, mid_val in enumerate(bag_mol_ids):
        if mid_val is None:
            continue
        vec = cache_map.get(int(mid_val))
        if vec is not None and bool(np.all(np.isfinite(vec))):
            query_z_rank[bi] = vec.astype(np.float32, copy=False)
            query_z_rank_valid[bi] = True

    n_matched = int(query_z_rank_valid.sum())
    if require_all and not bool(query_z_rank_valid.all()):
        n_missing = n_bags - n_matched
        raise ValueError(f"missing query_z_rank for {n_missing}/{n_bags} bags in {panel_path}")

    stem = panel_path.stem
    pfx = "" if stem == "panel" else f"{stem}_"
    out_dir = panel_path.parent
    z_rank_path = out_dir / f"{pfx}query_z_rank.npy"
    bag_ids_path = out_dir / f"{pfx}query_z_rank_bag_ids.npy"
    valid_path = out_dir / f"{pfx}query_z_rank_valid.npy"

    _save_npy_atomic(z_rank_path, query_z_rank)
    _save_npy_atomic(bag_ids_path, query_z_rank_bag_ids)
    _save_npy_atomic(valid_path, query_z_rank_valid)

    return {
        "n_bags": n_bags,
        "n_matched": n_matched,
        "coverage": float(n_matched / n_bags) if n_bags else 0.0,
        "paths": {
            "query_z_rank": str(z_rank_path),
            "query_z_rank_bag_ids": str(bag_ids_path),
            "query_z_rank_valid": str(valid_path),
        },
    }


def _annotated_judged_roster() -> pl.DataFrame:
    base = roster.judged(roster.load())
    ann = rankeval.annotate_roster(base, load_pack=False)
    return ann.with_columns(
        cell=roster.cell(ann),
        stratum=pl.col("probe_group"),
    ).select(
        "bag",
        pl.col("mol_id").cast(pl.Int64),
        "domain",
        "fold",
        "cluster",
        "family",
        "stratum",
        "cell",
    )


def _select_unique_query_per_mol(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    q = df.select("mol_id", "query_id").unique()
    n_before = q.height
    keep = (
        q.with_columns(_is_c3=pl.col("query_id").str.ends_with(":c3"))
        .sort(["mol_id", "_is_c3", "query_id"])
        .unique(subset=["mol_id"], keep="first", maintain_order=True)
        .select("mol_id", "query_id")
    )
    n_dropped = n_before - keep.height
    if n_dropped == 0:
        return df, 0
    return df.join(keep, on=["mol_id", "query_id"], how="semi"), n_dropped


def _domain_rank_expr(pref_col: str) -> pl.Expr:
    rank_timstof = (
        pl.when(pl.col("domain") == "timstof").then(0)
        .when(pl.col("domain") == "orbitrap").then(1)
        .when(pl.col("domain") == "qtof").then(2)
        .when(pl.col("domain") == "itft").then(3)
        .otherwise(99)
    )
    rank_orbitrap = (
        pl.when(pl.col("domain") == "orbitrap").then(0)
        .when(pl.col("domain") == "qtof").then(1)
        .when(pl.col("domain") == "timstof").then(2)
        .when(pl.col("domain") == "itft").then(3)
        .otherwise(99)
    )
    rank_non_timstof = (
        pl.when(pl.col("domain") == "orbitrap").then(0)
        .when(pl.col("domain") == "qtof").then(1)
        .when(pl.col("domain") == "itft").then(2)
        .when(pl.col("domain") == "timstof").then(3)
        .otherwise(99)
    )
    return (
        pl.when(pl.col(pref_col) == "orbitrap").then(rank_orbitrap)
        .when(pl.col(pref_col) == "non_timstof").then(rank_non_timstof)
        .otherwise(rank_timstof)
    )


def _map_mols_to_bags(
    queries: pl.DataFrame,
    judged_roster: pl.DataFrame,
    pref_col: str,
) -> tuple[pl.DataFrame, int]:
    joined = queries.select("mol_id", "query_id", pref_col).join(judged_roster, on="mol_id", how="inner")
    mapped = (
        joined.with_columns(_dom_rank=_domain_rank_expr(pref_col))
        .sort(["mol_id", "_dom_rank", "bag"])
        .unique(subset=["mol_id"], keep="first", maintain_order=True)
        .drop("_dom_rank", pref_col)
    )
    n_missing = queries.height - mapped.height
    return mapped, n_missing


def _dedup_fwd(fwd: pl.DataFrame, score_col: str) -> pl.DataFrame:
    return (
        fwd.sort(["mol_id", "metric_key", score_col], descending=[False, False, True], nulls_last=True)
        .unique(subset=["mol_id", "metric_key"], keep="first", maintain_order=True)
    )


def _add_log1p_priors(df: pl.DataFrame, mapping: tuple[tuple[str, str], ...]) -> pl.DataFrame:
    return df.with_columns(
        pl.col(src).cast(pl.Float64).fill_nan(None).fill_null(0.0).clip(lower_bound=0.0).log1p().alias(dst)
        for src, dst in mapping
    )


def _add_shape_cols(df: pl.DataFrame) -> pl.DataFrame:
    bag_len = pl.len().over("bag").cast(pl.Float64)
    form_len = pl.len().over("bag", "formula").cast(pl.Float64)
    return df.with_columns(
        bag_len.log1p().alias("log1p_n_cands"),
        pl.col("formula").n_unique().over("bag").cast(pl.Float64).log1p().alias("log1p_n_formulas"),
        form_len.log1p().alias("log1p_formula_isomers"),
        (form_len / bag_len).alias("formula_share"),
    )


def _clean_float_nans(df: pl.DataFrame, cols: tuple[str, ...]) -> pl.DataFrame:
    exprs = []
    for c in cols:
        if c in df.columns and df.schema[c].is_float():
            exprs.append(pl.col(c).fill_nan(None).alias(c))
    return df.with_columns(exprs) if exprs else df


def _load_fp_caches(paths: list[Path]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    smi_parts: list[list[str]] = []
    u8_parts: list[np.ndarray] = []
    pop_parts: list[np.ndarray] = []
    for p in paths:
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=True) as z:
            smi_parts.append([str(s) for s in z["smiles"].tolist()])
            u8_parts.append(np.asarray(z["fp_u8"], dtype=np.uint8))
            pop_parts.append(np.asarray(z["fp_pop"], dtype=np.int16))
    if not u8_parts:
        empty_df = pl.DataFrame({"smiles": pl.Series([], dtype=pl.String), "_fp_idx": pl.Series([], dtype=pl.Int64)})
        return empty_df, np.zeros((0, 256), dtype=np.uint8), np.zeros(0, dtype=np.int16)
    all_smi = [s for part in smi_parts for s in part]
    all_u8 = np.concatenate(u8_parts, axis=0)
    all_pop = np.concatenate(pop_parts, axis=0)
    cache_df = (
        pl.DataFrame({"smiles": pl.Series(all_smi, dtype=pl.String), "_fp_idx": np.arange(len(all_smi), dtype=np.int64)})
        .unique(subset=["smiles"], keep="first", maintain_order=True)
    )
    return cache_df, all_u8, all_pop


def _morgan_fp_fallback_u8(smiles: str) -> tuple[np.ndarray, int] | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
    except (ValueError, RuntimeError):
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
        except (ValueError, RuntimeError):
            return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    fp = gen.GetFingerprintAsNumPy(mol).astype(bool, copy=False)
    u8 = np.packbits(fp)
    pop = int(POPCNT_LUT[u8].sum())
    if pop <= 0:
        return None
    return u8, pop


def _build_aligned_fps(
    df: pl.DataFrame,
    cache_paths: list[Path],
    *,
    use_isomers: bool = False,
    isomers_dir: Path = DEFAULT_ISOMERS_DIR,
    build_missing: bool = True,
    allow_missing_fp: bool = False,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = df.height
    out_u8 = np.zeros((n, 256), dtype=np.uint8)
    out_pop = np.zeros(n, dtype=np.int16)
    matched = np.zeros(n, dtype=bool)

    cache_df, cache_u8, cache_pop = _load_fp_caches(cache_paths)
    if cache_df.height:
        idx = (
            df.select(pl.col("smiles").cast(pl.String))
            .join(cache_df, on="smiles", how="left", maintain_order="left")["_fp_idx"]
            .fill_null(-1)
            .to_numpy()
        )
        hit = (idx >= 0) & (cache_pop[np.maximum(idx, 0)] > 0)
        out_u8[hit] = cache_u8[idx[hit]]
        out_pop[hit] = cache_pop[idx[hit]]
        matched |= hit
    n_from_cache = int(matched.sum())

    n_from_isomers = 0
    if use_isomers and not matched.all() and "ik14" in df.columns and "formula" in df.columns and isomers_dir.is_dir():
        miss_rows = np.flatnonzero(~matched)
        sub = (
            df.select(
                pl.col("smiles").cast(pl.String),
                pl.col("ik14").cast(pl.String),
                pl.col("formula").cast(pl.String),
            )[miss_rows]
            .with_columns(_row=pl.Series(miss_rows, dtype=pl.Int64))
        )
        uniq = sub.select("smiles", "ik14", "formula").unique(subset=["smiles"], keep="first")
        valid_uniq = uniq.filter(pl.col("ik14").str.len_bytes() == 14)
        if valid_uniq.height:
            store = IsomerStore.open(isomers_dir, unmasked=True)
            rows = store.rows_by_key(valid_uniq["ik14"].to_list(), valid_uniq["formula"].to_list())
            ok = rows >= 0
            if np.any(ok):
                ok_rows = rows[ok]
                iso_u8 = np.asarray(store.fp[ok_rows], dtype=np.uint64).view(np.uint8)
                iso_pop = POPCNT_LUT[iso_u8].sum(axis=1, dtype=np.int16)
                iso_df = pl.DataFrame(
                    {
                        "smiles": valid_uniq.filter(pl.Series(ok))["smiles"],
                        "_iso_idx": np.arange(len(ok_rows), dtype=np.int64),
                    }
                )
                sub_idx = (
                    sub.select("smiles")
                    .join(iso_df, on="smiles", how="left", maintain_order="left")["_iso_idx"]
                    .fill_null(-1)
                    .to_numpy()
                )
                sub_hit = (sub_idx >= 0) & (iso_pop[np.maximum(sub_idx, 0)] > 0)
                tgt = miss_rows[sub_hit]
                out_u8[tgt] = iso_u8[sub_idx[sub_hit]]
                out_pop[tgt] = iso_pop[sub_idx[sub_hit]]
                matched[tgt] = True
                n_from_isomers = int(sub_hit.sum())

    n_from_rdkit = 0
    if build_missing and not matched.all():
        miss_rows = np.flatnonzero(~matched)
        sub_smi = df["smiles"].cast(pl.String)[miss_rows]
        uniq_smi = [s for s in sub_smi.drop_nulls().unique().to_list() if s]
        if uniq_smi:
            bits_u64 = morgan_fingerprints(uniq_smi, workers=workers)
            rd_u8 = np.ascontiguousarray(bits_u64, dtype=np.uint64).view(np.uint8).copy()
            rd_pop = POPCNT_LUT[rd_u8].sum(axis=1, dtype=np.int16)
            for k in np.flatnonzero(rd_pop <= 0).tolist():
                fb = _morgan_fp_fallback_u8(uniq_smi[k])
                if fb is not None:
                    rd_u8[k] = fb[0]
                    rd_pop[k] = np.int16(fb[1])
            rd_df = pl.DataFrame(
                {
                    "smiles": pl.Series(uniq_smi, dtype=pl.String),
                    "_rd_idx": np.arange(len(uniq_smi), dtype=np.int64),
                }
            )
            sub_idx = (
                pl.DataFrame({"smiles": sub_smi})
                .join(rd_df, on="smiles", how="left", maintain_order="left")["_rd_idx"]
                .fill_null(-1)
                .to_numpy()
            )
            sub_hit = (sub_idx >= 0) & (rd_pop[np.maximum(sub_idx, 0)] > 0)
            tgt = miss_rows[sub_hit]
            out_u8[tgt] = rd_u8[sub_idx[sub_hit]]
            out_pop[tgt] = rd_pop[sub_idx[sub_hit]]
            matched[tgt] = True
            n_from_rdkit = int(sub_hit.sum())

    bad_rows = np.flatnonzero(out_pop <= 0)
    n_zero_pop = int(len(bad_rows))
    if build_missing and not allow_missing_fp and n_zero_pop != 0:
        has_mk = "metric_key" in df.columns
        examples = [
            (
                df["smiles"][int(i)],
                df["metric_key"][int(i)] if has_mk else None,
            )
            for i in bad_rows[:10].tolist()
        ]
        raise RuntimeError(
            f"incomplete fingerprints: {n_zero_pop}/{n} rows have fp_pop <= 0; examples={examples}"
        )

    stats = {
        "fp_coverage": float((out_pop > 0).mean()) if n else 0.0,
        "fp_matched_rows": int((out_pop > 0).sum()),
        "fp_total_rows": int(n),
        "fp_zero_pop_rows": n_zero_pop,
        "fp_from_cache": n_from_cache,
        "fp_from_isomers": n_from_isomers,
        "fp_from_rdkit": n_from_rdkit,
    }
    return out_u8, out_pop, stats


def _fix_isorefine_mass_and_ppm(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    if df.height == 0:
        return df, {
            "isorefine_fixed_rows": 0,
            "isorefine_unmatched_rows": 0,
            "post_fix_c3_zero_ppm_rows": 0,
        }

    orig_cols = list(df.columns)
    mass_dt = df.schema["exact_mass"]
    ppm_dt = df.schema["log_p_ppm"]
    iso_dt = df.schema["log_p_iso"]

    is_iso = pl.col("in_isorefine").fill_null(0) > 0
    if "route" in df.columns:
        is_iso = is_iso | (pl.col("route") == "isorefine").fill_null(False)

    mass_f = pl.col("exact_mass").cast(pl.Float64)
    ppm_f = pl.col("log_p_ppm").cast(pl.Float64)
    iso_f = pl.col("log_p_iso").cast(pl.Float64)

    mass_bad = mass_f.is_null() | (~mass_f.is_finite().fill_null(False)) | (mass_f <= 0.0)
    ppm_bad = ppm_f.is_null() | (~ppm_f.is_finite().fill_null(False)) | (ppm_f == 0.0)
    broken_expr = is_iso & (mass_bad | ppm_bad)

    pass1_expr = (
        (pl.col("in_isorefine").fill_null(0) == 0)
        & mass_f.is_finite().fill_null(False)
        & (mass_f > 0.0)
        & ppm_f.is_finite().fill_null(False)
        & (ppm_f != 0.0)
    )
    if "route" in df.columns:
        pass1_expr = pass1_expr & (pl.col("route") != "isorefine").fill_null(True)

    pass1 = df.filter(pass1_expr)
    db_pass1 = pass1.filter(pl.col("is_c3").fill_null(0) == 0)

    db_donors = db_pass1.group_by(["query_id", "formula"]).agg(
        pl.col("exact_mass").cast(pl.Float64).median().alias("_db_mass"),
        pl.col("log_p_ppm").cast(pl.Float64).median().alias("_db_ppm"),
        pl.col("log_p_iso").cast(pl.Float64).filter(pl.col("log_p_iso").cast(pl.Float64).is_finite()).median().alias("_db_iso"),
    )
    p1_donors = pass1.group_by(["query_id", "formula"]).agg(
        pl.col("exact_mass").cast(pl.Float64).median().alias("_p1_mass"),
        pl.col("log_p_ppm").cast(pl.Float64).median().alias("_p1_ppm"),
        pl.col("log_p_iso").cast(pl.Float64).filter(pl.col("log_p_iso").cast(pl.Float64).is_finite()).median().alias("_p1_iso"),
    )
    q_db_donors = db_pass1.group_by("query_id").agg(
        pl.col("exact_mass").cast(pl.Float64).median().alias("_qdb_mass"),
        pl.col("log_p_ppm").cast(pl.Float64).median().alias("_qdb_ppm"),
    )
    q_p1_donors = pass1.group_by("query_id").agg(
        pl.col("exact_mass").cast(pl.Float64).median().alias("_qp1_mass"),
        pl.col("log_p_ppm").cast(pl.Float64).median().alias("_qp1_ppm"),
    )

    global_mass = float(pass1["exact_mass"].cast(pl.Float64).median()) if pass1.height else 1.0
    global_ppm = float(pass1["log_p_ppm"].cast(pl.Float64).median()) if pass1.height else -5.0

    work = (
        df.with_columns(broken_expr.alias("_iso_broken"))
        .join(db_donors, on=["query_id", "formula"], how="left", maintain_order="left")
        .join(p1_donors, on=["query_id", "formula"], how="left", maintain_order="left")
        .join(q_db_donors, on="query_id", how="left", maintain_order="left")
        .join(q_p1_donors, on="query_id", how="left", maintain_order="left")
        .with_columns(
            pl.coalesce("_db_mass", "_p1_mass").alias("_d_mass"),
            pl.coalesce("_db_ppm", "_p1_ppm").alias("_d_ppm"),
            pl.coalesce("_db_iso", "_p1_iso").alias("_d_iso"),
            pl.coalesce("_qdb_mass", "_qp1_mass", pl.lit(global_mass)).alias("_q_mass"),
            pl.coalesce("_qdb_ppm", "_qp1_ppm", pl.lit(global_ppm)).alias("_q_ppm"),
        )
    )

    p1_matched = work.select(
        (pl.col("_iso_broken") & pl.col("_d_mass").is_not_null() & pl.col("_d_ppm").is_not_null()).alias("m"),
        (pl.col("_iso_broken") & (pl.col("_d_mass").is_null() | pl.col("_d_ppm").is_null())).alias("u"),
    )
    n_fixed = int(p1_matched["m"].sum())
    n_unmatched = int(p1_matched["u"].sum())
    if n_unmatched:
        print(
            f"warning: _fix_isorefine_mass_and_ppm had {n_unmatched} unmatched broken rows; applying query_id median fallback",
            file=sys.stderr,
        )

    fixed = work.with_columns(
        pl.when(pl.col("_iso_broken"))
        .then(pl.coalesce("_d_mass", "_q_mass"))
        .otherwise(mass_f)
        .cast(mass_dt)
        .alias("exact_mass"),
        pl.when(pl.col("_iso_broken"))
        .then(pl.coalesce("_d_ppm", "_q_ppm"))
        .otherwise(ppm_f)
        .cast(ppm_dt)
        .alias("log_p_ppm"),
        pl.when(pl.col("_iso_broken") & pl.col("_d_iso").is_finite().fill_null(False))
        .then(pl.col("_d_iso"))
        .otherwise(iso_f)
        .cast(iso_dt)
        .alias("log_p_iso"),
    ).select(orig_cols)

    post_zero = int(
        fixed.filter((pl.col("is_c3").fill_null(0) > 0) & (pl.col("log_p_ppm").cast(pl.Float64) == 0.0)).height
    )
    stats = {
        "isorefine_fixed_rows": n_fixed,
        "isorefine_unmatched_rows": n_unmatched,
        "post_fix_c3_zero_ppm_rows": post_zero,
    }
    return fixed, stats


def _strip_c3(qid: str) -> str:
    return qid[:-3] if qid.endswith(":c3") else qid


def _sanitize_f16(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    x = np.where(np.isfinite(x), x, 0.0)
    return np.clip(x, -65504.0, 65504.0).astype(np.float16)


def _peak_selection_label(intensity_frac: float) -> str:
    w_pct = int(round(min(1.0, max(0.0, float(intensity_frac))) * 100.0))
    return f"hybrid_w{w_pct}_disc{100 - w_pct}"


def _select_informative_peaks(
    pw: np.ndarray,
    mz: np.ndarray,
    peak_ll: np.ndarray,
    cand_valid: np.ndarray,
    max_peaks: int,
    intensity_frac: float = 0.75,
) -> np.ndarray:
    if not (0.0 <= intensity_frac <= 1.0):
        raise ValueError(f"intensity_frac must be in [0, 1], got {intensity_frac}")
    pw_raw = np.asarray(pw, dtype=np.float32)
    mz_raw = np.asarray(mz, dtype=np.float32)
    pw_clean = np.where(np.isfinite(pw_raw), pw_raw, 0.0)
    mz_clean = np.where(np.isfinite(mz_raw), mz_raw, 0.0)
    p_total = int(pw_clean.shape[0])
    if max_peaks <= 0:
        return np.zeros(0, dtype=np.int64)
    if p_total <= max_peaks:
        return np.arange(p_total, dtype=np.int64)

    n_int = max(1, min(max_peaks, int(round(max_peaks * intensity_frac))))
    n_disc = max_peaks - n_int
    order_int = np.lexsort((np.arange(p_total, dtype=np.int64), -mz_clean, -pw_clean))
    top_int = order_int[:n_int]
    if n_disc <= 0:
        return np.sort(top_int).astype(np.int64, copy=False)

    rem = order_int[n_int:]
    valid_mask = np.asarray(cand_valid, dtype=bool)
    disc = np.zeros(len(rem), dtype=np.float32)
    if valid_mask.ndim == 1 and int(valid_mask.sum()) >= 2:
        ll_arr = np.asarray(peak_ll, dtype=np.float32)
        if ll_arr.ndim == 2 and ll_arr.shape[0] == valid_mask.shape[0] and ll_arr.shape[1] == p_total:
            ll_raw = ll_arr[valid_mask][:, rem]
            finite = np.isfinite(ll_raw)
            ll_rem = np.clip(np.where(finite, ll_raw, 0.0), -25.0, 10.0)
            cnt = finite.sum(axis=0)
            has_two = cnt >= 2
            if np.any(has_two):
                denom = np.maximum(cnt, 1)
                vals = np.where(finite, ll_rem.astype(np.float64), 0.0)
                mean = vals.sum(axis=0) / denom
                diff = np.where(finite, ll_rem.astype(np.float64) - mean[None, :], 0.0)
                var = (diff * diff).sum(axis=0) / denom
                col_min = np.where(finite, ll_rem, np.inf).min(axis=0)
                col_max = np.where(finite, ll_rem, -np.inf).max(axis=0)
                non_const = has_two & (col_max > col_min)
                disc = np.where(non_const, np.sqrt(np.maximum(var, 0.0)), 0.0).astype(np.float32)

    disc_order = np.lexsort((rem, -mz_clean[rem], -pw_clean[rem], -disc))[:n_disc]
    top_disc = rem[disc_order]
    return np.sort(np.concatenate([top_int, top_disc])).astype(np.int64, copy=False)


def _build_aligned_peaks(
    df: pl.DataFrame,
    chunk_paths: list[Path],
    *,
    out_dir: Path,
    prefix: str = "",
    max_peaks: int = 128,
    intensity_frac: float = 0.75,
) -> dict:
    peak_selection = _peak_selection_label(intensity_frac)
    out_dir.mkdir(parents=True, exist_ok=True)
    pfx = f"{prefix}_" if prefix else ""
    peak_cand_path = out_dir / f"{pfx}peak_cand.npy"
    peak_valid_path = out_dir / f"{pfx}peak_cand_valid.npy"
    ref_peak_path = out_dir / f"{pfx}ref_peak_cand.npy"
    peak_bag_ids_path = out_dir / f"{pfx}peak_bag_ids.npy"
    peak_bag_feat_path = out_dir / f"{pfx}peak_bag_feat.npy"

    n_rows = df.height
    if n_rows == 0:
        np.save(peak_cand_path, np.zeros((0, max_peaks, 4), dtype=np.float16))
        np.save(peak_valid_path, np.zeros(0, dtype=bool))
        np.save(peak_bag_ids_path, np.zeros(0, dtype=np.int64))
        np.save(peak_bag_feat_path, np.zeros((0, max_peaks, 12), dtype=np.float16))
        if ref_peak_path.exists():
            ref_peak_path.unlink()
        return {
            "peaks_built": True,
            "max_peaks": int(max_peaks),
            "peak_selection": peak_selection,
            "peak_intensity_frac": float(intensity_frac),
            "has_ref_peaks": False,
            "peak_bags_total": 0,
            "peak_bags_matched": 0,
            "peak_rows_total": 0,
            "peak_rows_matched": 0,
            "peak_rows_valid": 0,
        }

    bags = df["bag"].to_numpy().astype(np.int64)
    qids = df["query_id"].cast(pl.String).to_list()
    mkeys = df["metric_key"].cast(pl.String).to_list()

    order = np.argsort(bags, kind="stable")
    sorted_bags = bags[order]
    starts = np.flatnonzero(np.r_[True, sorted_bags[1:] != sorted_bags[:-1]])
    ends = np.r_[starts[1:], n_rows]
    unique_bags = sorted_bags[starts]
    n_bags = int(len(unique_bags))

    bag_rows: list[np.ndarray] = []
    bag_contig: list[bool] = []
    exact_qid_to_bi: dict[str, int] = {}
    norm_qid_to_bi: dict[str, list[int]] = {}
    for bi in range(n_bags):
        rows = order[starts[bi]:ends[bi]]
        bag_rows.append(rows)
        is_contig = bool(
            len(rows) > 0
            and int(rows[-1]) - int(rows[0]) + 1 == len(rows)
            and np.array_equal(rows, np.arange(int(rows[0]), int(rows[-1]) + 1, dtype=rows.dtype))
        )
        bag_contig.append(is_contig)
        qid = qids[int(rows[0])]
        exact_qid_to_bi[qid] = bi
        norm_qid_to_bi.setdefault(_strip_c3(qid), []).append(bi)

    for p in (peak_cand_path, peak_valid_path, peak_bag_feat_path, ref_peak_path):
        if p.exists():
            p.unlink()

    peak_cand_mm = open_memmap(peak_cand_path, mode="w+", dtype=np.float16, shape=(n_rows, max_peaks, 4))
    peak_valid_mm = open_memmap(peak_valid_path, mode="w+", dtype=bool, shape=(n_rows,))
    peak_bag_feat_mm = open_memmap(peak_bag_feat_path, mode="w+", dtype=np.float16, shape=(n_bags, max_peaks, 12))
    ref_mm = None

    bag_matched = np.zeros(n_bags, dtype=bool)
    bag_matched_exact = np.zeros(n_bags, dtype=bool)
    row_matched = np.zeros(n_rows, dtype=bool)

    for cp in chunk_paths:
        if not cp.is_file():
            continue
        payload = torch.load(cp, map_location="cpu", weights_only=False)
        items = payload["bags"] if isinstance(payload, dict) else payload
        for item in items:
            item_qid = str(item["query_id"])
            if item_qid in exact_qid_to_bi:
                bi = exact_qid_to_bi[item_qid]
                if bag_matched_exact[bi]:
                    continue
                target_bis = [bi]
                is_exact = True
            else:
                target_bis = [bi for bi in norm_qid_to_bi.get(_strip_c3(item_qid), ()) if not bag_matched_exact[bi]]
                if not target_bis:
                    continue
                is_exact = False

            cand_valid_arr = np.asarray(item["cand_valid"], dtype=bool)
            ll_fwd_arr = np.asarray(item["ll_fwd"], dtype=np.float32)
            cand_ok = cand_valid_arr & np.isfinite(ll_fwd_arr)

            p_ll = np.asarray(item["peak_ll"])
            pw_raw = np.asarray(item["peak_w_safe"], dtype=np.float32)
            pw = np.where(np.isfinite(pw_raw), pw_raw, 0.0)
            sel = _select_informative_peaks(
                pw,
                item["peak_mz"],
                p_ll,
                cand_ok,
                max_peaks,
                intensity_frac=intensity_frac,
            )
            p_sel = int(len(sel))
            has_ref = "ref_peak_feat" in item
            if has_ref and ref_mm is None:
                ref_mm = open_memmap(ref_peak_path, mode="w+", dtype=np.float16, shape=(n_rows, max_peaks, 4))

            bag_pf = np.zeros((max_peaks, 12), dtype=np.float16)
            if p_sel > 0:
                pf_raw = np.asarray(item["peak_feat"], dtype=np.float32)[sel]
                bag_pf[:p_sel, :10] = _sanitize_f16(pf_raw)
                bag_pf[:p_sel, 10] = _sanitize_f16(np.log1p(np.clip(pw[sel], 0.0, None)))
                bag_pf[:p_sel, 11] = np.float16(1.0)

            mk_to_j: dict[str, int] = {}
            for j, mk in enumerate(item["metric_keys"]):
                s_mk = str(mk)
                if s_mk not in mk_to_j or (cand_ok[j] and not cand_ok[mk_to_j[s_mk]]):
                    mk_to_j[s_mk] = j

            p_exp = np.asarray(item["peak_explained"])
            p_llr = np.asarray(item["peak_llr"])
            p_mat = np.asarray(item["peak_matched"])
            p_ref = np.asarray(item["ref_peak_feat"]) if has_ref else None

            for bi in target_bis:
                rows = bag_rows[bi]
                n_bag_rows = len(rows)
                is_contig = bag_contig[bi]

                bag_matched[bi] = True
                if is_exact:
                    bag_matched_exact[bi] = True

                peak_bag_feat_mm[bi] = bag_pf

                matched_local: list[int] = []
                valid_local: list[int] = []
                valid_js: list[int] = []
                for li, r in enumerate(rows.tolist()):
                    j = mk_to_j.get(mkeys[r], -1)
                    if j >= 0:
                        matched_local.append(li)
                        if cand_ok[j]:
                            valid_local.append(li)
                            valid_js.append(j)

                bag_row_matched = np.zeros(n_bag_rows, dtype=bool)
                if matched_local:
                    bag_row_matched[matched_local] = True
                bag_row_valid = np.zeros(n_bag_rows, dtype=bool)
                if valid_local:
                    bag_row_valid[valid_local] = True

                bag_cand = np.zeros((n_bag_rows, max_peaks, 4), dtype=np.float16)
                if valid_js and p_sel > 0:
                    vj = np.asarray(valid_js, dtype=np.int64)
                    vl = np.asarray(valid_local, dtype=np.int64)
                    bag_cand[vl, :p_sel, 0] = _sanitize_f16(p_ll[vj][:, sel])
                    bag_cand[vl, :p_sel, 1] = _sanitize_f16(p_exp[vj][:, sel])
                    bag_cand[vl, :p_sel, 2] = _sanitize_f16(p_llr[vj][:, sel])
                    bag_cand[vl, :p_sel, 3] = _sanitize_f16(p_mat[vj][:, sel])

                if is_contig:
                    s0, s1 = int(rows[0]), int(rows[-1]) + 1
                    row_matched[s0:s1] = bag_row_matched
                    peak_valid_mm[s0:s1] = bag_row_valid
                    peak_cand_mm[s0:s1] = bag_cand
                else:
                    row_matched[rows] = bag_row_matched
                    peak_valid_mm[rows] = bag_row_valid
                    peak_cand_mm[rows] = bag_cand

                if ref_mm is not None:
                    bag_ref = np.zeros((n_bag_rows, max_peaks, 4), dtype=np.float16)
                    if p_ref is not None and valid_js and p_sel > 0:
                        vj = np.asarray(valid_js, dtype=np.int64)
                        vl = np.asarray(valid_local, dtype=np.int64)
                        bag_ref[vl, :p_sel, :] = _sanitize_f16(p_ref[vj][:, sel, :])
                    if is_contig:
                        ref_mm[int(rows[0]):int(rows[-1]) + 1] = bag_ref
                    else:
                        ref_mm[rows] = bag_ref

        del payload, items

    peak_cand_mm.flush()
    peak_valid_mm.flush()
    peak_bag_feat_mm.flush()
    if ref_mm is not None:
        ref_mm.flush()
    np.save(peak_bag_ids_path, unique_bags)

    n_valid = int(np.asarray(peak_valid_mm, dtype=bool).sum())
    has_ref_peaks = ref_mm is not None
    del peak_cand_mm, peak_valid_mm, peak_bag_feat_mm, ref_mm

    return {
        "peaks_built": True,
        "max_peaks": int(max_peaks),
        "peak_selection": peak_selection,
        "peak_intensity_frac": float(intensity_frac),
        "has_ref_peaks": has_ref_peaks,
        "peak_bags_total": n_bags,
        "peak_bags_matched": int(bag_matched.sum()),
        "peak_rows_total": n_rows,
        "peak_rows_matched": int(row_matched.sum()),
        "peak_rows_valid": n_valid,
    }


def _panel_bag_stats(df: pl.DataFrame) -> dict:
    bags = df.select("bag", "fold", "stratum", "domain", "cell").unique(subset=["bag"])
    fold_counts = {
        str(r["fold"]): int(r["len"])
        for r in bags.group_by("fold").len().sort("fold").to_dicts()
    }
    stratum_counts = {
        str(r["stratum"]): int(r["len"])
        for r in bags.group_by("stratum").len().sort("stratum").to_dicts()
    }
    domain_counts = {
        str(r["domain"]): int(r["len"])
        for r in bags.group_by("domain").len().sort("domain").to_dicts()
    }
    cell_counts = {
        str(r["cell"]): int(r["len"])
        for r in bags.group_by("cell").len().sort("cell").to_dicts()
    }
    out: dict[str, object] = {
        "n_bags": int(bags.height),
        "n_rows": int(df.height),
        "n_true_rows": int(df["is_true"].sum()),
        "n_bags_with_truth": int(df.group_by("bag").agg(pl.col("is_true").any().alias("t"))["t"].sum()),
        "fold_counts": fold_counts,
        "stratum_counts": stratum_counts,
        "domain_counts": domain_counts,
        "cell_counts": cell_counts,
    }
    if "split" in df.columns:
        sb = df.select("bag", "split").unique(subset=["bag"])
        out["split_counts"] = {
            str(r["split"]): int(r["len"])
            for r in sb.group_by("split").len().sort("split").to_dicts()
        }
    return out


def _validate_feature_schema(schema: dict, df: pl.DataFrame) -> None:
    fs = lgb_baseline.FeatureSchema(
        spectral_cols=tuple(schema["spectral_cols"]),
        prior_cols=tuple(schema["prior_cols"]),
        shape_cols=tuple(schema["shape_cols"]),
        np_clear_cols=tuple(schema["np_clear_cols"]),
        ppm_col=schema["ppm_col"],
        lit_col=schema["lit_col"],
        np_flag_cols=tuple(schema["np_flag_cols"]),
    )
    all_needed = {
        fs.bag_col,
        fs.formula_col,
        fs.truth_col,
        fs.key_col,
        *fs.spectral_cols,
        *fs.prior_cols,
        *fs.shape_cols,
        *schema["core_engine_cols"],
        *schema["monotone_prior_cols"],
    }
    if fs.ppm_col is not None:
        all_needed.add(fs.ppm_col)
    if fs.lit_col is not None:
        all_needed.add(fs.lit_col)
    all_needed.update(fs.np_flag_cols)
    missing = sorted(all_needed - set(df.columns))
    assert not missing, f"panel missing schema columns: {missing}"
    assert set(schema["core_engine_cols"]) <= set(schema["spectral_cols"])
    assert set(schema["monotone_prior_cols"]) <= set(schema["prior_cols"])
    all_feat = set(fs.spectral_cols) | set(fs.prior_cols) | set(fs.shape_cols)
    leaked_present = sorted((set(LEAKED_COLS) | {"hyp_log_prior"}) & all_feat)
    assert not leaked_present, f"leaked columns in feature list: {leaked_present}"


def _v32_domain_pref_expr(timstof_uids: set[str]) -> pl.Expr:
    timstof_list = sorted(timstof_uids)
    return (
        pl.when(
            pl.col("query_id").is_in(timstof_list)
            | pl.col("query_id").str.replace(r":c3$", "").is_in(timstof_list)
            | pl.col("query_id").str.starts_with("ex_enveda_series:")
        )
        .then(pl.lit("timstof"))
        .when(pl.col("query_id").str.starts_with("ex_np500:"))
        .then(pl.lit("orbitrap"))
        .otherwise(pl.lit("timstof"))
    )


def _load_v32_eval1012_clean(
    v32_dir: Path,
    judged_roster: pl.DataFrame,
) -> tuple[pl.DataFrame, dict]:
    eval_meta = json.loads((v32_dir / "slates/eval_1012/panel_meta.json").read_text())
    timstof_uids = set(eval_meta["slices_uids"]["timstof_np_250"]) | set(eval_meta["e180_c2_uids"])

    df_eval = pl.read_parquet(v32_dir / "slates/eval_1012/assembled_candidates.parquet")
    df_eval, n_eval_c3_dupes = _select_unique_query_per_mol(df_eval)
    fwd_eval = _dedup_fwd(pl.read_parquet(v32_dir / "fwd_v8_3dom_eval_1012.parquet"), "ll_fwd_sum")
    df_eval = df_eval.join(fwd_eval, on=["mol_id", "metric_key"], how="left")

    q_eval = (
        df_eval.select("mol_id", "query_id")
        .unique()
        .with_columns(_pref=_v32_domain_pref_expr(timstof_uids))
    )
    mapped_eval, n_eval_not_judged = _map_mols_to_bags(q_eval, judged_roster, "_pref")
    df_eval = df_eval.join(mapped_eval, on=["mol_id", "query_id"], how="inner")
    meta_stats = {
        "n_eval_c3_dupes_dropped": int(n_eval_c3_dupes),
        "n_eval_not_in_judged_roster": int(n_eval_not_judged),
        "timstof_uids": timstof_uids,
    }
    return df_eval, meta_stats


def build_v32(args: argparse.Namespace) -> None:
    t0 = time.time()
    v32_dir = Path(args.v32_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judged_roster = _annotated_judged_roster()
    df_eval, eval_stats = _load_v32_eval1012_clean(v32_dir, judged_roster)
    timstof_uids = eval_stats["timstof_uids"]
    eval_mols = set(df_eval["mol_id"].unique().to_list())

    df_extra = pl.read_parquet(v32_dir / "slates/extra_2148/assembled_candidates.parquet")
    df_extra, n_extra_c3_dupes = _select_unique_query_per_mol(df_extra)
    extra_overlap_mask = df_extra["mol_id"].is_in(list(eval_mols))
    n_extra_overlap_mols = int(df_extra.filter(extra_overlap_mask)["mol_id"].n_unique())
    if n_extra_overlap_mols:
        df_extra = df_extra.filter(~extra_overlap_mask)

    fwd_extra = _dedup_fwd(pl.read_parquet(v32_dir / "fwd_v8_3dom_extra_2148.parquet"), "ll_fwd_sum")
    df_extra = df_extra.join(fwd_extra, on=["mol_id", "metric_key"], how="left")

    q_extra = (
        df_extra.select("mol_id", "query_id")
        .unique()
        .with_columns(_pref=_v32_domain_pref_expr(timstof_uids))
    )
    mapped_extra, n_extra_not_judged = _map_mols_to_bags(q_extra, judged_roster, "_pref")
    df_extra = df_extra.join(mapped_extra, on=["mol_id", "query_id"], how="inner")

    df = pl.concat(
        [
            df_eval.with_columns(pl.lit("eval_1012").alias("split")),
            df_extra.with_columns(pl.lit("extra_2148").alias("split")),
        ],
        how="vertical",
    )

    drop_cols = [c for c in LEAKED_COLS if c in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)

    df, iso_stats = _fix_isorefine_mass_and_ppm(df)
    df = _add_log1p_priors(df, V32_LOG1P_MAP)
    df = df.with_columns(
        pl.col("is_true").cast(pl.Boolean).alias("is_true"),
        pl.col("query_id").str.ends_with(":c3").alias("is_masked_c3"),
    )
    df = _add_shape_cols(df)
    df = _clean_float_nans(df, ("log_p_ppm", *V32_SPECTRAL_COLS, *V32_PRIOR_COLS, *SHAPE_COLS))
    df = df.sort(["bag", "metric_key"])

    n_bags = df["bag"].n_unique()
    n_mols = df["mol_id"].n_unique()
    assert n_bags == n_mols, f"non-1:1 bag/mol_id mapping: bags={n_bags}, mols={n_mols}"
    assert df.select("bag", "metric_key").n_unique() == df.height, "duplicate (bag, metric_key) rows in v32 panel"

    fp_u8, fp_pop, fp_stats = _build_aligned_fps(
        df,
        [v32_dir / "fp_cache_eval_1012.npz", v32_dir / "fp_cache_extra_2148.npz"],
        use_isomers=args.fast_fp,
        isomers_dir=Path(args.isomers_dir),
        build_missing=args.build_fp,
        workers=args.workers,
    )

    peak_stats: dict[str, object] = {"peaks_built": False}
    if args.build_peaks:
        chunk_dirs = [
            v32_dir / "e_pack_eval_1012_p256_chunks",
            v32_dir / "e_pack_extra_2148_p256_chunks",
        ]
        chunk_paths = [p for d in chunk_dirs if d.is_dir() for p in sorted(d.glob("*.pt"))]
        if chunk_paths:
            peak_stats = _build_aligned_peaks(
                df,
                chunk_paths,
                out_dir=out_dir,
                max_peaks=args.max_peaks,
                intensity_frac=args.peak_intensity_frac,
            )

    panel_path = out_dir / "panel.parquet"
    df.write_parquet(panel_path)
    np.save(out_dir / "fp_u8.npy", fp_u8)
    np.save(out_dir / "fp_pop.npy", fp_pop)

    query_z_rank_stats: dict[str, object] = {"query_z_rank_built": False}
    qzr_caches = getattr(args, "query_z_rank_cache", None)
    if qzr_caches:
        qzr = pack_query_z_rank(
            panel_path,
            qzr_caches,
            require_all=bool(getattr(args, "require_query_z_rank", False)),
        )
        query_z_rank_stats = {
            "query_z_rank_built": True,
            "query_z_rank_n_bags": qzr["n_bags"],
            "query_z_rank_n_matched": qzr["n_matched"],
            "query_z_rank_coverage": qzr["coverage"],
        }

    panel_stats = _panel_bag_stats(df)
    schema = {
        "mode": "v32",
        "folds_generation": folds.generation(),
        "spectral_cols": list(V32_SPECTRAL_COLS),
        "prior_cols": list(V32_PRIOR_COLS),
        "shape_cols": list(SHAPE_COLS),
        "np_clear_cols": list(V32_NP_CLEAR_COLS),
        "monotone_prior_cols": list(V32_MONOTONE_PRIOR_COLS),
        "core_engine_cols": list(V32_CORE_ENGINE_COLS),
        "ppm_col": "log_p_ppm",
        "lit_col": "log1p_pc_literature",
        "np_flag_cols": ["in_coconut", "in_lotus"],
        "dropped_leaked_cols": [*LEAKED_COLS, "hyp_log_prior"],
        **panel_stats,
        **fp_stats,
        **iso_stats,
        **peak_stats,
        **query_z_rank_stats,
        "audit": {
            "n_eval_c3_dupes_dropped": eval_stats["n_eval_c3_dupes_dropped"],
            "n_eval_not_in_judged_roster": eval_stats["n_eval_not_in_judged_roster"],
            "n_extra_c3_dupes_dropped": int(n_extra_c3_dupes),
            "n_extra_overlap_eval_mols_dropped": int(n_extra_overlap_mols),
            "n_extra_not_in_judged_roster": int(n_extra_not_judged),
            "wall_s": round(time.time() - t0, 2),
        },
    }
    _validate_feature_schema(schema, df)
    _write_json(out_dir / "schema.json", schema)
    print(json.dumps(schema, indent=2, default=_json_default))


def _extract_pt_part(pt_path: Path) -> pl.DataFrame:
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    qids: list[str] = []
    mols: list[int] = []
    keys: list[str] = []
    ll_parts: list[np.ndarray] = []
    obs_parts: list[np.ndarray] = []
    unm_parts: list[np.ndarray] = []
    sm_parts: list[np.ndarray] = []
    for bag in payload["bags"]:
        valid = np.asarray(bag["cand_valid"], dtype=bool)
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        qid = str(bag["query_id"])
        mid = int(bag["mol_id"])
        mks = bag["metric_keys"]
        qids.extend([qid] * len(idx))
        mols.extend([mid] * len(idx))
        keys.extend(str(mks[i]) for i in idx.tolist())
        ll_parts.append(np.asarray(bag["ll_fwd"], dtype=np.float64)[idx])
        obs_parts.append(np.asarray(bag["fwd_ll_obs"], dtype=np.float64)[idx])
        unm_parts.append(np.asarray(bag["fwd_unmatched_mass"], dtype=np.float64)[idx])
        sm_parts.append(np.asarray(bag["fwd_smooth_log_m"], dtype=np.float64)[idx])
    if not qids:
        return pl.DataFrame(
            schema={
                "query_id": pl.String,
                "mol_id": pl.Int64,
                "metric_key": pl.String,
                "ll_fwd": pl.Float64,
                "fwd_ll_obs": pl.Float64,
                "fwd_unmatched_mass": pl.Float64,
                "fwd_smooth_log_m": pl.Float64,
            }
        )
    return pl.DataFrame(
        {
            "query_id": pl.Series(qids, dtype=pl.String),
            "mol_id": pl.Series(mols, dtype=pl.Int64),
            "metric_key": pl.Series(keys, dtype=pl.String),
            "ll_fwd": pl.Series(np.concatenate(ll_parts), dtype=pl.Float64),
            "fwd_ll_obs": pl.Series(np.concatenate(obs_parts), dtype=pl.Float64),
            "fwd_unmatched_mass": pl.Series(np.concatenate(unm_parts), dtype=pl.Float64),
            "fwd_smooth_log_m": pl.Series(np.concatenate(sm_parts), dtype=pl.Float64),
        }
    )


def _format_pretrain_panel(df: pl.DataFrame) -> pl.DataFrame:
    df = _add_log1p_priors(df, PRETRAIN_LOG1P_MAP)
    df = df.with_columns(
        pl.col("is_true").cast(pl.Boolean).alias("is_true"),
        pl.col("query_id").str.ends_with(":c3").alias("is_masked_c3"),
        pl.col("is_c3").cast(pl.Int8).alias("is_c3"),
        pl.col("c1_n_matched_peaks").cast(pl.Int64).alias("c1_n_matched_peaks"),
    )
    df = _add_shape_cols(df)
    float_cols = (
        "log_p_ppm",
        "ll_fwd",
        "fwd_ll_obs",
        "fwd_unmatched_mass",
        "fwd_smooth_log_m",
        "log_p_iso",
        "s_ret",
        "s_analog_mode_a",
        "s_analog_max_mode_a",
        "max_sim_mode_a",
        "s_analog_mode_b",
        "s_analog_max_mode_b",
        "max_sim_mode_b",
        "s_c1",
        "in_coconut_or_lotus",
        "n_curated_dbs",
        "pc_lit",
        "synonyms",
        "n_cids",
        "log1p_pc_literature",
        "log1p_synonyms",
        "log1p_n_cids",
        "np_likeness",
        *SHAPE_COLS,
    )
    df = df.with_columns(pl.col(c).cast(pl.Float64).fill_nan(None).alias(c) for c in float_cols)
    return df.select(list(PRETRAIN_PANEL_COLS)).sort(["bag", "metric_key"])


def build_pretrain24k(args: argparse.Namespace) -> None:
    t0 = time.time()
    pre_dir = Path(args.pretrain_dir)
    v32_dir = Path(args.v32_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judged_roster = _annotated_judged_roster()

    df_zs_raw, zs_meta = _load_v32_eval1012_clean(v32_dir, judged_roster)
    df_zs_raw, zs_iso_stats = _fix_isorefine_mass_and_ppm(df_zs_raw)
    df_zs = _format_pretrain_panel(df_zs_raw.rename({"ll_fwd_sum": "ll_fwd"}))
    assert df_zs["bag"].n_unique() == df_zs["mol_id"].n_unique()
    assert df_zs.select("bag", "metric_key").n_unique() == df_zs.height

    zs_bags = df_zs.select("mol_id", "cluster", "family").unique()
    zs_mols = set(zs_bags["mol_id"].to_list())
    zs_clusters = set(zs_bags["cluster"].to_list())
    zs_families = set(zs_bags["family"].to_list())

    pt_dir = pre_dir / "pack_parts_v8oof_top128_p256"
    slate_dir = pre_dir / "slates"
    pt_files = sorted(pt_dir.glob("*.pt"))
    assert pt_files, f"no .pt files found in {pt_dir}"

    parts: list[pl.DataFrame] = []
    total_pt_rows = 0
    for pf in pt_files:
        sf = slate_dir / f"{pf.stem}.parquet"
        assert sf.is_file(), f"missing matching slate parquet: {sf}"
        pt_df = _extract_pt_part(pf)
        total_pt_rows += pt_df.height
        if pt_df.height == 0:
            continue
        sl_df = pl.read_parquet(sf, columns=list(PRETRAIN_SLATE_COLS))
        joined = pt_df.join(sl_df, on=["query_id", "metric_key"], how="inner")
        parts.append(joined)

    df_pre = pl.concat(parts, how="vertical")
    n_pre_raw_queries = df_pre["query_id"].n_unique()
    df_pre, n_pre_c3_dupes = _select_unique_query_per_mol(df_pre)

    owners = pl.read_parquet(pre_dir / "owners_selected.parquet", columns=["mol_id", "is_timstof"]).unique(
        subset=["mol_id"], keep="first"
    )
    q_pre = (
        df_pre.select("mol_id", "query_id")
        .unique()
        .join(owners, on="mol_id", how="left")
        .with_columns(
            _pref=pl.when(pl.col("is_timstof").fill_null(False))
            .then(pl.lit("timstof"))
            .otherwise(pl.lit("non_timstof"))
        )
        .drop("is_timstof")
    )
    mapped_pre, n_pre_not_judged = _map_mols_to_bags(q_pre, judged_roster, "_pref")

    mol_ov = mapped_pre["mol_id"].is_in(list(zs_mols))
    clu_ov = mapped_pre["cluster"].is_in(list(zs_clusters))
    fam_ov = mapped_pre["family"].is_in(list(zs_families))
    any_ov = mol_ov | clu_ov | fam_ov
    n_mol_ov = int(mol_ov.sum())
    n_clu_ov = int(clu_ov.sum())
    n_fam_ov = int(fam_ov.sum())
    n_any_ov = int(any_ov.sum())
    mapped_pre = mapped_pre.filter(~any_ov)

    df_pre = df_pre.join(mapped_pre, on=["mol_id", "query_id"], how="inner")
    df_pre = _format_pretrain_panel(df_pre)

    assert df_pre.schema == df_zs.schema, f"schema mismatch: {df_pre.schema} vs {df_zs.schema}"
    assert df_pre["bag"].n_unique() == df_pre["mol_id"].n_unique()
    assert df_pre.select("bag", "metric_key").n_unique() == df_pre.height

    pre_bags = df_pre.select("mol_id", "cluster", "family").unique()
    assert not (set(pre_bags["mol_id"].to_list()) & zs_mols)
    assert not (set(pre_bags["cluster"].to_list()) & zs_clusters)
    assert not (set(pre_bags["family"].to_list()) & zs_families)

    zs_fp_u8, zs_fp_pop, zs_fp_stats = _build_aligned_fps(
        df_zs,
        [v32_dir / "fp_cache_eval_1012.npz"],
        use_isomers=args.fast_fp,
        isomers_dir=Path(args.isomers_dir),
        build_missing=args.build_fp,
        workers=args.workers,
    )
    np.save(out_dir / "eval_1012_zeroshot_fp_u8.npy", zs_fp_u8)
    np.save(out_dir / "eval_1012_zeroshot_fp_pop.npy", zs_fp_pop)

    pre_fp_stats: dict[str, object] = {"fp_built": False, "fp_coverage": None, "fp_zero_pop_rows": None}
    if args.build_fp or args.fast_fp:
        pre_fp_u8, pre_fp_pop, pre_fp_res = _build_aligned_fps(
            df_pre,
            [v32_dir / "fp_cache_eval_1012.npz", v32_dir / "fp_cache_extra_2148.npz"],
            use_isomers=True,
            isomers_dir=Path(args.isomers_dir),
            build_missing=args.build_fp,
            workers=args.workers,
        )
        np.save(out_dir / "fp_u8.npy", pre_fp_u8)
        np.save(out_dir / "fp_pop.npy", pre_fp_pop)
        pre_fp_stats = {"fp_built": True, **pre_fp_res}

    pre_peak_stats: dict[str, object] = {"peaks_built": False}
    zs_peak_stats: dict[str, object] = {"peaks_built": False}
    if args.build_peaks:
        pre_peak_stats = _build_aligned_peaks(
            df_pre,
            pt_files,
            out_dir=out_dir,
            max_peaks=args.max_peaks,
            intensity_frac=args.peak_intensity_frac,
        )
        zs_chunk_dir = v32_dir / "e_pack_eval_1012_p256_chunks"
        zs_chunk_paths = sorted(zs_chunk_dir.glob("*.pt")) if zs_chunk_dir.is_dir() else []
        if zs_chunk_paths:
            zs_peak_stats = _build_aligned_peaks(
                df_zs,
                zs_chunk_paths,
                out_dir=out_dir,
                prefix="eval_1012_zeroshot",
                max_peaks=args.max_peaks,
                intensity_frac=args.peak_intensity_frac,
            )

    pre_panel_path = out_dir / "panel.parquet"
    zs_panel_path = out_dir / "eval_1012_zeroshot.parquet"
    df_pre.write_parquet(pre_panel_path)
    df_zs.write_parquet(zs_panel_path)

    pre_qzr_stats: dict[str, object] = {"query_z_rank_built": False}
    zs_qzr_stats: dict[str, object] = {"query_z_rank_built": False}
    qzr_caches = getattr(args, "query_z_rank_cache", None)
    if qzr_caches:
        req_qzr = bool(getattr(args, "require_query_z_rank", False))
        pre_qzr = pack_query_z_rank(pre_panel_path, qzr_caches, require_all=req_qzr)
        pre_qzr_stats = {
            "query_z_rank_built": True,
            "query_z_rank_n_bags": pre_qzr["n_bags"],
            "query_z_rank_n_matched": pre_qzr["n_matched"],
            "query_z_rank_coverage": pre_qzr["coverage"],
        }
        zs_qzr = pack_query_z_rank(zs_panel_path, qzr_caches, require_all=req_qzr)
        zs_qzr_stats = {
            "query_z_rank_built": True,
            "query_z_rank_n_bags": zs_qzr["n_bags"],
            "query_z_rank_n_matched": zs_qzr["n_matched"],
            "query_z_rank_coverage": zs_qzr["coverage"],
        }

    pre_stats = _panel_bag_stats(df_pre)
    zs_stats = _panel_bag_stats(df_zs)
    schema = {
        "mode": "pretrain24k",
        "folds_generation": folds.generation(),
        "spectral_cols": list(PRETRAIN_SPECTRAL_COLS),
        "prior_cols": list(PRETRAIN_PRIOR_COLS),
        "shape_cols": list(SHAPE_COLS),
        "np_clear_cols": list(PRETRAIN_NP_CLEAR_COLS),
        "monotone_prior_cols": list(PRETRAIN_MONOTONE_PRIOR_COLS),
        "core_engine_cols": list(PRETRAIN_CORE_ENGINE_COLS),
        "ppm_col": "log_p_ppm",
        "lit_col": "log1p_pc_literature",
        "np_flag_cols": ["in_coconut_or_lotus"],
        **pre_stats,
        **pre_fp_stats,
        **pre_peak_stats,
        **pre_qzr_stats,
        "zeroshot_stats": {**zs_stats, **zs_iso_stats, **zs_fp_stats, **zs_peak_stats, **zs_qzr_stats},
        "audit": {
            "n_pt_files": len(pt_files),
            "n_pt_valid_rows": int(total_pt_rows),
            "n_pre_raw_queries": int(n_pre_raw_queries),
            "n_pre_c3_dupes_dropped": int(n_pre_c3_dupes),
            "n_pre_not_in_judged_roster": int(n_pre_not_judged),
            "n_overlap_mol_id": n_mol_ov,
            "n_overlap_cluster": n_clu_ov,
            "n_overlap_family": n_fam_ov,
            "n_overlap_bags_dropped": n_any_ov,
            "n_zs_c3_dupes_dropped": zs_meta["n_eval_c3_dupes_dropped"],
            "n_zs_not_in_judged_roster": zs_meta["n_eval_not_in_judged_roster"],
            "wall_s": round(time.time() - t0, 2),
        },
    }
    _validate_feature_schema(schema, df_pre)
    _validate_feature_schema(schema, df_zs)
    _write_json(out_dir / "schema.json", schema)
    print(json.dumps(schema, indent=2, default=_json_default))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="build_ranker_panel")
    ap.add_argument("--mode", choices=("v32", "pretrain24k"), default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--v32-dir", type=Path, default=DEFAULT_V32_DIR)
    ap.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    ap.add_argument("--isomers-dir", type=Path, default=DEFAULT_ISOMERS_DIR)
    ap.add_argument("--build-fp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fast-fp", action="store_true")
    ap.add_argument("--build-peaks", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-peaks", type=int, default=128)
    ap.add_argument("--peak-intensity-frac", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--query-z-rank-cache", type=Path, action="append", default=None)
    ap.add_argument("--require-query-z-rank", action="store_true", default=False)
    ap.add_argument("--pack-query-z-rank-only", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.pack_query_z_rank_only is not None:
        if not args.query_z_rank_cache:
            ap.error("--pack-query-z-rank-only requires at least one --query-z-rank-cache")
        res = pack_query_z_rank(
            args.pack_query_z_rank_only,
            args.query_z_rank_cache,
            require_all=bool(args.require_query_z_rank),
        )
        print(json.dumps(res, indent=2, default=_json_default))
        return 0
    if args.mode is None or args.out_dir is None:
        ap.error("--mode and --out-dir are required unless --pack-query-z-rank-only is provided")
    if args.require_query_z_rank and not args.query_z_rank_cache:
        ap.error("--require-query-z-rank requires at least one --query-z-rank-cache")
    if args.mode == "v32":
        build_v32(args)
    else:
        build_pretrain24k(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
