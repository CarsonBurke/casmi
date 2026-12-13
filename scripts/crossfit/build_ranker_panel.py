from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import morgan_fingerprints
from casmi.models.e2s.isomers import IsomerStore
from casmi.pipeline.crossfit import ROOT, lgb_baseline, rankeval, roster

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

V32_MONOTONE_PRIOR_COLS = V32_NP_CLEAR_COLS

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


def _build_aligned_fps(
    df: pl.DataFrame,
    cache_paths: list[Path],
    *,
    use_isomers: bool = False,
    isomers_dir: Path = DEFAULT_ISOMERS_DIR,
    build_missing: bool = False,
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
        hit = idx >= 0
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
                sub_hit = sub_idx >= 0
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
            rd_u8 = np.ascontiguousarray(bits_u64, dtype=np.uint64).view(np.uint8)
            rd_pop = POPCNT_LUT[rd_u8].sum(axis=1, dtype=np.int16)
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

    stats = {
        "fp_coverage": float(matched.mean()) if n else 0.0,
        "fp_matched_rows": int(matched.sum()),
        "fp_total_rows": int(n),
        "fp_from_cache": n_from_cache,
        "fp_from_isomers": n_from_isomers,
        "fp_from_rdkit": n_from_rdkit,
    }
    return out_u8, out_pop, stats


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

    df.write_parquet(out_dir / "panel.parquet")
    np.save(out_dir / "fp_u8.npy", fp_u8)
    np.save(out_dir / "fp_pop.npy", fp_pop)

    panel_stats = _panel_bag_stats(df)
    schema = {
        "mode": "v32",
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

    pre_fp_stats: dict[str, object] = {"fp_built": False, "fp_coverage": None}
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

    df_pre.write_parquet(out_dir / "panel.parquet")
    df_zs.write_parquet(out_dir / "eval_1012_zeroshot.parquet")

    pre_stats = _panel_bag_stats(df_pre)
    zs_stats = _panel_bag_stats(df_zs)
    schema = {
        "mode": "pretrain24k",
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
        "zeroshot_stats": {**zs_stats, **zs_fp_stats},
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
    ap.add_argument("--mode", choices=("v32", "pretrain24k"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v32-dir", type=Path, default=DEFAULT_V32_DIR)
    ap.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    ap.add_argument("--isomers-dir", type=Path, default=DEFAULT_ISOMERS_DIR)
    ap.add_argument("--build-fp", action="store_true")
    ap.add_argument("--fast-fp", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "v32":
        build_v32(args)
    else:
        build_pretrain24k(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
