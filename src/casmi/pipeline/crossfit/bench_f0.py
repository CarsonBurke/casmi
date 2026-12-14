from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.core.metric import MAX_RANK, expected_rr
from casmi.pipeline.crossfit import lb_calibrate, panel

C2_BENCH_DIR = panel.RUNS / "c2_np_bench_f0"
EXT_BENCH_DIR = panel.RUNS / "ext_bench_f0"
C3_BENCH_DIR = panel.RUNS / "c3_bench_f0"
SEED = 20261213


def _top_ranked(iss: pl.DataFrame) -> pl.DataFrame:
    counts = iss.group_by("molecule_id", "rank").agg(pl.len().alias("n_at_rank")).sort("molecule_id", "rank")
    counts = counts.with_columns(better=(pl.col("n_at_rank").cum_sum().over("molecule_id") - pl.col("n_at_rank")).cast(pl.Int64))
    return iss.join(counts, on=["molecule_id", "rank"], how="left").filter(pl.col("better") < MAX_RANK)


def _judge_against_bags(issued: pl.DataFrame, bags_df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    if bags_df.is_empty():
        raise ValueError("bags_df is empty")
    want_ids = bags_df["molecule_id"].cast(pl.String)
    iss = issued.select(
        pl.col("molecule_id").cast(pl.String),
        pl.col("rank").cast(pl.Int32),
        pl.col("key").cast(pl.String),
    )
    bad = iss.filter(~pl.col("molecule_id").is_in(want_ids.implode()))
    if bad.height:
        raise ValueError(f"issued contains {bad['molecule_id'].n_unique()} molecule_ids outside bench")
    flags: list[str] = []
    n_uniq_pairs = iss.unique(["molecule_id", "key"]).height
    if n_uniq_pairs < iss.height:
        flags.append(f"dup_keys={iss.height - n_uniq_pairs}")
    cov = iss["molecule_id"].n_unique() / max(bags_df.height, 1)
    if cov < 0.95:
        flags.append(f"cov={cov:.2f}")
    truth = bags_df.select("bag", pl.col("molecule_id").cast(pl.String), truth=pl.col("key").cast(pl.String))
    ranked = _top_ranked(iss)
    hits = (
        ranked.join(truth, on="molecule_id")
        .filter(pl.col("key") == pl.col("truth"))
        .sort("bag", "better")
        .unique("bag", keep="first")
    )
    if hits.height:
        rr_vals = expected_rr(
            hits["better"].to_numpy(),
            hits["n_at_rank"].to_numpy().astype(np.int64) - 1,
        )
        top1_vals = (hits["better"].to_numpy() == 0).astype(np.float64)
        top5_vals = (hits["better"].to_numpy() < 5).astype(np.float64)
        hits = hits.select("bag").with_columns(
            rr=pl.Series(rr_vals, dtype=pl.Float64),
            top1=pl.Series(top1_vals, dtype=pl.Float64),
            top5=pl.Series(top5_vals, dtype=pl.Float64),
            hit25=pl.lit(1.0, dtype=pl.Float64),
        )
    else:
        hits = pl.DataFrame(
            schema={
                "bag": truth.schema["bag"],
                "rr": pl.Float64,
                "top1": pl.Float64,
                "top5": pl.Float64,
                "hit25": pl.Float64,
            }
        )
    out = (
        truth.select("bag")
        .join(hits, on="bag", how="left")
        .with_columns(
            pl.col("rr").fill_null(0.0),
            pl.col("top1").fill_null(0.0),
            pl.col("top5").fill_null(0.0),
            pl.col("hit25").fill_null(0.0),
        )
    )
    return out, flags


def _boot_mean(df: pl.DataFrame, col: str = "rr", draws: int = 1000, seed: int = SEED) -> dict:
    if df.is_empty():
        return {"bags": 0, "clusters": 0, "rr": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = np.ones(df.height, dtype=np.float64)
    return lb_calibrate._cluster_boot(df[col].to_numpy(), w, df["cluster"].to_numpy(), draws=draws, seed=seed)


def _read_query_slice_cols(path: Path) -> pl.DataFrame:
    cols = set(pq.read_schema(path).names)
    want = [c for c in ("molecule_id", "adduct", "ionization_mode", "precursor_mz") if c in cols]
    df = pl.read_parquet(path, columns=want)
    if "ionization_mode" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("ionization_mode"))
    if "adduct" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("adduct"))
    if "precursor_mz" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("precursor_mz"))
    return df.select(
        pl.col("molecule_id").cast(pl.String),
        pl.col("adduct").cast(pl.String),
        pl.col("ionization_mode").cast(pl.String),
        pl.col("precursor_mz").cast(pl.Float64),
    )


def _query_slice_meta(test_paths: Path | list[Path]) -> pl.DataFrame:
    paths = [test_paths] if isinstance(test_paths, Path) else list(test_paths)
    frames = [_read_query_slice_cols(p) for p in paths if p.is_file()]
    if not frames:
        return pl.DataFrame(
            schema={
                "molecule_id": pl.String,
                "primary_adduct": pl.String,
                "n_pol": pl.UInt32,
                "med_pmz": pl.Float64,
                "adduct_grp": pl.String,
                "pol_grp": pl.String,
                "mass_bin": pl.String,
            }
        )
    q = pl.concat(frames, how="vertical")
    q = q.with_columns(
        _pol=pl.when(
            pl.col("ionization_mode").str.to_uppercase().str.starts_with("NEG").fill_null(False)
            | pl.col("adduct").str.ends_with("-").fill_null(False)
        )
        .then(pl.lit(-1))
        .otherwise(pl.lit(1))
    )
    return (
        q.group_by("molecule_id")
        .agg(
            primary_adduct=pl.col("adduct").drop_nulls().mode().sort().first(),
            n_pol=pl.col("_pol").n_unique(),
            med_pmz=pl.col("precursor_mz").median(),
        )
        .with_columns(
            adduct_grp=pl.when(pl.col("primary_adduct") == "[M+H]+")
            .then(pl.lit("[M+H]+"))
            .when(pl.col("primary_adduct") == "[M-H]-")
            .then(pl.lit("[M-H]-"))
            .otherwise(pl.lit("other_add")),
            pol_grp=pl.when(pl.col("n_pol") > 1).then(pl.lit("multi_pol")).otherwise(pl.lit("single_pol")),
            mass_bin=pl.when(pl.col("med_pmz").is_null() | pl.col("med_pmz").is_nan())
            .then(pl.lit("unknown"))
            .when(pl.col("med_pmz") < 250.0)
            .then(pl.lit("<250"))
            .when(pl.col("med_pmz") < 350.0)
            .then(pl.lit("250-350"))
            .when(pl.col("med_pmz") < 450.0)
            .then(pl.lit("350-450"))
            .when(pl.col("med_pmz") < 600.0)
            .then(pl.lit("450-600"))
            .otherwise(pl.lit(">600")),
        )
    )


def panel_query_meta(queries_dir: Path = panel.QUERIES) -> pl.DataFrame:
    paths = sorted(queries_dir.glob("batch*/test.parquet"))
    return _query_slice_meta(paths)


def slice_diagnostics(
    scored: pl.DataFrame,
    query_meta: pl.DataFrame,
    *,
    draws: int = 0,
    seed: int = SEED,
) -> dict[str, dict[str, dict]]:
    j = scored.with_columns(pl.col("molecule_id").cast(pl.String)).join(query_meta, on="molecule_id", how="left")
    if "ppm" in j.columns:
        abs_ppm = pl.col("ppm").cast(pl.Float64).abs()
        j = j.with_columns(
            ppm_bin=pl.when(abs_ppm.is_null() | abs_ppm.is_nan())
            .then(pl.lit("unknown"))
            .when(abs_ppm < 2.0)
            .then(pl.lit("<2ppm"))
            .when(abs_ppm < 5.0)
            .then(pl.lit("2-5ppm"))
            .when(abs_ppm <= 10.0)
            .then(pl.lit("5-10ppm"))
            .otherwise(pl.lit(">10ppm"))
        )
    out: dict[str, dict[str, dict]] = {}
    groups = [
        ("adduct", "adduct_grp", ("[M+H]+", "[M-H]-", "other_add")),
        ("polarity", "pol_grp", ("single_pol", "multi_pol")),
        ("mass_bin", "mass_bin", ("<250", "250-350", "350-450", "450-600", ">600", "unknown")),
    ]
    if "ppm_bin" in j.columns:
        groups.append(("ppm_bin", "ppm_bin", ("<2ppm", "2-5ppm", "5-10ppm", ">10ppm", "unknown")))
    for label, col, order in groups:
        sub_out: dict[str, dict] = {}
        for val in order:
            sub = j.filter(pl.col(col) == val)
            if sub.height:
                st = _boot_mean(sub, draws=draws, seed=seed)
                sub_out[val] = {"bags": st["bags"], "clusters": st["clusters"], "rr": round(float(st["rr"]), 4)}
        out[label] = sub_out
    return out


def judge_c2_np_bench(
    issued: pl.DataFrame | Path,
    *,
    bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = C2_BENCH_DIR if bench_dir is None else bench_dir
    bags = pl.read_parquet(bench_dir / "bags.parquet")
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)
    by_lit = {
        lb: _boot_mean(j.filter(pl.col("lit_bin") == lb), draws=draws, seed=seed + i + 1)
        for i, lb in enumerate(("le10", "11_100", "101_1000", "gt1000"))
    }
    by_dom = {
        dm: _boot_mean(j.filter(pl.col("domain") == dm), draws=draws, seed=seed + 10 + i)
        for i, dm in enumerate(("orbitrap", "qtof"))
    }
    test_p = bench_dir / "test.parquet"
    slices = slice_diagnostics(j, _query_slice_meta(test_p), draws=0) if test_p.is_file() else {}
    return {
        "bench": "c2_np_bench_f0",
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "hit25": float(j["hit25"].mean()),
        "by_lit_bin": by_lit,
        "by_domain": by_dom,
        "slices": slices,
        "flags": flags,
        "rr_df": rr_df,
    }


def judge_ext_bench(
    issued: pl.DataFrame | Path,
    *,
    bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = EXT_BENCH_DIR if bench_dir is None else bench_dir
    bags = pl.read_parquet(bench_dir / "bags.parquet")
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)
    by_dom = {
        dm: _boot_mean(j.filter(pl.col("domain") == dm), draws=draws, seed=seed + i + 1)
        for i, dm in enumerate(sorted(j["domain"].unique().to_list()))
    }
    return {
        "bench": "ext_bench_f0",
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "hit25": float(j["hit25"].mean()),
        "by_domain": by_dom,
        "flags": flags,
        "rr_df": rr_df,
    }


def judge_c3_bench(
    issued: pl.DataFrame | Path,
    subset: str,
    *,
    bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    bench_dir = C3_BENCH_DIR if bench_dir is None else bench_dir
    iss = pl.read_parquet(issued) if isinstance(issued, Path) else issued
    if subset in ("c3b_tan85", "c3b_tan65"):
        bags = pl.read_parquet(bench_dir / "c3b_timstof_f0_masks.parquet")
        lib_col = "remove_ik14s_tan85" if subset == "c3b_tan85" else "remove_ik14s_tan65"
        db_col = "remove_db_ik14s_tan85" if subset == "c3b_tan85" else "remove_db_ik14s_tan65"
    elif subset in ("c3a_tan85", "c3a_fold_disjoint"):
        bags = pl.read_parquet(bench_dir / "c3a_absent_np_f0_masks.parquet")
        lib_col = "remove_ik14s_tan85" if subset == "c3a_tan85" else "remove_ik14s_fold_disjoint"
        db_col = "remove_db_ik14s_tan85" if subset == "c3a_tan85" else "remove_db_ik14s_fold_disjoint"
    else:
        raise ValueError(f"unknown C3 subset: {subset}")

    rr_df, flags = _judge_against_bags(iss, bags)
    j = bags.join(rr_df, on="bag", how="inner")
    overall = _boot_mean(j, draws=draws, seed=seed)

    lib_lookup = {
        str(mid): set(iks or []) - {str(truth_k)}
        for mid, truth_k, iks in zip(
            bags["molecule_id"].to_list(),
            bags["key"].to_list(),
            bags[lib_col].to_list(),
            strict=True,
        )
    }
    db_lookup = (
        {
            str(mid): set(iks or []) - {str(truth_k)}
            for mid, truth_k, iks in zip(
                bags["molecule_id"].to_list(),
                bags["key"].to_list(),
                bags[db_col].to_list(),
                strict=True,
            )
        }
        if db_col in bags.columns
        else {}
    )
    top_iss = _top_ranked(
        iss.select(
            pl.col("molecule_id").cast(pl.String),
            pl.col("rank").cast(pl.Int32),
            pl.col("key").cast(pl.String),
        )
    )
    lib_hits = 0
    db_hits = 0
    hit_mols: set[str] = set()
    for mid, k in top_iss.select(pl.col("molecule_id").cast(pl.String), pl.col("key").cast(pl.String)).iter_rows():
        in_lib = k in lib_lookup.get(mid, ())
        in_db = k in db_lookup.get(mid, ())
        if in_lib:
            lib_hits += 1
            hit_mols.add(mid)
        if in_db:
            db_hits += 1
            hit_mols.add(mid)
    if lib_hits > 0:
        flags.append(f"C3_LIB_MASK_HIT={lib_hits}")
    if db_hits > 0:
        flags.append(f"C3_DB_MASK_HIT={db_hits}")
    return {
        "bench": subset,
        "overall": overall,
        "top1": float(j["top1"].mean()),
        "top5": float(j["top5"].mean()),
        "hit25": float(j["hit25"].mean()),
        "lib_mask_hits": lib_hits,
        "db_mask_hits": db_hits,
        "masked_decoy_hits": lib_hits + db_hits,
        "masked_decoy_queries": len(hit_mols),
        "flags": flags,
        "rr_df": rr_df,
    }


def compare_bench_rr(
    rr_a: pl.DataFrame,
    rr_b: pl.DataFrame,
    bags_df: pl.DataFrame,
    *,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    j = (
        bags_df.select("bag", "cluster")
        .join(rr_a.select("bag", rr_a=pl.col("rr")), on="bag", how="inner")
        .join(rr_b.select("bag", rr_b=pl.col("rr")), on="bag", how="inner")
        .with_columns(diff=pl.col("rr_b") - pl.col("rr_a"))
    )
    st = _boot_mean(j, col="diff", draws=draws, seed=seed)
    return {
        "bags": st["bags"],
        "clusters": st["clusters"],
        "delta": float(st["rr"]),
        "se": float(st["se"]),
        "ci95": [float(st["lo"]), float(st["hi"])],
    }
