from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import ELECTRON
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, bench_f0, c1_gate, panel, roster
from casmi.pipeline.crossfit.inference import InferenceAssets, ReferenceMask, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

SEED = 20261213
DEFAULT_PERTURBATIONS: tuple[str, ...] = (
    "clean",
    "ppm_p2",
    "ppm_p4",
    "ppm_p6",
    "ppm_m4",
    "cal_p4",
    "pos_plus_e",
    "pos_minus_e",
    "noise_floor_tims",
    "drop_ce",
)


def json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _scale_mz_list(mzs, factor: float) -> list[float] | None:
    if mzs is None:
        return None
    out: list[float] = []
    for x in mzs:
        if x is None:
            out.append(float("nan"))
        else:
            v = float(x)
            out.append(v * factor if (math.isfinite(v) and v > 0.0) else v)
    return out


def _add_mz_list(mzs, delta: float) -> list[float] | None:
    if mzs is None:
        return None
    out: list[float] = []
    for x in mzs:
        if x is None:
            out.append(float("nan"))
        else:
            v = float(x)
            out.append(v + delta if (math.isfinite(v) and v > 0.0) else v)
    return out


def apply_ppm_shift(df: pl.DataFrame, ppm: float, *, shift_ms2: bool = False) -> pl.DataFrame:
    if df.is_empty():
        return df
    factor = 1.0 + float(ppm) * 1e-6
    out = df.with_columns(
        pl.when(pl.col("precursor_mz").is_not_null() & (pl.col("precursor_mz") > 0.0))
        .then(pl.col("precursor_mz").cast(pl.Float64) * factor)
        .otherwise(pl.col("precursor_mz").cast(pl.Float64))
        .alias("precursor_mz")
    )
    if shift_ms2 and "ms2_mzs" in out.columns:
        shifted = [_scale_mz_list(m, factor) for m in out["ms2_mzs"].to_list()]
        out = out.with_columns(pl.Series("ms2_mzs", shifted, dtype=pl.List(pl.Float64)))
    return out


def apply_pos_electron_shift(df: pl.DataFrame, sign: float = 1.0, *, shift_ms2: bool = True) -> pl.DataFrame:
    if df.is_empty():
        return df
    delta = float(sign) * float(ELECTRON)
    has_mode = "ionization_mode" in df.columns
    has_ms2 = shift_ms2 and ("ms2_mzs" in df.columns)
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    mode_col = df["ionization_mode"].to_list() if has_mode else [None] * df.height
    ms2_col = df["ms2_mzs"].to_list() if has_ms2 else None
    new_pmz: list[float | None] = []
    new_ms2: list[list[float] | None] = []
    for idx, (p, a, m) in enumerate(zip(pmz_col, add_col, mode_col, strict=True)):
        pol = c1_gate.polarity_code(m, a)
        is_pos = pol > 0
        if p is None:
            new_pmz.append(None)
        else:
            pf = float(p)
            new_pmz.append(pf + delta if (is_pos and math.isfinite(pf) and pf > 0.0) else pf)
        if has_ms2 and ms2_col is not None:
            cur_m = ms2_col[idx]
            new_ms2.append(_add_mz_list(cur_m, delta) if is_pos else (list(cur_m) if cur_m is not None else None))
    cols = [pl.Series("precursor_mz", new_pmz, dtype=pl.Float64)]
    if has_ms2:
        cols.append(pl.Series("ms2_mzs", new_ms2, dtype=pl.List(pl.Float64)))
    return df.with_columns(cols)


def inject_tims_noise_floor(
    df: pl.DataFrame,
    *,
    seed: int = SEED,
    n_noise: int = 120,
    min_intensity: float = 1e-4,
    max_intensity: float = 0.004,
) -> pl.DataFrame:
    if df.is_empty() or n_noise <= 0:
        return df
    rng = np.random.default_rng(seed)
    pmz_col = df["precursor_mz"].to_list()
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    out_m: list[list[float] | None] = []
    out_i: list[list[float] | None] = []
    log_lo = math.log(max(min_intensity, 1e-8))
    log_hi = math.log(max(max_intensity, min_intensity * 1.01))
    for p, m_raw, i_raw in zip(pmz_col, mzs_col, its_col, strict=True):
        if m_raw is None or i_raw is None or p is None:
            out_m.append(m_raw)
            out_i.append(i_raw)
            continue
        pf = float(p)
        if not math.isfinite(pf) or pf <= 0.0:
            out_m.append(list(m_raw))
            out_i.append(list(i_raw))
            continue
        ma = np.asarray(m_raw, dtype=np.float64).reshape(-1)
        ia = np.asarray(i_raw, dtype=np.float64).reshape(-1)
        k = min(len(ma), len(ia))
        ma, ia = ma[:k], ia[:k]
        valid_i = ia[np.isfinite(ia) & (ia > 0.0)]
        scale = float(valid_i.max()) if len(valid_i) else 1.0
        lo_mz = min(50.0, max(10.0, pf * 0.25))
        hi_mz = max(lo_mz + 1.0, pf + 1.5)
        n_mz = rng.uniform(lo_mz, hi_mz, size=n_noise)
        n_it = np.exp(rng.uniform(log_lo, log_hi, size=n_noise)) * scale
        comb_m = np.concatenate([ma, n_mz])
        comb_i = np.concatenate([ia, n_it])
        order = np.argsort(comb_m, kind="mergesort")
        out_m.append(comb_m[order].tolist())
        out_i.append(comb_i[order].tolist())
    return df.with_columns(
        pl.Series("ms2_mzs", out_m, dtype=pl.List(pl.Float64)),
        pl.Series("ms2_normalized_intensities", out_i, dtype=pl.List(pl.Float64)),
    )


def drop_collision_energy(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty() or "collision_energy_ev" not in df.columns:
        return df
    return df.with_columns(pl.lit(None, dtype=pl.String).alias("collision_energy_ev"))


def build_perturbation_map(seed: int = SEED) -> dict[str, Callable[[pl.DataFrame], pl.DataFrame]]:
    return {
        "clean": lambda d: d,
        "ppm_p2": lambda d: apply_ppm_shift(d, 2.0, shift_ms2=False),
        "ppm_p4": lambda d: apply_ppm_shift(d, 4.0, shift_ms2=False),
        "ppm_p6": lambda d: apply_ppm_shift(d, 6.0, shift_ms2=False),
        "ppm_m4": lambda d: apply_ppm_shift(d, -4.0, shift_ms2=False),
        "cal_p4": lambda d: apply_ppm_shift(d, 4.0, shift_ms2=True),
        "pos_plus_e": lambda d: apply_pos_electron_shift(d, 1.0, shift_ms2=True),
        "pos_minus_e": lambda d: apply_pos_electron_shift(d, -1.0, shift_ms2=True),
        "noise_floor_tims": lambda d: inject_tims_noise_floor(d, seed=seed),
        "noise_floor_test": lambda d: inject_tims_noise_floor(d, seed=seed, n_noise=150, max_intensity=0.002),
        "drop_ce": drop_collision_energy,
    }


def predictions_to_issued(
    ranked_keys: dict[str, list[str]],
    ranked_smiles: dict[str, list[str]] | None = None,
) -> pl.DataFrame:
    mids: list[str] = []
    ranks: list[int] = []
    keys: list[str] = []
    smiles_out: list[str] = []
    for mid, ks in ranked_keys.items():
        smis = ranked_smiles.get(mid, ()) if ranked_smiles is not None else ()
        for r, k in enumerate(ks[:MAX_RANK]):
            mids.append(str(mid))
            ranks.append(r)
            keys.append(str(k))
            if ranked_smiles is not None:
                smi = smis[r] if r < len(smis) and smis[r] is not None else ""
                smiles_out.append(str(smi))
    if ranked_smiles is not None:
        return pl.DataFrame(
            {"molecule_id": mids, "rank": ranks, "key": keys, "smiles": smiles_out},
            schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
        )
    return pl.DataFrame(
        {"molecule_id": mids, "rank": ranks, "key": keys},
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )


def compare_issued_parity(
    pred_issued: pl.DataFrame,
    ref_issued: pl.DataFrame,
    *,
    expected_mols: list[str] | set[str] | None = None,
    top_k: int = MAX_RANK,
) -> dict:
    def _to_map(df: pl.DataFrame) -> dict[str, list[str]]:
        s = df.select(
            pl.col("molecule_id").cast(pl.String),
            pl.col("rank").cast(pl.Int32),
            pl.col("key").cast(pl.String),
        ).sort("molecule_id", "rank")
        out: dict[str, list[str]] = {}
        for mid, k in zip(s["molecule_id"].to_list(), s["key"].to_list(), strict=True):
            lst = out.setdefault(mid, [])
            if len(lst) < top_k:
                lst.append(k)
        return out

    pm = _to_map(pred_issued)
    rm = _to_map(ref_issued)
    exp_set = {str(m) for m in expected_mols} if expected_mols is not None else (set(pm.keys()) | set(rm.keys()))
    shared = sorted(exp_set & set(pm.keys()) & set(rm.keys()))
    missing_pred = len(exp_set - set(pm.keys()))
    missing_ref = len(exp_set - set(rm.keys()))
    if not shared:
        return {
            "expected_mols": len(exp_set),
            "shared_mols": 0,
            "missing_in_pred": missing_pred,
            "missing_in_ref": missing_ref,
            "top1_match_rate": None,
            "top5_exact_rate": None,
            "top25_exact_rate": None,
            "mean_jaccard_at_25": None,
            "parity_ok": False,
        }
    t1 = 0
    t5 = 0
    t25 = 0
    jacs: list[float] = []
    for mid in shared:
        a = pm[mid]
        b = rm[mid]
        if a and b and a[0] == b[0]:
            t1 += 1
        if a[:5] == b[:5]:
            t5 += 1
        if a[:top_k] == b[:top_k]:
            t25 += 1
        sa, sb = set(a[:top_k]), set(b[:top_k])
        jacs.append(len(sa & sb) / max(len(sa | sb), 1))
    n = len(shared)
    t25_rate = t25 / n
    return {
        "expected_mols": len(exp_set),
        "shared_mols": n,
        "missing_in_pred": missing_pred,
        "missing_in_ref": missing_ref,
        "top1_match_rate": round(t1 / n, 4),
        "top5_exact_rate": round(t5 / n, 4),
        "top25_exact_rate": round(t25_rate, 4),
        "mean_jaccard_at_25": round(float(np.mean(jacs)), 4),
        "parity_ok": bool(missing_pred == 0 and missing_ref == 0 and t25_rate == 1.0),
    }


def project_wall_time(
    elapsed_s: float,
    n_queries: int,
    *,
    target_queries: int = 5000,
    budget_minutes: float = 180.0,
) -> dict:
    if n_queries <= 0:
        return {
            "elapsed_s": float(elapsed_s),
            "n_queries": 0,
            "ms_per_query": None,
            "projected_5k_minutes": None,
            "timeout_risk": False,
        }
    per_q_s = float(elapsed_s) / float(n_queries)
    proj_m = per_q_s * float(target_queries) / 60.0
    return {
        "elapsed_s": round(float(elapsed_s), 3),
        "n_queries": int(n_queries),
        "ms_per_query": round(per_q_s * 1000.0, 2),
        "projected_5k_minutes": round(proj_m, 2),
        "timeout_risk": bool(proj_m > budget_minutes),
    }


def _predict_batches(
    batches: list[tuple[pl.DataFrame, ReferenceMask | None]],
    assets: InferenceAssets,
    cfg: PipelineConfig,
    *,
    strict: bool = True,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict]:
    merged_keys: dict[str, list[str]] = {}
    merged_smiles: dict[str, list[str]] = {}
    total_elapsed = 0.0
    total_queries = 0
    total_fallbacks = 0
    total_degraded = 0
    errors: list[str] = []
    resolved_shifts: list[bool] = []
    amp_dtype = None
    peak_alloc_mb = 0.0
    peak_reserved_mb = 0.0
    for df_b, mask_b in batches:
        if df_b.is_empty():
            continue
        res = predict_dataframe(df_b, assets, cfg, mask=mask_b, strict=strict)
        merged_keys.update(res.ranked_keys)
        merged_smiles.update(res.ranked_smiles)
        total_elapsed += float(res.report.get("elapsed_s", 0.0))
        total_queries += int(res.report.get("n_queries", 0))
        total_fallbacks += int(res.report.get("n_fallbacks", 0))
        total_degraded += int(res.report.get("deadline_degraded_queries", 0))
        errors.extend(res.report.get("errors", []))
        resolved_shifts.append(bool(res.report.get("resolved_electron_shift", False)))
        amp_dtype = res.report.get("amp_dtype", amp_dtype)
        peak_alloc_mb = max(peak_alloc_mb, float(res.report.get("cuda_peak_alloc_mb", 0.0)))
        peak_reserved_mb = max(peak_reserved_mb, float(res.report.get("cuda_peak_reserved_mb", 0.0)))
    rep = {
        "n_queries": total_queries,
        "n_fallbacks": total_fallbacks,
        "deadline_degraded_queries": total_degraded,
        "elapsed_s": round(total_elapsed, 3),
        "resolved_electron_shift": any(resolved_shifts),
        "amp_dtype": amp_dtype,
        "cuda_peak_alloc_mb": round(peak_alloc_mb, 1),
        "cuda_peak_reserved_mb": round(peak_reserved_mb, 1),
        "errors": errors[:20],
    }
    return merged_keys, merged_smiles, rep


def run_perturbation_suite(
    batches: list[tuple[pl.DataFrame, ReferenceMask | None]],
    bags_df: pl.DataFrame,
    assets: InferenceAssets,
    cfg: PipelineConfig,
    *,
    perturbations: tuple[str, ...] = DEFAULT_PERTURBATIONS,
    ref_issued: pl.DataFrame | None = None,
    strict: bool = True,
    draws: int = 500,
    seed: int = SEED,
    budget_minutes: float = 180.0,
) -> dict:
    pmap = build_perturbation_map(seed=seed)
    order = ["clean"] + [p for p in perturbations if p != "clean"]
    for p in order:
        if p not in pmap:
            raise ValueError(f"unknown perturbation: {p!r}; valid={sorted(pmap)}")

    results: dict[str, dict] = {}
    clean_rr: pl.DataFrame | None = None
    clean_issued: pl.DataFrame | None = None
    clean_wall: dict | None = None

    for name in order:
        fn = pmap[name]
        p_batches = [(fn(df_b), mask_b) for df_b, mask_b in batches]
        ranked_keys, ranked_smiles, rep = _predict_batches(p_batches, assets, cfg, strict=strict)
        issued = predictions_to_issued(ranked_keys, ranked_smiles)
        rr_df, hygiene = bench_f0._judge_against_bags(issued, bags_df)
        n_km = bench_f0.count_key_smiles_mismatches(issued)
        j = bags_df.join(rr_df, on="bag", how="inner")
        ov = bench_f0._boot_mean(j, draws=draws, seed=seed)
        wall = project_wall_time(rep["elapsed_s"], rep["n_queries"], budget_minutes=budget_minutes)
        entry = {
            "rr": round(float(ov["rr"]), 4) if np.isfinite(ov["rr"]) else None,
            "se": round(float(ov["se"]), 4) if np.isfinite(ov["se"]) else None,
            "top1": round(float(j["top1"].mean()), 4),
            "hit25": round(float(j["hit25"].mean()), 4),
            "bags": int(ov["bags"]),
            "clusters": int(ov["clusters"]),
            "n_fallbacks": int(rep["n_fallbacks"]),
            "key_smiles_mismatches": int(n_km),
            "resolved_electron_shift": bool(rep["resolved_electron_shift"]),
            "cuda_peak_alloc_mb": float(rep.get("cuda_peak_alloc_mb", 0.0)),
            "cuda_peak_reserved_mb": float(rep.get("cuda_peak_reserved_mb", 0.0)),
            "wall": wall,
            "hygiene": hygiene,
            "vs_clean": None,
        }
        if name == "clean":
            clean_rr = rr_df
            clean_issued = issued
            clean_wall = wall
        elif clean_rr is not None:
            comp = bench_f0.compare_bench_rr(clean_rr, rr_df, bags_df, draws=draws, seed=seed)
            ci0 = round(float(comp["ci95"][0]), 4) if np.isfinite(comp["ci95"][0]) else None
            ci1 = round(float(comp["ci95"][1]), 4) if np.isfinite(comp["ci95"][1]) else None
            entry["vs_clean"] = {
                "delta": round(float(comp["delta"]), 4) if np.isfinite(comp["delta"]) else None,
                "se": round(float(comp["se"]), 4) if np.isfinite(comp["se"]) else None,
                "ci95": [ci0, ci1],
            }
        results[name] = entry

    flags: list[str] = []
    if results["clean"]["n_fallbacks"] > 0:
        flags.append(f"FALLBACKS_NONZERO={results['clean']['n_fallbacks']}")
    max_km = max((int(st.get("key_smiles_mismatches", 0)) for st in results.values()), default=0)
    if max_km > 0:
        flags.append(f"KEY_SMILES_MISMATCH={max_km}")
    if clean_wall is not None and clean_wall["timeout_risk"]:
        flags.append(f"TIMEOUT_RISK>{int(budget_minutes)}m")

    def _delta(key: str) -> float | None:
        item = results.get(key)
        if item is None or item["vs_clean"] is None or item["vs_clean"]["delta"] is None:
            return None
        return float(item["vs_clean"]["delta"])

    d_p4 = _delta("ppm_p4")
    d_c4 = _delta("cal_p4")
    if (d_p4 is not None and d_p4 < -0.08) or (d_c4 is not None and d_c4 < -0.08):
        flags.append("PPM_CLIFF")
    d_p6 = _delta("ppm_p6")
    if d_p6 is not None and d_p6 < -0.15:
        flags.append("PPM6_COLLAPSE")
    d_pe = _delta("pos_plus_e")
    d_me = _delta("pos_minus_e")
    if (d_pe is not None and d_pe < -0.05) or (d_me is not None and d_me < -0.05):
        flags.append("ESHIFT_FRAGILE")
    d_nf = _delta("noise_floor_tims")
    d_nt = _delta("noise_floor_test")
    if (d_nf is not None and d_nf < -0.05) or (d_nt is not None and d_nt < -0.05):
        flags.append("NOISE_FRAGILE")
    d_ce = _delta("drop_ce")
    if d_ce is not None and d_ce < -0.05:
        flags.append("CE_FRAGILE")

    parity = None
    if ref_issued is not None and clean_issued is not None:
        parity = compare_issued_parity(
            clean_issued,
            ref_issued,
            expected_mols=bags_df["molecule_id"].cast(pl.String).to_list(),
        )
        if not parity["parity_ok"]:
            flags.append("SERVE_EVAL_DRIFT")

    return json_sanitize({
        "perturbations": results,
        "wall_clean": clean_wall,
        "parity": parity,
        "flags": flags,
    })


def removed_keys_for_bags(
    bags_df: pl.DataFrame,
    arm: str = "all",
    *,
    struct_path: Path | None = None,
) -> set[str]:
    if bags_df.is_empty() or arm == "served":
        return set()
    sub = bags_df.filter(pl.col("class").ne_missing(1)) if arm == "class" and "class" in bags_df.columns else bags_df
    if sub.is_empty():
        return set()
    keys: set[str] = set()
    if "key" in sub.columns:
        keys.update(str(k) for k in sub["key"].drop_nulls().to_list() if k)
    sp = (ROOT / "data/corpus/structures.parquet") if struct_path is None else Path(struct_path)
    if sp.is_file() and ("mol_id" in sub.columns or keys):
        struct = pl.read_parquet(sp, columns=["mol_id", "key", "train_ik14s"])
        mk = struct.select("mol_id", pl.concat_list("key", "train_ik14s").list.unique().alias("k")).explode(
            "k", keep_nulls=False, empty_as_null=False
        )
        mids_list: list[pl.Series] = []
        if "mol_id" in sub.columns:
            mids = sub["mol_id"].cast(struct.schema["mol_id"], strict=False).drop_nulls().unique()
            if len(mids):
                mids_list.append(mids)
        if keys:
            key_mids = mk.filter(pl.col("k").is_in(list(keys)))["mol_id"].unique()
            if len(key_mids):
                mids_list.append(key_mids)
        if mids_list:
            seed_mids = pl.concat(mids_list).unique()
            own_k = mk.filter(pl.col("mol_id").is_in(seed_mids.implode()))["k"].unique()
            partner_mids = mk.filter(pl.col("k").is_in(own_k.implode()))["mol_id"].unique()
            all_k = mk.filter(pl.col("mol_id").is_in(partner_mids.implode()))["k"].unique().drop_nulls().to_list()
            keys.update(str(k) for k in all_k if k)
    return keys


def load_subset(
    subset: str,
    *,
    arm: str = "class",
    max_bags: int | None = None,
    seed: int = SEED,
) -> tuple[list[tuple[pl.DataFrame, ReferenceMask | None]], pl.DataFrame]:
    if subset == "c2_np_bench_f0":
        if arm != "all":
            raise ValueError("c2_np_bench_f0 only supports arm='all'")
        d = bench_f0.C2_BENCH_DIR
        bags_df = pl.read_parquet(d / "bags.parquet")
        df = pl.read_parquet(d / "test.parquet")
        rem = np.load(d / "remove_rows_all.npy")
        rem_keys = removed_keys_for_bags(bags_df, arm="all")
        if max_bags is not None and max_bags < bags_df.height:
            rng = np.random.default_rng(seed)
            sel = np.sort(rng.choice(bags_df.height, size=max_bags, replace=False))
            bags_df = bags_df[sel.tolist()]
            want = set(bags_df["molecule_id"].cast(pl.String).to_list())
            df = df.filter(pl.col("molecule_id").cast(pl.String).is_in(list(want)))
        return [(df, ReferenceMask(removed_rows=rem, removed_keys=rem_keys or None))], bags_df

    if subset == "ext_bench_f0":
        if arm != "all":
            raise ValueError("ext_bench_f0 only supports arm='all'")
        d = bench_f0.EXT_BENCH_DIR
        bags_df = pl.read_parquet(d / "bags.parquet")
        df = pl.read_parquet(d / "test.parquet")
        rem = np.load(d / "remove_rows_all.npy")
        rem_keys = removed_keys_for_bags(bags_df, arm="all")
        if max_bags is not None and max_bags < bags_df.height:
            bags_df = bags_df.head(max_bags)
            want = set(bags_df["molecule_id"].cast(pl.String).to_list())
            df = df.filter(pl.col("molecule_id").cast(pl.String).is_in(list(want)))
        return [(df, ReferenceMask(removed_rows=rem, removed_keys=rem_keys or None))], bags_df

    if subset in ("panel_f0_tims_np", "panel_f1_tims_np"):
        fold_id = 0 if subset == "panel_f0_tims_np" else 1
        table = roster.load()
        all_bags = panel.bags(table)
        if "mass_ok" in table.columns and "mass_ok" not in all_bags.columns:
            all_bags = all_bags.join(table.select("bag", "mass_ok"), on="bag", how="left")
        bags_df = all_bags.filter(
            (pl.col("fold") == fold_id)
            & (pl.col("domain") == "timstof")
            & (pl.col("cell").str.split("|").list.get(1) == "np")
            & (pl.col("class").is_in([1, 2]))
            & (pl.col("mass_ok").fill_null(False) if "mass_ok" in all_bags.columns else pl.lit(True))
        )
        if max_bags is not None and max_bags < bags_df.height:
            bags_df = bags_df.head(max_bags)
        batches: list[tuple[pl.DataFrame, ReferenceMask | None]] = []
        mol_col = panel.MOLECULE_ARMS.get(arm)
        rbb = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet") if mol_col is not None else None
        rem_full_p = panel.PANEL / "removal.parquet"
        rem_copy_by_batch: dict[int, list[int]] = {}
        if mol_col is not None and rem_full_p.is_file():
            rc_raw = pl.read_parquet(rem_full_p, columns=["bag", "class", "molecules", "copy_molecules"])
            cm_expr = (
                pl.when(pl.col("class") == 1)
                .then(pl.col("copy_molecules").list.set_difference("molecules"))
                .otherwise(pl.col("copy_molecules"))
                if arm == "class"
                else pl.col("copy_molecules")
            )
            rc_df = (
                rc_raw.with_columns(_cm=cm_expr)
                .join(all_bags.select("bag", "batch"), on="bag", how="inner")
                .group_by("batch")
                .agg(pl.col("_cm").list.explode(keep_nulls=False, empty_as_null=False).unique())
            )
            for b_k, cms in rc_df.iter_rows():
                if cms:
                    rem_copy_by_batch[int(b_k)] = [int(x) for x in cms]
        for b_id in sorted(bags_df["batch"].unique().to_list()):
            sub_bags = bags_df.filter(pl.col("batch") == b_id)
            sub_mids = set(sub_bags["molecule_id"].cast(pl.String).to_list())
            test_p = panel.QUERIES / f"batch{int(b_id):02d}/test.parquet"
            df_b = pl.read_parquet(test_p).filter(pl.col("molecule_id").cast(pl.String).is_in(list(sub_mids)))
            rem = panel.removed(int(b_id), arm)
            rem_keys = removed_keys_for_bags(sub_bags, arm=arm)
            extra_mols: list[int] = list(rem_copy_by_batch.get(int(b_id), ()))
            if rbb is not None and mol_col is not None:
                row_b = rbb.filter(pl.col("batch") == int(b_id))
                if row_b.height == 1:
                    b_mols = row_b[mol_col][0]
                    if b_mols is not None and len(b_mols):
                        extra_mols.extend(int(x) for x in b_mols)
            if extra_mols:
                rem_keys.update(removed_keys_for_bags(pl.DataFrame({"mol_id": sorted(set(extra_mols))}), arm="all"))
            batches.append((df_b, ReferenceMask(removed_rows=rem, removed_keys=rem_keys or None)))
        return batches, bags_df

    raise ValueError(f"unknown subset: {subset!r}")
