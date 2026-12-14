from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, bench_f0, panel, perturb, roster
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    PredictionResult,
    ReferenceMask,
    predict_dataframe,
)
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig

VALID_BENCHES: tuple[str, ...] = ("panel", "c2", "ext")
VALID_ARMS: tuple[str, ...] = ("class", "all")

_STATIC_REPORT_KEYS: tuple[str, ...] = (
    "schema",
    "stage1_kind",
    "has_isophys",
    "n_bag_models",
    "n_iso_models",
    "has_c3_writer",
    "ppm",
    "ppm_fallback",
    "has_c1_gate",
    "has_c1_extlib",
    "has_c1_massbank2026",
    "c1_n_extra",
    "has_analog",
    "has_analog_extlib",
    "has_c3",
    "c3_mode",
    "c3_interleave",
    "staged_gpu_models",
    "effective_iso_pair_budget",
    "amp_dtype",
    "force_fp16",
    "device",
)


def _validate_tag(tag: str) -> str:
    clean = str(tag).strip()
    if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or ".." in Path(clean).parts:
        raise ValueError(f"invalid --tag: {tag!r}")
    return clean


def parse_csv_subset(raw: str, valid: tuple[str, ...], label: str) -> tuple[str, ...]:
    items = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not items:
        raise ValueError(f"{label} must be non-empty; valid={list(valid)}")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in valid:
            raise ValueError(f"unknown {label} item {item!r}; valid={list(valid)}")
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def resolve_default_benches(raw: str | None, fold: int) -> tuple[str, ...]:
    if raw is None:
        return VALID_BENCHES if int(fold) == 0 else ("panel",)
    return parse_csv_subset(raw, VALID_BENCHES, "--benches")


def resolve_bundle_paths(bundle: Path, config_path: Path | None = None) -> tuple[Path, Path]:
    b = Path(bundle)
    if config_path is not None:
        cfg_p = Path(config_path)
        bundle_root = b.parent if (b.name == "artifacts" and not (b / "artifacts").is_dir()) else b
        return bundle_root, cfg_p
    direct_art = b / "artifacts" / PIPELINE_CONFIG_NAME
    if direct_art.is_file():
        return b, direct_art
    in_place = b / PIPELINE_CONFIG_NAME
    if b.name == "artifacts" and in_place.is_file():
        return b.parent, in_place
    return b, direct_art


def resolve_static_root(static_root: Path) -> Path:
    p = Path(static_root)
    if p.is_absolute() or p.exists():
        return p
    alt = ROOT / p
    return alt if alt.exists() else p


def apply_config_overrides(
    cfg: PipelineConfig,
    override_json: str | None,
) -> tuple[PipelineConfig, dict | None]:
    if override_json is None or not str(override_json).strip():
        return cfg, None
    raw = json.loads(override_json)
    if not isinstance(raw, dict):
        raise ValueError(f"--override-json must decode to a JSON object, got {type(raw).__name__}")
    if not raw:
        return cfg, {}
    merged = cfg.to_dict()
    merged.update(raw)
    return PipelineConfig.from_dict(merged), raw


def predictions_to_issued(
    ranked_keys: dict[str, list[str]],
    ranked_smiles: dict[str, list[str]],
) -> pl.DataFrame:
    mids: list[str] = []
    ranks: list[int] = []
    keys: list[str] = []
    smiles_out: list[str] = []
    for mid in sorted(ranked_keys.keys()):
        ks = ranked_keys[mid][:MAX_RANK]
        smis = ranked_smiles.get(mid, ())
        for r, k in enumerate(ks):
            mids.append(str(mid))
            ranks.append(r)
            keys.append(str(k))
            smi = smis[r] if r < len(smis) and smis[r] is not None else ""
            smiles_out.append(str(smi))
    return pl.DataFrame(
        {"molecule_id": mids, "rank": ranks, "key": keys, "smiles": smiles_out},
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )


def _load_panel_bags_table(panel_dir: Path | None) -> pl.DataFrame:
    if panel_dir is None:
        return panel.bags(roster.load())
    p_dir = Path(panel_dir)
    staged = pl.read_parquet(p_dir / "staged_bags.parquet")
    if "class" not in staged.columns:
        labels = pl.read_parquet(p_dir / "removal.parquet", columns=["bag", "class"])
        staged = staged.join(labels, on="bag", validate="1:1")
    return staged


def load_panel_batches(
    fold: int = 0,
    *,
    arm: str = "class",
    limit: int | None = None,
    panel_dir: Path | None = None,
    queries_dir: Path | None = None,
    struct_path: Path | None = None,
    all_bags: pl.DataFrame | None = None,
) -> tuple[list[tuple[int, pl.DataFrame, ReferenceMask | None]], pl.DataFrame]:
    if arm not in panel.ARMS:
        raise ValueError(f"unknown arm: {arm!r}; valid={sorted(panel.ARMS)}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be >= 1, got {limit}")

    p_dir = panel.PANEL if panel_dir is None else Path(panel_dir)
    q_dir = panel.QUERIES if queries_dir is None else Path(queries_dir)
    full_bags = _load_panel_bags_table(panel_dir) if all_bags is None else all_bags
    bags_df = full_bags.filter(pl.col("fold") == fold).sort("batch", "bag")
    if bags_df.is_empty():
        raise ValueError(f"no panel_s2 bags found for fold={fold}")
    if limit is not None and limit < bags_df.height:
        bags_df = bags_df.head(limit)

    row_col = panel.ARMS[arm]
    mol_col = panel.MOLECULE_ARMS.get(arm)
    rbb_name = "removal_mirror_by_batch.parquet" if arm.startswith("keep_") else "removal_by_batch.parquet"
    rbb = pl.read_parquet(p_dir / rbb_name) if row_col is not None else None
    rem_full_p = p_dir / "removal.parquet"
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
            .join(full_bags.select("bag", "batch"), on="bag", how="inner")
            .group_by("batch")
            .agg(pl.col("_cm").list.explode(keep_nulls=False, empty_as_null=False).unique())
        )
        for b_k, cms in rc_df.iter_rows():
            if cms:
                rem_copy_by_batch[int(b_k)] = [int(x) for x in cms]

    batches: list[tuple[int, pl.DataFrame, ReferenceMask | None]] = []
    for b_id in sorted(bags_df["batch"].unique().to_list()):
        b_int = int(b_id)
        sub_bags = bags_df.filter(pl.col("batch") == b_int)
        sub_mids = set(sub_bags["molecule_id"].cast(pl.String).to_list())
        test_p = q_dir / f"batch{b_int:02d}/test.parquet"
        df_b = pl.read_parquet(test_p).filter(pl.col("molecule_id").cast(pl.String).is_in(list(sub_mids)))
        if row_col is None:
            rem = np.zeros(0, np.int64)
            row_b = None
        else:
            assert rbb is not None
            row_b = rbb.filter(pl.col("batch") == b_int)
            if row_b.height != 1:
                raise KeyError(f"batch {b_int} has no {arm} removal list")
            rem = np.asarray(row_b[row_col][0], np.int64)
        rem_keys = perturb.removed_keys_for_bags(sub_bags, arm=arm, struct_path=struct_path)
        extra_mols: list[int] = list(rem_copy_by_batch.get(b_int, ()))
        if row_b is not None and mol_col is not None and mol_col in row_b.columns:
            b_mols = row_b[mol_col][0]
            if b_mols is not None and len(b_mols):
                extra_mols.extend(int(x) for x in b_mols)
        if extra_mols:
            rem_keys.update(
                perturb.removed_keys_for_bags(
                    pl.DataFrame({"mol_id": sorted(set(extra_mols))}),
                    arm="all",
                    struct_path=struct_path,
                )
            )
        batches.append((b_int, df_b, ReferenceMask(removed_rows=rem, removed_keys=rem_keys or None)))
    return batches, bags_df


def load_f0_bench(
    subset: str,
    *,
    limit: int | None = None,
    bench_dir: Path | None = None,
    struct_path: Path | None = None,
) -> tuple[list[tuple[pl.DataFrame, ReferenceMask | None]], pl.DataFrame]:
    if subset not in ("c2_np_bench_f0", "ext_bench_f0"):
        raise ValueError(f"unsupported f0 bench subset: {subset!r}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if bench_dir is None and struct_path is None:
        return perturb.load_subset(subset, arm="all", max_bags=limit)
    default_dir = bench_f0.C2_BENCH_DIR if subset == "c2_np_bench_f0" else bench_f0.EXT_BENCH_DIR
    d = default_dir if bench_dir is None else Path(bench_dir)
    full_bags = pl.read_parquet(d / "bags.parquet")
    df = pl.read_parquet(d / "test.parquet")
    rem = np.load(d / "remove_rows_all.npy")
    rem_keys = perturb.removed_keys_for_bags(full_bags, arm="all", struct_path=struct_path)
    bags_df = full_bags
    if limit is not None and limit < bags_df.height:
        if subset == "c2_np_bench_f0":
            rng = np.random.default_rng(perturb.SEED)
            sel = np.sort(rng.choice(bags_df.height, size=limit, replace=False))
            bags_df = bags_df[sel.tolist()]
        else:
            bags_df = bags_df.head(limit)
        want = set(bags_df["molecule_id"].cast(pl.String).to_list())
        df = df.filter(pl.col("molecule_id").cast(pl.String).is_in(list(want)))
    return [(df, ReferenceMask(removed_rows=rem, removed_keys=rem_keys or None))], bags_df


def predict_batches(
    batches: list[tuple[int, pl.DataFrame, ReferenceMask | None]] | list[tuple[pl.DataFrame, ReferenceMask | None]],
    assets: InferenceAssets,
    cfg: PipelineConfig,
    *,
    strict: bool = True,
    predict_fn: Callable[..., PredictionResult] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict]:
    fn = predict_dataframe if predict_fn is None else predict_fn
    merged_keys: dict[str, list[str]] = {}
    merged_smiles: dict[str, list[str]] = {}
    total_elapsed = 0.0
    total_queries = 0
    total_fallbacks = 0
    total_degraded = 0
    total_iso_partial = 0
    iso_skipped = False
    resolved_shift = False
    peak_alloc_mb = 0.0
    peak_reserved_mb = 0.0
    errors: list[str] = []
    static_report: dict = {}
    c3_online_sum: dict[str, int | float] = {}
    n_batches = 0

    for item in batches:
        if len(item) == 3:
            _b_id, df_b, mask_b = item
        else:
            df_b, mask_b = item
        if df_b.is_empty():
            continue
        n_batches += 1
        t0 = time.perf_counter()
        res = fn(df_b, assets, cfg, mask=mask_b, strict=strict)
        wall_s = time.perf_counter() - t0
        overlap = set(merged_keys.keys()) & set(res.ranked_keys.keys())
        if overlap:
            raise ValueError(f"duplicate molecule_id across batches: {sorted(overlap)[:5]}")
        merged_keys.update(res.ranked_keys)
        merged_smiles.update(res.ranked_smiles)

        rep = res.report if isinstance(res.report, dict) else {}
        rep_elapsed = rep.get("elapsed_s")
        if isinstance(rep_elapsed, (int, float)) and not isinstance(rep_elapsed, bool) and math.isfinite(float(rep_elapsed)):
            total_elapsed += float(rep_elapsed)
        else:
            total_elapsed += wall_s
        total_queries += int(rep.get("n_queries", len(res.ranked_keys)))
        total_fallbacks += int(rep.get("n_fallbacks", 0))
        total_degraded += int(rep.get("deadline_degraded_queries", 0))
        total_iso_partial += int(rep.get("iso_partial_deadline_queries", 0))
        iso_skipped = iso_skipped or bool(rep.get("iso_skipped_deadline", False))
        resolved_shift = resolved_shift or bool(rep.get("resolved_electron_shift", False))
        alloc = float(rep.get("cuda_peak_alloc_mb", rep.get("peak_cuda_allocated_mb", 0.0)))
        resv = float(rep.get("cuda_peak_reserved_mb", rep.get("peak_cuda_reserved_mb", 0.0)))
        peak_alloc_mb = max(peak_alloc_mb, alloc)
        peak_reserved_mb = max(peak_reserved_mb, resv)
        errors.extend(str(e) for e in rep.get("errors", []))
        for k in _STATIC_REPORT_KEYS:
            if k in rep:
                static_report[k] = rep[k]
        if "rss_mb" in rep:
            static_report["rss_mb"] = rep["rss_mb"]
        c3_st = rep.get("c3_online_stats")
        if isinstance(c3_st, dict):
            for ck, cv in c3_st.items():
                if isinstance(cv, (int, float)) and not isinstance(cv, bool) and math.isfinite(float(cv)):
                    c3_online_sum[ck] = c3_online_sum.get(ck, 0) + cv

    wall = perturb.project_wall_time(total_elapsed, total_queries)
    agg_report = {
        **static_report,
        "n_batches": n_batches,
        "n_queries": total_queries,
        "n_fallbacks": total_fallbacks,
        "fallback_rate": round(total_fallbacks / max(total_queries, 1), 6),
        "deadline_degraded_queries": total_degraded,
        "iso_skipped_deadline": iso_skipped,
        "iso_partial_deadline_queries": total_iso_partial,
        "resolved_electron_shift": resolved_shift,
        "elapsed_s": round(total_elapsed, 3),
        "ms_per_query": wall["ms_per_query"],
        "projected_5k_minutes": wall["projected_5k_minutes"],
        "cuda_peak_alloc_mb": round(peak_alloc_mb, 1),
        "cuda_peak_reserved_mb": round(peak_reserved_mb, 1),
        "errors": errors[:20],
    }
    if c3_online_sum:
        agg_report["c3_online_stats"] = c3_online_sum
    return merged_keys, merged_smiles, agg_report


def resolve_output_paths(
    *,
    tag: str,
    benches: tuple[str, ...],
    arms: tuple[str, ...],
    limit: int | None = None,
    out_dir: Path | None = None,
    runs_dir: Path | None = None,
    c2_bench_dir: Path | None = None,
    ext_bench_dir: Path | None = None,
) -> dict[str, Path]:
    clean_tag = _validate_tag(tag)
    base_runs = panel.RUNS if runs_dir is None else Path(runs_dir)
    c2_dir = bench_f0.C2_BENCH_DIR if c2_bench_dir is None else Path(c2_bench_dir)
    ext_dir = bench_f0.EXT_BENCH_DIR if ext_bench_dir is None else Path(ext_bench_dir)

    smoke_dir = base_runs / "_smoke" / clean_tag
    if out_dir is not None:
        panel_out = Path(out_dir)
    elif limit is not None:
        panel_out = smoke_dir
    else:
        panel_out = base_runs / clean_tag

    paths: dict[str, Path] = {
        "panel_dir": panel_out,
        "summary": panel_out / "summary.json",
    }
    if "panel" in benches:
        for arm in arms:
            paths[f"panel__{arm}"] = panel_out / f"full__{arm}.parquet"
    if "c2" in benches:
        if out_dir is not None:
            paths["c2_np_bench_f0"] = panel_out / "c2_np_bench_f0.parquet"
        elif limit is not None:
            paths["c2_np_bench_f0"] = smoke_dir / "c2_np_bench_f0.parquet"
        else:
            paths["c2_np_bench_f0"] = c2_dir / "issued" / f"{clean_tag}.parquet"
    if "ext" in benches:
        if out_dir is not None:
            paths["ext_bench_f0"] = panel_out / "ext_bench_f0.parquet"
        elif limit is not None:
            paths["ext_bench_f0"] = smoke_dir / "ext_bench_f0.parquet"
        else:
            paths["ext_bench_f0"] = ext_dir / "issued" / f"{clean_tag}.parquet"
    return paths


def _write_issued_run(
    run_name: str,
    out_path: Path,
    bags_df: pl.DataFrame,
    ranked_keys: dict[str, list[str]],
    ranked_smiles: dict[str, list[str]],
    rep: dict,
) -> dict:
    issued = predictions_to_issued(ranked_keys, ranked_smiles)
    n_km = bench_f0.count_key_smiles_mismatches(issued)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    issued.write_parquet(out_path)
    entry = {
        "output_path": str(out_path),
        "n_bags": int(bags_df.height),
        "n_predicted": int(len(ranked_keys)),
        "n_rows": int(issued.height),
        "n_batches": int(rep["n_batches"]),
        "n_queries": int(rep["n_queries"]),
        "elapsed_s": float(rep["elapsed_s"]),
        "ms_per_query": rep["ms_per_query"],
        "projected_5k_minutes": rep["projected_5k_minutes"],
        "n_fallbacks": int(rep["n_fallbacks"]),
        "fallback_rate": float(rep["fallback_rate"]),
        "key_smiles_mismatches": int(n_km),
        "cuda_peak_alloc_mb": float(rep["cuda_peak_alloc_mb"]),
        "cuda_peak_reserved_mb": float(rep["cuda_peak_reserved_mb"]),
        "resolved_electron_shift": bool(rep["resolved_electron_shift"]),
        "report": rep,
    }
    ms_s = f"{entry['ms_per_query']:.1f}" if entry["ms_per_query"] is not None else "n/a"
    km_s = f" km={n_km}" if n_km > 0 else ""
    print(
        f"[eval_unified_bundle] {run_name}: bags={entry['n_predicted']}/{entry['n_bags']} "
        f"rows={entry['n_rows']} elapsed={entry['elapsed_s']:.2f}s ({ms_s} ms/q) "
        f"fb={entry['n_fallbacks']}{km_s} vram={entry['cuda_peak_alloc_mb']:.0f}/{entry['cuda_peak_reserved_mb']:.0f}MB "
        f"-> {out_path}",
        flush=True,
    )
    return entry


def evaluate_bundle(
    *,
    bundle: Path,
    static_root: Path = Path("data"),
    tag: str,
    fold: int = 0,
    benches: tuple[str, ...] | None = None,
    arms: tuple[str, ...] = VALID_ARMS,
    device: str = "auto",
    strict: bool = True,
    override_json: str | None = None,
    limit: int | None = None,
    out_dir: Path | None = None,
    config_path: Path | None = None,
    cfg: PipelineConfig | None = None,
    assets: InferenceAssets | None = None,
    panel_dir: Path | None = None,
    queries_dir: Path | None = None,
    struct_path: Path | None = None,
    runs_dir: Path | None = None,
    c2_bench_dir: Path | None = None,
    ext_bench_dir: Path | None = None,
    all_bags: pl.DataFrame | None = None,
    predict_fn: Callable[..., PredictionResult] | None = None,
) -> dict:
    t_total = time.perf_counter()
    clean_tag = _validate_tag(tag)
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be >= 1, got {limit}")
    eff_benches = (VALID_BENCHES if int(fold) == 0 else ("panel",)) if benches is None else tuple(benches)
    for b in eff_benches:
        if b not in VALID_BENCHES:
            raise ValueError(f"unknown bench {b!r}; valid={list(VALID_BENCHES)}")
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown arm {a!r}; valid={list(VALID_ARMS)}")
    if int(fold) != 0 and ("c2" in eff_benches or "ext" in eff_benches):
        bad = [b for b in eff_benches if b in ("c2", "ext")]
        raise ValueError(f"benches {bad} are Fold-0 only and cannot be evaluated with fold={fold}")

    bundle_root, cfg_p = resolve_bundle_paths(bundle, config_path=config_path)
    eff_static = resolve_static_root(static_root)
    base_cfg = PipelineConfig.load(cfg_p) if cfg is None else cfg
    eff_cfg, parsed_override = apply_config_overrides(base_cfg, override_json)
    eff_assets = (
        InferenceAssets.load(bundle_root, eff_static, eff_cfg, device_name=device, strict=strict)
        if assets is None
        else assets
    )

    out_paths = resolve_output_paths(
        tag=clean_tag,
        benches=eff_benches,
        arms=arms,
        limit=limit,
        out_dir=out_dir,
        runs_dir=runs_dir,
        c2_bench_dir=c2_bench_dir,
        ext_bench_dir=ext_bench_dir,
    )

    eff_struct = struct_path
    if eff_struct is None and not (ROOT / "data/corpus/structures.parquet").is_file():
        cand_struct = eff_static / "corpus/structures.parquet"
        if cand_struct.is_file():
            eff_struct = cand_struct

    runs_out: dict[str, dict] = {}
    if "panel" in eff_benches:
        shared_bags = _load_panel_bags_table(panel_dir) if all_bags is None else all_bags
        for arm in arms:
            batches, bags_df = load_panel_batches(
                fold=fold,
                arm=arm,
                limit=limit,
                panel_dir=panel_dir,
                queries_dir=queries_dir,
                struct_path=eff_struct,
                all_bags=shared_bags,
            )
            rk, rs, rep = predict_batches(batches, eff_assets, eff_cfg, strict=strict, predict_fn=predict_fn)
            run_key = f"panel__{arm}"
            runs_out[run_key] = _write_issued_run(run_key, out_paths[run_key], bags_df, rk, rs, rep)

    if "c2" in eff_benches:
        batches_c2, bags_c2 = load_f0_bench(
            "c2_np_bench_f0",
            limit=limit,
            bench_dir=c2_bench_dir,
            struct_path=eff_struct,
        )
        rk, rs, rep = predict_batches(batches_c2, eff_assets, eff_cfg, strict=strict, predict_fn=predict_fn)
        runs_out["c2_np_bench_f0"] = _write_issued_run(
            "c2_np_bench_f0",
            out_paths["c2_np_bench_f0"],
            bags_c2,
            rk,
            rs,
            rep,
        )

    if "ext" in eff_benches:
        batches_ext, bags_ext = load_f0_bench(
            "ext_bench_f0",
            limit=limit,
            bench_dir=ext_bench_dir,
            struct_path=eff_struct,
        )
        rk, rs, rep = predict_batches(batches_ext, eff_assets, eff_cfg, strict=strict, predict_fn=predict_fn)
        runs_out["ext_bench_f0"] = _write_issued_run(
            "ext_bench_f0",
            out_paths["ext_bench_f0"],
            bags_ext,
            rk,
            rs,
            rep,
        )

    total_queries = sum(int(r["n_queries"]) for r in runs_out.values())
    total_fallbacks = sum(int(r["n_fallbacks"]) for r in runs_out.values())
    total_pred_elapsed = sum(float(r["elapsed_s"]) for r in runs_out.values())
    peak_alloc = max((float(r["cuda_peak_alloc_mb"]) for r in runs_out.values()), default=0.0)
    peak_resv = max((float(r["cuda_peak_reserved_mb"]) for r in runs_out.values()), default=0.0)
    wall_all = perturb.project_wall_time(total_pred_elapsed, total_queries)
    top_report: dict = {}
    for r in runs_out.values():
        rep_i = r.get("report")
        if isinstance(rep_i, dict):
            for k in _STATIC_REPORT_KEYS:
                if k in rep_i:
                    top_report[k] = rep_i[k]
    top_report.update(
        {
            "n_queries": total_queries,
            "n_fallbacks": total_fallbacks,
            "fallback_rate": round(total_fallbacks / max(total_queries, 1), 6),
            "elapsed_s": round(total_pred_elapsed, 3),
            "ms_per_query": wall_all["ms_per_query"],
            "cuda_peak_alloc_mb": round(peak_alloc, 1),
            "cuda_peak_reserved_mb": round(peak_resv, 1),
            "resolved_electron_shift": any(bool(r["resolved_electron_shift"]) for r in runs_out.values()),
        }
    )

    summary = perturb.json_sanitize(
        {
            "tag": clean_tag,
            "bundle": str(bundle_root),
            "config_path": str(cfg_p),
            "static_root": str(eff_static),
            "fold": int(fold),
            "benches": list(eff_benches),
            "arms": list(arms),
            "smoke": limit is not None,
            "limit": int(limit) if limit is not None else None,
            "strict": bool(strict),
            "device": str(device),
            "override_json": parsed_override,
            "config": eff_cfg.to_dict(),
            "elapsed_s": round(time.perf_counter() - t_total, 3),
            "predict_elapsed_s": round(total_pred_elapsed, 3),
            "n_queries": total_queries,
            "n_fallbacks": total_fallbacks,
            "ms_per_query": wall_all["ms_per_query"],
            "projected_5k_minutes": wall_all["projected_5k_minutes"],
            "cuda_peak_alloc_mb": round(peak_alloc, 1),
            "cuda_peak_reserved_mb": round(peak_resv, 1),
            "report": top_report,
            "runs": runs_out,
        }
    )

    summary_path = out_paths["summary"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, default=Path("data"))
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--benches", type=str, default=None)
    ap.add_argument("--arms", type=str, default="class,all")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--override-json", type=str, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    benches = resolve_default_benches(args.benches, args.fold)
    arms = parse_csv_subset(args.arms, VALID_ARMS, "--arms")
    evaluate_bundle(
        bundle=args.bundle,
        static_root=args.static_root,
        tag=args.tag,
        fold=args.fold,
        benches=benches,
        arms=arms,
        device=args.device,
        strict=args.strict,
        override_json=args.override_json,
        limit=args.limit,
        out_dir=args.out_dir,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
