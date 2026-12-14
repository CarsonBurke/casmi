from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, bench_f0, fame, lb_calibrate, panel, perturb, roster
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    PredictionResult,
    ReferenceMask,
    predict_dataframe,
)
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig

VALID_BENCHES: tuple[str, ...] = ("panel", "c2", "ext")
VALID_ARMS: tuple[str, ...] = ("class", "all")
_ORIG_REMOVED_KEYS_FOR_BAGS = perturb.removed_keys_for_bags
_STRUCT_KEY_MAPS_CACHE: dict[
    tuple[str, int, int, int],
    tuple[dict[int, tuple[str, ...]], dict[str, list[int]], pl.DataType],
] = {}


def _load_struct_key_maps(
    struct_path: Path | None = None,
) -> tuple[dict[int, tuple[str, ...]], dict[str, list[int]], pl.DataType] | None:
    sp = (ROOT / "data/corpus/structures.parquet") if struct_path is None else Path(struct_path)
    if not sp.is_file():
        return None
    st = sp.stat()
    ckey = (str(sp.resolve()), st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _STRUCT_KEY_MAPS_CACHE.get(ckey)
    if cached is not None:
        return cached
    struct = pl.read_parquet(sp, columns=["mol_id", "key", "train_ik14s"])
    mid_dtype = struct.schema["mol_id"]
    mid_to_keys: dict[int, tuple[str, ...]] = {}
    key_to_mids: dict[str, list[int]] = {}
    for mid, k, iks in zip(
        struct["mol_id"].to_list(),
        struct["key"].to_list(),
        struct["train_ik14s"].to_list(),
        strict=True,
    ):
        if mid is None:
            continue
        mi = int(mid)
        seen: dict[str, None] = {}
        if k:
            seen[str(k)] = None
        if iks:
            for x in iks:
                if x:
                    seen[str(x)] = None
        if not seen:
            continue
        kt = tuple(seen.keys())
        prev = mid_to_keys.get(mi)
        if prev is not None:
            merged = dict.fromkeys(prev)
            merged.update(seen)
            kt = tuple(merged.keys())
        mid_to_keys[mi] = kt
        for ks in seen:
            key_to_mids.setdefault(ks, []).append(mi)
    val = (mid_to_keys, key_to_mids, mid_dtype)
    if len(_STRUCT_KEY_MAPS_CACHE) >= 8:
        _STRUCT_KEY_MAPS_CACHE.clear()
    _STRUCT_KEY_MAPS_CACHE[ckey] = val
    return val


def _removed_keys_from_maps(
    bags_df: pl.DataFrame,
    arm: str,
    maps: tuple[dict[int, tuple[str, ...]], dict[str, list[int]], pl.DataType] | None,
) -> set[str]:
    if bags_df.is_empty() or arm == "served":
        return set()
    sub = bags_df.filter(pl.col("class").ne_missing(1)) if arm == "class" and "class" in bags_df.columns else bags_df
    if sub.is_empty():
        return set()
    keys: set[str] = set()
    if "key" in sub.columns:
        keys.update(str(k) for k in sub["key"].drop_nulls().to_list() if k)
    if maps is None:
        return keys
    mid_to_keys, key_to_mids, mid_dtype = maps
    seed_mids: set[int] = set()
    if "mol_id" in sub.columns:
        mids = sub["mol_id"].cast(mid_dtype, strict=False).drop_nulls().unique().to_list()
        seed_mids.update(int(m) for m in mids)
    for k in keys:
        ms = key_to_mids.get(k)
        if ms:
            seed_mids.update(ms)
    if seed_mids:
        own_k: set[str] = set()
        for m in seed_mids:
            ks = mid_to_keys.get(m)
            if ks:
                own_k.update(ks)
        partner_mids: set[int] = set()
        for k in own_k:
            ms = key_to_mids.get(k)
            if ms:
                partner_mids.update(ms)
        for m in partner_mids:
            ks = mid_to_keys.get(m)
            if ks:
                keys.update(ks)
    return keys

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
_C3_OOF_ROW_SCHEMA: dict[str, pl.DataType] = {
    "molecule_id": pl.String,
    "cat_keys": pl.List(pl.String),
    "cat_scores": pl.List(pl.Float64),
    "cat_iso": pl.List(pl.Float64),
    "cat_iso_ll_gen": pl.List(pl.Float64),
    "cat_iso_bilat": pl.List(pl.Float64),
    "cat_iso_slate": pl.List(pl.Float64),
    "cat_iso_explained": pl.List(pl.Float64),
    "cat_s1": pl.List(pl.Float64),
    "cat_cross": pl.List(pl.Float64),
    "cat_prior": pl.List(pl.Float64),
    "cat_an": pl.List(pl.Float64),
    "cat_an_tan": pl.List(pl.Float64),
    "cat_top1_ll_gen": pl.Float64,
    "cat_top1_prior": pl.Float64,
    "cat_anchor_iso_joint": pl.Float64,
    "cat_anchor_ll_gen": pl.Float64,
    "c1_prob": pl.Float64,
    "c1_hits_json": pl.String,
    "s2_absent_logit": pl.Float64,
    "has_iso": pl.Boolean,
    "gen_cands": pl.String,
}
_C3_OOF_OPT_LIST_COLS: tuple[str, ...] = (
    "cat_iso_ll_gen",
    "cat_iso_bilat",
    "cat_iso_slate",
    "cat_iso_explained",
    "cat_an_tan",
)
_C3_OOF_COLS: tuple[str, ...] = (
    "molecule_id",
    "truth_key",
    "cluster",
    "stratum",
    "cat_keys",
    "cat_scores",
    "cat_iso",
    "cat_iso_ll_gen",
    "cat_iso_bilat",
    "cat_iso_slate",
    "cat_iso_explained",
    "cat_s1",
    "cat_cross",
    "cat_prior",
    "cat_an",
    "cat_an_tan",
    "cat_top1_ll_gen",
    "cat_top1_prior",
    "cat_anchor_iso_joint",
    "cat_anchor_ll_gen",
    "c1_prob",
    "c1_hits_json",
    "s2_absent_logit",
    "has_iso",
    "gen_cands",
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

    use_fast_maps = perturb.removed_keys_for_bags is _ORIG_REMOVED_KEYS_FOR_BAGS
    struct_maps = _load_struct_key_maps(struct_path) if use_fast_maps else None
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
        if use_fast_maps:
            rem_keys = _removed_keys_from_maps(sub_bags, arm, struct_maps)
        else:
            rem_keys = perturb.removed_keys_for_bags(sub_bags, arm=arm, struct_path=struct_path)
        extra_mols: list[int] = list(rem_copy_by_batch.get(b_int, ()))
        if row_b is not None and mol_col is not None and mol_col in row_b.columns:
            b_mols = row_b[mol_col][0]
            if b_mols is not None and len(b_mols):
                extra_mols.extend(int(x) for x in b_mols)
        if extra_mols:
            if use_fast_maps:
                if struct_maps is not None:
                    m2k, k2m, _ = struct_maps
                    own_k: set[str] = set()
                    for em in set(extra_mols):
                        ks = m2k.get(int(em))
                        if ks:
                            own_k.update(ks)
                    for k_o in own_k:
                        for pm in k2m.get(k_o, ()):
                            ks_p = m2k.get(pm)
                            if ks_p:
                                rem_keys.update(ks_p)
            else:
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
    if perturb.removed_keys_for_bags is _ORIG_REMOVED_KEYS_FOR_BAGS:
        rem_keys = _removed_keys_from_maps(full_bags, "all", _load_struct_key_maps(struct_path))
    else:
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


@contextlib.contextmanager
def _c1_prefetch_context(
    batch_groups: list[list[tuple[int, pl.DataFrame, ReferenceMask | None]] | list[tuple[pl.DataFrame, ReferenceMask | None]]],
    assets: object,
    cfg: PipelineConfig,
):
    c1_lib = getattr(assets, "c1_lib", None)
    if c1_lib is None or not hasattr(c1_lib, "peak_cache") or getattr(c1_lib, "has_peak_cache", False):
        yield
        return
    shift_pol = cfg.hidden_electron_shift
    need_c1 = bool(cfg.use_c1_gate or (isinstance(shift_pol, str) and shift_pol.strip().lower() == "auto"))
    if not need_c1:
        yield
        return
    include_shift = bool(
        shift_pol is True
        or (isinstance(shift_pol, str) and shift_pol.strip().lower() in ("auto", "true", "on"))
    )
    positive_only = not bool(cfg.use_c1_gate)
    cand_fn = getattr(c1_lib, "candidate_rows_for_df", None)
    if not callable(cand_fn):
        with c1_lib.peak_cache():
            yield
        return
    t0 = time.perf_counter()
    union_need: set[int] = set()
    seen_df_mask: set[tuple[int, int]] = set()
    for batches in batch_groups:
        for item in batches:
            if len(item) == 3:
                _b_id, df_b, mask_b = item
            else:
                df_b, mask_b = item
            if df_b.is_empty():
                continue
            sig = (id(df_b), id(mask_b))
            if sig in seen_df_mask:
                continue
            seen_df_mask.add(sig)
            union_need.update(
                cand_fn(
                    df_b,
                    removed_rows=mask_b.removed_rows if mask_b is not None else None,
                    removed_keys=mask_b.removed_keys if mask_b is not None else None,
                    include_electron_shift=include_shift,
                    positive_only=positive_only,
                )
            )
    with c1_lib.peak_cache(prefetch_rows=union_need):
        if union_need:
            print(
                f"[eval_unified_bundle] c1 peak prefetch: rows={len(union_need)} wall={time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        yield


def predict_batches(
    batches: list[tuple[int, pl.DataFrame, ReferenceMask | None]] | list[tuple[pl.DataFrame, ReferenceMask | None]],
    assets: InferenceAssets,
    cfg: PipelineConfig,
    *,
    strict: bool = True,
    predict_fn: Callable[..., PredictionResult] | None = None,
    c3_oof_out: list[dict[str, object]] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict]:
    fn = predict_dataframe if predict_fn is None else predict_fn
    merged_keys: dict[str, list[str]] = {}
    merged_smiles: dict[str, list[str]] = {}
    total_elapsed = 0.0
    total_queries = 0
    total_fallbacks = 0
    total_degraded = 0
    total_iso_partial = 0
    total_masked_spec_ext = 0
    iso_skipped = False
    resolved_shift = False
    peak_alloc_mb = 0.0
    peak_reserved_mb = 0.0
    errors: list[str] = []
    static_report: dict = {}
    c3_online_sum: dict[str, int | float] = {}
    n_batches = 0

    with _c1_prefetch_context([batches], assets, cfg):
        for item in batches:
            if len(item) == 3:
                _b_id, df_b, mask_b = item
            else:
                df_b, mask_b = item
            if df_b.is_empty():
                continue
            n_batches += 1
            t0 = time.perf_counter()
            if c3_oof_out is not None:
                res = fn(df_b, assets, cfg, mask=mask_b, strict=strict, return_c3_oof=True)
                if res.c3_oof_rows is not None:
                    c3_oof_out.extend(res.c3_oof_rows)
            else:
                res = fn(df_b, assets, cfg, mask=mask_b, strict=strict)
            wall_s = time.perf_counter() - t0
            print(
                f"[eval_unified_bundle] batch {n_batches}/{len(batches)}: q={len(res.ranked_keys)} wall={wall_s:.1f}s",
                flush=True,
            )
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
            total_masked_spec_ext += int(rep.get("masked_spectral_ext_rows", 0))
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
        "masked_spectral_ext_rows": total_masked_spec_ext,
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
    dump_c3_oof: bool = False,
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
            if dump_c3_oof:
                paths[f"c3_oof__panel__{arm}"] = panel_out / f"c3_oof_panel_{arm}.parquet"
    if "c2" in benches:
        if out_dir is not None:
            paths["c2_np_bench_f0"] = panel_out / "c2_np_bench_f0.parquet"
        elif limit is not None:
            paths["c2_np_bench_f0"] = smoke_dir / "c2_np_bench_f0.parquet"
        else:
            paths["c2_np_bench_f0"] = c2_dir / "issued" / f"{clean_tag}.parquet"
        if dump_c3_oof:
            paths["c3_oof__c2_np_bench_f0"] = panel_out / "c3_oof_c2_all.parquet"
    if "ext" in benches:
        if out_dir is not None:
            paths["ext_bench_f0"] = panel_out / "ext_bench_f0.parquet"
        elif limit is not None:
            paths["ext_bench_f0"] = smoke_dir / "ext_bench_f0.parquet"
        else:
            paths["ext_bench_f0"] = ext_dir / "issued" / f"{clean_tag}.parquet"
        if dump_c3_oof:
            paths["c3_oof__ext_bench_f0"] = panel_out / "c3_oof_ext_all.parquet"
    return paths


def _resolve_bag_oof_meta(
    bags_df: pl.DataFrame,
    *,
    bench: str,
    arm: str,
    assets: object | None = None,
    panel_dir: Path | None = None,
    use_fine: bool = True,
) -> tuple[pl.DataFrame, bool]:
    meta_schema = {
        "molecule_id": pl.String,
        "truth_key": pl.String,
        "cluster": pl.String,
        "stratum": pl.String,
    }
    if bags_df.is_empty():
        return pl.DataFrame(schema=meta_schema), bool(use_fine)

    mids = bags_df["molecule_id"].cast(pl.String).to_list()
    tkeys = (
        bags_df["key"].cast(pl.String).fill_null("").to_list()
        if "key" in bags_df.columns
        else [""] * len(mids)
    )
    if "cluster" in bags_df.columns:
        raw_cl = bags_df["cluster"].cast(pl.String).fill_null("").to_list()
        clusters = [c if c else m for c, m in zip(raw_cl, mids, strict=True)]
    else:
        clusters = list(mids)

    strata: list[str] = []
    used_fine = False
    if bench == "panel":
        cat = getattr(assets, "cat", None)
        manifest = getattr(cat, "manifest", None) if cat is not None else None
        prior_names = manifest.get("prior", ()) if isinstance(manifest, dict) else ()
        can_cat = (
            cat is not None
            and hasattr(cat, "prior")
            and hasattr(cat, "n")
            and "in_pubchem" in prior_names
            and "in_coconut" in prior_names
            and "in_lotus" in prior_names
            and "log1p_pc_literature" in prior_names
        )
        can_cols = {"bag", "cell", "domain", "class"}.issubset(bags_df.columns)
        has_truth_abs = {"truth_row", "absent"}.issubset(bags_df.columns)
        if use_fine and can_cat and can_cols and (has_truth_abs or panel_dir is None):
            b_in = bags_df if "ppm" in bags_df.columns else bags_df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("ppm"))
            table_arg = b_in if has_truth_abs else roster.load()
            fame_df = (
                pl.read_parquet(fame.PATH)
                if fame.PATH.is_file()
                else pl.DataFrame(schema={"mol_id": pl.UInt32, "literature": pl.Float64})
            )
            ann = lb_calibrate.annotate_panel(
                b_in,
                table=table_arg,
                cat=cat,
                fame_table=fame_df,
                mass_ok_only=False,
            )
            mids = ann["molecule_id"].cast(pl.String).to_list()
            tkeys = (
                ann["key"].cast(pl.String).fill_null("").to_list()
                if "key" in ann.columns
                else [""] * len(mids)
            )
            if "cluster" in ann.columns:
                raw_cl = ann["cluster"].cast(pl.String).fill_null("").to_list()
                clusters = [c if c else m for c, m in zip(raw_cl, mids, strict=True)]
            else:
                clusters = list(mids)
            pop_col = ann["population"].to_list() if "population" in ann.columns else [None] * ann.height
            for cls_v, kind_v, cat_s, lit_v, pop_v in zip(
                ann["class"].to_list(),
                ann["kind"].to_list(),
                ann["cat_stratum"].to_list(),
                ann["literature"].to_list(),
                pop_col,
                strict=True,
            ):
                cls_i = int(cls_v) if cls_v is not None else 2
                is_np = str(kind_v or "") == "np"
                cs = str(cat_s or "")
                if arm == "class" and cls_i == 1:
                    strata.append("c1_np" if is_np else "c1_other")
                elif cls_i == 3 or cs == "absent":
                    strata.append("c3_np" if is_np else "c3_other")
                elif pop_v == panel.NOT_PUBCHEM or cs == "np_not_pc":
                    strata.append("c2_np_not_pc")
                elif is_np:
                    if cs == "pc_highlit" and float(lit_v or 0.0) > lb_calibrate.MODLIT_THRESHOLD:
                        strata.append("c2_np_highlit")
                    elif cs == "pc_highlit":
                        strata.append("c2_np_modlit")
                    elif cs == "ext_or_other":
                        strata.append("c2_np_not_pc")
                    else:
                        strata.append("c2_np_lowlit")
                else:
                    if cs == "pc_highlit":
                        strata.append("c2_other_highlit")
                    else:
                        strata.append("c2_other_lowlit")
            used_fine = True
        else:
            cell_col = bags_df["cell"].cast(pl.String).fill_null("").to_list() if "cell" in bags_df.columns else [""] * len(mids)
            cls_col = bags_df["class"].to_list() if "class" in bags_df.columns else [2] * len(mids)
            abs_col = bags_df["absent"].to_list() if "absent" in bags_df.columns else [None] * len(mids)
            for cell_v, cls_v, abs_v in zip(cell_col, cls_col, abs_col, strict=True):
                parts = str(cell_v or "").split("|")
                is_np = len(parts) >= 2 and parts[1] == "np"
                cls_i = int(cls_v) if cls_v is not None else 2
                is_abs = bool(abs_v) if abs_v is not None else (cls_i == 3)
                if arm == "class" and cls_i == 1:
                    strata.append("c1")
                elif cls_i == 3 or is_abs:
                    strata.append("c3_np" if is_np else "c3_ot")
                else:
                    strata.append("c2")
            used_fine = False
    elif bench == "c2":
        if use_fine and "lit_bin" in bags_df.columns:
            for lb in bags_df["lit_bin"].cast(pl.String).fill_null("").to_list():
                if lb == "gt1000":
                    strata.append("c2_np_highlit")
                elif lb in ("101_1000", "11_100"):
                    strata.append("c2_np_modlit")
                else:
                    strata.append("c2_np_lowlit")
            used_fine = True
        else:
            strata = ["c2"] * len(mids)
            used_fine = False
    elif bench == "ext":
        strata = ["c2_np_not_pc" if use_fine else "c2"] * len(mids)
        used_fine = bool(use_fine)
    else:
        strata = ["c2"] * len(mids)
        used_fine = False

    meta_df = pl.DataFrame(
        {
            "molecule_id": mids,
            "truth_key": tkeys,
            "cluster": clusters,
            "stratum": strata,
        },
        schema=meta_schema,
    ).unique(subset=["molecule_id"], keep="first")
    return meta_df, used_fine


def c3_oof_rows_to_frame(
    oof_rows: list[dict[str, object]],
    bags_df: pl.DataFrame,
    *,
    bench: str,
    arm: str,
    assets: object | None = None,
    panel_dir: Path | None = None,
    use_fine: bool = True,
) -> tuple[pl.DataFrame, bool]:
    meta_df, used_fine = _resolve_bag_oof_meta(
        bags_df,
        bench=bench,
        arm=arm,
        assets=assets,
        panel_dir=panel_dir,
        use_fine=use_fine,
    )
    if oof_rows:
        norm_rows = [
            (
                {
                    **r,
                    **{k: [] for k in _C3_OOF_OPT_LIST_COLS if k not in r},
                    **({"s2_absent_logit": None} if "s2_absent_logit" not in r else {}),
                }
                if ("s2_absent_logit" not in r or any(k not in r for k in _C3_OOF_OPT_LIST_COLS))
                else r
            )
            for r in oof_rows
        ]
        raw_df = pl.DataFrame(norm_rows, schema=_C3_OOF_ROW_SCHEMA)
    else:
        raw_df = pl.DataFrame(schema=_C3_OOF_ROW_SCHEMA)
    joined = (
        raw_df.join(meta_df, on="molecule_id", how="left")
        .with_columns(
            pl.col("truth_key").fill_null(""),
            pl.col("cluster").fill_null(pl.col("molecule_id")),
            pl.col("stratum").fill_null("c2"),
        )
        .select(list(_C3_OOF_COLS))
        .sort("molecule_id")
    )
    return joined, used_fine


def _write_c3_oof_run(
    run_name: str,
    oof_path: Path,
    oof_rows: list[dict[str, object]],
    bags_df: pl.DataFrame,
    *,
    bench: str,
    arm: str,
    assets: object | None = None,
    panel_dir: Path | None = None,
    use_fine: bool = True,
) -> tuple[Path, bool, int]:
    oof_df, used_fine = c3_oof_rows_to_frame(
        oof_rows,
        bags_df,
        bench=bench,
        arm=arm,
        assets=assets,
        panel_dir=panel_dir,
        use_fine=use_fine,
    )
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.write_parquet(oof_path)
    print(
        f"[eval_unified_bundle] {run_name} c3_oof: rows={oof_df.height} -> {oof_path}",
        flush=True,
    )
    return oof_path, used_fine, int(oof_df.height)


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
    dump_c3_oof: bool = False,
    allow_fold_mismatch: bool = False,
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
    fold_audit_flags = (
        bench_f0.enforce_bundle_fold(bundle_root, int(fold), eff_cfg, allow_mismatch=allow_fold_mismatch)
        if assets is None
        else []
    )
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
        dump_c3_oof=dump_c3_oof,
    )

    eff_struct = struct_path
    if eff_struct is None and not (ROOT / "data/corpus/structures.parquet").is_file():
        cand_struct = eff_static / "corpus/structures.parquet"
        if cand_struct.is_file():
            eff_struct = cand_struct

    panel_runs: list[tuple[str, list[tuple[int, pl.DataFrame, ReferenceMask | None]], pl.DataFrame]] = []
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
            panel_runs.append((arm, batches, bags_df))

    c2_run: tuple[list[tuple[pl.DataFrame, ReferenceMask | None]], pl.DataFrame] | None = None
    if "c2" in eff_benches:
        c2_run = load_f0_bench(
            "c2_np_bench_f0",
            limit=limit,
            bench_dir=c2_bench_dir,
            struct_path=eff_struct,
        )

    ext_run: tuple[list[tuple[pl.DataFrame, ReferenceMask | None]], pl.DataFrame] | None = None
    if "ext" in eff_benches:
        ext_run = load_f0_bench(
            "ext_bench_f0",
            limit=limit,
            bench_dir=ext_bench_dir,
            struct_path=eff_struct,
        )

    all_batch_groups: list[
        list[tuple[int, pl.DataFrame, ReferenceMask | None]] | list[tuple[pl.DataFrame, ReferenceMask | None]]
    ] = [batches for _, batches, _ in panel_runs]
    if c2_run is not None:
        all_batch_groups.append(c2_run[0])
    if ext_run is not None:
        all_batch_groups.append(ext_run[0])

    runs_out: dict[str, dict] = {}
    oof_use_fine = True
    with _c1_prefetch_context(all_batch_groups, eff_assets, eff_cfg):
        for arm, batches, bags_df in panel_runs:
            oof_rows: list[dict[str, object]] | None = [] if dump_c3_oof else None
            rk, rs, rep = predict_batches(
                batches,
                eff_assets,
                eff_cfg,
                strict=strict,
                predict_fn=predict_fn,
                c3_oof_out=oof_rows,
            )
            run_key = f"panel__{arm}"
            entry = _write_issued_run(run_key, out_paths[run_key], bags_df, rk, rs, rep)
            if dump_c3_oof and oof_rows is not None:
                oof_p, used_fine, n_oof = _write_c3_oof_run(
                    run_key,
                    out_paths[f"c3_oof__{run_key}"],
                    oof_rows,
                    bags_df,
                    bench="panel",
                    arm=arm,
                    assets=eff_assets,
                    panel_dir=panel_dir,
                    use_fine=oof_use_fine,
                )
                oof_use_fine = used_fine
                entry["c3_oof_path"] = str(oof_p)
                entry["c3_oof_rows"] = n_oof
            runs_out[run_key] = entry

        if c2_run is not None:
            batches_c2, bags_c2 = c2_run
            oof_rows_c2: list[dict[str, object]] | None = [] if dump_c3_oof else None
            rk, rs, rep = predict_batches(
                batches_c2,
                eff_assets,
                eff_cfg,
                strict=strict,
                predict_fn=predict_fn,
                c3_oof_out=oof_rows_c2,
            )
            entry_c2 = _write_issued_run(
                "c2_np_bench_f0",
                out_paths["c2_np_bench_f0"],
                bags_c2,
                rk,
                rs,
                rep,
            )
            if dump_c3_oof and oof_rows_c2 is not None:
                oof_p, _, n_oof = _write_c3_oof_run(
                    "c2_np_bench_f0",
                    out_paths["c3_oof__c2_np_bench_f0"],
                    oof_rows_c2,
                    bags_c2,
                    bench="c2",
                    arm="all",
                    assets=eff_assets,
                    panel_dir=panel_dir,
                    use_fine=oof_use_fine,
                )
                entry_c2["c3_oof_path"] = str(oof_p)
                entry_c2["c3_oof_rows"] = n_oof
            runs_out["c2_np_bench_f0"] = entry_c2

        if ext_run is not None:
            batches_ext, bags_ext = ext_run
            oof_rows_ext: list[dict[str, object]] | None = [] if dump_c3_oof else None
            rk, rs, rep = predict_batches(
                batches_ext,
                eff_assets,
                eff_cfg,
                strict=strict,
                predict_fn=predict_fn,
                c3_oof_out=oof_rows_ext,
            )
            entry_ext = _write_issued_run(
                "ext_bench_f0",
                out_paths["ext_bench_f0"],
                bags_ext,
                rk,
                rs,
                rep,
            )
            if dump_c3_oof and oof_rows_ext is not None:
                oof_p, _, n_oof = _write_c3_oof_run(
                    "ext_bench_f0",
                    out_paths["c3_oof__ext_bench_f0"],
                    oof_rows_ext,
                    bags_ext,
                    bench="ext",
                    arm="all",
                    assets=eff_assets,
                    panel_dir=panel_dir,
                    use_fine=oof_use_fine,
                )
                entry_ext["c3_oof_path"] = str(oof_p)
                entry_ext["c3_oof_rows"] = n_oof
            runs_out["ext_bench_f0"] = entry_ext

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
            "fold_audit_flags": fold_audit_flags,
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
    ap.add_argument("--dump-c3-oof", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--allow-fold-mismatch", action="store_true", default=False)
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
        dump_c3_oof=args.dump_c3_oof,
        allow_fold_mismatch=args.allow_fold_mismatch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
