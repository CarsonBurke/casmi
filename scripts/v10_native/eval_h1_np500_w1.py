"""Live FP16 evaluation of `v10-Native` (Zero-LGBM, 100%-Coverage Stage-2 Engine).

Evaluates `src/casmi/v10_native/serve.py` directly on:
  1. **H1 (154q, zero-exposure)**: Full live FP16 `SpecUni` ensemble (including
     `SpecUni-C1-Unified v3` + live Flash v3 `LibrarySidecar` + live V4-clean
     `C1NeuralMatcher v3`) over 100.0% of the channel-balanced top-64 unique `metric_key`
     union (DB shortlist + guided edits + C3 writer hypotheses), comparing directly against
     `v9.1`'s live FP16 H1 MRR@25 (`0.56073`).
  2. **NP500 (500q, zero-exposure)**: Full live FP16 `SpecUni` ensemble over 100.0% of the
     channel-balanced top-64 unique `metric_key` union on NP500-right (`load_np500_panel`),
     wired with strictly V4-embargoed live Flash v3 `LibrarySidecar` and V4-embargoed live
     `C1NeuralMatcher v3` (ZERO overlap with V4 blocked keys or NP500 truths).
  3. **SwapGuard (NP500-table vs NP500-table_perm, 500q)**: Strict pure-physics FP16
     SwapGuard gate (`perm <= 0.100, median_rho <= 0.250`) on the exact `SpecUni` ensemble.

With `--compare-arms`, scores the 6 unique checkpoints ONCE per panel and computes exact
bit-for-bit comparisons for `v1_base` (4-model), `arm_a_10x4` (4-model 10xData upgrade),
and `arm_b_10x5` (5-model 10xData upgrade), plus decision-layer `w_c2` sweeps (`default`,
`w_c2=0` pure `SpecUni-RAG`, `light_c2`) on BOTH H1 and NP500 with zero extra GPU passes.

Strict compliance: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `s2`/`e0`/`Fwd`,
strict V4 zero-exposure, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_CKPT,
    DEFAULT_SPECEMBED_INDEX,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    DEFAULT_SPECUNI_CKPTS,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    score_v10_native_specuni,
    serve_v10_native,
)

V2_ARM_A_CKPTS: tuple[str, ...] = (
    "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt",
    "runs/specuni/data10x_v3_c1rag/ema_stage2b.pt",
    "runs/specuni/v7_arch_c1_unified_v3/ema_stage2b.pt",
    "runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt",
)

V3_FLAGSHIP_ALLC1_CKPTS: tuple[str, ...] = (
    "runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt",
    "runs/specuni/data10x_v4_c1rag/ema_stage2b.pt",
    "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt",
    "runs/specuni/v7_arch_c1_unified_v3/ema_stage2b.pt",
)

V10_ARM_D_ALLC1_CKPTS: tuple[str, ...] = (
    "runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt",
    "runs/specuni/data10x_v3_c1rag/ema_stage2b.pt",
    "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt",
    "runs/specuni/v7_arch_c1_unified_v3/ema_stage2b.pt",
)

ARM_PRESETS: dict[str, tuple[str, ...]] = {
    "arm_a_v2_ceil": V2_ARM_A_CKPTS,
    "arm_b_flagship_c1v3": V3_FLAGSHIP_ALLC1_CKPTS,
}

V10_RC_ARM_PRESETS: dict[str, tuple[str, ...]] = {
    "arm_c_v4": V3_FLAGSHIP_ALLC1_CKPTS,
    "arm_d_v3": V10_ARM_D_ALLC1_CKPTS,
}

WC2_SWEEP_PROFILES: dict[str, dict[str, float]] = {
    "default": {"w_c2_lo": 0.55, "w_c2_hi": 1.65},
    "wc2_0_pure_rag": {"w_c2_lo": 0.0, "w_c2_hi": 0.0},
    "wc2_light": {"w_c2_lo": 0.20, "w_c2_hi": 0.60},
}


def _project_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    """Project Kaggle 2xT4 400q Stage-2 FP16 wall time from RTX 5090 timing."""
    if n_queries <= 0:
        return 0.0
    sec_per_q_5090 = wall_s / float(n_queries)
    return round(sec_per_q_5090 * 400.0 * 3.0 / 60.0, 2)


def _load_v4_blocked_keys(data_root: Path) -> set[str]:
    p = check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet")
    return set(pl.read_parquet(p, columns=["metric_key"])["metric_key"].to_list())


def _build_v4_clean_np500_hits(
    data_root: Path,
    np_truth_keys: set[str],
    out_path: Path,
) -> tuple[Path, set[str], dict]:
    """Build strictly V4-embargoed NP500 hybrid_hits (qid, mol_id, lib_row, sim) against data/library.

    Drops ALL V4 blocked keys AND ALL 500 NP500 truth keys before live LibrarySidecar v3 packing.
    """
    v4_blocked = _load_v4_blocked_keys(data_root)
    exclude_keys = v4_blocked | set(np_truth_keys)

    donors_p = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/donors.parquet")
    bags_p = check_unsealed(data_root / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet")
    lib_store = SpectrumStore(check_unsealed(data_root / "library/spectra_store"))
    lib_struct = pl.read_parquet(check_unsealed(data_root / "library/structures.parquet"), columns=["mol_id", "key"])

    bags = pl.read_parquet(bags_p).filter(pl.col("variant") == "primary").select("bag_id", pl.col("qid").cast(pl.Int64))
    donors = pl.read_parquet(donors_p).join(bags, on="bag_id", how="inner")

    mol_ids = lib_store.mol_id[donors["lib_row"].to_numpy()]
    enriched = donors.with_columns(pl.Series("mol_id", mol_ids, dtype=pl.Int64)).join(
        lib_struct.select(pl.col("mol_id").cast(pl.Int64), pl.col("key").alias("lib_key")),
        on="mol_id",
        how="left",
    )
    bad_align = int((enriched["key"] != enriched["lib_key"]).sum())
    if bad_align > 0:
        raise RuntimeError(f"NP500 donor alignment mismatch against data/library: {bad_align} rows")

    excl_series = pl.Series(sorted(exclude_keys), dtype=pl.String).implode()
    clean = (
        enriched.filter(
            ~pl.col("key").is_in(excl_series)
            & ~pl.col("lib_key").is_in(excl_series)
            & pl.col("sim").is_finite()
            & (pl.col("sim") > 0.0)
        )
        .sort(["qid", "sim", "lib_row"], descending=[False, True, False])
        .unique(["qid", "mol_id"], keep="first", maintain_order=True)
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("mol_id").cast(pl.Int64),
            pl.col("lib_row").cast(pl.Int64),
            pl.col("sim").cast(pl.Float64),
        )
    )
    # Hard invariant: ZERO overlap with V4 blocked keys or NP500 truth keys
    check_keys = clean.join(
        lib_struct.select(pl.col("mol_id").cast(pl.Int64), "key"), on="mol_id", how="left"
    )
    n_leak = check_keys.filter(pl.col("key").is_in(excl_series)).height
    if n_leak > 0:
        raise RuntimeError(f"V4 embargo violation in NP500 hits: {n_leak} leaked rows")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(out_path)
    stats = {
        "raw_primary_donors": donors.height,
        "v4_clean_hits": clean.height,
        "v4_dropped": donors.height - clean.height,
        "qids_with_hits": int(clean["qid"].n_unique()),
        "v4_leak_check": n_leak,
    }
    return out_path, exclude_keys, stats


def _evaluate_arms_on_panel(
    panel_name: str,
    scored_slate: pl.DataFrame,
    owners: pl.DataFrame,
    per_model: dict[str, dict[str, np.ndarray]],
    model_metas: list[dict],
    arms: dict[str, list[Path]],
    ref_mrr: float,
    cfg: V10NativeConfig,
    workers: int,
) -> dict[str, dict]:
    """Re-combine per-model scores into each arm and sweep decision-layer w_c2 (zero extra GPU work)."""
    meta_by_ckpt = {str(Path(m["ckpt"]).resolve()): m for m in model_metas}
    pm_by_res = {str(Path(k).resolve()): v for k, v in per_model.items()}
    grp_ids = scored_slate["qid"].to_numpy()
    n_queries = int(owners.height)
    arm_results: dict[str, dict] = {}
    key_map: dict[str, str] | None = None

    for arm_name, arm_paths in arms.items():
        p_strs = [str(p.resolve()) for p in arm_paths]
        su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
            [pm_by_res[s]["rag"] for s in p_strs],
            [pm_by_res[s]["norag"] for s in p_strs],
            [pm_by_res[s]["fwd"] for s in p_strs],
            [pm_by_res[s]["p_absent"] for s in p_strs],
            grp_ids,
            rag_delta_cap=cfg.rag_delta_cap,
            rag_delta_floor=cfg.rag_delta_floor,
        )
        arm_slate = scored_slate.with_columns(
            pl.Series("specuni_rag", su_rag),
            pl.Series("specuni_norag", su_norag),
            pl.Series("specuni_fwd", su_fwd),
            pl.Series("specuni_p_absent", su_pabs),
        )
        arm_wall_s = round(sum(float(meta_by_ckpt[s]["wall_s"]) for s in p_strs), 2)
        arm_peak_vram = round(max(float(meta_by_ckpt[s]["peak_vram_gib"]) for s in p_strs), 3)
        sweeps: dict[str, dict] = {}
        for prof_name, overrides in WC2_SWEEP_PROFILES.items():
            dec_p = replace(cfg.decision, **overrides)
            _, top25, key_map, dec_diag = allocate_v10_native_slots(
                arm_slate,
                params=dec_p,
                top_slots=cfg.top_slots,
                key_map=key_map,
                workers=workers,
            )
            rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
            mrr25 = float(rr.mean())
            sweeps[prof_name] = {
                "mrr25": round(mrr25, 5),
                "delta_vs_v91": round(mrr25 - ref_mrr, 5),
                "top1": round(float((ranks == 1).mean()), 5),
                "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
                "recall25": round(float((ranks >= 1).mean()), 5),
                "dup_metric_key_qids": dec_diag["dup_metric_key_qids"],
                "pi_p50": dec_diag["pi_p50"],
                "w_c2_p50": dec_diag["w_c2_p50"],
            }
        # Also compute pure NoRAG default diagnostic to measure live LibrarySidecar lift directly
        norag_slate = arm_slate.with_columns(pl.col("specuni_norag").alias("specuni_rag"))
        _, top25_nr, key_map, _ = allocate_v10_native_slots(
            norag_slate, params=cfg.decision, top_slots=cfg.top_slots, key_map=key_map, workers=workers
        )
        rr_nr, _, _ = eval_issued_rr(top25_nr, owners, workers=workers)
        arm_results[arm_name] = {
            "n_models": len(arm_paths),
            "ckpts": [p.parent.name for p in arm_paths],
            "denoise_modes": [meta_by_ckpt[s].get("denoise_mode", "raw") for s in p_strs],
            "use_c1_readout": [bool(meta_by_ckpt[s].get("use_c1_readout", False)) for s in p_strs],
            "specuni_wall_s": arm_wall_s,
            "proj_2xt4_400q_min": _project_2xt4_400q_min(arm_wall_s, n_queries),
            "peak_vram_gib": arm_peak_vram,
            "norag_default_mrr25": round(float(rr_nr.mean()), 5),
            "rag_lift": round(sweeps["default"]["mrr25"] - float(rr_nr.mean()), 5),
            "sweeps": sweeps,
        }
        print(
            f"[{panel_name.upper()}][{arm_name}] default={sweeps['default']['mrr25']:.5f} "
            f"(d_v91={sweeps['default']['delta_vs_v91']:+.5f}, norag={float(rr_nr.mean()):.5f}) "
            f"| wc2=0={sweeps['wc2_0_pure_rag']['mrr25']:.5f} "
            f"| wc2_light={sweeps['wc2_light']['mrr25']:.5f} "
            f"| wall={arm_wall_s:.1f}s (2xT4={_project_2xt4_400q_min(arm_wall_s, n_queries):.2f}m) "
            f"| vram={arm_peak_vram:.3f}G",
            flush=True,
        )
    return arm_results


def _save_per_model_npz(out_path: Path, ckpt_paths: list[Path], per_model: dict[str, dict[str, np.ndarray]]) -> None:
    pm_by_res = {str(Path(k).resolve()): v for k, v in per_model.items()}
    arrays: dict[str, np.ndarray] = {
        "ckpt_names": np.asarray([p.parent.name for p in ckpt_paths]),
    }
    for idx, p in enumerate(ckpt_paths):
        d = pm_by_res[str(p.resolve())]
        for field in ("rag", "norag", "fwd", "p_absent"):
            arrays[f"m{idx}__{field}"] = np.asarray(d[field], dtype=np.float32)
    np.savez_compressed(out_path, **arrays)


def _eval_h1(
    data_root: Path,
    ckpt_paths: list[Path],
    c1_ckpt: Path | None,
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    workers: int,
    arms: dict[str, list[Path]] | None = None,
    extra_c1_passes: list[tuple[str, Path, list[Path]]] | None = None,
    *,
    use_union_rag: bool = False,
    specembed_ckpt: Path | None = None,
    specembed_index_dir: Path | None = None,
    library_gnps_dir: Path | None = None,
    c1_corpus_dir: Path | None = None,
    c1_min_prob_diag: float | None = None,
    save_per_model: bool = False,
    model_cache_dir: Path | None = None,
) -> dict:
    h1_out = out_dir / "h1"
    h1_out.mkdir(parents=True, exist_ok=True)
    panel = load_h1_panel(data_root, include_archived_plugins=False)
    pack_dir = check_unsealed(data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    pack_queries = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    per_model: dict[str, dict[str, np.ndarray]] = {}
    extra_c1_out: dict[str, dict] = {}
    h1_corpus = data_root / "tmp/lead/h1e2e/run/tree/data/corpus"
    ref_root = library_gnps_dir if (use_union_rag and library_gnps_dir is not None) else h1_corpus
    active_c1_corpus = c1_corpus_dir if c1_corpus_dir is not None else ref_root
    extra_probs = [float(c1_min_prob_diag)] if c1_min_prob_diag is not None else None
    summary = serve_v10_native(
        slots=panel.slots,
        pack_queries=pack_queries,
        spectra_dir=pack_dir / "spectra",
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=h1_out,
        config=cfg,
        workers=workers,
        query_store_dir=data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        reference_root=ref_root,
        hybrid_hits=data_root / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
        hybrid_queries=pack_dir / "queries.parquet",
        specembed_ckpt=specembed_ckpt if use_union_rag else None,
        specembed_index_dir=specembed_index_dir if use_union_rag else None,
        flash_reference_root=h1_corpus if use_union_rag else None,
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=active_c1_corpus,
        c1_allow_cross_polarity=True,
        per_model_out=per_model,
        extra_c1_passes=extra_c1_passes,
        extra_c1_min_probs=extra_probs,
        extra_c1_out=extra_c1_out,
        force_fp16=True,
        model_cache_dir=model_cache_dir,
    )
    if save_per_model and per_model:
        _save_per_model_npz(h1_out / "per_model.npz", ckpt_paths, per_model)
    c1_diag_meta: dict | None = None
    if c1_min_prob_diag is not None:
        dkey = f"c1_min_prob_{float(c1_min_prob_diag):.2f}"
        if dkey in extra_c1_out:
            drec = extra_c1_out[dkey]
            if save_per_model:
                tag = f"per_model_c1_{int(round(float(c1_min_prob_diag) * 100)):03d}.npz"
                _save_per_model_npz(h1_out / tag, ckpt_paths, drec["per_model"])
            c1_diag_meta = {k: v for k, v in drec.items() if k != "per_model"}
    scored_slate = pl.read_parquet(h1_out / "scored_slate.parquet")
    top25 = pl.read_parquet(h1_out / "top25.parquet")
    rr, ranks, _ = eval_issued_rr(top25, panel.owners, workers=workers)
    mrr25 = float(rr.mean())
    su_wall = float(summary["specuni"]["wall_s"])
    res = {
        "panel": "h1_154q",
        "queries": int(panel.owners.height),
        "mrr25": round(mrr25, 5),
        "v91_live_fp16_ref": 0.56073,
        "delta_vs_v91": round(mrr25 - 0.56073, 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
        "recall25": round(float((ranks >= 1).mean()), 5),
        "coverage": summary["specuni"]["coverage"],
        "rows_scored": summary["specuni"]["rows_scored"],
        "rows_total": summary["specuni"]["rows_total"],
        "written_rows_scored": summary["decision"]["written_rows"],
        "dup_metric_key_qids": summary["decision"]["dup_metric_key_qids"],
        "peak_vram_gib": summary["specuni"]["peak_vram_gib"],
        "prepacked_cache_peak_mib": summary["specuni"].get("prepacked_cache_peak_mib", 0.0),
        "specuni_wall_s": su_wall,
        "union_rag_s": summary.get("union_rag_s", 0.0),
        "union_rag": summary.get("union_rag"),
        "ana_c2": summary.get("ana_c2"),
        "library_sidecar_s": summary["library_sidecar_s"],
        "c1_live_s": summary["c1_live_s"],
        "c1_live": summary.get("c1_live"),
        "c1_corpus_dir": str(active_c1_corpus),
        "c1_min_prob_diag": c1_diag_meta,
        "total_wall_s": summary["wall_s"],
        "proj_2xt4_400q_min": _project_2xt4_400q_min(su_wall, int(panel.owners.height)),
        "models": summary["specuni"]["models"],
        "decision_diag": summary["decision"],
    }
    arm_out: dict[str, dict] = {}
    if arms:
        arm_out.update(
            _evaluate_arms_on_panel(
                "h1", scored_slate, panel.owners, per_model, summary["specuni"]["models"], arms, 0.56073, cfg, workers
            )
        )
    if extra_c1_passes and extra_c1_out:
        for tag, _alt_c1, alt_ckpts in extra_c1_passes:
            ex = extra_c1_out[tag]
            ex_res = _evaluate_arms_on_panel(
                "h1",
                scored_slate,
                panel.owners,
                ex["per_model"],
                ex["specuni"]["models"],
                {tag: alt_ckpts},
                0.56073,
                cfg,
                workers,
            )
            ex_res[tag]["c1_live"] = ex["c1_live"]
            arm_out.update(ex_res)
    if arm_out:
        res["arms"] = arm_out
    print(f"[H1] {json.dumps(res)}", flush=True)
    return res


def _eval_np500(
    data_root: Path,
    ckpt_paths: list[Path],
    c1_ckpt: Path | None,
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    workers: int,
    arms: dict[str, list[Path]] | None = None,
    extra_c1_passes: list[tuple[str, Path, list[Path]]] | None = None,
    *,
    use_union_rag: bool = False,
    specembed_ckpt: Path | None = None,
    specembed_index_dir: Path | None = None,
    library_gnps_dir: Path | None = None,
    c1_corpus_dir: Path | None = None,
    c1_min_prob_diag: float | None = None,
    save_per_model: bool = False,
    model_cache_dir: Path | None = None,
) -> dict:
    np_out = out_dir / "np500"
    np_out.mkdir(parents=True, exist_ok=True)
    panel = load_np500_panel(data_root, include_archived_plugins=False)
    np_tdir = check_unsealed(data_root / "tmp/verifier_20261122/np500/table")
    pack_queries = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    np_truth_keys = set(panel.owners["truth_key"].to_list())
    v4_hits_p, v4_exclude_keys, v4_hit_stats = _build_v4_clean_np500_hits(
        data_root, np_truth_keys, np_out / "np500_v4_clean_hits.parquet"
    )
    print(f"[NP500][V4-LibrarySidecar] {json.dumps(v4_hit_stats)}", flush=True)

    per_model: dict[str, dict[str, np.ndarray]] = {}
    extra_c1_out: dict[str, dict] = {}
    ref_root = library_gnps_dir if (use_union_rag and library_gnps_dir is not None) else (data_root / "library")
    active_c1_corpus = c1_corpus_dir if c1_corpus_dir is not None else ref_root
    extra_probs = [float(c1_min_prob_diag)] if c1_min_prob_diag is not None else None
    summary = serve_v10_native(
        slots=panel.slots,
        pack_queries=pack_queries,
        spectra_dir=np_tdir / "spectra",
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=np_out,
        config=cfg,
        workers=workers,
        query_store_dir=data_root / "bench/np-series/input-v1/input/spectra_store",
        reference_root=ref_root,
        hybrid_hits=v4_hits_p,
        hybrid_queries=np_tdir / "queries.parquet",
        specembed_ckpt=specembed_ckpt if use_union_rag else None,
        specembed_index_dir=specembed_index_dir if use_union_rag else None,
        flash_reference_root=(data_root / "library") if use_union_rag else None,
        rag_exclude_keys=v4_exclude_keys,
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=active_c1_corpus,
        c1_exclude_keys=v4_exclude_keys,
        c1_allow_cross_polarity=True,
        per_model_out=per_model,
        extra_c1_passes=extra_c1_passes,
        extra_c1_min_probs=extra_probs,
        extra_c1_out=extra_c1_out,
        force_fp16=True,
        model_cache_dir=model_cache_dir,
    )
    if save_per_model and per_model:
        _save_per_model_npz(np_out / "per_model.npz", ckpt_paths, per_model)
    c1_diag_meta: dict | None = None
    if c1_min_prob_diag is not None:
        dkey = f"c1_min_prob_{float(c1_min_prob_diag):.2f}"
        if dkey in extra_c1_out:
            drec = extra_c1_out[dkey]
            if save_per_model:
                tag = f"per_model_c1_{int(round(float(c1_min_prob_diag) * 100)):03d}.npz"
                _save_per_model_npz(np_out / tag, ckpt_paths, drec["per_model"])
            c1_diag_meta = {k: v for k, v in drec.items() if k != "per_model"}
    scored_slate = pl.read_parquet(np_out / "scored_slate.parquet")
    top25 = pl.read_parquet(np_out / "top25.parquet")
    rr, ranks, _ = eval_issued_rr(top25, panel.owners, workers=workers)
    mrr25 = float(rr.mean())
    su_wall = float(summary["specuni"]["wall_s"])
    res = {
        "panel": "np500_500q",
        "queries": int(panel.owners.height),
        "mrr25": round(mrr25, 5),
        "v91_offline_ref": 0.83070,
        "delta_vs_v91": round(mrr25 - 0.83070, 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
        "recall25": round(float((ranks >= 1).mean()), 5),
        "coverage": summary["specuni"]["coverage"],
        "rows_scored": summary["specuni"]["rows_scored"],
        "rows_total": summary["specuni"]["rows_total"],
        "written_rows_scored": summary["decision"]["written_rows"],
        "dup_metric_key_qids": summary["decision"]["dup_metric_key_qids"],
        "peak_vram_gib": summary["specuni"]["peak_vram_gib"],
        "prepacked_cache_peak_mib": summary["specuni"].get("prepacked_cache_peak_mib", 0.0),
        "specuni_wall_s": su_wall,
        "union_rag_s": summary.get("union_rag_s", 0.0),
        "union_rag": summary.get("union_rag"),
        "ana_c2": summary.get("ana_c2"),
        "library_sidecar_s": summary["library_sidecar_s"],
        "c1_live_s": summary["c1_live_s"],
        "c1_live": summary.get("c1_live"),
        "c1_corpus_dir": str(active_c1_corpus),
        "c1_min_prob_diag": c1_diag_meta,
        "total_wall_s": summary["wall_s"],
        "proj_2xt4_400q_min": _project_2xt4_400q_min(su_wall, int(panel.owners.height)),
        "v4_library_stats": v4_hit_stats,
        "has_library_sidecar": summary["specuni"]["has_library_sidecar"],
        "has_c1_store": summary["specuni"]["has_c1_store"],
        "models": summary["specuni"]["models"],
        "decision_diag": summary["decision"],
    }
    arm_out: dict[str, dict] = {}
    if arms:
        arm_out.update(
            _evaluate_arms_on_panel(
                "np500", scored_slate, panel.owners, per_model, summary["specuni"]["models"], arms, 0.83070, cfg, workers
            )
        )
    if extra_c1_passes and extra_c1_out:
        for tag, _alt_c1, alt_ckpts in extra_c1_passes:
            ex = extra_c1_out[tag]
            ex_res = _evaluate_arms_on_panel(
                "np500",
                scored_slate,
                panel.owners,
                ex["per_model"],
                ex["specuni"]["models"],
                {tag: alt_ckpts},
                0.83070,
                cfg,
                workers,
            )
            ex_res[tag]["c1_live"] = ex["c1_live"]
            arm_out.update(ex_res)
    if arm_out:
        res["arms"] = arm_out
    print(f"[NP500] {json.dumps(res)}", flush=True)
    return res


def _compute_swapguard_metrics(rt: pl.DataFrame, pm: pl.DataFrame) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col("specuni_norag").alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", "specuni_norag", 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", "specuni_norag", 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _eval_swapguard(
    data_root: Path,
    ckpt_paths: list[Path],
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    arms: dict[str, list[Path]] | None = None,
    *,
    save_per_model: bool = False,
    model_cache_dir: Path | None = None,
) -> dict:
    sg_out = out_dir / "swapguard"
    sg_out.mkdir(parents=True, exist_ok=True)
    arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    scored: dict[str, pl.DataFrame] = {}
    per_model_by_split: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    peak_vram = 0.0
    total_wall = 0.0
    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        pm_out: dict[str, dict[str, np.ndarray]] = {}
        _, su_norag, _, _, tel = score_v10_native_specuni(
            ckpt_paths,
            tdir / "packed",
            tdir / "spectra",
            sub.select("qid", "ik14", "row", *(["formula"] if "formula" in sub.columns else [])),
            qdf,
            None,
            device,
            id_col="qid",
            chunk_k=cfg.chunk_k,
            batch_queries=cfg.batch_queries,
            s_max=cfg.s_max,
            use_tta=cfg.use_tta,
            per_model_out=pm_out,
            model_cache_dir=model_cache_dir,
        )
        per_model_by_split[name] = pm_out
        if save_per_model and pm_out:
            _save_per_model_npz(sg_out / f"per_model_{name}.npz", ckpt_paths, pm_out)
        peak_vram = max(peak_vram, float(tel["peak_vram_gib"]))
        total_wall += float(tel["wall_s"])
        df_sc = sub.select("qid", "ik14", "row", "is_true").with_columns(pl.Series("specuni_norag", su_norag))
        df_sc.write_parquet(sg_out / f"np500_{name}_k64.parquet")
        scored[name] = df_sc

    base_sg = _compute_swapguard_metrics(scored["table"], scored["table_perm"])
    res: dict = {
        "panel": "swapguard_np500_k64",
        **base_sg,
        "peak_vram_gib": round(peak_vram, 3),
        "wall_s": round(total_wall, 2),
    }
    if arms:
        arm_sg: dict[str, dict] = {}
        for arm_name, arm_paths in arms.items():
            pm_tbl = {str(Path(k).resolve()): v for k, v in per_model_by_split["table"].items()}
            pm_prm = {str(Path(k).resolve()): v for k, v in per_model_by_split["table_perm"].items()}
            p_strs = [str(p.resolve()) for p in arm_paths]
            rt_q = scored["table"]["qid"].to_numpy()
            pm_q = scored["table_perm"]["qid"].to_numpy()
            _, rt_nr, _, _ = combine_specuni_ensemble(
                [pm_tbl[s]["rag"] for s in p_strs],
                [pm_tbl[s]["norag"] for s in p_strs],
                [pm_tbl[s]["fwd"] for s in p_strs],
                [pm_tbl[s]["p_absent"] for s in p_strs],
                rt_q,
            )
            _, pm_nr, _, _ = combine_specuni_ensemble(
                [pm_prm[s]["rag"] for s in p_strs],
                [pm_prm[s]["norag"] for s in p_strs],
                [pm_prm[s]["fwd"] for s in p_strs],
                [pm_prm[s]["p_absent"] for s in p_strs],
                pm_q,
            )
            arm_sg[arm_name] = _compute_swapguard_metrics(
                scored["table"].with_columns(pl.Series("specuni_norag", rt_nr)),
                scored["table_perm"].with_columns(pl.Series("specuni_norag", pm_nr)),
            )
            print(f"[SwapGuard][{arm_name}] {json.dumps(arm_sg[arm_name])}", flush=True)
        res["arms"] = arm_sg
    print(f"[SwapGuard] {json.dumps(res)}", flush=True)
    return res


def _map_w1_c1_to_packed_rows(w1_c1_raw: pl.DataFrame, w1_c: pl.DataFrame) -> pl.DataFrame:
    """Remap W1 C1 scores (`bag_id`, `key`) onto `w1_c`'s `PackedStore` `row` IDs.

    Precomputed W1 C1 parquets store table row indices rather than `PackedStore` `row` IDs;
    joining on `(bag_id, key == ik14)` guarantees 100% alignment with `C1CandidateStore`.
    """
    if w1_c1_raw.is_empty():
        return w1_c1_raw
    key_col = "key" if "key" in w1_c1_raw.columns else "ik14"
    base = w1_c1_raw.drop("row") if "row" in w1_c1_raw.columns else w1_c1_raw
    return base.with_columns(pl.col("bag_id").cast(pl.Int64)).join(
        w1_c.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("ik14").cast(pl.String).alias(key_col),
            pl.col("row").cast(pl.Int64),
        ).unique(["bag_id", "row"]),
        on=["bag_id", key_col],
        how="inner",
    )


def _eval_w1(
    data_root: Path,
    ckpt_paths: list[Path],
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    *,
    w1_c1_scores: Path | None = None,
    w1_sidecar: Path | None = None,
    c1_min_prob_diag: float | None = None,
    w1_patch_base_npz: Path | None = None,
    save_per_model: bool = False,
    model_cache_dir: Path | None = None,
) -> dict:
    """Score full W1 (`strict_2736` + `C1_175` + `truth_IN_ca`) once per model with Flash v3 or SEv2 sidecar + PF3 C1."""
    from casmi.isoformer.c1_sidecar import C1CandidateStore
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.library_data import LibrarySidecar
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    if device.type == "cuda":
        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)

    w1_out = out_dir / "w1"
    w1_out.mkdir(parents=True, exist_ok=True)
    w1_in = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(data_root / "tmp/iso_unified_20261124/w1-packed")
    flash_dir = (
        check_unsealed(w1_sidecar)
        if w1_sidecar is not None
        else check_unsealed(data_root / "tmp/iso_rag_20261125/v4-flash-sidecars/w1-r25")
    )
    c1_path = (
        check_unsealed(w1_c1_scores)
        if w1_c1_scores is not None
        else check_unsealed(data_root / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet")
    )

    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_lib = LibrarySidecar.open(
        flash_dir,
        w1_in,
        w1_pk / "spectra",
        w1_pk / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )
    w1_c1_raw = pl.read_parquet(c1_path) if c1_path.is_file() else pl.DataFrame()
    w1_c1_mapped = _map_w1_c1_to_packed_rows(w1_c1_raw, w1_c)
    w1_c1 = (
        C1CandidateStore.from_dataframe(w1_c1_mapped, id_col="bag_id", min_prob=cfg.c1_min_prob)
        if not w1_c1_mapped.is_empty()
        else None
    )
    n_c1_active = int((w1_c1.feats[:, 4] > 0.5).sum()) if w1_c1 is not None else 0
    pm_out: dict[str, dict[str, np.ndarray]] = {}
    c1_diag_meta: dict | None = None
    pm_diag: dict[str, dict[str, np.ndarray]] | None = None
    try:
        if w1_patch_base_npz is not None and w1_patch_base_npz.is_file():
            # Surgical patch: reuse existing zero-C1 scores for unaffected bags, rescore only active/colliding bags
            base_npz = np.load(w1_patch_base_npz, allow_pickle=False)
            base_names = [str(x) for x in base_npz["ckpt_names"].tolist()]
            want_names = [p.parent.name for p in ckpt_paths]
            if base_names != want_names:
                raise ValueError(f"w1_patch_base_npz ckpt mismatch: {base_names} != {want_names}")
            for idx, p in enumerate(ckpt_paths):
                pm_out[str(p)] = {
                    fld: np.asarray(base_npz[f"m{idx}__{fld}"], dtype=np.float64).copy()
                    for fld in ("rag", "norag", "fwd", "p_absent")
                }
            p_thr = float(cfg.c1_min_prob)
            thr_cond = (pl.col("c1_prob") >= p_thr) if p_thr > 0.0 else (pl.col("c1_prob") > 0.0)
            act_bags = set(
                int(b)
                for b in w1_c1_mapped.filter((pl.col("c1_max_n_matched") >= 1) & thr_cond)["bag_id"]
                .unique()
                .to_list()
            )
            # Also include any bag that previously collided on unmapped (bag_id, row)
            if not w1_c1_raw.is_empty() and "row" in w1_c1_raw.columns:
                coll = w1_c.select(pl.col("bag_id").cast(pl.Int64), pl.col("row").cast(pl.Int64)).join(
                    w1_c1_raw.filter(thr_cond).select(pl.col("bag_id").cast(pl.Int64), pl.col("row").cast(pl.Int64)),
                    on=["bag_id", "row"],
                    how="inner",
                )
                act_bags.update(int(b) for b in coll["bag_id"].unique().to_list())
            patch_bags = sorted(act_bags)
            t_patch = time.monotonic()
            tel = {"peak_vram_gib": 0.0, "wall_s": 0.0, "models": [], "patched_bags": len(patch_bags)}
            if patch_bags:
                pset = pl.Series(patch_bags, dtype=pl.Int64).implode()
                w1_c_sub = w1_c.filter(pl.col("bag_id").is_in(pset))
                w1_b_sub = w1_b.filter(pl.col("bag_id").is_in(pset))
                sub_pm: dict[str, dict[str, np.ndarray]] = {}
                _, _, _, _, sub_tel = score_v10_native_specuni(
                    ckpt_paths,
                    w1_pk / "packed",
                    w1_pk / "spectra",
                    w1_c_sub.select("bag_id", "ik14", "row", *(["formula"] if "formula" in w1_c_sub.columns else [])),
                    w1_b_sub,
                    w1_lib,
                    device,
                    c1_store=w1_c1,
                    id_col="bag_id",
                    chunk_k=cfg.chunk_k,
                    batch_queries=cfg.batch_queries,
                    s_max=cfg.s_max,
                    use_tta=cfg.use_tta,
                    max_frags_per_unit=cfg.max_frags_per_unit,
                    anchor_k=cfg.anchor_k,
                    per_model_out=sub_pm,
                    rag_delta_cap=cfg.rag_delta_cap,
                    rag_delta_floor=cfg.rag_delta_floor,
                )
                pmask = np.isin(w1_c["bag_id"].to_numpy(), np.asarray(patch_bags, dtype=np.int64))
                for k, d_sub in sub_pm.items():
                    for fld, arr_sub in d_sub.items():
                        pm_out[k][fld][pmask] = arr_sub
                tel = {**sub_tel, "patched_bags": len(patch_bags), "patch_wall_s": round(time.monotonic() - t_patch, 2)}
            p_strs = [str(p) for p in ckpt_paths]
            su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
                [pm_out[s]["rag"] for s in p_strs],
                [pm_out[s]["norag"] for s in p_strs],
                [pm_out[s]["fwd"] for s in p_strs],
                [pm_out[s]["p_absent"] for s in p_strs],
                w1_c["bag_id"].to_numpy(),
                rag_delta_cap=cfg.rag_delta_cap,
                rag_delta_floor=cfg.rag_delta_floor,
            )
        else:
            su_rag, su_norag, su_fwd, su_pabs, tel = score_v10_native_specuni(
                ckpt_paths,
                w1_pk / "packed",
                w1_pk / "spectra",
                w1_c.select("bag_id", "ik14", "row", *(["formula"] if "formula" in w1_c.columns else [])),
                w1_b,
                w1_lib,
                device,
                c1_store=w1_c1,
                id_col="bag_id",
                chunk_k=cfg.chunk_k,
                batch_queries=cfg.batch_queries,
                s_max=cfg.s_max,
                use_tta=cfg.use_tta,
                max_frags_per_unit=cfg.max_frags_per_unit,
                anchor_k=cfg.anchor_k,
                per_model_out=pm_out,
                rag_delta_cap=cfg.rag_delta_cap,
                rag_delta_floor=cfg.rag_delta_floor,
                model_cache_dir=model_cache_dir,
            )
        if c1_min_prob_diag is not None and pm_out:
            t_alt = time.monotonic()
            alt_p = float(c1_min_prob_diag)
            lo_p, hi_p = min(float(cfg.c1_min_prob), alt_p), max(float(cfg.c1_min_prob), alt_p)
            diff_bags: list[int] = []
            n_alt_active = 0
            if not w1_c1_mapped.is_empty():
                alt_c1_st = C1CandidateStore.from_dataframe(w1_c1_mapped, id_col="bag_id", min_prob=alt_p)
                n_alt_active = int((alt_c1_st.feats[:, 4] > 0.5).sum())
                lo_cond = (pl.col("c1_prob") >= lo_p) if lo_p > 0.0 else (pl.col("c1_prob") > 0.0)
                diff_bags = sorted(
                    int(b)
                    for b in w1_c1_mapped.filter(
                        (pl.col("c1_max_n_matched") >= 1) & lo_cond & (pl.col("c1_prob") < hi_p)
                    )["bag_id"]
                    .unique()
                    .to_list()
                )
            else:
                alt_c1_st = None
            pm_diag = {k: {fld: arr.copy() for fld, arr in d.items()} for k, d in pm_out.items()}
            if diff_bags:
                diff_set = pl.Series(diff_bags, dtype=pl.Int64).implode()
                w1_c_diff = w1_c.filter(pl.col("bag_id").is_in(diff_set))
                w1_b_diff = w1_b.filter(pl.col("bag_id").is_in(diff_set))
                diff_pm: dict[str, dict[str, np.ndarray]] = {}
                score_v10_native_specuni(
                    ckpt_paths,
                    w1_pk / "packed",
                    w1_pk / "spectra",
                    w1_c_diff.select("bag_id", "ik14", "row", *(["formula"] if "formula" in w1_c_diff.columns else [])),
                    w1_b_diff,
                    w1_lib,
                    device,
                    c1_store=alt_c1_st,
                    id_col="bag_id",
                    chunk_k=cfg.chunk_k,
                    batch_queries=cfg.batch_queries,
                    s_max=cfg.s_max,
                    use_tta=cfg.use_tta,
                    max_frags_per_unit=cfg.max_frags_per_unit,
                    anchor_k=cfg.anchor_k,
                    per_model_out=diff_pm,
                    rag_delta_cap=cfg.rag_delta_cap,
                    rag_delta_floor=cfg.rag_delta_floor,
                )
                diff_mask = np.isin(w1_c["bag_id"].to_numpy(), np.asarray(diff_bags, dtype=np.int64))
                for k, d_sub in diff_pm.items():
                    for fld, arr_sub in d_sub.items():
                        pm_diag[k][fld][diff_mask] = arr_sub
            c1_diag_meta = {
                "min_prob": alt_p,
                "n_diff_bags": len(diff_bags),
                "n_active_c1": n_alt_active,
                "wall_s": round(time.monotonic() - t_alt, 2),
            }
    finally:
        del w1_lib
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    w1_keys = w1_c.select("bag_id", "ik14", "row")
    if save_per_model and pm_out:
        w1_keys.write_parquet(w1_out / "cands_keys.parquet")
        _save_per_model_npz(w1_out / "per_model.npz", ckpt_paths, pm_out)
        if pm_diag is not None and c1_min_prob_diag is not None:
            tag = f"per_model_c1_{int(round(float(c1_min_prob_diag) * 100)):03d}.npz"
            _save_per_model_npz(w1_out / tag, ckpt_paths, pm_diag)

    pack = load_w1(data_root, include_v3=True)
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags: set[int] = set()
    if c1_path.is_file():
        w1_c1_df = pl.read_parquet(c1_path)
        truth_in_ca_bags = set(
            w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
            .select("bag_id")
            .unique()["bag_id"]
            .to_list()
        )

    def _score_slices(arr: np.ndarray) -> dict:
        agg = w1_keys.with_columns(pl.Series("_v", arr)).group_by(["bag_id", "ik14"]).agg(pl.col("_v").max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df, ("_sc",))
        strict = per.filter("guarded")
        disj = strict.filter(~pl.col("any_candidate_identity_donor"))
        c1_sub = strict.filter(pl.col("cls") == "C1")
        c2_sub = strict.filter(pl.col("cls") == "C2")
        c3_sub = strict.filter(pl.col("cls") == "C3")
        np_sub = strict.filter(pl.col("pool") == "np")
        e180_sub = strict.filter(pl.col("pool") == "e180")
        out_m = {
            "strict_2736": round(float(strict["_sc"].mean()), 5),
            "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
            "disjoint_1713": round(float(disj["_sc"].mean()), 5),
            "C1_175": round(float(c1_sub["_sc"].mean()), 5) if c1_sub.height else None,
            "C1_top1": round(float((c1_sub["_sc"] == 1.0).mean()), 5) if c1_sub.height else None,
            "C2_1420": round(float(c2_sub["_sc"].mean()), 5) if c2_sub.height else None,
            "C3_1141": round(float(c3_sub["_sc"].mean()), 5) if c3_sub.height else None,
            "envnp": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
            "e180": round(float(e180_sub["_sc"].mean()), 5) if e180_sub.height else None,
        }
        if truth_in_ca_bags:
            tca = strict.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags)))
            out_m["truth_IN_ca"] = round(float(tca["_sc"].mean()), 5)
            out_m["truth_IN_ca_top1"] = round(float((tca["_sc"] == 1.0).mean()), 5)
        return out_m

    res = {
        "panel": "w1_strict_2736",
        "c1_scores_path": str(c1_path),
        "c1_min_prob": float(cfg.c1_min_prob),
        "c1_n_mapped": int(w1_c1_mapped.height),
        "c1_n_active": n_c1_active,
        "c1_min_prob_diag": c1_diag_meta,
        "rag_delta_cap": cfg.rag_delta_cap,
        "w1_rag": _score_slices(su_rag),
        "w1_norag": _score_slices(su_norag),
        "peak_vram_gib": tel["peak_vram_gib"],
        "specuni_wall_s": tel["wall_s"],
        "models": tel["models"],
    }
    print(f"[W1] {json.dumps(res)}", flush=True)
    return res


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--runs-root", type=Path, default=None, help="Root containing runs/ (defaults to data_root/../runs)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", type=str, default="h1,np500,swapguard", help="Comma-separated: h1,np500,swapguard")
    ap.add_argument(
        "--compare-arms",
        action="store_true",
        help="Score 6 unique models once/panel with C1 v3 (Arm A vs Arm B) + 4 flagship models with C1PeakFormer v2 (Arm C)",
    )
    ap.add_argument(
        "--compare-v10-rc",
        action="store_true",
        help="Score 5 unique All-C1 models once/panel with C1PeakFormer v2 comparing Arm C (data10x_v4) vs Arm D (data10x_v3)",
    )
    ap.add_argument(
        "--use-union-rag",
        action="store_true",
        help="Wire SpecEmbed-ANN Union RAG + data/library_open_v2 (406k) for both LibrarySidecar v3 and C1PeakFormer v3",
    )
    ap.add_argument(
        "--specembed-v2",
        action="store_true",
        help="Use SpecEmbed-ANN v2 defaults (runs/analogs/specembed_ann_v2/best.pt + specembed_ann_v2_library_open_v2)",
    )
    ap.add_argument("--specembed-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-index", type=Path, default=None)
    ap.add_argument("--library-gnps", type=Path, default=None)
    ap.add_argument(
        "--c1-corpus-dir",
        type=Path,
        default=None,
        help="Optional explicit C1 reference corpus dir (decouples C1 from RAG reference_root when --use-union-rag is OFF)",
    )
    ap.add_argument("--specuni-ckpt", action="append", default=None, help="Override SpecUni checkpoint list")
    ap.add_argument("--c1-ckpt", type=Path, default=None)
    ap.add_argument("--c1-peakformer-ckpt", type=Path, default=None, help="Optional C1PeakFormer v2 checkpoint for Arm C")
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--k-member", type=int, default=80)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument("--chunk-k", type=int, default=32)
    ap.add_argument("--batch-queries", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rag-delta-cap", type=float, default=None, help="Optional upper cap on per-model (rag - norag)")
    ap.add_argument("--c1-min-prob", type=float, default=0.70, help="Min C1 probability threshold for Stage-2b (default 0.70)")
    ap.add_argument(
        "--c1-min-prob-diag",
        type=float,
        default=None,
        help="Optional second c1_min_prob threshold evaluated via exact surgical delta on affected queries only",
    )
    ap.add_argument(
        "--w1-c1-scores",
        type=Path,
        default=None,
        help="Optional precomputed W1 C1 scores parquet (defaults to data/tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet)",
    )
    ap.add_argument(
        "--w1-sidecar",
        type=Path,
        default=None,
        help="Optional LibrarySidecar dir for W1 (defaults to v4-flash-sidecars/w1-r25)",
    )
    ap.add_argument(
        "--w1-patch-base-npz",
        type=Path,
        default=None,
        help="Optional zero-C1 W1 per_model.npz to patch surgically on only C1-active bags",
    )
    ap.add_argument("--save-per-model", action="store_true", help="Save per-model raw scores to per_model.npz per panel")
    ap.add_argument(
        "--model-cache-dir",
        type=Path,
        default=None,
        help="Content-addressed per-model SpecUni score cache dir (default: <data_root>/cache/specuni_eval_scores)",
    )
    ap.add_argument(
        "--no-model-cache",
        action="store_true",
        help="Disable per-model score caching (force fresh GPU scoring of every checkpoint)",
    )
    return ap


def _resolve_union_rag_paths(
    args: argparse.Namespace,
    runs_base: Path,
) -> tuple[Path, Path, Path]:
    default_se_ckpt = DEFAULT_SPECEMBED_V2_CKPT if args.specembed_v2 else DEFAULT_SPECEMBED_CKPT
    default_se_idx = DEFAULT_SPECEMBED_V2_INDEX if args.specembed_v2 else DEFAULT_SPECEMBED_INDEX
    se_ckpt = args.specembed_ckpt if args.specembed_ckpt is not None else (runs_base / default_se_ckpt)
    se_idx = args.specembed_index if args.specembed_index is not None else (args.data_root.parent / default_se_idx)
    gnps_dir = args.library_gnps if args.library_gnps is not None else (args.data_root.parent / DEFAULT_LIBRARY_GNPS)
    return se_ckpt, se_idx, gnps_dir


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = _build_arg_parser().parse_args()

    workers = compile_cache.pool_size(args.workers)
    runs_base = (
        args.runs_root.resolve()
        if args.runs_root is not None
        else args.data_root.resolve().parent
    )
    arms: dict[str, list[Path]] | None = None
    extra_c1_passes: list[tuple[str, Path, list[Path]]] | None = None
    if args.compare_v10_rc:
        arms = {name: [runs_base / rel for rel in rels] for name, rels in V10_RC_ARM_PRESETS.items()}
        seen: dict[str, Path] = {}
        for plist in arms.values():
            for p in plist:
                seen.setdefault(str(p), p)
        ckpt_paths = list(seen.values())
    elif args.compare_arms:
        arms = {name: [runs_base / rel for rel in rels] for name, rels in ARM_PRESETS.items()}
        # Deduplicated union of all checkpoints across Arms A & B (6 unique checkpoints)
        seen = {}
        for plist in arms.values():
            for p in plist:
                seen.setdefault(str(p), p)
        ckpt_paths = list(seen.values())
        pf_ckpt = (
            args.c1_peakformer_ckpt
            if args.c1_peakformer_ckpt is not None
            else runs_base / "runs/c1_matcher/peakformer_v2/best.pt"
        )
        if pf_ckpt.is_file():
            extra_c1_passes = [
                ("arm_c_flagship_pf2", pf_ckpt, [runs_base / rel for rel in V3_FLAGSHIP_ALLC1_CKPTS])
            ]
    elif args.specuni_ckpt:
        ckpt_paths = [
            Path(part.strip())
            for item in args.specuni_ckpt
            for part in str(item).split(",")
            if part.strip()
        ]
    else:
        ckpt_paths = [runs_base / rel for rel in DEFAULT_SPECUNI_CKPTS]

    default_c1 = runs_base / ("runs/c1_matcher/v3/best.pt" if args.compare_arms else DEFAULT_C1_CKPT)
    c1_candidate = args.c1_ckpt if args.c1_ckpt is not None else default_c1
    c1_ckpt = c1_candidate if c1_candidate.is_file() else None
    se_ckpt, se_idx, gnps_dir = _resolve_union_rag_paths(args, runs_base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = V10NativeConfig(
        top_k=args.top_k,
        k_member=args.k_member,
        k_written=args.k_written,
        k_edit=args.k_edit,
        chunk_k=args.chunk_k,
        batch_queries=args.batch_queries,
        rag_delta_cap=args.rag_delta_cap,
        c1_min_prob=args.c1_min_prob,
        decision=V10NativeDecisionParams(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    panels = [p.strip().lower() for p in args.panels.split(",") if p.strip()]
    from casmi.cache import _default_cache_root

    model_cache_dir: Path | None = (
        None
        if args.no_model_cache
        else (
            args.model_cache_dir
            if args.model_cache_dir is not None
            else (_default_cache_root() / "specuni_eval_scores")
        )
    )

    t0 = time.monotonic()
    results: dict = {
        "format": "casmi-v10-native-eval-v3",
        "device": str(device),
        "compare_arms": bool(args.compare_arms),
        "use_union_rag": bool(args.use_union_rag),
        "specembed_v2": bool(args.specembed_v2),
        "specembed_ckpt": str(se_ckpt) if args.use_union_rag else None,
        "specembed_index": str(se_idx) if args.use_union_rag else None,
        "library_root": str(gnps_dir) if args.use_union_rag else None,
        "c1_corpus_dir": str(args.c1_corpus_dir) if args.c1_corpus_dir is not None else None,
        "c1_min_prob_diag": float(args.c1_min_prob_diag) if args.c1_min_prob_diag is not None else None,
        "ckpts": [str(p) for p in ckpt_paths],
        "c1_ckpt": str(c1_ckpt) if c1_ckpt else None,
        "extra_c1_passes": [
            {"tag": tag, "c1_ckpt": str(c1p), "ckpts": [str(p) for p in cps]}
            for tag, c1p, cps in (extra_c1_passes or [])
        ],
        "config": cfg.to_dict(),
        "panels": {},
    }
    with usage.Scope() as scope:
        for panel_name in panels:
            if panel_name == "h1":
                results["panels"]["h1"] = _eval_h1(
                    args.data_root,
                    ckpt_paths,
                    c1_ckpt,
                    args.out,
                    device,
                    cfg,
                    workers,
                    arms=arms,
                    extra_c1_passes=extra_c1_passes,
                    use_union_rag=args.use_union_rag,
                    specembed_ckpt=se_ckpt,
                    specembed_index_dir=se_idx,
                    library_gnps_dir=gnps_dir,
                    c1_corpus_dir=args.c1_corpus_dir,
                    c1_min_prob_diag=args.c1_min_prob_diag,
                    save_per_model=args.save_per_model,
                    model_cache_dir=model_cache_dir,
                )
            elif panel_name == "np500":
                results["panels"]["np500"] = _eval_np500(
                    args.data_root,
                    ckpt_paths,
                    c1_ckpt,
                    args.out,
                    device,
                    cfg,
                    workers,
                    arms=arms,
                    extra_c1_passes=extra_c1_passes,
                    use_union_rag=args.use_union_rag,
                    specembed_ckpt=se_ckpt,
                    specembed_index_dir=se_idx,
                    library_gnps_dir=gnps_dir,
                    c1_corpus_dir=args.c1_corpus_dir,
                    c1_min_prob_diag=args.c1_min_prob_diag,
                    save_per_model=args.save_per_model,
                    model_cache_dir=model_cache_dir,
                )
            elif panel_name == "swapguard":
                results["panels"]["swapguard"] = _eval_swapguard(
                    args.data_root,
                    ckpt_paths,
                    args.out,
                    device,
                    cfg,
                    arms=arms,
                    save_per_model=args.save_per_model,
                    model_cache_dir=model_cache_dir,
                )
            elif panel_name == "w1":
                results["panels"]["w1"] = _eval_w1(
                    args.data_root,
                    ckpt_paths,
                    args.out,
                    device,
                    cfg,
                    w1_c1_scores=args.w1_c1_scores,
                    w1_sidecar=args.w1_sidecar,
                    c1_min_prob_diag=args.c1_min_prob_diag,
                    w1_patch_base_npz=args.w1_patch_base_npz,
                    save_per_model=args.save_per_model,
                    model_cache_dir=model_cache_dir,
                )
            else:
                raise ValueError(f"unknown panel {panel_name!r}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    results["wall_s"] = round(time.monotonic() - t0, 2)
    results["usage"] = scope.report()
    (args.out / "eval_summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
