"""Exact, zero-regression, drop-in `v8-release` Kaggle 2xT4 serving stage on top of `v7-fix`.

Runs strictly AFTER `v7-fix`'s proven `c2 + A' + F0 + slot_fill` stage without altering a single
candidate, `c2` draw, `A'`, `F0`, or `slot_fill` input:
  1. Loads `slot_fill.parquet` + `ranked.parquet` (+ optional `flags.parquet`), attaches exact
     pre-writer `s2`, `formula`, `pmi`, and `hyp` flags, and verifies zero `pc_sids` + sealed H2.
  2. Selects the top-64 union (`release` U `s2`, ~85 rows/query, preserving BOTH `member=True`
     AND written/generated listed hypotheses).
  3. Runs live FP16 (T4 SM75) or BF16 physics readers with clean GPU memory reclamation between
     engines (and optional dual-T4 query sharding via `--devices 0,1`):
       - `Forward-TTA v1_fast` on `Forward-v4.0` (+ zero-FLOP 15ppm `unmatched_sum` for `bilat_log`)
         and optional `Forward-v4.5`,
       - `E2E-TTA` (`prod_v1` or `fast_v1`) on `E2E v10.2` (+ live `LibrarySidecar` v3),
       - `TreeCross-TTA` (or stock) on `TreeCross-v7b` (+ shared `LibrarySidecar` v3),
       - Optional `Forward-v5-Physics` (`--fwd5-ckpt`), optional `Writer V5`, optional `IonizeBayes`,
       - Clean `--extra-plugins` JSON slot for `Forward-v5` / `SpecDuel` with zero code changes!
  4. Applies `casmi.v8_unify.decision.score_bundle(..., arm="arm2")` and emits exact distinct
     `metric_key` top-25 `answers.parquet`, `top25.parquet`, optional `submission.csv`, and
     SHA-256 `v8_release_receipt.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify import assert_no_forbidden_features  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    UnifiedBundle,
    load_bundle,
    score_bundle,
    validate_required_physics_engines,
)
from casmi.v8_unify.displacement import (  # noqa: E402
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
    compute_clean_c3_gate_features,
    predict_clean_c3_gate,
)
from casmi.v8_unify.pass2_clean import (  # noqa: E402
    anchor_pass2_pure_physics,
    load_ce_posteriors,
    merge_ce_posteriors,
    save_ce_posteriors,
)
from casmi.v8_unify.release_contract import (  # noqa: E402
    parse_exclude_keys_global_file,
    parse_per_qid_exclude_keys_file,
    resolve_pinned_c1_corpus_name,
    resolve_pinned_c1_corpus_spectra_meta_sha256,
    resolve_pinned_c1_corpus_spectra_store_sha256,
    resolve_pinned_c1_corpus_structures_sha256,
    validate_c1_corpus_dir,
)
from casmi.v8_unify.replay import (  # noqa: E402
    KEYS,
    EnginePlugin,
    _attach_served_formula_and_s2,
    apply_plugins,
    issue_top25_from_scores,
)
from casmi.v8_unify.serve_c1_matcher import score_c1_matcher_live  # noqa: E402
from casmi.v8_unify.serve_engines import (  # noqa: E402
    chunk_e2e_slate,
    merge_chunked_e2e_scores,
    score_forward_tta_live,
    score_forward_v5_live,
    score_forward_v5_tta_live,
    score_treecross_tta_live,
    select_top64_union,
    upgrade_live_library_to_v3,
)
from casmi.v8_unify.serve_pass2_v14 import LivePass2Artifacts, run_live_pass2_v14  # noqa: E402
from casmi.v8_unify.serve_specuni import score_specuni_live  # noqa: E402


def load_exclude_keys_global(path: Path | None) -> set[str] | None:
    """Load global donor exclusion keys from a JSON list/dict or newline-delimited text file."""
    if path is None:
        return None
    p = check_unsealed(path)
    return set(parse_exclude_keys_global_file(p, context="serve_v8_on_v7fix:exclude_keys_global"))


def load_per_qid_exclude_keys(path: Path | None) -> dict[int, set[str]] | None:
    """Load per-query donor exclusion sets `{qid: {key1, key2, ...}}` from JSON (preserving ALL keys per query)."""
    if path is None:
        return None
    p = check_unsealed(path)
    parsed = parse_per_qid_exclude_keys_file(p, context="serve_v8_on_v7fix:per_qid_exclude_keys")
    return {int(q): set(ks) for q, ks in parsed.items() if ks}


def _serialize_pass2_artifacts(artifacts: LivePass2Artifacts) -> dict[str, object]:
    d = asdict(artifacts)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def _deserialize_pass2_artifacts(data: Mapping[str, object]) -> LivePass2Artifacts:
    path_fields = {
        "fwd5_ckpt", "fwd6_ckpt", "fwd45_ckpt", "specuni_v29_ckpt", "fh_writer_ckpt", "fh_index_dir",
        "fh_precomputed_parquet", "gc_v2_ckpt", "specembed_v3_ckpt", "specembed_v3_cache", "distill_se3_cache",
        "lib_open_structures", "isorefine_v2_ckpt", "specgen_v4_ckpt", "specgen_donor_store", "specuni_trunk_ckpt",
        "specembed_v2_ckpt", "modular_np_ckpt", "modular_np_bank", "db_structures", "data_root",
    }
    kwargs: dict[str, object] = {}
    for k, v in data.items():
        if k in path_fields:
            kwargs[k] = Path(str(v)) if v is not None else None
        else:
            kwargs[k] = v
    return LivePass2Artifacts(**kwargs)  # type: ignore[arg-type]


def _run_pass2_worker_from_spec(spec_path: Path) -> None:
    """Execute one query-sharded Pass-2 worker on its dedicated GPU (`CUDA_VISIBLE_DEVICES`)."""
    import torch

    import casmi.device as _p2_prec
    import casmi.forward.cascade as _p2_fc
    from casmi.isoformer.kaggle_serve import configure_fp16 as _p2_cfg_fp16
    from casmi.queries import read_queries as _read_p2_queries
    from casmi.spectra import SpectrumStore as _P2SpectrumStore

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    force_fp16 = bool(spec.get("force_fp16", True))
    if force_fp16 and torch.cuda.is_available():
        _p2_cfg_fp16()
        _p2_prec.amp_dtype = lambda _device=None: torch.float16
        _p2_prec.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        _p2_fc._can_flex_cascade = lambda _dev: False
        if hasattr(_p2_fc, "_can_flex_dag"):
            _p2_fc._can_flex_dag = lambda _dev: False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(False)

    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    slots_sh = pl.read_parquet(Path(spec["slots_path"]))
    base_sc_sh = np.load(Path(spec["base_scores_path"]), allow_pickle=False)
    u_mem_sh = np.load(Path(spec["u_member_scores_path"]), allow_pickle=False)
    c1_p = Path(spec["c1_df_path"]) if spec.get("c1_df_path") else None
    c1_sh = pl.read_parquet(c1_p) if (c1_p is not None and c1_p.is_file()) else None
    policy = Top25DisplacementConfig.from_dict(spec["policy"])
    artifacts = _deserialize_pass2_artifacts(spec["artifacts"])
    shard_qids = [int(q) for q in spec["shard_qids"]]
    p2_qdf = _read_p2_queries(check_unsealed(Path(spec["queries_path"]))).select(
        pl.col("qid").cast(pl.Int64), "spectra"
    )
    p2_qstore = _P2SpectrumStore(check_unsealed(Path(spec["query_store_dir"])))
    excl_g = {str(k)[:14] for k in spec.get("exclude_keys_global", [])} or None
    excl_pq = (
        {int(q): {str(k)[:14] for k in ks} for q, ks in spec.get("per_qid_exclude_keys", {}).items()}
        if spec.get("per_qid_exclude_keys")
        else None
    )
    fwd5_ce = load_ce_posteriors(Path(spec["fwd5_ce_path"])) if spec.get("fwd5_ce_path") else None
    fwd6_ce = load_ce_posteriors(Path(spec["fwd6_ce_path"])) if spec.get("fwd6_ce_path") else None
    p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    su_parts: list[pl.DataFrame] = []

    p2_df, _, km_out, tel = run_live_pass2_v14(
        slots=slots_sh,
        base_scores=base_sc_sh,
        u_member_scores=u_mem_sh,
        c1_df=c1_sh,
        policy=policy,
        queries_df=p2_qdf,
        query_store=p2_qstore,
        artifacts=artifacts,
        device=p2_dev,
        force_fp16=force_fp16,
        workers=int(spec.get("workers", 2)),
        exclude_keys_global=excl_g,
        per_qid_exclude_keys=excl_pq,
        active_qids=shard_qids,
        precomputed_gated_qids=shard_qids,
        fwd5_ce_posteriors=fwd5_ce or None,
        fwd6_ce_posteriors=fwd6_ce or None,
        slots_su29_out=su_parts,
    )
    p2_df.write_parquet(out_dir / "pass2_scored.parquet")
    if su_parts:
        pl.concat(su_parts, how="vertical_relaxed").write_parquet(out_dir / "slots_su29.parquet")
    (out_dir / "key_map.json").write_text(json.dumps(km_out), encoding="utf-8")
    receipt.write(out_dir / "pass2_shard_telemetry.json", tel)


def _load_v7_stage2_module(package_v7: Path):
    path = package_v7 / "kaggle/writer/v7_stage2_infer.py"
    if not path.is_file():
        path = Path(_REPO_ROOT) / "kaggle/writer/v7_stage2_infer.py"
    spec = importlib.util.spec_from_file_location("_v8_rel_stage2_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v8_rel_stage2_helpers"] = mod
    spec.loader.exec_module(mod)
    return mod


def prepare_v7fix_slots(
    slots_path: Path,
    ranked_path: Path,
    *,
    flags_path: Path | None = None,
    qids_filter: set[int] | None = None,
) -> pl.DataFrame:
    """Attach exact pre-writer ``s2``, ``formula``, ``pmi``, and ``hyp`` onto ``v7-fix`` ``slot_fill.parquet``."""
    slots = pl.read_parquet(check_unsealed(slots_path)).with_columns(pl.col("qid").cast(pl.Int64))
    assert_no_forbidden_features(slots.columns, context="serve-v7fix-slots")
    if qids_filter is not None:
        slots = slots.filter(pl.col("qid").is_in(sorted(qids_filter)))

    ranked_lf = pl.scan_parquet(check_unsealed(ranked_path)).with_columns(pl.col("qid").cast(pl.Int64))
    if qids_filter is not None:
        ranked_lf = ranked_lf.filter(pl.col("qid").is_in(sorted(qids_filter)))
    r_cols = ranked_lf.collect_schema().names()
    score_col = "score" if "score" in r_cols else ("stage2_score" if "stage2_score" in r_cols else "s2")

    if flags_path is not None and flags_path.is_file():
        served_formulas = (
            pl.read_parquet(check_unsealed(flags_path), columns=["qid", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
        )
    else:
        served_formulas = (
            ranked_lf.with_columns(pl.col(score_col).cast(pl.Float64).fill_nan(None).alias("__s_sort"))
            .group_by("qid")
            .agg(pl.col("formula").sort_by("__s_sort", "ik14", descending=[True, False], nulls_last=True).first())
            .collect()
        )

    listed_keys = slots.filter(~pl.col("written")).select(KEYS).lazy()
    listed_meta = (
        ranked_lf.select("qid", "ik14", "formula", pl.col(score_col).cast(pl.Float64).alias("s2"))
        .join(listed_keys, on=list(KEYS), how="semi")
        .collect(engine="streaming")
    )
    slots = _attach_served_formula_and_s2(slots, listed_meta, served_formulas)
    if "in_library" not in slots.columns:
        slots = slots.with_columns(in_library=pl.lit(False))
    return slots


def _resolve_effective_c1_corpus_dir(
    *,
    c1_ckpt: Path | None,
    c1_corpus_dir: Path | None,
    reference_root: Path | None,
    pinned_corpus_name: str | None,
    expected_structures_sha256: str | None = None,
    expected_spectra_meta_sha256: str | None = None,
    expected_spectra_store_sha256: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve C1 corpus directory fail-closed when C1 gating pins a dedicated corpus (e.g. `library_open_v2`).

    NEVER silently substitutes the Stage-A `reference_root` when a pinned C1 corpus is configured,
    and verifies the exact pinned `structures.parquet` + full 6-file `spectra_store/` SHA-256 digests!
    """
    if c1_ckpt is None:
        return c1_corpus_dir
    if pinned_corpus_name is not None:
        if c1_corpus_dir is None:
            raise ValueError(
                f"C1 gating configured for pinned corpus {pinned_corpus_name!r} requires explicit --c1-corpus-dir; "
                "refusing to silently substitute Stage-A reference_root"
            )
        p = check_unsealed(c1_corpus_dir)
        validate_c1_corpus_dir(
            p,
            expected_structures_sha256=expected_structures_sha256,
            expected_spectra_meta_sha256=expected_spectra_meta_sha256,
            expected_spectra_store_sha256=expected_spectra_store_sha256,
            pinned_corpus_name=pinned_corpus_name,
            verify_payload_hashes=True,
            context="serve_v8_on_v7fix:c1_corpus_dir",
        )
        return p
    return c1_corpus_dir or reference_root


def load_plugin_specs(spec_path: Path | None) -> list[EnginePlugin]:
    if spec_path is None:
        return []
    raw = json.loads(check_unsealed(spec_path).read_text())
    items = raw if isinstance(raw, list) else raw.get("plugins", [])
    out = []
    for item in items:
        out.append(
            EnginePlugin(
                name=str(item["name"]),
                paths=tuple(Path(p) for p in item["paths"]),
                column_map=dict(item["column_map"]),
                higher_is_better=bool(item.get("higher_is_better", True)),
                is_pure_physics=bool(item.get("is_pure_physics", True)),
                dedupe_strategy=str(item.get("dedupe_strategy", "first")),
                replace_existing=bool(item.get("replace_existing", False)),
            )
        )
    return out


def _run_live_engines(
    *,
    slots: pl.DataFrame,
    top_k: int,
    package_v7: Path,
    iso_pack: Path,
    query_store_dir: Path,
    out_scores_dir: Path,
    workers: int,
    force_fp16: bool,
    e2e_tta_mode: str | None,
    tc_tta: bool,
    fwd40_ckpt: Path | None,
    fwd45_ckpt: Path | None,
    fwd5_ckpt: Path | None,
    fwd5_latent_ce: bool = False,
    fwd6_ckpt: Path | None = None,
    e2e_v2_ckpt: Path | None = None,
    e2e_v2_tta_mode: str | None = "fast_v2_step_e3_nan",
    tc_v3_ckpt: Path | None = None,
    enable_e2e: bool = True,
    enable_tc: bool = True,
    prebuilt_pack: bool,
    drawings_path: Path | None,
    library_sidecar: Path | None,
    library_inputs: Path | None,
    library_topology: Path | None,
    reference_root: Path | None,
    hybrid_hits: Path | None,
    hybrid_queries: Path | None,
    full_queries_path: Path | None = None,
    e2e_max_candidates: int = 64,
    e2e_anchor: int = 16,
    resume_live: bool = False,
    enable_fwd40: bool = True,
    specuni_ckpts: list[Path] | None = None,
    specuni_tta: bool = False,
    specuni_chunk_k: int = 32,
    c1_ckpt: Path | None = None,
    c1_corpus_dir: Path | None = None,
    c1_gate_exact_eligible: bool = False,
    c1_gate_prob_thresh: float = 0.80,
    c1_min_peaks: int = 2,
    c1_pinned_corpus: str | None = None,
    c1_pinned_corpus_structures_sha256: str | None = None,
    c1_pinned_corpus_spectra_meta_sha256: str | None = None,
    c1_pinned_corpus_spectra_store_sha256: Mapping[str, str] | None = None,
    exclude_keys_global: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[list[EnginePlugin], dict]:
    """Run all requested live FP16/BF16 engines on the exact top-K union slate and return EnginePlugins + telemetry."""
    eff_c1_pinned = c1_pinned_corpus or ("library_open_v2" if c1_gate_exact_eligible else None)
    resolved_c1_root = _resolve_effective_c1_corpus_dir(
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=c1_corpus_dir,
        reference_root=reference_root,
        pinned_corpus_name=eff_c1_pinned,
        expected_structures_sha256=c1_pinned_corpus_structures_sha256,
        expected_spectra_meta_sha256=c1_pinned_corpus_spectra_meta_sha256,
        expected_spectra_store_sha256=c1_pinned_corpus_spectra_store_sha256,
    )
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    import casmi.device as precision
    import casmi.forward.cascade as fwd_cascade

    if not torch.cuda.is_available():
        raise RuntimeError("Live v8-release engine scoring requires CUDA")
    if force_fp16:
        from casmi.isoformer.kaggle_serve import configure_fp16

        configure_fp16()
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        fwd_cascade._can_flex_cascade = lambda _dev: False
        if hasattr(fwd_cascade, "_can_flex_dag"):
            fwd_cascade._can_flex_dag = lambda _dev: False

    from casmi.isoformer.fp_sidecar import build_fp_sidecar
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.library_data import LibrarySidecar
    from casmi.isoformer.library_live import build_live_library, hybrid_binding
    from casmi.isoformer.serve import score_packed
    from casmi.spectra import SpectrumStore

    if force_fp16:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(False)

    device = torch.device("cuda")
    amp_dtype = torch.float16 if force_fp16 else torch.bfloat16
    eng_cfg = json.loads((package_v7 / "engines.json").read_text())["engines"]
    out_scores_dir.mkdir(parents=True, exist_ok=True)

    t_slate = time.monotonic()
    slate_keys = select_top64_union(slots, k=top_k)
    listed_smiles = slots.filter(~pl.col("written")).select("qid", "ik14", "smiles", "formula").unique(["qid", "ik14"])
    slate_cands = slate_keys.join(listed_smiles, on=["qid", "ik14"], how="left", validate="1:1").sort("qid", "ik14")
    sel_qids = sorted(slate_cands["qid"].unique().to_list())
    telemetry: dict = {
        "precision": "fp16" if force_fp16 else "bf16",
        "top_k": top_k,
        "queries": len(sel_qids),
        "union_rows": slate_cands.height,
        "rows_per_query": round(slate_cands.height / max(1, len(sel_qids)), 2),
        "engines": {},
    }
    plugins: list[EnginePlugin] = []

    spectra_store = SpectrumStore(check_unsealed(query_store_dir))
    pack_queries = pl.read_parquet(check_unsealed(iso_pack / "queries.parquet"), columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).filter(pl.col("qid").is_in(sel_qids)).sort("qid")
    # Forward-TTA / Forward-v5 read ALL scans from full_queries_path (e.g. un-capped test/queries.parquet)
    # when provided, so capping extreme multi-scan bags in iso_pack for E2E never drops scans from Forward!
    if full_queries_path is not None and check_unsealed(full_queries_path).is_file():
        from casmi.queries import read_queries

        fwd_queries = (
            read_queries(check_unsealed(full_queries_path))
            .select(pl.col("qid").cast(pl.Int64), "spectra")
            .filter(pl.col("qid").is_in(sel_qids))
            .sort("qid")
        )
    else:
        fwd_queries = pack_queries
    q_to_spectra = {int(q): [int(x) for x in sp] for q, sp in fwd_queries.select("qid", "spectra").iter_rows()}

    # 1. Forward-TTA v1_fast on Forward-v4.0 (+ exact zero-FLOP bilat_log unmatched_sum!)
    if enable_fwd40:
        f40_path = check_unsealed(fwd40_ckpt) if fwd40_ckpt is not None else check_unsealed(package_v7 / eng_cfg["forward"]["bundle_relpath"])
        if not f40_path.is_file():
            raise FileNotFoundError(f"Forward-v4.0 checkpoint not found: {f40_path}")
        p40 = out_scores_dir / "forward_v4_0_tta.parquet"
        if resume_live and p40.is_file():
            rep40 = {"reused": True, "rows_scored": pl.read_parquet(p40).height}
        else:
            tta40, st40, unm40, rep40 = score_forward_tta_live(
                f40_path, slate_cands, q_to_spectra, spectra_store, device, amp_dtype, workers, with_bilat=True
            )
            slate_cands.select("qid", "ik14").with_columns(
                fwd40_tta_ll=pl.Series(tta40),
                fwd40_stock_ll=pl.Series(st40),
                fwd40_ll=pl.Series(st40),
                fwd40_unm_sum=pl.Series(unm40),
            ).write_parquet(p40)
        plugins.append(
            EnginePlugin(
                name="live_forward_v4_0_tta",
                paths=(p40,),
                column_map={
                    "fwd40_tta_ll": "fwd40_tta_ll",
                    "fwd40_stock_ll": "fwd40_stock_ll",
                    "fwd40_ll": "fwd40_ll",
                    "fwd40_unm_sum": "fwd40_unm_sum",
                },
            )
        )
        telemetry["engines"]["forward_v4_0_tta"] = rep40
        print(f"  [LIVE forward_v4_0_tta] {rep40}", flush=True)

    # 2. Optional Forward-TTA v1_fast on Forward-v4.5
    if fwd45_ckpt is not None:
        f45_path = check_unsealed(fwd45_ckpt)
        if not f45_path.is_file():
            raise FileNotFoundError(f"Forward-v4.5 checkpoint not found: {f45_path}")
        p45 = out_scores_dir / "forward_v4_5_tta.parquet"
        if resume_live and p45.is_file():
            rep45 = {"reused": True, "rows_scored": pl.read_parquet(p45).height}
        else:
            tta45, st45, _, rep45 = score_forward_tta_live(
                f45_path, slate_cands, q_to_spectra, spectra_store, device, amp_dtype, workers, with_bilat=False
            )
            slate_cands.select("qid", "ik14").with_columns(
                fwd45_tta_ll=pl.Series(tta45),
                fwd45_stock_ll=pl.Series(st45),
                fwd45_ll=pl.Series(st45),
            ).write_parquet(p45)
        plugins.append(
            EnginePlugin(
                name="live_forward_v4_5_tta",
                paths=(p45,),
                column_map={
                    "fwd45_tta_ll": "fwd45_tta_ll",
                    "fwd45_stock_ll": "fwd45_stock_ll",
                    "fwd45_ll": "fwd45_ll",
                },
            )
        )
        telemetry["engines"]["forward_v4_5_tta"] = rep45
        print(f"  [LIVE forward_v4_5_tta] {rep45}", flush=True)

    # 3. Optional Forward-v5-Physics (bilateral_ll or anchored Latent-CE, domain-blind!)
    if fwd5_ckpt is not None:
        f5_path = check_unsealed(fwd5_ckpt)
        if not f5_path.is_file():
            raise FileNotFoundError(f"Forward-v5 checkpoint not found: {f5_path}")
        p5 = out_scores_dir / "forward_v5.parquet"
        p5_ce = out_scores_dir / "fwd5_ce_posteriors.npz"
        if fwd5_latent_ce:
            if resume_live and p5.is_file() and p5_ce.is_file():
                rep5 = {"reused": True, "rows_scored": pl.read_parquet(p5).height, "with_latent_ce": True}
            else:
                ce_post_5: dict[int, np.ndarray] = {}
                lce5, st5, unm5, rep5 = score_forward_v5_tta_live(
                    f5_path,
                    slate_cands,
                    q_to_spectra,
                    spectra_store,
                    device,
                    amp_dtype,
                    workers,
                    with_ppm_tta=False,
                    with_latent_ce=True,
                    ce_posteriors_out=ce_post_5,
                    pair_budget=512_000,
                )
                save_ce_posteriors(p5_ce, ce_post_5)
                rep5["ce_posteriors_saved"] = len(ce_post_5)
                slate_cands.select("qid", "ik14").with_columns(
                    fwd5_lce_bilat=pl.Series(lce5),
                    fwd5_stock_bilat=pl.Series(st5),
                    fwd5_ll=pl.Series(st5),
                    fwd5_unm=pl.Series(unm5),
                ).write_parquet(p5)
            plugins.append(
                EnginePlugin(
                    name="live_forward_v5_lce",
                    paths=(p5,),
                    column_map={
                        "fwd5_lce_bilat": "fwd5_lce_bilat",
                        "fwd5_stock_bilat": "fwd5_stock_bilat",
                        "fwd5_ll": "fwd5_ll",
                    },
                )
            )
        else:
            if resume_live and p5.is_file():
                rep5 = {"reused": True, "rows_scored": pl.read_parquet(p5).height}
            else:
                ll5, rep5 = score_forward_v5_live(
                    f5_path, slate_cands, q_to_spectra, spectra_store, device, amp_dtype, workers
                )
                slate_cands.select("qid", "ik14").with_columns(fwd5_ll=pl.Series(ll5)).write_parquet(p5)
            plugins.append(EnginePlugin(name="live_forward_v5", paths=(p5,), column_map={"fwd5_ll": "fwd5_ll"}))
        telemetry["engines"]["forward_v5"] = rep5
        print(f"  [LIVE forward_v5] {rep5}", flush=True)

    # 3b. Optional Forward-v6b (9.61M scaled bilateral_ll + anchored Latent-CE, domain-blind!)
    if fwd6_ckpt is not None:
        f6_path = check_unsealed(fwd6_ckpt)
        if not f6_path.is_file():
            raise FileNotFoundError(f"Forward-v6b checkpoint not found: {f6_path}")
        p6 = out_scores_dir / "forward_v6.parquet"
        p6_ce = out_scores_dir / "fwd6_ce_posteriors.npz"
        if resume_live and p6.is_file() and p6_ce.is_file():
            rep6 = {"reused": True, "rows_scored": pl.read_parquet(p6).height, "with_latent_ce": True}
        else:
            ce_post_6: dict[int, np.ndarray] = {}
            lce6, st6, unm6, rep6 = score_forward_v5_tta_live(
                f6_path,
                slate_cands,
                q_to_spectra,
                spectra_store,
                device,
                amp_dtype,
                workers,
                with_ppm_tta=False,
                with_latent_ce=True,
                ce_posteriors_out=ce_post_6,
                pair_budget=512_000,
            )
            save_ce_posteriors(p6_ce, ce_post_6)
            rep6["ce_posteriors_saved"] = len(ce_post_6)
            slate_cands.select("qid", "ik14").with_columns(
                fwd6_lce_bilat=pl.Series(lce6),
                fwd6_stock_bilat=pl.Series(st6),
                fwd6_ll=pl.Series(st6),
                fwd6_unm=pl.Series(unm6),
            ).write_parquet(p6)
        plugins.append(
            EnginePlugin(
                name="live_forward_v6_lce",
                paths=(p6,),
                column_map={
                    "fwd6_lce_bilat": "fwd6_lce_bilat",
                    "fwd6_stock_bilat": "fwd6_stock_bilat",
                    "fwd6_ll": "fwd6_ll",
                },
            )
        )
        telemetry["engines"]["forward_v6"] = rep6
        print(f"  [LIVE forward_v6] {rep6}", flush=True)

    # 4. Pack materialization + shared FP sidecar + LibrarySidecar v3 for E2E/E2E-v2, TreeCross/TC-v3 & SpecUni
    need_e2e_any = enable_e2e or (e2e_v2_ckpt is not None)
    need_tc_any = enable_tc or (tc_v3_ckpt is not None)
    if need_e2e_any or need_tc_any or specuni_ckpts:
        t_prep = time.monotonic()
        table_all = pl.read_parquet(check_unsealed(iso_pack / "table.parquet"), columns=["qid", "ik14", "formula", "row", "ok"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        readable_cands = table_all.filter(pl.col("ok")).join(slate_keys, on=["qid", "ik14"], how="semi").sort("qid", "ik14")
        if readable_cands.height == 0:
            telemetry["pack_prep_s"] = round(time.monotonic() - t_prep, 2)
            telemetry["readable_rows"] = 0
            telemetry["max_width"] = 0
            telemetry["total_live_s"] = round(time.monotonic() - t_slate, 2)
            return plugins, telemetry
        max_w = int(readable_cands.group_by("qid").len()["len"].max())
        with TemporaryDirectory(prefix="v8rel-pack-", dir=out_scores_dir) as tmp:
            tmp_p = Path(tmp)
            slate_path = tmp_p / "slate.parquet"
            # Preserve iso_pack's native qid dtype for materialize_nominees / score_packed
            raw_qid_dtype = pl.read_parquet_schema(iso_pack / "table.parquet")["qid"]
            readable_cands.select(pl.col("qid").cast(raw_qid_dtype), "ik14").write_parquet(slate_path)

            if prebuilt_pack:
                mat_dir = iso_pack
                if drawings_path is None:
                    raise ValueError("--prebuilt-pack requires --drawings")
                drawings = pl.read_parquet(check_unsealed(drawings_path), columns=["row", "smiles"]).unique("row")
                mat_cands = readable_cands.join(drawings, on="row", how="left", validate="m:1").sort("qid", "ik14")
                n_packed = int(json.loads((mat_dir / "packed/packed.json").read_text())["molecules"])
            else:
                mat_dir = tmp_p / "materialized"
                stage2_mod = _load_v7_stage2_module(package_v7)
                stage2_mod._materialize_nominees_safe(
                    iso_pack,
                    mat_dir,
                    readable_cands.select(pl.col("qid").cast(raw_qid_dtype), "ik14"),
                    workers,
                    drawings=slate_cands.with_columns(pl.col("qid").cast(raw_qid_dtype)),
                )
                mat_tbl = pl.read_parquet(mat_dir / "table.parquet").with_columns(pl.col("qid").cast(pl.Int64))
                mat_cands = mat_tbl.join(
                    slate_cands.select("qid", "ik14", "smiles"), on=["qid", "ik14"], how="left", validate="1:1"
                ).sort("qid", "ik14")
                n_packed = int(mat_tbl["row"].max()) + 1 if mat_tbl.height else 0

            # Shared CountFP sidecar for E2E/E2E-v2 & TreeCross/TC-v3 (skipped when running SpecUni-only!)
            fp_dir: Path | None = None
            fp_sha = ""
            if need_e2e_any or need_tc_any:
                if prebuilt_pack and (iso_pack.parent / "fp/manifest.json").is_file():
                    fp_dir = iso_pack.parent / "fp"
                else:
                    fp_dir = tmp_p / "fp_sidecar"
                    uniq_mol = mat_cands.select("row", "smiles").unique("row").sort("row")
                    build_fp_sidecar(
                        fp_dir,
                        n_packed,
                        uniq_mol["row"].to_numpy(),
                        uniq_mol["smiles"].to_list(),
                        compute_missing=True,
                        workers=workers,
                        packed_header=mat_dir / "packed/packed.json",
                    )
                fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]

            # 4.0 Optional C1BagGraphMatcher v4 BEFORE live library build so `c1_gate_exact_eligible=True`
            # blocks unconfirmed same-formula library decoys (e.g. `enveda-180` proxy-lib flood) before
            # E2E / E2E-v2 / TreeCross read LibrarySidecar! Uses zero-RDKit `mat_dir/packed` directly.
            c1_confirmed_keys: set[tuple[int, str]] | None = None
            c1_root = resolved_c1_root
            if c1_ckpt is not None and c1_root is not None:
                pc1 = out_scores_dir / "c1_matcher_scores.parquet"
                if resume_live and pc1.is_file():
                    c1_df_live = pl.read_parquet(pc1)
                    rep_c1 = {"reused": True, "rows_scored": c1_df_live.height}
                else:
                    # Resolve canonical tautomer `metric_key` onto slots & mat_cands so `ik14 != key` (1.9%
                    # of `library_open_v2`) matches both C1 scoring and `PackedStore` graphs cleanly!
                    from casmi.v8_unify.replay import resolve_metric_keys as _res_c1_mk

                    c1_slots_in = slots
                    c1_mat_in = mat_cands
                    if "metric_key" not in c1_slots_in.columns and "smiles" in c1_slots_in.columns:
                        c1_km = _res_c1_mk(
                            c1_slots_in["smiles"].drop_nulls().unique().to_list(), {}, workers=workers
                        )
                        c1_slots_in = c1_slots_in.with_columns(
                            pl.Series(
                                "metric_key",
                                [c1_km.get(s, "") if s else "" for s in c1_slots_in["smiles"].to_list()],
                                dtype=pl.String,
                            )
                        )
                        if "metric_key" not in c1_mat_in.columns and "smiles" in c1_mat_in.columns:
                            c1_mat_in = c1_mat_in.with_columns(
                                pl.Series(
                                    "metric_key",
                                    [c1_km.get(s, "") if s else "" for s in c1_mat_in["smiles"].to_list()],
                                    dtype=pl.String,
                                )
                            )
                    _, c1_df_live, rep_c1 = score_c1_matcher_live(
                        check_unsealed(c1_ckpt),
                        c1_slots_in,
                        fwd_queries,
                        spectra_store,
                        check_unsealed(c1_root),
                        device,
                        prob_thresh=c1_gate_prob_thresh,
                        weight=0.0,
                        min_peaks=c1_min_peaks,
                        use_fp16=force_fp16,
                        exclude_keys=exclude_keys_global,
                        per_qid_exclude_keys=per_qid_exclude_keys,
                        packed_dir=mat_dir / "packed",
                        mat_slate=c1_mat_in,
                        allow_zero_weight=True,
                    )
                    c1_df_live.write_parquet(pc1)
                    gc.collect()
                    torch.cuda.empty_cache()
                if c1_gate_exact_eligible:
                    c1_confirmed_keys = set()
                    if not c1_df_live.is_empty():
                        id_c1 = "qid" if "qid" in c1_df_live.columns else "bag_id"
                        k_c1 = "key" if "key" in c1_df_live.columns else ("metric_key" if "metric_key" in c1_df_live.columns else "ik14")
                        nm_c1 = "c1_max_n_matched" if "c1_max_n_matched" in c1_df_live.columns else (
                            "c1_n_match" if "c1_n_match" in c1_df_live.columns else None
                        )
                        cond_c1 = pl.col("c1_prob") >= float(c1_gate_prob_thresh)
                        if nm_c1 is not None:
                            cond_c1 = cond_c1 & (pl.col(nm_c1) >= int(c1_min_peaks))
                        conf = c1_df_live.filter(cond_c1)
                        for bv, kv in conf.select(id_c1, k_c1).iter_rows():
                            c1_confirmed_keys.add((int(bv), str(kv)))
                    rep_c1["c1_gate_exact_eligible"] = True
                    rep_c1["c1_confirmed_pairs"] = len(c1_confirmed_keys)
                telemetry["engines"]["c1_matcher"] = rep_c1
                print(f"  [LIVE c1_matcher] {rep_c1}", flush=True)

            # Shared LibrarySidecar v3 + topology companion (+ anchored <=64 E2E chunking for 15 GiB T4 safety!)
            lib_opts: dict = {}
            tc_lib_paths: tuple[Path, Path] | None = None
            e2e_slate_path = slate_path
            e2e_max_w = max_w
            use_live_lib = (
                library_sidecar is None
                and reference_root is not None
                and hybrid_hits is not None
                and hybrid_queries is not None
            )
            h_manifest: Path | None = None
            ref_r = h_hits = h_q = None
            if use_live_lib:
                assert reference_root is not None and hybrid_hits is not None and hybrid_queries is not None
                ref_r = check_unsealed(reference_root)
                h_hits = check_unsealed(hybrid_hits)
                h_q = check_unsealed(hybrid_queries)
                h_manifest = tmp_p / "hybrid_manifest.json"
                receipt.write(h_manifest, hybrid_binding(query_store_dir, ref_r / "spectra_store", h_hits, h_q))

            def _build_chunk_live_lib(chunk_slate_p: Path, out_lib_dir: Path) -> dict:
                assert ref_r is not None and h_hits is not None and h_q is not None and h_manifest is not None
                opts, lib_rep = build_live_library(
                    mat_dir,
                    chunk_slate_p,
                    slate_cands.with_columns(pl.col("qid").cast(raw_qid_dtype)),
                    query_store_dir,
                    ref_r,
                    h_hits,
                    h_q,
                    out_lib_dir,
                    workers,
                    hybrid_manifest=h_manifest,
                    donor_width=25,
                    c1_confirmed_keys=c1_confirmed_keys,
                    require_c1_gate=bool(c1_gate_exact_eligible),
                    exclude_keys=exclude_keys_global,
                    per_qid_exclude_keys=per_qid_exclude_keys,
                )
                v3_sha, topo_sha = upgrade_live_library_to_v3(
                    opts["library_sidecar"], opts["library_inputs"], workers
                )
                opts["library_sha"] = v3_sha
                opts["library_topology_sha"] = topo_sha
                telemetry.setdefault("live_library", []).append(lib_rep)
                return opts

            if library_sidecar is not None and library_inputs is not None:
                lib_sc = check_unsealed(library_sidecar)
                lib_in = check_unsealed(library_inputs)
                lib_view = tmp_p / "lib_view"
                lib_view.mkdir(parents=True, exist_ok=True)
                for item in lib_sc.iterdir():
                    if item.name != "topology":
                        (lib_view / item.name).symlink_to(item.resolve())
                topo_src = check_unsealed(library_topology) if library_topology is not None else (lib_sc / "topology")
                if topo_src.exists():
                    (lib_view / "topology").symlink_to(topo_src.resolve())
                lib_opts = {
                    "library_sidecar": lib_view,
                    "library_inputs": lib_in,
                    "library_sha": receipt.file_digest(lib_view / "manifest.json")["sha256"],
                }
                if (lib_view / "topology/manifest.json").is_file():
                    lib_opts["library_topology_sha"] = receipt.file_digest(lib_view / "topology/manifest.json")["sha256"]
                tc_lib_paths = (lib_view, lib_in)
                # Prebuilt sidecars require exact roster & rank order matching library_inputs/lists_s3.parquet
                lists_s3 = lib_in / "lists_s3.parquet"
                if prebuilt_pack and lists_s3.is_file():
                    ls3 = (
                        pl.read_parquet(lists_s3, columns=["qid", "ik14", "rank"])
                        .with_columns(pl.col("qid").cast(pl.Int64))
                        .filter(pl.col("qid").is_in(sel_qids))
                        .sort(["qid", "rank"])
                    )
                    e2e_slate_path = tmp_p / "e2e_slate_prebuilt.parquet"
                    ls3.select(pl.col("qid").cast(raw_qid_dtype), "ik14").write_parquet(e2e_slate_path)
                    e2e_max_w = int(ls3.group_by("qid").len()["len"].max()) if ls3.height else 1

            # Build anchored candidate chunks (<= e2e_max_candidates) when scoring live without a fixed prebuilt sidecar
            e2e_chunks: list[pl.DataFrame] | None = None
            if need_e2e_any and library_sidecar is None and e2e_max_candidates > 0:
                slot_ord = (
                    slots.filter(~pl.col("written"))
                    .select("qid", "ik14", "release", "s2")
                    .unique(["qid", "ik14"])
                )
                readable_ordered = readable_cands.select("qid", "ik14").join(
                    slot_ord, on=["qid", "ik14"], how="left", validate="1:1"
                )
                e2e_chunks = chunk_e2e_slate(
                    readable_ordered,
                    max_chunk=e2e_max_candidates,
                    anchor=min(e2e_anchor, max(0, e2e_max_candidates - 1)),
                )
                # If single chunk covers all rows (max_w <= e2e_max_candidates), build one shared live_library
                if len(e2e_chunks) == 1:
                    e2e_slate_path = tmp_p / "e2e_slate_c0.parquet"
                    e2e_chunks[0].select(pl.col("qid").cast(raw_qid_dtype), "ik14").write_parquet(e2e_slate_path)
                    e2e_max_w = int(e2e_chunks[0].group_by("qid").len()["len"].max()) if e2e_chunks[0].height else 1
                    if use_live_lib:
                        lib_opts = _build_chunk_live_lib(e2e_slate_path, tmp_p / "live_library")
                        tc_lib_paths = (lib_opts["library_sidecar"], lib_opts["library_inputs"])
                    e2e_chunks = None
            elif use_live_lib:
                lib_opts = _build_chunk_live_lib(slate_path, tmp_p / "live_library")
                tc_lib_paths = (lib_opts["library_sidecar"], lib_opts["library_inputs"])

            telemetry["pack_prep_s"] = round(time.monotonic() - t_prep, 2)
            telemetry["readable_rows"] = mat_cands.height
            telemetry["max_width"] = max_w

            e2e_chunk_specs: list[tuple[Path, int, dict]] | None = None

            def _ensure_e2e_chunk_specs() -> list[tuple[Path, int, dict]]:
                nonlocal e2e_chunk_specs
                if e2e_chunk_specs is None:
                    assert e2e_chunks is not None
                    specs_built: list[tuple[Path, int, dict]] = []
                    for ci, cdf in enumerate(e2e_chunks):
                        c_slate_p = tmp_p / f"e2e_slate_c{ci}.parquet"
                        cdf.select(pl.col("qid").cast(raw_qid_dtype), "ik14").write_parquet(c_slate_p)
                        c_max_w = int(cdf.group_by("qid").len()["len"].max()) if cdf.height else 1
                        c_lib_opts = (
                            _build_chunk_live_lib(c_slate_p, tmp_p / f"live_library_c{ci}")
                            if use_live_lib
                            else {}
                        )
                        specs_built.append((c_slate_p, c_max_w, c_lib_opts))
                    e2e_chunk_specs = specs_built
                return e2e_chunk_specs

            # 4a. Live E2E-TTA (`prod_v1` / `fast_v1` / stock) — strictly <= e2e_max_candidates per unit!
            if enable_e2e:
                if not (mat_dir / "edges.npz").is_file():
                    raise FileNotFoundError(f"E2E-TTA enabled but edges.npz missing in {mat_dir}")
                pe2e = out_scores_dir / "e2e_tta.parquet"
                if resume_live and pe2e.is_file():
                    telemetry["engines"]["e2e_tta"] = {"reused": True, "rows_scored": pl.read_parquet(pe2e).height}
                else:
                    if force_fp16:
                        configure_fp16()
                    if e2e_chunks is not None:
                        chunk_dfs: list[pl.DataFrame] = []
                        total_e2e_wall = 0.0
                        peak_e2e_res = 0
                        total_e2e_scored = 0
                        for ci, (c_slate_p, c_max_w, c_lib_opts) in enumerate(_ensure_e2e_chunk_specs()):
                            c_raw_p = tmp_p / f"e2e_raw_c{ci}.parquet"
                            rep_c = score_packed(
                                package_v7 / eng_cfg["e2e"]["bundle_relpath"],
                                mat_dir,
                                c_raw_p,
                                slate=c_slate_p,
                                backbone=package_v7 / eng_cfg["e2e_backbone"]["bundle_relpath"],
                                backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                                allow_tuned_backbone=True,
                                p_max_eval=256,
                                max_candidates=c_max_w,
                                max_units=1,
                                workers=workers,
                                compile_iso=False,
                                graph_backbone=False,
                                fp_sidecar=fp_dir,
                                fp_sidecar_sha=fp_sha,
                                also_norag=False,
                                tta_mode=e2e_tta_mode,
                                **c_lib_opts,
                            )
                            c_out = pl.read_parquet(c_raw_p).with_columns(pl.col("qid").cast(pl.Int64))
                            chunk_dfs.append(c_out)
                            total_e2e_wall += float(rep_c["wall_s"])
                            peak_e2e_res = max(peak_e2e_res, int(rep_c["reserved_bytes"]))
                            total_e2e_scored += c_out.height
                            gc.collect()
                            torch.cuda.empty_cache()
                        eraw = merge_chunked_e2e_scores(chunk_dfs, score_col="score", absent_col="p_absent")
                        rep_e2e = {
                            "wall_s": total_e2e_wall,
                            "reserved_bytes": peak_e2e_res,
                            "chunks": len(e2e_chunks),
                            "chunk_max_candidates": e2e_max_candidates,
                            "chunk_rows_total": total_e2e_scored,
                        }
                    else:
                        e2e_raw_p = tmp_p / "e2e_raw.parquet"
                        rep_e2e = score_packed(
                            package_v7 / eng_cfg["e2e"]["bundle_relpath"],
                            mat_dir,
                            e2e_raw_p,
                            slate=e2e_slate_path,
                            backbone=package_v7 / eng_cfg["e2e_backbone"]["bundle_relpath"],
                            backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                            allow_tuned_backbone=True,
                            p_max_eval=256,
                            max_candidates=e2e_max_w,
                            max_units=1,
                            workers=workers,
                            compile_iso=False,
                            graph_backbone=False,
                            fp_sidecar=fp_dir,
                            fp_sidecar_sha=fp_sha,
                            also_norag=False,
                            tta_mode=e2e_tta_mode,
                            **lib_opts,
                        )
                        eraw = pl.read_parquet(e2e_raw_p).with_columns(pl.col("qid").cast(pl.Int64))
                    # Restrict to exact top-K union slate for clean serving parity
                    eraw_top = eraw.join(slate_keys, on=["qid", "ik14"], how="semi")
                    ecols = [
                        "qid",
                        "ik14",
                        pl.col("score").cast(pl.Float64).alias("e2e_score"),
                    ]
                    if "p_absent" in eraw_top.columns:
                        ecols.append(pl.col("p_absent").cast(pl.Float64).alias("e2e_p_absent"))
                    eraw_top.select(ecols).write_parquet(pe2e)
                    telemetry["engines"]["e2e_tta"] = {
                        "wall_s": round(float(rep_e2e["wall_s"]), 2),
                        "peak_vram_gib": round(float(rep_e2e["reserved_bytes"]) / 2**30, 3),
                        "rows_scored": eraw.height,
                        "union_rows_kept": eraw_top.height,
                        "tta_mode": e2e_tta_mode,
                        "chunks": int(rep_e2e.get("chunks", 1)),
                        "e2e_max_candidates": int(e2e_max_candidates),
                    }
                    if force_fp16:
                        torch.use_deterministic_algorithms(False)
                    gc.collect()
                    torch.cuda.empty_cache()
                plugins.append(
                    EnginePlugin(
                        name="live_e2e_tta",
                        paths=(pe2e,),
                        column_map={"e2e_score": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                    )
                )
                print(f"  [LIVE e2e_tta] {telemetry['engines']['e2e_tta']}", flush=True)

            # 4a-2. Optional Live E2E-v2 stepped-CE (clean data/corpus RAG; emits ONLY `e2e_v2_score`, preserving `e2e_p_absent`!)
            if e2e_v2_ckpt is not None:
                e2e_v2_path = check_unsealed(e2e_v2_ckpt)
                if not e2e_v2_path.is_file():
                    raise FileNotFoundError(f"E2E-v2 checkpoint not found: {e2e_v2_path}")
                if not (mat_dir / "edges.npz").is_file():
                    raise FileNotFoundError(f"E2E-v2 enabled but edges.npz missing in {mat_dir}")
                pe2e2 = out_scores_dir / "e2e_v2.parquet"
                if resume_live and pe2e2.is_file():
                    telemetry["engines"]["e2e_v2"] = {"reused": True, "rows_scored": pl.read_parquet(pe2e2).height}
                else:
                    if force_fp16:
                        configure_fp16()
                    if e2e_chunks is not None:
                        chunk_dfs_v2: list[pl.DataFrame] = []
                        total_v2_wall = 0.0
                        peak_v2_res = 0
                        total_v2_scored = 0
                        for ci, (c_slate_p, c_max_w, c_lib_opts) in enumerate(_ensure_e2e_chunk_specs()):
                            c_raw_p = tmp_p / f"e2e_v2_raw_c{ci}.parquet"
                            rep_c = score_packed(
                                e2e_v2_path,
                                mat_dir,
                                c_raw_p,
                                slate=c_slate_p,
                                backbone=package_v7 / eng_cfg["e2e_backbone"]["bundle_relpath"],
                                backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                                allow_tuned_backbone=True,
                                p_max_eval=256,
                                max_candidates=c_max_w,
                                max_units=1,
                                workers=workers,
                                compile_iso=False,
                                graph_backbone=False,
                                fp_sidecar=fp_dir,
                                fp_sidecar_sha=fp_sha,
                                also_norag=False,
                                tta_mode=e2e_v2_tta_mode,
                                **c_lib_opts,
                            )
                            c_out = pl.read_parquet(c_raw_p).with_columns(pl.col("qid").cast(pl.Int64))
                            chunk_dfs_v2.append(c_out)
                            total_v2_wall += float(rep_c["wall_s"])
                            peak_v2_res = max(peak_v2_res, int(rep_c["reserved_bytes"]))
                            total_v2_scored += c_out.height
                            gc.collect()
                            torch.cuda.empty_cache()
                        eraw2 = merge_chunked_e2e_scores(chunk_dfs_v2, score_col="score", absent_col=None)
                        rep_e2e2 = {
                            "wall_s": total_v2_wall,
                            "reserved_bytes": peak_v2_res,
                            "chunks": len(e2e_chunks),
                            "chunk_max_candidates": e2e_max_candidates,
                            "chunk_rows_total": total_v2_scored,
                        }
                    else:
                        e2e2_raw_p = tmp_p / "e2e_v2_raw.parquet"
                        rep_e2e2 = score_packed(
                            e2e_v2_path,
                            mat_dir,
                            e2e2_raw_p,
                            slate=e2e_slate_path,
                            backbone=package_v7 / eng_cfg["e2e_backbone"]["bundle_relpath"],
                            backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                            allow_tuned_backbone=True,
                            p_max_eval=256,
                            max_candidates=e2e_max_w,
                            max_units=1,
                            workers=workers,
                            compile_iso=False,
                            graph_backbone=False,
                            fp_sidecar=fp_dir,
                            fp_sidecar_sha=fp_sha,
                            also_norag=False,
                            tta_mode=e2e_v2_tta_mode,
                            **lib_opts,
                        )
                        eraw2 = pl.read_parquet(e2e2_raw_p).with_columns(pl.col("qid").cast(pl.Int64))
                    eraw2_top = eraw2.join(slate_keys, on=["qid", "ik14"], how="semi")
                    eraw2_top.select(
                        "qid",
                        "ik14",
                        pl.col("score").cast(pl.Float64).alias("e2e_v2_score"),
                    ).write_parquet(pe2e2)
                    telemetry["engines"]["e2e_v2"] = {
                        "wall_s": round(float(rep_e2e2["wall_s"]), 2),
                        "peak_vram_gib": round(float(rep_e2e2["reserved_bytes"]) / 2**30, 3),
                        "rows_scored": eraw2.height,
                        "union_rows_kept": eraw2_top.height,
                        "tta_mode": e2e_v2_tta_mode,
                        "chunks": int(rep_e2e2.get("chunks", 1)),
                        "e2e_max_candidates": int(e2e_max_candidates),
                    }
                    if force_fp16:
                        torch.use_deterministic_algorithms(False)
                    gc.collect()
                    torch.cuda.empty_cache()
                plugins.append(
                    EnginePlugin(
                        name="live_e2e_v2",
                        paths=(pe2e2,),
                        column_map={"e2e_v2_score": "e2e_v2_score"},
                    )
                )
                print(f"  [LIVE e2e_v2] {telemetry['engines']['e2e_v2']}", flush=True)

            # 4b. Live TreeCross-TTA (or stock) — open LibrarySidecar lazily after E2E releases VRAM!
            if enable_tc:
                if tc_lib_paths is None and use_live_lib:
                    tc_opts = _build_chunk_live_lib(slate_path, tmp_p / "live_library_tc")
                    tc_lib_paths = (tc_opts["library_sidecar"], tc_opts["library_inputs"])
                tc_sidecar = (
                    LibrarySidecar.open(
                        tc_lib_paths[0], tc_lib_paths[1], mat_dir / "spectra", mat_dir / "packed",
                        donor_readout=True, flash_analog=True, topology=False,
                    )
                    if tc_lib_paths is not None
                    else None
                )
                tc_norag, tc_rag, tc_bi, rep_tc = score_treecross_tta_live(
                    package_v7 / eng_cfg["treecross"]["bundle_relpath"],
                    mat_dir / "packed",
                    mat_dir / "spectra",
                    fp_dir,
                    query_store_dir / "adducts.txt",
                    mat_cands.select("qid", "ik14", "formula", "row"),
                    pack_queries,
                    tc_sidecar,
                    device,
                    tta_enabled=tc_tta,
                )
                ptc = out_scores_dir / "treecross_tta.parquet"
                mat_cands.select("qid", "ik14").with_columns(
                    tc_rag=pl.Series(tc_rag),
                    tc_norag=pl.Series(tc_norag),
                    tc_bi=pl.Series(tc_bi),
                ).write_parquet(ptc)
                plugins.append(
                    EnginePlugin(
                        name="live_treecross_tta",
                        paths=(ptc,),
                        column_map={"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
                    )
                )
                telemetry["engines"]["treecross_tta"] = rep_tc
                print(f"  [LIVE treecross_tta] {rep_tc}", flush=True)
                del tc_sidecar
                gc.collect()
                torch.cuda.empty_cache()

            # 4b-2. Optional Live TreeCross-v3 NoRAG (100% library-free, zero RAG decoy risk!)
            if tc_v3_ckpt is not None:
                tcv3_path = check_unsealed(tc_v3_ckpt)
                if not tcv3_path.is_file():
                    raise FileNotFoundError(f"TreeCross-v3 checkpoint not found: {tcv3_path}")
                ptc3 = out_scores_dir / "treecross_v3.parquet"
                if resume_live and ptc3.is_file():
                    rep_tc3 = {"reused": True, "rows_scored": pl.read_parquet(ptc3).height}
                else:
                    tc3_norag, _, _, rep_tc3 = score_treecross_tta_live(
                        tcv3_path,
                        mat_dir / "packed",
                        mat_dir / "spectra",
                        fp_dir,
                        query_store_dir / "adducts.txt",
                        mat_cands.select("qid", "ik14", "formula", "row"),
                        pack_queries,
                        None,
                        device,
                        tta_enabled=False,
                    )
                    mat_cands.select("qid", "ik14").with_columns(
                        tc_v3_norag=pl.Series(tc3_norag),
                    ).write_parquet(ptc3)
                    gc.collect()
                    torch.cuda.empty_cache()
                plugins.append(
                    EnginePlugin(
                        name="live_treecross_v3",
                        paths=(ptc3,),
                        column_map={"tc_v3_norag": "tc_v3_norag"},
                    )
                )
                telemetry["engines"]["treecross_v3"] = rep_tc3
                print(f"  [LIVE treecross_v3] {rep_tc3}", flush=True)

            # 4c. Live SpecUni v2/v3 (FP16, K_chunk=32, <= 5 GiB VRAM, shared LibrarySidecar v3)
            if specuni_ckpts:
                psu = out_scores_dir / "specuni.parquet"
                if resume_live and psu.is_file():
                    rep_su = {"reused": True, "rows_scored": pl.read_parquet(psu).height}
                else:
                    if tc_lib_paths is None and use_live_lib:
                        su_opts = _build_chunk_live_lib(slate_path, tmp_p / "live_library_specuni")
                        tc_lib_paths = (su_opts["library_sidecar"], su_opts["library_inputs"])
                    su_sidecar = (
                        LibrarySidecar.open(
                            tc_lib_paths[0], tc_lib_paths[1], mat_dir / "spectra", mat_dir / "packed",
                            donor_readout=True, flash_analog=True, topology=False,
                        )
                        if tc_lib_paths is not None
                        else None
                    )
                    try:
                        su_sc, su_nr, su_fw, su_pa, rep_su = score_specuni_live(
                            specuni_ckpts,
                            mat_dir / "packed",
                            mat_dir / "spectra",
                            mat_cands.select("qid", "ik14", "formula", "row"),
                            pack_queries,
                            su_sidecar,
                            device,
                            id_col="qid",
                            chunk_k=specuni_chunk_k,
                            use_tta=specuni_tta,
                        )
                    finally:
                        del su_sidecar
                        gc.collect()
                        torch.cuda.empty_cache()
                    mat_cands.select("qid", "ik14").with_columns(
                        specuni_score=pl.Series(su_sc),
                        specuni_norag=pl.Series(su_nr),
                        specuni_fwd=pl.Series(su_fw),
                        specuni_p_absent=pl.Series(su_pa),
                    ).write_parquet(psu)
                plugins.append(
                    EnginePlugin(
                        name="live_specuni",
                        paths=(psu,),
                        column_map={
                            "specuni_score": "specuni_score",
                            "specuni_norag": "specuni_norag",
                            "specuni_fwd": "specuni_fwd",
                            "specuni_p_absent": "specuni_p_absent",
                        },
                    )
                )
                telemetry["engines"]["specuni"] = rep_su
                print(f"  [LIVE specuni] {rep_su}", flush=True)

    telemetry["total_live_s"] = round(time.monotonic() - t_slate, 2)
    return plugins, telemetry


def run_v8_on_v7fix(
    *,
    slots_path: Path,
    ranked_path: Path,
    bundle_json: Path,
    out_dir: Path,
    flags_path: Path | None = None,
    slot_fill_weights_path: Path | None = None,
    arm: str = "arm2",
    top_k: int = 64,
    workers: int = 4,
    extra_plugins: list[EnginePlugin] | None = None,
    live_engines: bool = False,
    package_v7: Path | None = None,
    iso_pack: Path | None = None,
    query_store_dir: Path | None = None,
    force_fp16: bool = True,
    e2e_tta_mode: str | None = "prod_v1",
    tc_tta: bool = True,
    fwd40_ckpt: Path | None = None,
    fwd45_ckpt: Path | None = None,
    fwd5_ckpt: Path | None = None,
    fwd5_latent_ce: bool = False,
    fwd6_ckpt: Path | None = None,
    e2e_v2_ckpt: Path | None = None,
    e2e_v2_tta_mode: str | None = "fast_v2_step_e3_nan",
    tc_v3_ckpt: Path | None = None,
    enable_e2e: bool = True,
    enable_tc: bool = True,
    prebuilt_pack: bool = False,
    drawings_path: Path | None = None,
    library_sidecar: Path | None = None,
    library_inputs: Path | None = None,
    library_topology: Path | None = None,
    reference_root: Path | None = None,
    hybrid_hits: Path | None = None,
    hybrid_queries: Path | None = None,
    queries_path: Path | None = None,
    sample_path: Path | None = None,
    e2e_max_candidates: int = 64,
    e2e_anchor: int = 16,
    qids_filter: set[int] | None = None,
    resume_live: bool = False,
    enable_fwd40: bool = True,
    specuni_ckpts: list[Path] | None = None,
    specuni_tta: bool = False,
    specuni_chunk_k: int = 32,
    c1_ckpt: Path | None = None,
    c1_corpus_dir: Path | None = None,
    c1_prob_thresh: float = 0.80,
    c1_weight: float = 35.0,
    c1_min_peaks: int = 2,
    c1_gate_exact_eligible: bool = False,
    c1_scores_paths: list[Path] | None = None,
    pass2_artifacts: LivePass2Artifacts | None = None,
    pass2_cands_parquet: Path | None = None,
    exclude_keys_global: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
    fwd5_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    fwd6_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    pass2_devices: Sequence[str] | None = None,
    strict_required_engines: bool = True,
) -> dict:
    """Execute the complete `v8-release` decision stage on top of `v7-fix`."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_p = check_unsealed(bundle_json)
    bundle_sha256 = hashlib.sha256(bundle_p.read_bytes()).hexdigest()
    bundle: UnifiedBundle = load_bundle(bundle_p)
    sf_path = slot_fill_weights_path
    if sf_path is None:
        sf_path = Path(_REPO_ROOT) / "data" / bundle.slot_fill_weights_rel
    sf_weights = slotfill.Weights.load(check_unsealed(sf_path))

    with usage.Scope() as scope:
        slots = prepare_v7fix_slots(slots_path, ranked_path, flags_path=flags_path, qids_filter=qids_filter)
        all_plugins: list[EnginePlugin] = []
        live_telemetry: dict = {}
        policy: Top25DisplacementConfig | None = (
            bundle.displacement_policy
            if isinstance(bundle.displacement_policy, Top25DisplacementConfig)
            else None
        )
        # Fail-closed C1 exact-donor gate: whenever CLI OR policy enables C1 gating, keep require_c1_gate=True
        # even if c1_ckpt is absent so missing confirmations NEVER restore legacy exact_eligible!
        eff_c1_gate = bool(
            c1_gate_exact_eligible
            or (policy is not None and policy.enabled and policy.c1_enabled and policy.c1_gate_exact_eligible)
        )
        eff_c1_gate_prob = float(
            policy.c1_gate_exact_prob
            if (policy is not None and policy.enabled and policy.c1_enabled)
            else c1_prob_thresh
        )
        eff_c1_min_peaks = int(
            policy.c1_min_peaks
            if (policy is not None and policy.enabled and policy.c1_enabled)
            else c1_min_peaks
        )
        bundle_dict_for_c1 = bundle.to_dict()
        eff_c1_pinned_corpus = resolve_pinned_c1_corpus_name(
            bundle_dict_for_c1,
            c1_gate_exact_eligible=eff_c1_gate,
        )
        eff_c1_pinned_sha = (
            resolve_pinned_c1_corpus_structures_sha256(
                bundle_dict_for_c1,
                c1_gate_exact_eligible=eff_c1_gate,
                pinned_corpus_name=eff_c1_pinned_corpus,
                context="serve_v8_on_v7fix:c1_corpus_dir",
            )
            if eff_c1_pinned_corpus is not None
            else None
        )
        eff_c1_pinned_meta_sha = (
            resolve_pinned_c1_corpus_spectra_meta_sha256(
                bundle_dict_for_c1,
                c1_gate_exact_eligible=eff_c1_gate,
                pinned_corpus_name=eff_c1_pinned_corpus,
                context="serve_v8_on_v7fix:c1_corpus_dir",
            )
            if eff_c1_pinned_corpus is not None
            else None
        )
        eff_c1_pinned_store_sha = (
            resolve_pinned_c1_corpus_spectra_store_sha256(
                bundle_dict_for_c1,
                c1_gate_exact_eligible=eff_c1_gate,
                pinned_corpus_name=eff_c1_pinned_corpus,
                context="serve_v8_on_v7fix:c1_corpus_dir",
            )
            if eff_c1_pinned_corpus is not None
            else None
        )
        # Fail fast if C1 gating requires a pinned corpus and `--c1-corpus-dir` is omitted/missing or wrong digest!
        if c1_ckpt is not None and not c1_scores_paths and not (out_dir / "live_scores/c1_matcher_scores.parquet").is_file():
            resolved_c1_root_top = _resolve_effective_c1_corpus_dir(
                c1_ckpt=c1_ckpt,
                c1_corpus_dir=c1_corpus_dir,
                reference_root=reference_root,
                pinned_corpus_name=eff_c1_pinned_corpus,
                expected_structures_sha256=eff_c1_pinned_sha,
                expected_spectra_meta_sha256=eff_c1_pinned_meta_sha,
                expected_spectra_store_sha256=eff_c1_pinned_store_sha,
            )
        else:
            resolved_c1_root_top = c1_corpus_dir or reference_root
        if live_engines:
            if package_v7 is None or iso_pack is None or query_store_dir is None:
                raise ValueError("--live-engines requires --package-v7, --iso-pack, and --query-store")
            live_plugins, live_telemetry = _run_live_engines(
                slots=slots,
                top_k=top_k,
                package_v7=package_v7,
                iso_pack=iso_pack,
                query_store_dir=query_store_dir,
                out_scores_dir=out_dir / "live_scores",
                workers=workers,
                force_fp16=force_fp16,
                e2e_tta_mode=e2e_tta_mode,
                tc_tta=tc_tta,
                fwd40_ckpt=fwd40_ckpt,
                fwd45_ckpt=fwd45_ckpt,
                fwd5_ckpt=fwd5_ckpt,
                fwd5_latent_ce=fwd5_latent_ce,
                fwd6_ckpt=fwd6_ckpt,
                e2e_v2_ckpt=e2e_v2_ckpt,
                e2e_v2_tta_mode=e2e_v2_tta_mode,
                tc_v3_ckpt=tc_v3_ckpt,
                enable_e2e=enable_e2e,
                enable_tc=enable_tc,
                prebuilt_pack=prebuilt_pack,
                drawings_path=drawings_path,
                library_sidecar=library_sidecar,
                library_inputs=library_inputs,
                library_topology=library_topology,
                reference_root=reference_root,
                hybrid_hits=hybrid_hits,
                hybrid_queries=hybrid_queries,
                full_queries_path=queries_path,
                e2e_max_candidates=e2e_max_candidates,
                e2e_anchor=e2e_anchor,
                resume_live=resume_live,
                enable_fwd40=enable_fwd40,
                specuni_ckpts=specuni_ckpts,
                specuni_tta=specuni_tta,
                specuni_chunk_k=specuni_chunk_k,
                c1_ckpt=c1_ckpt,
                c1_corpus_dir=c1_corpus_dir,
                c1_gate_exact_eligible=eff_c1_gate,
                c1_gate_prob_thresh=eff_c1_gate_prob,
                c1_min_peaks=eff_c1_min_peaks,
                c1_pinned_corpus=eff_c1_pinned_corpus,
                c1_pinned_corpus_structures_sha256=eff_c1_pinned_sha,
                c1_pinned_corpus_spectra_meta_sha256=eff_c1_pinned_meta_sha,
                c1_pinned_corpus_spectra_store_sha256=eff_c1_pinned_store_sha,
                exclude_keys_global=exclude_keys_global,
                per_qid_exclude_keys=per_qid_exclude_keys,
            )
            all_plugins.extend(live_plugins)
        if extra_plugins:
            all_plugins.extend(extra_plugins)
        if all_plugins:
            slots, attached = apply_plugins(slots, all_plugins)
        else:
            attached = []
        assert_no_forbidden_features(slots.columns, context="serve-v8-final-slots")
        if strict_required_engines:
            validate_required_physics_engines(slots, bundle.pure_physics, context="serve-v8-on-v7fix")

        t_dec = time.monotonic()
        base_scores, diag = score_bundle(slots, bundle, sf_weights, arm=arm)
        c1_telemetry: dict = {}
        c1_df_for_policy: pl.DataFrame | None = None
        c1_root = resolved_c1_root_top

        # Reuse pre-computed C1 scores from live_engines or 2xT4 shards when available
        use_policy_c1 = bool(policy is not None and policy.enabled and policy.c1_enabled)
        live_c1_p = out_dir / "live_scores/c1_matcher_scores.parquet"
        if c1_scores_paths:
            parts_c1 = [pl.read_parquet(check_unsealed(p)) for p in c1_scores_paths if p.is_file()]
            nonempty_c1 = [df_p for df_p in parts_c1 if not df_p.is_empty() and len(df_p.columns) > 0]
            if nonempty_c1:
                c1_df_for_policy = pl.concat(nonempty_c1, how="vertical_relaxed")
                c1_df_for_policy.write_parquet(out_dir / "c1_matcher_scores.parquet")
                c1_telemetry = {"merged_shards": len(parts_c1), "nonempty_shards": len(nonempty_c1), "rows": c1_df_for_policy.height}
            elif parts_c1:
                c1_df_for_policy = parts_c1[0]
                c1_telemetry = {"merged_shards": len(parts_c1), "nonempty_shards": 0, "rows": 0}
        elif live_c1_p.is_file():
            c1_df_for_policy = pl.read_parquet(live_c1_p)
            c1_df_for_policy.write_parquet(out_dir / "c1_matcher_scores.parquet")
            c1_telemetry = dict(live_telemetry.get("engines", {}).get("c1_matcher", {}))

        # Preserve legacy additive C1 boost when C1 was pre-scored with weight=0.0 on a non-policy bundle!
        if (
            c1_df_for_policy is not None
            and not c1_df_for_policy.is_empty()
            and not use_policy_c1
            and float(c1_weight) > 0.0
        ):
            id_c1 = "qid" if "qid" in c1_df_for_policy.columns else "bag_id"
            k_c1 = "key" if "key" in c1_df_for_policy.columns else "ik14"
            nm_c1 = "c1_max_n_matched" if "c1_max_n_matched" in c1_df_for_policy.columns else None
            b_map: dict[tuple[int, str], float] = {}
            sel_c1 = [pl.col(id_c1).cast(pl.Int64), pl.col(k_c1).cast(pl.String), pl.col("c1_prob").cast(pl.Float64)]
            if nm_c1 is not None:
                sel_c1.append(pl.col(nm_c1).cast(pl.Int32).fill_null(0))
            for r_c1 in c1_df_for_policy.select(sel_c1).iter_rows():
                qv, kv, pv = int(r_c1[0]), str(r_c1[1]), float(r_c1[2])
                nmv = int(r_c1[3]) if nm_c1 is not None else int(c1_min_peaks)
                if nmv >= int(c1_min_peaks) and pv >= float(c1_prob_thresh):
                    b_val = float(c1_weight) * (pv - float(c1_prob_thresh))
                    b_map[(qv, kv)] = max(b_map.get((qv, kv), 0.0), b_val)
            if b_map:
                add_b = np.array(
                    [b_map.get((int(q), str(ik)), 0.0) for q, ik in slots.select("qid", "ik14").iter_rows()],
                    dtype=np.float64,
                )
                base_scores = np.asarray(base_scores, dtype=np.float64) + add_b

        # Score C1 here ONLY if not already computed inside `_run_live_engines` / shards
        if (
            c1_df_for_policy is None
            and c1_ckpt is not None
            and c1_root is not None
            and query_store_dir is not None
            and queries_path is not None
        ):
            import torch

            from casmi.queries import read_queries as _read_c1_queries
            from casmi.spectra import SpectrumStore as _C1SpectrumStore

            c1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            c1_qdf = _read_c1_queries(check_unsealed(queries_path)).select(
                pl.col("qid").cast(pl.Int64), "spectra"
            )
            if qids_filter is not None:
                c1_qdf = c1_qdf.filter(pl.col("qid").is_in(sorted(int(q) for q in qids_filter)))
            c1_qstore = _C1SpectrumStore(check_unsealed(query_store_dir))
            use_policy_c1 = bool(policy is not None and policy.enabled and policy.c1_enabled)
            c1_boost, c1_df_for_policy, c1_telemetry = score_c1_matcher_live(
                check_unsealed(c1_ckpt),
                slots,
                c1_qdf,
                c1_qstore,
                check_unsealed(c1_root),
                c1_dev,
                prob_thresh=c1_prob_thresh,
                weight=0.0 if use_policy_c1 else c1_weight,
                min_peaks=c1_min_peaks,
                use_fp16=force_fp16,
                exclude_keys=exclude_keys_global,
                per_qid_exclude_keys=per_qid_exclude_keys,
                allow_zero_weight=use_policy_c1,
            )
            if not c1_df_for_policy.is_empty():
                c1_df_for_policy.write_parquet(out_dir / "c1_matcher_scores.parquet")
            if not use_policy_c1:
                base_scores = np.asarray(base_scores, dtype=np.float64) + c1_boost
            print(f"  [LIVE c1_matcher] {c1_telemetry}", flush=True)

        # Auditable Top-25 Displacement Policy sitting strictly between `score_bundle` and `issue_top25_from_scores`
        slots_out = slots
        final_scores = np.asarray(base_scores, dtype=np.float64)
        km_serve: dict[str, str] = {}
        displacement_audit: dict | None = None
        pass2_telemetry: dict = {}

        # Resolve exact active query universe shared across Stage-A, Stage-B, and Pass-2!
        if qids_filter is not None:
            active_qids = sorted(int(q) for q in qids_filter)
        elif queries_path is not None and check_unsealed(queries_path).is_file():
            from casmi.queries import read_queries as _read_act_q

            active_qids = sorted(
                int(q) for q in _read_act_q(check_unsealed(queries_path))["qid"].cast(pl.Int64).unique().to_list()
            )
        else:
            active_qids = sorted(int(q) for q in slots["qid"].unique().to_list()) if not slots.is_empty() else []

        # Auto-load Stage-A Latent-CE posteriors for Fwd5 / Fwd6b when present in live_scores/
        eff_fwd5_ce = fwd5_ce_posteriors
        if eff_fwd5_ce is None and (out_dir / "live_scores/fwd5_ce_posteriors.npz").is_file():
            eff_fwd5_ce = load_ce_posteriors(out_dir / "live_scores/fwd5_ce_posteriors.npz")
        eff_fwd6_ce = fwd6_ce_posteriors
        if eff_fwd6_ce is None and (out_dir / "live_scores/fwd6_ce_posteriors.npz").is_file():
            eff_fwd6_ce = load_ce_posteriors(out_dir / "live_scores/fwd6_ce_posteriors.npz")

        # Track queries that genuinely entered & completed upstream Stage-B scoring BEFORE issuance padding!
        scored_slot_qids = (
            sorted(int(q) for q in slots["qid"].unique().to_list()) if not slots.is_empty() else []
        )
        upstream_entered_set: set[int] = set(scored_slot_qids)
        slots_anc_for_policy: pl.DataFrame | None = None

        if policy is not None and policy.enabled:
            mod_u, sc1b_u, _, _ = bundle.arm1_within_formula.apply_to_slots(
                slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
            )
            u_mem_sc = mod_u["__u_member"].fill_null(0.0).to_numpy() if "__u_member" in mod_u.columns else sc1b_u

            p2_for_policy: pl.DataFrame | None = None
            phys_arr: np.ndarray | None = None
            is_mem_arr = (
                (slots["member"].fill_null(False) & ~slots["written"].fill_null(False)).to_numpy()
                if not slots.is_empty()
                else np.zeros(0, dtype=bool)
            )
            db_df_cur = slots.filter(pl.Series(is_mem_arr)) if not slots.is_empty() else slots

            if pass2_cands_parquet is not None and pass2_cands_parquet.is_file():
                p2_raw = pl.read_parquet(check_unsealed(pass2_cands_parquet))
                if qids_filter is not None and not p2_raw.is_empty():
                    p2_raw = p2_raw.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(active_qids))
                slots_anc_cur, p2_for_policy = anchor_pass2_pure_physics(slots, p2_raw)
                slots_anc_for_policy = slots_anc_cur
                phys_arr = slots_anc_cur["p2_phys_score"].to_numpy() if not slots_anc_cur.is_empty() else np.zeros(0, dtype=np.float64)
                if not p2_for_policy.is_empty():
                    upstream_entered_set.update(int(q) for q in p2_for_policy["qid"].unique().to_list())
                pass2_telemetry = {"source": "precomputed_parquet", "rows": p2_for_policy.height}
            elif (
                policy.pass2_enabled
                and pass2_artifacts is not None
                and pass2_artifacts.has_any_generator()
                and query_store_dir is not None
                and queries_path is not None
            ):
                import torch

                import casmi.device as _p2_prec
                import casmi.forward.cascade as _p2_fc
                from casmi.isoformer.kaggle_serve import configure_fp16 as _p2_cfg_fp16
                from casmi.queries import read_queries as _read_p2_queries
                from casmi.spectra import SpectrumStore as _P2SpectrumStore

                # Run global RAG-free C3 gate ONCE over the exact `active_qids` universe BEFORE any GPU sharding!
                qdb_global = compute_clean_c3_gate_features(
                    slots,
                    final_scores,
                    c1_df=c1_df_for_policy,
                    u_member_scores=u_mem_sc,
                )
                global_gated_qids, _, global_gate_tel = predict_clean_c3_gate(
                    qdb_global, policy, all_qids=active_qids
                )

                eff_p2_devs: list[str] = []
                if pass2_devices:
                    eff_p2_devs = [str(d).strip().removeprefix("cuda:") for d in pass2_devices if str(d).strip()]
                elif torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                    eff_p2_devs = [str(i) for i in range(torch.cuda.device_count())]

                if len(eff_p2_devs) >= 2 and len(global_gated_qids) >= 2:
                    # Shard query-local Pass-2 cleanly across available GPUs (`cuda:0`, `cuda:1`, ...) after global gating!
                    t_p2_sh = time.monotonic()
                    q_shards = [global_gated_qids[i :: len(eff_p2_devs)] for i in range(len(eff_p2_devs))]
                    active_p2_pairs = [(d, qs) for d, qs in zip(eff_p2_devs, q_shards, strict=True) if qs]
                    p2_procs = []
                    p2_sdirs: list[Path] = []
                    slots_with_row_idx = slots.with_row_index("__slot_idx") if not slots.is_empty() else slots
                    for s_idx, (dev_id, q_sh) in enumerate(active_p2_pairs):
                        sdir = out_dir / f"pass2_shard_{s_idx}"
                        sdir.mkdir(parents=True, exist_ok=True)
                        p2_sdirs.append(sdir)
                        if not slots.is_empty():
                            sh_mask = slots_with_row_idx["qid"].cast(pl.Int64).is_in(q_sh)
                            sl_sh = slots_with_row_idx.filter(sh_mask)
                            row_ids = sl_sh["__slot_idx"].to_numpy()
                            sl_sh.drop("__slot_idx").write_parquet(sdir / "slots.parquet")
                            np.save(sdir / "base_scores.npy", final_scores[row_ids])
                            np.save(sdir / "u_member_scores.npy", np.asarray(u_mem_sc, dtype=np.float64)[row_ids])
                        else:
                            slots.write_parquet(sdir / "slots.parquet")
                            np.save(sdir / "base_scores.npy", np.zeros(0, dtype=np.float64))
                            np.save(sdir / "u_member_scores.npy", np.zeros(0, dtype=np.float64))
                        c1_sh_p: str | None = None
                        if c1_df_for_policy is not None and not c1_df_for_policy.is_empty():
                            id_c1 = "qid" if "qid" in c1_df_for_policy.columns else "bag_id"
                            c1_df_for_policy.filter(pl.col(id_c1).cast(pl.Int64).is_in(q_sh)).write_parquet(sdir / "c1.parquet")
                            c1_sh_p = str(sdir / "c1.parquet")
                        fwd5_ce_p: str | None = None
                        if eff_fwd5_ce:
                            sub5 = {q: eff_fwd5_ce[q] for q in q_sh if q in eff_fwd5_ce}
                            if sub5:
                                save_ce_posteriors(sdir / "fwd5_ce.npz", sub5)
                                fwd5_ce_p = str(sdir / "fwd5_ce.npz")
                        fwd6_ce_p: str | None = None
                        if eff_fwd6_ce:
                            sub6 = {q: eff_fwd6_ce[q] for q in q_sh if q in eff_fwd6_ce}
                            if sub6:
                                save_ce_posteriors(sdir / "fwd6_ce.npz", sub6)
                                fwd6_ce_p = str(sdir / "fwd6_ce.npz")
                        per_q_sh = (
                            {str(q): sorted(per_qid_exclude_keys[q]) for q in q_sh if q in per_qid_exclude_keys}
                            if per_qid_exclude_keys
                            else {}
                        )
                        spec_obj = {
                            "out_dir": str(sdir),
                            "slots_path": str(sdir / "slots.parquet"),
                            "base_scores_path": str(sdir / "base_scores.npy"),
                            "u_member_scores_path": str(sdir / "u_member_scores.npy"),
                            "c1_df_path": c1_sh_p,
                            "policy": policy.to_dict(),
                            "artifacts": _serialize_pass2_artifacts(pass2_artifacts),
                            "shard_qids": [int(q) for q in q_sh],
                            "queries_path": str(check_unsealed(queries_path)),
                            "query_store_dir": str(check_unsealed(query_store_dir)),
                            "force_fp16": bool(force_fp16),
                            "workers": max(1, workers // len(active_p2_pairs)),
                            "exclude_keys_global": sorted(exclude_keys_global) if exclude_keys_global else [],
                            "per_qid_exclude_keys": per_q_sh,
                            "fwd5_ce_path": fwd5_ce_p,
                            "fwd6_ce_path": fwd6_ce_p,
                        }
                        spec_p = sdir / "pass2_worker_spec.json"
                        spec_p.write_text(json.dumps(spec_obj), encoding="utf-8")
                        w_cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--pass2-worker-spec", str(spec_p),
                        ]
                        w_env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev_id}
                        p2_procs.append(subprocess.Popen(w_cmd, env=w_env))
                    try:
                        for proc in p2_procs:
                            rc = proc.wait()
                            if rc != 0:
                                raise RuntimeError(f"Pass-2 GPU shard worker exited with code {rc}")
                    except BaseException:
                        for proc in p2_procs:
                            if proc.poll() is None:
                                proc.terminate()
                        for proc in p2_procs:
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                        raise

                    # Merge shard Pass-2 results + shared-slate su29_norag scores back onto slots & re-anchor (0.0 ULP per-query!)
                    p2_parts: list[pl.DataFrame] = []
                    su29_parts: list[pl.DataFrame] = []
                    shard_tels: list[dict] = []
                    for sdir in p2_sdirs:
                        pp = sdir / "pass2_scored.parquet"
                        if pp.is_file():
                            df_p = pl.read_parquet(pp)
                            if not df_p.is_empty():
                                p2_parts.append(df_p)
                        sp_su = sdir / "slots_su29.parquet"
                        if sp_su.is_file():
                            df_su = pl.read_parquet(sp_su)
                            if not df_su.is_empty():
                                su29_parts.append(df_su)
                        km_p = sdir / "key_map.json"
                        if km_p.is_file():
                            km_serve.update(json.loads(km_p.read_text(encoding="utf-8")))
                        tp = sdir / "pass2_shard_telemetry.json"
                        if tp.is_file():
                            shard_tels.append(json.loads(tp.read_text(encoding="utf-8")))

                    slots_for_anc_m = slots
                    if su29_parts and not slots.is_empty():
                        su_cat = pl.concat(su29_parts, how="vertical_relaxed")
                        su_join_keys = (
                            ["qid", "ik14", "smiles"]
                            if ("smiles" in su_cat.columns and "smiles" in slots.columns)
                            else ["qid", "ik14"]
                        )
                        su_all = su_cat.unique(su_join_keys, keep="first")
                        drop_su = ["su29_norag"] if "su29_norag" in slots.columns else []
                        slots_for_anc_m = (
                            (slots.drop(drop_su) if drop_su else slots)
                            .with_columns(pl.col("qid").cast(pl.Int64))
                            .join(su_all, on=su_join_keys, how="left", maintain_order="left")
                        )
                    if p2_parts:
                        p2_merged = (
                            pl.concat(p2_parts, how="vertical_relaxed")
                            .sort(["qid", "metric_key"])
                        )
                        slots_anc_m, p2_for_policy = anchor_pass2_pure_physics(slots_for_anc_m, p2_merged)
                        slots_anc_for_policy = slots_anc_m
                        phys_arr = slots_anc_m["p2_phys_score"].to_numpy() if not slots_anc_m.is_empty() else np.zeros(0, dtype=np.float64)
                    else:
                        p2_for_policy = pl.DataFrame()
                        if not slots_for_anc_m.is_empty() and any(
                            c in slots_for_anc_m.columns for c in ("su29_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll")
                        ):
                            slots_anc_m, _ = anchor_pass2_pure_physics(slots_for_anc_m, slots_for_anc_m.head(0))
                            slots_anc_for_policy = slots_anc_m
                            phys_arr = slots_anc_m["p2_phys_score"].to_numpy()
                        else:
                            phys_arr = np.full(slots.height, np.nan, dtype=np.float64)
                    sh_processed_qids = sorted(
                        {
                            int(q)
                            for st in shard_tels
                            for q in (st.get("processed_qids") or [])
                        }
                    )
                    upstream_entered_set.update(sh_processed_qids)
                    pass2_telemetry = {
                        "gate": global_gate_tel,
                        "sharded_devices": [d for d, _ in active_p2_pairs],
                        "shards": shard_tels,
                        "processed_qids": sh_processed_qids,
                        "n_union_rows": p2_for_policy.height,
                        "wall_s": round(time.monotonic() - t_p2_sh, 2),
                    }
                else:
                    if force_fp16:
                        _p2_cfg_fp16()
                        _p2_prec.amp_dtype = lambda _device=None: torch.float16
                        _p2_prec.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
                        torch.backends.cuda.enable_flash_sdp(False)
                        torch.backends.cuda.enable_cudnn_sdp(False)
                        _p2_fc._can_flex_cascade = lambda _dev: False
                        if hasattr(_p2_fc, "_can_flex_dag"):
                            _p2_fc._can_flex_dag = lambda _dev: False
                        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                        torch.use_deterministic_algorithms(False)

                    p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    p2_qdf = _read_p2_queries(check_unsealed(queries_path)).select(
                        pl.col("qid").cast(pl.Int64), "spectra"
                    )
                    p2_qstore = _P2SpectrumStore(check_unsealed(query_store_dir))
                    slots_anc_box: list[pl.DataFrame] = []
                    p2_for_policy, phys_arr, km_serve, pass2_telemetry = run_live_pass2_v14(
                        slots=slots,
                        base_scores=final_scores,
                        u_member_scores=u_mem_sc,
                        c1_df=c1_df_for_policy,
                        policy=policy,
                        queries_df=p2_qdf,
                        query_store=p2_qstore,
                        artifacts=pass2_artifacts,
                        device=p2_dev,
                        force_fp16=force_fp16,
                        workers=workers,
                        key_map=km_serve,
                        exclude_keys_global=exclude_keys_global,
                        per_qid_exclude_keys=per_qid_exclude_keys,
                        active_qids=active_qids,
                        precomputed_gated_qids=global_gated_qids,
                        fwd5_ce_posteriors=eff_fwd5_ce or None,
                        fwd6_ce_posteriors=eff_fwd6_ce or None,
                        slots_anc_out=slots_anc_box,
                    )
                    if slots_anc_box:
                        slots_anc_for_policy = slots_anc_box[0]
                    upstream_entered_set.update(int(q) for q in (pass2_telemetry.get("processed_qids") or []))
                    pass2_telemetry["gate"] = global_gate_tel
                if not p2_for_policy.is_empty():
                    p2_for_policy.write_parquet(out_dir / "pass2_scored.parquet")
                print(f"  [LIVE pass2_v14] {pass2_telemetry}", flush=True)
            elif not db_df_cur.is_empty() and any(c in slots.columns for c in ("fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll")):
                _, slots_anc_cur = anchor_pass2_pure_physics(db_df_cur, slots)
                slots_anc_for_policy = slots_anc_cur
                phys_arr = slots_anc_cur["p2_phys_score"].to_numpy()

            slots_out, final_scores, km_serve, displacement_audit = apply_top25_displacement_policy(
                slots,
                final_scores,
                policy,
                base_diag=diag,
                c1_df=c1_df_for_policy,
                pass2_cands=p2_for_policy,
                phys_scores=phys_arr,
                slot_phys_z=slots_anc_for_policy,
                u_member_scores=u_mem_sc,
                key_map=km_serve,
                workers=workers,
                active_qids=active_qids,
                upstream_processed_qids=sorted(upstream_entered_set),
            )
            print(f"  [DISPLACEMENT POLICY] {displacement_audit}", flush=True)

        n_nonfinite = int((~np.isfinite(final_scores)).sum())
        if n_nonfinite > 0:
            raise RuntimeError(f"score_bundle produced {n_nonfinite} nonfinite (NaN/inf) scores")

        # Record upstream processing outcomes STRICTLY BEFORE `issue_top25_from_scores` pads anything!
        if displacement_audit is not None and "upstream_processed_qids" in displacement_audit:
            upstream_processed_qids = sorted(int(q) for q in displacement_audit["upstream_processed_qids"])
        else:
            upstream_processed_qids = sorted(upstream_entered_set)
        dropped_qids = sorted(set(active_qids) - set(upstream_processed_qids))

        issued, _ = issue_top25_from_scores(
            slots_out,
            final_scores,
            km_serve,
            workers=workers,
            active_qids=active_qids,
            upstream_processed_qids=upstream_processed_qids,
        )
        decision_s = round(time.monotonic() - t_dec, 2)

        processed_qids = list(upstream_processed_qids)
        nonempty_qids = sorted(
            int(q)
            for q, sm_l in issued.select("qid", "smiles").iter_rows()
            if int(q) in set(upstream_processed_qids) and sm_l and len(sm_l) > 0
        )
        upstream_empty_qids = sorted(set(upstream_processed_qids) - set(nonempty_qids))
        processed_empty_qids = list(upstream_empty_qids)

        answers = slots_out.select("qid", "ik14", "smiles").with_columns(
            pl.Series("score", np.asarray(final_scores, dtype=np.float64))
        )
        answers_p = out_dir / "answers.parquet"
        top25_p = out_dir / "top25.parquet"
        answers.write_parquet(answers_p)
        issued.write_parquet(top25_p)

        sub_p = None
        if queries_path is not None and sample_path is not None:
            from casmi.queries import read_queries
            from casmi.submit import write_submission

            sub_p = out_dir / "submission.csv"
            q_df = read_queries(check_unsealed(queries_path)).with_columns(pl.col("qid").cast(pl.Int64))
            write_submission(issued.with_columns(pl.col("qid").cast(pl.Int64)), q_df, check_unsealed(sample_path), sub_p)

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "format": "casmi-v8-release-serve-v1",
        "bundle_version": bundle.version,
        "bundle_sha256": bundle_sha256,
        "arm": arm,
        "active_queries": len(active_qids),
        "active_qids": active_qids,
        "upstream_processed_qids": upstream_processed_qids,
        "upstream_empty_qids": upstream_empty_qids,
        "dropped_queries": len(dropped_qids),
        "dropped_qids": dropped_qids,
        "processed_queries": len(processed_qids),
        "processed_qids": processed_qids,
        "nonempty_issued_queries": len(nonempty_qids),
        "processed_empty_queries": len(processed_empty_qids),
        "processed_empty_qids": processed_empty_qids,
        "queries": issued.height,
        "slot_rows": slots.height,
        "attached_plugins": attached,
        "decision_s": decision_s,
        "wall_s": wall_s,
        "nan_scores": n_nonfinite,
        "diagnostics": diag,
        "c1_matcher": c1_telemetry,
        "pass2_v14": pass2_telemetry,
        "displacement_audit": displacement_audit,
        "live": live_telemetry,
        "usage": scope.report(),
        "outputs": {
            "answers": receipt.file_digest(answers_p),
            "top25": receipt.file_digest(top25_p),
            **({"submission": receipt.file_digest(sub_p)} if sub_p is not None else {}),
        },
    }
    receipt.write(out_dir / "v8_release_receipt.json", summary)
    return summary


def main() -> None:
    if "--pass2-worker-spec" in sys.argv:
        wp = argparse.ArgumentParser(add_help=False)
        wp.add_argument("--pass2-worker-spec", type=Path, required=True)
        w_args, _ = wp.parse_known_args()
        _run_pass2_worker_from_spec(w_args.pass2_worker_spec)
        return

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slots", type=Path, required=True, help="v7-fix slot_fill.parquet")
    ap.add_argument("--ranked", type=Path, required=True, help="v7-fix Stage-2 ranked.parquet")
    ap.add_argument("--flags", type=Path, default=None, help="Optional v7-fix flags.parquet (served formulas)")
    ap.add_argument("--bundle-json", type=Path, required=True, help="v8-unify model_bundle.json")
    ap.add_argument("--slot-fill-weights", type=Path, default=None)
    ap.add_argument("--arm", choices=("arm1a", "arm1b", "arm2"), default="arm2")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra-plugins", type=Path, default=None, help="JSON plugin manifest (e.g. Forward-v5, SpecDuel, or parity tapes)")
    ap.add_argument("--live-engines", action="store_true", help="Run live GPU physics readers on top-K union")
    ap.add_argument("--package-v7", type=Path, default=None)
    ap.add_argument("--iso-pack", type=Path, default=None)
    ap.add_argument("--query-store", type=Path, default=None)
    ap.add_argument("--native-bf16", action="store_true", help="Use BF16 instead of T4-FP16 autocast")
    ap.add_argument(
        "--e2e-tta-mode",
        choices=("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan", "none"),
        default="prod_v1",
    )
    ap.add_argument("--e2e-max-candidates", type=int, default=64, help="Max candidates per E2E comparative chunk (15 GiB T4 guard)")
    ap.add_argument("--e2e-anchor", type=int, default=16, help="Shared top anchor count across E2E overflow chunks")
    ap.add_argument("--e2e-v2-ckpt", type=Path, default=None, help="Optional E2E-v2-10xData-ZeroCE checkpoint (emits e2e_v2_score)")
    ap.add_argument(
        "--e2e-v2-tta-mode",
        choices=("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan", "none"),
        default="fast_v2_step_e3_nan",
        help="E2E-TTA mode for optional --e2e-v2-ckpt (default: fast_v2_step_e3_nan)",
    )
    ap.add_argument("--no-tc-tta", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--no-tc", action="store_true")
    ap.add_argument("--tc-v3-ckpt", type=Path, default=None, help="Optional TreeCross-v3 checkpoint (100%% library-free NoRAG)")
    ap.add_argument("--no-fwd40", action="store_true", help="Skip Forward-v4.0 (e.g. for v13-v8contract-cleanlib or pure SpecUni)")
    ap.add_argument("--fwd40-ckpt", type=Path, default=None)
    ap.add_argument("--fwd45-ckpt", type=Path, default=None)
    ap.add_argument("--fwd5-ckpt", type=Path, default=None)
    ap.add_argument("--fwd5-latent-ce", action="store_true", help="Run Forward-v5 with anchored trunk-once Latent-CE (emits fwd5_lce_bilat)")
    ap.add_argument("--fwd6-ckpt", type=Path, default=None, help="Optional Forward-v6b 9.61M checkpoint (anchored Latent-CE, emits fwd6_lce_bilat)")
    ap.add_argument(
        "--specuni-ckpt",
        action="append",
        default=None,
        help="SpecUni v2/v3 EMA checkpoint path (repeatable or comma-separated for v2+v3 ensemble)",
    )
    ap.add_argument("--specuni-tta", action="store_true", help="Enable SpecUni-TTA during live SpecUni scoring")
    ap.add_argument("--specuni-chunk-k", type=int, default=32, help="Candidate chunk size for T4-safe SpecUni FP16 VRAM")
    ap.add_argument("--c1-ckpt", type=Path, default=None, help="Optional C1BagGraphMatcher v4 / C1NeuralMatcher checkpoint")
    ap.add_argument("--c1-corpus-dir", type=Path, default=None, help="Open spectral library dir for C1 matcher (defaults to --reference-root)")
    ap.add_argument("--c1-prob-thresh", type=float, default=0.80, help="C1 matcher calibrated probability threshold (also exact_eligible confirm threshold)")
    ap.add_argument("--c1-weight", type=float, default=35.0, help="Legacy C1 additive boost slope when displacement_policy is disabled")
    ap.add_argument("--c1-min-peaks", type=int, default=2, help="Minimum matched fragment peaks for C1 matcher")
    ap.add_argument("--c1-gate-exact-eligible", action="store_true", help="Gate LibrarySidecar exact_eligible slots strictly on C1-confirmed pairs")
    # Optional v14 live Pass-2 C3 + SpecWorld GraphCompletionDecoder v2 artifacts
    ap.add_argument("--pass2-cands-parquet", type=Path, default=None, help="Optional pre-scored Pass-2 candidate parquet for replay/testing")
    ap.add_argument("--gc-v2-ckpt", type=Path, default=None, help="Optional SpecWorld GraphCompletionDecoder v2/v3 checkpoint")
    ap.add_argument("--specuni-v29-ckpt", type=Path, default=None, help="Optional SpecUni v29 checkpoint for 100% RAG-free Pass-2 pure-physics scoring")
    ap.add_argument("--distill-se3-cache", type=Path, default=None, help="Optional 404.6k DistillStore SpecEmbed-v3 polarity-matched donor cache")
    ap.add_argument("--fh-writer-ckpt", type=Path, default=None, help="Optional Writer V5 checkpoint for blind FormulaHead on gated Pass-2 queries")
    ap.add_argument("--fh-index-dir", type=Path, default=None, help="Optional formula index dir for blind FormulaHead on gated Pass-2 queries")
    ap.add_argument("--fh-precomputed-parquet", type=Path, default=None, help="Optional precomputed blind FormulaHead parquet")
    ap.add_argument("--specembed-v3-ckpt", type=Path, default=None, help="Optional SpecEmbed-v3 checkpoint for GC v2 cross-formula donor retrieval")
    ap.add_argument("--specembed-v3-cache", type=Path, default=None, help="Optional SpecEmbed-v3 open-library embedding cache")
    ap.add_argument("--lib-open-structures", type=Path, default=None, help="Optional library_open_v2/structures.parquet")
    ap.add_argument("--isorefine-v2-ckpt", type=Path, default=None, help="Optional IsoRefine v2 checkpoint")
    ap.add_argument("--specgen-v4-ckpt", type=Path, default=None, help="Optional SpecGen v4 checkpoint")
    ap.add_argument("--specgen-donor-store", type=Path, default=None, help="Optional SpecGen v4 donor store directory")
    ap.add_argument("--specuni-trunk-ckpt", type=Path, default=None, help="Optional shared SpecUni trunk checkpoint for IsoRefine v2 / SpecGen v4")
    ap.add_argument("--specembed-v2-ckpt", type=Path, default=None, help="Optional SpecEmbed-v2 checkpoint for SpecGen v4 / IsoRefine v2")
    ap.add_argument("--modular-np-ckpt", type=Path, default=None, help="Optional Modular NP v2 donor retriever checkpoint")
    ap.add_argument("--modular-np-bank", type=Path, default=None, help="Optional Modular NP v2 donor embedding bank directory")
    ap.add_argument("--db-structures", type=Path, default=None, help="Optional data/db/structures.parquet")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional data root for Modular NP v2")
    ap.add_argument("--exclude-keys-global", type=Path, default=None, help="Optional global donor exclusion keys JSON/txt")
    ap.add_argument("--per-qid-exclude-keys", type=Path, default=None, help="Optional per-query donor exclusion keys JSON")
    ap.add_argument("--qids-json", type=Path, default=None, help="Optional active query universe JSON subset")
    ap.add_argument("--pass2-worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--prebuilt-pack", action="store_true")
    ap.add_argument("--drawings", type=Path, default=None)
    ap.add_argument("--library-sidecar", type=Path, default=None)
    ap.add_argument("--library-inputs", type=Path, default=None)
    ap.add_argument("--library-topology", type=Path, default=None)
    ap.add_argument("--reference-root", type=Path, default=None)
    ap.add_argument("--hybrid-hits", type=Path, default=None)
    ap.add_argument("--hybrid-queries", type=Path, default=None)
    ap.add_argument("--queries", type=Path, default=None)
    ap.add_argument("--sample", type=Path, default=None)
    ap.add_argument("--devices", type=str, default=None, help="Optional comma-separated CUDA devices for 2xT4 sharding (e.g. 0,1)")
    ap.add_argument("--resume-live", action="store_true", help="Reuse already-scored live_scores/*.parquet checkpoints in --out")
    ap.add_argument("--scores-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    extra = load_plugin_specs(args.extra_plugins)
    excl_global = load_exclude_keys_global(args.exclude_keys_global)
    excl_per_qid = load_per_qid_exclude_keys(args.per_qid_exclude_keys)
    cli_qids_filter = (
        {int(q) for q in json.loads(check_unsealed(args.qids_json).read_text(encoding="utf-8"))}
        if args.qids_json is not None
        else None
    )
    e2e_mode = None if args.e2e_tta_mode == "none" else args.e2e_tta_mode
    e2e_v2_mode = None if args.e2e_v2_tta_mode == "none" else args.e2e_v2_tta_mode
    specuni_ckpts: list[Path] | None = None
    if args.specuni_ckpt:
        specuni_ckpts = [
            Path(part.strip())
            for item in args.specuni_ckpt
            for part in str(item).split(",")
            if part.strip()
        ] or None

    pass2_artifacts = LivePass2Artifacts(
        fwd5_ckpt=args.fwd5_ckpt,
        fwd6_ckpt=args.fwd6_ckpt,
        fwd45_ckpt=args.fwd45_ckpt,
        specuni_v29_ckpt=args.specuni_v29_ckpt,
        fh_writer_ckpt=args.fh_writer_ckpt,
        fh_index_dir=args.fh_index_dir,
        fh_precomputed_parquet=args.fh_precomputed_parquet,
        gc_v2_ckpt=args.gc_v2_ckpt,
        specembed_v3_ckpt=args.specembed_v3_ckpt,
        specembed_v3_cache=args.specembed_v3_cache,
        distill_se3_cache=args.distill_se3_cache,
        lib_open_structures=args.lib_open_structures,
        isorefine_v2_ckpt=args.isorefine_v2_ckpt,
        specgen_v4_ckpt=args.specgen_v4_ckpt,
        specgen_donor_store=args.specgen_donor_store,
        specuni_trunk_ckpt=args.specuni_trunk_ckpt,
        specembed_v2_ckpt=args.specembed_v2_ckpt,
        modular_np_ckpt=args.modular_np_ckpt,
        modular_np_bank=args.modular_np_bank,
        db_structures=args.db_structures,
        data_root=args.data_root,
    )

    # Optional multi-GPU 2xT4 query sharding (shards live GPU scoring across devices, merges cleanly before score_bundle)
    if args.live_engines and args.devices and "," in args.devices:
        devs = [d.strip().removeprefix("cuda:") for d in args.devices.split(",") if d.strip()]
        slots_all = pl.read_parquet(check_unsealed(args.slots), columns=["qid"]).with_columns(pl.col("qid").cast(pl.Int64))
        uniq_q = sorted(slots_all["qid"].unique().to_list())
        if cli_qids_filter is not None:
            uniq_q = [q for q in uniq_q if int(q) in cli_qids_filter]
        shards = [uniq_q[i :: len(devs)] for i in range(len(devs))]
        active_pairs = [(d, qs) for d, qs in zip(devs, shards, strict=True) if qs]
        args.out.mkdir(parents=True, exist_ok=True)
        procs = []
        shard_dirs = []
        for idx, (dev_id, q_shard) in enumerate(active_pairs):
            sd = args.out / f"shard_{idx}"
            sd.mkdir(parents=True, exist_ok=True)
            qf = sd / "qids.json"
            qf.write_text(json.dumps(q_shard))
            shard_dirs.append(sd)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--slots", str(args.slots),
                "--ranked", str(args.ranked),
                "--bundle-json", str(args.bundle_json),
                "--arm", args.arm,
                "--top-k", str(args.top_k),
                "--workers", str(max(1, workers // len(active_pairs))),
                "--out", str(sd),
                "--live-engines",
                "--scores-only",
                "--package-v7", str(args.package_v7),
                "--iso-pack", str(args.iso_pack),
                "--query-store", str(args.query_store),
                "--e2e-tta-mode", args.e2e_tta_mode,
                "--e2e-max-candidates", str(args.e2e_max_candidates),
                "--e2e-anchor", str(args.e2e_anchor),
            ]
            if args.flags:
                cmd.extend(["--flags", str(args.flags)])
            if args.slot_fill_weights:
                cmd.extend(["--slot-fill-weights", str(args.slot_fill_weights)])
            if args.native_bf16:
                cmd.append("--native-bf16")
            if args.no_tc_tta:
                cmd.append("--no-tc-tta")
            if args.no_e2e:
                cmd.append("--no-e2e")
            if args.no_tc:
                cmd.append("--no-tc")
            if args.no_fwd40:
                cmd.append("--no-fwd40")
            if args.fwd5_latent_ce:
                cmd.append("--fwd5-latent-ce")
            if args.e2e_v2_ckpt is not None:
                cmd.extend(["--e2e-v2-tta-mode", args.e2e_v2_tta_mode])
            if args.specuni_tta:
                cmd.append("--specuni-tta")
            if args.c1_gate_exact_eligible:
                cmd.append("--c1-gate-exact-eligible")
            if args.c1_ckpt is not None:
                cmd.extend(["--c1-prob-thresh", str(args.c1_prob_thresh), "--c1-min-peaks", str(args.c1_min_peaks)])
            if specuni_ckpts:
                for ck_p in specuni_ckpts:
                    cmd.extend(["--specuni-ckpt", str(ck_p)])
                cmd.extend(["--specuni-chunk-k", str(args.specuni_chunk_k)])
            for flag, val in (
                ("--fwd40-ckpt", args.fwd40_ckpt),
                ("--fwd45-ckpt", args.fwd45_ckpt),
                ("--fwd5-ckpt", args.fwd5_ckpt),
                ("--fwd6-ckpt", args.fwd6_ckpt),
                ("--e2e-v2-ckpt", args.e2e_v2_ckpt),
                ("--tc-v3-ckpt", args.tc_v3_ckpt),
                ("--c1-ckpt", args.c1_ckpt),
                ("--c1-corpus-dir", args.c1_corpus_dir),
                ("--drawings", args.drawings),
                ("--library-sidecar", args.library_sidecar),
                ("--library-inputs", args.library_inputs),
                ("--library-topology", args.library_topology),
                ("--reference-root", args.reference_root),
                ("--hybrid-hits", args.hybrid_hits),
                ("--hybrid-queries", args.hybrid_queries),
                ("--queries", args.queries),
                ("--exclude-keys-global", args.exclude_keys_global),
                ("--per-qid-exclude-keys", args.per_qid_exclude_keys),
            ):
                if val is not None:
                    cmd.extend([flag, str(val)])
            if args.prebuilt_pack:
                cmd.append("--prebuilt-pack")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev_id, "V8REL_QIDS_JSON": str(qf)}
            procs.append(subprocess.Popen(cmd, env=env))
        try:
            for p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"2xT4 shard worker exited with code {rc}")
        except BaseException:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
            raise
        # Merge per-shard live_scores parquets BEFORE extra_plugins (matching single-GPU precedence)
        merged_plugins: list[EnginePlugin] = []
        for fname, cname, colmap in (
            (
                "forward_v4_0_tta.parquet",
                "merged_fwd40_tta",
                {
                    "fwd40_tta_ll": "fwd40_tta_ll",
                    "fwd40_stock_ll": "fwd40_stock_ll",
                    "fwd40_ll": "fwd40_ll",
                    "fwd40_unm_sum": "fwd40_unm_sum",
                },
            ),
            (
                "forward_v4_5_tta.parquet",
                "merged_fwd45_tta",
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
            ),
            (
                "forward_v5.parquet",
                "merged_fwd5",
                {"fwd5_lce_bilat": "fwd5_lce_bilat", "fwd5_stock_bilat": "fwd5_stock_bilat", "fwd5_ll": "fwd5_ll"},
            ),
            (
                "forward_v6.parquet",
                "merged_fwd6",
                {"fwd6_lce_bilat": "fwd6_lce_bilat", "fwd6_stock_bilat": "fwd6_stock_bilat", "fwd6_ll": "fwd6_ll"},
            ),
            ("e2e_tta.parquet", "merged_e2e_tta", {"e2e_score": "e2e_score", "e2e_p_absent": "e2e_p_absent"}),
            ("e2e_v2.parquet", "merged_e2e_v2", {"e2e_v2_score": "e2e_v2_score"}),
            ("treecross_tta.parquet", "merged_tc_tta", {"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"}),
            ("treecross_v3.parquet", "merged_tc_v3", {"tc_v3_norag": "tc_v3_norag"}),
            (
                "specuni.parquet",
                "merged_specuni",
                {
                    "specuni_score": "specuni_score",
                    "specuni_norag": "specuni_norag",
                    "specuni_fwd": "specuni_fwd",
                    "specuni_p_absent": "specuni_p_absent",
                },
            ),
        ):
            parts = [sd / "live_scores" / fname for sd in shard_dirs if (sd / "live_scores" / fname).is_file()]
            if parts:
                avail_cols = set(pl.read_parquet_schema(parts[0]).names())
                eff_map = {k: v for k, v in colmap.items() if k in avail_cols}
                if eff_map:
                    merged_plugins.append(EnginePlugin(name=cname, paths=tuple(parts), column_map=eff_map))
        merged_plugins.extend(extra)
        shard_telemetry = [
            json.loads((sd / "live_telemetry.json").read_text())
            for sd in shard_dirs
            if (sd / "live_telemetry.json").is_file()
        ]
        shard_c1_parts = [
            sd / "live_scores/c1_matcher_scores.parquet"
            for sd in shard_dirs
            if (sd / "live_scores/c1_matcher_scores.parquet").is_file()
        ]
        merged_fwd5_ce = merge_ce_posteriors([sd / "live_scores/fwd5_ce_posteriors.npz" for sd in shard_dirs])
        merged_fwd6_ce = merge_ce_posteriors([sd / "live_scores/fwd6_ce_posteriors.npz" for sd in shard_dirs])
        if merged_fwd5_ce:
            save_ce_posteriors(args.out / "live_scores/fwd5_ce_posteriors.npz", merged_fwd5_ce)
        if merged_fwd6_ce:
            save_ce_posteriors(args.out / "live_scores/fwd6_ce_posteriors.npz", merged_fwd6_ce)
        summary = run_v8_on_v7fix(
            slots_path=args.slots,
            ranked_path=args.ranked,
            flags_path=args.flags,
            bundle_json=args.bundle_json,
            slot_fill_weights_path=args.slot_fill_weights,
            arm=args.arm,
            top_k=args.top_k,
            workers=workers,
            extra_plugins=merged_plugins,
            live_engines=False,
            query_store_dir=args.query_store,
            force_fp16=not args.native_bf16,
            reference_root=args.reference_root,
            queries_path=args.queries,
            sample_path=args.sample,
            qids_filter=cli_qids_filter,
            c1_ckpt=args.c1_ckpt,
            c1_corpus_dir=args.c1_corpus_dir,
            c1_prob_thresh=args.c1_prob_thresh,
            c1_weight=args.c1_weight,
            c1_min_peaks=args.c1_min_peaks,
            c1_gate_exact_eligible=args.c1_gate_exact_eligible,
            c1_scores_paths=shard_c1_parts or None,
            pass2_artifacts=pass2_artifacts if pass2_artifacts.has_any_generator() else None,
            pass2_cands_parquet=args.pass2_cands_parquet,
            exclude_keys_global=excl_global,
            per_qid_exclude_keys=excl_per_qid,
            fwd5_ce_posteriors=merged_fwd5_ce or None,
            fwd6_ce_posteriors=merged_fwd6_ce or None,
            pass2_devices=devs,
            out_dir=args.out,
        )
        summary["live"] = {"sharded_devices": [d for d, _ in active_pairs], "shards": shard_telemetry}
        receipt.write(args.out / "v8_release_receipt.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return

    qids_env = os.environ.get("V8REL_QIDS_JSON")
    env_qids_filter = set(json.loads(Path(qids_env).read_text())) if qids_env else None
    if cli_qids_filter is not None and env_qids_filter is not None:
        qids_filter = cli_qids_filter & env_qids_filter
    else:
        qids_filter = env_qids_filter if env_qids_filter is not None else cli_qids_filter
    if args.scores_only:
        bundle_sh = load_bundle(check_unsealed(args.bundle_json))
        pol_sh = (
            bundle_sh.displacement_policy
            if isinstance(bundle_sh.displacement_policy, Top25DisplacementConfig)
            else None
        )
        eff_c1_gate_sh = bool(
            args.c1_gate_exact_eligible
            or (pol_sh is not None and pol_sh.enabled and pol_sh.c1_enabled and pol_sh.c1_gate_exact_eligible)
        )
        bundle_sh_dict = bundle_sh.to_dict()
        eff_c1_pinned_sh = resolve_pinned_c1_corpus_name(
            bundle_sh_dict,
            c1_gate_exact_eligible=eff_c1_gate_sh,
        )
        eff_c1_pinned_sha_sh = (
            resolve_pinned_c1_corpus_structures_sha256(
                bundle_sh_dict,
                c1_gate_exact_eligible=eff_c1_gate_sh,
                pinned_corpus_name=eff_c1_pinned_sh,
                context="serve_v8_on_v7fix:shard:c1_corpus_dir",
            )
            if eff_c1_pinned_sh is not None
            else None
        )
        eff_c1_pinned_meta_sha_sh = (
            resolve_pinned_c1_corpus_spectra_meta_sha256(
                bundle_sh_dict,
                c1_gate_exact_eligible=eff_c1_gate_sh,
                pinned_corpus_name=eff_c1_pinned_sh,
                context="serve_v8_on_v7fix:shard:c1_corpus_dir",
            )
            if eff_c1_pinned_sh is not None
            else None
        )
        eff_c1_pinned_store_sha_sh = (
            resolve_pinned_c1_corpus_spectra_store_sha256(
                bundle_sh_dict,
                c1_gate_exact_eligible=eff_c1_gate_sh,
                pinned_corpus_name=eff_c1_pinned_sh,
                context="serve_v8_on_v7fix:shard:c1_corpus_dir",
            )
            if eff_c1_pinned_sh is not None
            else None
        )
        slots = prepare_v7fix_slots(args.slots, args.ranked, flags_path=args.flags, qids_filter=qids_filter)
        _, live_tel = _run_live_engines(
            slots=slots,
            top_k=args.top_k,
            package_v7=args.package_v7,
            iso_pack=args.iso_pack,
            query_store_dir=args.query_store,
            out_scores_dir=args.out / "live_scores",
            workers=workers,
            force_fp16=not args.native_bf16,
            e2e_tta_mode=e2e_mode,
            tc_tta=not args.no_tc_tta,
            fwd40_ckpt=args.fwd40_ckpt,
            fwd45_ckpt=args.fwd45_ckpt,
            fwd5_ckpt=args.fwd5_ckpt,
            fwd5_latent_ce=args.fwd5_latent_ce,
            fwd6_ckpt=args.fwd6_ckpt,
            e2e_v2_ckpt=args.e2e_v2_ckpt,
            e2e_v2_tta_mode=e2e_v2_mode,
            tc_v3_ckpt=args.tc_v3_ckpt,
            enable_e2e=not args.no_e2e,
            enable_tc=not args.no_tc,
            prebuilt_pack=args.prebuilt_pack,
            drawings_path=args.drawings,
            library_sidecar=args.library_sidecar,
            library_inputs=args.library_inputs,
            library_topology=args.library_topology,
            reference_root=args.reference_root,
            hybrid_hits=args.hybrid_hits,
            hybrid_queries=args.hybrid_queries,
            full_queries_path=args.queries,
            e2e_max_candidates=args.e2e_max_candidates,
            e2e_anchor=args.e2e_anchor,
            enable_fwd40=not args.no_fwd40,
            specuni_ckpts=specuni_ckpts,
            specuni_tta=args.specuni_tta,
            specuni_chunk_k=args.specuni_chunk_k,
            c1_ckpt=args.c1_ckpt,
            c1_corpus_dir=args.c1_corpus_dir,
            c1_gate_exact_eligible=eff_c1_gate_sh,
            c1_gate_prob_thresh=args.c1_prob_thresh,
            c1_min_peaks=args.c1_min_peaks,
            c1_pinned_corpus=eff_c1_pinned_sh,
            c1_pinned_corpus_structures_sha256=eff_c1_pinned_sha_sh,
            c1_pinned_corpus_spectra_meta_sha256=eff_c1_pinned_meta_sha_sh,
            c1_pinned_corpus_spectra_store_sha256=eff_c1_pinned_store_sha_sh,
            exclude_keys_global=excl_global,
            per_qid_exclude_keys=excl_per_qid,
        )
        receipt.write(args.out / "live_telemetry.json", live_tel)
        return
    summary = run_v8_on_v7fix(
        slots_path=args.slots,
        ranked_path=args.ranked,
        flags_path=args.flags,
        bundle_json=args.bundle_json,
        slot_fill_weights_path=args.slot_fill_weights,
        arm=args.arm,
        top_k=args.top_k,
        workers=workers,
        extra_plugins=extra,
        live_engines=args.live_engines,
        package_v7=args.package_v7,
        iso_pack=args.iso_pack,
        query_store_dir=args.query_store,
        force_fp16=not args.native_bf16,
        e2e_tta_mode=e2e_mode,
        tc_tta=not args.no_tc_tta,
        fwd40_ckpt=args.fwd40_ckpt,
        fwd45_ckpt=args.fwd45_ckpt,
        fwd5_ckpt=args.fwd5_ckpt,
        fwd5_latent_ce=args.fwd5_latent_ce,
        fwd6_ckpt=args.fwd6_ckpt,
        e2e_v2_ckpt=args.e2e_v2_ckpt,
        e2e_v2_tta_mode=e2e_v2_mode,
        tc_v3_ckpt=args.tc_v3_ckpt,
        enable_e2e=not args.no_e2e,
        enable_tc=not args.no_tc,
        prebuilt_pack=args.prebuilt_pack,
        drawings_path=args.drawings,
        library_sidecar=args.library_sidecar,
        library_inputs=args.library_inputs,
        library_topology=args.library_topology,
        reference_root=args.reference_root,
        hybrid_hits=args.hybrid_hits,
        hybrid_queries=args.hybrid_queries,
        queries_path=args.queries,
        sample_path=args.sample,
        e2e_max_candidates=args.e2e_max_candidates,
        e2e_anchor=args.e2e_anchor,
        out_dir=args.out,
        qids_filter=qids_filter,
        resume_live=args.resume_live,
        enable_fwd40=not args.no_fwd40,
        specuni_ckpts=specuni_ckpts,
        specuni_tta=args.specuni_tta,
        specuni_chunk_k=args.specuni_chunk_k,
        c1_ckpt=args.c1_ckpt,
        c1_corpus_dir=args.c1_corpus_dir,
        c1_prob_thresh=args.c1_prob_thresh,
        c1_weight=args.c1_weight,
        c1_min_peaks=args.c1_min_peaks,
        c1_gate_exact_eligible=args.c1_gate_exact_eligible,
        pass2_artifacts=pass2_artifacts if pass2_artifacts.has_any_generator() else None,
        pass2_cands_parquet=args.pass2_cands_parquet,
        exclude_keys_global=excl_global,
        per_qid_exclude_keys=excl_per_qid,
        pass2_devices=(
            [d.strip().removeprefix("cuda:") for d in args.devices.split(",") if d.strip()]
            if args.devices
            else None
        ),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
