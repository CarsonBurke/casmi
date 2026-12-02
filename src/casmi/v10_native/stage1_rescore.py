"""`Stage1-v15-Rescore`: Pure-Physics Stage-1 Candidate Rescue with `Stage1-Unified v5`.

Rescores wide Stage-1 candidate pools (`top-1,000` / `top-2,000` per query from
`ranked.parquet` or Stage-1 tables) using the SwapGuard-passing pure-physics ColBERT
retriever `Stage1-Unified v5` (`runs/stage1_unified/v5/ema_final.pt`, `~109k mols/s` on
RTX 5090, `< 2 GiB` VRAM, ZERO `pc_sids`, ZERO `s2` features).

Two composable slate-fusion modes for `v10-Native` (`k_member=80`):
  1. `union`: Keep top `k_legacy` legacy `release` members intact, and union with top
     `k_member - k_legacy` novel highest-`Stage1-Unified v5` candidates from the wide pool
     (e.g. `48 + 32 -> 80`, `64 + 16 -> 80`, `72 + 8 -> 80`).
  2. `blend`: Combine legacy score/rank with `Stage1-Unified v5` (`z(legacy) + alpha * z(v5)`
     or `-log1p(leg_rk) + alpha * -log1p(v5_rk)`) across the wide pool and take top `k_member`.

Rescued candidates that already exist in `slots` (e.g. legacy rank `> 80`) preserve their
original slot features; genuinely new tail candidates inherit exact `(qid, formula) -> f0`
from `slots` (falling back to per-query median `f0`) and leave `q`/`prior` null for
`v10-Native`'s `Ceiling-Fixes v1` lower-quantile imputation (`z_q_null`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.inverse.data import FingerprintStore, fp_cache
from casmi.molgraph import GraphStore, graph_cache
from casmi.stage1_unified.eval import (
    encode_molecules_cached,
    encode_scans_packed,
    encode_scans_spectrum_store,
    load_stage1_unified,
)
from casmi.stage1_unified.model import Stage1UnifiedModel, score_scans_against_mols
from casmi.treecross.bienc import _madvise_random
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v10_native.serve import LEGACY_FORBIDDEN_SCORE_COLS, sanitize_v10_slots

DEFAULT_STAGE1_UNIFIED_CKPT: str = "runs/stage1_unified/v5/ema_final.pt"


@dataclass(frozen=True)
class Stage1RescoreConfig:
    """Configuration for `Stage1-v15-Rescore` candidate rescue into `v10-Native`."""

    pool_top_n: int = 1000
    mode: str = "union"  # "union" or "blend"
    k_member: int = 80
    k_legacy: int = 48
    blend_alpha: float = 0.50
    blend_kind: str = "zscore"  # "zscore" or "logrank"
    agg: str = "colbert"
    max_scans_per_query: int = 32
    chunk_mols: int = 3072


def zscore_per_query(values: np.ndarray, qids: np.ndarray, *, missing_fill: float = -10.0) -> np.ndarray:
    """Compute within-query z-scores (shift/scale invariant, NaN/Inf mapped to `missing_fill`)."""
    n = len(values)
    out = np.full(n, float(missing_fill), dtype=np.float64)
    if n == 0:
        return out
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    v_ord = values[order].astype(np.float64, copy=False)
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
    end = np.r_[beg[1:], n]
    for b, e in zip(beg, end, strict=True):
        seg = v_ord[b:e]
        fin = np.isfinite(seg)
        if not fin.any():
            continue
        mu = float(np.mean(seg[fin]))
        sd = float(np.std(seg[fin]))
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0
        out[order[b:e]] = np.where(fin, (seg - mu) / sd, float(missing_fill))
    return out


def compute_blended_score(
    legacy_scores: np.ndarray,
    v5_scores: np.ndarray,
    qids: np.ndarray,
    *,
    alpha: float = 0.50,
    kind: str = "zscore",
) -> np.ndarray:
    """Combine legacy Stage-1 score/rank with pure-physics `Stage1-Unified v5` score per query."""
    if kind == "zscore":
        return zscore_per_query(legacy_scores, qids) + float(alpha) * zscore_per_query(v5_scores, qids)
    if kind == "logrank":
        n = len(qids)
        out = np.full(n, -1e9, dtype=np.float64)
        if n == 0:
            return out
        order = np.argsort(qids, kind="mergesort")
        q_ord = qids[order]
        beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
        end = np.r_[beg[1:], n]
        for b, e in zip(beg, end, strict=True):
            idx = order[b:e]
            leg = np.where(np.isfinite(legacy_scores[idx]), legacy_scores[idx], -1e18)
            v5 = np.where(np.isfinite(v5_scores[idx]), v5_scores[idx], -1e18)
            leg_ord = np.argsort(-leg, kind="stable")
            v5_ord = np.argsort(-v5, kind="stable")
            leg_rk = np.empty(len(idx), dtype=np.float64)
            v5_rk = np.empty(len(idx), dtype=np.float64)
            leg_rk[leg_ord] = np.arange(1, len(idx) + 1, dtype=np.float64)
            v5_rk[v5_ord] = np.arange(1, len(idx) + 1, dtype=np.float64)
            out[idx] = -np.log1p(leg_rk) + float(alpha) * (-np.log1p(v5_rk))
        return out
    raise ValueError(f"Unsupported blend kind: {kind!r} (expected 'zscore' or 'logrank')")


@torch.no_grad()
def rescore_candidates_stage1_v5(
    candidates: pl.DataFrame,
    q_to_sids: dict[int, list[int]],
    device: torch.device,
    *,
    model: Stage1UnifiedModel | None = None,
    ckpt_path: Path | str = DEFAULT_STAGE1_UNIFIED_CKPT,
    spectra_store_dir: Path | None = None,
    packed_spectra_dir: Path | None = None,
    agg: str = "colbert",
    max_scans_per_query: int = 32,
    chunk_mols: int = 3072,
    block_queries: int = 32,
    compile_graph: bool = True,
) -> tuple[np.ndarray, dict]:
    """Score `candidates` (`qid`, `smiles`) with pure-physics `Stage1-Unified v5` using cached mol stores.

    Uses `fp_cache()` and `graph_cache()` so RDKit never runs on cached structures; any
    missing SMILES receive `-inf` (caller can lazily populate caches beforehand if needed).
    Returns `(scores_float32, perf_stats)` where `scores_float32` aligns 1:1 with `candidates`.
    """
    assert_no_forbidden_features(candidates.columns, context="stage1-v15-rescore-candidates")
    if "qid" not in candidates.columns or "smiles" not in candidates.columns:
        raise ValueError(f"candidates must contain 'qid' and 'smiles'; got {candidates.columns}")
    if (spectra_store_dir is None) == (packed_spectra_dir is None):
        raise ValueError("Provide exactly one of spectra_store_dir or packed_spectra_dir")

    t_start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if model is None:
        model = load_stage1_unified(Path(ckpt_path), device)
    model.eval()
    tau = float(model.tau().item())
    alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
    graph_fn = (
        torch.compile(model.encode_mol_graph, fullgraph=True)
        if (compile_graph and device.type == "cuda")
        else model.encode_mol_graph
    )

    n_rows = candidates.height
    if n_rows == 0:
        return np.zeros(0, dtype=np.float32), {
            "n_rows": 0,
            "n_scored": 0,
            "n_unique_mols": 0,
            "gpu_encode_s": 0.0,
            "score_s": 0.0,
            "total_s": 0.0,
            "mols_per_s": 0.0,
            "peak_vram_gib": 0.0,
        }

    qids = sorted({int(q) for q in candidates["qid"].unique().to_list()})
    t_spec0 = time.monotonic()
    if spectra_store_dir is not None:
        z_q_map = encode_scans_spectrum_store(
            model, qids, q_to_sids, spectra_store_dir, device, max_scans_per_query=max_scans_per_query
        )
    else:
        assert packed_spectra_dir is not None
        z_q_map = encode_scans_packed(
            model, qids, q_to_sids, packed_spectra_dir, device, max_scans_per_query=max_scans_per_query
        )
    spec_s = time.monotonic() - t_spec0

    # Lookup cached fingerprint and graph rows (zero RDKit on cached structures)
    fpc = fp_cache()
    gc_c = graph_cache()
    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gc_c)
    _madvise_random(fps.idx)
    _madvise_random(fps.val)
    _madvise_random(graphs.data)

    uniq_s = candidates["smiles"].unique()
    smi_map = (
        fpc.found(uniq_s)
        .rename({"row": "__fp_row"})
        .join(gc_c.found(uniq_s).rename({"row": "__g_row"}), on="smiles", how="inner")
    )
    mapped = (
        candidates.with_row_index("__orig_idx")
        .select("__orig_idx", pl.col("qid").cast(pl.Int64), "smiles")
        .join(smi_map, on="smiles", how="inner")
        .sort("qid")
    )

    scores = np.full(n_rows, -np.inf, dtype=np.float32)
    if mapped.is_empty():
        peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
        return scores, {
            "n_rows": n_rows,
            "n_scored": 0,
            "n_unique_mols": 0,
            "spec_encode_s": round(spec_s, 3),
            "gpu_encode_s": 0.0,
            "score_s": 0.0,
            "total_s": round(time.monotonic() - t_start, 3),
            "mols_per_s": 0.0,
            "peak_vram_gib": round(peak_vram, 4),
        }

    fp_arr = mapped["__fp_row"].to_numpy().astype(np.int64, copy=False)
    gr_arr = mapped["__g_row"].to_numpy().astype(np.int64, copy=False)
    q_arr = mapped["qid"].to_numpy()
    orig_idx = mapped["__orig_idx"].to_numpy()
    beg = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    end = np.r_[beg[1:], len(q_arr)]

    # Stream in query blocks so peak VRAM stays < 2 GiB while preserving high throughput
    gpu_encode_s = 0.0
    score_s = 0.0
    total_block_unique_mols = 0
    bq = max(int(block_queries), 1)
    for qb0 in range(0, len(beg), bq):
        qb1 = min(qb0 + bq, len(beg))
        r0 = int(beg[qb0])
        r1 = int(end[qb1 - 1])
        b_fp = fp_arr[r0:r1]
        b_gr = gr_arr[r0:r1]
        pair_key = b_fp * 1_000_000_000 + b_gr
        _, first_idx, inv_g = np.unique(pair_key, return_index=True, return_inverse=True)
        uniq_fp = b_fp[first_idx]
        uniq_gr = b_gr[first_idx]
        total_block_unique_mols += len(uniq_fp)

        z_m, z_mf, blk_gpu_s = encode_molecules_cached(
            model, graph_fn, fps, graphs, uniq_fp, uniq_gr, device, chunk_mols=chunk_mols
        )
        gpu_encode_s += blk_gpu_s

        t_sc0 = time.monotonic()
        for qi in range(qb0, qb1):
            b = int(beg[qi])
            e = int(end[qi])
            qid = int(q_arr[b])
            zq, zqf = z_q_map[qid]
            if zq.shape[0] == 0:
                continue
            m_idx = torch.from_numpy(inv_g[b - r0 : e - r0]).to(device, dtype=torch.long)
            sc = score_scans_against_mols(
                zq,
                z_m[m_idx],
                tau,
                agg=agg,
                z_scans_form=zqf,
                z_mols_form=(z_mf[m_idx] if z_mf is not None else None),
                alpha_form=alpha_f,
            )
            scores[orig_idx[b:e]] = sc.cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        score_s += time.monotonic() - t_sc0
        del z_m, z_mf

    total_s = time.monotonic() - t_start
    peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0

    perf = {
        "n_rows": n_rows,
        "n_scored": int(mapped.height),
        "n_missing_cache": int(n_rows - mapped.height),
        "n_unique_mols": int(total_block_unique_mols),
        "spec_encode_s": round(spec_s, 3),
        "gpu_encode_s": round(gpu_encode_s, 3),
        "score_s": round(score_s, 3),
        "total_s": round(total_s, 3),
        "mols_per_s": round(float(total_block_unique_mols) / max(gpu_encode_s, 1e-6), 1),
        "peak_vram_gib": round(peak_vram, 4),
    }
    return scores, perf


def fuse_stage1_rescore_slate(
    slots: pl.DataFrame,
    rescored_pool: pl.DataFrame,
    *,
    cfg: Stage1RescoreConfig | None = None,
    v5_score_col: str = "s1_v5_score",
    pool_legacy_col: str | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Fuse `Stage1-Unified v5` rescued candidates into `slots`'s `member` channel (ZERO `s2`/`pc_sids`).

    Preserves all non-member (`edit` and `written`) rows from `slots` untouched.
    In `union` mode:
      - Keeps top `cfg.k_legacy` `member` rows per query from `slots` ordered by `release` DESC.
      - Adds up to `cfg.k_member - cfg.k_legacy` novel highest-`v5_score_col` candidates per query
        from `rescored_pool` (deduplicated by `(qid, ik14)` against the kept legacy rows).
    In `blend` mode:
      - Ranks `rescored_pool` per query using `compute_blended_score(pool_legacy_col, v5_score_col, ...)`,
        and selects the top `cfg.k_member` candidates per query as the `member` channel.

    For rescued candidates already present in `slots` (e.g. legacy rank `> k_member`), their
    original `slots` columns (`q`, `prior`, `f0`, `a`, etc.) are preserved. For genuinely new
    tail candidates absent from `slots`, `f0` is inherited from `(qid, formula) -> max(f0)`
    (falling back to per-query median `f0`), while `q`/`prior` remain null so `v10-Native`
    applies `Ceiling-Fixes v1` (`z_q_null`). All legacy forbidden columns (`s2`, `s`, `e2e_*`,
    `tc_*`, `fwd*`) are stripped.
    """
    if cfg is None:
        cfg = Stage1RescoreConfig()
    assert_no_forbidden_features(slots.columns, context="stage1-rescore-slots")
    assert_no_forbidden_features(rescored_pool.columns, context="stage1-rescore-pool")
    if v5_score_col not in rescored_pool.columns:
        raise ValueError(f"rescored_pool missing {v5_score_col!r}; got {rescored_pool.columns}")
    for req in ("qid", "ik14", "smiles"):
        if req not in rescored_pool.columns:
            raise ValueError(f"rescored_pool missing required column {req!r}")
    if cfg.k_member < 1:
        raise ValueError(f"k_member must be >= 1, got {cfg.k_member}")
    if cfg.mode == "union" and not (0 <= cfg.k_legacy <= cfg.k_member):
        raise ValueError(f"union mode requires 0 <= k_legacy <= k_member, got {cfg.k_legacy} / {cfg.k_member}")

    clean_slots = sanitize_v10_slots(slots, context="stage1-rescore-slots")
    # Strip any legacy score columns from rescored_pool as well
    pool_drop = [c for c in rescored_pool.columns if c in LEGACY_FORBIDDEN_SCORE_COLS or c == "score"]
    # Keep pool_legacy_col only for blend calculation if explicitly requested
    keep_legacy = (
        rescored_pool[pool_legacy_col].to_numpy().astype(np.float64, copy=False)
        if (cfg.mode == "blend" and pool_legacy_col is not None and pool_legacy_col in rescored_pool.columns)
        else None
    )
    clean_pool = rescored_pool.drop([c for c in pool_drop if c in rescored_pool.columns]).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col(v5_score_col).cast(pl.Float64).alias("__v5"),
    )
    if "formula" not in clean_pool.columns:
        clean_pool = clean_pool.with_columns(pl.lit(None, dtype=pl.String).alias("formula"))

    # Channel purity guard: NEVER promote generated/edit rows into the DB `member` channel
    if "generated" in clean_pool.columns:
        gen_mask = ~clean_pool["generated"].fill_null(False).cast(pl.Boolean).to_numpy()
        clean_pool = clean_pool.filter(pl.Series(gen_mask))
        if keep_legacy is not None:
            keep_legacy = keep_legacy[gen_mask]

    # Deduplicate pool by (qid, ik14) keeping highest __v5 (or highest blend score)
    if cfg.mode == "blend":
        if keep_legacy is None:
            raise ValueError("blend mode requires pool_legacy_col present in rescored_pool")
        q_np = clean_pool["qid"].to_numpy()
        v5_np = clean_pool["__v5"].to_numpy()
        bl = compute_blended_score(keep_legacy, v5_np, q_np, alpha=cfg.blend_alpha, kind=cfg.blend_kind)
        clean_pool = clean_pool.with_columns(pl.Series("__rank_score", bl, dtype=pl.Float64))
    else:
        clean_pool = clean_pool.with_columns(pl.col("__v5").alias("__rank_score"))

    clean_pool = (
        clean_pool.sort(["qid", "__rank_score", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
    )

    # Split slots into member (~hyp) and non-member (edit / written)
    mem_slots = clean_slots.filter(~pl.col("hyp"))
    hyp_slots = clean_slots.filter(pl.col("hyp"))
    # Exclude any (qid, ik14) already in hyp_slots so edits/writes are NEVER promoted to member
    if hyp_slots.height > 0:
        clean_pool = clean_pool.join(hyp_slots.select("qid", "ik14").unique(), on=["qid", "ik14"], how="anti")

    # Lookup tables from existing slots for rescuing existing rows & inheriting formula f0
    slot_by_key = (
        clean_slots.sort(["qid", "release", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(subset=["qid", "ik14"], keep="first")
    )
    has_f0 = "f0" in clean_slots.columns
    has_formula = "formula" in clean_slots.columns
    f0_by_qf = (
        clean_slots.filter(pl.col("formula").is_not_null() & pl.col("f0").is_not_null())
        .group_by(["qid", "formula"])
        .agg(pl.col("f0").max().alias("__f0_qf"))
        if (has_f0 and has_formula)
        else None
    )
    f0_by_q = (
        clean_slots.filter(pl.col("f0").is_not_null())
        .group_by("qid")
        .agg(pl.col("f0").median().alias("__f0_qmed"))
        if has_f0
        else None
    )

    if cfg.mode == "union":
        k_v5 = cfg.k_member - cfg.k_legacy
        # 1. Keep top k_legacy legacy member rows per query
        legacy_kept = (
            mem_slots.sort(["qid", "release", "ik14"], descending=[False, True, False], nulls_last=True)
            .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True)
            .head(cfg.k_legacy)
            .with_columns(
                (-pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float64)).alias("release")
            )
        )
        # 2. Pick top k_v5 novel candidates per query from clean_pool not already in legacy_kept
        if k_v5 > 0:
            novel_pool = (
                clean_pool.join(legacy_kept.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
                .sort(["qid", "__rank_score", "ik14"], descending=[False, True, False], nulls_last=True)
                .group_by("qid", maintain_order=True)
                .head(k_v5)
            )
        else:
            novel_pool = clean_pool.head(0)
        base_kept = legacy_kept
        rank_offset = cfg.k_legacy
    elif cfg.mode == "blend":
        base_kept = mem_slots.head(0)
        novel_pool = (
            clean_pool.sort(["qid", "__rank_score", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(cfg.k_member)
        )
        rank_offset = 0
    else:
        raise ValueError(f"Unsupported mode: {cfg.mode!r} (expected 'union' or 'blend')")

    # Build rescued member rows with clean schema matching clean_slots
    n_from_slots = 0
    n_new_tail = 0
    if novel_pool.height > 0:
        novel_ranked = novel_pool.with_columns(
            (-(pl.lit(rank_offset) + pl.int_range(1, pl.len() + 1).over("qid")).cast(pl.Float64)).alias("__new_rel")
        )
        # Rows that already existed in clean_slots (e.g. legacy rank > k_legacy): preserve their features!
        reused = (
            slot_by_key.join(novel_ranked.select("qid", "ik14", "__new_rel"), on=["qid", "ik14"], how="inner")
            .with_columns(
                pl.col("__new_rel").alias("release"),
                pl.lit(True).alias("member"),
                pl.lit(False).alias("written"),
                pl.lit(False).alias("hyp"),
            )
            .drop("__new_rel")
        )
        n_from_slots = reused.height

        # Genuinely new tail rows absent from clean_slots
        new_tail = novel_ranked.join(reused.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
        n_new_tail = new_tail.height
        if n_new_tail > 0:
            if f0_by_qf is not None:
                new_tail = new_tail.join(f0_by_qf, on=["qid", "formula"], how="left")
            else:
                new_tail = new_tail.with_columns(pl.lit(None, dtype=pl.Float32).alias("__f0_qf"))
            if f0_by_q is not None:
                new_tail = new_tail.join(f0_by_q, on="qid", how="left")
            else:
                new_tail = new_tail.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("__f0_qmed"))

            tail_exprs: list[pl.Expr] = []
            for col_name, dtype in clean_slots.schema.items():
                if col_name == "qid":
                    tail_exprs.append(pl.col("qid").cast(dtype))
                elif col_name == "ik14":
                    tail_exprs.append(pl.col("ik14").cast(dtype))
                elif col_name == "smiles":
                    tail_exprs.append(pl.col("smiles").cast(dtype))
                elif col_name == "formula":
                    tail_exprs.append(pl.col("formula").cast(dtype))
                elif col_name == "release":
                    tail_exprs.append(pl.col("__new_rel").cast(dtype).alias("release"))
                elif col_name == "member":
                    tail_exprs.append(pl.lit(True).cast(dtype).alias("member"))
                elif col_name in ("written", "generated", "hyp", "in_library"):
                    tail_exprs.append(pl.lit(False).cast(dtype).alias(col_name))
                elif col_name == "f0":
                    tail_exprs.append(
                        pl.coalesce([pl.col("__f0_qf"), pl.col("__f0_qmed"), pl.lit(0.0)])
                        .cast(dtype)
                        .alias("f0")
                    )
                else:
                    tail_exprs.append(pl.lit(None, dtype=dtype).alias(col_name))
            new_tail_aligned = new_tail.select(tail_exprs)
            rescued_rows = pl.concat([reused.select(clean_slots.columns), new_tail_aligned], how="vertical")
        else:
            rescued_rows = reused.select(clean_slots.columns)
    else:
        rescued_rows = clean_slots.head(0)

    fused_members = pl.concat(
        [base_kept.select(clean_slots.columns), rescued_rows.select(clean_slots.columns)],
        how="vertical",
    )
    fused_all = pl.concat([fused_members, hyp_slots.select(clean_slots.columns)], how="vertical")
    stats = {
        "mode": cfg.mode,
        "k_member": cfg.k_member,
        "k_legacy": cfg.k_legacy if cfg.mode == "union" else 0,
        "legacy_kept_rows": base_kept.height,
        "rescued_from_slots_rows": n_from_slots,
        "rescued_new_tail_rows": n_new_tail,
        "fused_member_rows": fused_members.height,
        "hyp_rows_preserved": hyp_slots.height,
        "total_rows": fused_all.height,
    }
    return fused_all, stats
