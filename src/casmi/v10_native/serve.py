"""`v10-Native`: Zero-LightGBM, 100%-Coverage Stage-2 Serving Engine.

Architecture:
  1. `sanitize_v10_slots`: Enforces zero `pc_sids` and explicitly strips ALL legacy
     Stage-2 LightGBM (`s2`, `stage2_score`, `s`), legacy `e0` (`e2e_*`, `tc_*`), and
     standalone `Forward-v4/v5` (`fwd*`) columns so downstream code is mathematically
     invariant to them.
  2. `select_v10_native_slate`: Selects up to `K` (`K=64`) unique `metric_key` candidates
     per query across ALL three channels (DB shortlist `member`, guided edits
     `hyp & ~written`, and C3 writer hypotheses `written`) using channel-balanced quotas
     with greedy backfill and zero `s2` dependency.
  3. `pack_v10_native_candidates`: Ensures 100.0% of unique SMILES in the selected slate
     are packed into a `PackedStore` (reusing `casmi.molstore.mol_cache()` so RDKit runs
     at most once ever per structure) for fused FP16 `SpecUni` scoring.
  4. `score_v10_native_specuni`: Scores 100.0% of the slate in one T4-safe (`< 4 GiB`
     peak FP16 VRAM) sequential pass across the configured `SpecUni` ensemble (default:
     `v7_arch_c1_unified_v3` + `v15_clean_ce_rag6ep` + `v17_warm_phys_rag6ep` +
     `v6_rag6ep`), reading BOTH `specuni_rag` (with native `C1NeuralMatcher v3` readout)
     and Head-4 `specuni_p_absent`.
  5. `allocate_v10_native_slots`: Allocates the exact top-25 distinct `metric_key` slots
     per query using a low-DOF, shift-invariant within-channel logit (`z(specuni_rag)` +
     reliability-gated `c2` + `f0` + optional `a` on hypotheses) combined with a calibrated
     `p_absent` cross-channel posterior `(1 - pi(q)) * p^M_i` vs `pi(q) * p^H_j`.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.isoformer.library_data import LibrarySidecar
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
from casmi.specuni.eval import build_panel_bags_meta, score_specuni_panel
from casmi.specuni.train import _enable_cuda_fast_math, _maybe_compile_model
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.replay import issue_top25_from_scores, resolve_metric_keys
from casmi.v8_unify.serve_specuni import (
    _merge_heavy_chunk_scores,
    _split_heavy_bags_by_frags,
    _z_per_group,
    load_specuni_checkpoint,
)

# Default 4-model Stage-2b FP16 All-C1 SpecUni ensemble (`v10-RC2-Final` / `Alt4-V23-D10x1-V7-D10x3`, relative to repo root):
#   - data10x_v1_pf3_g8:       235k V4-clean physics + SpecDenoise ABC + PF3 g=8 C1 readout (#1 solo NP500 / W1)
#   - v7_arch_pf3_g8:          hard-isomer S3 raw-spectrum anchor + PF3 g=8 C1 readout + exact flash_entropy
#   - v23_scale384_zeroce_pf3: d_cross=384 (46.1M) Zero-CE Head-1 trunk + PF3 g=8 C1 readout
#   - data10x_v3_c1rag:        235k V4-clean + S3 FT + SpecDenoise ABC + C1 readout (#1 solo NP500 Flash-only)
DEFAULT_SPECUNI_CKPTS: tuple[str, ...] = (
    "runs/specuni/data10x_v1_pf3_g8/ema_stage2b.pt",
    "runs/specuni/v7_arch_pf3_g8/ema_stage2b.pt",
    "runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt",
    "runs/specuni/data10x_v3_c1rag/ema_stage2b.pt",
)
DEFAULT_C1_CKPT: str = "runs/c1_matcher/peakformer_v3/best.pt"
DEFAULT_SPECEMBED_CKPT: str = "runs/analogs/specembed_ann_v1/best.pt"
DEFAULT_SPECEMBED_INDEX: str = "data/cache/specembed_ann_v1_library_open_v2"
DEFAULT_SPECEMBED_V2_CKPT: str = "runs/analogs/specembed_ann_v2/best.pt"
DEFAULT_SPECEMBED_V2_INDEX: str = "data/cache/specembed_ann_v2_library_open_v2"
DEFAULT_LIBRARY_OPEN: str = "data/library_open_v2"
DEFAULT_LIBRARY_GNPS: str = DEFAULT_LIBRARY_OPEN

# Legacy Stage-2 LightGBM / e0 / Forward-v4/v5 columns explicitly stripped on entry
LEGACY_FORBIDDEN_SCORE_COLS: frozenset[str] = frozenset(
    {
        "s2",
        "stage2_score",
        "s",
        "e2e_score",
        "e2e_norag",
        "e2e_p_absent",
        "e2e_ll",
        "e2e_r_iso",
        "e2e_tta_score",
        "e2e_tta_stock",
        "e2e_v11_score",
        "tc_rag",
        "tc_norag",
        "tc_bi",
        "tc_tta_rag",
        "tc_tta_stock",
        "tc_v8_phys_rag",
        "fwd40_ll",
        "fwd40_tta_ll",
        "fwd40_stock_ll",
        "fwd40_unm_sum",
        "fwd40_unm_max",
        "fwd40_expl",
        "fwd40_bilat",
        "fwd44_ll",
        "fwd44_expl",
        "fwd45_ll",
        "fwd45_tta_ll",
        "fwd45_stock_ll",
        "fwd45_expl",
        "fwd5_ll",
        "fwd_family",
    }
)


@dataclass(frozen=True)
class V10NativeDecisionParams:
    """Low-DOF, shift-invariant decision parameters for `v10-Native` (ZERO `s2`/`e0`/`Fwd`).

    All parameters operate on within-query / within-formula z-scores, log-gaps, and
    calibrated probabilities, so scores are strictly invariant to affine shifts and
    require zero LightGBM or legacy engine columns.
    """

    # Within-channel reliability-gated c2 weight: w_c2(q) in [w_c2_lo, w_c2_hi]
    w_c2_lo: float = 0.55
    w_c2_hi: float = 1.65
    alpha_q: float = 0.80
    z_q_clip: float = 3.0
    z_q_null: float = -1.5
    gate_bias: float = -0.25
    gate_weights: tuple[float, float, float, float] = (0.35, 0.35, 0.50, 0.25)

    # Cross-formula prior, hypothesis A' writer prior, & optional spectral-analog Tanimoto channel
    w_f0: float = 0.45
    w_a_hyp: float = 0.35
    w_ana_tan: float = 0.0
    ana_s1_thresh: float = 0.50
    ana_s1_scale: float = 0.10

    # Calibrated cross-channel posterior: (1 - pi(q)) * softmax(u_M / tau_m) vs pi(q) * softmax(u_H / tau_h)
    tau_m: float = 0.85
    tau_h: float = 0.90
    pi_bias: float = -2.40
    w_pabs: float = 1.80
    w_hm_adv: float = 0.35
    w_m1_margin: float = 0.55
    w_f0_hm: float = 0.35
    pi_min: float = 0.01
    pi_max: float = 0.95

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> V10NativeDecisionParams:
        parsed = dict(d)
        if "gate_weights" in parsed and isinstance(parsed["gate_weights"], list):
            parsed["gate_weights"] = tuple(float(x) for x in parsed["gate_weights"])
        return cls(**parsed)


@dataclass(frozen=True)
class V10NativeConfig:
    """Configuration for the `v10-Native` 100%-coverage Stage-2 serving engine."""

    top_k: int = 96
    k_member: int = 80
    k_written: int = 8
    k_edit: int = 8
    top_slots: int = 25
    chunk_k: int = 32
    batch_queries: int = 2
    s_max: int = 12
    max_frags_per_unit: int = 120_000
    anchor_k: int = 8
    use_tta: bool = False
    rag_delta_cap: float | None = None
    rag_delta_floor: float | None = None
    c1_min_prob: float = 0.70
    decision: V10NativeDecisionParams = V10NativeDecisionParams()

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _log_softmax_per_group(values: np.ndarray, qids: np.ndarray, tau: float) -> np.ndarray:
    """Compute numerically stable within-query `log_softmax(values / tau)`."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    t = max(float(tau), 1e-4)
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    v_ord = values[order] / t
    i = 0
    while i < n:
        j = i + 1
        qi = q_ord[i]
        while j < n and q_ord[j] == qi:
            j += 1
        seg = v_ord[i:j]
        m = float(np.max(seg))
        lse = m + float(np.log(np.sum(np.exp(seg - m))))
        out[order[i:j]] = seg - lse
        i = j
    return out


def sanitize_v10_slots(slots: pl.DataFrame, *, context: str = "v10-native-slots") -> pl.DataFrame:
    """Validate zero `pc_sids` and strip ALL legacy Stage-2 LightGBM / `e0` / `Forward-v4/v5` columns.

    Guarantees by construction that `v10-Native` cannot read `s2`, `s`, `e2e_*`, `tc_*`, or `fwd*`.
    """
    assert_no_forbidden_features(slots.columns, context=context)
    drop_cols = [c for c in slots.columns if c in LEGACY_FORBIDDEN_SCORE_COLS]
    work = slots.drop(drop_cols) if drop_cols else slots
    if "qid" not in work.columns or "smiles" not in work.columns:
        raise ValueError(f"{context}: required columns ('qid', 'smiles') missing; found {work.columns}")
    exprs: list[pl.Expr] = [pl.col("qid").cast(pl.Int64)]
    if "ik14" not in work.columns:
        exprs.append(pl.lit("").alias("ik14"))
    if "written" not in work.columns:
        exprs.append(pl.lit(False).alias("written"))
    else:
        exprs.append(pl.col("written").fill_null(False).cast(pl.Boolean))
    if "member" not in work.columns:
        exprs.append((~pl.col("written").fill_null(False)).alias("member"))
    else:
        exprs.append(pl.col("member").fill_null(False).cast(pl.Boolean))
    if "generated" not in work.columns:
        exprs.append(pl.lit(False).alias("generated"))
    else:
        exprs.append(pl.col("generated").fill_null(False).cast(pl.Boolean))
    work = work.with_columns(exprs)
    if "hyp" not in work.columns:
        work = work.with_columns((~pl.col("member") | pl.col("written")).alias("hyp"))
    else:
        work = work.with_columns((~pl.col("member") | pl.col("written")).alias("hyp"))
    if "pmi" not in work.columns and "q" in work.columns and "prior" in work.columns:
        work = work.with_columns(
            (pl.col("q").cast(pl.Float64) - pl.col("prior").cast(pl.Float64)).alias("pmi")
        )
    return work


def _proposal_rank_expr(df: pl.DataFrame) -> pl.Expr:
    """Zero-`s2` proposal ordering expression for selecting the top-`K` candidate slate."""
    if "release" in df.columns:
        return pl.col("release").cast(pl.Float64).fill_nan(None)
    if "q" in df.columns:
        return pl.col("q").cast(pl.Float64).fill_nan(None)
    if "f0" in df.columns:
        return pl.col("f0").cast(pl.Float64).fill_nan(None)
    return pl.lit(0.0, dtype=pl.Float64)


def select_v10_native_slate(
    slots: pl.DataFrame,
    *,
    k: int = 96,
    k_member: int = 80,
    k_written: int = 8,
    k_edit: int = 8,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Select up to `k` unique `metric_key` candidates per query across ALL channels (ZERO `s2`).

    Channel-balanced quotas preserve DB shortlist (`member`), guided edits (`hyp & ~written`),
    and C3 writer hypotheses (`written`), with greedy backfill up to `k` unique `metric_key`s
    per query (preferring remaining members, then edits, then writes).
    Resolves `metric_key` ONLY on the small buffered candidate pool (`<= k + 32` per query)
    so RDKit never touches deep rank-400 tail rows.
    """
    if k < 1:
        raise ValueError(f"top_k must be >= 1, got {k}")
    clean = sanitize_v10_slots(slots, context="v10-native-select")
    if clean.is_empty():
        return clean.with_columns(pl.lit("", dtype=pl.String).alias("metric_key")), dict(key_map or {})

    work = clean.with_columns(
        _proposal_rank_expr(clean).alias("__prop"),
        pl.when(~pl.col("hyp"))
        .then(pl.lit(0, dtype=pl.Int8))
        .when(~pl.col("written"))
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(2, dtype=pl.Int8))
        .alias("__ch"),
    )
    # Pre-filter to a generous per-channel buffer before resolving RDKit metric_keys
    buf = 24
    m_pool = (
        work.filter(pl.col("__ch") == 0)
        .sort(["qid", "__prop", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(k + buf)
    )
    e_pool = (
        work.filter(pl.col("__ch") == 1)
        .sort(["qid", "__prop", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(max(k_edit + buf, k))
    )
    w_pool = (
        work.filter(pl.col("__ch") == 2)
        .sort(["qid", "__prop", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(max(k_written + buf, k))
    )
    # Priority order for metric_key deduplication: member (0) > edit (1) > written (2), then __prop DESC
    pooled = pl.concat([m_pool, e_pool, w_pool], how="vertical_relaxed")
    km = resolve_metric_keys(pooled["smiles"].unique().to_list(), key_map, workers=workers)
    pooled = (
        pooled.with_columns(pl.col("smiles").replace_strict(km, default="").alias("metric_key"))
        .filter(pl.col("metric_key") != "")
        .sort(["qid", "__ch", "__prop", "ik14"], descending=[False, False, True, False], nulls_last=True)
        .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
    )

    # Assign per-channel 1-based rank within each query
    pooled = pooled.with_columns(
        pl.int_range(1, pl.len() + 1).over(["qid", "__ch"]).alias("__ch_rk")
    )
    # Tier 0: within each channel's primary quota; Tier 1: backfill ordered by (channel priority, __prop DESC)
    in_quota = (
        ((pl.col("__ch") == 0) & (pl.col("__ch_rk") <= k_member))
        | ((pl.col("__ch") == 1) & (pl.col("__ch_rk") <= k_edit))
        | ((pl.col("__ch") == 2) & (pl.col("__ch_rk") <= k_written))
    )
    selected = (
        pooled.with_columns(
            pl.when(in_quota).then(pl.lit(0, dtype=pl.Int8)).otherwise(pl.lit(1, dtype=pl.Int8)).alias("__tier")
        )
        .sort(
            ["qid", "__tier", "__ch", "__prop", "ik14"],
            descending=[False, False, False, True, False],
            nulls_last=True,
        )
        .group_by("qid", maintain_order=True)
        .head(k)
        .drop(["__prop", "__ch", "__ch_rk", "__tier"])
        .sort(["qid", "ik14", "metric_key"])
    )
    return selected, km


def pack_v10_native_candidates(
    slate: pl.DataFrame,
    packed_dir: Path,
    *,
    workers: int = 4,
    log=None,
) -> tuple[pl.DataFrame, dict]:
    """Pack 100% of unique SMILES in `slate` into `packed_dir` using `casmi.molstore.mol_cache()`.

    Every distinct SMILES is featurized at most once ever in the shared molecule cache and packed
    into `packed_dir` (`PackedStore` layout). Returns `(slate_with_row, stats)` where rows with
    unfeaturizable SMILES (`status == 2`) are dropped so 100.0% of returned rows are scorable.
    """
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import pack_store
    from casmi.molstore import MolStore, mol_cache

    t0 = time.monotonic()
    uniq_smiles = list(dict.fromkeys(slate["smiles"].to_list()))
    if not uniq_smiles:
        return slate.with_columns(pl.lit(0, dtype=pl.Int64).alias("row")), {
            "unique_smiles": 0,
            "featurizable": 0,
            "dropped_unfeaturizable": 0,
            "pack_s": 0.0,
        }
    sm_ser = pl.Series(uniq_smiles, dtype=pl.String)
    rec_log = log if log is not None else (lambda _msg: None)
    located = sm_ser.to_frame("smiles").join(
        records(sm_ser, workers, rec_log),
        on="smiles",
        how="left",
        maintain_order="left",
    )
    mols = MolStore(mol_cache())
    idx_list = located["idx"].to_list()
    valid_smiles: list[str] = []
    refs: list[tuple[MolStore, int]] = []
    for smi, idx_val in zip(uniq_smiles, idx_list, strict=True):
        if idx_val is not None and int(idx_val) >= 0:
            valid_smiles.append(smi)
            refs.append((mols, int(idx_val)))
    if not refs:
        empty_df = slate.head(0).with_columns(pl.lit(0, dtype=pl.Int64).alias("row"))
        return empty_df, {
            "unique_smiles": len(uniq_smiles),
            "featurizable": 0,
            "dropped_unfeaturizable": slate.height,
            "rows_out": 0,
            "pack_s": round(time.monotonic() - t0, 2),
        }
    packed_dir.mkdir(parents=True, exist_ok=True)
    pack_store(refs, packed_dir)
    # Ensure packed.json carries a non-null rows_id so pack_live_library verifies row identity
    pj_path = packed_dir / "packed.json"
    pj = json.loads(pj_path.read_text())
    if not pj.get("rows_id"):
        import uuid

        pj["rows_id"] = uuid.uuid4().hex
        pj_path.write_text(json.dumps(pj, indent=2))
    ok = np.load(packed_dir / "status.npy") != 2
    row_of = {s: idx for idx, s in enumerate(valid_smiles)}
    row_arr = np.asarray([row_of.get(s, -1) for s in slate["smiles"].to_list()], dtype=np.int64)
    ok_mask = (row_arr >= 0) & ok[np.maximum(row_arr, 0)]
    out_df = slate.with_columns(pl.Series("row", row_arr, dtype=pl.Int64)).filter(pl.Series(ok_mask))
    stats = {
        "unique_smiles": len(uniq_smiles),
        "featurizable": int(ok.sum()),
        "dropped_unfeaturizable": int((~ok_mask).sum()),
        "rows_out": out_df.height,
        "pack_s": round(time.monotonic() - t0, 2),
    }
    return out_df, stats


def _center_global_scale(arr: np.ndarray, grp_ids: np.ndarray) -> np.ndarray:
    """Shift-center per query and divide by global std (preserves per-query Rank-1 confidence margins).

    Unlike per-query unit-variance z-scoring (`_z_per_group`), dividing by a single model-global
    temperature (`std(x - mean_q(x))`) retains exact per-model affine shift/scale invariance while
    preventing uncertain queries from being amplified to the same voting weight as confident ones.
    """
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    centered = np.empty(n, dtype=np.float64)
    order = np.argsort(grp_ids, kind="mergesort")
    g_ord = grp_ids[order]
    a_ord = a[order]
    i = 0
    while i < n:
        j = i + 1
        gi = g_ord[i]
        while j < n and g_ord[j] == gi:
            j += 1
        seg = a_ord[i:j]
        centered[order[i:j]] = seg - float(np.mean(seg))
        i = j
    sd = float(np.std(centered))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    return centered / sd


def _apply_rag_delta_guard(
    rag: np.ndarray,
    norag: np.ndarray,
    *,
    cap: float | None = None,
    floor: float | None = None,
) -> np.ndarray:
    """Bound a single model's RAG residual `rag - norag` before ensemble combination.

    Prevents nuclear Stage-2b C1/RAG false-positive logit spikes (`+10..+21`) from
    overriding physics scores or distorting per-model `global_sd` temperature scaling,
    while preserving exact shift invariance (`(rag + c) - (norag + c) == rag - norag`).
    """
    r = np.asarray(rag, dtype=np.float64)
    if cap is None and floor is None:
        return r
    nr = np.asarray(norag, dtype=np.float64)
    delta = r - nr
    if cap is not None:
        if float(cap) < 0.0:
            raise ValueError(f"rag_delta_cap must be >= 0, got {cap}")
        delta = np.minimum(delta, float(cap))
    if floor is not None:
        if float(floor) > 0.0:
            raise ValueError(f"rag_delta_floor must be <= 0, got {floor}")
        delta = np.maximum(delta, float(floor))
    return nr + delta


def combine_specuni_ensemble(
    per_rag: Sequence[np.ndarray],
    per_norag: Sequence[np.ndarray],
    per_fwd: Sequence[np.ndarray],
    per_pabs: Sequence[np.ndarray],
    grp_ids: np.ndarray,
    weights: Sequence[float] | None = None,
    *,
    mode: str = "global_sd",
    rag_delta_cap: float | None = None,
    rag_delta_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine per-model SpecUni outputs via shift-centered global-scale averaging (or legacy per-query z-score)."""
    n_models = len(per_rag)
    if n_models == 0:
        raise ValueError("combine_specuni_ensemble requires at least one model")
    if mode not in ("global_sd", "z_per_query"):
        raise ValueError(f"unsupported combine_specuni_ensemble mode: {mode!r}")
    if weights is None:
        w_arr = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if len(w_arr) != n_models or np.any(w_arr < 0) or float(w_arr.sum()) <= 0.0:
            raise ValueError(f"invalid SpecUni ensemble weights: {weights}")
        w_arr = w_arr / float(w_arr.sum())
    guarded_rag = [
        _apply_rag_delta_guard(r, nr, cap=rag_delta_cap, floor=rag_delta_floor)
        for r, nr in zip(per_rag, per_norag, strict=True)
    ]
    if n_models == 1:
        return (
            np.asarray(guarded_rag[0], dtype=np.float64),
            np.asarray(per_norag[0], dtype=np.float64),
            np.asarray(per_fwd[0], dtype=np.float64),
            np.asarray(per_pabs[0], dtype=np.float64),
        )
    norm_fn = _center_global_scale if mode == "global_sd" else _z_per_group
    out_rag = sum(w * norm_fn(a, grp_ids) for w, a in zip(w_arr, guarded_rag, strict=True))
    out_norag = sum(w * norm_fn(a, grp_ids) for w, a in zip(w_arr, per_norag, strict=True))
    out_fwd = sum(w * norm_fn(a, grp_ids) for w, a in zip(w_arr, per_fwd, strict=True))
    out_pabs = sum(w * a for w, a in zip(w_arr, per_pabs, strict=True))
    return out_rag, out_norag, out_fwd, out_pabs


def _peek_specuni_pack_sig(ckpt_path: Path) -> tuple[str, int, tuple[str, ...]]:
    """Read only `SpecUniConfig` via `mmap=True` (zero weight I/O) to group checkpoints by pack signature."""
    from casmi.specuni.config import SpecUniConfig

    p = check_unsealed(Path(ckpt_path))
    ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    return (str(getattr(cfg, "denoise_mode", "raw") or "raw"), int(cfg.p_max), tuple(cfg.adducts))


def score_v10_native_specuni(
    ckpt_paths: Path | Sequence[Path],
    packed_dir: Path,
    spectra_dir: Path,
    mat_cands: pl.DataFrame,
    pack_queries: pl.DataFrame,
    library_sidecar: LibrarySidecar | None,
    device: torch.device,
    *,
    c1_store: C1CandidateStore | None = None,
    id_col: str = "qid",
    chunk_k: int = 32,
    batch_queries: int = 2,
    s_max: int = 12,
    use_tta: bool = False,
    weights: Sequence[float] | None = None,
    max_frags_per_unit: int = 120_000,
    anchor_k: int = 8,
    per_model_out: dict[str, dict[str, np.ndarray]] | None = None,
    compile_model: bool = False,
    share_packed_inputs: bool = True,
    max_prepack_bytes: int = 900 * 1024 * 1024,
    rag_delta_cap: float | None = None,
    rag_delta_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fused T4-safe FP16 `SpecUni` ensemble scoring over 100.0% of `mat_cands`.

    Supports `SpecUni-C1-Unified v3` (`c1_store` automatically passed to checkpoints with
    `model.cfg.use_c1_readout=True`) alongside standard Stage-2b checkpoints, loading each
    model sequentially with explicit GPU memory reclamation to cap peak FP16 VRAM < 5 GiB.
    Groups checkpoints by `pack_sig = (denoise_mode, p_max, adducts)`, caches prepacked CPU
    chunks ONLY for signatures shared by >= 2 models under a strict `max_prepack_bytes`
    budget (< 1.2 GiB/shard at any panel size), and frees each signature's cache immediately
    after its last model finishes.

    Returns ``(specuni_rag, specuni_norag, specuni_fwd, specuni_p_absent, telemetry)``.
    """
    assert_no_forbidden_features(mat_cands.columns, context="v10-native-specuni-cands")
    assert_no_forbidden_features(pack_queries.columns, context="v10-native-specuni-queries")
    paths = [Path(ckpt_paths)] if isinstance(ckpt_paths, (str, Path)) else [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("score_v10_native_specuni requires at least one checkpoint path")
    if weights is None:
        w_arr = np.full(len(paths), 1.0 / len(paths), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if len(w_arr) != len(paths) or np.any(w_arr < 0) or float(w_arr.sum()) <= 0.0:
            raise ValueError(f"invalid SpecUni ensemble weights: {weights}")
        w_arr = w_arr / float(w_arr.sum())

    n_rows = mat_cands.height
    if n_rows == 0:
        empty = np.zeros(0, dtype=np.float64)
        if per_model_out is not None:
            for ckpt_p in paths:
                per_model_out[str(ckpt_p)] = {
                    "rag": empty.copy(),
                    "norag": empty.copy(),
                    "fwd": empty.copy(),
                    "p_absent": empty.copy(),
                }
        return empty, empty.copy(), empty.copy(), empty.copy(), {
            "wall_s": 0.0,
            "peak_vram_gib": 0.0,
            "prepacked_cache_peak_mib": 0.0,
            "rows_scored": 0,
            "rows_total": 0,
            "coverage": 1.0,
            "models": [],
        }

    t0 = time.monotonic()
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Use (id_col, row) as unique key so distinct stereoisomers / metric_keys sharing ik14 never collide
    key_cols = [id_col, "row"]
    keys_df = mat_cands.select(key_cols)
    grp_ids = mat_cands[id_col].to_numpy()

    n_models = len(paths)
    per_rag: list[np.ndarray | None] = [None] * n_models
    per_norag: list[np.ndarray | None] = [None] * n_models
    per_fwd: list[np.ndarray | None] = [None] * n_models
    per_pabs: list[np.ndarray | None] = [None] * n_models
    model_metas: list[dict | None] = [None] * n_models
    peak_vram_bytes = 0
    peak_prepack_bytes = 0

    normal_df, heavy_chunks = _split_heavy_bags_by_frags(
        mat_cands,
        packed_dir,
        id_col,
        max_frags_per_unit=max_frags_per_unit,
        anchor_k=anchor_k,
    )

    # Open PackedStore & PackedSpectra ONCE across the entire ensemble.
    unsealed_spec = check_unsealed(spectra_dir)
    unsealed_pack = check_unsealed(packed_dir)
    shared_store = PackedStore(unsealed_pack)
    shared_spectra_raw = PackedSpectra.load(unsealed_spec)

    # For batch_queries > 1, keep every GPU step strictly <= max_frags_per_unit (<= 120k frags):
    # bags <= max_frags_per_unit // batch_queries run batched with sort_by_cands=True, while
    # mid-sized normal bags (between half and full limit) run unchunked at batch_queries=1.
    eff_bq = max(1, int(batch_queries))
    if eff_bq > 1 and max_frags_per_unit > 0 and not normal_df.is_empty():
        rows_np = normal_df["row"].to_numpy()
        row_frags = (shared_store.frag_off[rows_np + 1] - shared_store.frag_off[rows_np]).astype(np.int64)
        bag_tot = (
            normal_df.select(id_col)
            .with_columns(pl.Series("__nf", row_frags))
            .group_by(id_col)
            .agg(pl.col("__nf").sum().alias("__tot"))
        )
        pair_limit = max(1, int(max_frags_per_unit) // eff_bq)
        single_ids = set(bag_tot.filter(pl.col("__tot") > pair_limit)[id_col].to_list())
        if single_ids:
            batched_df = normal_df.filter(~pl.col(id_col).is_in(sorted(single_ids)))
            single_df = normal_df.filter(pl.col(id_col).is_in(sorted(single_ids)))
        else:
            batched_df = normal_df
            single_df = normal_df.head(0)
    else:
        batched_df = normal_df
        single_df = normal_df.head(0)

    denoised_cache: dict[str, tuple[PackedSpectra, np.ndarray | None]] = {}
    bags_meta_cache: dict[tuple[str, int], list[dict]] = {}

    def _get_denoised(dmode: str) -> tuple[PackedSpectra, np.ndarray | None]:
        if dmode not in denoised_cache:
            dcfg = DenoiseConfig.from_mode(dmode)
            sp_d, orig_loc, _ = denoise_packed_spectra(shared_spectra_raw, dcfg)
            denoised_cache[dmode] = (sp_d, orig_loc)
        return denoised_cache[dmode]

    def _get_bags_meta(dmode: str, part_idx: int, part_df: pl.DataFrame) -> list[dict]:
        key = (dmode, part_idx)
        if key not in bags_meta_cache:
            sp_d, _ = _get_denoised(dmode)
            bags_meta_cache[key] = build_panel_bags_meta(pack_queries, part_df, sp_d, id_col=id_col, s_max=s_max)
        return bags_meta_cache[key]

    def _agg_scored(sc_df: pl.DataFrame) -> pl.DataFrame:
        norag_col = "specuni_tta_score" if (use_tta and "specuni_tta_score" in sc_df.columns) else "specuni_score"
        fwd_col = "specuni_tta_ll_fwd" if (use_tta and "specuni_tta_ll_fwd" in sc_df.columns) else "specuni_ll_fwd"
        pabs_col = "specuni_tta_p_absent" if (use_tta and "specuni_tta_p_absent" in sc_df.columns) else "specuni_p_absent"
        rag_col = (
            "specuni_tta_rag"
            if (use_tta and "specuni_tta_rag" in sc_df.columns)
            else ("specuni_rag" if "specuni_rag" in sc_df.columns else norag_col)
        )
        return sc_df.group_by(key_cols).agg(
            pl.col(rag_col).max().cast(pl.Float64).alias("__rag"),
            pl.col(norag_col).max().cast(pl.Float64).alias("__norag"),
            pl.col(fwd_col).max().cast(pl.Float64).alias("__fwd"),
            pl.col(pabs_col).first().cast(pl.Float64).alias("__pabs"),
        )

    def _score_part(
        cur_model,
        cur_c1: C1CandidateStore | None,
        cur_dmode: str,
        cur_sp_denoised: tuple[PackedSpectra, np.ndarray | None],
        cur_pack_sig: tuple,
        cur_cache: dict[tuple, tuple[list[tuple], bool]],
        allow_cache: bool,
        cache_state: list[int],
        part_df: pl.DataFrame,
        part_idx: int,
        part_bq: int,
    ) -> pl.DataFrame:
        nonlocal peak_prepack_bytes
        pk = (*cur_pack_sig, part_idx, int(part_bq))
        cached_entry = cur_cache.get(pk)
        if cached_entry is not None:
            cached_chunks, cached_complete = cached_entry
            collect_list = None
            pstats = None
            budget = None
        else:
            cached_chunks = None
            cached_complete = True
            rem = max_prepack_bytes - cache_state[0]
            if allow_cache and rem > 0:
                collect_list = []
                pstats = {}
                budget = rem
            else:
                collect_list = None
                pstats = None
                budget = None
        sc = score_specuni_panel(
            cur_model,
            pack_queries,
            part_df,
            unsealed_spec,
            unsealed_pack,
            device,
            id_col=id_col,
            batch_queries=part_bq,
            chunk_k=chunk_k,
            s_max=s_max,
            library_sidecar=library_sidecar,
            c1_store=cur_c1,
            use_tta=use_tta,
            denoise_mode=cur_dmode,
            store=shared_store,
            spectra_denoised=cur_sp_denoised,
            bags_meta=_get_bags_meta(cur_dmode, part_idx, part_df),
            prepacked_chunks=cached_chunks,
            prepacked_complete=cached_complete,
            collect_prepacked=collect_list,
            max_prepack_bytes=budget,
            prepack_stats=pstats,
            sort_by_cands=True,
        )
        if collect_list is not None and pstats is not None and len(collect_list) > 0:
            cur_cache[pk] = (collect_list, bool(pstats.get("complete", True)))
            cache_state[0] += int(pstats.get("bytes", 0))
            peak_prepack_bytes = max(peak_prepack_bytes, cache_state[0])
        return sc

    # Group checkpoints by pack_sig so shared signatures reuse prepacked CPU chunks under
    # a strict byte cap (< 1.2 GiB/shard) and release their cache immediately after the last model.
    sig_groups: dict[tuple, list[int]] = {}
    if share_packed_inputs and n_models > 1:
        for m_idx, ckpt_p in enumerate(paths):
            sig = _peek_specuni_pack_sig(ckpt_p)
            sig_groups.setdefault(sig, []).append(m_idx)
    else:
        for m_idx in range(n_models):
            sig_groups[(m_idx,)] = [m_idx]

    for m_indices in sig_groups.values():
        can_cache_group = bool(share_packed_inputs and len(m_indices) >= 2 and max_prepack_bytes > 0)
        prepacked_cache: dict[tuple, tuple[list[tuple], bool]] = {}
        cache_bytes_state = [0]

        for m_idx in m_indices:
            ckpt_p = paths[m_idx]
            t_m0 = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model, meta = load_specuni_checkpoint(ckpt_p, device)
            if compile_model:
                _maybe_compile_model(model, enable=True)
            uses_c1 = bool(getattr(model.cfg, "use_c1_readout", False))
            denoise_mode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
            meta["use_c1_readout"] = uses_c1
            meta["denoise_mode"] = denoise_mode
            active_c1 = c1_store if uses_c1 else None
            sp_denoised = _get_denoised(denoise_mode)
            pack_sig = (denoise_mode, int(model.cfg.p_max), tuple(model.cfg.adducts))
            model_peak_bytes = 0

            try:
                agg_parts: list[pl.DataFrame] = []
                if not batched_df.is_empty():
                    agg_parts.append(
                        _agg_scored(
                            _score_part(
                                model, active_c1, denoise_mode, sp_denoised, pack_sig,
                                prepacked_cache, can_cache_group, cache_bytes_state, batched_df, -1, eff_bq,
                            )
                        )
                    )
                if not single_df.is_empty():
                    agg_parts.append(
                        _agg_scored(
                            _score_part(
                                model, active_c1, denoise_mode, sp_denoised, pack_sig,
                                prepacked_cache, can_cache_group, cache_bytes_state, single_df, -2, 1,
                            )
                        )
                    )
                if heavy_chunks:
                    hc_aggs: list[pl.DataFrame] = []
                    for h_idx, h_cdf in enumerate(heavy_chunks):
                        hc_aggs.append(
                            _agg_scored(
                                _score_part(
                                    model, active_c1, denoise_mode, sp_denoised, pack_sig,
                                    prepacked_cache, can_cache_group, cache_bytes_state, h_cdf, h_idx, 1,
                                )
                            )
                        )
                    agg_parts.append(
                        _merge_heavy_chunk_scores(hc_aggs, key_cols, id_col, ("__rag", "__norag", "__fwd", "__pabs"))
                    )
                if device.type == "cuda":
                    model_peak_bytes = int(torch.cuda.max_memory_allocated(device))
                    peak_vram_bytes = max(peak_vram_bytes, model_peak_bytes)
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            meta["wall_s"] = round(time.monotonic() - t_m0, 2)
            meta["peak_vram_gib"] = round(model_peak_bytes / (1024**3), 3)
            model_metas[m_idx] = meta

            agg_df = pl.concat(agg_parts, how="vertical_relaxed") if len(agg_parts) > 1 else agg_parts[0]
            aligned = keys_df.join(agg_df, on=key_cols, how="left", maintain_order="left")
            rg_arr = aligned["__rag"].to_numpy().astype(np.float64, copy=True)
            nr_arr = aligned["__norag"].to_numpy().astype(np.float64, copy=True)
            fw_arr = aligned["__fwd"].to_numpy().astype(np.float64, copy=True)
            pa_arr = aligned["__pabs"].to_numpy().astype(np.float64, copy=True)

            for cname, arr in (("rag", rg_arr), ("norag", nr_arr), ("fwd", fw_arr), ("p_absent", pa_arr)):
                if not np.isfinite(arr).all():
                    n_bad = int((~np.isfinite(arr)).sum())
                    raise RuntimeError(
                        f"v10-Native SpecUni scoring produced {n_bad}/{n_rows} nonfinite values in {cname} for {ckpt_p}"
                    )

            per_rag[m_idx] = rg_arr
            per_norag[m_idx] = nr_arr
            per_fwd[m_idx] = fw_arr
            per_pabs[m_idx] = pa_arr

        # Release this pack_sig's cached chunks immediately before moving to the next signature.
        prepacked_cache.clear()
        gc.collect()

    denoised_cache.clear()
    bags_meta_cache.clear()

    per_rag_fin = [a for a in per_rag if a is not None]
    per_norag_fin = [a for a in per_norag if a is not None]
    per_fwd_fin = [a for a in per_fwd if a is not None]
    per_pabs_fin = [a for a in per_pabs if a is not None]
    model_metas_fin = [m for m in model_metas if m is not None]
    if per_model_out is not None:
        for m_idx, ckpt_p in enumerate(paths):
            per_model_out[str(ckpt_p)] = {
                "rag": per_rag_fin[m_idx],
                "norag": per_norag_fin[m_idx],
                "fwd": per_fwd_fin[m_idx],
                "p_absent": per_pabs_fin[m_idx],
            }

    out_rag, out_norag, out_fwd, out_pabs = combine_specuni_ensemble(
        per_rag_fin,
        per_norag_fin,
        per_fwd_fin,
        per_pabs_fin,
        grp_ids,
        weights=w_arr,
        rag_delta_cap=rag_delta_cap,
        rag_delta_floor=rag_delta_floor,
    )

    rows_scored = int(np.isfinite(out_rag).sum())
    wall_s = round(time.monotonic() - t0, 2)
    telemetry = {
        "wall_s": wall_s,
        "peak_vram_gib": round(peak_vram_bytes / (1024**3), 3),
        "prepacked_cache_peak_mib": round(peak_prepack_bytes / (1024**2), 2),
        "rows_scored": rows_scored,
        "rows_total": n_rows,
        "coverage": round(rows_scored / max(1, n_rows), 6),
        "chunk_k": int(chunk_k),
        "batch_queries": int(eff_bq),
        "s_max": int(s_max),
        "use_tta": bool(use_tta),
        "rag_delta_cap": float(rag_delta_cap) if rag_delta_cap is not None else None,
        "rag_delta_floor": float(rag_delta_floor) if rag_delta_floor is not None else None,
        "has_library_sidecar": bool(library_sidecar is not None),
        "has_c1_store": bool(c1_store is not None),
        "max_frags_per_unit": int(max_frags_per_unit),
        "single_normal_bags": int(single_df[id_col].n_unique()) if not single_df.is_empty() else 0,
        "heavy_chunks": len(heavy_chunks),
        "models": model_metas_fin,
    }
    return out_rag, out_norag, out_fwd, out_pabs, telemetry


def _z_col(
    df: pl.DataFrame,
    col: str,
    group: Sequence[str],
    *,
    clip_val: float = 5.0,
    null_z: float | None = None,
) -> np.ndarray:
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    grp = list(group)
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    z = (x - x.mean().over(grp)) / x.std().over(grp).fill_null(0.0).replace(0.0, 1.0)
    z_clipped = z.clip(-clip_val, clip_val)
    if null_z is not None:
        has_any = x.is_not_null().any().over(grp)
        z_out = (
            pl.when(x.is_not_null())
            .then(z_clipped)
            .when(has_any)
            .then(pl.lit(float(null_z)))
            .otherwise(pl.lit(0.0))
        )
        return df.select(z_out.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
    return df.select(z_clipped.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()


def allocate_v10_native_slots(
    scored_slate: pl.DataFrame,
    params: V10NativeDecisionParams | None = None,
    *,
    top_slots: int = 25,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[np.ndarray, pl.DataFrame, dict[str, str], dict]:
    """Low-DOF, shift-invariant posterior + calibrated `p_absent` 25-slot allocator.

    Requires 100.0% finite `specuni_rag` and `specuni_p_absent` coverage on `scored_slate`
    (zero fallback to `s2`/`e0`/LightGBM). Strictly enforces zero `pc_sids`, zero NaNs,
    and zero duplicate `metric_key`s in the emitted top-25 per query.

    Returns ``(final_scores, top25_df, key_map, diagnostics)``.
    """
    p = params if params is not None else V10NativeDecisionParams()
    clean = sanitize_v10_slots(scored_slate, context="v10-native-allocate")
    for req in ("specuni_rag", "specuni_p_absent"):
        if req not in clean.columns:
            raise ValueError(f"allocate_v10_native_slots requires column {req!r}")
    su_raw = clean["specuni_rag"].to_numpy().astype(np.float64, copy=False)
    pa_raw = clean["specuni_p_absent"].to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(su_raw).all():
        n_bad = int((~np.isfinite(su_raw)).sum())
        raise RuntimeError(f"v10-Native requires 100.0% finite specuni_rag coverage; found {n_bad} nonfinite rows")
    if not np.isfinite(pa_raw).all():
        n_bad = int((~np.isfinite(pa_raw)).sum())
        raise RuntimeError(f"v10-Native requires 100.0% finite specuni_p_absent; found {n_bad} nonfinite rows")

    n = clean.height
    if n == 0:
        empty_df = pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))})
        return np.zeros(0, dtype=np.float64), empty_df, dict(key_map or {}), {"rows": 0, "queries": 0}

    # Normalize specuni_rag per-channel (member vs hyp) so hyp offset does not compress member spread.
    # Normalize q/pmi within qid (not formula) with lower-tail null imputation and Winsorized clipping.
    z_su = _z_col(clean, "specuni_rag", ("qid", "hyp"), clip_val=5.0)
    z_q = _z_col(clean, "q", ("qid",), clip_val=p.z_q_clip, null_z=p.z_q_null)
    z_pmi = _z_col(clean, "pmi", ("qid",), clip_val=p.z_q_clip, null_z=p.z_q_null)

    # Query-level shift-invariant c2 reliability gate using corr(specuni_rag, q) (ZERO s2!)
    has_q = "q" in clean.columns
    has_pmi = "pmi" in clean.columns
    if has_q or has_pmi:
        q_expr = (
            pl.when(pl.col("q").is_finite()).then(pl.col("q").cast(pl.Float64)).otherwise(None)
            if has_q
            else pl.lit(None, dtype=pl.Float64)
        )
        pmi_expr = (
            pl.when(pl.col("pmi").is_finite()).then(pl.col("pmi").cast(pl.Float64)).otherwise(None)
            if has_pmi
            else pl.lit(None, dtype=pl.Float64)
        )
        rel_df = clean.select(
            "qid",
            pl.col("specuni_rag").cast(pl.Float64).alias("__su"),
            q_expr.alias("__q"),
            pmi_expr.alias("__pmi"),
        ).group_by("qid").agg(
            pmi_med=(pl.col("__pmi").median().fill_null(0.0) / 5.0).clip(-3.0, 3.0),
            pmi_max=(pl.col("__pmi").max().fill_null(0.0) / 8.0).clip(-3.0, 3.0),
            corr_su_q=pl.corr("__su", "__q").fill_null(0.0).fill_nan(0.0).clip(-1.0, 1.0),
            q_max=((pl.col("__q").max().fill_null(-10.0) + 10.0) / 10.0).clip(-3.0, 3.0),
        )
        r_aligned = clean.select("qid").join(rel_df, on="qid", how="left", maintain_order="left")
        R_mat = np.column_stack(
            [
                r_aligned["pmi_med"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                r_aligned["pmi_max"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                r_aligned["corr_su_q"].fill_null(0.0).fill_nan(0.0).to_numpy(),
                r_aligned["q_max"].fill_null(0.0).fill_nan(0.0).to_numpy(),
            ]
        )
        g_c2 = _sigmoid(p.gate_bias + R_mat @ np.asarray(p.gate_weights, dtype=np.float64))
        w_c2 = p.w_c2_lo + (p.w_c2_hi - p.w_c2_lo) * g_c2
        c2_sig = p.alpha_q * z_q + (1.0 - p.alpha_q) * z_pmi
    else:
        w_c2 = np.zeros(n, dtype=np.float64)
        c2_sig = np.zeros(n, dtype=np.float64)

    # Shift-invariant cross-formula f0 gap (0 where absent)
    if "f0" in clean.columns and p.w_f0 != 0.0:
        f0_v = pl.when(pl.col("f0").is_finite()).then(pl.col("f0").cast(pl.Float64)).otherwise(None)
        f0_gap = (
            clean.select(((f0_v - f0_v.max().over("qid")) / 5.0).clip(-4.0, 0.0).fill_null(0.0).fill_nan(0.0))
            .to_series()
            .to_numpy()
        )
    else:
        f0_gap = np.zeros(n, dtype=np.float64)

    # Optional A' series-held-out writer signal on hypotheses only
    hyp_mask = clean["hyp"].to_numpy().astype(bool)
    if "a" in clean.columns and p.w_a_hyp != 0.0 and hyp_mask.any():
        z_a = _z_col(clean, "a", ("qid",), clip_val=4.0)
        a_term = np.where(hyp_mask, p.w_a_hyp * z_a, 0.0)
    else:
        a_term = np.zeros(n, dtype=np.float64)

    # Optional gated spectral-analog Tanimoto channel (`ana_tan`, `ana_s1` from `casmi.analogs_c2`,
    # hinge-thresholded `t_min=0.30` + `withhold_own=True` for SwapGuard hubness immunity; 0 where absent)
    if "ana_tan" in clean.columns and p.w_ana_tan != 0.0:
        z_ana = _z_col(clean, "ana_tan", ("qid",), clip_val=3.0, null_z=-1.0)
        if "ana_s1" in clean.columns and p.ana_s1_scale > 0.0:
            s1_arr = clean["ana_s1"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy()
            g_ana = _sigmoid((s1_arr - p.ana_s1_thresh) / p.ana_s1_scale)
        else:
            g_ana = np.ones(n, dtype=np.float64)
        ana_term = p.w_ana_tan * g_ana * z_ana
    else:
        ana_term = np.zeros(n, dtype=np.float64)

    # Within-channel unified logit (100% SpecUni-anchored)
    u = z_su + w_c2 * c2_sig + p.w_f0 * f0_gap + a_term + ana_term

    # Calibrated cross-channel posterior allocation: (1 - pi(q)) * p^M_i vs pi(q) * p^H_j
    qids = clean["qid"].to_numpy()
    m_mask = ~hyp_mask
    log_p = np.full(n, -1e9, dtype=np.float64)
    if m_mask.any():
        log_p[m_mask] = _log_softmax_per_group(u[m_mask], qids[m_mask], p.tau_m)
    if hyp_mask.any():
        log_p[hyp_mask] = _log_softmax_per_group(u[hyp_mask], qids[hyp_mask], p.tau_h)

    # Query-level absence posterior pi(q) from SpecUni Head-4 p_absent + direct cross-channel SpecUni comparison
    f0_sel = (
        pl.when(pl.col("f0").is_finite()).then(pl.col("f0").cast(pl.Float64)).otherwise(None)
        if "f0" in clean.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    q_work = clean.select(
        "qid",
        "hyp",
        pl.col("specuni_rag").cast(pl.Float64).alias("__su"),
        pl.col("specuni_p_absent").cast(pl.Float64).alias("__pa"),
        f0_sel.alias("__f0"),
    ).with_columns(pl.Series("__u", u))

    q_std = q_work.group_by("qid").agg(
        su_sd=pl.col("__su").std().fill_null(1.0).replace(0.0, 1.0),
        pabs_q=pl.col("__pa").first().clip(0.0, 1.0),
    )
    m_top = (
        q_work.filter(~pl.col("hyp"))
        .sort(["qid", "__u"], descending=[False, True])
        .group_by("qid")
        .agg(
            m_cnt=pl.len(),
            m1_su=pl.col("__su").first(),
            m2_su=pl.col("__su").slice(1, 1).first(),
            m1_f0=pl.col("__f0").first(),
        )
    )
    h_top = (
        q_work.filter(pl.col("hyp"))
        .sort(["qid", "__u"], descending=[False, True])
        .group_by("qid")
        .agg(
            h_cnt=pl.len(),
            h1_su=pl.col("__su").first(),
            h1_f0=pl.col("__f0").first(),
        )
    )
    q_abs = (
        q_std.join(m_top, on="qid", how="left")
        .join(h_top, on="qid", how="left")
        .with_columns(
            m_cnt=pl.col("m_cnt").fill_null(0),
            h_cnt=pl.col("h_cnt").fill_null(0),
            pabs_c=(pl.col("pabs_q") - 0.5).fill_null(0.0),
            su_hm_adv=((pl.col("h1_su") - pl.col("m1_su")) / pl.col("su_sd")).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
            su_m1_margin=((pl.col("m1_su") - pl.col("m2_su")) / pl.col("su_sd")).clip(0.0, 4.0).fill_null(0.0).fill_nan(0.0),
            f0_hm_gap=((pl.col("h1_f0") - pl.col("m1_f0")) / 5.0).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
        )
    )
    pi_logit = (
        p.pi_bias
        + p.w_pabs * q_abs["pabs_c"].to_numpy()
        + p.w_hm_adv * q_abs["su_hm_adv"].to_numpy()
        - p.w_m1_margin * q_abs["su_m1_margin"].to_numpy()
        + p.w_f0_hm * q_abs["f0_hm_gap"].to_numpy()
    )
    pi_q = np.clip(_sigmoid(pi_logit), p.pi_min, p.pi_max)
    q_abs = q_abs.with_columns(pl.Series("__pi", pi_q))

    q_join = clean.select("qid").join(
        q_abs.select("qid", "__pi", "m_cnt", "h_cnt"),
        on="qid",
        how="left",
        maintain_order="left",
    )
    pi_row = q_join["__pi"].to_numpy()
    both_ch = (q_join["m_cnt"].to_numpy() > 0) & (q_join["h_cnt"].to_numpy() > 0)
    ch_prior = np.where(
        both_ch,
        np.where(hyp_mask, np.log(pi_row), np.log(1.0 - pi_row)),
        0.0,
    )
    final_scores = ch_prior + log_p

    if not np.isfinite(final_scores).all():
        n_bad = int((~np.isfinite(final_scores)).sum())
        raise RuntimeError(f"v10-Native slot allocation produced {n_bad} nonfinite scores")

    top25, km = issue_top25_from_scores(
        clean,
        final_scores,
        key_map=key_map,
        k=top_slots,
        head_limit=max(top_slots + 16, 64),
        workers=workers,
    )

    # Strict post-issuance invariants: 0 duplicate metric_keys per query
    dup_qids = 0
    for sm_list in top25["smiles"].to_list():
        mkeys = [km.get(s, "") for s in sm_list]
        if len(mkeys) != len(set(mkeys)) or any(not mk for mk in mkeys):
            dup_qids += 1
    if dup_qids > 0:
        raise RuntimeError(f"v10-Native emitted duplicate or empty metric_keys on {dup_qids} queries")

    diag = {
        "rows_scored": n,
        "queries": int(top25.height),
        "coverage": 1.0,
        "member_rows": int(m_mask.sum()),
        "hyp_rows": int(hyp_mask.sum()),
        "written_rows": int(clean["written"].sum()),
        "w_c2_p10": round(float(np.quantile(w_c2, 0.10)), 4),
        "w_c2_p50": round(float(np.quantile(w_c2, 0.50)), 4),
        "w_c2_p90": round(float(np.quantile(w_c2, 0.90)), 4),
        "pi_p10": round(float(np.quantile(pi_q, 0.10)), 4),
        "pi_p50": round(float(np.quantile(pi_q, 0.50)), 4),
        "pi_p90": round(float(np.quantile(pi_q, 0.90)), 4),
        "p_absent_mean": round(float(np.mean(q_abs["pabs_q"].to_numpy())), 4),
        "dup_metric_key_qids": dup_qids,
    }
    return final_scores, top25, km, diag


def _is_supported_formula(text: str | None) -> bool:
    """Return True iff `text` is a non-empty formula whose elements all lie in `casmi.chem.ELEMENTS`."""
    if not text:
        return False
    from casmi.chem import ELEMENTS, parse_formula

    try:
        counts = parse_formula(str(text))
    except Exception:
        return False
    if not counts or not (0 < sum(counts.values()) < (1 << 15)):
        return False
    elem_set = frozenset(ELEMENTS)
    return all((el in elem_set) and (cnt > 0) for el, cnt in counts.items())


def _filter_valid_live_candidates(mat_slate: pl.DataFrame, *, workers: int = 4) -> tuple[pl.DataFrame, dict[str, int]]:
    """Drop rows whose formula is empty/unsupported or whose SMILES fail `morgan_cache` (`-1`)."""
    from casmi.chem import morgan_cache

    if mat_slate.is_empty():
        return mat_slate, {"dropped_bad_formula": 0, "dropped_bad_morgan": 0}

    n0 = mat_slate.height
    form_ok = [_is_supported_formula(f) for f in mat_slate["formula"].to_list()]
    work = mat_slate.filter(pl.Series(form_ok, dtype=pl.Boolean))
    dropped_formula = n0 - work.height
    if work.is_empty():
        return work, {"dropped_bad_formula": dropped_formula, "dropped_bad_morgan": 0}

    uniq_sm = work["smiles"].unique().to_list()
    m_rows = morgan_cache().rows(pl.Series(uniq_sm, dtype=pl.String), workers=workers)
    good_sm = {s for s, r in zip(uniq_sm, np.asarray(m_rows).tolist(), strict=True) if int(r) >= 0}
    n1 = work.height
    if len(good_sm) < len(uniq_sm):
        work = work.filter(pl.col("smiles").is_in(sorted(good_sm)))
    dropped_morgan = n1 - work.height
    return work, {"dropped_bad_formula": dropped_formula, "dropped_bad_morgan": dropped_morgan}


def _filter_readable_pack_queries(
    pack_queries: pl.DataFrame,
    sel_qids: list[int],
    spectra_dir: Path,
    query_store_dir: Path | None,
) -> pl.DataFrame:
    """Filter `pack_queries` to `sel_qids` with >=1 readable, non-empty, kept scan."""
    kept = np.load(check_unsealed(spectra_dir) / "kept.npy").astype(bool, copy=False)
    valid_scan_mask = kept.copy()
    if query_store_dir is not None:
        from casmi.omni.evaluate import readable_spectra
        from casmi.spectra import SpectrumStore

        q_store = SpectrumStore(check_unsealed(query_store_dir))
        n_peaks = np.diff(q_store.peak_off)
        precursor_ok = np.isfinite(q_store.precursor_mz) & (q_store.precursor_mz > 0)
        store_ok = readable_spectra(q_store, high_res_only=True) & (n_peaks > 0) & precursor_ok
        if len(store_ok) == len(valid_scan_mask):
            valid_scan_mask &= store_ok

    q_sub = (
        pack_queries.with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(sel_qids))
        .sort("qid")
    )
    if q_sub.is_empty():
        return q_sub
    n_mask = len(valid_scan_mask)
    cleaned_scans = [
        list(dict.fromkeys(int(s) for s in (sp or []) if 0 <= int(s) < n_mask and bool(valid_scan_mask[int(s)])))
        for sp in q_sub["spectra"].to_list()
    ]
    return q_sub.with_columns(pl.Series("spectra", cleaned_scans, dtype=pl.List(pl.Int64))).filter(
        pl.col("spectra").list.len() > 0
    )


def _ensure_nonnull_formulas(mat_slate: pl.DataFrame) -> pl.DataFrame:
    """Guarantee every packed row in `mat_slate` has a consistent, non-null molecular formula.

    `pack_live_library` requires every candidate to bind a non-null `formula` and requires
    every packed graph `row` (unique SMILES) to map to a single consistent `formula`.
    Written/edit hypotheses absent from Stage-2 `ranked.parquet` often arrive with null
    `formula`, so we first propagate any existing non-null formula by `row` and compute
    RDKit `CalcMolFormula` once per remaining unique SMILES.
    """
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if mat_slate.is_empty():
        if "formula" in mat_slate.columns:
            return mat_slate.with_columns(pl.col("formula").cast(pl.String))
        return mat_slate.with_columns(pl.lit("", dtype=pl.String).alias("formula"))

    if "formula" in mat_slate.columns:
        row_form = (
            mat_slate.filter(pl.col("formula").is_not_null() & (pl.col("formula").cast(pl.String).str.len_bytes() > 0))
            .group_by("row")
            .agg(pl.col("formula").cast(pl.String).first().alias("_row_formula"))
        )
        base = mat_slate.join(row_form, on="row", how="left")
    else:
        base = mat_slate.with_columns(pl.lit(None, dtype=pl.String).alias("_row_formula"))

    missing_rows = (
        base.filter(pl.col("_row_formula").is_null())
        .select("row", "smiles")
        .unique("row", keep="first")
    )
    if missing_rows.height > 0:
        row_ids: list[int] = []
        formulas: list[str] = []
        for r_id, smi in missing_rows.iter_rows():
            mol = Chem.MolFromSmiles(str(smi)) if smi else None
            form = CalcMolFormula(mol) if mol is not None else ""
            row_ids.append(int(r_id))
            formulas.append(form)
        computed = pl.DataFrame(
            {"row": pl.Series(row_ids, dtype=base.schema["row"]), "_calc_formula": pl.Series(formulas, dtype=pl.String)}
        )
        base = base.join(computed, on="row", how="left").with_columns(
            pl.coalesce(["_row_formula", "_calc_formula"]).fill_null("").alias("formula")
        ).drop("_row_formula", "_calc_formula")
    else:
        base = base.with_columns(pl.col("_row_formula").fill_null("").alias("formula")).drop("_row_formula")
    return base


def _write_empty_v10_outputs(
    *,
    out_dir: Path,
    mat_slate: pl.DataFrame,
    ckpt_paths: Sequence[Path],
    cfg: V10NativeConfig,
    sel_s: float,
    pack_stats: dict,
    t0: float,
    per_model_out: dict[str, dict[str, np.ndarray]] | None,
    skip_allocation: bool,
    reason: str,
    filter_stats: dict[str, int] | None = None,
) -> dict:
    empty_f64 = pl.Series([], dtype=pl.Float64)
    if per_model_out is not None:
        for ckpt_p in ckpt_paths:
            per_model_out[str(ckpt_p)] = {
                "rag": np.zeros(0, dtype=np.float64),
                "norag": np.zeros(0, dtype=np.float64),
                "fwd": np.zeros(0, dtype=np.float64),
                "p_absent": np.zeros(0, dtype=np.float64),
            }
    scored_empty = mat_slate.head(0).with_columns(
        empty_f64.alias("specuni_rag"),
        empty_f64.alias("specuni_norag"),
        empty_f64.alias("specuni_fwd"),
        empty_f64.alias("specuni_p_absent"),
        empty_f64.alias("v10_score"),
    )
    scored_empty.write_parquet(out_dir / "scored_slate.parquet")
    if skip_allocation:
        pm_cols = []
        for m_i in range(len(ckpt_paths)):
            for suffix in ("rag", "norag", "fwd", "pabs"):
                pm_cols.append(empty_f64.alias(f"__m{m_i}_{suffix}"))
        mat_slate.head(0).with_columns(pm_cols).write_parquet(out_dir / "shard_scores.parquet")
    pl.DataFrame(
        schema={"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "score": pl.Float64}
    ).write_parquet(out_dir / "answers.parquet")
    pl.DataFrame(
        {"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))}
    ).write_parquet(out_dir / "top25.parquet")
    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "format": "casmi-v10-native-serve-v1",
        "zero_lgbm": True,
        "zero_legacy_s2": True,
        "zero_legacy_e0": True,
        "zero_standalone_forward": True,
        "empty_slate": True,
        "empty_reason": reason,
        "config": cfg.to_dict(),
        "selection_s": sel_s,
        "pack": pack_stats,
        "live_filter": filter_stats,
        "union_rag_s": 0.0,
        "union_rag": None,
        "ana_c2": None,
        "library_sidecar_s": 0.0,
        "c1_live_s": 0.0,
        "c1_live": None,
        "specuni": {
            "wall_s": 0.0,
            "peak_vram_gib": 0.0,
            "prepacked_cache_peak_mib": 0.0,
            "rows_scored": 0,
            "rows_total": 0,
            "coverage": 1.0,
            "models": [],
        },
        "decision_s": 0.0,
        "decision": {"rows": 0, "queries": 0},
        "wall_s": wall_s,
    }
    (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
    return summary


def serve_v10_native(
    *,
    slots: pl.DataFrame,
    pack_queries: pl.DataFrame,
    spectra_dir: Path,
    ckpt_paths: Sequence[Path],
    device: torch.device,
    out_dir: Path,
    config: V10NativeConfig | None = None,
    workers: int = 4,
    query_store_dir: Path | None = None,
    reference_root: Path | None = None,
    hybrid_hits: Path | None = None,
    hybrid_queries: Path | None = None,
    specembed_ckpt: Path | None = None,
    specembed_index_dir: Path | None = None,
    flash_reference_root: Path | None = None,
    rag_exclude_keys: set[str] | None = None,
    union_se_top: int = 32,
    union_fl_top: int = 16,
    c1_store: C1CandidateStore | None = None,
    c1_ckpt: Path | None = None,
    c1_corpus_dir: Path | None = None,
    c1_exclude_keys: set[str] | None = None,
    c1_allow_cross_polarity: bool = True,
    per_model_out: dict[str, dict[str, np.ndarray]] | None = None,
    extra_c1_passes: Sequence[tuple[str, Path, Sequence[Path]]] | None = None,
    extra_c1_min_probs: Sequence[float] | None = None,
    extra_c1_out: dict[str, dict] | None = None,
    force_fp16: bool = True,
    preselected_slate: pl.DataFrame | None = None,
    skip_allocation: bool = False,
) -> dict:
    """End-to-end `v10-Native` Zero-LGBM 100%-coverage Stage-2 serving pipeline.

    1. Strips all legacy (`s2`, `s`, `e0`, `Forward-v4/v5`) columns & verifies zero `pc_sids`.
    2. Selects up to `top_k` (`96`) unique `metric_key` candidates per query across ALL
       channels (DB shortlist + guided edits + C3 writer hypotheses), or reuses `preselected_slate`.
    3. Packs 100% of selected unique SMILES into a `PackedStore` (reusing `mol_cache()`),
       dropping 0-readable-scan queries and unfeaturizable / unsupported-element candidates cleanly.
    4. Optionally builds live Flash v3 `LibrarySidecar` (and live V4-clean `C1CandidateStore`
       when `c1_ckpt` is provided) over the exact 100%-covered slate with unique per-`(qid, row)`
       keys so stereoisomer/tautomer `(qid, ik14)` collisions never drop a candidate.
    5. Runs fused FP16 `SpecUni` scoring across all checkpoints (`< 5 GiB` peak VRAM).
    6. Allocates exact top-25 distinct `metric_key` slots per query via low-DOF posterior +
       calibrated `p_absent` (or writes raw per-model shard arrays when `skip_allocation=True`).
    """
    cfg = config if config is not None else V10NativeConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if force_fp16 and device.type == "cuda":
        from casmi.isoformer.kaggle_serve import configure_fp16

        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)

    # 1. Channel-balanced top-K unique metric_key selection (ZERO s2) or reuse preselected_slate
    t_sel = time.monotonic()
    if preselected_slate is not None:
        slate = sanitize_v10_slots(preselected_slate, context="v10-native-preselected")
        if "metric_key" not in slate.columns:
            km = resolve_metric_keys(slate["smiles"].unique().to_list(), workers=workers)
            slate = slate.with_columns(pl.col("smiles").replace_strict(km, default="").alias("metric_key")).filter(
                pl.col("metric_key") != ""
            )
        else:
            km = dict(slate.select("smiles", "metric_key").unique().iter_rows())
    else:
        slate, km = select_v10_native_slate(
            slots,
            k=cfg.top_k,
            k_member=cfg.k_member,
            k_written=cfg.k_written,
            k_edit=cfg.k_edit,
            workers=workers,
        )
    sel_s = round(time.monotonic() - t_sel, 2)

    if slate.is_empty():
        return _write_empty_v10_outputs(
            out_dir=out_dir,
            mat_slate=slate.with_columns(pl.lit(0, dtype=pl.Int64).alias("row")),
            ckpt_paths=ckpt_paths,
            cfg=cfg,
            sel_s=sel_s,
            pack_stats={"unique_smiles": 0, "featurizable": 0, "dropped_unfeaturizable": 0, "rows_out": 0, "pack_s": 0.0},
            t0=t0,
            per_model_out=per_model_out,
            skip_allocation=skip_allocation,
            reason="empty_selected_slate",
        )

    with TemporaryDirectory(prefix="v10-native-pack-", dir=out_dir) as tmp:
        tmp_p = Path(tmp)
        mat_dir = tmp_p / "mat"
        mat_dir.mkdir(parents=True, exist_ok=True)
        packed_dir = mat_dir / "packed"

        # 2. Pack 100% of unique SMILES in slate
        mat_slate, pack_stats = pack_v10_native_candidates(slate, packed_dir, workers=workers)
        if mat_slate.is_empty():
            return _write_empty_v10_outputs(
                out_dir=out_dir,
                mat_slate=mat_slate,
                ckpt_paths=ckpt_paths,
                cfg=cfg,
                sel_s=sel_s,
                pack_stats=pack_stats,
                t0=t0,
                per_model_out=per_model_out,
                skip_allocation=skip_allocation,
                reason="all_candidates_failed_packing",
            )

        # Drop any 0-readable-scan queries from mat_slate before building mat_dir / live_library
        sel_qids = sorted(mat_slate["qid"].unique().to_list())
        q_sub = _filter_readable_pack_queries(pack_queries, sel_qids, spectra_dir, query_store_dir)
        valid_qids = sorted(q_sub["qid"].unique().to_list())
        mat_slate = mat_slate.filter(pl.col("qid").is_in(valid_qids))
        if mat_slate.is_empty():
            return _write_empty_v10_outputs(
                out_dir=out_dir,
                mat_slate=mat_slate,
                ckpt_paths=ckpt_paths,
                cfg=cfg,
                sel_s=sel_s,
                pack_stats=pack_stats,
                t0=t0,
                per_model_out=per_model_out,
                skip_allocation=skip_allocation,
                reason="zero_readable_scan_queries",
            )

        # Always guarantee non-null formulas so neither live_library nor build_panel_bags_meta sees NULL formulas
        mat_slate = _ensure_nonnull_formulas(mat_slate)

        # 3. Optional live LibrarySidecar v3 over the exact 100%-covered packed slate
        #    Supports Union RAG (`SpecEmbed-ANN v1/v2` top-32 + `FlashHybrid` top-16 -> top-25 V4-clean donors)
        #    against `reference_root` (`data/library_open_v2`), or direct `hybrid_hits`.
        lib_sidecar: LibrarySidecar | None = None
        lib_wall_s = 0.0
        union_rag_s = 0.0
        union_rag_tel: dict | None = None
        live_filter_stats: dict[str, int] | None = None
        use_union_rag = bool(
            query_store_dir is not None
            and reference_root is not None
            and specembed_ckpt is not None
            and specembed_index_dir is not None
        )
        want_live_lib = use_union_rag or (
            query_store_dir is not None
            and reference_root is not None
            and hybrid_hits is not None
        )
        if want_live_lib:
            # Filter out candidates with unsupported elements / empty formula / morgan_cache=-1 before build_live_library
            mat_slate, live_filter_stats = _filter_valid_live_candidates(mat_slate, workers=workers)
            if mat_slate.is_empty():
                return _write_empty_v10_outputs(
                    out_dir=out_dir,
                    mat_slate=mat_slate,
                    ckpt_paths=ckpt_paths,
                    cfg=cfg,
                    sel_s=sel_s,
                    pack_stats=pack_stats,
                    t0=t0,
                    per_model_out=per_model_out,
                    skip_allocation=skip_allocation,
                    reason="all_candidates_filtered_before_live_library",
                    filter_stats=live_filter_stats,
                )
            active_qids = sorted(mat_slate["qid"].unique().to_list())
            q_sub = q_sub.filter(pl.col("qid").is_in(active_qids)).sort("qid")

            t_lib = time.monotonic()
            from casmi import receipt
            from casmi.e2s.kpack import rows_id as _kpack_rows_id
            from casmi.isoformer.library_live import build_live_library, hybrid_binding
            from casmi.v8_unify.serve_engines import upgrade_live_library_to_v3

            # Symlink spectra and write minimal build.json so pack_live_library verifies row identity
            (mat_dir / "spectra").symlink_to(check_unsealed(spectra_dir).resolve())
            (mat_dir / "build.json").write_text(
                json.dumps(
                    {
                        "rows_id": _kpack_rows_id(packed_dir),
                        "store": str(check_unsealed(query_store_dir).resolve()),
                    }
                )
            )
            # Key ephemeral table/slate/proposals by unique per-(qid, row) string so distinct
            # stereoisomers/tautomers sharing (qid, ik14) are NEVER dropped from LibrarySidecar.
            lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
                pl.format("R{}", pl.col("row")).alias("_lib_ik14")
            )
            lib_rows.select(
                "qid",
                pl.col("_lib_ik14").alias("ik14"),
                "formula",
                "row",
                pl.lit(True).alias("ok"),
            ).write_parquet(mat_dir / "table.parquet")
            q_sub.write_parquet(mat_dir / "queries.parquet")
            slate_p = tmp_p / "slate_keys.parquet"
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(slate_p)
            ref_r = check_unsealed(reference_root)
            if use_union_rag:
                from casmi.analogs_embed import build_union_rag_hits
                from casmi.spectra import SpectrumStore

                q_store_rag = SpectrumStore(check_unsealed(query_store_dir))
                h_hits, union_rag_tel = build_union_rag_hits(
                    q_sub.select("qid", "spectra"),
                    q_store_rag,
                    check_unsealed(specembed_ckpt),
                    check_unsealed(specembed_index_dir),
                    ref_r,
                    tmp_p / "union_rag_hits.parquet",
                    device,
                    flash_hits=check_unsealed(hybrid_hits) if hybrid_hits is not None else None,
                    flash_reference_root=(
                        check_unsealed(flash_reference_root) if flash_reference_root is not None else None
                    ),
                    exclude_keys=rag_exclude_keys,
                    se_top=union_se_top,
                    fl_top=union_fl_top,
                    out_top=32,
                    use_fp16=force_fp16,
                )
                union_rag_s = round(float(union_rag_tel["wall_s"]), 2)
                h_q = check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet")
            else:
                h_hits = check_unsealed(hybrid_hits)
                h_q = check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet")
            h_manifest = tmp_p / "hybrid_manifest.json"
            receipt.write(h_manifest, hybrid_binding(check_unsealed(query_store_dir), ref_r / "spectra_store", h_hits, h_q))
            lib_opts, _ = build_live_library(
                mat_dir,
                slate_p,
                lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles"),
                check_unsealed(query_store_dir),
                ref_r,
                h_hits,
                h_q,
                tmp_p / "live_library",
                workers,
                hybrid_manifest=h_manifest,
                donor_width=25,
            )
            upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
            lib_sidecar = LibrarySidecar.open(
                lib_opts["library_sidecar"],
                lib_opts["library_inputs"],
                check_unsealed(spectra_dir),
                packed_dir,
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
            lib_wall_s = round(time.monotonic() - t_lib, 2)

        # 4. Optional live V4-clean C1CandidateStore (`C1NeuralMatcher` or `C1PeakFormer`, auto-detected)
        active_c1 = c1_store
        c1_wall_s = 0.0
        c1_tel: dict | None = None
        c1_shared_ctx: tuple | None = None
        c1_mapped_buf: list[pl.DataFrame] = []
        c1_root = c1_corpus_dir or reference_root
        if query_store_dir is not None and c1_root is not None and (
            (active_c1 is None and c1_ckpt is not None) or bool(extra_c1_passes)
        ):
            from casmi.spectra import SpectrumStore
            from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs, build_live_c1_store

            q_store = SpectrumStore(check_unsealed(query_store_dir))
            r_root = check_unsealed(c1_root)
            r_store = SpectrumStore(r_root / "spectra_store")
            r_struct = pl.read_parquet(r_root / "structures.parquet")
            shared_pairs, shared_pair_stats = build_live_c1_pairs(
                mat_slate,
                q_sub.select("qid", "spectra"),
                q_store,
                r_store,
                r_struct,
                quarantine=True,
                exclude_same_lib=True,
                exclude_keys=c1_exclude_keys,
                allow_cross_polarity=c1_allow_cross_polarity,
            )
            c1_shared_ctx = (q_store, r_store, r_struct, shared_pairs, shared_pair_stats)
            if active_c1 is None and c1_ckpt is not None:
                active_c1, c1_tel = build_live_c1_store(
                    check_unsealed(c1_ckpt),
                    mat_slate,
                    q_sub.select("qid", "spectra"),
                    q_store,
                    r_store,
                    r_struct,
                    device,
                    use_fp16=force_fp16,
                    quarantine=True,
                    exclude_same_lib=True,
                    exclude_keys=c1_exclude_keys,
                    id_col="qid",
                    min_prob=cfg.c1_min_prob,
                    precomputed_pairs=shared_pairs,
                    precomputed_pair_stats=shared_pair_stats,
                    c1_mapped_out=c1_mapped_buf if extra_c1_min_probs else None,
                )
                c1_wall_s = round(float(c1_tel["wall_s"]), 2)

        # 5. Fused FP16 SpecUni pass over 100.0% of mat_slate
        mat_cands_sel = mat_slate.select(
            "qid",
            "ik14",
            "row",
            *(["formula"] if "formula" in mat_slate.columns else []),
        )
        pm_local: dict[str, dict[str, np.ndarray]] | None = (
            per_model_out
            if per_model_out is not None
            else ({} if (skip_allocation or bool(extra_c1_min_probs)) else None)
        )
        try:
            su_rag, su_norag, su_fwd, su_pabs, su_tel = score_v10_native_specuni(
                ckpt_paths,
                packed_dir,
                check_unsealed(spectra_dir),
                mat_cands_sel,
                q_sub,
                lib_sidecar,
                device,
                c1_store=active_c1,
                id_col="qid",
                chunk_k=cfg.chunk_k,
                batch_queries=cfg.batch_queries,
                s_max=cfg.s_max,
                use_tta=cfg.use_tta,
                max_frags_per_unit=cfg.max_frags_per_unit,
                anchor_k=cfg.anchor_k,
                per_model_out=pm_local,
                rag_delta_cap=cfg.rag_delta_cap,
                rag_delta_floor=cfg.rag_delta_floor,
            )
            if extra_c1_min_probs and pm_local is not None:
                c1_mapped_df = c1_mapped_buf[0] if c1_mapped_buf else pl.DataFrame()
                all_qids_arr = mat_cands_sel["qid"].to_numpy()
                for alt_p in extra_c1_min_probs:
                    t_alt = time.monotonic()
                    alt_p_f = float(alt_p)
                    lo_p, hi_p = min(float(cfg.c1_min_prob), alt_p_f), max(float(cfg.c1_min_prob), alt_p_f)
                    diff_qids: list[int] = []
                    n_alt_active = 0
                    if not c1_mapped_df.is_empty():
                        alt_c1_st = C1CandidateStore.from_dataframe(c1_mapped_df, id_col="qid", min_prob=alt_p_f)
                        n_alt_active = int((alt_c1_st.feats[:, 4] > 0.5).sum())
                        lo_cond = (
                            (pl.col("c1_prob") >= lo_p) if lo_p > 0.0 else (pl.col("c1_prob") > 0.0)
                        )
                        diff_df = c1_mapped_df.filter(
                            (pl.col("c1_max_n_matched") >= 1) & lo_cond & (pl.col("c1_prob") < hi_p)
                        )
                        diff_qids = sorted(int(q) for q in diff_df["qid"].unique().to_list())
                    else:
                        alt_c1_st = None
                    patched_pm = {
                        k: {fld: arr.copy() for fld, arr in d.items()} for k, d in pm_local.items()
                    }
                    if diff_qids:
                        diff_set = pl.Series(diff_qids, dtype=pl.Int64).implode()
                        cands_diff = mat_cands_sel.filter(pl.col("qid").is_in(diff_set))
                        q_diff = q_sub.filter(pl.col("qid").is_in(diff_set))
                        diff_pm: dict[str, dict[str, np.ndarray]] = {}
                        score_v10_native_specuni(
                            ckpt_paths,
                            packed_dir,
                            check_unsealed(spectra_dir),
                            cands_diff,
                            q_diff,
                            lib_sidecar,
                            device,
                            c1_store=alt_c1_st,
                            id_col="qid",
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
                        diff_mask = np.isin(all_qids_arr, np.asarray(diff_qids, dtype=np.int64))
                        for k, d_sub in diff_pm.items():
                            for fld, arr_sub in d_sub.items():
                                patched_pm[k][fld][diff_mask] = arr_sub
                    if extra_c1_out is not None:
                        extra_c1_out[f"c1_min_prob_{alt_p_f:.2f}"] = {
                            "min_prob": alt_p_f,
                            "diff_qids": diff_qids,
                            "n_diff_qids": len(diff_qids),
                            "n_active_c1": n_alt_active,
                            "wall_s": round(time.monotonic() - t_alt, 2),
                            "per_model": patched_pm,
                        }
            if extra_c1_passes and c1_shared_ctx is not None:
                from casmi.v8_unify.serve_c1_matcher import build_live_c1_store

                q_store, r_store, r_struct, shared_pairs, shared_pair_stats = c1_shared_ctx
                for tag, alt_c1_ckpt, alt_ckpts in extra_c1_passes:
                    alt_c1, alt_c1_tel = build_live_c1_store(
                        check_unsealed(alt_c1_ckpt),
                        mat_slate,
                        q_sub.select("qid", "spectra"),
                        q_store,
                        r_store,
                        r_struct,
                        device,
                        use_fp16=force_fp16,
                        quarantine=True,
                        exclude_same_lib=True,
                        exclude_keys=c1_exclude_keys,
                        id_col="qid",
                        min_prob=cfg.c1_min_prob,
                        precomputed_pairs=shared_pairs,
                        precomputed_pair_stats=shared_pair_stats,
                    )
                    alt_pm: dict[str, dict[str, np.ndarray]] = {}
                    _, _, _, _, alt_tel = score_v10_native_specuni(
                        alt_ckpts,
                        packed_dir,
                        check_unsealed(spectra_dir),
                        mat_cands_sel,
                        q_sub,
                        lib_sidecar,
                        device,
                        c1_store=alt_c1,
                        id_col="qid",
                        chunk_k=cfg.chunk_k,
                        batch_queries=cfg.batch_queries,
                        s_max=cfg.s_max,
                        use_tta=cfg.use_tta,
                        max_frags_per_unit=cfg.max_frags_per_unit,
                        anchor_k=cfg.anchor_k,
                        per_model_out=alt_pm,
                        rag_delta_cap=cfg.rag_delta_cap,
                        rag_delta_floor=cfg.rag_delta_floor,
                    )
                    if extra_c1_out is not None:
                        extra_c1_out[tag] = {
                            "per_model": alt_pm,
                            "specuni": alt_tel,
                            "c1_live": alt_c1_tel,
                        }
        finally:
            if lib_sidecar is not None:
                del lib_sidecar
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Optional explicit FlashEntropySearch Tanimoto analog channel (`ana_tan`, `ana_s1`, withhold_own=True, t_min=0.30)
    ana_c2_tel: dict | None = None
    if hybrid_hits is not None and (flash_reference_root is not None or reference_root is not None):
        from casmi.analogs_c2 import load_flash_c2_donors, score_c2_tanimoto

        fl_ref_root = check_unsealed(flash_reference_root if flash_reference_root is not None else reference_root)
        fl_donors = load_flash_c2_donors(
            check_unsealed(hybrid_hits),
            fl_ref_root,
            qids=set(int(q) for q in mat_slate["qid"].unique().to_list()),
            exclude_keys=rag_exclude_keys,
            top_k=32,
        )
        ana_tan, ana_s1, ana_c2_tel = score_c2_tanimoto(
            mat_slate,
            fl_donors,
            agg="max_st",
            t_min=0.30,
            withhold_own=True,
            key_col="metric_key",
            workers=workers,
        )
        mat_slate = mat_slate.with_columns(
            pl.Series("ana_tan", ana_tan, dtype=pl.Float64),
            pl.Series("ana_s1", ana_s1, dtype=pl.Float64),
        )

    if skip_allocation:
        # Shard mode: write raw per-model arrays so parent runs global_sd combination + allocation once.
        assert pm_local is not None
        pm_series: list[pl.Series] = []
        for m_i, ckpt_p in enumerate(ckpt_paths):
            m_dict = pm_local[str(Path(ckpt_p))]
            pm_series.extend(
                [
                    pl.Series(f"__m{m_i}_rag", m_dict["rag"], dtype=pl.Float64),
                    pl.Series(f"__m{m_i}_norag", m_dict["norag"], dtype=pl.Float64),
                    pl.Series(f"__m{m_i}_fwd", m_dict["fwd"], dtype=pl.Float64),
                    pl.Series(f"__m{m_i}_pabs", m_dict["p_absent"], dtype=pl.Float64),
                ]
            )
        mat_slate.with_columns(pm_series).write_parquet(out_dir / "shard_scores.parquet")
        wall_s = round(time.monotonic() - t0, 2)
        summary = {
            "format": "casmi-v10-native-serve-v1",
            "zero_lgbm": True,
            "zero_legacy_s2": True,
            "zero_legacy_e0": True,
            "zero_standalone_forward": True,
            "skip_allocation": True,
            "config": cfg.to_dict(),
            "selection_s": sel_s,
            "pack": pack_stats,
            "live_filter": live_filter_stats,
            "union_rag_s": union_rag_s,
            "union_rag": union_rag_tel,
            "ana_c2": ana_c2_tel,
            "library_sidecar_s": lib_wall_s,
            "c1_live_s": c1_wall_s,
            "c1_live": c1_tel,
            "specuni": su_tel,
            "decision_s": 0.0,
            "decision": None,
            "wall_s": wall_s,
        }
        (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
        return summary

    scored_slate = mat_slate.with_columns(
        pl.Series("specuni_rag", su_rag),
        pl.Series("specuni_norag", su_norag),
        pl.Series("specuni_fwd", su_fwd),
        pl.Series("specuni_p_absent", su_pabs),
    )

    # 6. Low-DOF posterior + calibrated p_absent 25-slot allocation
    t_dec = time.monotonic()
    final_scores, top25, km, dec_diag = allocate_v10_native_slots(
        scored_slate,
        params=cfg.decision,
        top_slots=cfg.top_slots,
        key_map=km,
        workers=workers,
    )
    dec_s = round(time.monotonic() - t_dec, 2)

    scored_slate = scored_slate.with_columns(pl.Series("v10_score", final_scores))
    scored_slate.write_parquet(out_dir / "scored_slate.parquet")
    scored_slate.select("qid", "ik14", "smiles", pl.col("v10_score").alias("score")).write_parquet(
        out_dir / "answers.parquet"
    )
    top25.write_parquet(out_dir / "top25.parquet")

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "format": "casmi-v10-native-serve-v1",
        "zero_lgbm": True,
        "zero_legacy_s2": True,
        "zero_legacy_e0": True,
        "zero_standalone_forward": True,
        "config": cfg.to_dict(),
        "selection_s": sel_s,
        "pack": pack_stats,
        "live_filter": live_filter_stats,
        "union_rag_s": union_rag_s,
        "union_rag": union_rag_tel,
        "ana_c2": ana_c2_tel,
        "library_sidecar_s": lib_wall_s,
        "c1_live_s": c1_wall_s,
        "c1_live": c1_tel,
        "specuni": su_tel,
        "decision_s": dec_s,
        "decision": dec_diag,
        "wall_s": wall_s,
    }
    (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
    return summary
