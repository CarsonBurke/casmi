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
import hashlib
import json
import math
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import compile_cache
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.isoformer.library_data import LibrarySidecar
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
from casmi.specuni.eval import build_panel_bags_meta, score_specuni_panel, score_specuni_panel_multi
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

_DEFAULT_RESOLVE_METRIC_KEYS = resolve_metric_keys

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
DEFAULT_SPECEMBED_V3_CKPT: str = "runs/analogs/specembed_ann_v3/best.pt"
DEFAULT_SPECEMBED_V3_INDEX: str = "data/cache/specembed_ann_v3_library_open_v2"
DEFAULT_LIBRARY_OPEN: str = "data/library_open_v2"
DEFAULT_LIBRARY_GNPS: str = DEFAULT_LIBRARY_OPEN
DEFAULT_ORTHO_PACKAGE_V7: str = "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_TCV2_CKPT: str = "runs/treecross/v2-10x-zeroce/ema_fixed.pt"
ORTHO_PHYSICS_COLS: tuple[str, ...] = (
    "phys_e2e_tta",
    "phys_tc_tta_norag",
    "phys_tcv2_norag",
    "phys_fwd40_bilat",
)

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
    w_fh: float = 0.35
    fh_scale: float = 5.0
    fh_clip: float = 4.0
    fh_null_gap: float = -4.0
    w_fh_hm: float = 0.20
    w_a_hyp: float = 0.35
    w_ana_tan: float = 0.0
    ana_s1_thresh: float = 0.50
    ana_s1_scale: float = 0.10

    # Optional bounded Stage-A pre-writer `s2` fusion ONLY on DB members (`~hyp`), unit-SD re-standardized
    # with `z_su` inside `(qid, hyp=False)` so `w_c2`, `tau_m`, and `pi(q)` keep their exact calibrated scale.
    # Strictly `0.0` on ALL `hyp` rows; ZERO `pc_sids`, ZERO `slot_fill` `inc_slot1_hyp`, ZERO legacy `s`/`e0`.
    w_s2: float = 0.0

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
class OrthogonalPhysicsConfig:
    """Clean 100%-slate-coverage orthogonal physics super-consensus (`v10.5`).

    Scores 100.0% of `v10-Native`'s materialized `K=96` slate (DB members + edits + written
    hypotheses) with ZERO `s2`, ZERO `pc_sids`, ZERO `slot_fill`, and `0` NaNs:
      - `E2E-TTA fast_v1` (reusing `v10-Native`'s packed store, spectra, & live LibrarySidecar v3)
      - `TreeCross-TTA (norag)` (explicitly `library_sidecar=None`: faster & cleaner SwapGuard)
      - `Forward-v4.0 TTA + bilat` (`score_forward_tta_live(..., with_bilat=True)`, `alpha_bilat=1.0`)
    Fuses via shard-invariant within-`(qid, hyp)` unit-SD z-score consensus before
    `allocate_v10_native_slots`.
    """

    enabled: bool = False
    w_e2e: float = 0.30
    w_tc: float = 0.15
    w_tcv2: float = 0.0
    w_fwd40: float = 0.30
    alpha_bilat: float = 1.0
    e2e_tta_mode: str = "fast_v1"
    e2e_max_candidates: int = 96
    e2e_anchor: int = 16
    max_scans: int = 16
    tc_tta_enabled: bool = True
    tc_use_rag: bool = False
    tcv2_tta_enabled: bool = False
    w_fwd45: float = 0.0
    fwd5_latent_ce: bool = False
    fwd40_pair_budget: int = 512_000
    z_clip: float = 5.0
    preserve_specuni_cross_channel: bool = True
    consensus_mode: str = "v10_linear"
    v11_pl_weight: float = 0.50

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> OrthogonalPhysicsConfig:
        return cls(**dict(d))


@dataclass(frozen=True)
class OrthogonalPhysicsCheckpoints:
    """Checkpoint paths for the orthogonal pure-physics engines (typically from `casmi-package-v7` + v11 overrides)."""

    e2e_ckpt: Path | None = None
    e2e_backbone_ckpt: Path | None = None
    e2e_backbone_sha: str | None = None
    tc_ckpt: Path | None = None
    tcv2_ckpt: Path | None = None
    fwd40_ckpt: Path | None = None
    fwd45_ckpt: Path | None = None
    # Tracks which engines were explicitly supplied (overrides or standalone ckpts) so explicit overrides never silently skip
    explicit_engines: frozenset[str] = frozenset()

    @classmethod
    def from_package_v7(
        cls,
        package_v7: Path,
        *,
        e2e_ckpt: Path | None = None,
        tc_ckpt: Path | None = None,
        tcv2_ckpt: Path | None = None,
        fwd40_ckpt: Path | None = None,
        fwd45_ckpt: Path | None = None,
    ) -> OrthogonalPhysicsCheckpoints:
        root = check_unsealed(Path(package_v7))
        eng = json.loads((root / "engines.json").read_text())["engines"]
        explicit: set[str] = set()
        if e2e_ckpt is not None:
            explicit.add("e2e")
        if tc_ckpt is not None:
            explicit.add("tc")
        if tcv2_ckpt is not None:
            explicit.add("tcv2")
        if fwd40_ckpt is not None:
            explicit.add("fwd40")
        if fwd45_ckpt is not None:
            explicit.add("fwd45")
        return cls(
            e2e_ckpt=Path(e2e_ckpt) if e2e_ckpt is not None else (root / eng["e2e"]["bundle_relpath"]),
            e2e_backbone_ckpt=root / eng["e2e_backbone"]["bundle_relpath"],
            e2e_backbone_sha=str(eng["e2e_backbone"]["sha256"]),
            tc_ckpt=Path(tc_ckpt) if tc_ckpt is not None else (root / eng["treecross"]["bundle_relpath"]),
            tcv2_ckpt=Path(tcv2_ckpt) if tcv2_ckpt is not None else None,
            fwd40_ckpt=Path(fwd40_ckpt) if fwd40_ckpt is not None else (root / eng["forward"]["bundle_relpath"]),
            fwd45_ckpt=Path(fwd45_ckpt) if fwd45_ckpt is not None else None,
            explicit_engines=frozenset(explicit),
        )


@dataclass(frozen=True)
class V10NativeConfig:
    """Configuration for the `v10-Native` 100%-coverage Stage-2 serving engine."""

    top_k: int = 96
    k_member: int = 80
    k_written: int = 8
    k_edit: int = 8
    member_rank_col: str = "release"
    top_slots: int = 25
    chunk_k: int = 32
    batch_queries: int = 2
    s_max: int = 12
    max_frags_per_unit: int = 120_000
    anchor_k: int = 8
    use_tta: bool = False
    rag_delta_cap: float | None = None
    rag_delta_floor: float | None = None
    c1_min_prob: float = 0.80
    c1_gate_exact_eligible: bool = True
    c1_margin_gate: bool = False
    c1_margin_min_prob: float = 0.50
    c1_margin_min_gap: float = 0.15
    c1_margin_min_peaks: int = 3
    c1_se_inject: bool = False
    c1_se_max_inject: int = 5
    c1_se_min_cos: float = 0.55
    c1_se_mass_ppm: float = 20.0
    c1_se_mass_min_da: float = 0.01
    quarantine: bool = True
    decision: V10NativeDecisionParams = V10NativeDecisionParams()
    orthogonal_physics: OrthogonalPhysicsConfig = OrthogonalPhysicsConfig()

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


def sanitize_v10_slots(
    slots: pl.DataFrame,
    *,
    context: str = "v10-native-slots",
    keep_s2: bool = False,
) -> pl.DataFrame:
    """Validate zero `pc_sids` and strip legacy Stage-2 LightGBM / `e0` / `Forward-v4/v5` columns.

    By default (`keep_s2=False`), strips `s2` as well so pure `v10-Native` cannot read it.
    When `keep_s2=True` (opt-in `v10.6` bounded member-only fusion with `w_s2 > 0`), preserves
    ONLY pre-writer `s2` while STILL strictly forbidding `pc_sids` and stripping `s`,
    `stage2_score`, `e2e_*`, `tc_*`, and `fwd*`.
    """
    assert_no_forbidden_features(slots.columns, context=context)
    forbidden = (LEGACY_FORBIDDEN_SCORE_COLS - {"s2"}) if keep_s2 else LEGACY_FORBIDDEN_SCORE_COLS
    drop_cols = [c for c in slots.columns if c in forbidden]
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


def _surrogate_singleton_key(smiles: str) -> str:
    """Deterministic 17-char `~`-prefixed key for a certified-unique singleton SMILES (never collides with 14-char InChIKey)."""
    return "~" + hashlib.blake2b(smiles.encode(), digest_size=8).hexdigest()


def _validate_singleton_smiles(smiles: list[str], workers: int) -> set[str]:
    if not smiles:
        return set()
    from casmi.chem import _validate_smiles_inchikey_chunk

    eff_w = max(1, min(workers, compile_cache.pool_size(workers)))
    if eff_w <= 1 or len(smiles) < 256:
        flags = _validate_smiles_inchikey_chunk(smiles)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        step = max(64, -(-len(smiles) // (4 * eff_w)))
        parts = [smiles[i : i + step] for i in range(0, len(smiles), step)]
        with ProcessPoolExecutor(eff_w, mp_context=mp.get_context("forkserver")) as ex:
            flags = [v for part in ex.map(_validate_smiles_inchikey_chunk, parts) for v in part]
    return {s for s, ok in zip(smiles, flags, strict=True) if ok}


def _dedup_raw_by_skeleton_gate(
    df: pl.DataFrame,
    km: dict[str, str],
    valid_singletons: set[str],
    checked_singletons: set[str],
    *,
    workers: int,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Deduplicate `df` on `(qid, metric_key)` running `TautomerEnumerator` ONLY on `(qid, skeleton)` collisions.

    Updates `km`, `valid_singletons`, and `checked_singletons` in place. Certified-unique singletons receive
    deterministic `~`-prefixed surrogate keys during selection so discarded buffer/backfill rows never pay for
    `TautomerEnumerator`.
    """
    if df.is_empty():
        return df.with_columns(pl.lit("", dtype=pl.String).alias("metric_key")), km

    from casmi.chem import MetricKeys, skeletons
    from casmi.structure.composition import composition_rings

    # First read any already-cached metric_keys from the persistent MetricKeys store (zero compute!)
    uniq_all = df["smiles"].drop_nulls().unique()
    unmapped = [s for s in uniq_all.to_list() if s not in km]
    if unmapped:
        held = MetricKeys().held(pl.Series("smiles", unmapped, dtype=pl.String))
        for sm, raw_k in held.select("smiles", "key").iter_rows():
            k_str = raw_k.decode("ascii") if isinstance(raw_k, (bytes, bytearray)) else (str(raw_k) if raw_k else "")
            km[sm] = k_str

    # Identify rows whose (qid, composition, rings) has a partner in the same query
    still_unmapped = [s for s in uniq_all.to_list() if s not in km]
    if still_unmapped:
        comp, rings = composition_rings(uniq_all)
        tag = pl.DataFrame({"smiles": uniq_all, "_c": comp, "_r": rings})
        tagged = df.select("qid", "smiles").join(tag, on="smiles", how="left")
        loose = pl.col("_c").is_null() | (pl.col("_c") == 0)
        n_loose = loose.sum().over("qid")
        by_c = pl.len().over("qid", "_c")
        unk_r = (pl.col("_r") < 0).sum().over("qid", "_c")
        partner = pl.when(loose).then(pl.len().over("qid") > 1).otherwise(
            (n_loose > 0)
            | pl.when(pl.col("_r") < 0).then(by_c > 1)
            .otherwise(pl.len().over("qid", "_c", "_r") + unk_r > 1)
        )
        near_df = tagged.filter(partner)
        near_smiles = near_df["smiles"].drop_nulls().unique().to_list()
        if near_smiles:
            sk_arr = skeletons(near_smiles, workers=compile_cache.pool_size(workers))
            sk_df = pl.DataFrame({"smiles": near_smiles, "_sk": pl.Series(sk_arr, dtype=pl.UInt64)})
            near_sk = near_df.join(sk_df, on="smiles", how="left")
            coll_smiles = (
                near_sk.filter((pl.col("_sk") != 0) & (pl.len().over("qid", "_sk") > 1))["smiles"]
                .unique()
                .to_list()
            )
            need_exact = [s for s in coll_smiles if s not in km]
            if need_exact:
                km = resolve_metric_keys(need_exact, km, workers=workers)

        # Validate remaining unmapped singletons (cheap RDKit parse + InChIKey check, ~0.1 ms/mol)
        to_check = [s for s in still_unmapped if s not in km and s not in checked_singletons]
        if to_check:
            valid_singletons.update(_validate_singleton_smiles(to_check, workers))
            checked_singletons.update(to_check)

    # Build temporary dedup key column: exact metric_key if known, else "~<hash>" for valid singletons, else ""
    dkeys: list[str] = []
    for s in df["smiles"].to_list():
        if not s:
            dkeys.append("")
        elif s in km:
            dkeys.append(km[s])
        elif s in valid_singletons:
            dkeys.append(_surrogate_singleton_key(s))
        else:
            dkeys.append("")

    deduped = (
        df.with_columns(pl.Series("metric_key", dkeys, dtype=pl.String))
        .filter(pl.col("metric_key") != "")
        .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
    )
    return deduped, km


def _resolve_selected_keys_for_c1(
    selected: pl.DataFrame,
    km: dict[str, str],
    c1_ref_structures: pl.DataFrame | None,
    *,
    workers: int,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Upgrade temporary `~`-prefixed singleton keys on the FINAL selected slate.

    - When `c1_ref_structures is None` (default): resolves exact 14-char `metric_key` for every selected row.
    - When `c1_ref_structures` is supplied (production Stage B): pre-seeds `km` from `c1_ref_structures`,
      resolves exact 14-char `metric_key` ONLY for rows that can match `c1_ref_structures` (by `ik14` or
      exact `keys_sharing` composition+rings+skeleton), and keeps deterministic `~`-prefixed keys for
      guaranteed-unique, guaranteed-non-library singletons.
    """
    surr_mask = pl.col("metric_key").str.starts_with("~")
    surr_rows = selected.filter(surr_mask)
    if surr_rows.is_empty():
        return selected, km

    surr_smiles = surr_rows["smiles"].unique().to_list()
    if c1_ref_structures is None:
        km = resolve_metric_keys(surr_smiles, km, workers=workers)
    else:
        from casmi.chem import keys_sharing

        ref_key_col = "key" if "key" in c1_ref_structures.columns else "metric_key"
        # 1. Free exact-SMILES hits from c1_ref_structures
        if "smiles" in c1_ref_structures.columns and ref_key_col in c1_ref_structures.columns:
            ref_hits = (
                c1_ref_structures.select(pl.col("smiles").cast(pl.String), pl.col(ref_key_col).cast(pl.String).alias("key"))
                .filter(pl.col("smiles").is_in(pl.Series(surr_smiles, dtype=pl.String).implode()))
                .drop_nulls()
            )
            for sm, rk in ref_hits.iter_rows():
                if rk and len(rk) == 14:
                    km[sm] = rk

        still_surr = surr_rows.filter(~pl.col("smiles").is_in(pl.Series(list(km.keys()), dtype=pl.String).implode()))
        if not still_surr.is_empty():
            # 2. Any row whose raw ik14 matches a key in c1_ref_structures must get its exact metric_key
            ref_keys_set = (
                c1_ref_structures.select(pl.col(ref_key_col).cast(pl.String).alias("k"))
                .filter(pl.col("k").is_not_null() & (pl.col("k").str.len_bytes() == 14))
                .unique()["k"]
            )
            ik_hits = still_surr.filter(pl.col("ik14").is_in(ref_keys_set.implode()))["smiles"].unique().to_list()
            if ik_hits:
                km = resolve_metric_keys(ik_hits, km, workers=workers)

            # 3. Exact `keys_sharing` against c1_ref_structures (composition -> rings -> skeleton -> metric_key)
            rem_smiles = [s for s in still_surr["smiles"].unique().to_list() if s not in km]
            if rem_smiles and "smiles" not in c1_ref_structures.columns:
                # Without ref SMILES we cannot prove skeleton non-collision against library tautomers; resolve exact.
                km = resolve_metric_keys(rem_smiles, km, workers=workers)
            elif rem_smiles and "smiles" in c1_ref_structures.columns:
                from casmi.structure.composition import composition_rings

                # Prefilter ref_structures by (comp, rings) before passing to keys_sharing so skeletons() only
                # touches the small ref subset sharing a composition with our slate!
                # Any rare rem_smiles with unknown composition (`c == 0`) is resolved directly via
                # `resolve_metric_keys` (~25ms each) instead of forcing skeletons() over all 400k ref SMILES!
                c_sel, r_sel = composition_rings(pl.Series("smiles", rem_smiles, dtype=pl.String))
                loose_rem = [s for s, cv in zip(rem_smiles, c_sel.tolist(), strict=True) if int(cv) == 0]
                if loose_rem:
                    loose_km = resolve_metric_keys(loose_rem, {}, workers=workers)
                    for sm, rk in loose_km.items():
                        if rk:
                            km[sm] = rk
                tight_mask = [int(cv) != 0 for cv in c_sel.tolist()]
                tight_smiles = [s for s, ok in zip(rem_smiles, tight_mask, strict=True) if ok]
                if tight_smiles:
                    tight_c = c_sel[tight_mask]
                    tight_r = r_sel[tight_mask]
                    known_c = pl.DataFrame({"c": tight_c, "r": tight_r}).unique()
                    ref_smi_s = c1_ref_structures["smiles"].cast(pl.String).drop_nulls().unique()
                    c_ref, r_ref = composition_rings(ref_smi_s)
                    ref_cr = pl.DataFrame({"smiles": ref_smi_s, "c": c_ref, "r": r_ref})
                    matched_ref = pl.concat([
                        ref_cr.filter(pl.col("c") == 0),
                        ref_cr.filter((pl.col("c") != 0) & (pl.col("r") >= 0)).join(
                            known_c.filter(pl.col("r") >= 0), on=["c", "r"], how="semi"
                        ),
                        ref_cr.filter((pl.col("c") != 0) & (pl.col("r") < 0)).join(
                            known_c.select("c").unique(), on="c", how="semi"
                        ),
                        ref_cr.filter(pl.col("c") != 0).join(
                            known_c.filter(pl.col("r") < 0).select("c").unique(), on="c", how="semi"
                        ),
                    ]).unique("smiles")["smiles"].to_list()
                    if matched_ref:
                        shared_keys = keys_sharing(tight_smiles, matched_ref, workers=compile_cache.pool_size(workers))
                        for sm, raw_k in zip(tight_smiles, shared_keys.tolist(), strict=True):
                            k_str = raw_k.decode("ascii") if isinstance(raw_k, (bytes, bytearray)) else str(raw_k)
                            if k_str:
                                km[sm] = k_str

    # Apply any newly resolved exact keys; keep deterministic "~<hash>" for remaining certified non-library singletons
    new_keys: list[str] = []
    for sm, cur_mk in zip(selected["smiles"].to_list(), selected["metric_key"].to_list(), strict=True):
        if sm in km:
            new_keys.append(km[sm])
        else:
            new_keys.append(cur_mk)
    updated = selected.with_columns(pl.Series("metric_key", new_keys, dtype=pl.String)).filter(pl.col("metric_key") != "")
    return updated, km


def select_v10_native_slate(
    slots: pl.DataFrame,
    *,
    k: int = 96,
    k_member: int = 80,
    k_written: int = 8,
    k_edit: int = 8,
    member_rank_col: str = "release",
    key_map: dict[str, str] | None = None,
    workers: int = 4,
    keep_s2: bool = False,
    c1_ref_structures: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Select up to `k` unique `metric_key` candidates per query across ALL channels (ZERO `s2` by default).

    Channel-balanced quotas preserve DB shortlist (`member`), guided edits (`hyp & ~written`),
    and C3 writer hypotheses (`written`), with greedy backfill up to `k` unique `metric_key`s
    per query (preferring remaining members, then edits, then writes).
    When `member_rank_col="s2"`, ranks DB members (`~hyp`) by Stage-A `s2` (falling back to
    `release` where `s2` is null/non-finite) while ranking edits/written by `release`, and strips
    `s2` from the returned slate unless `keep_s2=True`.
    Uses exact `(composition, rings, skeleton)` collision gating during selection/backfill so
    `TautomerEnumerator` never touches discarded buffer/backfill rows; when `c1_ref_structures`
    is supplied, also skips `TautomerEnumerator` on certified non-colliding, non-library singletons.
    """
    if k < 1:
        raise ValueError(f"top_k must be >= 1, got {k}")
    if member_rank_col not in ("release", "s2"):
        raise ValueError(f"member_rank_col must be 'release' or 's2', got {member_rank_col!r}")
    use_s2_mem = member_rank_col == "s2" and "s2" in slots.columns
    clean = sanitize_v10_slots(slots, context="v10-native-select", keep_s2=keep_s2 or use_s2_mem)
    if clean.is_empty():
        if use_s2_mem and not keep_s2 and "s2" in clean.columns:
            clean = clean.drop("s2")
        return clean.with_columns(pl.lit("", dtype=pl.String).alias("metric_key")), dict(key_map or {})

    base_prop = _proposal_rank_expr(clean)
    prop_expr = (
        pl.when((~pl.col("hyp")) & pl.col("s2").cast(pl.Float64).is_finite())
        .then(pl.col("s2").cast(pl.Float64))
        .otherwise(base_prop)
        if use_s2_mem
        else base_prop
    )
    work = (
        clean.with_columns(
            prop_expr.alias("__prop"),
            pl.when(~pl.col("hyp"))
            .then(pl.lit(0, dtype=pl.Int8))
            .when(~pl.col("written"))
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(2, dtype=pl.Int8))
            .alias("__ch"),
        )
        .sort(["qid", "__ch", "__prop", "ik14"], descending=[False, False, True, False], nulls_last=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over(["qid", "__ch"]).alias("__raw_rk"))
    )

    buf = 8
    raw_counts_df = work.group_by(["qid", "__ch"]).agg(pl.len().alias("__raw_n"))
    raw_by_q: dict[int, list[int]] = {}
    for q_val, ch_val, cnt_val in raw_counts_df.iter_rows():
        arr = raw_by_q.setdefault(int(q_val), [0, 0, 0])
        arr[int(ch_val)] = int(cnt_val)

    def _compute_channel_needs(avail: list[int]) -> tuple[int, int, int]:
        a0 = min(avail[0], k_member)
        a1 = min(avail[1], k_edit)
        a2 = min(avail[2], k_written)
        deficit = max(0, k - (a0 + a1 + a2))
        e0 = min(max(0, avail[0] - k_member), deficit)
        deficit -= e0
        e1 = min(max(0, avail[1] - k_edit), deficit)
        deficit -= e1
        e2 = min(max(0, avail[2] - k_written), deficit)
        return (a0 + e0, a1 + e1, a2 + e2)

    caps_by_q: dict[int, list[int]] = {}
    for q_val, r_arr in raw_by_q.items():
        n0, n1, n2 = _compute_channel_needs(r_arr)
        caps_by_q[q_val] = [
            min(r_arr[0], n0 + buf) if n0 > 0 else 0,
            min(r_arr[1], n1 + buf) if n1 > 0 else 0,
            min(r_arr[2], n2 + buf) if n2 > 0 else 0,
        ]

    def _caps_frame(caps_map: dict[int, list[int]]) -> pl.DataFrame:
        q_col: list[int] = []
        c_col: list[int] = []
        cap_col: list[int] = []
        for q_val, c_arr in caps_map.items():
            for ch_i in (0, 1, 2):
                if c_arr[ch_i] > 0:
                    q_col.append(q_val)
                    c_col.append(ch_i)
                    cap_col.append(c_arr[ch_i])
        return pl.DataFrame(
            {
                "qid": pl.Series(q_col, dtype=pl.Int64),
                "__ch": pl.Series(c_col, dtype=pl.Int8),
                "__cap": pl.Series(cap_col, dtype=pl.Int64),
            }
        )

    p1_caps_df = _caps_frame(caps_by_q)
    pooled_raw = (
        work.join(p1_caps_df, on=["qid", "__ch"], how="inner", maintain_order="left")
        .filter(pl.col("__raw_rk") <= pl.col("__cap"))
        .drop("__cap")
    )
    use_skeleton_gate = resolve_metric_keys is _DEFAULT_RESOLVE_METRIC_KEYS
    km: dict[str, str] = {} if key_map is None else dict(key_map)
    valid_singletons: set[str] = set()
    checked_singletons: set[str] = set()

    if use_skeleton_gate:
        pooled, km = _dedup_raw_by_skeleton_gate(pooled_raw, km, valid_singletons, checked_singletons, workers=workers)
    else:
        km = resolve_metric_keys(pooled_raw["smiles"].unique().to_list(), km, workers=workers)
        pooled = (
            pooled_raw.with_columns(pl.col("smiles").replace_strict(km, default="").alias("metric_key"))
            .filter(pl.col("metric_key") != "")
            .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
        )

    def _find_short_updates(dedup_df: pl.DataFrame, cur_caps: dict[int, list[int]], check_qids: set[int]) -> dict[int, list[int]]:
        valid_by_q: dict[int, list[int]] = {}
        if not dedup_df.is_empty():
            for q_val, ch_val, cnt_val in dedup_df.group_by(["qid", "__ch"]).agg(pl.len().alias("__vn")).iter_rows():
                arr = valid_by_q.setdefault(int(q_val), [0, 0, 0])
                arr[int(ch_val)] = int(cnt_val)
        updates: dict[int, list[int]] = {}
        for q_val in check_qids:
            r_arr = raw_by_q[q_val]
            c_arr = cur_caps[q_val]
            v_arr = valid_by_q.get(q_val, [0, 0, 0])
            t0, t1, t2 = r_arr[0] > c_arr[0], r_arr[1] > c_arr[1], r_arr[2] > c_arr[2]
            n0, n1, n2 = v_arr[0], v_arr[1], v_arr[2]
            new_c = list(c_arr)
            changed = False
            for ch_i, quota, trunc in ((0, k_member, t0), (1, k_edit, t1), (2, k_written, t2)):
                if trunc and v_arr[ch_i] < quota:
                    shortfall = quota - v_arr[ch_i]
                    new_c[ch_i] = min(r_arr[ch_i], c_arr[ch_i] + shortfall + max(buf, shortfall))
                    changed = True
            got0 = min(n0, k_member) + min(n1, k_edit) + min(n2, k_written)
            need_t1 = max(0, k - got0)
            if need_t1 > 0:
                rem0 = max(0, n0 - k_member)
                rem1 = max(0, n1 - k_edit)
                rem2 = max(0, n2 - k_written)
                if rem0 < need_t1 and t0:
                    shortfall = need_t1 - rem0
                    new_c[0] = min(r_arr[0], max(new_c[0], c_arr[0] + shortfall + max(buf, shortfall)))
                    changed = True
                elif (rem0 + rem1) < need_t1 and (not t0) and t1:
                    shortfall = need_t1 - (rem0 + rem1)
                    new_c[1] = min(r_arr[1], max(new_c[1], c_arr[1] + shortfall + max(buf, shortfall)))
                    changed = True
                elif (rem0 + rem1 + rem2) < need_t1 and (not t0) and (not t1) and t2:
                    shortfall = need_t1 - (rem0 + rem1 + rem2)
                    new_c[2] = min(r_arr[2], max(new_c[2], c_arr[2] + shortfall + max(buf, shortfall)))
                    changed = True
            if changed:
                updates[q_val] = new_c
        return updates

    pending_qids = set(raw_by_q.keys())
    did_backfill = False
    while True:
        updates = _find_short_updates(
            pooled if not did_backfill else pooled.filter(pl.col("qid").is_in(list(pending_qids))),
            caps_by_q,
            pending_qids,
        )
        if not updates:
            break
        did_backfill = True
        prev_caps = {q: caps_by_q[q] for q in updates}
        for q, new_c in updates.items():
            caps_by_q[q] = new_c
        upd_qids = list(updates.keys())
        upd_caps_df = _caps_frame(updates)
        short_full = (
            work.filter(pl.col("qid").is_in(upd_qids))
            .join(upd_caps_df, on=["qid", "__ch"], how="inner", maintain_order="left")
            .filter(pl.col("__raw_rk") <= pl.col("__cap"))
            .drop("__cap")
        )
        if use_skeleton_gate:
            short_dedup, km = _dedup_raw_by_skeleton_gate(
                short_full, km, valid_singletons, checked_singletons, workers=workers
            )
        else:
            prev_caps_df = _caps_frame(prev_caps).rename({"__cap": "__prev_cap"})
            extra_raw = (
                work.filter(pl.col("qid").is_in(upd_qids))
                .join(upd_caps_df, on=["qid", "__ch"], how="inner", maintain_order="left")
                .join(prev_caps_df, on=["qid", "__ch"], how="left", maintain_order="left")
                .with_columns(pl.col("__prev_cap").fill_null(0))
                .filter((pl.col("__raw_rk") > pl.col("__prev_cap")) & (pl.col("__raw_rk") <= pl.col("__cap")))
                .drop("__cap", "__prev_cap")
            )
            if not extra_raw.is_empty():
                km = resolve_metric_keys(extra_raw["smiles"].unique().to_list(), km, workers=workers)
            short_dedup = (
                short_full.with_columns(pl.col("smiles").replace_strict(km, default="").alias("metric_key"))
                .filter(pl.col("metric_key") != "")
                .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
            )
        pooled = pl.concat(
            [pooled.filter(~pl.col("qid").is_in(upd_qids)), short_dedup],
            how="vertical_relaxed",
        )
        pending_qids = set(upd_qids)

    if did_backfill:
        pooled = pooled.sort(
            ["qid", "__ch", "__prop", "ik14"], descending=[False, False, True, False], nulls_last=True
        )
    pooled = pooled.with_columns(pl.int_range(1, pl.len() + 1).over(["qid", "__ch"]).alias("__ch_rk"))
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
        .drop(["__prop", "__ch", "__raw_rk", "__ch_rk", "__tier"])
    )
    if use_skeleton_gate:
        selected, km = _resolve_selected_keys_for_c1(selected, km, c1_ref_structures, workers=workers)
        # Keep km populated for every selected row (including certified "~" singletons) so downstream
        # `allocate_v10_native_slots` never triggers redundant RDKit resolution on already-certified rows!
        for sm, mk in selected.select("smiles", "metric_key").unique().iter_rows():
            if sm and mk and sm not in km:
                km[sm] = mk
    selected = selected.sort(["qid", "ik14", "metric_key"])
    if use_s2_mem and not keep_s2 and "s2" in selected.columns:
        selected = selected.drop("s2")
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

    Uses exact IEEE-754 `math.fsum` for both per-query means and the global variance so 1-GPU and
    multi-GPU shard reductions are 0.0 ULP invariant to row permutation.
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
        mu = math.fsum(seg.tolist()) / float(j - i)
        centered[order[i:j]] = seg - mu
        i = j
    c_list = centered.tolist()
    c_mean = math.fsum(c_list) / float(n)
    var = math.fsum((x - c_mean) * (x - c_mean) for x in c_list) / float(n)
    sd = math.sqrt(var) if var > 0.0 else 0.0
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    return centered / sd


def _apply_rag_delta_guard(
    rag: np.ndarray,
    norag: np.ndarray,
    *,
    grp_ids: np.ndarray | None = None,
    cap: float | None = None,
    floor: float | None = None,
) -> np.ndarray:
    """Bound a single model's query-centered RAG residual before ensemble combination.

    Subtracts each query's median `rag - norag` baseline before clamping to `[floor, cap]`
    so that:
      1. Query-constant Stage-2b positive/negative offsets (e.g. `+10..+15` drift from
         shift-invariant listwise training) NEVER get clipped back to `NoRAG`.
      2. Nuclear C1/RAG false-positive spikes (`+10..+21` on 1-2 candidates) cannot pull
         the query baseline upward (50% breakdown point, even on small-K queries).
      3. Exact invariance to arbitrary per-query constant shifts `rag -> rag + c_q`.
    """
    r = np.asarray(rag, dtype=np.float64)
    if cap is None and floor is None:
        return r
    if cap is not None and float(cap) < 0.0:
        raise ValueError(f"rag_delta_cap must be >= 0, got {cap}")
    if floor is not None and float(floor) > 0.0:
        raise ValueError(f"rag_delta_floor must be <= 0, got {floor}")
    nr = np.asarray(norag, dtype=np.float64)
    delta = r - nr
    n = len(delta)
    if n == 0:
        return r.copy()
    if grp_ids is not None:
        centered = np.empty(n, dtype=np.float64)
        order = np.argsort(grp_ids, kind="mergesort")
        g_ord = grp_ids[order]
        d_ord = delta[order]
        i = 0
        while i < n:
            j = i + 1
            gi = g_ord[i]
            while j < n and g_ord[j] == gi:
                j += 1
            seg = d_ord[i:j]
            centered[order[i:j]] = seg - float(np.median(seg))
            i = j
        delta = centered
    else:
        delta = delta - float(np.median(delta))
    if cap is not None:
        delta = np.minimum(delta, float(cap))
    if floor is not None:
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
        if np.all(w_arr == w_arr[0]):
            w_arr = np.full(n_models, 1.0 / n_models, dtype=np.float64)
        else:
            w_arr = w_arr / float(math.fsum(w_arr.tolist()))
    guarded_rag = [
        _apply_rag_delta_guard(r, nr, grp_ids=grp_ids, cap=rag_delta_cap, floor=rag_delta_floor)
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


_CKPT_SHA_MEMO: dict[tuple[str, int, int], str] = {}


def _ckpt_sha256(ckpt_path: Path) -> str:
    p = check_unsealed(Path(ckpt_path)).resolve()
    st = p.stat()
    memo_k = (str(p), int(st.st_size), int(st.st_mtime_ns))
    hit = _CKPT_SHA_MEMO.get(memo_k)
    if hit is not None:
        return hit
    with open(p, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    _CKPT_SHA_MEMO[memo_k] = digest
    return digest


def _hash_ndarray(h: hashlib._Hash, name: str, arr: np.ndarray | None) -> None:
    h.update(name.encode("ascii"))
    if arr is None:
        h.update(b"NONE")
        return
    a = np.ascontiguousarray(arr)
    h.update(str(a.shape).encode("ascii"))
    h.update(a.dtype.str.encode("ascii"))
    h.update(memoryview(a).cast("B"))


def _hash_file_if_exists(h: hashlib._Hash, path: Path) -> None:
    h.update(path.name.encode("ascii"))
    if not path.is_file():
        h.update(b"MISSING")
        return
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)


_INFERENCE_CODE_DIGEST_CACHE: str | None = None


def _inference_code_digest() -> str:
    """Per-process content hash of SpecUni inference modules so code edits invalidate cached scores."""
    global _INFERENCE_CODE_DIGEST_CACHE
    if _INFERENCE_CODE_DIGEST_CACHE is not None:
        return _INFERENCE_CODE_DIGEST_CACHE
    pkg_root = Path(__file__).resolve().parents[2]
    h = hashlib.blake2b(digest_size=16)
    rel_files = (
        "specuni/model.py",
        "specuni/data.py",
        "specuni/eval.py",
        "specuni/tta.py",
        "specuni/denoise.py",
        "forward/kinetics.py",
        "forward/physics_v5.py",
        "treecross/model.py",
        "treecross/rag.py",
        "kernels/match_lik.py",
        "isoformer/library_data.py",
        "v10_native/serve.py",
    )
    for rel in rel_files:
        _hash_file_if_exists(h, pkg_root / rel)
    _INFERENCE_CODE_DIGEST_CACHE = h.hexdigest()
    return _INFERENCE_CODE_DIGEST_CACHE


def _hash_dir_files(h: hashlib._Hash, root_dir: Path, label: str) -> None:
    """Hash ALL regular files inside a packed/spectra directory (including compact `fragpart/*`)."""
    h.update(label.encode("ascii"))
    if not root_dir.is_dir():
        h.update(b"MISSING_DIR")
        return
    files = sorted(p for p in root_dir.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(root_dir).as_posix()
        h.update(rel.encode("utf-8"))
        _hash_file_if_exists(h, p)


def _compute_panel_cache_digests(
    *,
    packed_dir: Path,
    spectra_dir: Path,
    mat_cands: pl.DataFrame,
    pack_queries: pl.DataFrame,
    id_col: str,
    library_sidecar: LibrarySidecar | None,
    c1_store: C1CandidateStore | None,
) -> tuple[str, str, str]:
    """Compute content-addressed `(slate_digest, sidecar_digest, c1_digest)` ignoring ephemeral UUIDs."""
    hs = hashlib.blake2b(digest_size=16)
    hs.update(id_col.encode("ascii"))
    _hash_ndarray(hs, "id", mat_cands[id_col].to_numpy().astype(np.int64, copy=False))
    _hash_ndarray(hs, "row", mat_cands["row"].to_numpy().astype(np.int64, copy=False))
    for scol in ("ik14", "formula"):
        if scol in mat_cands.columns:
            hs.update(scol.encode("ascii"))
            hs.update("\0".join(str(x) for x in mat_cands[scol].to_list()).encode("utf-8"))
    spec_col = "spectra" if "spectra" in pack_queries.columns else "scans"
    q_sorted = pack_queries.select(id_col, spec_col).sort(id_col)
    _hash_ndarray(hs, "qid", q_sorted[id_col].to_numpy().astype(np.int64, copy=False))
    hs.update(json.dumps(q_sorted[spec_col].to_list(), separators=(",", ":")).encode("ascii"))
    _hash_dir_files(hs, packed_dir, "packed_dir")
    _hash_dir_files(hs, spectra_dir, "spectra_dir")
    slate_digest = hs.hexdigest()

    hl = hashlib.blake2b(digest_size=16)
    if library_sidecar is None:
        hl.update(b"NO_SIDECAR")
    else:
        for attr in (
            "bag_ids",
            "donor",
            "donor_valid",
            "candidate_keys",
            "pair",
            "same_key",
            "scan_keys",
            "scan_sizes",
            "peak_keys",
            "peak",
            "peak_valid",
            "flash_entropy",
            "same_metric_key",
            "direct",
            "donor_present",
            "topology",
        ):
            _hash_ndarray(hl, attr, getattr(library_sidecar, attr, None))
    sidecar_digest = hl.hexdigest()

    hc = hashlib.blake2b(digest_size=16)
    if c1_store is None:
        hc.update(b"NO_C1")
    else:
        _hash_ndarray(hc, "keys", c1_store.keys)
        _hash_ndarray(hc, "feats", c1_store.feats)
    c1_digest = hc.hexdigest()
    return slate_digest, sidecar_digest, c1_digest


def _peek_specuni_info(ckpt_path: Path) -> tuple[tuple[str, int, int, tuple[str, ...]], bool]:
    """Read only `SpecUniConfig` via `mmap=True` (zero weight I/O) -> `(pack_sig, use_c1_readout)`."""
    from casmi.specuni.config import SpecUniConfig

    p = check_unsealed(Path(ckpt_path))
    ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    sig = (str(getattr(cfg, "denoise_mode", "raw") or "raw"), int(cfg.p_max), int(cfg.a_max), tuple(cfg.adducts))
    return sig, bool(getattr(cfg, "use_c1_readout", False))


def _peek_specuni_pack_sig(ckpt_path: Path) -> tuple[str, int, int, tuple[str, ...]]:
    """Read only `SpecUniConfig` via `mmap=True` (zero weight I/O) to group checkpoints by pack signature."""
    sig, _ = _peek_specuni_info(ckpt_path)
    return sig


def _max_resident_specuni_models(device: torch.device) -> int:
    """Safe cap on simultaneously resident SpecUni models (~115 MB weights/model) for chunk-outer sharing."""
    if device.type != "cuda":
        return 8
    try:
        tot_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    except Exception:
        return 4
    if tot_gib >= 20.0:
        return 8
    if tot_gib >= 12.0:
        return 6
    return 2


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
    shared_chunk_multi_model: bool = True,
    max_prepack_bytes: int = 900 * 1024 * 1024,
    rag_delta_cap: float | None = None,
    rag_delta_floor: float | None = None,
    model_cache_dir: Path | None = None,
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
            "edge_overflow_retries": 0,
            "hit_overflow_retries": 0,
            "edge_overflow_remaining": 0,
            "hit_overflow_remaining": 0,
            "models": [],
        }

    t0 = time.monotonic()
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.empty(0, device=device)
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
    overflow_stats: dict[str, int] = {
        "edge_overflow_retries": 0,
        "hit_overflow_retries": 0,
        "edge_overflow_remaining": 0,
        "hit_overflow_remaining": 0,
    }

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
            overflow_stats=overflow_stats,
        )
        if collect_list is not None and pstats is not None and len(collect_list) > 0:
            cur_cache[pk] = (collect_list, bool(pstats.get("complete", True)))
            cache_state[0] += int(pstats.get("bytes", 0))
            peak_prepack_bytes = max(peak_prepack_bytes, cache_state[0])
        return sc

    # Optional content-addressed per-model score cache (keyed by ckpt_sha256 + slate + sidecar + c1 + cfg)
    cache_keys_by_m: dict[int, Path] = {}
    cache_hits = 0
    if model_cache_dir is not None:
        cache_root = Path(model_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        slate_dig, sidecar_dig, c1_dig = _compute_panel_cache_digests(
            packed_dir=unsealed_pack,
            spectra_dir=unsealed_spec,
            mat_cands=mat_cands,
            pack_queries=pack_queries,
            id_col=id_col,
            library_sidecar=library_sidecar,
            c1_store=c1_store,
        )
        code_dig = _inference_code_digest()
        cfg_sig = (
            f"s{int(s_max)}_bq{int(batch_queries)}_ck{int(chunk_k)}_tta{int(bool(use_tta))}"
            f"_mf{int(max_frags_per_unit)}_ak{int(anchor_k)}_{device.type}"
        )
        for m_idx, ckpt_p in enumerate(paths):
            _, uses_c1_m = _peek_specuni_info(ckpt_p)
            c_sha = _ckpt_sha256(ckpt_p)
            c1_part = c1_dig if uses_c1_m else "noc1"
            hk = hashlib.blake2b(
                f"su_v2|{code_dig}|{c_sha}|{slate_dig}|{sidecar_dig}|{c1_part}|{cfg_sig}".encode("ascii"),
                digest_size=16,
            ).hexdigest()
            cpath = cache_root / f"{ckpt_p.parent.name}_{hk}.npz"
            cache_keys_by_m[m_idx] = cpath
            if cpath.is_file():
                try:
                    with np.load(cpath, allow_pickle=False) as z:
                        if (
                            len(z["rag"]) == n_rows
                            and len(z["norag"]) == n_rows
                            and len(z["fwd"]) == n_rows
                            and len(z["p_absent"]) == n_rows
                        ):
                            per_rag[m_idx] = np.asarray(z["rag"], dtype=np.float64).copy()
                            per_norag[m_idx] = np.asarray(z["norag"], dtype=np.float64).copy()
                            per_fwd[m_idx] = np.asarray(z["fwd"], dtype=np.float64).copy()
                            per_pabs[m_idx] = np.asarray(z["p_absent"], dtype=np.float64).copy()
                            meta_c = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
                            meta_c["cache_hit"] = True
                            meta_c["wall_s"] = 0.0
                            model_metas[m_idx] = meta_c
                            cache_hits += 1
                except Exception:
                    pass

    def _save_model_cache(m_idx: int) -> None:
        cpath = cache_keys_by_m.get(m_idx)
        if cpath is None or per_rag[m_idx] is None:
            return
        tmp_p = cpath.parent / f".{cpath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
        try:
            np.savez(
                tmp_p,
                rag=per_rag[m_idx],
                norag=per_norag[m_idx],
                fwd=per_fwd[m_idx],
                p_absent=per_pabs[m_idx],
                meta_json=json.dumps(model_metas[m_idx] or {}),
            )
            os.replace(tmp_p, cpath)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)

    # Group uncached checkpoints by pack_sig so shared signatures reuse chunks cleanly
    uncached_indices = [i for i in range(n_models) if per_rag[i] is None]
    sig_groups: dict[tuple, list[int]] = {}
    if share_packed_inputs and len(uncached_indices) > 1:
        for m_idx in uncached_indices:
            sig = _peek_specuni_pack_sig(paths[m_idx])
            sig_groups.setdefault(sig, []).append(m_idx)
    else:
        for m_idx in uncached_indices:
            sig_groups[(m_idx,)] = [m_idx]

    max_res_models = _max_resident_specuni_models(device)
    for m_indices in sig_groups.values():
        if shared_chunk_multi_model and share_packed_inputs and len(m_indices) >= 2 and max_res_models >= 2:
            # Chunk-outer, models-inner execution: packs each chunk ONCE with pinned memory, prefetches H2D
            # asynchronously, runs expand/peak_feat/mol_graph_aux/WL/compact_match/form_atoms/SPD ONCE across
            # all models in the sub-group, and requires 0 MB CPU prepacked_cache (T4-safe <= 4 GiB VRAM).
            for g0 in range(0, len(m_indices), max_res_models):
                sub_indices = m_indices[g0 : g0 + max_res_models]
                t_g0 = time.monotonic()
                if device.type == "cuda":
                    torch.empty(0, device=device)
                    torch.cuda.reset_peak_memory_stats(device)
                loaded_models = []
                loaded_metas = []
                loaded_c1s: list[C1CandidateStore | None] = []
                try:
                    for m_idx in sub_indices:
                        ckpt_p = paths[m_idx]
                        model, meta = load_specuni_checkpoint(ckpt_p, device)
                        if compile_model:
                            _maybe_compile_model(model, enable=True)
                        uses_c1 = bool(getattr(model.cfg, "use_c1_readout", False))
                        denoise_mode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
                        meta["use_c1_readout"] = uses_c1
                        meta["denoise_mode"] = denoise_mode
                        loaded_models.append(model)
                        loaded_metas.append(meta)
                        loaded_c1s.append(c1_store if uses_c1 else None)

                    denoise_mode = loaded_metas[0]["denoise_mode"]
                    sp_denoised = _get_denoised(denoise_mode)
                    n_sub = len(loaded_models)
                    agg_parts_by_m: list[list[pl.DataFrame]] = [[] for _ in range(n_sub)]

                    def _score_part_multi(
                        part_df: pl.DataFrame,
                        part_idx: int,
                        part_bq: int,
                        *,
                        _models: list = loaded_models,
                        _c1s: list = loaded_c1s,
                        _dmode: str = denoise_mode,
                        _sp_d=sp_denoised,
                    ) -> list[pl.DataFrame]:
                        return score_specuni_panel_multi(
                            _models,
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
                            c1_stores=_c1s,
                            use_tta=use_tta,
                            denoise_mode=_dmode,
                            store=shared_store,
                            spectra_denoised=_sp_d,
                            bags_meta=_get_bags_meta(_dmode, part_idx, part_df),
                            sort_by_cands=True,
                            overflow_stats=overflow_stats,
                        )

                    if not batched_df.is_empty():
                        for si, sc_df in enumerate(_score_part_multi(batched_df, -1, eff_bq)):
                            agg_parts_by_m[si].append(_agg_scored(sc_df))
                    if not single_df.is_empty():
                        for si, sc_df in enumerate(_score_part_multi(single_df, -2, 1)):
                            agg_parts_by_m[si].append(_agg_scored(sc_df))
                    if heavy_chunks:
                        hc_by_m: list[list[pl.DataFrame]] = [[] for _ in range(n_sub)]
                        for h_idx, h_cdf in enumerate(heavy_chunks):
                            for si, sc_df in enumerate(_score_part_multi(h_cdf, h_idx, 1)):
                                hc_by_m[si].append(_agg_scored(sc_df))
                        for si in range(n_sub):
                            agg_parts_by_m[si].append(
                                _merge_heavy_chunk_scores(
                                    hc_by_m[si], key_cols, id_col, ("__rag", "__norag", "__fwd", "__pabs")
                                )
                            )

                    group_peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                    peak_vram_bytes = max(peak_vram_bytes, group_peak_bytes)
                finally:
                    loaded_models.clear()
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                group_wall_s = time.monotonic() - t_g0
                per_m_wall_s = round(group_wall_s / max(1, len(sub_indices)), 2)
                for si, m_idx in enumerate(sub_indices):
                    ckpt_p = paths[m_idx]
                    meta = loaded_metas[si]
                    meta["wall_s"] = per_m_wall_s
                    meta["group_wall_s"] = round(group_wall_s, 2)
                    meta["shared_chunk_group_size"] = len(sub_indices)
                    meta["peak_vram_gib"] = round(group_peak_bytes / (1024**3), 3)
                    model_metas[m_idx] = meta

                    agg_parts = agg_parts_by_m[si]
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
                    _save_model_cache(m_idx)
            continue

        can_cache_group = bool(share_packed_inputs and len(m_indices) >= 2 and max_prepack_bytes > 0)
        prepacked_cache: dict[tuple, tuple[list[tuple], bool]] = {}
        cache_bytes_state = [0]

        for m_idx in m_indices:
            ckpt_p = paths[m_idx]
            t_m0 = time.monotonic()
            if device.type == "cuda":
                torch.empty(0, device=device)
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
            pack_sig = (denoise_mode, int(model.cfg.p_max), int(model.cfg.a_max), tuple(model.cfg.adducts))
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
            _save_model_cache(m_idx)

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
        weights=weights,
        rag_delta_cap=rag_delta_cap,
        rag_delta_floor=rag_delta_floor,
    )

    if int(overflow_stats["edge_overflow_remaining"]) > 0 or int(overflow_stats["hit_overflow_remaining"]) > 0:
        raise RuntimeError(
            f"v10-Native SpecUni scoring ended with non-zero edge/hit overflow: {overflow_stats}"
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
        "cache_hits": int(cache_hits),
        "edge_overflow_retries": int(overflow_stats["edge_overflow_retries"]),
        "hit_overflow_retries": int(overflow_stats["hit_overflow_retries"]),
        "edge_overflow_remaining": int(overflow_stats["edge_overflow_remaining"]),
        "hit_overflow_remaining": int(overflow_stats["hit_overflow_remaining"]),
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
    sd = x.std().over(grp)
    z = pl.when(sd.is_finite() & (sd > 1e-12)).then((x - x.mean().over(grp)) / sd).otherwise(0.0)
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


def compute_fwd40_bilat(
    tta_ll: np.ndarray,
    unm_sum: np.ndarray | None,
    *,
    alpha_bilat: float = 1.0,
    eps: float = 1e-3,
) -> np.ndarray:
    """Compute Forward-v4.0 bilateral score `tta_ll + alpha_bilat * log(clip(1 - unm_sum, eps, 1))`."""
    ll = np.asarray(tta_ll, dtype=np.float64)
    if unm_sum is None or float(alpha_bilat) == 0.0:
        return ll.copy()
    unm = np.asarray(unm_sum, dtype=np.float64)
    log_seen = np.log(np.clip(1.0 - unm, float(eps), 1.0))
    return ll + float(alpha_bilat) * log_seen


def fuse_orthogonal_physics_consensus(
    scored_slate: pl.DataFrame,
    ortho_cfg: OrthogonalPhysicsConfig,
    *,
    specuni_col: str = "specuni_rag",
    group: Sequence[str] = ("qid", "hyp"),
) -> tuple[pl.DataFrame, dict]:
    """Shard-invariant within-`(qid, hyp)` unit-SD z-score consensus (`v10.5`).

    Computes:
      raw_cons = z(specuni_col) + w_e2e * z(phys_e2e_tta) + w_tc * z(phys_tc_tta_norag) + w_fwd40 * z(phys_fwd40_bilat)
      phys_consensus = z(raw_cons)   # re-standardized to exact unit SD within each `(qid, hyp)` group

    Requires 100.0% finite coverage across every enabled orthogonal engine (zero partial-coverage
    tail bias, 0 NaNs). Because every operation is per-`(qid, hyp)` with zero cross-query state,
    running this in the parent after `combine_specuni_ensemble(..., mode="global_sd")` preserves
    0.0 ULP bit-identical 2-shard vs 1-shard parity.
    """
    n = scored_slate.height
    if n == 0:
        return scored_slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("phys_consensus")), {
            "enabled": bool(ortho_cfg.enabled),
            "rows": 0,
            "coverage": 1.0,
            "active_engines": [],
        }
    if specuni_col not in scored_slate.columns:
        raise ValueError(f"fuse_orthogonal_physics_consensus requires column {specuni_col!r}")
    su_arr = scored_slate[specuni_col].to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(su_arr).all():
        n_bad = int((~np.isfinite(su_arr)).sum())
        raise RuntimeError(f"v10.5 consensus requires 100.0% finite {specuni_col}; found {n_bad}/{n} nonfinite")

    grp = tuple(g for g in group if g in scored_slate.columns) or ("qid",)
    z_clip = float(ortho_cfg.z_clip)
    raw_cons = _z_col(scored_slate, specuni_col, grp, clip_val=z_clip)

    active: list[dict[str, object]] = []
    for col, w in (
        ("phys_e2e_tta", float(ortho_cfg.w_e2e)),
        ("phys_tc_tta_norag", float(ortho_cfg.w_tc)),
        ("phys_fwd40_bilat", float(ortho_cfg.w_fwd40)),
    ):
        if w == 0.0:
            continue
        if w < 0.0:
            raise ValueError(f"orthogonal physics weight for {col} must be >= 0, got {w}")
        if col not in scored_slate.columns:
            raise ValueError(f"v10.5 consensus enabled with w={w} for {col}, but column is missing")
        arr = scored_slate[col].to_numpy().astype(np.float64, copy=False)
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            raise RuntimeError(
                f"v10.5 consensus requires 100.0% finite {col} coverage (zero partial-coverage bias); "
                f"found {n_bad}/{n} nonfinite"
            )
        z_eng = _z_col(scored_slate, col, grp, clip_val=z_clip)
        raw_cons = raw_cons + w * z_eng
        active.append({"col": col, "weight": w, "rows_finite": n, "coverage": 1.0})

    # Re-standardize consensus to exact unit SD within each `(qid, hyp)` group
    tmp_df = scored_slate.select(*grp).with_columns(pl.Series("__raw_cons", raw_cons, dtype=pl.Float64))
    cons_z = _z_col(tmp_df, "__raw_cons", grp, clip_val=z_clip)
    if not np.isfinite(cons_z).all():
        n_bad = int((~np.isfinite(cons_z)).sum())
        raise RuntimeError(f"v10.5 consensus produced {n_bad}/{n} nonfinite values")

    out_df = scored_slate.with_columns(pl.Series("phys_consensus", cons_z, dtype=pl.Float64))
    return out_df, {
        "enabled": True,
        "group": list(grp),
        "specuni_col": specuni_col,
        "rows": n,
        "coverage": 1.0,
        "nan_count": 0,
        "active_engines": active,
        "preserve_specuni_cross_channel": bool(ortho_cfg.preserve_specuni_cross_channel),
    }


SPECUNI_TRUNK_NORAG_PREFIX: str = "specuni_trunk_norag_"


def extract_per_trunk_norag_columns(scored_slate: pl.DataFrame) -> list[np.ndarray] | None:
    """Extract retained per-trunk `specuni_trunk_norag_<idx>` arrays from `scored_slate` when >= 2 finite columns exist."""
    trunk_cols: list[tuple[int, str]] = []
    for col in scored_slate.columns:
        if col.startswith(SPECUNI_TRUNK_NORAG_PREFIX):
            suf = col[len(SPECUNI_TRUNK_NORAG_PREFIX) :]
            if suf.isdigit():
                trunk_cols.append((int(suf), col))
    if len(trunk_cols) < 2:
        return None
    trunk_cols.sort(key=lambda pair: pair[0])
    arrays = [scored_slate[col].cast(pl.Float64).to_numpy().astype(np.float64, copy=False) for _, col in trunk_cols]
    if scored_slate.height > 0 and not all(np.isfinite(a).all() for a in arrays):
        return None
    return arrays


def fuse_v10_or_v11_consensus(
    scored_slate: pl.DataFrame,
    ortho_cfg: OrthogonalPhysicsConfig,
    *,
    v11_pl_config: Path | str | None = None,
    per_trunk_norag: Sequence[np.ndarray] | None = None,
    specuni_col: str = "specuni_rag",
    group: Sequence[str] = ("qid", "hyp"),
) -> tuple[pl.DataFrame, dict]:
    """Dispatch Tier-1 physics consensus (`v10_linear` for exact `v10.6` parity; `v11_b4` / `v11_hybrid50` for `v11`)."""
    mode = str(ortho_cfg.consensus_mode or "v10_linear")
    if mode == "v10_linear":
        return fuse_orthogonal_physics_consensus(scored_slate, ortho_cfg, specuni_col=specuni_col, group=group)
    if mode not in ("v11_b4", "v11_hybrid50"):
        raise ValueError(f"Unsupported consensus_mode: {mode!r} (expected 'v10_linear', 'v11_b4', or 'v11_hybrid50')")

    from casmi.v10_native.meta_v11 import V11_DEFAULT_B4_CONFIG, fuse_v11_hybrid_consensus

    if mode == "v11_hybrid50" and v11_pl_config is None:
        raise ValueError("consensus_mode='v11_hybrid50' requires v11_pl_config (path to Plackett-Luce JSON calibrator)")
    pl_arg = None if mode == "v11_b4" else check_unsealed(Path(v11_pl_config))  # type: ignore[arg-type]
    pl_w = 0.0 if mode == "v11_b4" else float(ortho_cfg.v11_pl_weight)
    eff_per_trunk = per_trunk_norag if per_trunk_norag is not None else extract_per_trunk_norag_columns(scored_slate)
    return fuse_v11_hybrid_consensus(
        scored_slate,
        b4_cfg=V11_DEFAULT_B4_CONFIG,
        pl_ranker=pl_arg,
        pl_weight=pl_w,
        group=group,
        per_trunk_norag=eff_per_trunk,
        z_clip=float(ortho_cfg.z_clip),
    )


def score_v10_native_orthogonal_physics(
    *,
    ortho_cfg: OrthogonalPhysicsConfig,
    ortho_ckpts: OrthogonalPhysicsCheckpoints,
    mat_dir: Path,
    packed_dir: Path,
    spectra_dir: Path,
    mat_slate: pl.DataFrame,
    q_sub: pl.DataFrame,
    device: torch.device,
    workers: int,
    query_store_dir: Path | None = None,
    lib_opts: dict | None = None,
    c1_store=None,
    force_fp16: bool = True,
    fwd5_ce_posteriors_in: Mapping[int, np.ndarray] | None = None,
    fwd5_ce_posteriors_out: dict[int, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Score 100.0% of `mat_slate` sequentially with the 3 clean orthogonal physics engines (`v10.5`).

    Reuses `mat_dir` (`packed/`, `spectra/`, `table.parquet`, `queries.parquet`, and live v3
    `LibrarySidecar` `lib_opts` when built) with ZERO redundant candidate packing, ZERO `s2`,
    ZERO `pc_sids`, and explicit CUDA cache reclamation between engines so peak VRAM stays <= 3.5 GiB.
    """
    assert_no_forbidden_features(mat_slate.columns, context="v10-native-ortho-slate")
    n_rows = mat_slate.height
    t0 = time.monotonic()
    need_e2e = float(ortho_cfg.w_e2e) > 0.0 or ("e2e" in ortho_ckpts.explicit_engines)
    need_tc = float(ortho_cfg.w_tc) > 0.0 or ("tc" in ortho_ckpts.explicit_engines)
    need_tcv2 = (
        float(ortho_cfg.w_tcv2) > 0.0
        or ("tcv2" in ortho_ckpts.explicit_engines)
        or (ortho_cfg.consensus_mode in ("v11_b4", "v11_hybrid50") and ortho_ckpts.tcv2_ckpt is not None)
    )
    need_fwd40 = float(ortho_cfg.w_fwd40) > 0.0 or ("fwd40" in ortho_ckpts.explicit_engines)
    need_fwd45 = float(ortho_cfg.w_fwd45) > 0.0 or ortho_ckpts.fwd45_ckpt is not None or ("fwd45" in ortho_ckpts.explicit_engines)
    if n_rows == 0:
        empty = np.zeros(0, dtype=np.float64)
        out: dict[str, np.ndarray] = {}
        if need_e2e:
            out["phys_e2e_tta"] = empty.copy()
            out["e2e_p_absent"] = empty.copy()
        if need_tc:
            out["phys_tc_tta_norag"] = empty.copy()
            if ortho_cfg.tc_use_rag:
                out["phys_tc_v3_rag"] = empty.copy()
        if need_tcv2:
            out["phys_tcv2_norag"] = empty.copy()
        if need_fwd40:
            out["phys_fwd40_tta_ll"] = empty.copy()
            out["phys_fwd40_unm_sum"] = empty.copy()
            out["phys_fwd40_bilat"] = empty.copy()
        if need_fwd45:
            out["phys_fwd45_tta_ll"] = empty.copy()
            out["phys_fwd45_stock_ll"] = empty.copy()
            out["phys_fwd45_ll"] = empty.copy()
        return out, {"wall_s": 0.0, "peak_vram_gib": 0.0, "rows_total": 0, "engines": {}}

    import casmi.device as precision
    import casmi.forward.cascade as fwd_cascade

    if force_fp16 and device.type == "cuda":
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        fwd_cascade._can_flex_cascade = lambda _dev: False
        if hasattr(fwd_cascade, "_can_flex_dag"):
            fwd_cascade._can_flex_dag = lambda _dev: False

    amp_dtype = (torch.float16 if force_fp16 else torch.bfloat16) if device.type == "cuda" else None
    results: dict[str, np.ndarray] = {}
    engines_tel: dict[str, dict] = {}
    peak_vram_gib = 0.0

    # Defense-in-depth: cap extreme multi-scan outlier bags (e.g. 28-106 scans) to max_scans (default 16)
    # via CE/polarity/adduct-stratified cap_query_spectra_for_pack so E2E kinetics.edge_table never OOMs T4.
    q_sub_eff = q_sub
    if (
        query_store_dir is not None
        and int(ortho_cfg.max_scans) > 0
        and q_sub.height > 0
        and int(q_sub["spectra"].list.len().max() or 0) > int(ortho_cfg.max_scans)
    ):
        from casmi.spectra import SpectrumStore
        from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack

        q_sub_eff = cap_query_spectra_for_pack(
            q_sub, SpectrumStore(check_unsealed(query_store_dir)), max_scans=int(ortho_cfg.max_scans)
        )
        if not lib_opts:
            q_sub_eff.write_parquet(mat_dir / "queries.parquet")

    with TemporaryDirectory(prefix="v105-ortho-", dir=mat_dir.parent) as otmp:
        otmp_p = Path(otmp)

        # Build shared CountFP sidecar ONCE for E2E-TTA and TreeCross-TTA (reuses cached Morgan/CountFP)
        fp_dir: Path | None = None
        fp_sha = ""
        fp_wall_s = 0.0
        if need_e2e or need_tc or need_tcv2:
            from casmi import receipt
            from casmi.isoformer.fp_sidecar import build_fp_sidecar

            t_fp = time.monotonic()
            fp_dir = otmp_p / "fp_sidecar"
            n_packed = int(json.loads((packed_dir / "packed.json").read_text())["molecules"])
            uniq_mol = mat_slate.select("row", "smiles").unique("row").sort("row")
            build_fp_sidecar(
                fp_dir,
                n_packed,
                uniq_mol["row"].to_numpy(),
                uniq_mol["smiles"].to_list(),
                compute_missing=True,
                workers=workers,
                packed_header=packed_dir / "packed.json",
            )
            fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]
            fp_wall_s = round(time.monotonic() - t_fp, 2)

        # 1. E2E-TTA (`fast_v1`, 100.0% of mat_slate, keyed by unique per-(qid, row) `_lib_ik14 = "R{row}"`)
        if need_e2e:
            if device.type != "cuda":
                raise RuntimeError("E2E-TTA live scoring requires CUDA")
            if ortho_ckpts.e2e_ckpt is None or ortho_ckpts.e2e_backbone_ckpt is None:
                raise ValueError("E2E-TTA enabled (w_e2e > 0) but e2e_ckpt / e2e_backbone_ckpt not provided")
            e2e_p = check_unsealed(ortho_ckpts.e2e_ckpt)
            bb_p = check_unsealed(ortho_ckpts.e2e_backbone_ckpt)
            bb_sha = ortho_ckpts.e2e_backbone_sha
            if not bb_sha:
                from casmi import receipt

                bb_sha = receipt.file_digest(bb_p)["sha256"]

            from casmi.e2s.ktrain import keys_of
            from casmi.isoformer.kaggle_serve import configure_fp16
            from casmi.isoformer.serve import score_packed
            from casmi.omni import evaluate as omni
            from casmi.v8_unify.serve_engines import chunk_e2e_slate, merge_chunked_e2e_scores

            t_e2e0 = time.monotonic()
            prev_fp32_prec = torch.get_float32_matmul_precision()
            try:
                # SpecUni enables TF32 ("high") earlier in the same process; IsoFormer's score_packed
                # enforces `require_fp32_matmul` ("highest") before FP16 autocast inference.
                torch.set_float32_matmul_precision("highest")
                with torch.cuda.device(device):
                    if force_fp16:
                        configure_fp16()
                    # Count edges on GPU into mat_dir/edges.npz if not already present
                    count_s = 0.0
                    if not (mat_dir / "edges.npz").is_file():
                        t_cnt = time.monotonic()
                        bb_cfg = omni.network_config(bb_p, None)
                        adducts = tuple(torch.load(bb_p, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
                        tbl_e2e = pl.read_parquet(mat_dir / "table.parquet", columns=["qid", "row", "ok"]).filter("ok")
                        q_e2e = pl.read_parquet(mat_dir / "queries.parquet", columns=["qid", "spectra"])
                        rs_pairs = tbl_e2e.select("qid", "row").join(q_e2e, on="qid", validate="m:1").explode(
                            "spectra", empty_as_null=False
                        )
                        omni.count(
                            mat_dir,
                            bb_cfg,
                            adducts,
                            np.unique(keys_of(rs_pairs["row"], rs_pairs["spectra"])),
                            lambda _msg: None,
                        )
                        count_s = round(time.monotonic() - t_cnt, 2)
                        gc.collect()
                        torch.cuda.empty_cache()

                    lib_rows_df = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
                        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
                    )
                    max_w = int(lib_rows_df.group_by("qid").len()["len"].max()) if lib_rows_df.height else 1
                    e2e_max_cands = max(2, int(ortho_cfg.e2e_max_candidates))
                    e2e_lib = dict(lib_opts) if lib_opts else {}

                    if max_w <= e2e_max_cands:
                        e2e_slate_p = otmp_p / "e2e_slate.parquet"
                        lib_rows_df.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(e2e_slate_p)
                        e2e_raw_p = otmp_p / "e2e_raw.parquet"
                        rep_e2e = score_packed(
                            e2e_p,
                            mat_dir,
                            e2e_raw_p,
                            slate=e2e_slate_p,
                            backbone=bb_p,
                            backbone_sha=bb_sha,
                            allow_tuned_backbone=True,
                            p_max_eval=256,
                            max_candidates=max_w,
                            max_units=1,
                            workers=workers,
                            compile_iso=False,
                            graph_backbone=False,
                            fp_sidecar=fp_dir,
                            fp_sidecar_sha=fp_sha,
                            also_norag=False,
                            tta_mode=ortho_cfg.e2e_tta_mode,
                            **e2e_lib,
                        )
                        eraw = pl.read_parquet(e2e_raw_p).with_columns(pl.col("qid").cast(pl.Int64))
                        e2e_chunks_used = 1
                        e2e_vram_gib = round(float(rep_e2e["reserved_bytes"]) / (1024**3), 3)
                    else:
                        # Anchored chunking (ZERO s2; ordered by release/_proposal_rank_expr)
                        ord_cols = ["qid", pl.col("_lib_ik14").alias("ik14")]
                        if "release" in lib_rows_df.columns:
                            ord_cols.append("release")
                        chunks = chunk_e2e_slate(
                            lib_rows_df.select(ord_cols),
                            max_chunk=e2e_max_cands,
                            anchor=min(int(ortho_cfg.e2e_anchor), max(0, e2e_max_cands - 1)),
                        )
                        chunk_dfs: list[pl.DataFrame] = []
                        peak_res = 0
                        for ci, cdf in enumerate(chunks):
                            c_slate_p = otmp_p / f"e2e_slate_c{ci}.parquet"
                            cdf.select("qid", "ik14").write_parquet(c_slate_p)
                            c_max_w = int(cdf.group_by("qid").len()["len"].max()) if cdf.height else 1
                            c_raw_p = otmp_p / f"e2e_raw_c{ci}.parquet"
                            # Preserve LibrarySidecar RAG across chunked E2E slates via signed subset binding
                            rep_c = score_packed(
                                e2e_p,
                                mat_dir,
                                c_raw_p,
                                slate=c_slate_p,
                                backbone=bb_p,
                                backbone_sha=bb_sha,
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
                                tta_mode=ortho_cfg.e2e_tta_mode,
                                library_allow_subset=bool(e2e_lib),
                                **e2e_lib,
                            )
                            chunk_dfs.append(pl.read_parquet(c_raw_p).with_columns(pl.col("qid").cast(pl.Int64)))
                            peak_res = max(peak_res, int(rep_c["reserved_bytes"]))
                            gc.collect()
                            torch.cuda.empty_cache()
                        eraw = merge_chunked_e2e_scores(chunk_dfs, score_col="score", absent_col="p_absent")
                        e2e_chunks_used = len(chunks)
                        e2e_vram_gib = round(peak_res / (1024**3), 3)
            finally:
                torch.set_float32_matmul_precision(prev_fp32_prec)
                if force_fp16:
                    torch.use_deterministic_algorithms(False)
                gc.collect()
                torch.cuda.empty_cache()

            e2e_aligned = (
                mat_slate.select("qid", pl.format("R{}", pl.col("row")).alias("ik14"))
                .join(
                    eraw.select("qid", "ik14", pl.col("score").cast(pl.Float64).alias("__e2e")),
                    on=["qid", "ik14"],
                    how="left",
                    maintain_order="left",
                )["__e2e"]
                .to_numpy()
                .astype(np.float64, copy=True)
            )
            if not np.isfinite(e2e_aligned).all():
                n_bad = int((~np.isfinite(e2e_aligned)).sum())
                raise RuntimeError(f"v10.5 E2E-TTA produced {n_bad}/{n_rows} nonfinite values")
            results["phys_e2e_tta"] = e2e_aligned
            if "p_absent" in eraw.columns:
                e2e_pabs = (
                    mat_slate.select("qid", pl.format("R{}", pl.col("row")).alias("ik14"))
                    .join(
                        eraw.select("qid", "ik14", pl.col("p_absent").cast(pl.Float64).alias("__e2e_pabs")),
                        on=["qid", "ik14"],
                        how="left",
                        maintain_order="left",
                    )["__e2e_pabs"]
                    .fill_null(np.nan)
                    .to_numpy()
                    .astype(np.float64, copy=True)
                )
                results["e2e_p_absent"] = e2e_pabs
            peak_vram_gib = max(peak_vram_gib, e2e_vram_gib)
            engines_tel["e2e_tta"] = {
                "wall_s": round(time.monotonic() - t_e2e0, 2),
                "count_s": count_s,
                "peak_vram_gib": e2e_vram_gib,
                "rows_scored": int(np.isfinite(e2e_aligned).sum()),
                "rows_total": n_rows,
                "coverage": 1.0,
                "nan_count": 0,
                "tta_mode": ortho_cfg.e2e_tta_mode,
                "chunks": e2e_chunks_used,
                "has_library_sidecar": bool(e2e_lib),
            }

        # 2. TreeCross-TTA (default `norag`: library_sidecar=None; opt-in `tc_use_rag=True` emits BOTH
        #    `phys_tc_tta_norag` [== bit-exact TC-v2] and `phys_tc_v3_rag` [SEv2-406k + C1PF3] in ONE pass!)
        adducts_p: Path | None = None
        if need_tc or need_tcv2:
            if query_store_dir is not None and (check_unsealed(query_store_dir) / "adducts.txt").is_file():
                adducts_p = check_unsealed(query_store_dir) / "adducts.txt"
            elif (check_unsealed(spectra_dir) / "adducts.txt").is_file():
                adducts_p = check_unsealed(spectra_dir) / "adducts.txt"

        if need_tc:
            if ortho_ckpts.tc_ckpt is None:
                raise ValueError("TreeCross-TTA enabled (w_tc > 0) but tc_ckpt not provided")
            from casmi.v8_unify.serve_engines import score_treecross_tta_live

            tc_lib_sidecar = None
            if bool(ortho_cfg.tc_use_rag) and lib_opts and lib_opts.get("library_sidecar") is not None:
                from casmi.isoformer.library_data import LibrarySidecar

                tc_lib_sidecar = LibrarySidecar.open(
                    check_unsealed(Path(lib_opts["library_sidecar"])),
                    check_unsealed(Path(lib_opts["library_inputs"])),
                    check_unsealed(spectra_dir),
                    packed_dir,
                    donor_readout=True,
                    flash_analog=True,
                    topology=False,
                )

            tc_norag, tc_rag, _, rep_tc = score_treecross_tta_live(
                check_unsealed(ortho_ckpts.tc_ckpt),
                packed_dir,
                check_unsealed(spectra_dir),
                fp_dir,
                adducts_p,
                mat_slate.select("qid", "row", "formula"),
                q_sub_eff.select("qid", "spectra"),
                tc_lib_sidecar,
                device,
                tta_enabled=bool(ortho_cfg.tc_tta_enabled),
                c1_store=c1_store if tc_lib_sidecar is not None else None,
            )
            tc_arr = np.asarray(tc_norag, dtype=np.float64)
            if not np.isfinite(tc_arr).all():
                n_bad = int((~np.isfinite(tc_arr)).sum())
                raise RuntimeError(f"v10.5 TreeCross-TTA (norag) produced {n_bad}/{n_rows} nonfinite values")
            results["phys_tc_tta_norag"] = tc_arr
            if bool(ortho_cfg.tc_use_rag):
                tc_rag_arr = np.asarray(tc_rag, dtype=np.float64)
                if not np.isfinite(tc_rag_arr).all():
                    n_bad = int((~np.isfinite(tc_rag_arr)).sum())
                    raise RuntimeError(f"TreeCross-v3 RAG produced {n_bad}/{n_rows} nonfinite values")
                results["phys_tc_v3_rag"] = tc_rag_arr
            peak_vram_gib = max(peak_vram_gib, float(rep_tc.get("peak_vram_gib", 0.0)))
            engines_tel["treecross_tta_norag"] = {
                **rep_tc,
                "coverage": 1.0,
                "nan_count": 0,
                "rag_enabled": bool(tc_lib_sidecar is not None and rep_tc.get("rag_enabled", False)),
            }

        # 2b. TreeCross-v2-10xData-ZeroCE (`norag`, formula-local comparative + SpecDenoise ABC + NeutralLoss + LatentCE)
        if need_tcv2:
            if ortho_ckpts.tcv2_ckpt is None:
                raise ValueError("TreeCross-v2 enabled (w_tcv2 > 0) but tcv2_ckpt not provided")
            from casmi.v8_unify.serve_engines import score_treecross_tta_live

            tcv2_norag, _, _, rep_tcv2 = score_treecross_tta_live(
                check_unsealed(ortho_ckpts.tcv2_ckpt),
                packed_dir,
                check_unsealed(spectra_dir),
                fp_dir,
                adducts_p,
                mat_slate.select("qid", "row", "formula"),
                q_sub_eff.select("qid", "spectra"),
                None,  # Explicitly norag!
                device,
                tta_enabled=bool(ortho_cfg.tcv2_tta_enabled),
            )
            tcv2_arr = np.asarray(tcv2_norag, dtype=np.float64)
            if not np.isfinite(tcv2_arr).all():
                n_bad = int((~np.isfinite(tcv2_arr)).sum())
                raise RuntimeError(f"v11 TreeCross-v2 (norag) produced {n_bad}/{n_rows} nonfinite values")
            results["phys_tcv2_norag"] = tcv2_arr
            peak_vram_gib = max(peak_vram_gib, float(rep_tcv2.get("peak_vram_gib", 0.0)))
            engines_tel["treecross_v2_norag"] = {
                **rep_tcv2,
                "coverage": 1.0,
                "nan_count": 0,
                "rag_enabled": False,
            }

        # 3. Forward engine (`Forward-v4.0` TTA+bilat OR drop-in `ForwardPhysicsV5` bilateral + ppm TTA)
        if need_fwd40:
            if ortho_ckpts.fwd40_ckpt is None:
                raise ValueError("Forward engine enabled (w_fwd40 > 0) but fwd40_ckpt not provided")
            if query_store_dir is None:
                raise ValueError("Forward engine requires query_store_dir (SpectrumStore)")
            from casmi.spectra import SpectrumStore
            from casmi.v8_unify.serve_engines import (
                is_forward_v5_state,
                score_forward_tta_live,
                score_forward_v5_tta_live,
            )

            q_store_f = SpectrumStore(check_unsealed(query_store_dir))
            q_to_spectra = {int(q): [int(s) for s in sp] for q, sp in q_sub_eff.select("qid", "spectra").iter_rows()}
            fwd_ckpt_p = check_unsealed(ortho_ckpts.fwd40_ckpt)
            fwd_state = torch.load(fwd_ckpt_p, map_location="cpu", weights_only=False)
            if is_forward_v5_state(fwd_state):
                # Single-pass native bilateral_ll (`with_ppm_tta=False`), with opt-in trunk-once Anchored Latent-CE.
                use_lce = bool(ortho_cfg.fwd5_latent_ce)
                tta_v5, stock_v5, unm_v5, rep40 = score_forward_v5_tta_live(
                    fwd_ckpt_p,
                    mat_slate.select("qid", "smiles"),
                    q_to_spectra,
                    q_store_f,
                    device,
                    amp_dtype,
                    workers,
                    with_ppm_tta=False,
                    with_latent_ce=use_lce,
                    ce_posteriors_in=fwd5_ce_posteriors_in if use_lce else None,
                    ce_posteriors_out=fwd5_ce_posteriors_out if use_lce else None,
                    pair_budget=int(ortho_cfg.fwd40_pair_budget),
                    preloaded_state=fwd_state,
                )
                del fwd_state
                tta_arr = np.asarray(stock_v5, dtype=np.float64)
                unm_arr = np.asarray(unm_v5, dtype=np.float64)
                bilat_arr = np.asarray(tta_v5, dtype=np.float64)
                eng_key = "forward_v5_physics"
            else:
                use_lce = False
                tta40, _, unm40, rep40 = score_forward_tta_live(
                    fwd_ckpt_p,
                    mat_slate.select("qid", "smiles"),
                    q_to_spectra,
                    q_store_f,
                    device,
                    amp_dtype,
                    workers,
                    with_bilat=True,
                    pair_budget=int(ortho_cfg.fwd40_pair_budget),
                    preloaded_state=fwd_state,
                )
                del fwd_state
                tta_arr = np.asarray(tta40, dtype=np.float64)
                unm_arr = np.asarray(unm40, dtype=np.float64)
                bilat_arr = compute_fwd40_bilat(tta_arr, unm_arr, alpha_bilat=float(ortho_cfg.alpha_bilat))
                eng_key = "forward_v4_0_tta_bilat"
            for cname, arr in (("tta_ll", tta_arr), ("unm_sum", unm_arr), ("bilat", bilat_arr)):
                if not np.isfinite(arr).all():
                    n_bad = int((~np.isfinite(arr)).sum())
                    raise RuntimeError(f"v10.5 {eng_key} produced {n_bad}/{n_rows} nonfinite in {cname}")
            results["phys_fwd40_tta_ll"] = tta_arr
            results["phys_fwd40_unm_sum"] = unm_arr
            results["phys_fwd40_bilat"] = bilat_arr
            if eng_key == "forward_v5_physics":
                # Keep `fwd5_bilat = stock_v5` when `fwd5_latent_ce=True` so `add_bilat_forward_column`'s
                # centered upgrade `fwd5_bilat + centered(fwd5_lce_bilat - fwd5_stock_bilat)` never double-counts!
                results["fwd5_bilat"] = tta_arr if use_lce else bilat_arr
                results["fwd5_ll"] = tta_arr
                results["fwd5_unmatched"] = unm_arr
                results["fwd5_explained"] = np.where(np.isfinite(unm_arr), np.clip(1.0 - unm_arr, 0.0, 1.0), np.nan)
                if use_lce:
                    results["fwd5_lce_bilat"] = bilat_arr
                    results["fwd5_stock_bilat"] = tta_arr
            peak_vram_gib = max(peak_vram_gib, float(rep40.get("peak_vram_gib", 0.0)))
            engines_tel[eng_key] = {
                **rep40,
                "alpha_bilat": float(ortho_cfg.alpha_bilat),
                "with_latent_ce": bool(use_lce),
                "coverage": 1.0,
                "nan_count": 0,
            }

        # 4. Forward-v4.5 ([M+Na]+ coverage; live FP16 TTA, no bilat)
        if need_fwd45:
            if ortho_ckpts.fwd45_ckpt is None:
                raise ValueError("Forward-v4.5 enabled (w_fwd45 > 0) but fwd45_ckpt not provided")
            if query_store_dir is None:
                raise ValueError("Forward-v4.5 requires query_store_dir (SpectrumStore)")
            from casmi.spectra import SpectrumStore
            from casmi.v8_unify.serve_engines import score_forward_tta_live

            q_store_45 = SpectrumStore(check_unsealed(query_store_dir))
            q_to_sp45 = {int(q): [int(s) for s in sp] for q, sp in q_sub_eff.select("qid", "spectra").iter_rows()}
            tta45, st45, _, rep45 = score_forward_tta_live(
                check_unsealed(ortho_ckpts.fwd45_ckpt),
                mat_slate.select("qid", "smiles"),
                q_to_sp45,
                q_store_45,
                device,
                amp_dtype,
                workers,
                with_bilat=False,
                pair_budget=int(ortho_cfg.fwd40_pair_budget),
            )
            tta45_arr = np.asarray(tta45, dtype=np.float64)
            st45_arr = np.asarray(st45, dtype=np.float64)
            for cname, arr in (("tta_ll", tta45_arr), ("stock_ll", st45_arr)):
                if not np.isfinite(arr).all():
                    n_bad = int((~np.isfinite(arr)).sum())
                    raise RuntimeError(f"v11 Forward-v4.5 produced {n_bad}/{n_rows} nonfinite in {cname}")
            results["phys_fwd45_tta_ll"] = tta45_arr
            results["phys_fwd45_stock_ll"] = st45_arr
            results["phys_fwd45_ll"] = tta45_arr
            peak_vram_gib = max(peak_vram_gib, float(rep45.get("peak_vram_gib", 0.0)))
            engines_tel["forward_v4_5_tta"] = {
                **rep45,
                "coverage": 1.0,
                "nan_count": 0,
            }

    return results, {
        "wall_s": round(time.monotonic() - t0, 2),
        "fp_sidecar_s": fp_wall_s,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "max_scans": int(ortho_cfg.max_scans),
        "rows_total": n_rows,
        "coverage": 1.0,
        "nan_count": 0,
        "engines": engines_tel,
    }


def allocate_v10_native_slots(
    scored_slate: pl.DataFrame,
    params: V10NativeDecisionParams | None = None,
    *,
    top_slots: int = 25,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
    preserve_specuni_cross_channel: bool = True,
) -> tuple[np.ndarray, pl.DataFrame, dict[str, str], dict]:
    """Low-DOF, shift-invariant posterior + calibrated `p_absent` 25-slot allocator.

    Requires 100.0% finite `specuni_rag` and `specuni_p_absent` coverage on `scored_slate`
    (zero fallback to `s2`/`e0`/LightGBM). When `phys_consensus` (from `v10.5` 100%-coverage
    orthogonal physics super-consensus) is present, uses `phys_consensus` for within-channel
    ranking and the `c2` reliability gate while optionally keeping raw `specuni_rag` for the
    cross-channel `pi(q)` comparison (`preserve_specuni_cross_channel=True`). Strictly enforces
    zero `pc_sids`, zero NaNs, and zero duplicate `metric_key`s in the emitted top-25 per query.

    Returns ``(final_scores, top25_df, key_map, diagnostics)``.
    """
    p = params if params is not None else V10NativeDecisionParams()
    if float(p.w_s2) < 0.0:
        raise ValueError(f"V10NativeDecisionParams.w_s2 must be >= 0.0, got {p.w_s2}")
    use_s2 = float(p.w_s2) > 0.0
    clean = sanitize_v10_slots(scored_slate, context="v10-native-allocate", keep_s2=use_s2)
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

    has_consensus = "phys_consensus" in clean.columns
    if has_consensus:
        pc_raw = clean["phys_consensus"].to_numpy().astype(np.float64, copy=False)
        if not np.isfinite(pc_raw).all():
            n_bad = int((~np.isfinite(pc_raw)).sum())
            raise RuntimeError(
                f"v10.5 requires 100.0% finite phys_consensus coverage; found {n_bad} nonfinite rows"
            )
    rank_phys_col = "phys_consensus" if has_consensus else "specuni_rag"
    abs_phys_col = "specuni_rag" if (preserve_specuni_cross_channel or not has_consensus) else "phys_consensus"

    n = clean.height
    if n == 0:
        empty_df = pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))})
        return np.zeros(0, dtype=np.float64), empty_df, dict(key_map or {}), {"rows": 0, "queries": 0}

    # Normalize rank_phys_col per-channel (member vs hyp) so hyp offset does not compress member spread.
    # Normalize q/pmi within qid (not formula) with lower-tail null imputation and Winsorized clipping.
    z_su = _z_col(clean, rank_phys_col, ("qid", "hyp"), clip_val=5.0)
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
            pl.col(rank_phys_col).cast(pl.Float64).alias("__su"),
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

    # Shift-invariant blind FormulaHead (±20 ppm) log-posterior gap (0 on unscored queries;
    # candidates whose formula was rejected by FormulaHead on a scored query receive fh_null_gap).
    fh_scored_rows = 0
    if "fh_logp" in clean.columns and p.w_fh != 0.0:
        fh_scale = max(float(p.fh_scale), 1e-4)
        fh_clip = max(float(p.fh_clip), 0.0)
        fh_v = pl.when(pl.col("fh_logp").is_finite()).then(pl.col("fh_logp").cast(pl.Float64)).otherwise(None)
        fh_scored_rows = int(clean.select(fh_v.is_not_null().sum()).item())
        has_fh_q = fh_v.is_not_null().any().over("qid")
        fh_gap_expr = (
            pl.when(fh_v.is_not_null())
            .then(((fh_v - fh_v.max().over("qid")) / fh_scale).clip(-fh_clip, 0.0))
            .when(has_fh_q)
            .then(pl.lit(float(p.fh_null_gap)))
            .otherwise(pl.lit(0.0))
        )
        fh_gap = clean.select(fh_gap_expr.fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
    else:
        fh_gap = np.zeros(n, dtype=np.float64)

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

    # Optional bounded member-only Stage-A `s2` fusion (`v10.6`):
    # Standardize `s2` strictly over DB members (`~hyp`), fuse `z_su + w_s2 * z_s2` on members,
    # and re-standardize to exact unit SD within `(qid, hyp=False)` so `w_c2`, `tau_m`, and `pi(q)`
    # retain their exact calibrated scale while `hyp` rows remain 100% untouched (`0.0`).
    m_mask = ~hyp_mask
    member_s2_cov = 0.0
    if use_s2:
        if "s2" not in clean.columns:
            raise ValueError(f"allocate_v10_native_slots has w_s2={p.w_s2} > 0, but column 's2' is missing")
        if m_mask.any():
            s2_m_df = clean.select(
                "qid",
                "hyp",
                pl.when(~pl.col("hyp") & pl.col("s2").cast(pl.Float64).is_finite())
                .then(pl.col("s2").cast(pl.Float64))
                .otherwise(None)
                .alias("__s2_m"),
            )
            n_m_fin = int(s2_m_df.filter(~pl.col("hyp"))["__s2_m"].is_not_null().sum())
            member_s2_cov = round(n_m_fin / max(1, int(m_mask.sum())), 6)
            z_s2 = np.where(m_mask, _z_col(s2_m_df, "__s2_m", ("qid", "hyp"), clip_val=5.0), 0.0)
            comb = z_su + float(p.w_s2) * z_s2
            z_comb = _z_col(
                clean.select("qid", "hyp").with_columns(pl.Series("__comb", comb, dtype=pl.Float64)),
                "__comb",
                ("qid", "hyp"),
                clip_val=5.0,
            )
            z_rank = np.where(m_mask, z_comb, z_su)
        else:
            z_rank = z_su
    else:
        z_rank = z_su

    # Within-channel unified logit (unit-SD anchored on both member and hyp channels)
    u = z_rank + w_c2 * c2_sig + p.w_f0 * f0_gap + p.w_fh * fh_gap + a_term + ana_term

    # Calibrated cross-channel posterior allocation: (1 - pi(q)) * p^M_i vs pi(q) * p^H_j
    qids = clean["qid"].to_numpy()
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
    fh_sel = (
        pl.when(pl.col("fh_logp").is_finite()).then(pl.col("fh_logp").cast(pl.Float64)).otherwise(None)
        if "fh_logp" in clean.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    q_work = clean.select(
        "qid",
        "hyp",
        pl.col(abs_phys_col).cast(pl.Float64).alias("__su"),
        pl.col("specuni_p_absent").cast(pl.Float64).alias("__pa"),
        f0_sel.alias("__f0"),
        fh_sel.alias("__fh"),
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
            m1_fh=pl.col("__fh").first(),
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
            h1_fh=pl.col("__fh").first(),
        )
    )
    fh_scale_hm = max(float(p.fh_scale), 1e-4)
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
            fh_hm_gap=((pl.col("h1_fh") - pl.col("m1_fh")) / fh_scale_hm).clip(-3.0, 3.0).fill_null(0.0).fill_nan(0.0),
        )
    )
    pi_logit = (
        p.pi_bias
        + p.w_pabs * q_abs["pabs_c"].to_numpy()
        + p.w_hm_adv * q_abs["su_hm_adv"].to_numpy()
        - p.w_m1_margin * q_abs["su_m1_margin"].to_numpy()
        + p.w_f0_hm * q_abs["f0_hm_gap"].to_numpy()
        + p.w_fh_hm * q_abs["fh_hm_gap"].to_numpy()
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

    # Reuse already-resolved metric_key column from scored_slate when key_map is omitted,
    # avoiding redundant RDKit SMILES parsing on hot evaluation/serving paths.
    if key_map is None and "metric_key" in clean.columns:
        valid_mk = (
            clean.select("smiles", "metric_key")
            .filter(
                pl.col("smiles").is_not_null()
                & pl.col("metric_key").is_not_null()
                & (pl.col("metric_key") != "")
            )
            .unique("smiles")
        )
        if valid_mk.height > 0:
            key_map = dict(valid_mk.iter_rows())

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
        "used_phys_consensus": bool(has_consensus),
        "abs_phys_col": abs_phys_col,
        "w_s2": float(p.w_s2),
        "member_s2_coverage": member_s2_cov,
        "fh_scored_rows": fh_scored_rows,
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


def _align_hybrid_queries_to_capped(
    hybrid_queries: Path | None,
    q_sub: pl.DataFrame,
    out_path: Path,
) -> Path:
    """Align `hybrid_queries` spectra lists to capped `q_sub` for active qids while keeping all non-shard qids."""
    if hybrid_queries is None:
        q_sub.write_parquet(out_path)
        return out_path
    hq = pl.read_parquet(check_unsealed(hybrid_queries), columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    cap_map = q_sub.select(pl.col("qid").cast(pl.Int64), pl.col("spectra").alias("_cap_spectra"))
    aligned = (
        hq.join(cap_map, on="qid", how="left", maintain_order="left")
        .with_columns(pl.coalesce(["_cap_spectra", "spectra"]).alias("spectra"))
        .select("qid", "spectra")
    )
    aligned.write_parquet(out_path)
    return out_path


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
        if cfg.orthogonal_physics.enabled:
            if cfg.orthogonal_physics.w_e2e > 0.0:
                pm_cols.append(empty_f64.alias("phys_e2e_tta"))
            if cfg.orthogonal_physics.w_tc > 0.0:
                pm_cols.append(empty_f64.alias("phys_tc_tta_norag"))
            if cfg.orthogonal_physics.w_tcv2 > 0.0 or cfg.orthogonal_physics.consensus_mode in ("v11_b4", "v11_hybrid50"):
                pm_cols.append(empty_f64.alias("phys_tcv2_norag"))
            if cfg.orthogonal_physics.w_fwd40 > 0.0:
                pm_cols.extend(
                    [
                        empty_f64.alias("phys_fwd40_tta_ll"),
                        empty_f64.alias("phys_fwd40_unm_sum"),
                        empty_f64.alias("phys_fwd40_bilat"),
                    ]
                )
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
            "edge_overflow_retries": 0,
            "hit_overflow_retries": 0,
            "edge_overflow_remaining": 0,
            "hit_overflow_remaining": 0,
            "models": [],
        },
        "orthogonal_physics": None,
        "consensus": None,
        "decision_s": 0.0,
        "decision": {"rows": 0, "queries": 0},
        "wall_s": wall_s,
    }
    (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
    return summary


UNION_RAG_CACHE_FORMAT = "casmi.v10_native.union_rag_cache.v1"


def _sha256_canonical_json(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _packed_row_has_graph(ps: PackedStore, row: int) -> bool:
    status_arr = np.asarray(ps.status, dtype=np.int8)
    if row < 0 or row >= len(status_arr) or int(status_arr[row]) != 0:
        return False
    atoms = np.asarray(ps.atoms(row), dtype=np.int8)
    if len(atoms) <= 0:
        return False
    _, f_mass = ps.formula_table(row)
    return len(f_mass) > 0


def derive_c1_confirmed_keys(
    active_c1: C1CandidateStore | None,
    mat_slate: pl.DataFrame,
    *,
    c1_mapped: pl.DataFrame | None = None,
    gate_enabled: bool = True,
    packed_dir: Path | None = None,
    require_graph_coverage: bool = True,
) -> set[tuple[int, str]] | None:
    """Derive C1-confirmed `(qid, key)` pairs for `live_donors` exact-donor gating.

    Always returns a `set` (NEVER `None`) when `gate_enabled=True` so zero-pair shards,
    empty stores, and prebuilt stores all fail closed identically. When
    `require_graph_coverage=True`, candidates lacking a valid packed graph row (or flagged
    `c1_has_graph=False` by `C1BagGraphMatcher`) are denied exact confirmation.
    """
    if not gate_enabled:
        return None
    confirmed: set[tuple[int, str]] = set()
    if active_c1 is None or len(active_c1.keys) == 0:
        return confirmed

    nm2_thr = float(np.log1p(2.0) / 3.0) - 1e-5
    ok_mask = (active_c1.feats[:, 4] > 0.5) & (active_c1.feats[:, 2] >= nm2_thr)
    if not ok_mask.any():
        return confirmed

    ok_qr: set[tuple[int, int]] = {
        (int(qv), int(rv)) for qv, rv in active_c1.keys[ok_mask].tolist()
    }
    if require_graph_coverage:
        if c1_mapped is not None and not c1_mapped.is_empty() and "c1_has_graph" in c1_mapped.columns:
            graph_ok_qr = {
                (int(qv), int(rv))
                for qv, rv, hg in c1_mapped.select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("row").cast(pl.Int64),
                    pl.col("c1_has_graph").fill_null(False).cast(pl.Boolean),
                ).iter_rows()
                if bool(hg)
            }
            ok_qr &= graph_ok_qr
        if packed_dir is not None and ok_qr:
            p_raw = Path(packed_dir)
            p_dir: Path | None = None
            if (p_raw / "packed.json").is_file():
                p_dir = p_raw
            elif (p_raw / "packed" / "packed.json").is_file():
                p_dir = p_raw / "packed"
            if p_dir is None:
                return set()
            ps = PackedStore(p_dir)
            row_ok_cache: dict[int, bool] = {}
            filtered_qr: set[tuple[int, int]] = set()
            for qv, rv in ok_qr:
                ok_r = row_ok_cache.get(rv)
                if ok_r is None:
                    ok_r = _packed_row_has_graph(ps, rv)
                    row_ok_cache[rv] = ok_r
                if ok_r:
                    filtered_qr.add((qv, rv))
            ok_qr = filtered_qr

    if not ok_qr:
        return confirmed

    if c1_mapped is not None and not c1_mapped.is_empty() and "ik14" in c1_mapped.columns:
        for qv, rv, kv in (
            c1_mapped.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("row").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
            )
            .drop_nulls()
            .iter_rows()
        ):
            if kv and (int(qv), int(rv)) in ok_qr:
                confirmed.add((int(qv), str(kv)))
    for key_col in ("metric_key", "ik14"):
        if key_col in mat_slate.columns:
            for qv, rv, kv in (
                mat_slate.select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("row").cast(pl.Int64),
                    pl.col(key_col).cast(pl.String),
                )
                .drop_nulls()
                .iter_rows()
            ):
                if kv and (int(qv), int(rv)) in ok_qr:
                    confirmed.add((int(qv), str(kv)))
    return confirmed


def _filter_flash_hybrid_hits(
    raw_h: pl.DataFrame,
    hq_qids: pl.Series,
    ref_root: Path,
    *,
    exclude_keys: set[str] | None = None,
    top_k: int | None = None,
) -> pl.DataFrame:
    """Filter flash-only hybrid hits and enforce donor `exclude_keys` BEFORE top-K ranking."""
    filt_h = raw_h.drop_nulls().filter(
        pl.col("qid").is_in(hq_qids) & pl.col("sim").is_finite() & (pl.col("sim") > 0.0)
    )
    if exclude_keys and not filt_h.is_empty():
        excl_raw = {str(k) for k in exclude_keys if k}
        excl_14 = {k[:14] for k in excl_raw}
        excl_all = excl_raw | excl_14
        struct_p = Path(ref_root) / "structures.parquet"
        if not struct_p.is_file():
            raise FileNotFoundError(
                f"Cannot enforce donor exclude_keys in flash-only fallback: missing {struct_p}"
            )
        st_cols = pl.read_parquet_schema(struct_p)
        wanted_cols = ["mol_id"]
        for c in ("key", "metric_key", "ik14", "train_ik14s"):
            if c in st_cols:
                wanted_cols.append(c)
        if len(wanted_cols) == 1:
            raise ValueError(f"structures.parquet missing key/metric_key/ik14 columns: {list(st_cols)}")
        st_df = pl.read_parquet(struct_p, columns=wanted_cols)
        used_mids = filt_h.select(pl.col("mol_id").cast(pl.Int64)).unique()
        st_sub = st_df.with_columns(pl.col("mol_id").cast(pl.Int64)).join(used_mids, on="mol_id", how="semi")
        blocked_mids: set[int] = set()
        for row_d in st_sub.iter_rows(named=True):
            mid = int(row_d["mol_id"])
            hit = False
            for kcol in ("key", "metric_key", "ik14"):
                kv = row_d.get(kcol)
                if kv:
                    ks = str(kv)
                    if ks in excl_all or ks[:14] in excl_14:
                        hit = True
                        break
            if not hit and "train_ik14s" in row_d and row_d["train_ik14s"]:
                for tk in row_d["train_ik14s"]:
                    if tk:
                        tks = str(tk)
                        if tks in excl_all or tks[:14] in excl_14:
                            hit = True
                            break
            if hit:
                blocked_mids.add(mid)
        if blocked_mids:
            filt_h = filt_h.filter(~pl.col("mol_id").is_in(pl.Series(sorted(blocked_mids), dtype=pl.Int64).implode()))

    ranked = (
        filt_h.sort(["qid", "sim", "lib_row"], descending=[False, True, False])
        .unique(["qid", "mol_id"], keep="first", maintain_order=True)
    )
    if top_k is not None and top_k > 0:
        ranked = ranked.group_by("qid", maintain_order=True).head(int(top_k))
    return ranked


def _union_rag_cache_binding(
    q_sub: pl.DataFrame,
    query_store_dir: Path,
    specembed_ckpt: Path,
    specembed_index_dir: Path,
    reference_root: Path,
    *,
    flash_hits: Path | None = None,
    flash_reference_root: Path | None = None,
    exclude_keys: set[str] | None = None,
    se_top: int = 32,
    fl_top: int = 16,
    out_top: int = 32,
    use_fp16: bool = True,
) -> dict[str, object]:
    """Compute a fail-closed binding digest covering donor index, query scans, and exclusion keys."""
    from casmi import receipt
    from casmi.data.library import STORE_FILES
    from casmi.omni.startup import file_identity

    q_dir = Path(query_store_dir).resolve()
    se_ck = Path(specembed_ckpt).resolve()
    se_idx = Path(specembed_index_dir).resolve()
    ref_r = Path(reference_root).resolve()

    idx_ident: dict[str, object] = {
        "dir": str(se_idx),
        "embeddings": file_identity(se_idx / "embeddings.npy") if (se_idx / "embeddings.npy").is_file() else None,
        "keys": file_identity(se_idx / "keys.parquet") if (se_idx / "keys.parquet").is_file() else None,
        "meta_digest": receipt.file_digest(se_idx / "meta.json") if (se_idx / "meta.json").is_file() else None,
    }
    donor_payload: dict[str, object] = {
        "query_store": {name: file_identity(q_dir / name) for name in STORE_FILES if (q_dir / name).is_file()},
        "specembed_ckpt": file_identity(se_ck) if se_ck.is_file() else str(se_ck),
        "specembed_index": idx_ident,
        "reference_root": {
            "dir": str(ref_r),
            "structures": (
                file_identity(ref_r / "structures.parquet") if (ref_r / "structures.parquet").is_file() else None
            ),
            "spectra_store": {
                name: file_identity(ref_r / "spectra_store" / name)
                for name in STORE_FILES
                if (ref_r / "spectra_store" / name).is_file()
            },
        },
        "flash_hits": (
            receipt.file_digest(Path(flash_hits))
            if (flash_hits is not None and Path(flash_hits).is_file())
            else None
        ),
        "flash_reference_root": (
            file_identity(Path(flash_reference_root) / "structures.parquet")
            if (flash_reference_root is not None and (Path(flash_reference_root) / "structures.parquet").is_file())
            else None
        ),
        "se_top": int(se_top),
        "fl_top": int(fl_top),
        "out_top": int(out_top),
        "use_fp16": bool(use_fp16),
    }
    donor_index_identity = _sha256_canonical_json(donor_payload)
    exclude_keys_digest = _sha256_canonical_json(sorted({str(k) for k in (exclude_keys or ()) if k}))

    query_scans_by_qid: dict[str, str] = {}
    for qid_v, scans_v in q_sub.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows():
        scans_norm = sorted(int(s) for s in (scans_v or []) if s is not None)
        query_scans_by_qid[str(int(qid_v))] = _sha256_canonical_json(scans_norm)
    query_scans_identity = _sha256_canonical_json(sorted(query_scans_by_qid.items()))
    return {
        "format": UNION_RAG_CACHE_FORMAT,
        "donor_index_identity": donor_index_identity,
        "exclude_keys_digest": exclude_keys_digest,
        "query_scans_identity": query_scans_identity,
        "query_scans_by_qid": query_scans_by_qid,
    }


def _try_reuse_union_rag_hits(
    union_rag_hits_in: Path | None,
    need_qids_set: set[int],
    expected_binding: Mapping[str, object],
    out_hits_path: Path,
) -> tuple[Path, dict] | None:
    """Reuse cached Union RAG hits ONLY when donor index, query scans, and exclude_keys all match."""
    if union_rag_hits_in is None:
        return None
    hits_p = Path(union_rag_hits_in)
    qids_meta_p = hits_p.with_name("union_rag_qids.json")
    meta_p = hits_p.with_name("union_rag_meta.json")
    if not (hits_p.is_file() and qids_meta_p.is_file() and meta_p.is_file()):
        return None
    try:
        cached_meta = json.loads(meta_p.read_text())
        covered_qids = {int(q) for q in json.loads(qids_meta_p.read_text())}
    except Exception:
        return None
    if not isinstance(cached_meta, Mapping):
        return None
    if cached_meta.get("format") != UNION_RAG_CACHE_FORMAT:
        return None
    if cached_meta.get("donor_index_identity") != expected_binding["donor_index_identity"]:
        return None
    if cached_meta.get("exclude_keys_digest") != expected_binding["exclude_keys_digest"]:
        return None
    if not need_qids_set.issubset(covered_qids):
        return None
    cached_scans = cached_meta.get("query_scans_by_qid")
    expected_scans = expected_binding["query_scans_by_qid"]
    if not isinstance(cached_scans, Mapping) or not isinstance(expected_scans, Mapping):
        return None
    for q in need_qids_set:
        qs = str(q)
        if cached_scans.get(qs) != expected_scans.get(qs):
            return None

    t_ur_reuse = time.monotonic()
    reused_df = (
        pl.read_parquet(hits_p)
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(sorted(need_qids_set)))
    )
    reused_df.write_parquet(out_hits_path)
    union_rag_s = round(time.monotonic() - t_ur_reuse, 2)
    return out_hits_path, {
        "reused_pass1": True,
        "rows_out": int(reused_df.height),
        "queries_covered": int(len(need_qids_set)),
        "donor_index_identity": str(expected_binding["donor_index_identity"])[:16],
        "exclude_keys_digest": str(expected_binding["exclude_keys_digest"])[:16],
        "wall_s": union_rag_s,
    }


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
    ortho_ckpts: OrthogonalPhysicsCheckpoints | None = None,
    ortho_package_v7: Path | None = None,
    ortho_tcv2_ckpt: Path | None = None,
    v11_pl_config: Path | None = None,
    model_cache_dir: Path | None = None,
    fwd5_ce_posteriors_in: Path | None = None,
    union_rag_hits_in: Path | None = None,
    pass2_anchored_new_only: bool = False,
    skip_post_allocation: bool = False,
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

    resolved_ortho_ckpts = ortho_ckpts
    if cfg.orthogonal_physics.enabled:
        if resolved_ortho_ckpts is None and ortho_package_v7 is not None:
            resolved_ortho_ckpts = OrthogonalPhysicsCheckpoints.from_package_v7(
                ortho_package_v7, tcv2_ckpt=ortho_tcv2_ckpt
            )
        elif resolved_ortho_ckpts is not None and ortho_tcv2_ckpt is not None and resolved_ortho_ckpts.tcv2_ckpt is None:
            resolved_ortho_ckpts = replace(
                resolved_ortho_ckpts,
                tcv2_ckpt=Path(ortho_tcv2_ckpt),
                explicit_engines=resolved_ortho_ckpts.explicit_engines | {"tcv2"},
            )
        if resolved_ortho_ckpts is None:
            raise ValueError("orthogonal_physics.enabled=True requires ortho_ckpts or ortho_package_v7")

    if force_fp16 and device.type == "cuda":
        import casmi.device as precision
        import casmi.forward.cascade as fwd_cascade
        from casmi.isoformer.kaggle_serve import configure_fp16

        configure_fp16()
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        fwd_cascade._can_flex_cascade = lambda _dev: False
        if hasattr(fwd_cascade, "_can_flex_dag"):
            fwd_cascade._can_flex_dag = lambda _dev: False
        torch.use_deterministic_algorithms(False)

    # 1. Channel-balanced top-K unique metric_key selection (ZERO s2 unless opt-in w_s2 > 0) or reuse preselected_slate
    t_sel = time.monotonic()
    keep_s2 = float(cfg.decision.w_s2) > 0.0
    if preselected_slate is not None:
        slate = sanitize_v10_slots(preselected_slate, context="v10-native-preselected", keep_s2=keep_s2)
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
            member_rank_col=cfg.member_rank_col,
            workers=workers,
            keep_s2=keep_s2,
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

    # 1b. Optional V4-clean SpecEmbed-v2 ±20ppm C1 library candidate injection before packing
    c1_se_inject_tel: dict | None = None
    _c1_se_root = c1_corpus_dir or reference_root
    if (
        cfg.c1_se_inject
        and query_store_dir is not None
        and _c1_se_root is not None
        and specembed_ckpt is not None
        and specembed_index_dir is not None
    ):
        from casmi.spectra import SpectrumStore
        from casmi.v8_unify.serve_c1_matcher import inject_specembed_c1_candidates

        _se_qstore = SpectrumStore(check_unsealed(query_store_dir))
        _se_rstruct = pl.read_parquet(check_unsealed(_c1_se_root) / "structures.parquet")
        slate, c1_se_inject_tel = inject_specembed_c1_candidates(
            slate,
            pack_queries,
            _se_qstore,
            _se_rstruct,
            check_unsealed(specembed_index_dir),
            specembed_ckpt=check_unsealed(specembed_ckpt),
            device=device,
            max_inject=int(cfg.c1_se_max_inject),
            min_cos=float(cfg.c1_se_min_cos),
            mass_ppm=float(cfg.c1_se_mass_ppm),
            mass_min_da=float(cfg.c1_se_mass_min_da),
            exclude_keys=c1_exclude_keys,
            exclude_same_lib=bool(cfg.quarantine),
            use_fp16=force_fp16,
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
        lib_opts: dict | None = None
        lib_rep: dict | None = None
        lib_wall_s = 0.0
        union_rag_s = 0.0
        union_rag_tel: dict | None = None
        live_filter_stats: dict[str, int] | None = None
        ortho_tel: dict | None = None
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
        # When v10.5 orthogonal physics is enabled, stratify extreme multi-scan outlier bags (>16 scans)
        # before building mat_dir/queries.parquet & LibrarySidecar so E2E kinetics.edge_table stays <= 2.5 GiB VRAM.
        q_sub_was_capped = False
        if (
            cfg.orthogonal_physics.enabled
            and query_store_dir is not None
            and int(cfg.orthogonal_physics.max_scans) > 0
            and q_sub.height > 0
            and int(q_sub["spectra"].list.len().max() or 0) > int(cfg.orthogonal_physics.max_scans)
        ):
            from casmi.spectra import SpectrumStore
            from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack

            q_sub = cap_query_spectra_for_pack(
                q_sub, SpectrumStore(check_unsealed(query_store_dir)), max_scans=int(cfg.orthogonal_physics.max_scans)
            )
            q_sub_was_capped = True
        # 3b. Run live V4-clean C1CandidateStore (`C1BagGraphMatcher` / `C1PeakFormer` / `C1NeuralMatcher`)
        # BEFORE `build_live_library` so confirmed `(qid, key)` pairs cleanly gate `exact_eligible` and
        # permanently eliminate unconfirmed same-formula library decoys from SpecUni/TreeCross/E2E RAG!
        active_c1 = c1_store
        c1_wall_s = 0.0
        c1_tel: dict | None = None
        c1_shared_ctx: tuple | None = None
        c1_mapped_buf: list[pl.DataFrame] = []
        # Whenever `c1_gate_exact_eligible=True`, initialize to empty `set()` (NEVER `None`!)
        # so zero-pair shards and prebuilt stores always fail closed identically.
        c1_confirmed_keys: set[tuple[int, str]] | None = set() if cfg.c1_gate_exact_eligible else None
        c1_root = c1_corpus_dir or reference_root
        if want_live_lib:
            # Filter out candidates with unsupported elements / empty formula / morgan_cache=-1 before live C1 & library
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
                quarantine=bool(cfg.quarantine),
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
                    quarantine=bool(cfg.quarantine),
                    exclude_same_lib=True,
                    exclude_keys=c1_exclude_keys,
                    id_col="qid",
                    min_prob=cfg.c1_min_prob,
                    margin_gate=bool(cfg.c1_margin_gate),
                    margin_min_prob=float(cfg.c1_margin_min_prob),
                    margin_min_gap=float(cfg.c1_margin_min_gap),
                    margin_min_peaks=int(cfg.c1_margin_min_peaks),
                    precomputed_pairs=shared_pairs,
                    precomputed_pair_stats=shared_pair_stats,
                    c1_mapped_out=c1_mapped_buf,
                    packed_dir=packed_dir,
                )
                if c1_se_inject_tel is not None:
                    c1_tel["c1_se_inject"] = c1_se_inject_tel
                c1_wall_s = round(float(c1_tel["wall_s"]), 2)
                # Attach calibrated C1 probability (`c1_prob`) and matched-peak count (`c1_max_n_matched`)
                if c1_mapped_buf and not c1_mapped_buf[0].is_empty() and "c1_prob" in c1_mapped_buf[0].columns:
                    c1_aggs: list[pl.Expr] = [pl.col("c1_prob").cast(pl.Float64).max().alias("c1_prob")]
                    has_nm_col = "c1_max_n_matched" in c1_mapped_buf[0].columns
                    if has_nm_col:
                        c1_aggs.append(pl.col("c1_max_n_matched").cast(pl.Int32).max().alias("c1_max_n_matched"))
                    c1_join = (
                        c1_mapped_buf[0]
                        .group_by(["qid", "row"])
                        .agg(c1_aggs)
                        .cast({"qid": mat_slate.schema["qid"], "row": mat_slate.schema["row"]})
                    )
                    drop_c1 = [c for c in ("c1_prob", "c1_max_n_matched") if c in mat_slate.columns]
                    base_mat = mat_slate.drop(drop_c1) if drop_c1 else mat_slate
                    fill_exprs: list[pl.Expr] = [pl.col("c1_prob").fill_null(0.0).fill_nan(0.0)]
                    if has_nm_col:
                        fill_exprs.append(pl.col("c1_max_n_matched").fill_null(0).cast(pl.Int32))
                    mat_slate = base_mat.join(c1_join, on=["qid", "row"], how="left", maintain_order="left").with_columns(
                        fill_exprs
                    )
                elif "c1_prob" not in mat_slate.columns:
                    mat_slate = mat_slate.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("c1_prob"))

        # Derive confirmed `(qid, key)` pairs UNCONDITIONALLY outside the live-build guard so
        # freshly scored C1 stores, zero-pair shards, AND prebuilt `c1_store` honor the gate
        # identically AND require non-missing packed graph coverage before exact confirmation.
        c1_confirmed_keys = derive_c1_confirmed_keys(
            active_c1,
            mat_slate,
            c1_mapped=c1_mapped_buf[0] if c1_mapped_buf else None,
            gate_enabled=bool(cfg.c1_gate_exact_eligible),
            packed_dir=packed_dir,
            require_graph_coverage=True,
        )

        if want_live_lib:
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
                reused_union_rag = False
                need_qids_set = {int(q) for q in q_sub["qid"].unique().to_list()}
                ur_binding = _union_rag_cache_binding(
                    q_sub.select("qid", "spectra"),
                    check_unsealed(query_store_dir),
                    check_unsealed(specembed_ckpt),
                    check_unsealed(specembed_index_dir),
                    ref_r,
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
                reused_res = _try_reuse_union_rag_hits(
                    union_rag_hits_in, need_qids_set, ur_binding, tmp_p / "union_rag_hits.parquet"
                )
                if reused_res is not None:
                    h_hits, union_rag_tel = reused_res
                    union_rag_s = float(union_rag_tel["wall_s"])
                    reused_union_rag = True
                if not reused_union_rag:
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
                    # Persist immutable per-query Union RAG hits + binding digest so Pass 2 reuses them ONLY on exact match!
                    pl.read_parquet(h_hits).write_parquet(out_dir / "union_rag_hits.parquet")
                    (out_dir / "union_rag_qids.json").write_text(json.dumps(sorted(need_qids_set)))
                    (out_dir / "union_rag_meta.json").write_text(json.dumps(ur_binding, sort_keys=True, indent=2))
                h_q = (
                    _align_hybrid_queries_to_capped(hybrid_queries, q_sub, tmp_p / "hybrid_queries_capped.parquet")
                    if q_sub_was_capped
                    else (check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet"))
                )
            else:
                h_q = (
                    _align_hybrid_queries_to_capped(hybrid_queries, q_sub, tmp_p / "hybrid_queries_capped.parquet")
                    if q_sub_was_capped
                    else (check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet"))
                )
                # Filter & sanitize Flash hybrid_hits to h_q's exact qid set AND enforce `rag_exclude_keys`
                # BEFORE top-K ranking (critical for 2-GPU sharding & donor embargo integrity).
                hq_qids = (
                    pl.read_parquet(h_q, columns=["qid"])["qid"].cast(pl.Int64).unique().implode()
                )
                raw_h = pl.read_parquet(check_unsealed(hybrid_hits)).select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("mol_id").cast(pl.Int64),
                    pl.col("lib_row").cast(pl.Int64),
                    pl.col("sim").cast(pl.Float64),
                )
                filt_h = _filter_flash_hybrid_hits(
                    raw_h,
                    hq_qids,
                    ref_r,
                    exclude_keys=rag_exclude_keys,
                )
                h_hits = tmp_p / "hybrid_hits_shard.parquet"
                filt_h.write_parquet(h_hits)
            h_manifest = tmp_p / "hybrid_manifest.json"
            receipt.write(h_manifest, hybrid_binding(check_unsealed(query_store_dir), ref_r / "spectra_store", h_hits, h_q))
            lib_opts, lib_rep = build_live_library(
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
                quarantine=bool(cfg.quarantine),
                c1_confirmed_keys=c1_confirmed_keys,
                require_c1_gate=bool(cfg.c1_gate_exact_eligible),
            )
            v3_sha, topo_sha = upgrade_live_library_to_v3(
                lib_opts["library_sidecar"], lib_opts["library_inputs"], workers
            )
            lib_opts["library_sha"] = v3_sha
            lib_opts["library_topology_sha"] = topo_sha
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
        elif cfg.orthogonal_physics.enabled:
            from casmi.e2s.kpack import rows_id as _kpack_rows_id

            if not (mat_dir / "spectra").exists():
                (mat_dir / "spectra").symlink_to(check_unsealed(spectra_dir).resolve())
            (mat_dir / "build.json").write_text(
                json.dumps(
                    {
                        "rows_id": _kpack_rows_id(packed_dir),
                        "store": str(check_unsealed(query_store_dir).resolve()) if query_store_dir is not None else "",
                    }
                )
            )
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

        # 5. Fused FP16 SpecUni pass over 100.0% of mat_slate
        mat_cands_sel = mat_slate.select(
            "qid",
            "ik14",
            "row",
            *(["formula"] if "formula" in mat_slate.columns else []),
        )
        need_pm_for_v11 = cfg.orthogonal_physics.enabled and cfg.orthogonal_physics.consensus_mode in (
            "v11_b4",
            "v11_hybrid50",
        )
        pm_local: dict[str, dict[str, np.ndarray]] | None = (
            per_model_out
            if per_model_out is not None
            else ({} if (skip_allocation or bool(extra_c1_min_probs) or need_pm_for_v11 or len(ckpt_paths) >= 2) else None)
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
                model_cache_dir=model_cache_dir,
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
                        quarantine=bool(cfg.quarantine),
                        exclude_same_lib=True,
                        exclude_keys=c1_exclude_keys,
                        id_col="qid",
                        min_prob=cfg.c1_min_prob,
                        precomputed_pairs=shared_pairs,
                        precomputed_pair_stats=shared_pair_stats,
                        packed_dir=packed_dir,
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

        # 5b. Optional v10.5 100%-slate-coverage orthogonal physics stage (reuses mat_dir, zero repacking!)
        if cfg.orthogonal_physics.enabled:
            assert resolved_ortho_ckpts is not None
            ce_in_map: dict[int, np.ndarray] | None = None
            if fwd5_ce_posteriors_in is not None and Path(fwd5_ce_posteriors_in).is_file():
                with np.load(fwd5_ce_posteriors_in) as npz_in:
                    ce_in_map = {int(k[1:]): np.asarray(npz_in[k], dtype=np.float64) for k in npz_in.files if k.startswith("q")}
            ce_out_map: dict[int, np.ndarray] | None = {} if cfg.orthogonal_physics.fwd5_latent_ce else None
            ortho_scores, ortho_tel = score_v10_native_orthogonal_physics(
                ortho_cfg=cfg.orthogonal_physics,
                ortho_ckpts=resolved_ortho_ckpts,
                mat_dir=mat_dir,
                packed_dir=packed_dir,
                spectra_dir=check_unsealed(spectra_dir),
                mat_slate=mat_slate,
                q_sub=q_sub,
                device=device,
                workers=workers,
                query_store_dir=query_store_dir,
                lib_opts=lib_opts,
                c1_store=active_c1,
                force_fp16=force_fp16,
                fwd5_ce_posteriors_in=ce_in_map,
                fwd5_ce_posteriors_out=ce_out_map,
            )
            if ce_out_map:
                np.savez(out_dir / "fwd5_ce_posteriors.npz", **{f"q{q}": arr for q, arr in ce_out_map.items()})
            if ortho_scores:
                mat_slate = mat_slate.with_columns(
                    [pl.Series(cname, arr, dtype=pl.Float64) for cname, arr in ortho_scores.items()]
                )

    # Optional explicit FlashEntropySearch Tanimoto analog channel (`ana_tan`, `ana_s1`, withhold_own=True, t_min=0.30)
    ana_c2_tel: dict | None = None
    if hybrid_hits is not None and (flash_reference_root is not None or reference_root is not None):
        from casmi.analogs_c2 import load_flash_c2_donors, score_c2_tanimoto

        fl_ref_root = check_unsealed(flash_reference_root if flash_reference_root is not None else reference_root)
        if pass2_anchored_new_only and not mat_slate.is_empty():
            is_w_e = pl.col("written").fill_null(False) if "written" in mat_slate.columns else pl.lit(False)
            is_p_e = (
                pl.col("specgen_db_promoted").fill_null(False)
                if "specgen_db_promoted" in mat_slate.columns
                else pl.lit(False)
            )
            new_mask = mat_slate.select((is_w_e | is_p_e).alias("__is_new"))["__is_new"].to_numpy()
            new_idx = np.flatnonzero(new_mask)
            ana_tan = np.zeros(mat_slate.height, dtype=np.float64)
            ana_s1 = np.zeros(mat_slate.height, dtype=np.float64)
            if len(new_idx) > 0:
                sub_new = mat_slate.filter(pl.Series(new_mask))
                fl_donors = load_flash_c2_donors(
                    check_unsealed(hybrid_hits),
                    fl_ref_root,
                    qids=set(int(q) for q in sub_new["qid"].unique().to_list()),
                    exclude_keys=rag_exclude_keys,
                    top_k=32,
                )
                sub_tan, sub_s1, sub_tel = score_c2_tanimoto(
                    sub_new,
                    fl_donors,
                    agg="max_st",
                    t_min=0.30,
                    withhold_own=True,
                    key_col="metric_key",
                    workers=workers,
                )
                ana_tan[new_idx] = sub_tan
                ana_s1[new_idx] = sub_s1
                ana_c2_tel = {**sub_tel, "pass2_anchored_new_only": True, "rows_skipped_pass1": int(mat_slate.height - len(new_idx))}
            else:
                ana_c2_tel = {"pass2_anchored_new_only": True, "rows_scored": 0, "rows_skipped_pass1": int(mat_slate.height)}
        else:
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

    # Attach strictly query-only acquisition regime columns (`REGIME_ACQ_COLS`) directly from `spectra_store`
    if query_store_dir is not None and not mat_slate.is_empty():
        from casmi.spectra import SpectrumStore
        from casmi.v8_unify.decision import REGIME_ACQ_COLS, extract_query_acquisition_features

        acq_df = extract_query_acquisition_features(q_sub, SpectrumStore(check_unsealed(query_store_dir)))
        drop_acq = [c for c in REGIME_ACQ_COLS if c in mat_slate.columns]
        if drop_acq:
            mat_slate = mat_slate.drop(drop_acq)
        mat_slate = mat_slate.join(acq_df, on="qid", how="left", maintain_order="left")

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
            "zero_lgbm": float(cfg.decision.w_s2) == 0.0,
            "zero_legacy_s2": float(cfg.decision.w_s2) == 0.0,
            "w_s2": float(cfg.decision.w_s2),
            "zero_legacy_e0": not cfg.orthogonal_physics.enabled,
            "zero_standalone_forward": not cfg.orthogonal_physics.enabled,
            "skip_allocation": True,
            "config": cfg.to_dict(),
            "selection_s": sel_s,
            "pack": pack_stats,
            "live_filter": live_filter_stats,
            "union_rag_s": union_rag_s,
            "union_rag": union_rag_tel,
            "ana_c2": ana_c2_tel,
            "library_sidecar_s": lib_wall_s,
            "library_live": lib_rep,
            "c1_live_s": c1_wall_s,
            "c1_live": c1_tel,
            "specuni": su_tel,
            "orthogonal_physics": ortho_tel,
            "consensus": None,
            "decision_s": 0.0,
            "decision": None,
            "wall_s": wall_s,
        }
        (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
        return summary

    trunk_series: list[pl.Series] = []
    if pm_local is not None and len(ckpt_paths) >= 2:
        from casmi.v8_unify.decision import compute_specuni_basin_std_from_ckpts

        per_nr_list = [pm_local[str(Path(ckpt_p))]["norag"] for ckpt_p in ckpt_paths]
        for m_i, nr_arr in enumerate(per_nr_list):
            trunk_series.append(
                pl.Series(
                    f"{SPECUNI_TRUNK_NORAG_PREFIX}{m_i}",
                    nr_arr,
                    dtype=pl.Float64,
                )
            )
        basin_sd = compute_specuni_basin_std_from_ckpts(ckpt_paths, per_nr_list, mat_slate["qid"].to_numpy())
        trunk_series.append(pl.Series("su_basin_std", basin_sd, dtype=pl.Float64))
    scored_slate = mat_slate.with_columns(
        pl.Series("specuni_rag", su_rag),
        pl.Series("specuni_norag", su_norag),
        pl.Series("specuni_fwd", su_fwd),
        pl.Series("specuni_p_absent", su_pabs),
        *trunk_series,
    )

    if skip_post_allocation:
        scored_slate.write_parquet(out_dir / "scored_slate.parquet")
        wall_s = round(time.monotonic() - t0, 2)
        summary = {
            "format": "casmi-v10-native-serve-v1",
            "zero_lgbm": float(cfg.decision.w_s2) == 0.0,
            "zero_legacy_s2": float(cfg.decision.w_s2) == 0.0,
            "w_s2": float(cfg.decision.w_s2),
            "zero_legacy_e0": not cfg.orthogonal_physics.enabled,
            "zero_standalone_forward": not cfg.orthogonal_physics.enabled,
            "skip_post_allocation": True,
            "config": cfg.to_dict(),
            "selection_s": sel_s,
            "pack": pack_stats,
            "live_filter": live_filter_stats,
            "union_rag_s": union_rag_s,
            "union_rag": union_rag_tel,
            "ana_c2": ana_c2_tel,
            "library_sidecar_s": lib_wall_s,
            "library_live": lib_rep,
            "c1_live_s": c1_wall_s,
            "c1_live": c1_tel,
            "specuni": su_tel,
            "orthogonal_physics": ortho_tel,
            "consensus": None,
            "decision_s": 0.0,
            "decision": None,
            "wall_s": wall_s,
        }
        (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
        return summary

    cons_tel: dict | None = None
    if cfg.orthogonal_physics.enabled:
        per_trunk_nr = (
            [pm_local[str(Path(p))]["norag"] for p in ckpt_paths]
            if (pm_local is not None and len(ckpt_paths) >= 2)
            else None
        )
        scored_slate, cons_tel = fuse_v10_or_v11_consensus(
            scored_slate,
            cfg.orthogonal_physics,
            v11_pl_config=v11_pl_config,
            per_trunk_norag=per_trunk_nr,
        )

    # 6. Low-DOF posterior + calibrated p_absent 25-slot allocation
    t_dec = time.monotonic()
    final_scores, top25, km, dec_diag = allocate_v10_native_slots(
        scored_slate,
        params=cfg.decision,
        top_slots=cfg.top_slots,
        key_map=km,
        workers=workers,
        preserve_specuni_cross_channel=cfg.orthogonal_physics.preserve_specuni_cross_channel,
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
        "zero_lgbm": float(cfg.decision.w_s2) == 0.0,
        "zero_legacy_s2": float(cfg.decision.w_s2) == 0.0,
        "w_s2": float(cfg.decision.w_s2),
        "zero_legacy_e0": not cfg.orthogonal_physics.enabled,
        "zero_standalone_forward": not cfg.orthogonal_physics.enabled,
        "config": cfg.to_dict(),
        "selection_s": sel_s,
        "pack": pack_stats,
        "live_filter": live_filter_stats,
        "union_rag_s": union_rag_s,
        "union_rag": union_rag_tel,
        "ana_c2": ana_c2_tel,
        "library_sidecar_s": lib_wall_s,
        "library_live": lib_rep,
        "c1_live_s": c1_wall_s,
        "c1_live": c1_tel,
        "specuni": su_tel,
        "orthogonal_physics": ortho_tel,
        "consensus": cons_tel,
        "decision_s": dec_s,
        "decision": dec_diag,
        "wall_s": wall_s,
    }
    (out_dir / "v10_native_receipt.json").write_text(json.dumps(summary, indent=2))
    return summary
