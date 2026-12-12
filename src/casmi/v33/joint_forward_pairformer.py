"""End-to-End Differentiable ``JointForwardPairformerV33`` (Live ``Forward-v10`` + ``BilateralPairformerV33``).

Eliminates the frozen OOF Forward hand-off and the 6-scalar interface bottleneck:
1. Runs ``ForwardPhysicsV5`` (Forward-v10) LIVE inside ``BilateralPairformerV33`` with gradients
   flowing end-to-end from the listwise union-ranking loss back through:
   - Differentiable per-peak ``(peak_ll, peak_explained, peak_llr, p_pred, 6-ch attrib)`` on
     ``P_obs ∪ P_pred_absent``,
   - Differentiable posterior-weighted fragment state
     ``h_post(c, p) = sum_{f -> p} P(f | c, p) * proj(h_frag(c, f))`` (exact ``O(E)`` ``index_add_``,
     ZERO extra Forward passes),
   - Differentiable absence scalars ``(ll_fwd, ll_obs, unmatched_mass, smooth_log_m)``,
   straight into Forward-v10's atom/bond GNN, cascade DAG, and local FG reactivity weights.
2. Hybrid ``K_grad / K_nograd`` training for 32 GiB VRAM with **BITWISE-IDENTICAL (`max_abs_diff == 0.0`)**
   numerics between ``K_grad`` and ``K_nograd`` (``identical_numerics=True`` disables all grad-dependent
   inference shortcuts including ``_energy_capped_folded_into``, ``combine_energies_dual_observe``,
   ``_can_triton_run_attn``, BF16/FP32 output switches, and ``K==1`` branches).
3. Label-blind dynamic ``K_grad`` selection (``top K_top`` by live ``no_grad`` Forward score + ``K_rand``
   uniform random fill) + built-in Red-Team audits:
   - ``audit_k_grad_leak`` & ``audit_k_grad_numerics_parity`` (AUROC <= 0.52 & exact 0.0 diff)
   - ``audit_joint_same_formula_swap`` (full joint Forward + Pairformer swap AUROC <= 0.52)
   - ``audit_train_truth_rival_bias`` (training-truth ``ik14`` rival bias <= 0.15 nats)
4. Exact serve parity: ``eval()`` + ``torch.no_grad()`` runs the exact same unified code path over all
   ``K_total`` candidates with ZERO RDKit on the hot path (reading directly from ``MolStore`` +
   ``PackedSpectra``).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.e2s import gpumatch
from casmi.e2s.kpack import (
    CODE_GROUP,
    TRANSFORMED,
    PackedSpectra,
    RaggedShape,
    _copy_packed_rows,
    _copy_rows,
    _pair_codes,
    _refuse_compact_source,
    _sort_formulas,
    first_fit,
    first_unique,
    gather_into,
    gather_views,
)
from casmi.forward.cascade import CascadeContext, _can_flex_cascade
from casmi.forward.data import ITEMS_V8
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.likelihood import measurement_log_density
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    _SafeDim0LSEWithRowBias,
    apply_count_noise_weights,
    detect_count_spectra,
    grass_safe_weights,
    safe_dim_lse,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.kernels.gather import gather, segment_pool
from casmi.kernels.match_lik import _compact_op
from casmi.molstore import COMPUTED, GROUPS, MAX_K, MolStore
from casmi.optim import Muon, _muon_update, _normuon_update
from casmi.retrieval.a1_context import check_context
from casmi.v33.bilateral_packer import (
    ATTRIB_DIM,
    DEFAULT_MAX_ABSENT_PEAKS,
    DEFAULT_MAX_OBS_PEAKS,
    DEFAULT_MAX_TMPL_PEAKS,
    DEFAULT_N_TEMPLATES,
    DEFAULT_SKETCH_DIM,
    PEAK_STATIC_DIM,
    TemplateSpectrum,
    _canonical_scan_fracs,
    _exact_perm_invariant_disagreement,
    _has_match_within_tol,
    _normalize_scan_intensities,
)
from casmi.v33.bilateral_pairformer import (
    BilateralPairformerConfig,
    BilateralPairformerV33,
    V33OptimizerBundle,
    _bilateral_loss_parts,
    _binary_auroc_exact,
    _derange_list,
    _eval_ranking_metrics,
    _read_metrics,
    compute_truth_occupancy_bce,
    partition_v33_parameters,
)
from casmi.v33.cleavage import (
    CleavageExchange,
    CleavageInput,
    CleavageQueries,
    oriented_cut_codes,
)
from casmi.v33.grad_budget import GradBudget
from casmi.v33.ion_index import IonIndex, bin_sparse_ions, peak_edges
from casmi.v33.sampled_grid import SampledGrid
from casmi.v33.static_batch import candidate_labels, judge_inputs
from casmi.v33.weak_ions import (
    AbsenceContext,
    PositiveBins,
    positive_ion_bins,
    select_occupancy_bins,
    select_positive_bins,
)

# ---------------------------------------------------------------------------
# Configuration & Bag Spec
# ---------------------------------------------------------------------------


@dataclass
class JointBagSpec:
    """One query compound bag for ``JointForwardPairformerV33`` (ZERO RDKit on hot path).

    All candidate structures are integer row indices into an mmap'd ``MolStore`` (``mol_cache()``),
    and all query scans are integer row indices into ``PackedSpectra``.
    """

    cand_mc_rows: np.ndarray
    formula_ids: np.ndarray
    scan_ids: np.ndarray
    target: int = -1
    cand_ik14: tuple[str, ...] | None = None
    bag_formula: str = ""
    owner_id: str = ""
    fold_id: int = -1
    weight: float = 1.0
    cand_phys_extra: np.ndarray | None = None
    ctx_feat: np.ndarray | None = None
    is_gen: np.ndarray | None = None
    templates: Sequence[TemplateSpectrum] | None = None
    scan_raw_mz: Sequence[np.ndarray | None] | None = None
    scan_suppressed_mz: Sequence[np.ndarray | None] | None = None
    scan_instrument_ids: np.ndarray | None = None


@dataclass(kw_only=True)
class ObservedBagSpec(JointBagSpec):
    """Raw producer signature stays attached when the external judge adds labels."""

    producer: str
    observation_sha256: str


@dataclass(frozen=True)
class JointForwardPairformerConfig:
    """Configuration for ``JointForwardPairformerV33``."""

    k_total: int = 128
    k_grad: int = 32
    k_top_frac: float = 0.5
    k_grad_truth_policy: str = "label_blind"  # strictly label_blind only (ensure_truth forbidden)
    frag_post_dim: int = 32
    identical_numerics: bool = True
    freeze_forward: bool = False
    freeze_gnn_embed: bool = False
    shuffle_template_correspondence: bool = False
    max_scans_per_bag: int = 4
    max_obs_peaks: int = DEFAULT_MAX_OBS_PEAKS
    max_absent_peaks: int = DEFAULT_MAX_ABSENT_PEAKS
    measured_first: bool = field(default=False, kw_only=True)
    max_templates: int = DEFAULT_N_TEMPLATES
    max_tmpl_peaks: int = DEFAULT_MAX_TMPL_PEAKS
    absent_min_p_pred: float = 0.02  # zero removes both the lane and post-binning floors
    absent_bin_width_da: float = 0.01
    absent_tol_da: float = 0.015
    absent_ppm_tol: float = 20.0
    absent_max_above_pmz_da: float = 0.5
    absent_rank_mode: str = "max_minus_median"
    absent_std_tiebreak: float = 0.15
    separate_precursor_peak: bool = True
    precursor_ppm_tol: float = 50.0
    precursor_min_da: float = 0.05
    hits: int = 4
    edge_mult: int = 24
    # Serving limits apply per Forward pass; zero removes the corresponding limit.
    eval_max_frag_slots: int = 160_000
    eval_max_pairs: int = 320_000
    fast_eval_kernels: bool = False
    # Loss weights (all CLI-ablatable)
    w_phys: float = 1.0
    w_sf: float = 0.5
    w_aux_nll: float = 0.1
    w_occ_bce: float = 0.05
    w_outside: float = 0.0
    detach_outside: bool = False
    a1_context: str | None = field(default=None, kw_only=True)
    w_l2sp: float = 2.0
    l2sp_mode: str = "decoupled"  # "decoupled" (direct pull toward theta0 after opt.step) or "additive"
    l2sp_gnn_mult: float = 5.0
    residual_l2: float = 1e-3
    temperature: float = 1.0
    # Additional no-grad state kept only until this slate's peak axis is known.
    # Zero restores recomputation of all but the last chunk.
    eval_reuse_max_bytes: int = 512 << 20
    # Shape-based allowance per joint autograd graph. Zero keeps the
    # Forward checkpoint's original activation rematerialization policy.
    grad_reuse_bytes: int = 0
    k_grad_estimator: str = "subset"
    cleavage_mode: str = "off"
    observations: str | None = field(default=None, kw_only=True)
    matched_k_grad_replay: bool = False

    def peak_limits(self, pc: BilateralPairformerConfig, n_obs: int = 0) -> tuple[int, int]:
        """Observed capacity and remaining absence capacity after selecting n_obs.

        With measured_first, only observations may borrow from the other
        quota. Sparse bags keep their existing predicted-absence limit.
        """
        observed = min(self.max_obs_peaks, pc.max_obs_peaks)
        absent = self.max_absent_peaks if pc.use_absent_peaks else 0
        if not self.measured_first:
            return observed, absent
        absent = min(absent, pc.max_absent_peaks)
        total = observed + absent
        return total, min(absent, max(0, total - n_obs))

    def __post_init__(self) -> None:
        if self.matched_k_grad_replay and (not self.identical_numerics or self.fast_eval_kernels):
            raise ValueError("Matched K_grad replay requires identical numerics and the same serving kernels")
        if self.cleavage_mode not in ("off", "aligned", "independent"):
            raise ValueError(f"Unknown cleavage_mode: {self.cleavage_mode!r}")
        if self.observations is not None:
            from casmi.v33.observations import PROFILE

            if self.observations != PROFILE:
                raise ValueError("Unknown observation profile")
        if not 0.0 <= self.absent_min_p_pred <= 1.0:
            raise ValueError(f"absent_min_p_pred must be in [0, 1], got {self.absent_min_p_pred}")
        if self.absent_rank_mode not in ("max_minus_median", "std", "two_sided_median", "occupancy_range"):
            raise ValueError(f"Unknown absent_rank_mode: {self.absent_rank_mode!r}")
        if self.absent_rank_mode == "occupancy_range" and self.absent_min_p_pred != 0:
            raise ValueError("occupancy_range requires absent_min_p_pred=0")
        if not math.isfinite(self.absent_bin_width_da) or self.absent_bin_width_da <= 0.0:
            raise ValueError("absent_bin_width_da must be positive and finite")
        if self.k_total < 1:
            raise ValueError(f"k_total must be >= 1, got {self.k_total}")
        if self.k_grad < 0:
            raise ValueError(f"k_grad must be >= 0, got {self.k_grad}")
        if not (0.0 <= self.k_top_frac <= 1.0):
            raise ValueError(f"k_top_frac must be in [0, 1], got {self.k_top_frac}")
        if self.k_grad_truth_policy != "label_blind":
            raise ValueError(
                f"k_grad_truth_policy={self.k_grad_truth_policy!r} is forbidden (leak risk); "
                f"only 'label_blind' is allowed!"
            )
        if self.k_grad_estimator not in ("subset", "importance", "importance_cv"):
            raise ValueError(f"Unknown k_grad_estimator: {self.k_grad_estimator!r}")
        if self.k_grad_estimator != "subset" and not self.identical_numerics:
            raise ValueError("Importance sampling requires identical_numerics for selection-independent scores")
        if self.l2sp_mode not in ("decoupled", "additive"):
            raise ValueError(f"l2sp_mode must be 'decoupled' or 'additive', got {self.l2sp_mode!r}")
        if self.frag_post_dim < 0:
            raise ValueError(f"frag_post_dim must be >= 0, got {self.frag_post_dim}")
        if self.max_scans_per_bag < 1:
            raise ValueError(f"max_scans_per_bag must be >= 1, got {self.max_scans_per_bag}")
        if self.l2sp_gnn_mult < 0.0:
            raise ValueError(f"l2sp_gnn_mult must be >= 0, got {self.l2sp_gnn_mult}")
        check_context(self.a1_context)
        if not math.isfinite(self.w_outside) or self.w_outside < 0 or (self.detach_outside and not self.w_outside):
            raise ValueError("Invalid outside loss weight or disabled detached head")
        if self.eval_reuse_max_bytes < 0:
            raise ValueError("eval_reuse_max_bytes must be nonnegative")
        if self.grad_reuse_bytes < 0:
            raise ValueError("grad_reuse_bytes must be nonnegative")


# ---------------------------------------------------------------------------
# Differentiable Numerics Primitives (Zero NaN, Bitwise-Identical Grad/NoGrad)
# ---------------------------------------------------------------------------


class _BitwiseValueReplace(torch.autograd.Function):
    """Preserve ``val_exact`` while routing the (optionally weighted) gradient to ``grad_src``.

    Call only after checking drift on every row being substituted.
    """

    @staticmethod
    def forward(ctx, val_exact: torch.Tensor, grad_src: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(weight)
        return val_exact

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (weight,) = ctx.saved_tensors
        return None, grad_out if weight is None else grad_out * weight, None


@torch.no_grad()
def _replacement_drift(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    max_abs_tol: float | None = None,
    max_rel_tol: float | None = None,
    nontrivial_thresh: float = 1e-2,
) -> torch.Tensor:
    """Per-field (peak error, peak relative error, failed) on compact [field, value] tensors."""
    if a.shape[1] == 0:
        return a.new_zeros((a.shape[0], 3), dtype=torch.float32)

    bf16 = torch.is_autocast_enabled() or a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16
    abs_lim = max_abs_tol if max_abs_tol is not None else (1e-2 if bf16 else (1e-4 if a.is_cuda else 1e-5))
    rel_lim = max_rel_tol if max_rel_tol is not None else (0.05 if bf16 else 1e-3)
    a, b = a.float(), b.float()
    diff = (a - b).abs()
    scale = torch.maximum(a.abs(), b.abs())
    peak = diff.amax(dim=1)
    if bf16:
        # Large individual softmax coordinates can move by a BF16 ULP. Check
        # both RMS and peak drift separately for each field at its own scale.
        if max_abs_tol is None:
            rms_tol = (0.02 * scale.square().mean(dim=1).sqrt()).clamp_min(abs_lim)
            peak_tol = (0.10 * scale.amax(dim=1)).clamp_min(0.15)
        else:
            rms_tol = peak_tol = torch.full_like(peak, abs_lim)
        failed = (diff.square().mean(dim=1).sqrt() > rms_tol) | (peak > peak_tol)
        threshold = (rms_tol / max(rel_lim, 1e-6)).clamp_min(nontrivial_thresh)[:, None]
    else:
        threshold = nontrivial_thresh
        failed = (diff > (rel_lim * scale).clamp_min(abs_lim)).any(dim=1) if a.is_cuda else peak > abs_lim
    relative = torch.where(scale > threshold, diff / scale, 0.0).amax(dim=1)
    return torch.stack((peak, relative, failed), dim=1)


def _check_replacement_drift(names: Sequence[str], stats: torch.Tensor) -> tuple[float, float]:
    """Read all guard results together before admitting any substitutions."""
    max_abs = max_rel = 0.0
    for name, (peak, relative, failed) in zip(names, stats.tolist(), strict=True):
        if failed or not math.isfinite(peak) or not math.isfinite(relative):
            raise RuntimeError(
                f"FAIL-CLOSED: pre-substitution K_grad vs K_nograd divergence on {name!r}: "
                f"pre_sub_max_abs_diff={peak:.3e}, pre_sub_max_rel_diff={relative:.3e}! "
                "Refusing to mask divergence via _BitwiseValueReplace."
            )
        max_abs = max(max_abs, peak)
        max_rel = max(max_rel, relative)
    return max_abs, max_rel


@torch.no_grad()
def _check_hybrid_grid(
    exact: Mapping[str, torch.Tensor],
    grad: Mapping[str, torch.Tensor],
    selected: np.ndarray,
    sampled_rows: SampledGrid | None = None,
    report: dict[str, torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Check sampled candidate rows without expanding masks over peaks or latent channels."""
    groups: dict[tuple[int, torch.dtype], list[str]] = {}
    for name, value in grad.items():
        if value.requires_grad:
            groups.setdefault((math.prod(value.shape[2:]), value.dtype), []).append(name)
    if not groups:
        return 0.0, 0.0
    dev = next(iter(grad.values())).device
    rows = sampled_rows.rows if sampled_rows is not None else torch.from_numpy(np.flatnonzero(selected)).to(dev, non_blocking=True)
    names, stats = [], []
    for fields in groups.values():
        # Batch fields with equal width, keeping separate tolerances and avoiding
        # padding scalar outputs to the fragment-state width.
        def compact(grid: Mapping[str, torch.Tensor], keys: list[str] = fields) -> torch.Tensor:
            if sampled_rows is not None and grid is grad:
                parts = [sampled_rows.active(grid[key]).reshape(-1) for key in keys]
            else:
                parts = [grid[key].flatten(0, 1).index_select(0, rows).reshape(-1) for key in keys]
            return torch.stack(parts) if len(parts) > 1 else parts[0].unsqueeze(0)

        names.extend(fields)
        stats.append(_replacement_drift(compact(exact), compact(grad)))
    per_field = torch.cat(stats)
    if report is not None:
        report.update(zip(names, per_field.unbind(), strict=True))
    return _check_replacement_drift(names, per_field)


def bitwise_value_replace_checked(
    val_exact: torch.Tensor,
    grad_src: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    name: str = "tensor",
    max_abs_tol: float | None = None,
    max_rel_tol: float | None = None,
    nontrivial_thresh: float = 1e-2,
) -> tuple[torch.Tensor, float, float]:
    """Single-tensor counterpart of the training guard, with optional broadcast mask."""
    a, b = val_exact.detach(), grad_src.detach()
    if mask is not None:
        m = mask.bool()
        while m.ndim < a.ndim:
            m = m.unsqueeze(-1)
        m = m.expand_as(a)
        a, b = a[m], b[m]
    stats = _replacement_drift(
        a.reshape(1, -1),
        b.reshape(1, -1),
        max_abs_tol=max_abs_tol,
        max_rel_tol=max_rel_tol,
        nontrivial_thresh=nontrivial_thresh,
    )
    pre_abs, pre_rel = _check_replacement_drift([name], stats)
    return _BitwiseValueReplace.apply(val_exact, grad_src, None), pre_abs, pre_rel


def truncate_bag_candidates_unbiased(
    bag: JointBagSpec,
    k_total: int,
    *,
    generator: torch.Generator | None = None,
    eval_mode: bool = False,
    eval_score_col: int = 8,
) -> JointBagSpec:
    """Truncate a bag with ``> k_total`` candidates without truth-order bias.

    - ``eval_mode=False`` (training): unbiased shuffle (via ``generator`` or deterministic content hash)
      BEFORE slicing ``[:k_total]``, preventing truth-first shards from biasing truncation.
    - ``eval_mode=True`` (eval / serve): truncates by a strictly **label-blind** retrieval score
      (``cand_phys_extra[:, eval_score_col]``, i.e. ``s_ret`` at col 8 when available) descending, with
      ties broken by a deterministic content-hash shuffle (NEVER random truncation at eval, which wastes
      recall, and NEVER raw input shard order!).
    """
    n_raw = int(len(bag.cand_mc_rows))
    k_cap = int(k_total)
    if n_raw <= k_cap:
        return bag

    def _det_perm() -> np.ndarray:
        h = hashlib.sha256()
        h.update(np.asarray(bag.cand_mc_rows, dtype=np.int64).tobytes())
        h.update(np.asarray(bag.scan_ids, dtype=np.int64).tobytes())
        seed_int = int.from_bytes(h.digest()[:8], "little")
        return np.random.default_rng(seed_int).permutation(n_raw)

    if eval_mode:
        tie_rank = np.empty(n_raw, dtype=np.int64)
        tie_perm = _det_perm()
        tie_rank[tie_perm] = np.arange(n_raw, dtype=np.int64)
        cpe = bag.cand_phys_extra
        if (
            cpe is not None
            and np.asarray(cpe).ndim == 2
            and np.asarray(cpe).shape[0] == n_raw
            and np.asarray(cpe).shape[1] > int(eval_score_col)
        ):
            sc = np.nan_to_num(
                np.asarray(cpe, dtype=np.float64)[:, int(eval_score_col)],
                nan=-1e9,
                posinf=1e9,
                neginf=-1e9,
            )
            order = np.lexsort((tie_rank, -sc))
            keep = order[:k_cap]
        else:
            keep = tie_perm[:k_cap]
    else:
        if generator is not None:
            perm = torch.randperm(n_raw, generator=generator).numpy()
        else:
            perm = _det_perm()
        keep = perm[:k_cap]

    return take_bag_candidates(bag, keep)


def take_bag_candidates(bag: JointBagSpec, indices: np.ndarray) -> JointBagSpec:
    """Slice all candidate-indexed fields together and map a discarded truth to a miss."""
    keep = np.asarray(indices, dtype=np.int64)
    if keep.ndim != 1 or np.any((keep < 0) | (keep >= len(bag.cand_mc_rows))):
        raise IndexError("candidate indices must be a vector of valid row positions")
    hits = np.flatnonzero(keep == int(bag.target))
    return replace(
        bag,
        cand_mc_rows=np.asarray(bag.cand_mc_rows, dtype=np.int64)[keep],
        formula_ids=np.asarray(bag.formula_ids, dtype=np.int64)[keep],
        target=int(hits[0]) if hits.size else -1,
        cand_ik14=tuple(bag.cand_ik14[i] for i in keep) if bag.cand_ik14 is not None else None,
        cand_phys_extra=np.asarray(bag.cand_phys_extra)[keep] if bag.cand_phys_extra is not None else None,
        ctx_feat=np.asarray(bag.ctx_feat)[keep] if bag.ctx_feat is not None else None,
        is_gen=np.asarray(bag.is_gen)[keep] if bag.is_gen is not None else None,
    )


def _sum_rows(
    values: torch.Tensor, index: torch.Tensor, size: int, stable: bool, *, presorted: bool = False,
) -> torch.Tensor:
    """The matched reference cannot use unordered floating-point CUDA atomics."""
    if stable:
        matrix = values[:, None] if values.ndim == 1 else values
        pooled = segment_pool(matrix, index, size, presorted=presorted)
        return pooled[:, 0] if values.ndim == 1 else pooled
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, index, values)


def _safe_scatter_lse(
    src: torch.Tensor,
    index: torch.Tensor,
    size: int,
    valid: torch.Tensor | None = None,
    *, stable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 1D grouped log-sum-exp with strictly finite backward on empty/invalid entries."""
    dev = src.device
    if src.numel() == 0 or size == 0:
        return (
            torch.full((size,), -torch.inf, device=dev, dtype=torch.float32),
            torch.zeros((size,), device=dev, dtype=torch.bool),
        )
    s32 = src.float()
    v = torch.isfinite(s32) if valid is None else (valid.bool() & torch.isfinite(s32))
    idx = index.long()
    neg_inf = torch.full_like(s32, -torch.inf)
    s_masked = torch.where(v, s32, neg_inf)
    m = torch.full((size,), -torch.inf, device=dev, dtype=torch.float32)
    m = m.scatter_reduce(0, idx, s_masked, reduce="amax", include_self=True)
    has = torch.isfinite(m)
    m_safe = torch.where(has, m, torch.zeros_like(m)).detach()
    diff = torch.where(v, s32 - m_safe[idx], torch.zeros_like(s32))
    exp_v = torch.where(v, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(s32))
    sum_exp = _sum_rows(exp_v, idx, size, stable)
    has_out = has & (sum_exp > 0.0)
    out = torch.where(
        has_out,
        torch.log(torch.where(has_out, sum_exp, torch.ones_like(sum_exp))) + m_safe,
        torch.full((size,), -torch.inf, device=dev, dtype=torch.float32),
    )
    return out, has_out


def _safe_scatter_softmax(
    logits: torch.Tensor,
    index: torch.Tensor,
    size: int,
    valid: torch.Tensor | None = None,
    *, stable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable grouped softmax returning ``(weights (E,), lse (size,), has_valid (size,))``."""
    lse, has = _safe_scatter_lse(logits, index, size, valid=valid, stable=stable)
    if logits.numel() == 0:
        return torch.zeros_like(logits, dtype=torch.float32), lse, has
    s32 = logits.float()
    idx = index.long()
    v = (torch.isfinite(s32) if valid is None else (valid.bool() & torch.isfinite(s32))) & has[idx]
    lse_safe = torch.where(has, lse, torch.zeros_like(lse))
    diff = torch.where(v, (s32 - lse_safe[idx]).clamp(min=-60.0, max=0.0), torch.zeros_like(s32))
    w = torch.where(v, torch.exp(diff), torch.zeros_like(s32))
    w_sum = _sum_rows(w, idx, size, stable)
    w_norm = torch.where(v, w / w_sum[idx].clamp(min=1e-12), torch.zeros_like(w))
    return w_norm, lse, has


def _identical_fragment_context(
    model: ForwardPhysicsV5,
    x: torch.Tensor,
    indexed: dict[str, torch.Tensor],
    glob: torch.Tensor,
    *,
    identical_numerics: bool = True,
    grad_budget: GradBudget | None = None,
) -> torch.Tensor:
    """Run ``FragmentCascadeBlock`` stack with bitwise-identical grad vs no_grad kernels."""
    if not model.cfg.frag_layers:
        return x
    if not identical_numerics:
        return model.fragment_context(x, indexed, glob)
    fm, lo, hi = indexed["frag_mol"], indexed["frag_lo"], indexed["frag_hi"]
    chunk_len = lo.shape[0] // indexed["chunk_row"].shape[0]
    x = x.float()
    # Passing head_dim=None disables inference-only _can_triton_run_attn / _can_ragged_fp16 plans
    # while keeping fast FlexAttention (SM80+) and deterministic packed DAG SDPA (CPU/SM75) IDENTICAL
    # for both torch.enable_grad() and torch.no_grad().
    ctx = CascadeContext.build(
        fm,
        lo,
        hi,
        indexed["mol_atoms"],
        indexed["frag_formula"],
        indexed["frag_cuts"],
        chunk_len,
        glob.shape[0],
        indexed["formula_vec"].shape[0],
        None if model.cfg.frag_cascade_dag is True else model.cascade_byte_table,
        scale_invariant=model.cfg.frag_cascade_scale,
        asymmetric=model.cfg.frag_cascade_asym,
        exact_dag=model.cfg.frag_cascade_dag,
        head_dim=None,
    )
    use_ckpt = model.cfg.checkpoint_cascade and model.training and torch.is_grad_enabled()
    keep = 0
    if use_ckpt and grad_budget is not None:
        keep = grad_budget.cascade(
            len(model.frag_set), slots=x.shape[0], width=x.shape[-1], heads=model.cfg.frag_heads,
            ffn_mult=model.cfg.ffn_mult, mixed=torch.is_autocast_enabled(x.device.type),
            flex=_can_flex_cascade(x.device),
        )
    for layer, block in enumerate(model.frag_set):
        if use_ckpt and layer >= keep:
            # Backward recomputation runs after the caller's SDPA context
            # exits. Keep exactly the same packed attention graph there.
            def _replay(t, _b=block):
                with sdpa_kernel(SDPBackend.MATH):
                    return _b(t, ctx)

            x = rematerialize(
                _replay,
                x,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            x = block(x, ctx)
    return x


def _identical_energy_capped_single_k_chunk(
    model: ForwardPhysicsV5,
    h_in: torch.Tensor,
    gk: torch.Tensor,
    bk: torch.Tensor,
    pair_spec: torch.Tensor,
    *,
    scale_precomputed: bool,
    presorted: bool,
) -> torch.Tensor:
    """Single-energy capped logits on one chunk with strictly identical FP32/act path for grad & no_grad."""
    dev = h_in.device.type
    act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else h_in.dtype
    gb_src = torch.cat((gk, bk), dim=-1)
    gb = gather(gb_src.to(act), pair_spec, presorted=presorted)
    g_part, b_part = gb.chunk(2, dim=-1)
    scale = g_part if scale_precomputed else (1.0 + torch.tanh(g_part.float())).to(act)
    mod = h_in.to(act) * scale + b_part

    seq = model.item_hidden_pre
    if model.cfg.energy_before_hidden:
        if (
            isinstance(seq, nn.Sequential)
            and len(seq) == 3
            and isinstance(seq[1], nn.Linear)
            and isinstance(seq[2], nn.LayerNorm)
        ):
            lin = seq[1]
            ln = seq[2]
            with torch.autocast(dev, enabled=False):
                u = seq[0](mod)
                if act in (torch.bfloat16, torch.float16) and u.dtype == act:
                    y = F.linear(u, lin.weight.to(act), lin.bias.to(act) if lin.bias is not None else None)
                else:
                    y = lin(u)
                if act == torch.bfloat16 and y.dtype == torch.bfloat16:
                    pre = F.layer_norm(
                        y,
                        ln.normalized_shape,
                        ln.weight.to(act) if ln.weight is not None else None,
                        ln.bias.to(act) if ln.bias is not None else None,
                        ln.eps,
                    )
                    hk = F.gelu(pre)
                else:
                    pre = F.layer_norm(
                        y.float(),
                        ln.normalized_shape,
                        ln.weight.float() if ln.weight is not None else None,
                        ln.bias.float() if ln.bias is not None else None,
                        ln.eps,
                    )
                    hk = F.gelu(pre)
                # Always run item_out in FP32 identically for both grad and no_grad!
                raw = F.linear(
                    hk.float(),
                    model.item_out.weight.float(),
                    model.item_out.bias.float() if model.item_out.bias is not None else None,
                )
                return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        pre = model._apply_item_hidden_pre(mod, act)
        with torch.autocast(dev, enabled=False):
            hk = F.gelu(pre.float())
            raw = F.linear(
                hk,
                model.item_out.weight.float(),
                model.item_out.bias.float() if model.item_out.bias is not None else None,
            )
            return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    with torch.autocast(dev, enabled=False):
        hk = F.gelu(mod.float())
        raw = F.linear(
            hk,
            model.item_out.weight.float(),
            model.item_out.bias.float() if model.item_out.bias is not None else None,
        )
        return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)


def _identical_energy_capped_single_k(
    model: ForwardPhysicsV5,
    h_in: torch.Tensor,
    gk: torch.Tensor,
    bk: torch.Tensor,
    pair_spec: torch.Tensor,
    *,
    scale_precomputed: bool,
    presorted: bool,
    pair_chunk: int = 262_144,
) -> torch.Tensor:
    """Single-energy capped logits with bounded-VRAM pair chunking and identical grad/no_grad numerics."""
    n_pairs = int(h_in.shape[0])
    if n_pairs <= pair_chunk:
        return _identical_energy_capped_single_k_chunk(
            model, h_in, gk, bk, pair_spec, scale_precomputed=scale_precomputed, presorted=presorted
        )
    parts: list[torch.Tensor] = []
    for p0 in range(0, n_pairs, pair_chunk):
        p1 = min(n_pairs, p0 + pair_chunk)
        parts.append(
            _identical_energy_capped_single_k_chunk(
                model,
                h_in[p0:p1],
                gk,
                bk,
                pair_spec[p0:p1],
                scale_precomputed=scale_precomputed,
                presorted=presorted,
            )
        )
    return torch.cat(parts, dim=0)


def _identical_combine_energies_and_observe(
    model: ForwardPhysicsV5,
    row_logits_k: torch.Tensor,
    iv: torch.Tensor,
    row_mass: torch.Tensor,
    spec_pmz: torch.Tensor,
    row_spec: torch.Tensor,
    domain_id: torch.Tensor,
    live: torch.Tensor,
    log_pi: torch.Tensor,
    f_obs: torch.Tensor,
    *,
    presorted: bool = True,
    is_count: torch.Tensor | None = None,
    spec_bpi: torch.Tensor | None = None,
    item_valid: torch.Tensor | None = None,
    trans: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observation step executing the EXACT same ops for ``torch.enable_grad()`` and ``torch.no_grad()``."""
    dev = row_logits_k.device
    K, R, n_items = row_logits_k.shape
    S = domain_id.shape[0]
    rs = row_spec.long()
    if item_valid is None:
        j = torch.arange(n_items, device=dev, dtype=torch.int64)
        item_valid = ((iv[:, None] >> j[None, :]) & 1) != 0
    if trans is None:
        trans = model.obs.transmission(row_mass, spec_pmz, rs, domain_id, presorted=presorted)
    row_lse_base = safe_row_lse(row_logits_k, item_valid[None, :, :])
    row_lse_k = torch.where(torch.isfinite(row_lse_base), row_lse_base + trans[None, :], -torch.inf)
    spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), rs, S, presorted=presorted, all_finite=False)
    z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
    row_z = gather(z_safe, rs, presorted=presorted).transpose(0, 1)
    row_live = live[rs].transpose(0, 1)
    row_log_pi = gather(log_pi, rs, presorted=presorted).transpose(0, 1)
    pi_k_2d = torch.where(row_live, row_log_pi, torch.zeros_like(row_log_pi))
    bias_kr = trans[None, :] - row_z + pi_k_2d

    # Always run _SafeDim0LSEWithRowBias.apply regardless of K or is_grad_enabled -> 0.0 ULP diff!
    log_p_raw = _SafeDim0LSEWithRowBias.apply(row_logits_k, bias_kr, item_valid, row_live)
    valid_out = (row_live[:, :, None] & torch.isfinite(row_logits_k)).any(dim=0) & item_valid

    use_cnt_floor = bool(model.cfg.use_count_noise and is_count is not None and spec_bpi is not None)
    if not (model.cfg.censored_floor or use_cnt_floor):
        return log_p_raw, valid_out

    log_f_eff, sigma_det = model.obs.floor_params(f_obs, domain_id)
    if use_cnt_floor:
        assert is_count is not None and spec_bpi is not None
        from casmi.forward.physics_v5 import COUNT_DETECT_FLOOR_COUNTS

        bpi_safe = torch.where(
            is_count,
            spec_bpi.double().clamp(min=COUNT_DETECT_FLOOR_COUNTS),
            torch.full((S,), COUNT_DETECT_FLOOR_COUNTS, device=dev, dtype=torch.float64),
        )
        log_f_cnt = torch.log((COUNT_DETECT_FLOOR_COUNTS / bpi_safe).clamp(min=1e-9, max=1.0)).float()
        log_f_eff = torch.where(is_count, log_f_cnt, log_f_eff)

    row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
    row_sig = gather(sigma_det[:, None], rs, presorted=presorted)
    safe_raw = torch.where(valid_out, log_p_raw, torch.zeros_like(log_p_raw))
    log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
    det_unnorm = torch.where(valid_out, safe_raw + log_d, -torch.inf)
    det_row_lse = safe_row_lse(det_unnorm, valid_out)
    det_z = segment_lse_1d(det_row_lse, rs, S, presorted=presorted)
    det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
    log_p_det = torch.where(valid_out, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)
    if use_cnt_floor and not model.cfg.censored_floor:
        assert is_count is not None
        row_is_cnt = gather(is_count.float()[:, None], rs, presorted=presorted) > 0.5
        log_p_det = torch.where(row_is_cnt, log_p_det, log_p_raw)
    return log_p_det, valid_out


# ---------------------------------------------------------------------------
# Fast Zero-RDKit Packing from MolStore + PackedSpectra (Cached Sizes + Direct Gather)
# ---------------------------------------------------------------------------


class MolGroupSizeCache:
    """Compact in-RAM cache for ``MolStore.group_sizes`` (``na, nb, nu, nf, status``) eliminating cold mmap faults.

    Uses a sorted dense ``int64`` key array + ``(U, 5)`` ``int32`` table (~5.6 MB for 200k unique
    molecules!) with a tiny lazy dict overlay that periodically compacts into the sorted table so
    128-molecule bag lookups take ``< 0.05 ms``.
    """

    def __init__(self, ms: MolStore, *, compact_thresh: int = 2048) -> None:
        self.ms = ms
        self._compact_thresh = max(64, int(compact_thresh))
        self._keys = np.zeros(0, dtype=np.int64)
        self._sizes = np.zeros((0, 5), dtype=np.int32)  # [na, nb, nu, nf, status]
        self._extra: dict[int, tuple[int, int, int, int, int]] = {}
        # Hint MADV_RANDOM once on mmap record columns so random gathers never trigger MB sequential readahead.
        if not bool(getattr(ms, "_random", False)) and hasattr(ms, "_record_columns"):
            try:
                from casmi.cache import random_access

                for col, _ in ms._record_columns():
                    random_access(col)
                setattr(ms, "_random", True)
            except Exception:
                pass

    def __len__(self) -> int:
        return int(self._keys.size) + len(self._extra)

    def _compact(self) -> None:
        if not self._extra:
            return
        ex_items = sorted(self._extra.items())
        ex_keys = np.fromiter((k for k, _ in ex_items), dtype=np.int64, count=len(ex_items))
        ex_sizes = np.asarray([v for _, v in ex_items], dtype=np.int32)
        if self._keys.size == 0:
            self._keys = ex_keys
            self._sizes = ex_sizes
        else:
            all_k = np.concatenate((self._keys, ex_keys), axis=0)
            all_s = np.concatenate((self._sizes, ex_sizes), axis=0)
            order = np.argsort(all_k, kind="mergesort")
            self._keys = all_k[order]
            self._sizes = all_s[order]
        self._extra.clear()

    def prewarm(self, rows: np.ndarray) -> int:
        """Batch-populate cache for ``rows`` in sorted mmap order; returns count of newly fetched rows."""
        r_arr = np.asarray(rows, dtype=np.int64).reshape(-1)
        if r_arr.size == 0:
            return 0
        u = np.unique(r_arr)
        n_before = len(self)
        self.lookup_with_status(u)
        self._compact()
        return len(self) - n_before

    def lookup_with_status(
        self, mols: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(na, nb, nu, nf, status)`` matching ``ms.group_sizes`` & ``ms.status`` exactly."""
        m = np.asarray(mols, dtype=np.int64).reshape(-1)
        n = int(m.size)
        if n == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z.copy(), z.copy(), z.copy(), np.zeros(0, dtype=np.int8)

        out = np.empty((n, 5), dtype=np.int32)
        if self._keys.size > 0:
            pos = np.searchsorted(self._keys, m)
            pos_c = np.minimum(pos, self._keys.size - 1)
            hit = (pos < self._keys.size) & (self._keys[pos_c] == m)
            if np.any(hit):
                out[hit] = self._sizes[pos_c[hit]]
            miss_idx = np.flatnonzero(~hit)
        else:
            miss_idx = np.arange(n, dtype=np.int64)

        if miss_idx.size > 0:
            still_miss_pos: list[int] = []
            still_miss_rows: list[int] = []
            extra = self._extra
            for idx_i in miss_idx.tolist():
                row_i = int(m[idx_i])
                cached = extra.get(row_i)
                if cached is not None:
                    out[idx_i] = cached
                else:
                    still_miss_pos.append(idx_i)
                    still_miss_rows.append(row_i)

            if still_miss_rows:
                u_miss, inv = np.unique(np.asarray(still_miss_rows, dtype=np.int64), return_inverse=True)
                na_u = self.ms.group_sizes("atom_off", u_miss).astype(np.int32, copy=False)
                nb_u = self.ms.group_sizes("bond_off", u_miss).astype(np.int32, copy=False)
                nu_u = self.ms.group_sizes("formula_off", u_miss).astype(np.int32, copy=False)
                nf_u = self.ms.group_sizes("frag_off", u_miss).astype(np.int32, copy=False)
                st_u = np.asarray(self.ms.status[u_miss], dtype=np.int32)
                fetched = np.stack((na_u, nb_u, nu_u, nf_u, st_u), axis=1)
                for row_v, a_v, b_v, u_v, f_v, s_v in zip(
                    u_miss.tolist(), na_u.tolist(), nb_u.tolist(), nu_u.tolist(), nf_u.tolist(), st_u.tolist(), strict=True
                ):
                    extra[row_v] = (a_v, b_v, u_v, f_v, s_v)
                out[np.asarray(still_miss_pos, dtype=np.int64)] = fetched[inv]
                if len(extra) >= self._compact_thresh:
                    self._compact()

        return (
            out[:, 0].astype(np.int64),
            out[:, 1].astype(np.int64),
            out[:, 2].astype(np.int64),
            out[:, 3].astype(np.int64),
            out[:, 4].astype(np.int8),
        )

    def lookup(self, mols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(na, nb, nu, nf)`` as ``int64`` arrays matching ``ms.group_sizes`` exactly."""
        na, nb, nu, nf, _ = self.lookup_with_status(mols)
        return na, nb, nu, nf


def get_mol_group_size_cache(ms: MolStore) -> MolGroupSizeCache:
    """Return (or lazily attach) the per-``MolStore`` ``MolGroupSizeCache``."""
    cache = getattr(ms, "_v33_group_size_cache", None)
    if isinstance(cache, MolGroupSizeCache) and cache.ms is ms:
        return cache
    cache = MolGroupSizeCache(ms)
    try:
        setattr(ms, "_v33_group_size_cache", cache)
    except (AttributeError, TypeError):
        pass
    return cache


def prewarm_mol_group_sizes(ms: MolStore, rows: np.ndarray) -> int:
    """Pre-populate ``ms``'s ``MolGroupSizeCache`` in sorted mmap order for zero-stall training."""
    return get_mol_group_size_cache(ms).prewarm(rows)


def _fast_gather_into_with_sizes(
    ms: MolStore,
    mols: np.ndarray,
    out: dict[str, np.ndarray],
    na: np.ndarray,
    nb: np.ndarray,
    nu: np.ndarray,
    nf: np.ndarray,
    *,
    statuses: np.ndarray | None = None,
    sort_formulas: bool = True,
) -> None:
    """Single-threaded direct gather byte-for-byte identical to ``gather_into(..., sort_formulas=True)``.

    Skips ``ThreadPoolExecutor``, redundant ``_Layout.over`` / ``group_sizes`` re-reads, and hundreds of
    per-bag ``mmap.madvise`` syscalls for small training/eval batches (``nm <= 1024``). For stored
    ``Heavy3CutMolStore`` overlays (``computed=False, has_overlay=True``), copies ``status != 1`` rows
    via compiled Numba ``_copy_packed_rows`` and invokes ``ms.fill`` ONLY on ``status == 1`` rows!
    """
    _refuse_compact_source(ms)
    mols = np.asarray(mols, dtype=np.int64)
    nm = int(mols.shape[0])
    if nm == 0:
        return

    offs: dict[str, np.ndarray] = {
        "atom_off": np.r_[0, np.cumsum(na)].astype(np.int64),
        "bond_off": np.r_[0, np.cumsum(nb)].astype(np.int64),
        "frag_off": np.r_[0, np.cumsum(nf)].astype(np.int64),
        "formula_off": np.r_[0, np.cumsum(nu)].astype(np.int64),
        CODE_GROUP: np.r_[0, np.cumsum(na * na)].astype(np.int64),
    }
    groups = ("atom_off", "bond_off", "frag_off", "formula_off")
    part: dict[str, np.ndarray] = {}
    for g in groups:
        tot = int(offs[g][-1])
        for name, (dtype, shape) in GROUPS[g].items():
            if len(out[name]) < tot:
                raise ValueError(f"{name} has room for {len(out[name])} entries; layout needs {tot}")
            part[name] = np.empty((tot, *shape), dtype) if name in TRANSFORMED else np.asarray(out[name][:tot])

    # Sort source rows ascending for page locality while writing to each molecule's exact destination offset.
    order = np.argsort(mols, kind="stable")
    src_rows = mols[order]
    dst_rows = order

    is_computed = bool(getattr(ms, "computed", False))
    has_overlay = bool(getattr(ms, "has_overlay", False))

    if is_computed:
        at = {
            "frag_off": offs["frag_off"][dst_rows],
            "formula_off": offs["formula_off"][dst_rows],
        }
        ms.fill(src_rows, part, at, threads=1)
        for g in ("atom_off", "bond_off"):
            src_off_g = getattr(ms, g)
            dst_starts_g = offs[g][dst_rows]
            for name, (_, shape) in GROUPS[g].items():
                width = int(np.prod(shape)) if shape else 1
                _copy_packed_rows(
                    part[name].reshape(-1),
                    getattr(ms, name).reshape(-1),
                    src_off_g,
                    src_rows,
                    dst_starts_g,
                    width,
                )
    elif has_overlay:
        st_ord = statuses[order] if statuses is not None else np.asarray(ms.status[src_rows], dtype=np.int8)
        is_s1 = st_ord == 1
        # Copy graph columns (atom_off, bond_off) for ALL rows via Numba memcpy.
        for g in ("atom_off", "bond_off"):
            src_off_g = getattr(ms, g)
            dst_starts_g = offs[g][dst_rows]
            for name, (_, shape) in GROUPS[g].items():
                width = int(np.prod(shape)) if shape else 1
                _copy_packed_rows(
                    part[name].reshape(-1),
                    getattr(ms, name).reshape(-1),
                    src_off_g,
                    src_rows,
                    dst_starts_g,
                    width,
                )
        # Copy stored frag/formula columns for status != 1 rows via fast Numba memcpy (NOT MolStore.fill's Python loop!).
        if not np.all(is_s1):
            s0_mask = ~is_s1
            src_s0 = src_rows[s0_mask]
            dst_s0 = dst_rows[s0_mask]
            for g in ("frag_off", "formula_off"):
                src_off_g = getattr(ms, g)
                dst_starts_g = offs[g][dst_s0]
                for name, (_, shape) in GROUPS[g].items():
                    width = int(np.prod(shape)) if shape else 1
                    _copy_packed_rows(
                        part[name].reshape(-1),
                        getattr(ms, name).reshape(-1),
                        src_off_g,
                        src_s0,
                        dst_starts_g,
                        width,
                    )
        # Upgrade ONLY status == 1 overlay rows (if any!).
        if np.any(is_s1):
            src_s1 = src_rows[is_s1]
            dst_s1 = dst_rows[is_s1]
            at_s1 = {
                "frag_off": offs["frag_off"][dst_s1],
                "formula_off": offs["formula_off"][dst_s1],
            }
            ms.fill(src_s1, part, at_s1, threads=1)
    else:
        for g in groups:
            src_off_g = getattr(ms, g)
            dst_starts_g = offs[g][dst_rows]
            for name, (_, shape) in GROUPS[g].items():
                width = int(np.prod(shape)) if shape else 1
                _copy_packed_rows(
                    part[name].reshape(-1),
                    getattr(ms, name).reshape(-1),
                    src_off_g,
                    src_rows,
                    dst_starts_g,
                    width,
                )

    # Exact _finish_block transform: sort formulas by (mol, mass) + compute pair codes.
    frag_formula = np.array(part["frag_formula"])
    if sort_formulas:
        f_order = _sort_formulas(offs["formula_off"], offs["frag_off"], part["formula_mass"], frag_formula)
        out["formulas"][: int(offs["formula_off"][-1])] = part["formulas"][f_order]
        out["formula_mass"][: int(offs["formula_off"][-1])] = part["formula_mass"][f_order]
    else:
        out["formulas"][: int(offs["formula_off"][-1])] = part["formulas"]
        out["formula_mass"][: int(offs["formula_off"][-1])] = part["formula_mass"]
    out["frag_formula"][: int(offs["frag_off"][-1])] = frag_formula

    n_codes = int(offs[CODE_GROUP][-1])
    code = np.empty(n_codes, np.uint8)
    _pair_codes(
        na,
        offs["bond_off"],
        part["bonds"],
        part["bond_feat"][:, 0].astype(np.int64),
        offs[CODE_GROUP][:-1],
        code,
    )
    out["code"][:n_codes] = code


def fragment_chunks(
    ms: MolStore,
    mol_rows: np.ndarray,
    *,
    max_slots: int,
    max_pairs: int,
    max_instances: int = 0,
) -> list[tuple[int, int]]:
    """Contiguous Forward batches. Each molecule consumes slots once, pairs once per scan."""
    n = len(mol_rows)
    if not n:
        return []
    mols, inv = first_unique(mol_rows)
    nf = get_mol_group_size_cache(ms).lookup(mols)[3]
    return _fragment_chunks_from_sizes(
        inv, nf, max_slots=max_slots, max_pairs=max_pairs, max_instances=max_instances,
    )


def _fragment_chunks_from_sizes(
    inv: np.ndarray, nf: np.ndarray, *, max_slots: int, max_pairs: int, max_instances: int = 0,
) -> list[tuple[int, int]]:
    n = len(inv)
    slots = max_slots if max_slots > 0 else int(nf.sum())
    pairs = max_pairs if max_pairs > 0 else int(nf[inv].sum())
    count = max_instances if max_instances > 0 else n
    if n <= count and int(nf.sum()) <= slots and int(nf[inv].sum()) <= pairs:
        return [(0, n)]

    chunks = []
    seen: set[int] = set()
    start = used_slots = used_pairs = 0
    for i, m in enumerate(inv.tolist()):
        size = int(nf[m])
        if i > start and (
            i - start >= count or used_pairs + size > pairs
            or (m not in seen and used_slots + size > slots)
        ):
            chunks.append((start, i))
            start, used_slots, used_pairs = i, 0, 0
            seen.clear()
        if m not in seen:
            seen.add(m)
            used_slots += size
        used_pairs += size
    chunks.append((start, n))
    return chunks


def pack_mol_scan_instances(
    ms: MolStore,
    spectra: PackedSpectra,
    inst_mc_rows: np.ndarray,
    inst_scan_ids: np.ndarray,
    device: torch.device,
    *,
    edge_mult: int = 24,
    pin_memory: bool = False,
    size_cache: MolGroupSizeCache | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Pack arbitrary ``(mol_row, scan_id)`` instances directly from ``MolStore`` + ``PackedSpectra``.

    ZERO RDKit calls: uses cached ``MolGroupSizeCache`` + fast single-threaded direct gather
    (for ``nm <= 1024``, byte-for-byte identical to ``gather_into(..., sort_formulas=True)``) +
    ``first_fit`` + ``gpumatch.expand`` + ``gpu_peak_features`` into an exact tight ``RaggedShape``.
    """
    i_mol_raw = np.asarray(inst_mc_rows, dtype=np.int64)
    i_sid_raw = np.asarray(inst_scan_ids, dtype=np.int64)
    n_inst = int(i_mol_raw.shape[0])
    if n_inst == 0:
        raise ValueError("pack_mol_scan_instances requires at least 1 instance")

    mols, im = first_unique(i_mol_raw)
    unique_sids, isp = first_unique(i_sid_raw)
    nm = int(mols.shape[0])
    ns = int(unique_sids.shape[0])

    cache = size_cache if size_cache is not None else get_mol_group_size_cache(ms)
    na, nb, nu, nf, st_m = cache.lookup_with_status(mols)

    sp_off = np.asarray(spectra.off)
    sp_mz = np.asarray(spectra.mz)
    sp_w = np.asarray(spectra.w)
    npk = (sp_off[unique_sids + 1] - sp_off[unique_sids]).astype(np.int64)

    max_atoms = int(na.max()) if nm > 0 else 1
    row_len = max(64, int(1 << max(6, (max_atoms + 1).bit_length())))
    chunk_len = 64

    # Pack molecules tightly into token rows via first_fit.
    max_rows_cap = max(nm + 2, int(np.ceil((na + 1).sum() / max(1, row_len))) + nm)
    row, off = first_fit(na + 1, row_len, max_rows_cap)
    if (row < 0).any():
        row_len = max(row_len, max_atoms + 2)
        row, off = first_fit(na + 1, row_len, nm + 2)
    nr = int(row.max()) + 1
    row_tot = np.bincount(row, weights=nf, minlength=nr).astype(np.int64)
    row_pad = np.maximum(chunk_len, -(-row_tot // chunk_len) * chunk_len)
    n_chunks = int((row_pad // chunk_len).sum())

    order = np.lexsort((off, row))
    row_base = np.cumsum(row_pad) - row_pad
    cum = np.cumsum(nf[order]) - nf[order]
    first_of_row = np.cumsum(row_tot) - row_tot
    slot0 = np.empty(nm, dtype=np.int64)
    slot0[order] = row_base[row[order]] + cum - first_of_row[row[order]]
    chunks_per_row = row_pad // chunk_len

    def _geom_bucket(n: int, floor: int = 64) -> int:
        """Snap ``n`` to a small set of geometric buckets (powers of 2 and 1.5x midpoints).

        Every bucket is a multiple of 16 and at most 1.5x ``n`` (avg ~1.20x), collapsing
        Triton ``S: tl.constexpr`` / ``capacity: tl.constexpr`` recompilations in
        ``frag_mlp`` / ``frag_pool`` / ``item_presence`` from 1000+ (~1.8s/batch) down to ~8 ever!
        """
        v_i = max(int(floor), int(n))
        p = 1 << (v_i - 1).bit_length()
        half = (p >> 1) + (p >> 2)  # 0.75 * p (always a multiple of 16 for floor >= 64)
        return half if v_i <= half else p

    tot_atoms = _geom_bucket(max(1, int(na.sum())), floor=256)
    tot_bonds = _geom_bucket(max(1, int(nb.sum())), floor=256)
    tot_formulas = _geom_bucket(max(1, int(nu.sum())), floor=256)
    tot_frags = _geom_bucket(max(1, int(nf.sum())), floor=256)
    tot_codes = _geom_bucket(max(1, int((na * na).sum())), floor=1024)
    tot_upeaks = _geom_bucket(max(1, int(npk.sum())), floor=256)
    tot_item_rows = _geom_bucket(max(1, int(nu[im].sum())) + 1, floor=1024)
    tot_pairs = _geom_bucket(max(1, int(nf[im].sum())) + 1, floor=1024)
    tot_peaks = _geom_bucket(max(1, int(npk[isp].sum())) + 1, floor=512)
    n_spectra_pad = _geom_bucket(n_inst + 1, floor=64)
    edges_cap = _geom_bucket(max(64, int(tot_peaks) * max(4, int(edge_mult))), floor=4096)

    shape = RaggedShape(
        rows=_geom_bucket(nr, floor=32),
        row_len=row_len,
        chunks=_geom_bucket(max(1, n_chunks), floor=64),
        chunk_len=chunk_len,
        mols=_geom_bucket(nm, floor=64),
        atoms=tot_atoms,
        bonds=tot_bonds,
        formulas=tot_formulas,
        frags=tot_frags,
        codes=tot_codes,
        uspectra=_geom_bucket(ns, floor=64),
        upeaks=tot_upeaks,
        spectra=n_spectra_pad,  # trailing dummy sink spectra
        item_rows=tot_item_rows,
        pairs=tot_pairs,
        peaks=tot_peaks,
        edges=edges_cap,
    )

    lay, nbytes = shape.layout()
    fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in lay.items()]
    if pin_memory and device.type == "cuda":
        buf_t = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        buf = buf_t.numpy()
    else:
        buf = np.empty(nbytes, dtype=np.uint8)
        buf_t = torch.from_numpy(buf)

    v = {k: buf[o:e].view(d).reshape(s) for k, d, s, o, e in fields}
    for k in ("n", "m_tok0", "m_atoms", "m_bonds", "m_formulas", "m_frags", "m_slot0", "chunk_row", "s_peaks", "i_mol", "i_spec"):
        v[k][...] = 0
    v["chunk_row"][:n_chunks] = np.repeat(np.arange(nr), chunks_per_row)
    v["n"][:] = (nm, n_inst)
    for k, x in (
        ("tok0", row * row_len + off),
        ("atoms", na),
        ("bonds", nb),
        ("formulas", nu),
        ("frags", nf),
        ("slot0", slot0),
    ):
        v[f"m_{k}"][:nm] = x
    if nm <= 1024:
        _fast_gather_into_with_sizes(
            ms, mols, gather_views(v), na, nb, nu, nf, statuses=st_m, sort_formulas=True
        )
    else:
        gather_into(ms, mols, gather_views(v), sort_formulas=True)

    v["s_peaks"][:ns] = npk
    v["s_ce"][:ns] = spectra.ce[unique_sids]
    v["s_adduct"][:ns] = spectra.adduct_id[unique_sids]
    v["s_lib"][:ns] = spectra.lib_id[unique_sids]
    v["s_domain"][:ns] = spectra.domain_id[unique_sids]
    v["s_charge"][:ns] = spectra.charge[unique_sids]
    v["s_pmz"][:ns] = spectra.precursor_mz[unique_sids]
    v["s_carrier_mass"][:ns] = spectra.carrier_mass[unique_sids]
    v["s_carrier_h"][:ns] = spectra.carrier_h[unique_sids]

    _copy_rows(v["p_mz"].reshape(-1), sp_mz, sp_off, unique_sids, 1)
    _copy_rows(v["p_w"].reshape(-1), sp_w, sp_off, unique_sids, 1)
    v["i_mol"][:n_inst] = im
    v["i_spec"][:n_inst] = isp

    buf_dev = buf_t.to(device, non_blocking=(device.type == "cuda"))
    raw = shape.views(buf_dev)
    batch, matching = gpumatch.expand(raw, shape)
    if "peak_feat" not in batch:
        s_peaks = raw["s_peaks"].long()
        up_spec, _, up_valid, _ = gpumatch.segments(s_peaks, int(shape.upeaks))
        up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
        up_feat = gpu_peak_features(
            raw["p_mz"].double(),
            raw["p_w"].float(),
            up_spec_pad,
            raw["s_pmz"].double(),
            s_peaks,
        )
        up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
        batch["peak_feat"] = up_feat[matching["peak_u"].long()]

    inst_peak_counts = npk[isp].astype(np.int64)
    inst_peak_starts = np.cumsum(inst_peak_counts) - inst_peak_counts
    meta = {
        "shape": shape,
        "n_inst": n_inst,
        "unique_sids": unique_sids,
        "inst_to_uspec": isp,
        "inst_peak_counts": inst_peak_counts,
        "inst_peak_starts": inst_peak_starts,
        "edges_cap": edges_cap,
    }
    return batch, matching, meta


# ---------------------------------------------------------------------------
# Differentiable Forward-v10 Scoring + 6-ch Attribution + h_post(c, p)
# ---------------------------------------------------------------------------


def _match_absent_queries(
    ion_mz: torch.Tensor | IonIndex,
    item_valid: torch.Tensor,    # (R, n_items) bool
    row_spec: torch.Tensor,      # (R,) int64
    absent_inst: torch.Tensor,   # (A,) int64 instance indices
    absent_mz: torch.Tensor,     # (A,) float64 target m/z
    *,
    tol_da: float = 0.015,
    ppm_tol: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match valid predicted items ``(r, j)`` to per-instance absent-bin queries ``(absent_inst, absent_mz)``.

    Strictly detached coordinate matching (zero gradient through m/z coordinates; bitwise identical
    for grad and no_grad). Returns ``(e_q (Ea,), e_row (Ea,), e_col (Ea,))`` on the input device.
    """
    if isinstance(ion_mz, IonIndex):
        return ion_mz.match(item_valid, row_spec, absent_inst, absent_mz, tol_da=tol_da, ppm_tol=ppm_tol)
    dev = ion_mz.device
    A = int(absent_inst.shape[0])
    if A == 0 or ion_mz.shape[0] == 0:
        empty = torch.zeros(0, device=dev, dtype=torch.long)
        return empty, empty, empty

    with torch.no_grad():
        # Dense reference for callers supplying a precomputed coordinate table.
        # Composite float64 key = spec * 1e5 + mz keeps ~1e-6 Da precision for S <= 1e5 and mz < 9.9e4 Da.
        stride = 1.0e5
        valid_rc = torch.nonzero(item_valid, as_tuple=False)
        if valid_rc.numel() == 0:
            empty = torch.zeros(0, device=dev, dtype=torch.long)
            return empty, empty, empty
        vr = valid_rc[:, 0]
        vc = valid_rc[:, 1]
        vmz = ion_mz[vr, vc].to(torch.float64)
        ok_m = torch.isfinite(vmz) & (vmz >= 0.0) & (vmz < stride - 10.0)
        if not bool(ok_m.all()):
            vr = vr[ok_m]
            vc = vc[ok_m]
            vmz = vmz[ok_m]
            if vr.numel() == 0:
                empty = torch.zeros(0, device=dev, dtype=torch.long)
                return empty, empty, empty
        vspec = row_spec[vr].to(torch.float64)
        vkeys = vspec * stride + vmz
        order = torch.argsort(vkeys, stable=True)
        keys_s = vkeys[order]
        rows_s = vr[order]
        cols_s = vc[order]

        q_spec = absent_inst.to(device=dev, dtype=torch.float64)
        q_mz = absent_mz.to(device=dev, dtype=torch.float64)
        q_tol = torch.clamp(q_mz.abs() * (float(ppm_tol) * 1.0e-6), min=float(tol_da))
        q_lo_mz = torch.clamp(q_mz - q_tol, min=0.0)
        q_hi_mz = torch.clamp(q_mz + q_tol, max=stride - 1.0)
        q_lo = q_spec * stride + q_lo_mz
        q_hi = q_spec * stride + q_hi_mz

        lo_pos = torch.searchsorted(keys_s, q_lo, side="left")
        hi_pos = torch.searchsorted(keys_s, q_hi, side="right")
        lens = hi_pos - lo_pos
        tot = int(lens.sum().item())
        if tot == 0:
            empty = torch.zeros(0, device=dev, dtype=torch.long)
            return empty, empty, empty
        nz = torch.nonzero(lens > 0, as_tuple=False).squeeze(-1)
        lens_nz = lens[nz]
        starts_nz = lo_pos[nz]
        q_rep = torch.repeat_interleave(nz, lens_nz)
        seg_base = torch.cumsum(lens_nz, dim=0) - lens_nz
        offsets = torch.arange(tot, device=dev, dtype=torch.long) - torch.repeat_interleave(seg_base, lens_nz)
        pos = torch.repeat_interleave(starts_nz, lens_nz) + offsets
        return q_rep, rows_s[pos], cols_s[pos]


def _build_row_pair_csr(
    pair_row: torch.Tensor,
    n_rows: int,
    *,
    presorted: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Build CSR row -> pair lookup ONCE from ``pair_row`` (handles sorted or unsorted inputs)."""
    dev = pair_row.device
    if presorted:
        # gpumatch.expand already packs complete runs of each row. No
        # identity permutation, re-sort or bincount host barrier needed.
        row_off = torch.searchsorted(pair_row, torch.arange(n_rows + 1, device=dev))
        return None, row_off, row_off.diff()
    P_pairs = int(pair_row.shape[0])
    if P_pairs == 0 or n_rows == 0:
        return (
            torch.zeros(0, device=dev, dtype=torch.long),
            torch.zeros(n_rows + 1, device=dev, dtype=torch.long),
            torch.zeros(n_rows, device=dev, dtype=torch.long),
        )
    pr = pair_row.long()
    pair_orig_idx = torch.argsort(pr, stable=True)
    pair_row_sorted = pr[pair_orig_idx]
    row_counts = torch.bincount(pair_row_sorted, minlength=n_rows)
    row_off = torch.zeros(n_rows + 1, device=dev, dtype=torch.long)
    torch.cumsum(row_counts, dim=0, out=row_off[1:])
    return pair_orig_idx, row_off, row_counts


def _fragment_slot_moments(slots: torch.Tensor) -> torch.Tensor:
    """Sufficient statistics for an RMSNorm + affine projection after marginalization.

    Normalize each fragment before averaging. The final coordinate tracks the
    posterior mass, including zero for unmatched peaks and any unsupported lanes.
    """
    return F.pad(F.rms_norm(slots, (slots.shape[-1],)), (0, 1), value=1.0)


def _project_fragment_moments(moments: torch.Tensor, projection: nn.Sequential) -> torch.Tensor:
    """Apply the trainable bridge to every candidate, independent of Forward gradient sampling."""
    norm, linear = projection
    with torch.autocast(moments.device.type, enabled=False):
        # Fold the RMS gain into the small projection matrix, avoiding a scaled
        # copy of the entire (bag, candidate, peak, d_pair) tensor.
        weight = torch.cat((linear.weight * norm.weight, linear.bias[:, None]), dim=-1)
        return F.linear(moments, weight)


def _compute_channel_conditioned_row_col_states(
    ei_indices: torch.Tensor,            # (E,) int64 flat (row * n_items + col)
    pair_chan_logit: torch.Tensor,       # (P_pairs, n_items) float32
    pair_orig_idx: torch.Tensor | None,  # None when the CSR already has original order
    row_off: torch.Tensor,               # (R + 1,) int64 CSR offsets
    row_counts: torch.Tensor,            # (R,) int64 pairs per row
    pair_frag: torch.Tensor,             # (P_pairs,) int64 pair -> frag slot
    h_slot_proj: torch.Tensor | None,    # (SL, d_fp) float32 or None
    fc_norm: torch.Tensor,               # (P_pairs,) float32 normalized cleavage cuts
    *,
    n_items: int,
    d_fp: int,
    cleavage: CleavageQueries | None = None,
    stable: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Vectorized channel- & energy-conditioned posterior fragment states ``(u_h_proj, u_cuts, inv_idx)``.

    Evaluates only matched/queried ``(row, col)`` pairs in ``ei_indices`` (never all ``R * 64``),
    preserving exact conditional fragment responsibilities ``P(f | r, c, ce)`` with full autograd through
    both ``pair_chan_logit`` and ``h_slot_proj``.
    """
    dev = pair_chan_logit.device
    if ei_indices.numel() == 0:
        empty_cuts = torch.zeros(0, device=dev, dtype=torch.float32)
        empty_h = torch.zeros((0, d_fp), device=dev, dtype=torch.float32) if h_slot_proj is not None else None
        return empty_h, empty_cuts, torch.zeros(0, device=dev, dtype=torch.long)

    if cleavage is None:
        unique_ei, inv_idx = torch.unique(ei_indices.long(), sorted=True, return_inverse=True)
    else:
        # A single ion can match multiple queries with different edge weights.
        # Keep each such occurrence to scatter straight from fragments to peaks.
        unique_ei = ei_indices.long()
        inv_idx = torch.arange(ei_indices.numel(), device=dev)
    n_u = int(unique_ei.shape[0])
    if n_u == 0:
        empty_cuts = torch.zeros(0, device=dev, dtype=torch.float32)
        empty_h = torch.zeros((0, d_fp), device=dev, dtype=torch.float32) if h_slot_proj is not None else None
        return empty_h, empty_cuts, inv_idx

    u_row = torch.div(unique_ei, int(n_items), rounding_mode="floor")
    u_col = torch.remainder(unique_ei, int(n_items))
    u_cnt = row_counts[u_row]
    total_exp = int(u_cnt.sum().item())
    if total_exp == 0:
        z_cuts = torch.zeros(n_u, device=dev, dtype=torch.float32)
        z_h = torch.zeros((n_u, d_fp), device=dev, dtype=torch.float32) if h_slot_proj is not None else None
        return z_h, z_cuts, inv_idx

    u_idx = torch.repeat_interleave(torch.arange(n_u, device=dev, dtype=torch.long), u_cnt, output_size=total_exp)
    u_exp_off = torch.cumsum(u_cnt, dim=0) - u_cnt
    csr_pos = (row_off[u_row] - u_exp_off)[u_idx] + torch.arange(total_exp, device=dev, dtype=torch.long)
    p_idx = csr_pos if pair_orig_idx is None else pair_orig_idx[csr_pos]
    c_idx = u_col[u_idx]

    logits_exp = pair_chan_logit[p_idx, c_idx]
    w_exp, _, _ = _safe_scatter_softmax(logits_exp, u_idx, n_u, stable=stable)

    u_cuts = _sum_rows(w_exp * fc_norm[p_idx], u_idx, n_u, stable, presorted=True).clamp(0.0, 1.0)
    if cleavage is None and h_slot_proj is None:
        return None, u_cuts, inv_idx
    fragment = pair_frag[p_idx]
    if cleavage is not None:
        cleavage.accumulate(u_idx, fragment, w_exp)
    if h_slot_proj is not None:
        # CSR segments are already contiguous. Fuse gather and weighted reduction
        # to avoid materializing d_pair channels for every expanded pair.
        u_h_proj = F.embedding_bag(
            fragment, h_slot_proj, u_exp_off, mode="sum", per_sample_weights=w_exp
        )
    else:
        u_h_proj = None
    return u_h_proj, u_cuts, inv_idx


def _evaluate_absent_from_state(
    lp: torch.Tensor,
    item_valid: torch.Tensor,
    ion_mz: torch.Tensor | IonIndex,
    row_spec: torch.Tensor,
    z_s_safe: torch.Tensor,
    chan_state: Mapping[str, Any],
    log_range_f: torch.Tensor,
    absent_inst: torch.Tensor,
    absent_mz: torch.Tensor,
    *,
    n_items: int,
    d_fp: int,
    tol_da: float = 0.015,
    ppm_tol: float = 20.0,
) -> dict[str, torch.Tensor]:
    """Differentiable absent-bin aggregation from already-computed Forward state (ZERO extra Forward pass!)."""
    dev = lp.device
    A = int(absent_inst.shape[0])
    h_slot_proj = chan_state.get("h_slot_proj")
    stable = chan_state.get("stable", False)
    cuts = chan_state.get("cut_codes")
    site_out = {} if cuts is None else {"absent_cleavage": lp.new_zeros((A, chan_state["cleavage_width"]))}
    d_out_fp = int(d_fp) if h_slot_proj is not None else 0
    if A == 0:
        return {
            **site_out,
            "absent_p_pred": torch.zeros((0,), device=dev, dtype=torch.float32),
            "absent_peak_ll": torch.zeros((0,), device=dev, dtype=torch.float32),
            "absent_attrib_6": torch.zeros((0, ATTRIB_DIM), device=dev, dtype=torch.float32),
            "absent_h_post": torch.zeros((0, d_out_fp), device=dev, dtype=torch.float32),
        }

    with torch.autocast(dev.type, enabled=False):
        ea_q, ea_row, ea_col = _match_absent_queries(
            ion_mz,
            item_valid,
            row_spec,
            absent_inst,
            absent_mz,
            tol_da=tol_da,
            ppm_tol=ppm_tol,
        )
        if ea_q.numel() == 0:
            return {
                **site_out,
                "absent_p_pred": torch.zeros((A,), device=dev, dtype=torch.float32),
                "absent_peak_ll": torch.zeros((A,), device=dev, dtype=torch.float32),
                "absent_attrib_6": torch.zeros((A, ATTRIB_DIM), device=dev, dtype=torch.float32),
                "absent_h_post": torch.zeros((A, d_out_fp), device=dev, dtype=torch.float32),
            }

        j_ar = torch.arange(n_items, device=dev, dtype=torch.int64)
        is_h2o_lane = (((j_ar < ITEMS_V8) & (((j_ar // 2) % 3) > 0)) | (j_ar == 60)).float()
        is_nl64_lane = (j_ar >= ITEMS_V8).float()

        ea_spec = absent_inst[ea_q].long()
        lp_abs_edge = lp[ea_row, ea_col] - z_s_safe[ea_spec]
        q_abs, log_p_abs, has_abs = _safe_scatter_softmax(lp_abs_edge, ea_q, A, stable=stable)
        absent_p_pred = torch.where(
            has_abs,
            torch.exp(torch.where(has_abs, log_p_abs, torch.zeros_like(log_p_abs)).clamp(min=-40.0, max=0.0)),
            torch.zeros((A,), device=dev, dtype=torch.float32),
        ).clamp(0.0, 1.0 - 1e-5)
        absent_peak_ll = torch.log1p(-absent_p_pred)

        ea_ei = ea_row * int(n_items) + ea_col
        u_h_abs, u_cuts_abs, inv_abs = _compute_channel_conditioned_row_col_states(
            ea_ei,
            chan_state["pair_chan_logit"],
            chan_state["pair_orig_idx"],
            chan_state["row_off"],
            chan_state["row_counts"],
            chan_state["pair_frag"],
            h_slot_proj,
            chan_state["fc_norm"],
            n_items=n_items,
            d_fp=d_fp,
            stable=stable,
            cleavage=CleavageQueries(cuts, ea_q, q_abs, site_out["absent_cleavage"], stable) if cuts is not None else None,
        )

        a_ll_norm = torch.where(
            has_abs,
            (absent_peak_ll / log_range_f[absent_inst.long()].clamp(min=1.0)).clamp(-10.0, 20.0),
            torch.zeros((A,), device=dev, dtype=torch.float32),
        )
        a_int_resid = torch.where(
            has_abs,
            (-torch.where(has_abs, log_p_abs, torch.zeros_like(log_p_abs))).clamp(-10.0, 10.0),
            torch.zeros((A,), device=dev, dtype=torch.float32),
        )
        a_h2o = _sum_rows(q_abs * is_h2o_lane[ea_col], ea_q, A, stable).clamp(0.0, 1.0)
        a_nl64 = _sum_rows(q_abs * is_nl64_lane[ea_col], ea_q, A, stable).clamp(0.0, 1.0)
        a_cuts = _sum_rows(q_abs * u_cuts_abs[inv_abs], ea_q, A, stable).clamp(0.0, 1.0)
        qa_safe = q_abs.clamp(min=1e-7)
        a_ent_e = torch.where(q_abs > 1e-7, -q_abs * torch.log(qa_safe), torch.zeros_like(q_abs))
        a_ent = _sum_rows(a_ent_e, ea_q, A, stable).clamp(min=0.0)
        absent_attrib_6 = torch.stack((a_ll_norm, a_int_resid, a_h2o, a_nl64, a_cuts, a_ent), dim=-1)
        absent_attrib_6 = torch.where(has_abs[:, None], absent_attrib_6, torch.zeros_like(absent_attrib_6))

        if u_h_abs is not None:
            absent_h_post = _sum_rows(q_abs.unsqueeze(-1) * u_h_abs[inv_abs], ea_q, A, stable)
            absent_h_post = torch.where(has_abs[:, None], absent_h_post, torch.zeros_like(absent_h_post))
        else:
            absent_h_post = torch.zeros((A, 0), device=dev, dtype=torch.float32)

        return {
            **site_out,
            "absent_p_pred": absent_p_pred,
            "absent_peak_ll": absent_peak_ll,
            "absent_attrib_6": absent_attrib_6,
            "absent_h_post": absent_h_post,
        }


def _active_energy_width(live: torch.Tensor, spec_valid: torch.Tensor) -> torch.Tensor:
    """Number of leading CE lanes to evaluate, ignoring padding-only quadrature nodes.

    calibrate_ce sorts active energies to the front. Missing CE may activate
    all lanes on a real scan. The dummy spectrum always needs a finite lane.
    """
    return (live & spec_valid[:, None]).any(dim=0).sum().clamp_min(1)


def score_bag_candidates_differentiable(
    forward_model: ForwardPhysicsV5,
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    *,
    edges: int,
    hits: int = 4,
    presorted: bool = True,
    frag_post_proj: Callable[[torch.Tensor], torch.Tensor] | None = None,
    frag_post_dim: int = 0,
    identical_numerics: bool = True,
    absent_inst: torch.Tensor | None = None,
    absent_mz: torch.Tensor | None = None,
    absent_tol_da: float = 0.015,
    absent_ppm_tol: float = 20.0,
    return_pred_ions: bool = False,
    return_absent_state: bool = False,
    discovery_only: bool = False,
    likelihood_only: bool = False,
    compact_ions: bool = False,
    grad_budget: GradBudget | None = None,
    cleavage_width: int = 0,
    stable: bool = False,
) -> dict[str, torch.Tensor]:
    """Run ONE differentiable ``ForwardPhysicsV5`` pass returning all bilateral & ``h_post`` tensors.

    When ``identical_numerics=True`` (default), BOTH ``torch.enable_grad()`` and ``torch.no_grad()``
    execute the **EXACT SAME forward code path** (zero inference-only Triton/BF16 shortcuts),
    guaranteeing **bitwise-identical (`max_abs_diff == 0.0`)** outputs between ``K_grad`` and ``K_nograd``.

    With likelihood_only, only ll_fwd is returned. This is sufficient for
    seed selection and the auxiliary truth NLL. With compact_ions, the m/z
    table becomes an IonIndex over packed, mass-sorted formula rows.
    Positive cleavage_width enables cut posteriors. Each of four positional
    axes must fit every candidate's atom and bond counts in this slate.

    Returns dict containing:
      - Per-instance ``(S,)``: ``ll_fwd``, ``ll_obs``, ``unmatched_mass``, ``smooth_log_m``, ``ce_aux_loss``
      - Per-observed-peak ``(Q,)``: ``obs_peak_ll``, ``obs_peak_explained``, ``obs_peak_llr``,
        ``obs_peak_matched``, ``obs_p_pred``, ``obs_w_safe``, ``obs_attrib_6 (Q, 6)``,
        ``obs_h_post (Q, frag_post_dim)``
      - Per-absent-query ``(A,)`` (when ``absent_inst`` & ``absent_mz`` supplied):
        ``absent_p_pred``, ``absent_peak_ll``, ``absent_attrib_6 (A, 6)``,
        ``absent_h_post (A, frag_post_dim)``
      - Optional ``(R, n_items)`` (when ``return_pred_ions=True``):
        ``row_ion_mz``, ``row_log_p_det``, ``row_item_valid``, ``row_spec``
    """
    if cleavage_width < 0 or cleavage_width % 4:
        raise ValueError("cleavage_width must be a nonnegative multiple of four")
    if likelihood_only and (
        discovery_only or return_absent_state or return_pred_ions or cleavage_width
        or absent_inst is not None or absent_mz is not None or frag_post_proj is not None
    ):
        raise ValueError("likelihood_only cannot return peak or fragment features")
    full = batch | matching
    need_channels = not (discovery_only or likelihood_only)
    indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
    dev = indexed["row_spec"].device
    dev_type = dev.type
    n_items = forward_model.n_items
    S = int(batch["spec_valid"].shape[0])
    R = int(indexed["row_spec"].shape[0])
    Q = int(batch["peak_spec"].shape[0])
    denoise_on = forward_model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

    # 1. Peak denoising, grass-safe weights, CE calibration, stepped weights, latent CE (FP32).
    with torch.autocast(dev_type, enabled=False):
        peak_keep = spec_denoise_keep_mask(
            full["peak_mz"],
            batch["peak_w"],
            batch["peak_spec"],
            full["spec_pmz"],
            full["spec_charge"],
            batch["spec_valid"],
            forward_model.cfg.denoise_mode,
            presorted=presorted,
        )
        w_safe, f_obs = grass_safe_weights(
            batch["peak_w"],
            batch["peak_spec"],
            batch["spec_valid"],
            forward_model.cfg.grass_tau,
            presorted=presorted,
            peak_keep=peak_keep if denoise_on else None,
        )
        if forward_model.cfg.use_count_noise:
            spec_bpi = batch.get("spec_bpi", matching.get("spec_bpi", batch.get("bpi", None)))
            is_count, peak_cnt = detect_count_spectra(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                spec_bpi,
                presorted=presorted,
                peak_keep=peak_keep if denoise_on else None,
            )
            w_safe = apply_count_noise_weights(
                w_safe,
                peak_cnt,
                is_count,
                batch["peak_spec"],
                batch["spec_valid"],
                presorted=presorted,
            )
        else:
            spec_bpi = None
            is_count = None

        ce_eff, live, log_pi, has_ce = forward_model.obs.calibrate_ce(
            indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
        )
        log_pi = forward_model.apply_stepped_weights(
            ce_eff, live, log_pi, has_ce, indexed["precursor_mz"], indexed["adduct_id"]
        )
        ce_eff, log_pi, ce_aux_per_spec = forward_model.apply_latent_ce(
            ce_eff,
            log_pi,
            has_ce,
            indexed["domain_id"],
            full["peak_mz"],
            w_safe,
            peak_keep,
            batch["peak_spec"],
            full["spec_pmz"],
            full["spec_charge"],
            batch["spec_valid"],
            ce_true=None,
            presorted=presorted,
        )

    # 2. Molecule GNN + Fragment Pooling + Local FG + Cascade DAG (ONCE per unique molecule!).
    # Under identical_numerics=True, pin SDPA backend to MATH during mol GNN + cascade so PyTorch
    # cannot silently dispatch FlashAttention in no_grad (mask.requires_grad=False) vs MATH in
    # enable_grad (mask.requires_grad=True on learned spd_bias/bond_bias attention_bias)!
    with (sdpa_kernel(SDPBackend.MATH) if identical_numerics else nullcontext()):
        frag, glob, local_fg = forward_model.fragment_states_with_fg(indexed)
    fg_slot_bias = forward_model.local_fg_item_bias(local_fg)
    with torch.autocast(dev_type, enabled=False):
        cond_base = forward_model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
        gamma_base, beta_base = forward_model.film(cond_base).chunk(2, dim=-1)
        gamma_e, beta_e = forward_model.energy_cond(ce_eff, has_ce)  # (S, K_E, dp)

    row_spec = indexed["row_spec"]
    pair_row = indexed["pair_row"]
    pair_frag = indexed["pair_frag"]
    pair_spec = row_spec[pair_row]

    projected = forward_model.frag_proj(frag)
    if forward_model.cfg.frag_layers:
        with (sdpa_kernel(SDPBackend.MATH) if identical_numerics else nullcontext()):
            projected = _identical_fragment_context(
                forward_model, projected, indexed, glob, identical_numerics=identical_numerics, grad_budget=grad_budget,
            )

    # Differentiable projected fragment state per unique fragment slot: (SL, frag_post_dim)
    d_fp = int(frag_post_dim)
    if need_channels and d_fp > 0 and frag_post_proj is not None:
        with torch.autocast(dev_type, enabled=False):
            h_slot_proj = frag_post_proj(projected.float())  # (SL, d_fp)
    else:
        h_slot_proj = None

    act = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else projected.dtype
    pair_x = gather(projected.to(act), pair_frag)

    if forward_model.cfg.energy_before_hidden:
        with torch.autocast(dev_type, enabled=False):
            base_scale = 1.0 + torch.tanh(gamma_base)
            scale_e = 1.0 + torch.tanh(gamma_e)
            eff_scale = base_scale[:, None, :] * scale_e
            eff_beta = beta_base[:, None, :] * scale_e + beta_e
        h_in = pair_x
        scale_pre = True
    else:
        base_gb = gather(torch.cat((gamma_base, beta_base), dim=-1).to(act), pair_spec, presorted=presorted)
        gb_g, gb_b = base_gb.chunk(2, dim=-1)
        h_pair = pair_x * (1.0 + torch.tanh(gb_g.float())).to(act) + gb_b
        h_in = forward_model._apply_item_hidden_pre(h_pair, act)
        eff_scale = gamma_e
        eff_beta = beta_e
        scale_pre = False

    fg_pair_bias = gather(fg_slot_bias, pair_frag) if fg_slot_bias is not None else None
    energy_width = _active_energy_width(live, full["spec_valid"])
    use_ckpt = forward_model.cfg.checkpoint_energies and forward_model.training and torch.is_grad_enabled()

    # 3. Exact physical peak-to-ion matching (detached coordinates) with dynamic capacity retry (NEVER truncate!).
    with torch.autocast(dev_type, enabled=False):
        m_c = full.get("row_c") if n_items > ITEMS_V8 else None
        m_n = full.get("row_n") if n_items > ITEMS_V8 else None
        edges_cur = max(1, int(edges))
        max_edge_retries = 4
        k_edges = 0
        for _attempt in range(max_edge_retries + 1):
            if dev_type == "cuda":
                iv_m, ep, ei, dm, emz, info = _compact_op(
                    full["row_mass"],
                    full["row_h"],
                    full["row_o"],
                    full["row_spec"],
                    full["spec_charge"],
                    full["spec_carrier_mass"],
                    full["spec_carrier_h"],
                    full["spec_pmz"],
                    full["spec_valid"],
                    full["peak_spec"],
                    full["peak_mz"],
                    edges_cur,
                    hits,
                    None,
                    None,
                    n_items,
                    m_c,
                    m_n,
                )
                n_edges_t = info[0]
            else:
                fields, info = gpumatch.match(full, edges_cur, hits, n_items=n_items)
                iv_m = fields["item_valid"]
                ep = fields["e_peak"]
                ei = fields["e_item"]
                dm = fields["e_dmz"].float()
                emz = fields["e_mz"].float()
                n_edges_t = info["edges"]
            # Reuse the edge capacity check's host transfer. Preserve the full
            # CE shape for calibration, latent energy estimation and noise.
            k_edges, K = torch.stack((n_edges_t, energy_width)).tolist()
            if k_edges < edges_cur:
                break
            if _attempt >= max_edge_retries:
                raise RuntimeError(
                    f"FAIL-CLOSED: match edge buffer overflowed after {max_edge_retries} retries "
                    f"(k_edges={k_edges} >= edges_cur={edges_cur}, initial edges={edges}). "
                    "Refusing silent edge truncation!"
                )
            edges_cur = max(edges_cur * 2, k_edges + 64)
        if k_edges >= edges_cur or k_edges > int(ep.shape[0]):
            raise RuntimeError(
                f"FAIL-CLOSED: match edge buffer invariant violated (k_edges={k_edges}, edges_cur={edges_cur}, buf={ep.shape[0]})."
            )

        j_ar = torch.arange(n_items, device=dev, dtype=torch.int64)
        item_valid_m = ((iv_m[:, None] >> j_ar[None, :]) & 1) != 0  # (R, n_items)
        if need_channels:
            trans_r = forward_model.obs.transmission(
                full["row_mass"], full["spec_pmz"], row_spec, full["domain_id"], presorted=presorted
            )  # (R,)
            pair_iv = item_valid_m[pair_row]  # (P_pairs, n_items)

    # 4. Energy-conditioned pair logits -> row_logits_k (K, R, n_items) + channel- & energy-conditioned
    #    pair_chan_logit (P_pairs, n_items) using Forward's exact per-energy partition z_s_k!
    #    Bitwise-identical for grad & no_grad (ZERO Triton inference-only shortcut!).
    P_pairs = int(pair_row.shape[0])
    keep_energies = 0
    if use_ckpt and grad_budget is not None:
        keep_energies = grad_budget.energies(
            K, pairs=P_pairs, width=h_in.shape[-1], items=n_items, mixed=act in (torch.bfloat16, torch.float16),
        )
    per_k_rows: list[torch.Tensor] = []
    pcl_acc: torch.Tensor | None = None
    pcl_valid: torch.Tensor | None = None
    for k in range(K):
        gk, bk = eff_scale[:, k], eff_beta[:, k]

        def _eval_k(h_, g_, b_, ps_, fg_):
            ck = _identical_energy_capped_single_k(
                forward_model,
                h_,
                g_,
                b_,
                ps_,
                scale_precomputed=scale_pre,
                presorted=presorted,
            )
            if fg_ is not None:
                ck = ck + fg_.to(ck.dtype)
            with torch.autocast(dev_type, enabled=False):
                ck32 = ck.float()
                rk = segment_lse_2d(ck32, pair_row, R, presorted=presorted, all_finite=True)
            return rk, ck32

        if use_ckpt and k >= keep_energies:
            if fg_pair_bias is not None:
                rk, ck32 = rematerialize(
                    _eval_k,
                    h_in,
                    gk,
                    bk,
                    pair_spec,
                    fg_pair_bias,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                rk, ck32 = rematerialize(
                    lambda h_, g_, b_, ps_: _eval_k(h_, g_, b_, ps_, None),
                    h_in,
                    gk,
                    bk,
                    pair_spec,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
        else:
            rk, ck32 = _eval_k(h_in, gk, bk, pair_spec, fg_pair_bias)
        per_k_rows.append(rk)
        if not need_channels:
            # Selection and auxiliary NLL consume row intensities only.
            del ck32
            continue

        # Online NaN-safe logaddexp across live energies k with Forward's exact per-energy partition z_s_k!
        with torch.autocast(dev_type, enabled=False):
            row_lse_base_k = safe_row_lse(rk, item_valid_m)
            row_lse_k_i = torch.where(torch.isfinite(row_lse_base_k), row_lse_base_k + trans_r, -torch.inf)
            spec_z_k = segment_lse_1d(row_lse_k_i, row_spec, S, presorted=presorted)
            z_safe_k = torch.where(torch.isfinite(spec_z_k), spec_z_k, torch.zeros_like(spec_z_k))

            pair_live_k = live[pair_spec, k]  # (P_pairs,) bool
            pair_lpi_k_safe = torch.where(pair_live_k, log_pi[pair_spec, k], torch.zeros(P_pairs, device=dev, dtype=torch.float32))
            contrib_k = ck32 + (pair_lpi_k_safe - z_safe_k[pair_spec])[:, None]
            valid_k = pair_live_k[:, None] & pair_iv

            if pcl_acc is None:
                pcl_acc = torch.where(valid_k, contrib_k, torch.zeros_like(contrib_k))
                pcl_valid = valid_k
            else:
                assert pcl_valid is not None
                both = pcl_valid & valid_k
                only_a = pcl_valid & (~valid_k)
                only_b = (~pcl_valid) & valid_k
                m_ab = torch.maximum(pcl_acc, contrib_k).detach()
                lse_ab = m_ab + torch.log(
                    torch.exp((pcl_acc - m_ab).clamp(max=0.0)) + torch.exp((contrib_k - m_ab).clamp(max=0.0))
                )
                pcl_acc = torch.where(
                    both,
                    lse_ab,
                    torch.where(only_a, pcl_acc, torch.where(only_b, contrib_k, torch.zeros_like(pcl_acc))),
                )
                pcl_valid = pcl_valid | valid_k
                del both, only_a, only_b, m_ab, lse_ab
            del ck32, contrib_k, valid_k

    row_logits_k = per_k_rows[0].unsqueeze(0) if K == 1 else torch.stack(per_k_rows)
    del per_k_rows, rk

    if not discovery_only:
        t = forward_model.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )

    @torch.no_grad()
    def _ions() -> torch.Tensor | IonIndex:
        if compact_ions and presorted and "row_order" not in full:
            return IonIndex(full["row_mass"], full["spec_charge"], full["spec_carrier_mass"], n_items)
        return gpumatch.item_table(
            full["row_mass"], full["row_h"], full["row_o"],
            full["spec_charge"][row_spec], full["spec_carrier_mass"][row_spec],
            full["spec_carrier_h"][row_spec], full["spec_pmz"][row_spec],
            n_items=n_items, c=m_c, n=m_n,
        )[0]

    # 5. Differentiable observation, likelihood, channel-conditioned h_post(c, p), and 6-ch attribution.
    with torch.autocast(dev_type, enabled=False):
        log_p_det, item_valid = _identical_combine_energies_and_observe(
            forward_model,
            row_logits_k,
            iv_m,
            full["row_mass"],
            full["spec_pmz"],
            full["row_spec"],
            full["domain_id"],
            live[:, :K],
            log_pi[:, :K],
            f_obs,
            presorted=presorted,
            is_count=is_count,
            spec_bpi=spec_bpi,
            item_valid=item_valid_m,
            # Preserve independent gradient accumulation order when training.
            trans=trans_r if need_channels and not torch.is_grad_enabled() else None,
        )

        # Normalize per-spectrum valid item distribution cleanly in FP32.
        lp = torch.where(item_valid, log_p_det.float(), torch.full_like(log_p_det, -torch.inf, dtype=torch.float32))
        z_s = segment_lse_1d(safe_row_lse(lp, item_valid), row_spec, S, presorted=presorted)
        z_s_safe = torch.where(torch.isfinite(z_s), z_s, torch.zeros_like(z_s))

        if discovery_only:
            return dict(
                row_ion_mz=_ions(), row_log_p_det=lp, row_item_valid=item_valid,
                row_spec=row_spec, z_s_safe=z_s_safe,
            )

        obs_sites = None
        if need_channels:
            # Channel- & energy-conditioned pair log-weights (including row transmission so logsumexp over
            # pairs in row r at channel c recovers Forward's unnormalized pre-floor log_p_raw[r, c]!).
            if pcl_acc is not None and pcl_valid is not None:
                pair_chan_logit = torch.where(
                    pcl_valid,
                    pcl_acc + trans_r[pair_row][:, None],
                    torch.full_like(pcl_acc, -torch.inf),
                )
            else:
                pair_chan_logit = torch.full((P_pairs, n_items), -torch.inf, device=dev, dtype=torch.float32)

            pair_orig_idx, row_off, row_counts = _build_row_pair_csr(pair_row, R, presorted=presorted)
            fc_norm = (indexed["frag_cuts"][pair_frag].float() / 3.0).clamp(0.0, 1.0)
            chan_state: dict[str, Any] = {
                "pair_chan_logit": pair_chan_logit,
                "pair_orig_idx": pair_orig_idx,
                "row_off": row_off,
                "row_counts": row_counts,
                "pair_frag": pair_frag,
                "h_slot_proj": h_slot_proj,
                "fc_norm": fc_norm,
                "stable": stable,
            }
            if cleavage_width:
                chan_state["cleavage_width"] = cleavage_width
                chan_state["cut_codes"] = oriented_cut_codes(indexed)
                obs_sites = torch.zeros((Q, cleavage_width), device=dev, dtype=torch.float32)

            # Per-lane physical indicators
            is_h2o_lane = (((j_ar < ITEMS_V8) & (((j_ar // 2) % 3) > 0)) | (j_ar == 60)).float()
            is_nl64_lane = (j_ar >= ITEMS_V8).float()

        ps_long = full["peak_spec"].long()
        log_range_f = full["log_range"].float()
        t_f = t.float()
        peak_noise = F.logsigmoid(t_f) - log_range_f[ps_long]

        if k_edges > 0 and Q > 0 and R > 0:
            ep_r = ep[:k_edges].long()
            ei_r = ei[:k_edges].long()
            dm_r = dm[:k_edges].float()
            emz_r = emz[:k_edges].float()
            e_spec = ps_long[ep_r]
            e_col = torch.remainder(ei_r, n_items)

            lp_flat = lp.reshape(-1)
            log_p_edge = lp_flat[ei_r] - z_s_safe[e_spec]
            log_gauss = measurement_log_density(
                emz_r,
                dm_r,
                full["domain_id"].long()[e_spec],
                full["mode"].long()[e_spec],
                forward_model.obs.offset_ppm.float(),
                forward_model.obs.log_sigma_ppm.float(),
                forward_model.obs.log_sigma_abs.float(),
            )
            log_a = log_p_edge + log_gauss
            if likelihood_only:
                log_u, matched = _safe_scatter_lse(log_a, ep_r, Q, stable=stable)
            else:
                q_edge, log_u, matched = _safe_scatter_softmax(log_a, ep_r, Q, stable=stable)

                u_h_obs, u_cuts_obs, inv_obs = _compute_channel_conditioned_row_col_states(
                    ei_r,
                    pair_chan_logit,
                    pair_orig_idx,
                    row_off,
                    row_counts,
                    pair_frag,
                    h_slot_proj,
                    fc_norm,
                    n_items=n_items,
                    d_fp=d_fp,
                    stable=stable,
                    cleavage=CleavageQueries(chan_state["cut_codes"], ep_r, q_edge, obs_sites, stable)
                    if obs_sites is not None else None,
                )

            peak_signal_raw = log_u + F.logsigmoid(-t_f)
            safe_sig = torch.where(matched, peak_signal_raw, peak_noise - 100.0)
            obs_peak_ll = torch.where(matched, torch.logaddexp(safe_sig, peak_noise), peak_noise)
            if need_channels:
                obs_peak_llr = torch.where(matched, (safe_sig - peak_noise).clamp(-15.0, 25.0), torch.full_like(peak_noise, -15.0))
                obs_peak_explained = torch.where(matched, torch.sigmoid(safe_sig - peak_noise), torch.zeros_like(peak_noise))
                obs_peak_matched = matched.float()

                log_p_pred_obs, has_pp = _safe_scatter_lse(log_p_edge, ep_r, Q, stable=stable)
                has_pp_ok = matched & has_pp
                obs_p_pred = torch.where(
                    has_pp_ok,
                    torch.exp(torch.where(has_pp_ok, log_p_pred_obs, torch.zeros_like(log_p_pred_obs)).clamp(min=-40.0, max=0.0)),
                    torch.zeros_like(peak_noise),
                ).clamp(0.0, 1.0 - 1e-5)

                # 6-ch differentiable posterior attribution matching serve_scorer.POST_ATTR_CHANNELS
                p_ll_norm = torch.where(
                    matched,
                    ((obs_peak_ll - peak_noise) / log_range_f[ps_long].clamp(min=1.0)).clamp(-10.0, 20.0),
                    torch.zeros_like(peak_noise),
                )
                p_int_resid = torch.where(
                    has_pp_ok,
                    (torch.log(w_safe.float().clamp(min=1e-6)) - torch.where(has_pp_ok, log_p_pred_obs, torch.zeros_like(log_p_pred_obs))).clamp(-10.0, 10.0),
                    torch.zeros_like(peak_noise),
                )
                p_post_h2o = _sum_rows(q_edge * is_h2o_lane[e_col], ep_r, Q, stable).clamp(0.0, 1.0)
                p_post_nl64 = _sum_rows(q_edge * is_nl64_lane[e_col], ep_r, Q, stable).clamp(0.0, 1.0)
                p_post_cuts = _sum_rows(q_edge * u_cuts_obs[inv_obs], ep_r, Q, stable).clamp(0.0, 1.0)
                q_safe = q_edge.clamp(min=1e-7)
                ent_edge = torch.where(q_edge > 1e-7, -q_edge * torch.log(q_safe), torch.zeros_like(q_edge))
                p_post_ent = _sum_rows(ent_edge, ep_r, Q, stable).clamp(min=0.0)

                obs_attrib_6 = torch.stack(
                    (p_ll_norm, p_int_resid, p_post_h2o, p_post_nl64, p_post_cuts, p_post_ent), dim=-1
                )
                obs_attrib_6 = torch.where(matched[:, None], obs_attrib_6, torch.zeros_like(obs_attrib_6))

                if u_h_obs is not None:
                    obs_h_post = _sum_rows(q_edge.unsqueeze(-1) * u_h_obs[inv_obs], ep_r, Q, stable)
                    obs_h_post = torch.where(matched[:, None], obs_h_post, torch.zeros_like(obs_h_post))
                else:
                    obs_h_post = torch.zeros((Q, 0), device=dev, dtype=torch.float32)
        else:
            obs_peak_ll = peak_noise
            obs_peak_llr = torch.full_like(peak_noise, -15.0)
            obs_peak_explained = torch.zeros_like(peak_noise)
            obs_peak_matched = torch.zeros_like(peak_noise)
            obs_p_pred = torch.zeros_like(peak_noise)
            obs_attrib_6 = torch.zeros((Q, ATTRIB_DIM), device=dev, dtype=torch.float32)
            obs_h_post = torch.zeros((Q, d_fp if h_slot_proj is not None else 0), device=dev, dtype=torch.float32)

        spec_ll = _sum_rows(w_safe.float() * obs_peak_ll, ps_long, S, stable, presorted=presorted)
        spec_ll = torch.where(full["spec_valid"].bool(), spec_ll, torch.zeros_like(spec_ll))

        smooth_log_m, unmatched_mass = forward_model.censored_absence_score(
            log_p_det,
            item_valid,
            ei,
            n_edges_t,
            row_spec,
            full["spec_valid"],
            presorted=presorted,
            e_peak=ep if denoise_on else None,
            peak_keep=peak_keep if denoise_on else None,
        )
        bilateral_ll = spec_ll + forward_model.cfg.absence_weight * smooth_log_m
        if likelihood_only:
            return {"ll_fwd": bilateral_ll}

        out: dict[str, torch.Tensor] = {
            "ll_fwd": bilateral_ll,
            "ll_obs": spec_ll,
            "unmatched_mass": unmatched_mass,
            "smooth_log_m": smooth_log_m,
            "ce_aux_loss": ce_aux_per_spec,
            "obs_peak_ll": obs_peak_ll,
            "obs_peak_explained": obs_peak_explained,
            "obs_peak_llr": obs_peak_llr,
            "obs_peak_matched": obs_peak_matched,
            "obs_p_pred": obs_p_pred,
            "obs_w_safe": w_safe.float(),
            "obs_attrib_6": obs_attrib_6,
            "obs_h_post": obs_h_post,
        }
        if obs_sites is not None:
            out["obs_cleavage"] = obs_sites

        # 6. Optional ion table for absent-peak discovery and/or differentiable absent-peak evaluation.
        need_ion_mz = bool(return_pred_ions or return_absent_state or (absent_inst is not None and absent_mz is not None))
        if need_ion_mz:
            ion_mz = _ions()
            if return_pred_ions or return_absent_state:
                out["row_ion_mz"] = ion_mz
                out["row_log_p_det"] = lp if return_absent_state else lp.detach()
                out["row_item_valid"] = item_valid.detach()
                out["row_spec"] = row_spec.detach()
            if return_absent_state:
                out["z_s_safe"] = z_s_safe
                out["absent_chan_state"] = chan_state
                out["log_range_f"] = log_range_f

            if absent_inst is not None and absent_mz is not None:
                out.update(
                    _evaluate_absent_from_state(
                        lp,
                        item_valid,
                        ion_mz,
                        row_spec,
                        z_s_safe,
                        chan_state,
                        log_range_f,
                        absent_inst,
                        absent_mz,
                        n_items=n_items,
                        d_fp=d_fp,
                        tol_da=absent_tol_da,
                        ppm_tol=absent_ppm_tol,
                    )
                )

    return out


# ---------------------------------------------------------------------------
# Dynamic Label-Blind K_grad Selection & Red-Team Leak Audits
# ---------------------------------------------------------------------------


def select_k_grad_indices(
    ll_fwd_nograd: torch.Tensor,
    cand_valid: torch.Tensor,
    *,
    k_grad: int,
    k_top_frac: float = 0.5,
    truth_policy: str = "label_blind",
    target: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select up to ``k_grad`` valid candidates per bag dynamically from ``no_grad`` Forward scores.

    Strictly ``truth_policy='label_blind'`` (NEVER reads ``target``; any other policy raises ``ValueError``):
    selects ``top K_top`` valid candidates by current ``ll_fwd_nograd`` plus ``K_rand = k_grad - K_top``
    uniform random valid rivals from the rest of the bag.
    """
    del target
    if truth_policy != "label_blind":
        raise ValueError(
            f"truth_policy={truth_policy!r} is forbidden (leak risk); only 'label_blind' is allowed!"
        )
    selected, _ = _sample_k_grad_rows(
        ll_fwd_nograd, cand_valid, k_grad=k_grad, k_top_frac=k_top_frac, generator=generator, importance=False,
    )
    return selected.to(cand_valid.device)


def _sample_k_grad_rows(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    *,
    k_grad: int,
    k_top_frac: float,
    generator: torch.Generator | None,
    importance: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Host selection and optional Horvitz-Thompson weights for the same draw.

    Conditional on the full slate, top rows have inclusion probability one.
    The random tail is sampled without replacement. Every tail row must have
    positive probability when estimating the full-slate gradient.
    """
    B, C = cand_valid.shape
    sel = torch.zeros((B, C), dtype=torch.bool)
    weight = torch.zeros((B, C), dtype=torch.float32) if importance else None
    if k_grad <= 0 or C == 0:
        return sel, weight

    ll_cpu = scores.detach().float().cpu()
    cv_cpu = cand_valid.detach().bool().cpu()

    for b in range(B):
        v_idx = torch.nonzero(cv_cpu[b], as_tuple=False).squeeze(-1)
        nv = int(v_idx.numel())
        if nv == 0:
            continue
        if nv <= k_grad:
            sel[b, v_idx] = True
            if weight is not None:
                weight[b, v_idx] = 1.0
            continue

        k_top = min(nv, max(1, int(round(k_grad * float(k_top_frac))))) if k_top_frac > 0.0 else 0
        k_top = min(k_top, k_grad - int(importance))
        k_rand = k_grad - k_top

        order = v_idx[torch.argsort(ll_cpu[b, v_idx], descending=True, stable=True)]
        top, rem = order[:k_top], order[k_top:]
        sel[b, top] = True
        if k_rand:
            tail = rem[torch.randperm(nv - k_top, generator=generator)[:k_rand]]
            sel[b, tail] = True
            if weight is not None:
                weight[b, top] = 1.0
                weight[b, tail] = (nv - k_top) / k_rand
    return sel, weight


def audit_k_grad_leak(
    features: torch.Tensor | np.ndarray,
    is_in_k_grad: torch.Tensor | np.ndarray,
    *,
    group_ids: torch.Tensor | np.ndarray | None = None,
    max_auroc: float = 0.52,
    n_folds: int = 5,
    ridge_alpha: float = 1.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Cross-validated linear probe verifying ``is_in_k_grad`` cannot be detected from features (AUROC <= 0.52).

    Fails closed (``status='vacuous', passed=False``) whenever fewer than 2 positives, 2 negatives, or
    2 groups are available. Pass ``group_ids`` for paired ``(grad, no_grad)`` copies so twins stay in the
    same fold (preventing anti-correlated duplicate-twin CV artifacts).
    """
    X = features.detach().float().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features, dtype=np.float64)
    y = is_in_k_grad.detach().bool().cpu().numpy() if isinstance(is_in_k_grad, torch.Tensor) else np.asarray(is_in_k_grad, dtype=np.bool_)
    X = np.nan_to_num(X.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    y = y.reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Feature rows {X.shape[0]} != label length {y.shape[0]}")

    n = int(y.shape[0])
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos < 2 or n_neg < 2:
        return {
            "status": "vacuous",
            "passed": False,
            "cv_auroc": 0.5,
            "max_auroc_threshold": float(max_auroc),
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    rng = np.random.default_rng(int(seed))
    fold_ids = np.zeros(n, dtype=np.int64)
    if group_ids is not None:
        g_arr = group_ids.detach().cpu().numpy() if isinstance(group_ids, torch.Tensor) else np.asarray(group_ids)
        uniq_g, inv_g = np.unique(g_arr.reshape(-1), return_inverse=True)
        if int(uniq_g.size) < 2:
            return {
                "status": "vacuous",
                "passed": False,
                "cv_auroc": 0.5,
                "max_auroc_threshold": float(max_auroc),
                "n_pos": n_pos,
                "n_neg": n_neg,
            }
        k_folds = max(2, min(int(n_folds), int(uniq_g.size)))
        g_order = np.arange(uniq_g.size, dtype=np.int64)
        rng.shuffle(g_order)
        g_fold = np.zeros(uniq_g.size, dtype=np.int64)
        for i, gi in enumerate(g_order):
            g_fold[gi] = i % k_folds
        fold_ids = g_fold[inv_g]
    else:
        k_folds = max(2, min(int(n_folds), n_pos, n_neg))
        pos_idx = np.flatnonzero(y)
        neg_idx = np.flatnonzero(~y)
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        for i, idx in enumerate(pos_idx):
            fold_ids[idx] = i % k_folds
        for i, idx in enumerate(neg_idx):
            fold_ids[idx] = i % k_folds

    oof_scores = np.zeros(n, dtype=np.float64)
    D = int(X.shape[1])
    eye_d = np.eye(D, dtype=np.float64)
    for f in range(k_folds):
        val_m = fold_ids == f
        tr_m = ~val_m
        X_tr = X[tr_m]
        y_tr = y[tr_m].astype(np.float64) * 2.0 - 1.0
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        active = sd[0] > 1e-12
        if not np.any(active):
            oof_scores[val_m] = 0.0
            continue
        Z_tr = np.zeros_like(X_tr)
        Z_tr[:, active] = (X_tr[:, active] - mu[:, active]) / sd[:, active]
        X_va = X[val_m]
        Z_va = np.zeros_like(X_va)
        Z_va[:, active] = (X_va[:, active] - mu[:, active]) / sd[:, active]
        gram = Z_tr.T @ Z_tr + float(ridge_alpha) * eye_d
        rhs = Z_tr.T @ y_tr
        w = np.linalg.solve(gram, rhs)
        oof_scores[val_m] = Z_va @ w

    auc = _binary_auroc_exact(y, oof_scores)
    passed = bool(auc <= float(max_auroc))
    return {
        "status": "ok" if passed else "failed",
        "passed": passed,
        "cv_auroc": round(float(auc), 4),
        "max_auroc_threshold": float(max_auroc),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


# ---------------------------------------------------------------------------
# L2-SP Pretrain Anchor (Separate GNN vs Head Multipliers)
# ---------------------------------------------------------------------------


def is_forward_gnn_param(name: str) -> bool:
    """Return True for Forward-v10 bottom GNN / embedding / low-DOF observation parameters."""
    return name.startswith(("mol.", "obs."))


def is_forward_gnn_embed_param(name: str) -> bool:
    """Return True for Forward-v10 atom/bond GNN embedding parameters (for ``--freeze-gnn-embed``)."""
    return name.startswith(
        (
            "mol.atom_emb.",
            "mol.bond_bias.",
            "mol.spd_bias.",
            "mol.virtual_bias",
            "mol.global_tok",
        )
    )


class ForwardL2SPAnchor:
    """Frozen pretrain anchor for ``ForwardPhysicsV5`` with separate GNN vs head L2-SP multipliers."""

    def __init__(
        self,
        forward_model: ForwardPhysicsV5,
        *,
        gnn_mult: float = 5.0,
        device: torch.device | str | None = None,
    ) -> None:
        self.gnn_mult = float(gnn_mult)
        self.names: list[str] = []
        self.params: list[nn.Parameter] = []
        self.refs: list[torch.Tensor] = []
        self.mults: list[float] = []
        self.is_gnn: list[bool] = []
        self._gnn_ref_sq = 0.0
        self._head_ref_sq = 0.0
        self._total_weight_elems = 0.0

        for name, p in forward_model.named_parameters():
            if not p.requires_grad:
                continue
            tgt_dev = torch.device(device) if device is not None else p.device
            ref = p.detach().float().to(tgt_dev).clone()
            gnn_flag = is_forward_gnn_param(name)
            m = self.gnn_mult if gnn_flag else 1.0
            self.names.append(name)
            self.params.append(p)
            self.refs.append(ref)
            self.mults.append(m)
            self.is_gnn.append(gnn_flag)
        if not self.refs:
            return
        ref_squares = torch.stack([ref.square().sum() for ref in self.refs]).tolist()
        for gnn_flag, ref_sq in zip(self.is_gnn, ref_squares, strict=True):
            if gnn_flag:
                self._gnn_ref_sq += ref_sq
            else:
                self._head_ref_sq += ref_sq
        self._total_weight_elems = float(sum(p.numel() for p in self.params))

    def loss(self) -> torch.Tensor:
        """Differentiable classical L2-SP objective ``0.5 * sum_i mult_i * ||theta_i - theta0_i||_2^2``.

        Unnormalized sum (NOT divided by 22.5M param count!), so ``d(w_l2sp * L)/d(theta_i) =
        w_l2sp * mult_i * (theta_i - theta0_i)`` directly matches L2 decay toward the pretrain anchor
        and yields O(1e-3..1e-1) weighted loss at ``w_l2sp=1e-4`` when ``rel_l2_drift=0.01``.
        """
        if not self.params:
            return torch.zeros((), device=torch.device("cpu"), dtype=torch.float32)
        acc: torch.Tensor | None = None
        for p, ref, mult in zip(self.params, self.refs, self.mults, strict=True):
            if not p.requires_grad or mult <= 0.0:
                continue
            r = ref if ref.device == p.device else ref.to(p.device)
            term = (0.5 * mult) * (p.float() - r).square().sum()
            acc = term if acc is None else (acc + term)
        if acc is None:
            return torch.zeros((), device=self.params[0].device, dtype=torch.float32)
        return acc

    @torch.no_grad()
    def decoupled_step(
        self,
        *,
        w_l2sp: float,
        lr_gnn: float,
        lr_head: float,
    ) -> dict[str, float]:
        """Apply decoupled L2-SP decay directly toward pretrain anchor ``theta0`` after ``opt.step()``.

        Avoids AdamW's ``1 / sqrt(v)`` adaptive gradient rescaling that weakens additive L2-SP:
        updates ``theta <- theta + (lr * w_l2sp * mult) * (theta0 - theta)`` in-place while AdamW
        uses ``weight_decay=0.0`` on all Forward parameter groups.
        """
        w = float(w_l2sp)
        if w <= 0.0 or not self.params:
            return {"alpha_gnn": 0.0, "alpha_head": 0.0}
        alpha_gnn = min(max(float(lr_gnn) * w * self.gnn_mult, 0.0), 1.0)
        alpha_head = min(max(float(lr_head) * w, 0.0), 1.0)
        for gnn, alpha in ((True, alpha_gnn), (False, alpha_head)):
            if alpha <= 0.0:
                continue
            # Preserve the exact sub-then-add arithmetic. Limit scratch to
            # 8 MiB or one unusually large parameter, whichever is larger.
            params, refs, size = [], [], 0
            for p, ref, group in zip(self.params, self.refs, self.is_gnn, strict=True):
                if not p.requires_grad or group != gnn:
                    continue
                if params and size + p.nbytes > 8 << 20:
                    torch._foreach_add_(params, torch._foreach_sub(refs, params), alpha=alpha)
                    params, refs, size = [], [], 0
                params.append(p.detach())
                refs.append(ref.to(p))
                size += p.nbytes
            if params:
                torch._foreach_add_(params, torch._foreach_sub(refs, params), alpha=alpha)
        return {"alpha_gnn": alpha_gnn, "alpha_head": alpha_head}

    @torch.no_grad()
    def relative_drift(self) -> dict[str, float]:
        gnn_sq = 0.0
        head_sq = 0.0
        squares = []
        for p, ref in zip(self.params, self.refs, strict=True):
            r = ref if ref.device == p.device else ref.to(p.device)
            squares.append((p.detach().float() - r).square().sum())
        drift = torch.stack(squares).tolist() if squares else []
        for gnn_flag, d_sq in zip(self.is_gnn, drift, strict=True):
            if gnn_flag:
                gnn_sq += d_sq
            else:
                head_sq += d_sq
        tot_ref = math.sqrt(self._gnn_ref_sq + self._head_ref_sq) + 1e-12
        gnn_ref = math.sqrt(self._gnn_ref_sq) + 1e-12
        head_ref = math.sqrt(self._head_ref_sq) + 1e-12
        return {
            "rel_l2_drift_total": round(math.sqrt(gnn_sq + head_sq) / tot_ref, 6),
            "rel_l2_drift_gnn": round(math.sqrt(gnn_sq) / gnn_ref, 6),
            "rel_l2_drift_head": round(math.sqrt(head_sq) / head_ref, 6),
        }


# ---------------------------------------------------------------------------
# Per-Bag Bilateral Grid Helpers (Observed Quota + Disagreement-Ranked Absent)
# ---------------------------------------------------------------------------


def _select_bag_obs_peaks(
    bag: JointBagSpec,
    spectra: PackedSpectra,
    scan_ids: np.ndarray,
    *,
    max_obs_peaks: int,
    separate_precursor_peak: bool,
    precursor_ppm_tol: float,
    precursor_min_da: float,
) -> dict[str, Any]:
    """Fair water-filling observed-peak selection across a bag's unmerged scans (zero label/cand access)."""
    n_scans = int(scan_ids.shape[0])
    sp_off = np.asarray(spectra.off)
    sp_mz = np.asarray(spectra.mz)
    sp_w = np.asarray(spectra.w)

    per_scan_order: list[np.ndarray] = []
    per_scan_rel: list[np.ndarray] = []
    per_scan_w: list[np.ndarray] = []
    per_scan_surv: list[float] = []
    per_scan_min_obs: list[float] = []
    per_scan_pmz: list[float] = []
    per_scan_ce: list[float] = []
    per_scan_has_ce: list[float] = []
    counts = np.zeros(n_scans, dtype=np.int64)

    for s_idx, sid in enumerate(scan_ids.tolist()):
        a, b = int(sp_off[sid]), int(sp_off[sid + 1])
        mz = np.asarray(sp_mz[a:b], dtype=np.float64)
        w_raw = np.maximum(np.asarray(sp_w[a:b], dtype=np.float32), 0.0)
        pmz_raw = float(spectra.precursor_mz[sid])
        pmz = max(pmz_raw, 50.0)
        ce_arr = np.asarray(spectra.ce[sid], dtype=np.float64)
        fin_ce = ce_arr[np.isfinite(ce_arr)]
        has_ce_f = 1.0 if fin_ce.size > 0 else 0.0
        ce_val = float(np.mean(fin_ce) / 100.0) if fin_ce.size > 0 else 0.0
        per_scan_pmz.append(pmz_raw)
        per_scan_ce.append(ce_val)
        per_scan_has_ce.append(has_ce_f)
        n_all = int(mz.shape[0])
        per_scan_min_obs.append(float(mz.min()) if n_all > 0 else 50.0)
        if n_all == 0:
            per_scan_surv.append(0.0)
            per_scan_order.append(np.zeros(0, dtype=np.int64))
            per_scan_rel.append(np.zeros(0, dtype=np.float32))
            per_scan_w.append(np.zeros(0, dtype=np.float32))
            continue

        tol = max(float(precursor_min_da), float(precursor_ppm_tol) * 1e-6 * pmz)
        is_prec = np.abs(mz - pmz) <= tol
        tot = float(w_raw.sum())
        surv = float(np.clip(w_raw[is_prec].sum() / tot, 0.0, 1.0)) if tot > 0.0 else 0.0
        per_scan_surv.append(surv)

        if separate_precursor_peak and np.any(~is_prec):
            eligible = np.flatnonzero(~is_prec)
        else:
            eligible = np.arange(n_all, dtype=np.int64)

        i_rel_elig, w_norm_elig = _normalize_scan_intensities(w_raw[eligible])
        i_rel_full = np.zeros(n_all, dtype=np.float32)
        w_norm_full = np.zeros(n_all, dtype=np.float32)
        i_rel_full[eligible] = i_rel_elig
        w_norm_full[eligible] = w_norm_elig

        local_ord = np.lexsort((mz[eligible], -i_rel_elig.astype(np.float64)))
        order = eligible[local_ord]
        counts[s_idx] = int(order.size)
        per_scan_order.append(order)
        per_scan_rel.append(i_rel_full)
        per_scan_w.append(w_norm_full)

    per_scan_frac = _canonical_scan_fracs(per_scan_ce, [max(p, 50.0) for p in per_scan_pmz])

    quotas = np.zeros(n_scans, dtype=np.int64)
    remaining = int(max_obs_peaks)
    if int(counts.sum()) <= remaining:
        quotas = counts.copy()
    else:
        while remaining > 0:
            active = np.flatnonzero(quotas < counts)
            if active.size == 0:
                break
            share = remaining // int(active.size)
            if share == 0:
                break
            add = np.minimum(share, counts[active] - quotas[active])
            quotas[active] += add
            remaining -= int(add.sum())
        if remaining > 0:
            active = np.flatnonzero(quotas < counts)
            nxt = [
                (-float(per_scan_rel[si][int(per_scan_order[si][quotas[si]])]), per_scan_ce[si], per_scan_pmz[si], si)
                for si in active.tolist()
            ]
            nxt.sort()
            for _, _, _, si in nxt[:remaining]:
                quotas[si] += 1

    obs_scan_idx: list[int] = []
    obs_local_pk: list[int] = []
    obs_mz_l: list[float] = []
    obs_scan_pmz_l: list[float] = []
    obs_feat_l: list[np.ndarray] = []
    obs_w_l: list[float] = []
    obs_add_l: list[int] = []
    obs_inst_l: list[int] = []
    obs_ce_l: list[float] = []
    obs_has_ce_l: list[float] = []

    for s_idx in range(n_scans):
        q = int(quotas[s_idx])
        if q <= 0:
            continue
        sid = int(scan_ids[s_idx])
        a, b = int(sp_off[sid]), int(sp_off[sid + 1])
        mz_all = np.asarray(sp_mz[a:b], dtype=np.float64)
        chosen = per_scan_order[s_idx][:q]
        chosen = chosen[np.argsort(mz_all[chosen], kind="mergesort")]

        mz_s = mz_all[chosen]
        w_s = per_scan_w[s_idx][chosen]
        w_max = float(w_s.max()) if w_s.size > 0 else 0.0
        ir_s = (w_s / w_max).astype(np.float32) if w_max > 0.0 else np.zeros_like(w_s)
        pmz_raw = per_scan_pmz[s_idx]
        pmz = max(pmz_raw, 50.0)
        has_ce_f = per_scan_has_ce[s_idx]
        ce_val = per_scan_ce[s_idx]
        scan_frac = float(per_scan_frac[s_idx]) if s_idx < len(per_scan_frac) else 0.0
        surv_s = per_scan_surv[s_idx]
        add_id = int(spectra.adduct_id[sid])
        inst_id = (
            int(bag.scan_instrument_ids[s_idx])
            if (bag.scan_instrument_ids is not None and s_idx < len(bag.scan_instrument_ids))
            else int(spectra.domain_id[sid])
        )

        feat = np.zeros((q, PEAK_STATIC_DIM), dtype=np.float32)
        feat[:, 0] = np.clip(mz_s / pmz, 0.0, 2.0).astype(np.float32)
        feat[:, 1] = np.clip((pmz - mz_s) / pmz, -1.0, 2.0).astype(np.float32)
        feat[:, 2] = ir_s
        feat[:, 3] = np.log1p(ir_s * 20.0) / 3.0
        feat[:, 4] = ce_val
        feat[:, 5] = has_ce_f
        feat[:, 6] = 0.0
        feat[:, 7] = scan_frac
        feat[:, 8] = pmz / 1000.0
        feat[:, 9] = math.log(pmz / 300.0)
        feat[:, 10] = surv_s
        feat[:, 11] = (np.log1p(np.abs(mz_s - pmz) / max(pmz, 1.0) * 1e4) / 10.0).astype(np.float32)
        feat[:, 12] = np.clip((mz_s - per_scan_min_obs[s_idx]) / pmz, -2.0, 2.0).astype(np.float32)
        feat[:, 13] = 0.0
        feat[:, 14] = 0.0

        for j_i, pk_i in enumerate(chosen.tolist()):
            obs_scan_idx.append(s_idx)
            obs_local_pk.append(pk_i)
            obs_mz_l.append(float(mz_s[j_i]))
            obs_scan_pmz_l.append(float(pmz_raw))
            obs_feat_l.append(feat[j_i])
            obs_w_l.append(float(w_s[j_i]))
            obs_add_l.append(add_id)
            obs_inst_l.append(inst_id)
            obs_ce_l.append(ce_val)
            obs_has_ce_l.append(has_ce_f)

    obs_w = np.asarray(obs_w_l, dtype=np.float32)
    w_tot = float(obs_w.sum())
    if w_tot > 0.0:
        obs_w = obs_w / w_tot

    return {
        "n_obs": len(obs_mz_l),
        "obs_scan_idx": np.asarray(obs_scan_idx, dtype=np.int64),
        "obs_local_pk": np.asarray(obs_local_pk, dtype=np.int64),
        "obs_mz": np.asarray(obs_mz_l, dtype=np.float32),
        "obs_scan_pmz": np.asarray(obs_scan_pmz_l, dtype=np.float32),
        "obs_feat": np.stack(obs_feat_l, axis=0) if obs_feat_l else np.zeros((0, PEAK_STATIC_DIM), dtype=np.float32),
        "obs_w_safe": obs_w,
        "obs_adduct": np.asarray(obs_add_l, dtype=np.int64),
        "obs_instrument": np.asarray(obs_inst_l, dtype=np.int64),
        "obs_ce_norm": np.asarray(obs_ce_l, dtype=np.float32),
        "obs_has_ce": np.asarray(obs_has_ce_l, dtype=np.float32),
        "per_scan_surv": per_scan_surv,
        "per_scan_min_obs": per_scan_min_obs,
        "per_scan_frac": per_scan_frac,
        "bag_precursor_survival": float(np.mean(per_scan_surv)) if per_scan_surv else 0.0,
        "bag_pmz": float(spectra.precursor_mz[scan_ids[0]]) if n_scans > 0 else 300.0,
    }


def _deferred_score_bytes(shape: RaggedShape, n_items: int, moment_dim: int, *, cleavage_width: int = 0) -> int:
    """Upper bound on packed no-grad tensor payload retained until whole-slate selection.

    The current chunk, model workspace, final grid and host metadata are separate.
    Account for padding in all four ragged axes. The mass index stores no ion table.
    """
    return (
        shape.item_rows * (5 * n_items + 32)  # lp, valid, mass, row_spec, CSR offsets/counts
        + 8  # final CSR offset
        + shape.pairs * (4 * n_items + 12)  # conditional logits, fragment indices and cuts
        + shape.chunks * shape.chunk_len * 4 * moment_dim
        + shape.peaks * 4 * (6 + ATTRIB_DIM + moment_dim)
        + (shape.chunks * shape.chunk_len * MAX_K * 4 + shape.peaks * cleavage_width * 4 if cleavage_width else 0)
        + shape.spectra * 64  # charge, carrier, per-spectrum likelihoods and normalizers
    )


@torch.no_grad()
def _sparse_discovery_ions(
    disc_out: Mapping[str, torch.Tensor], offset: int, cfg: JointForwardPairformerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | PositiveBins:
    """Normalize and compact ions before D2H. Offsets index the global scan instances."""
    if cfg.absent_min_p_pred == 0:
        return positive_ion_bins(disc_out, offset, cfg.absent_bin_width_da)
    rs = disc_out["row_spec"].long()
    lp = disc_out["row_log_p_det"].float()
    z = disc_out.get("z_s_safe")
    if z is not None:
        lp = lp - z.float()[rs, None]
    row, col = torch.nonzero(disc_out["row_item_valid"] & torch.isfinite(lp) & (lp > -6.0), as_tuple=True)
    spec = rs[row]
    ions = disc_out["row_ion_mz"]
    mz = ions.at(row, col, spec) if isinstance(ions, IonIndex) else ions[row, col]
    probability = torch.exp(lp[row, col].clamp(-40.0, 0.0))
    # One compact read instead of serializing the stream three times.
    n = spec.numel()
    packed = torch.cat([
        spec.view(torch.uint8), mz.double().view(torch.uint8), probability.view(torch.uint8)
    ]).cpu().numpy()
    return (
        packed[: 8 * n].view(np.int64) + offset,
        packed[8 * n : 16 * n].view(np.float64),
        packed[16 * n :].view(np.float32).astype(np.float64),
    )


def _discover_bag_absent_bins(
    bag: JointBagSpec,
    spectra: PackedSpectra,
    scan_ids: np.ndarray,
    cand_valid_b: np.ndarray,
    formula_ids_b: np.ndarray,
    cand_scan_inst: np.ndarray,  # (K_b, S_b) int64 instance indices into the discovery Forward pass
    row_ion_mz: np.ndarray | None,      # (R, n_items) float64
    row_log_p_det: np.ndarray | None,   # (R, n_items) float32
    row_item_valid: np.ndarray | None,  # (R, n_items) bool
    row_spec: np.ndarray | None,        # (R,) int64
    obs_info: dict[str, Any],
    cfg: JointForwardPairformerConfig,
    *,
    sparse_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | PositiveBins | None = None,
    occupancy_head: nn.Module | None = None,
) -> dict[str, Any]:
    """Candidate-permutation-invariant disagreement-ranked ``P_pred_absent`` discovery from all ``K_total`` candidates."""
    K_b, S_b = cand_scan_inst.shape
    if cfg.max_absent_peaks <= 0 or K_b == 0 or S_b == 0 or (sparse_state is None and (row_spec is None or row_spec.size == 0)):
        return {
            "n_abs": 0,
            "abs_scan_idx": np.zeros(0, dtype=np.int64),
            "abs_mz": np.zeros(0, dtype=np.float32),
            "abs_scan_pmz": np.zeros(0, dtype=np.float32),
            "abs_feat": np.zeros((0, PEAK_STATIC_DIM), dtype=np.float32),
            "abs_adduct": np.zeros(0, dtype=np.int64),
            "abs_instrument": np.zeros(0, dtype=np.int64),
            "abs_ce_norm": np.zeros(0, dtype=np.float32),
            "abs_has_ce": np.zeros(0, dtype=np.float32),
        }

    sp_off = np.asarray(spectra.off)
    sp_mz = np.asarray(spectra.mz)
    if sparse_state is None and cfg.absent_min_p_pred == 0:
        # The dense compatibility entry point already receives normalized logits.
        sparse_state = positive_ion_bins({
            "row_spec": torch.as_tensor(row_spec), "row_log_p_det": torch.as_tensor(row_log_p_det),
            "row_item_valid": torch.as_tensor(row_item_valid), "row_ion_mz": torch.as_tensor(row_ion_mz),
        }, 0, cfg.absent_bin_width_da)
    if sparse_state is None:
        assert row_spec is not None and row_ion_mz is not None and row_log_p_det is not None and row_item_valid is not None
        # Dense compatibility path. Traverse lanes in the same row-major
        # order and use float64 exponentiation as in the original packer.
        rows, cols = np.nonzero(row_item_valid & np.isfinite(row_log_p_det) & (row_log_p_det > -6.0))
        selected_spec = row_spec[rows]
        keys = np.arange(int(cand_scan_inst.max()) + 1)
        sparse_state = (
            np.searchsorted(selected_spec, keys, side="left"),
            np.searchsorted(selected_spec, keys, side="right"),
            row_ion_mz[rows, cols],
            np.exp(np.clip(row_log_p_det[rows, cols].astype(np.float64), -40.0, 0.0)),
        )

    abs_candidates: list[dict[str, Any]] = []
    bw = float(cfg.absent_bin_width_da)

    for s_idx in range(S_b):
        sid = int(scan_ids[s_idx])
        pmz = max(float(spectra.precursor_mz[sid]), 50.0)
        a0, b0 = int(sp_off[sid]), int(sp_off[sid + 1])
        obs_mz_s = np.asarray(sp_mz[a0:b0], dtype=np.float64)
        present_parts = [obs_mz_s] if obs_mz_s.size > 0 else []
        if bag.scan_raw_mz is not None and s_idx < len(bag.scan_raw_mz) and bag.scan_raw_mz[s_idx] is not None:
            rmz = np.asarray(bag.scan_raw_mz[s_idx], dtype=np.float64)
            if rmz.size > 0:
                present_parts.append(rmz)
        all_present = np.sort(np.concatenate(present_parts, axis=0)) if present_parts else np.zeros(0, dtype=np.float64)
        sup_sorted = (
            np.sort(np.asarray(bag.scan_suppressed_mz[s_idx], dtype=np.float64))
            if (bag.scan_suppressed_mz is not None and s_idx < len(bag.scan_suppressed_mz) and bag.scan_suppressed_mz[s_idx] is not None)
            else np.zeros(0, dtype=np.float64)
        )

        ce_arr = np.asarray(spectra.ce[sid], dtype=np.float64)
        fin_ce = ce_arr[np.isfinite(ce_arr)]
        has_ce_f = 1.0 if fin_ce.size > 0 else 0.0
        ce_val = float(np.mean(fin_ce) / 100.0) if fin_ce.size > 0 else 0.0
        pmz_raw = float(spectra.precursor_mz[sid])
        per_sf = obs_info.get("per_scan_frac")
        scan_frac = float(per_sf[s_idx]) if (per_sf is not None and s_idx < len(per_sf)) else 0.0
        add_id = int(spectra.adduct_id[sid])
        inst_id = (
            int(bag.scan_instrument_ids[s_idx])
            if (bag.scan_instrument_ids is not None and s_idx < len(bag.scan_instrument_ids))
            else int(spectra.domain_id[sid])
        )
        surv_s = obs_info["per_scan_surv"][s_idx]
        min_obs_s = obs_info["per_scan_min_obs"][s_idx]

        context = AbsenceContext(pmz, ce_val, has_ce_f, inst_id, scan_frac, surv_s, min_obs_s)
        learned_scores = None
        if cfg.absent_rank_mode == "occupancy_range":
            if occupancy_head is None or not isinstance(sparse_state, PositiveBins):
                raise ValueError("Learned discovery requires the live occupancy head and all-positive bins")
            uniq_ids, p_mat, learned_scores = select_occupancy_bins(
                sparse_state, cand_scan_inst[:, s_idx], cand_valid_b, all_present, sup_sorted, cfg, context,
                occupancy_head,
            )
        elif isinstance(sparse_state, PositiveBins):
            uniq_ids, p_mat = select_positive_bins(
                sparse_state, cand_scan_inst[:, s_idx], cand_valid_b, formula_ids_b, all_present, pmz, cfg,
            )
        else:
            uniq_ids, p_mat = bin_sparse_ions(sparse_state, cand_scan_inst[:, s_idx], cand_valid_b, bw)
        if not uniq_ids.size:
            continue
        bin_mz = uniq_ids.astype(np.float64) * bw
        in_window = (bin_mz > 0.0) & (bin_mz <= pmz + float(cfg.absent_max_above_pmz_da))
        is_present = _has_match_within_tol(all_present, bin_mz, cfg.absent_tol_da, cfg.absent_ppm_tol)
        was_sup = _has_match_within_tol(sup_sorted, bin_mz, cfg.absent_tol_da, cfg.absent_ppm_tol)

        # Discard only bins that cannot pass the original eligibility
        # test. Keep the full candidate axis for median, std and formula
        # comparisons. Cast to float32 before comparing the floor, as before.
        values = p_mat.astype(np.float32)
        p_max = values.max(axis=0).astype(np.float64)
        keep_idx = np.flatnonzero(in_window & (~is_present) & (p_max > 0) & (p_max >= float(cfg.absent_min_p_pred)))
        if keep_idx.size == 0:
            continue
        # With one remaining column, reducing a contiguous vector instead
        # of a strided matrix can alter NumPy's summation order.
        if keep_idx.size > 1:
            values = np.ascontiguousarray(values[:, keep_idx])
            bin_mz, uniq_ids, p_max, was_sup = (a[keep_idx] for a in (bin_mz, uniq_ids, p_max, was_sup))
            keep_idx = np.arange(len(keep_idx))
        if learned_scores is not None:
            if len(learned_scores) != len(keep_idx):
                raise ValueError("Learned discovery returned an ineligible bin")
            score, p_std = learned_scores, np.zeros_like(learned_scores)
        else:
            score, _, p_std = _exact_perm_invariant_disagreement(
                values,
                cand_valid_b,
                formula_ids=formula_ids_b,
                mode=cfg.absent_rank_mode,
                use_sf_disagreement=True,
                std_tiebreak=cfg.absent_std_tiebreak,
            )
        # Pre-prune per scan to top max_absent_peaks before constructing Python dicts.
        if keep_idx.size > int(cfg.max_absent_peaks):
            ord_k = np.lexsort((bin_mz[keep_idx], -p_max[keep_idx], -p_std[keep_idx], -score[keep_idx]))
            keep_idx = keep_idx[ord_k[: int(cfg.max_absent_peaks)]]

        features = context.features(bin_mz[keep_idx], was_sup[keep_idx])
        for bi, feat_v in zip(keep_idx.tolist(), features, strict=True):
            mz_v = float(bin_mz[bi])
            abs_candidates.append(
                {
                    "score": float(score[bi]),
                    "p_std": float(p_std[bi]),
                    "p_max": float(p_max[bi]),
                    "s_idx": s_idx,
                    "bin_id": int(uniq_ids[bi]),
                    "mz": mz_v,
                    "scan_pmz": pmz_raw,
                    "feat": feat_v,
                    "adduct_id": add_id,
                    "instrument_id": inst_id,
                    "ce_val": ce_val,
                    "has_ce_f": has_ce_f,
                }
            )

    abs_candidates.sort(
        key=lambda d: (-d["score"], -d["p_std"], -d["p_max"], d["ce_val"], d["scan_pmz"], d["bin_id"], d["s_idx"])
    )
    chosen = abs_candidates[: cfg.max_absent_peaks]
    chosen.sort(key=lambda d: (d["ce_val"], d["scan_pmz"], d["bin_id"], d["s_idx"]))
    n_abs = len(chosen)
    if n_abs == 0:
        return {
            "n_abs": 0,
            "abs_scan_idx": np.zeros(0, dtype=np.int64),
            "abs_mz": np.zeros(0, dtype=np.float32),
            "abs_scan_pmz": np.zeros(0, dtype=np.float32),
            "abs_feat": np.zeros((0, PEAK_STATIC_DIM), dtype=np.float32),
            "abs_adduct": np.zeros(0, dtype=np.int64),
            "abs_instrument": np.zeros(0, dtype=np.int64),
            "abs_ce_norm": np.zeros(0, dtype=np.float32),
            "abs_has_ce": np.zeros(0, dtype=np.float32),
        }

    return {
        "n_abs": n_abs,
        "abs_scan_idx": np.asarray([d["s_idx"] for d in chosen], dtype=np.int64),
        "abs_mz": np.asarray([d["mz"] for d in chosen], dtype=np.float32),
        "abs_scan_pmz": np.asarray([d["scan_pmz"] for d in chosen], dtype=np.float32),
        "abs_feat": np.stack([d["feat"] for d in chosen], axis=0),
        "abs_adduct": np.asarray([d["adduct_id"] for d in chosen], dtype=np.int64),
        "abs_instrument": np.asarray([d["instrument_id"] for d in chosen], dtype=np.int64),
        "abs_ce_norm": np.asarray([d["ce_val"] for d in chosen], dtype=np.float32),
        "abs_has_ce": np.asarray([d["has_ce_f"] for d in chosen], dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Unified End-to-End Module: JointForwardPairformerV33
# ---------------------------------------------------------------------------


class JointForwardPairformerV33(nn.Module):
    """End-to-end differentiable joint ``ForwardPhysicsV5`` + ``BilateralPairformerV33`` model."""

    def __init__(
        self,
        forward_model: ForwardPhysicsV5,
        pairformer_cfg: BilateralPairformerConfig,
        joint_cfg: JointForwardPairformerConfig | None = None,
    ) -> None:
        super().__init__()
        self.joint_cfg = joint_cfg if joint_cfg is not None else JointForwardPairformerConfig()
        jc = self.joint_cfg
        if jc.observations:
            if (
                pairformer_cfg.context_mode != "dual_stream"
                or not pairformer_cfg.use_cand_phys
                or pairformer_cfg.cand_phys_dim != 16
                or pairformer_cfg.ctx_dim != 24
                or pairformer_cfg.is_c3_col_idx != 0
                or pairformer_cfg.np_likeness_col_idx != 1
                or sorted(pairformer_cfg.prior_clear_col_indices) != list(range(1, 12))
            ):
                raise ValueError("Fresh observations require the isolated v33 dual stream and complete priors")
            # A stripped config must also fail strict loading of the weights.
            self.register_buffer("_fresh_observations_v1", torch.ones(1))
        if jc.k_grad_estimator != "subset" and forward_model.cfg.dropout:
            raise ValueError("Importance sampling requires deterministic Forward scores (dropout=0)")
        if jc.matched_k_grad_replay and forward_model.cfg.dropout:
            raise ValueError("Matched K_grad replay requires deterministic Forward scores (dropout=0)")

        # Ensure BilateralPairformerV33 matches joint_cfg.frag_post_dim seamlessly!
        if pairformer_cfg.frag_post_dim != jc.frag_post_dim:
            from dataclasses import replace

            pairformer_cfg = replace(pairformer_cfg, frag_post_dim=jc.frag_post_dim)

        self.forward_model = forward_model
        self.pairformer = BilateralPairformerV33(pairformer_cfg)
        if jc.frag_post_dim > 0:
            self.frag_post_proj: nn.Sequential | None = nn.Sequential(
                nn.RMSNorm(forward_model.cfg.d_pair),
                nn.Linear(forward_model.cfg.d_pair, jc.frag_post_dim),
            )
        else:
            self.frag_post_proj = None

        if jc.w_outside:
            from casmi.v33.outside import OutsideHead

            if pairformer_cfg.context_mode == "context_in_trunk":
                raise ValueError("Outside supervision requires a prior-free physical representation")
            self.pairformer.outside_head = OutsideHead(pairformer_cfg.d_model, detach=jc.detach_outside)

        if jc.cleavage_mode != "off":
            self.pairformer.cleavage = CleavageExchange(pairformer_cfg.d_model)

        if jc.freeze_forward:
            self.set_freeze_forward(True)
        elif jc.freeze_gnn_embed:
            self.set_freeze_gnn_embed(True)

    def set_freeze_forward(self, frozen: bool) -> None:
        """Freeze or unfreeze ALL Forward-v10 parameters (exact detached-vs-joint ablation!)."""
        for p in self.forward_model.parameters():
            p.requires_grad_(not frozen)

    def set_freeze_gnn_embed(self, frozen: bool) -> None:
        """Freeze or unfreeze Forward-v10 atom/bond GNN embeddings (structure-memorization guard)."""
        for name, p in self.forward_model.named_parameters():
            if is_forward_gnn_embed_param(name):
                p.requires_grad_(not frozen)

    def _device(self) -> torch.device:
        for p in self.pairformer.parameters():
            return p.device
        return torch.device("cpu")

    def _scatter_subset_to_grid(
        self,
        fwd_out: dict[str, torch.Tensor],
        meta: dict[str, Any],
        cand_map: list[tuple[int, int, int, int]],  # (inst_idx, bag_idx, cand_idx, scan_idx)
        obs_infos: list[dict[str, Any]],
        abs_infos: list[dict[str, Any]],
        abs_query_map: tuple[torch.Tensor, ...],  # (bag, candidate, grid column) aligned to absent_inst
        *,
        B: int,
        C_max: int,
        P_max: int,
        n_scans_per_bag: list[int],
        d_fp: int,
        device: torch.device,
        into: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Write the unique peak slots for this subset and reduce per-scan scalars.

        A peak belongs to one scan and hence one chunk. During no-grad
        evaluation all chunks write directly into one grid. Candidate-level
        scalars can span chunks, so preserve their original addition order.
        """
        if into is not None and torch.is_grad_enabled():
            raise ValueError("Shared score grids require no-grad evaluation")
        grid = into if into is not None else {}

        coords = np.asarray(cand_map, dtype=np.int64).reshape(-1, 4)
        scan_counts = np.maximum(1, np.asarray(n_scans_per_bag, dtype=np.int64))
        inst_ids, bc_flat, scan_div = torch.from_numpy(np.stack((
            coords[:, 0], coords[:, 1] * C_max + coords[:, 2], scan_counts[coords[:, 1]],
        ))).to(device, non_blocking=True).unbind()
        for key in ("ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m"):
            if cand_map:
                values = fwd_out[key][inst_ids]
                if key == "unmatched_mass":
                    values = values / scan_div.float()
                reduced = _sum_rows(values, bc_flat, B * C_max, self.joint_cfg.matched_k_grad_replay)
            else:
                reduced = torch.zeros(B * C_max, device=device, dtype=torch.float32)
            reduced = reduced.view(B, C_max)
            if into is None:
                grid[key] = reduced
            else:
                grid[key].add_(reduced)
        if into is None:
            tails = {"attrib": (ATTRIB_DIM,), "frag_post": (d_fp,)}
            if "obs_cleavage" in fwd_out:
                sites = fwd_out["obs_cleavage"]
                grid["cleavage"] = sites.new_zeros((B, C_max, P_max, sites.shape[-1]))
            for name in ("peak_ll", "peak_explained", "peak_llr", "peak_matched", "p_pred", "attrib", "frag_post"):
                grid[name] = torch.zeros((B, C_max, P_max, *tails.get(name, ())), device=device, dtype=torch.float32)
        if not cand_map:
            return grid

        src, _, observed = peak_edges(cand_map, obs_infos, device, observed_starts=meta["inst_peak_starts"])
        if observed:
            for name in ("peak_ll", "peak_explained", "peak_llr", "peak_matched", "p_pred"):
                grid[name].index_put_(observed, fwd_out["obs_" + name][src])
            grid["attrib"].index_put_(observed, fwd_out["obs_attrib_6"][src])
            if "cleavage" in grid:
                grid["cleavage"].index_put_(observed, fwd_out["obs_cleavage"][src])
            if d_fp:
                grid["frag_post"].index_put_(observed, fwd_out["obs_h_post"][src])

        if abs_query_map:
            for name in ("peak_ll", "peak_llr"):
                grid[name].index_put_(abs_query_map, fwd_out["absent_peak_ll"])
            grid["p_pred"].index_put_(abs_query_map, fwd_out["absent_p_pred"])
            grid["attrib"].index_put_(abs_query_map, fwd_out["absent_attrib_6"])
            if "cleavage" in grid:
                grid["cleavage"].index_put_(abs_query_map, fwd_out["absent_cleavage"])
            if d_fp:
                grid["frag_post"].index_put_(abs_query_map, fwd_out["absent_h_post"])
        return grid

    def forward(
        self,
        bags: Sequence[JointBagSpec],
        ms: MolStore,
        spectra: PackedSpectra,
        *,
        k_grad_override: int | None = None,
        clear_priors: bool = False,
        generator: torch.Generator | None = None,
        return_debug: bool = False,
        prepacked_all: Any | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run end-to-end joint Forward-v10 + BilateralPairformerV33 forward pass on a batch of bags."""
        B = len(bags)
        if B == 0:
            raise ValueError("JointForwardPairformerV33.forward requires at least 1 bag")

        jc = self.joint_cfg
        pc = self.pairformer.cfg
        dev = self._device()
        d_fp = int(jc.frag_post_dim)
        # Only parameter-free moments belong to Forward. The bridge is part of
        # the judge, so it learns from the whole slate in frozen and live arms.
        moment_dim = self.forward_model.cfg.d_pair + 1 if d_fp else 0
        use_cleavage = jc.cleavage_mode != "off"
        from casmi.v33.async_pack import (
            materialize_host_batch_to_device,
            pack_subset_from_host_batch,
            prepare_joint_inputs,
        )

        if prepacked_all is None:
            inputs = prepare_joint_inputs(
                bags, spectra, jc, pc, training=self.training, generator=generator,
            )
        else:
            prepacked_all.validate(bags, ms, spectra, jc, pc, self.training)
            inputs = prepacked_all
        eff_bags = inputs.eff_bags
        fresh = None
        if jc.observations:
            from casmi.v33.observations import candidate_inputs

            fresh = [candidate_inputs(bag) for bag in eff_bags]
            if len({bag.producer for bag in eff_bags}) != 1:
                raise ValueError("Mixed fresh observation producers")
        bag_cands = inputs.bag_cands
        bag_fids = inputs.bag_fids
        bag_scans = inputs.bag_scans
        bag_targets = inputs.bag_targets
        obs_infos = inputs.obs_infos
        C_max = max(1, max(map(len, bag_cands)))
        all_cand_map = inputs.all_cand_map
        cand_scan_inst_per_bag = inputs.cand_scan_inst_per_bag
        all_mc = inputs.inst_mc_rows
        all_sid = inputs.inst_scan_ids

        target_t, cand_valid, same_formula, cand_valid_cpu = candidate_labels(inputs, C_max, dev)
        n_scans_per_bag = [int(s.shape[0]) for s in bag_scans]
        max_valid_cands = max(map(len, bag_cands))

        def _pack_rows(rows: np.ndarray, scans: np.ndarray):
            if prepacked_all is not None:
                return pack_subset_from_host_batch(
                    prepacked_all, rows, scans, spectra, dev, edge_mult=jc.edge_mult,
                )
            return pack_mol_scan_instances(
                ms, spectra, rows, scans, dev, edge_mult=jc.edge_mult, pin_memory=(dev.type == "cuda"),
            )

        def _pack_chunk(lo: int, hi: int):
            if prepacked_all is not None and lo == 0 and hi == len(all_mc):
                return materialize_host_batch_to_device(prepacked_all, dev)
            return _pack_rows(all_mc[lo:hi], all_sid[lo:hi])

        # Determine execution mode:
        #   - no_grad_mode: eval() or no_grad() or freeze_forward=True -> 1 no_grad pass over ALL candidates.
        #   - full_grad_mode: training & grad enabled & k_grad >= max_valid_cands -> 1 grad pass over ALL candidates.
        #   - hybrid_mode: training & grad enabled & 0 < k_grad < max_valid_cands -> no_grad discovery + K_grad pass.
        any_fwd_trainable = any(p.requires_grad for p in self.forward_model.parameters())
        eff_k_grad = int(jc.k_grad if k_grad_override is None else k_grad_override)
        run_fwd_with_grad = bool(
            self.training
            and torch.is_grad_enabled()
            and (not jc.freeze_forward)
            and any_fwd_trainable
            and eff_k_grad > 0
        )
        full_grad_mode = run_fwd_with_grad and (eff_k_grad >= max_valid_cands)
        matched = run_fwd_with_grad and jc.matched_k_grad_replay

        use_absent = bool(pc.use_absent_peaks and jc.max_absent_peaks > 0)
        if use_absent and jc.measured_first:
            # A full measured axis needs neither the discovery pass in chunked
            # scoring nor the retained channel state for rematching absences.
            use_absent = any(jc.peak_limits(pc, oi["n_obs"])[1] for oi in obs_infos)
        is_in_k_grad = torch.zeros((B, C_max), device=dev, dtype=torch.bool)
        aux_nll_truth = torch.zeros((), device=dev, dtype=torch.float32)
        truth_ll_control = None
        pre_sub_max_abs = 0.0
        pre_sub_max_rel = 0.0
        drift_report = {} if return_debug else None

        observed_counts = np.asarray([oi["n_obs"] for oi in obs_infos], dtype=np.int64)

        def _build_absent_queries_for_subset(cand_map_sub, abs_infos_list):
            if not use_absent:
                return None, None, ()
            return peak_edges(cand_map_sub, abs_infos_list, dev, observed_counts=observed_counts)

        grad_budget = None
        if run_fwd_with_grad and not matched:
            # One allowance covers the selected pass and any retained
            # auxiliary graph. The all-candidate no-grad pass spends none.
            if jc.grad_reuse_bytes:
                grad_budget = GradBudget(jc.grad_reuse_bytes)
            all_batch, all_matching, all_meta = _pack_chunk(0, len(all_mc))

        replay = getattr(self, "frozen_grid", None) if self.training else None
        saved = replay.lookup(self, inputs, ms, spectra, dev) if replay is not None else None
        cleavage_width = 0
        independent_atoms = None
        if use_cleavage and saved is None:
            # One common local axis for all scans, chunks and the K_grad replay.
            # Use the host metadata instead of synchronizing on a device max.
            host = getattr(prepacked_all, "host_all", None)
            if host is not None:
                na, nb = host.na[host.inst_to_mol], host.nb
            else:
                na, nb, _, _ = get_mol_group_size_cache(ms).lookup(all_mc)
            cleavage_width = 4 * int(max(1, na.max(initial=0), nb.max(initial=0)))
            if jc.cleavage_mode == "independent":
                counts = np.zeros((B, C_max), dtype=np.float32)
                for i, scans in enumerate(cand_scan_inst_per_bag):
                    counts[i, :len(scans)] = na[scans[:, 0]]
                independent_atoms = torch.from_numpy(counts).to(dev)

        if saved is not None:
            grid, abs_infos = saved
            if jc.cleavage_mode == "independent":
                independent_atoms = grid["cleavage_atoms"]
            P_max = grid["peak_ll"].shape[-1]
            aux_nll_truth = self._compute_truth_nll(grid["ll_fwd"], target_t, cand_valid)
        elif not run_fwd_with_grad or matched:
            # Peak selection remains a whole-slate operation. Keep earlier
            # scores only within this call and the additional byte budget.
            # Replay overflow chunks with unchanged batch shapes and order.
            if prepacked_all is not None:
                host = prepacked_all.molecules()
                chunks = _fragment_chunks_from_sizes(
                    host.inst_to_mol, host.nf, max_slots=jc.eval_max_frag_slots, max_pairs=jc.eval_max_pairs,
                )
            else:
                chunks = fragment_chunks(
                    ms, all_mc, max_slots=jc.eval_max_frag_slots, max_pairs=jc.eval_max_pairs,
                )
            if not chunks:
                raise ValueError("No molecule/scan instances to score")
            mode1_ident = jc.identical_numerics and (self.training or not jc.fast_eval_kernels)

            def _score_chunk(chunk, matching, meta, *, discovery_only=False):
                return score_bag_candidates_differentiable(
                    self.forward_model, chunk, matching, edges=meta["edges_cap"], hits=jc.hits,
                    frag_post_proj=_fragment_slot_moments, frag_post_dim=moment_dim,
                    cleavage_width=cleavage_width,
                    stable=jc.matched_k_grad_replay,
                    identical_numerics=mode1_ident, return_absent_state=use_absent and not discovery_only,
                    discovery_only=discovery_only, compact_ions=True,
                )

            def _write_chunk(full_out, meta, cand_map, queries, *, into=None):
                a_inst, a_mz, a_qmap = queries
                if a_qmap:
                    full_out.update(
                        _evaluate_absent_from_state(
                            full_out["row_log_p_det"], full_out["row_item_valid"],
                            full_out["row_ion_mz"], full_out["row_spec"], full_out["z_s_safe"],
                            full_out["absent_chan_state"], full_out["log_range_f"],
                            a_inst, a_mz, n_items=self.forward_model.n_items, d_fp=moment_dim,
                            tol_da=jc.absent_tol_da, ppm_tol=jc.absent_ppm_tol,
                        )
                    )
                return self._scatter_subset_to_grid(
                    full_out, meta, cand_map, obs_infos, abs_infos, a_qmap,
                    B=B, C_max=C_max, P_max=P_max, n_scans_per_bag=n_scans_per_bag, d_fp=moment_dim, device=dev,
                    into=into,
                )

            def _replay_chunk(chunk, matching, meta, cand_map, queries):
                return _write_chunk(_score_chunk(chunk, matching, meta), meta, cand_map, queries)

            live_grid = None
            with torch.no_grad():
                # A training-mode Forward may use dropout. Never elide an RNG draw.
                free_bytes = 0 if self.forward_model.training or matched else jc.eval_reuse_max_bytes
                deferred = {}
                previous_ions = []
                if use_absent:
                    for lo, hi in chunks[:-1]:
                        chunk, matching, meta = _pack_chunk(lo, hi)
                        cost = _deferred_score_bytes(
                            meta["shape"], self.forward_model.n_items, moment_dim, cleavage_width=cleavage_width
                        )
                        pred = _score_chunk(chunk, matching, meta, discovery_only=cost > free_bytes)
                        previous_ions.append(_sparse_discovery_ions(pred, lo, jc))
                        if cost <= free_bytes:
                            deferred[lo] = (pred, meta)
                            free_bytes -= cost
                        del pred, chunk, matching

                grid = None
                for index, (lo, hi) in enumerate(reversed(chunks)):
                    if lo in deferred:
                        full_out, meta = deferred.pop(lo)
                    else:
                        chunk, matching, meta = _pack_chunk(lo, hi)
                        full_out = _score_chunk(chunk, matching, meta)
                        if not matched:
                            del chunk, matching
                    if index == 0:
                        abs_infos = self._discover_all_bags_absent(
                            eff_bags, spectra, bag_scans, bag_cands, bag_fids, cand_scan_inst_per_bag,
                            full_out, obs_infos, use_absent, previous_ions=previous_ions, offset=lo,
                        )
                        previous_ions.clear()
                        P_max = max(1, max(oi["n_obs"] + ai["n_abs"] for oi, ai in zip(obs_infos, abs_infos, strict=True)))
                    cand_map = all_cand_map if len(chunks) == 1 else [
                        (inst - lo, bi, ci, si) for inst, bi, ci, si in all_cand_map[lo:hi]
                    ]
                    queries = _build_absent_queries_for_subset(cand_map, abs_infos)
                    grid = _write_chunk(full_out, meta, cand_map, queries, into=grid)
                    del full_out
                    if matched:
                        # Keep the reference independent. Replay the very same
                        # packed shapes (including nonselected rows), then mask
                        # the Jacobian. Checkpoint the whole chunk to avoid
                        # retaining all slates' Forward activations at once.
                        with torch.enable_grad(), torch.autocast(
                            dev.type, enabled=torch.is_autocast_enabled(dev.type),
                            dtype=torch.get_autocast_dtype(dev.type), cache_enabled=False,
                        ):
                            partial = rematerialize(
                                _replay_chunk, chunk, matching, meta, cand_map, queries,
                                use_reentrant=False, preserve_rng_state=False,
                            )
                            if live_grid is None:
                                live_grid = partial
                            else:
                                live_grid = {k: live_grid[k] + v for k, v in partial.items()}
                        del partial, chunk, matching
                assert grid is not None
            if replay is not None:
                if independent_atoms is not None:
                    grid["cleavage_atoms"] = independent_atoms
                replay.insert(grid, abs_infos)
            if matched:
                assert live_grid is not None
                selected_cpu, weight_cpu = _sample_k_grad_rows(
                    grid["ll_fwd"], cand_valid_cpu, k_grad=eff_k_grad, k_top_frac=jc.k_top_frac,
                    generator=generator, importance=jc.k_grad_estimator != "subset",
                )
                is_in_k_grad = selected_cpu.to(dev, non_blocking=True)
                pre_sub_max_abs, pre_sub_max_rel = _check_hybrid_grid(
                    grid, live_grid, selected_cpu.numpy(), report=drift_report,
                )
                weight = is_in_k_grad if weight_cpu is None else weight_cpu.to(dev, non_blocking=True)
                for name, sampled in live_grid.items():
                    if sampled.requires_grad:
                        scale = weight.view(B, C_max, *([1] * (sampled.ndim - 2)))
                        grid[name] = _BitwiseValueReplace.apply(grid[name], sampled, scale)
                # The full shape already contains every missed truth. Only
                # supervised losses may use its unsampled derivatives.
                aux_nll_truth = self._compute_truth_nll(live_grid["ll_fwd"], target_t, cand_valid)
                if jc.k_grad_estimator == "importance_cv":
                    truth = torch.arange(C_max, device=dev) == target_t[:, None]
                    diff = (live_grid["ll_fwd"] - grid["ll_fwd"]) * self.pairformer.fwd_scale.detach()
                    truth_ll_control = torch.where(truth & cand_valid, diff - diff.detach(), 0.0)
            else:
                aux_nll_truth = self._compute_truth_nll(grid["ll_fwd"], target_t, cand_valid)

        elif full_grad_mode:
            # --- Mode 2: Full-Grad (EXACTLY ONE grad Forward pass over all K_total -> exact 0.0 serve parity!) ---
            is_in_k_grad = cand_valid.clone()
            full_out = score_bag_candidates_differentiable(
                self.forward_model,
                all_batch,
                all_matching,
                edges=all_meta["edges_cap"],
                grad_budget=grad_budget,
                hits=jc.hits,
                frag_post_proj=_fragment_slot_moments,
                frag_post_dim=moment_dim,
                cleavage_width=cleavage_width,
                identical_numerics=jc.identical_numerics,
                return_absent_state=use_absent,
                compact_ions=True,
            )
            abs_infos = self._discover_all_bags_absent(
                eff_bags, spectra, bag_scans, bag_cands, bag_fids, cand_scan_inst_per_bag, full_out, obs_infos, use_absent
            )
            P_max = max(1, max(oi["n_obs"] + ai["n_abs"] for oi, ai in zip(obs_infos, abs_infos, strict=True)))
            if use_absent and any(ai["n_abs"] > 0 for ai in abs_infos):
                a_inst, a_mz, a_qmap = _build_absent_queries_for_subset(all_cand_map, abs_infos)
                assert a_inst is not None and a_mz is not None
                full_out.update(
                    _evaluate_absent_from_state(
                        full_out["row_log_p_det"],
                        full_out["row_item_valid"],
                        full_out["row_ion_mz"],
                        full_out["row_spec"],
                        full_out["z_s_safe"],
                        full_out["absent_chan_state"],
                        full_out["log_range_f"],
                        a_inst,
                        a_mz,
                        n_items=self.forward_model.n_items,
                        d_fp=moment_dim,
                        tol_da=jc.absent_tol_da,
                        ppm_tol=jc.absent_ppm_tol,
                    )
                )
            else:
                a_qmap = ()
            grid = self._scatter_subset_to_grid(
                full_out,
                all_meta,
                all_cand_map,
                obs_infos,
                abs_infos,
                a_qmap,
                B=B,
                C_max=C_max,
                P_max=P_max,
                n_scans_per_bag=n_scans_per_bag,
                d_fp=moment_dim,
                device=dev,
            )
            aux_nll_truth = self._compute_truth_nll(grid["ll_fwd"], target_t, cand_valid)

        else:
            # --- Mode 3: Hybrid K_grad / K_nograd (1 no_grad pass + 1 K_grad pass, ZERO redundant K_nograd pass!) ---
            with torch.no_grad():
                disc_out = score_bag_candidates_differentiable(
                    self.forward_model,
                    all_batch,
                    all_matching,
                    edges=all_meta["edges_cap"],
                    hits=jc.hits,
                    frag_post_proj=_fragment_slot_moments,
                    frag_post_dim=moment_dim,
                    cleavage_width=cleavage_width,
                    identical_numerics=jc.identical_numerics,
                    return_absent_state=use_absent,
                    compact_ions=True,
                )
                abs_infos = self._discover_all_bags_absent(
                    eff_bags, spectra, bag_scans, bag_cands, bag_fids, cand_scan_inst_per_bag, disc_out, obs_infos, use_absent
                )
                P_max = max(1, max(oi["n_obs"] + ai["n_abs"] for oi, ai in zip(obs_infos, abs_infos, strict=True)))

                # Reuse disc_out directly for ALL candidates (both K_nograd features AND bitwise exact
                # all-batch value reference for K_grad under identical_numerics=True!).
                if use_absent and any(ai["n_abs"] > 0 for ai in abs_infos):
                    all_a_inst, all_a_mz, all_a_qmap = _build_absent_queries_for_subset(all_cand_map, abs_infos)
                    assert all_a_inst is not None and all_a_mz is not None
                    disc_out.update(
                        _evaluate_absent_from_state(
                            disc_out["row_log_p_det"],
                            disc_out["row_item_valid"],
                            disc_out["row_ion_mz"],
                            disc_out["row_spec"],
                            disc_out["z_s_safe"],
                            disc_out["absent_chan_state"],
                            disc_out["log_range_f"],
                            all_a_inst,
                            all_a_mz,
                            n_items=self.forward_model.n_items,
                            d_fp=moment_dim,
                            tol_da=jc.absent_tol_da,
                            ppm_tol=jc.absent_ppm_tol,
                        )
                    )
                else:
                    all_a_qmap = ()
                grid_ng = self._scatter_subset_to_grid(
                    disc_out,
                    all_meta,
                    all_cand_map,
                    obs_infos,
                    abs_infos,
                    all_a_qmap,
                    B=B,
                    C_max=C_max,
                    P_max=P_max,
                    n_scans_per_bag=n_scans_per_bag,
                    d_fp=moment_dim,
                    device=dev,
                )

                # Select on the exact same sum already computed by the grid.
                selected_cpu, weight_cpu = _sample_k_grad_rows(
                    grid_ng["ll_fwd"],
                    cand_valid_cpu,
                    k_grad=eff_k_grad,
                    k_top_frac=jc.k_top_frac,
                    generator=generator,
                    importance=jc.k_grad_estimator != "subset",
                )
                is_in_k_grad = selected_cpu.to(dev, non_blocking=True)

            # Only the compact ranking grid is needed past selection. Release
            # all-candidate pair logits and fragment states before backprop.
            del disc_out, all_batch, all_matching
            # Now run WITH GRAD on ONLY K_grad selected candidates (EXACT SAME code path!).
            g_mask_cpu = selected_cpu.numpy()
            subset = SampledGrid.from_mask(g_mask_cpu, weight_cpu, dev) if jc.identical_numerics else None
            g_mc_l: list[int] = []
            g_sid_l: list[int] = []
            g_map: list[tuple[int, int, int, int]] = []
            for b_i in range(B):
                for c_i in range(int(bag_cands[b_i].shape[0])):
                    if not bool(g_mask_cpu[b_i, c_i]):
                        continue
                    mc_r = int(bag_cands[b_i][c_i])
                    slot = c_i if subset is None else int(subset.slots[b_i, c_i])
                    for s_i, sid in enumerate(bag_scans[b_i].tolist()):
                        g_map.append((len(g_mc_l), b_i, slot, s_i))
                        g_mc_l.append(mc_r)
                        g_sid_l.append(sid)

            g_batch, g_matching, g_meta = _pack_rows(
                np.asarray(g_mc_l, dtype=np.int64), np.asarray(g_sid_l, dtype=np.int64),
            )
            g_a_inst, g_a_mz, g_a_qmap = _build_absent_queries_for_subset(g_map, abs_infos)
            g_out = score_bag_candidates_differentiable(
                self.forward_model,
                g_batch,
                g_matching,
                edges=g_meta["edges_cap"],
                grad_budget=grad_budget,
                hits=jc.hits,
                frag_post_proj=_fragment_slot_moments,
                frag_post_dim=moment_dim,
                cleavage_width=cleavage_width,
                identical_numerics=jc.identical_numerics,
                absent_inst=g_a_inst,
                absent_mz=g_a_mz,
                absent_tol_da=jc.absent_tol_da,
                absent_ppm_tol=jc.absent_ppm_tol,
                return_pred_ions=False,
                compact_ions=True,
            )
            grid_g = self._scatter_subset_to_grid(
                g_out,
                g_meta,
                g_map,
                obs_infos,
                abs_infos,
                g_a_qmap,
                B=B,
                C_max=C_max if subset is None else subset.width,
                P_max=P_max,
                n_scans_per_bag=n_scans_per_bag,
                d_fp=moment_dim,
                device=dev,
            )

            # Validate every field before substituting any value. A single host
            # read covers the entire slate, including the fragment posterior.
            if subset is not None:
                pre_sub_max_abs, pre_sub_max_rel = _check_hybrid_grid(
                    grid_ng, grid_g, g_mask_cpu, subset, report=drift_report,
                )
                grid = {name: subset.route(grid_ng[name], sampled) for name, sampled in grid_g.items()}
            else:
                grid = {}
                for name, sampled in grid_g.items():
                    mask = is_in_k_grad.view(B, C_max, *([1] * (sampled.ndim - 2)))
                    grid[name] = torch.where(mask, sampled, grid_ng[name])

            # Reuse the truth score if selected. A separate pass on missed
            # truths serves the supervised objectives only.
            aux_terms: list[torch.Tensor] = []
            control = jc.k_grad_estimator == "importance_cv"
            truth_rows: list[int] = []
            miss_mc: list[int] = []
            miss_sid: list[int] = []
            miss_bag_idx: list[int] = []
            for b_i in range(B):
                t_i = bag_targets[b_i]
                if t_i < 0 or t_i >= int(bag_cands[b_i].shape[0]):
                    continue
                if control:
                    truth_rows.append(b_i)
                if bool(g_mask_cpu[b_i, t_i]):
                    slot = t_i if subset is None else int(subset.slots[b_i, t_i])
                    aux_terms.append(-grid_g["ll_fwd"][b_i, slot])
                elif jc.w_aux_nll > 0.0 or control:
                    mc_r = int(bag_cands[b_i][t_i])
                    for sid in bag_scans[b_i].tolist():
                        miss_mc.append(mc_r)
                        miss_sid.append(sid)
                        miss_bag_idx.append(len(aux_terms))
                    aux_terms.append(torch.zeros((), device=dev, dtype=torch.float32))
            if miss_mc:
                t_batch, t_matching, t_meta = _pack_rows(
                    np.asarray(miss_mc, dtype=np.int64), np.asarray(miss_sid, dtype=np.int64),
                )
                t_out = score_bag_candidates_differentiable(
                    self.forward_model,
                    t_batch,
                    t_matching,
                    edges=t_meta["edges_cap"],
                    grad_budget=grad_budget,
                    hits=jc.hits,
                    frag_post_proj=None,
                    frag_post_dim=0,
                    identical_numerics=jc.identical_numerics,
                    return_pred_ions=False,
                    likelihood_only=True,
                )
                for inst_j, slot_k in enumerate(miss_bag_idx):
                    aux_terms[slot_k] = aux_terms[slot_k] - t_out["ll_fwd"][inst_j]
            if aux_terms:
                truth_nll = torch.stack(aux_terms)
                aux_nll_truth = truth_nll.mean()
                if control:
                    # The exact and sampled truth derivatives have the same
                    # expectation. Their difference removes sampling noise on
                    # the direct Forward logit in CE. Never feed it to the judge.
                    row = torch.tensor(truth_rows, device=dev)
                    col = target_t[row]
                    diff = (-truth_nll - grid["ll_fwd"][row, col]) * self.pairformer.fwd_scale.detach()
                    truth_ll_control = torch.zeros_like(grid["ll_fwd"]).index_put(
                        (row, col), diff - diff.detach(),
                    )

        if self.frag_post_proj is not None:
            grid["frag_post"] = _project_fragment_moments(grid["frag_post"], self.frag_post_proj)

        # Static host columns share one upload. No learned tensor joins this buffer.
        static = judge_inputs(inputs, abs_infos, C_max, P_max, jc, pc, dev, fresh=fresh)
        has_any_tmpl = "tmpl_mz" in static

        # Differentiable candidate-level physics vector: 4 live Forward absence/LL scalars + optional static extras.
        live_phys = torch.stack(
            (
                grid["ll_fwd"] / 10.0,
                grid["ll_obs"] / 10.0,
                grid["unmatched_mass"],
                grid["smooth_log_m"] / 5.0,
            ),
            dim=-1,
        )  # (B, C_max, 4)
        if pc.cand_phys_dim > 4:
            cand_phys_feat = torch.cat((live_phys, static.pop("extra_phys")), dim=-1)
        else:
            cand_phys_feat = live_phys[..., : pc.cand_phys_dim]

        # Candidate sketch for optional template cross-attention (reuses differentiable h_post when active!).
        cand_sketch: torch.Tensor | None = None
        if has_any_tmpl and d_fp > 0:
            if d_fp == pc.sketch_dim:
                cand_sketch = grid["frag_post"]
            elif d_fp < pc.sketch_dim:
                cand_sketch = torch.cat(
                    (grid["frag_post"], torch.zeros((B, C_max, P_max, pc.sketch_dim - d_fp), device=dev, dtype=torch.float32)),
                    dim=-1,
                )
            else:
                cand_sketch = grid["frag_post"][..., : pc.sketch_dim]

        cleavage = CleavageInput(grid["cleavage"], independent_atoms) if use_cleavage else None

        # 3. Run BilateralPairformerV33 with live differentiable Forward features + h_post(c, p)!
        pf_out = self.pairformer(
            peak_ll=grid["peak_ll"],
            peak_explained=grid["peak_explained"],
            peak_llr=grid["peak_llr"],
            peak_matched=grid["peak_matched"],
            p_pred=grid["p_pred"],
            ll_fwd=grid["ll_fwd"],
            cand_valid=cand_valid,
            same_formula=same_formula,
            attrib=grid["attrib"],
            frag_post=grid["frag_post"] if d_fp > 0 else None,
            cleavage=cleavage,
            cand_sketch=cand_sketch,
            cand_phys_feat=cand_phys_feat,
            **static,
            clear_priors=clear_priors,
        )

        occ_bce_loss = compute_truth_occupancy_bce(
            pf_out["occ_logits"],
            grid["p_pred"],
            grid["peak_matched"],
            static["peak_mz"],
            static["peak_feat"],
            static["peak_is_absent"],
            static["peak_valid"],
            cand_valid,
            target_t,
            peak_scan_pmz=static["peak_scan_pmz"],
        )

        result: dict[str, torch.Tensor] = {
            **pf_out,
            "ll_fwd": grid["ll_fwd"],
            "ll_obs": grid["ll_obs"],
            "unmatched_mass": grid["unmatched_mass"],
            "smooth_log_m": grid["smooth_log_m"],
            "aux_nll_truth": aux_nll_truth,
            "occ_bce_loss": occ_bce_loss,
            "is_in_k_grad": is_in_k_grad,
            "cand_valid": cand_valid,
            "same_formula": same_formula,
            "target": target_t,
        }
        if truth_ll_control is not None:
            result["truth_ll_control"] = truth_ll_control
        if return_debug:
            # Sufficient inputs to rescore context on the same physical state during validation.
            if "ctx_feat" in static:
                result["ctx_feat"] = static["ctx_feat"]
            result["precursor_survival"] = static["precursor_survival"]
            result["peak_ll"] = grid["peak_ll"]
            result["p_pred"] = grid["p_pred"]
            result["attrib"] = grid["attrib"]
            result["frag_post"] = grid["frag_post"]
            if use_cleavage:
                result["cleavage"] = grid["cleavage"]
            result["peak_is_absent"] = static["peak_is_absent"]
            result["peak_valid"] = static["peak_valid"]
            result["pre_sub_max_abs_diff"] = torch.tensor(pre_sub_max_abs, device=dev, dtype=torch.float32)
            result["pre_sub_max_rel_diff"] = torch.tensor(pre_sub_max_rel, device=dev, dtype=torch.float32)
            for name, stats in drift_report.items():
                result[f"pre_sub_field_{name}"] = stats
        return result

    @staticmethod
    def _empty_abs_info() -> dict[str, Any]:
        return {
            "n_abs": 0,
            "abs_scan_idx": np.zeros(0, dtype=np.int64),
            "abs_mz": np.zeros(0, dtype=np.float32),
            "abs_scan_pmz": np.zeros(0, dtype=np.float32),
            "abs_feat": np.zeros((0, PEAK_STATIC_DIM), dtype=np.float32),
            "abs_adduct": np.zeros(0, dtype=np.int64),
            "abs_instrument": np.zeros(0, dtype=np.int64),
            "abs_ce_norm": np.zeros(0, dtype=np.float32),
            "abs_has_ce": np.zeros(0, dtype=np.float32),
        }

    def _discover_all_bags_absent(
        self,
        bags: Sequence[JointBagSpec],
        spectra: PackedSpectra,
        bag_scans: list[np.ndarray],
        bag_cands: list[np.ndarray],
        bag_fids: list[np.ndarray],
        cand_scan_inst_per_bag: list[np.ndarray],
        disc_out: dict[str, torch.Tensor],
        obs_infos: list[dict[str, Any]],
        use_absent: bool,
        *,
        previous_ions: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray] | PositiveBins] = (),
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        B = len(bags)
        if not use_absent:
            return [self._empty_abs_info() for _ in range(B)]
        ions = _sparse_discovery_ions(disc_out, offset, self.joint_cfg)
        if isinstance(ions, PositiveBins):
            sparse_state = PositiveBins.merge((*previous_ions, ions)) if previous_ions else ions
        else:
            if previous_ions:
                ions = tuple(np.concatenate(parts) for parts in zip(*previous_ions, ions, strict=True))
            sp_np, mz_np, p_np = ions
            if not sp_np.size:
                return [self._empty_abs_info() for _ in range(B)]
            # Ensure sorted by instance index for O(log N) slicing per instance.
            if sp_np.size > 1 and not bool(np.all(sp_np[:-1] <= sp_np[1:])):
                ord_s = np.argsort(sp_np, kind="mergesort")
                sp_np, mz_np, p_np = sp_np[ord_s], mz_np[ord_s], p_np[ord_s]
            n_spec_tot = int(max(int(sp_np.max()) + 1, max(int(x.max()) + 1 for x in cand_scan_inst_per_bag if x.size > 0)))
            sp_starts = np.searchsorted(sp_np, np.arange(n_spec_tot), side="left")
            sp_ends = np.searchsorted(sp_np, np.arange(n_spec_tot), side="right")
            sparse_state = (sp_starts, sp_ends, mz_np, p_np)
        out_list: list[dict[str, Any]] = []
        for b_i, bag in enumerate(bags):
            cfg = self.joint_cfg
            if cfg.measured_first:
                _, remaining = cfg.peak_limits(self.pairformer.cfg, obs_infos[b_i]["n_obs"])
                if remaining == 0:
                    out_list.append(self._empty_abs_info())
                    continue
                if remaining < cfg.max_absent_peaks:
                    cfg = replace(cfg, max_absent_peaks=remaining)
            cv_b = np.ones(int(bag_cands[b_i].shape[0]), dtype=np.bool_)
            out_list.append(
                _discover_bag_absent_bins(
                    bag,
                    spectra,
                    bag_scans[b_i],
                    cv_b,
                    bag_fids[b_i],
                    cand_scan_inst_per_bag[b_i],
                    None,
                    None,
                    None,
                    None,
                    obs_infos[b_i],
                    cfg,
                    sparse_state=sparse_state,
                    occupancy_head=(
                        self.pairformer.peak_det_head if self.joint_cfg.absent_rank_mode == "occupancy_range" else None
                    ),
                )
            )
        return out_list

    @staticmethod
    def _compute_truth_nll(
        ll_fwd: torch.Tensor,
        target: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        B, C = ll_fwd.shape
        t_safe = target.clamp(min=0, max=max(0, C - 1))
        t_valid = cand_valid.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        has_t = (target >= 0) & (target < C) & t_valid
        ll_t = ll_fwd.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        has_f = has_t.float()
        return (-ll_t * has_f).sum() / has_f.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# Joint Loss & Optimizer Partition
# ---------------------------------------------------------------------------


def joint_v33_loss(
    outputs: Mapping[str, torch.Tensor],
    *,
    w_phys: float = 1.0,
    w_sf: float = 0.5,
    w_aux_nll: float = 0.1,
    w_occ_bce: float = 0.05,
    w_outside: float = 0.0,
    w_l2sp: float = 2.0,
    l2sp_anchor: ForwardL2SPAnchor | None = None,
    l2sp_mode: str = "decoupled",
    residual_l2: float = 1e-3,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified joint loss:
    ``L_listwise(ll_total) + w_phys * L_listwise(ll_phys) + w_sf * L_sf_ce + w_aux_nll * L_fwd_nll(truth)
    + w_occ_bce * L_occ_bce(truth_only)``
    plus optional additive ``w_l2sp * L_l2sp`` when ``l2sp_mode='additive'`` (in ``l2sp_mode='decoupled'``,
    ``L_l2sp`` is logged without gradient while ``l2sp_anchor.decoupled_step(...)`` pulls weights directly).

    Preserves EXACT Rule-5 gradient isolation in ``dual_stream`` mode via ``bilateral_listwise_loss``.
    """
    if "truth_ll_control" in outputs:
        # Adjust only the direct likelihood term in the supervised physical
        # loss. The detached context stream and all prediction values are intact.
        control = outputs["truth_ll_control"]
        outputs = {**outputs, "ll_phys": outputs["ll_phys"] + control, "ll_total": outputs["ll_total"] + control}
    loss, metrics = _bilateral_loss_parts(
        outputs,
        cand_valid=outputs["cand_valid"],
        same_formula=outputs["same_formula"],
        target=outputs["target"],
        sf_ce_weight=float(w_sf),
        phys_aux_weight=float(w_phys),
        residual_l2=float(residual_l2),
        temperature=float(temperature),
        union_all_bags=bool(w_outside),
    )

    if w_outside:
        from casmi.v33.outside import outside_loss

        missing = outside_loss(outputs["outside_logit"], outputs["target"], outputs["cand_valid"])
        loss = loss + float(w_outside) * missing
        metrics["l_outside"] = missing.detach()

    aux_nll_val = 0.0
    if float(w_aux_nll) > 0.0 and "aux_nll_truth" in outputs:
        aux_t = outputs["aux_nll_truth"]
        if aux_t.requires_grad:
            loss = loss + float(w_aux_nll) * aux_t
        aux_nll_val = aux_t.detach()

    occ_bce_val = 0.0
    if float(w_occ_bce) > 0.0 and "occ_bce_loss" in outputs:
        occ_t = outputs["occ_bce_loss"]
        if occ_t.requires_grad:
            loss = loss + float(w_occ_bce) * occ_t
        occ_bce_val = occ_t.detach()

    l2sp_val = 0.0
    if float(w_l2sp) > 0.0 and l2sp_anchor is not None:
        if l2sp_mode == "additive":
            l2_t = l2sp_anchor.loss()
            if l2_t.requires_grad:
                loss = loss + float(w_l2sp) * l2_t
            l2sp_val = l2_t.detach()
        else:
            with torch.no_grad():
                l2sp_val = l2sp_anchor.loss()

    metrics["loss"] = loss.detach()
    metrics["l_aux_nll"] = aux_nll_val
    metrics["l_occ_bce"] = occ_bce_val
    metrics["l_l2sp"] = l2sp_val
    return loss, _read_metrics(metrics)


def build_joint_v33_optimizers(
    model: JointForwardPairformerV33,
    *,
    optim: str = "normuon",
    fwd_gnn_lr: float = 1e-5,
    fwd_head_lr: float = 3e-5,
    pairformer_lr: float = 1e-3,
    muon_lr: float = 5e-3,
    weight_decay: float = 0.01,
    muon_wd: float = 0.02,
    forward_l2sp_active: bool = True,
    muon_momentum: float = 0.95,
    muon_beta2: float = 0.95,
    adam_betas: tuple[float, float] = (0.9, 0.98),
    compile_muon: bool | None = None,
) -> V33OptimizerBundle:
    """Build separate param groups for Forward GNN, Forward head (+ ``frag_post_proj``), and Pairformer NorMuon + AdamW.

    When ``forward_l2sp_active=True`` (default), sets ``weight_decay=0.0`` on all Forward param groups
    so AdamW does NOT pull pretrained Forward weights toward zero against ``ForwardL2SPAnchor``!
    """
    opt_mode = str(optim).strip().lower()
    if opt_mode not in ("normuon", "adamw"):
        raise ValueError(f"optim must be 'normuon' or 'adamw', got {optim!r}")

    pf_parts = partition_v33_parameters(model.pairformer, use_normuon=(opt_mode == "normuon"))

    fwd_gnn_d: list[nn.Parameter] = []
    fwd_gnn_nd: list[nn.Parameter] = []
    fwd_head_d: list[nn.Parameter] = []
    fwd_head_nd: list[nn.Parameter] = []

    for name, p in model.forward_model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = p.ndim <= 1 or name.endswith(".bias") or ".ln." in name or ".norm" in name
        if is_forward_gnn_param(name):
            (fwd_gnn_nd if is_nd else fwd_gnn_d).append(p)
        else:
            (fwd_head_nd if is_nd else fwd_head_d).append(p)

    # frag_post_proj bridges Forward's cascade states into Pairformer -> pairformer_lr (or fwd_head_lr when unfrozen).
    if model.frag_post_proj is not None:
        for name, p in model.frag_post_proj.named_parameters():
            if not p.requires_grad:
                continue
            is_nd = p.ndim <= 1 or name.endswith(".bias")
            if is_nd:
                pf_parts["adam_no_decay"].append(p)
            else:
                pf_parts["adam_decay"].append(p)

    optimizers: list[torch.optim.Optimizer] = []
    base_lrs: list[list[float]] = []

    muon_groups: list[dict[str, Any]] = []
    for key, blocks in (
        ("muon_qkv", 3),
        ("muon_swiglu", 2),
        ("muon_kv", 2),
        ("muon_trunk", 1),
        ("muon_tmpl", 1),
    ):
        if pf_parts[key]:
            muon_groups.append({"params": pf_parts[key], "lr": float(muon_lr), "weight_decay": float(muon_wd), "blocks": blocks})

    if muon_groups:
        first_dev = muon_groups[0]["params"][0].device
        use_compiled = (first_dev.type == "cuda") if compile_muon is None else bool(compile_muon)
        opt_muon = Muon(
            muon_groups,
            lr=float(muon_lr),
            momentum=float(muon_momentum),
            weight_decay=float(muon_wd),
            normuon=True,
            beta2=float(muon_beta2),
        )
        if not use_compiled:
            opt_muon._normuon_step = _normuon_update
            opt_muon._muon_step = _muon_update
        optimizers.append(opt_muon)
        base_lrs.append([float(muon_lr) for _ in muon_groups])

    fwd_wd = 0.0 if forward_l2sp_active else float(weight_decay)
    adam_groups: list[dict[str, Any]] = []
    adam_base_lrs: list[float] = []
    for params, lr_g, wd_g, tag in (
        (fwd_gnn_d, float(fwd_gnn_lr), fwd_wd, "fwd_gnn_decay"),
        (fwd_gnn_nd, float(fwd_gnn_lr), 0.0, "fwd_gnn_nodecay"),
        (fwd_head_d, float(fwd_head_lr), fwd_wd, "fwd_head_decay"),
        (fwd_head_nd, float(fwd_head_lr), 0.0, "fwd_head_nodecay"),
        (pf_parts["adam_decay"], float(pairformer_lr), float(weight_decay), "pf_adam_decay"),
        (pf_parts["adam_no_decay"], float(pairformer_lr), 0.0, "pf_adam_nodecay"),
    ):
        if params:
            adam_groups.append({"params": params, "lr": lr_g, "weight_decay": wd_g, "tag": tag})
            adam_base_lrs.append(lr_g)

    if adam_groups:
        optimizers.append(torch.optim.AdamW(adam_groups, lr=float(pairformer_lr), betas=adam_betas, eps=1e-8))
        base_lrs.append(adam_base_lrs)

    summary = {
        **{k: sum(p.numel() for p in ps) for k, ps in pf_parts.items()},
        "fwd_gnn_decay": sum(p.numel() for p in fwd_gnn_d),
        "fwd_gnn_nodecay": sum(p.numel() for p in fwd_gnn_nd),
        "fwd_head_decay": sum(p.numel() for p in fwd_head_d),
        "fwd_head_nodecay": sum(p.numel() for p in fwd_head_nd),
    }
    return V33OptimizerBundle(optimizers, base_lrs=base_lrs, partition_summary=summary)


# ---------------------------------------------------------------------------
# Mandatory Joint Red-Team Validation Gates
# ---------------------------------------------------------------------------


def audit_k_grad_numerics_parity(
    joint_model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    max_auroc: float = 0.52,
    amp_bf16: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Audit bitwise ``K_grad`` vs ``K_nograd`` parity in REAL ``train()`` mode under BF16 autocast!

    Tests:
      1. Direct ``score_bag_candidates_differentiable`` under ``enable_grad()`` vs ``no_grad()`` in
         ``model.train()`` mode + BF16 autocast (exercising ``checkpoint_energies`` & ``checkpoint_cascade``).
      2. Real hybrid ``K_grad / K_nograd`` forward path vs all-``no_grad`` serve forward (when ``dropout=0``
         or on ``ll_fwd`` directly).
    """
    was_train = joint_model.training
    dev = joint_model._device()
    jc = joint_model.joint_cfg
    use_bf16 = bool(amp_bf16 and dev.type in ("cuda", "cpu"))

    inst_mc: list[int] = []
    inst_sid: list[int] = []
    for bag in bags:
        b_trunc = truncate_bag_candidates_unbiased(bag, jc.k_total, eval_mode=True)
        sids = np.asarray(b_trunc.scan_ids, dtype=np.int64)[: jc.max_scans_per_bag]
        for mc_r in np.asarray(b_trunc.cand_mc_rows, dtype=np.int64).tolist():
            for sid in sids.tolist():
                inst_mc.append(mc_r)
                inst_sid.append(sid)

    if len(inst_mc) < 2:
        return {
            "status": "vacuous",
            "passed": False,
            "max_abs_diff": 0.0,
            "hybrid_max_abs_diff": 0.0,
            "pre_sub_max_abs_diff": 0.0,
            "pre_sub_max_rel_diff": 0.0,
            "pre_sub_passed": False,
            "per_key_diff": {},
            "probe_auroc": 0.5,
            "max_auroc_threshold": float(max_auroc),
            "bf16_tested": use_bf16,
            "train_mode_tested": True,
        }

    n_inst = len(inst_mc)
    # The same-input numerical comparison needs no retained backward graph.
    # Limit its live activations to one gradient subset and pool all probe
    # features afterwards. Never run full-slate gradients for an eval batch.
    block = (jc.k_grad or jc.k_total) * jc.max_scans_per_bag
    keys = (
        "ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m", "obs_peak_ll",
        "obs_p_pred", "obs_attrib_6", "obs_h_post", "absent_p_pred",
        "absent_attrib_6", "absent_h_post",
    )
    cleavage_width = 0
    if jc.cleavage_mode != "off":
        na, nb, _, _ = get_mol_group_size_cache(ms).lookup(np.asarray(inst_mc))
        cleavage_width = 4 * int(max(1, na.max(), nb.max()))
        keys += ("obs_cleavage", "absent_cleavage")
    moment_dim = joint_model.forward_model.cfg.d_pair + 1 if jc.frag_post_dim else 0

    def _compare_chunk(start: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch, matching, meta = pack_mol_scan_instances(
            ms,
            spectra,
            np.asarray(inst_mc[start:start + block], dtype=np.int64),
            np.asarray(inst_sid[start:start + block], dtype=np.int64),
            dev,
            edge_mult=jc.edge_mult,
        )
        n = meta["n_inst"]
        a_inst = torch.arange(min(n, 8), device=dev, dtype=torch.long)
        a_mz = torch.linspace(80.0, 200.0, int(a_inst.numel()), device=dev, dtype=torch.float64)

        def _score(grad: bool) -> dict[str, torch.Tensor]:
            with (
                torch.set_grad_enabled(grad),
                torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16),
            ):
                out = score_bag_candidates_differentiable(
                    joint_model.forward_model,
                    batch,
                    matching,
                    edges=meta["edges_cap"],
                    hits=jc.hits,
                    frag_post_proj=_fragment_slot_moments,
                    frag_post_dim=moment_dim,
                    cleavage_width=cleavage_width,
                    identical_numerics=jc.identical_numerics,
                    stable=jc.matched_k_grad_replay,
                    absent_inst=a_inst,
                    absent_mz=a_mz,
                    absent_tol_da=jc.absent_tol_da,
                    absent_ppm_tol=jc.absent_ppm_tol,
                )
                return {k: out[k].detach() for k in keys}

        g, ng = _score(True), _score(False)
        diffs = torch.stack([
            (g[k].float() - ng[k].float()).abs().amax() if g[k].numel() else g[k].new_zeros(())
            for k in keys
        ])
        features = torch.stack([torch.stack([o[k][:n] for k in keys[:4]], dim=1) for o in (g, ng)])
        return diffs, features

    try:
        joint_model.train()
        chunks = [_compare_chunk(start) for start in range(0, n_inst, block)]
        diff = torch.stack([d for d, _ in chunks]).amax(0).cpu().numpy()
        per_key_diff = dict(zip(keys, diff.tolist(), strict=True))
        max_diff = float(diff.max())

        # Also test REAL hybrid K_grad / K_nograd Forward grid parity on bags[:1] under train() + BF16!
        # Captures BOTH post-alignment hybrid_max_abs_diff (== 0.0) AND pre-substitution diff BEFORE _BitwiseValueReplace!
        hybrid_diff = 0.0
        pre_sub_abs = 0.0
        pre_sub_rel = 0.0
        pre_sub_passed = True
        pre_sub_fields = {}
        hybrid_fields = {}
        selected_sha256 = None
        pre_sub_abs_lim = 1e-2 if use_bf16 else (1e-4 if dev.type == "cuda" else 1e-5)
        pre_sub_rel_lim = 0.05 if use_bf16 else 1e-3
        if bags:
            probe_b = [truncate_bag_candidates_unbiased(bags[0], jc.k_total, eval_mode=True)]
            k_b0 = len(probe_b[0].cand_mc_rows)
            k_g_test = max(1, min(jc.k_grad, k_b0 - 1)) if k_b0 >= 2 else k_b0
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                joint_model.train()
                with torch.enable_grad():
                    o_hyb = joint_model(
                        probe_b, ms, spectra, k_grad_override=k_g_test, generator=torch.Generator().manual_seed(seed), return_debug=True
                    )
                o_hyb = {k: v.detach() for k, v in o_hyb.items() if isinstance(v, torch.Tensor)}
                selected_sha256 = hashlib.sha256(o_hyb["is_in_k_grad"].cpu().numpy().tobytes()).hexdigest()
                joint_model.eval()
                with torch.no_grad():
                    o_srv = joint_model(probe_b, ms, spectra, return_debug=True)
            pre_sub_abs = float(o_hyb["pre_sub_max_abs_diff"].item()) if "pre_sub_max_abs_diff" in o_hyb else 0.0
            pre_sub_rel = float(o_hyb["pre_sub_max_rel_diff"].item()) if "pre_sub_max_rel_diff" in o_hyb else 0.0
            fields = {k.removeprefix("pre_sub_field_"): v for k, v in o_hyb.items() if k.startswith("pre_sub_field_")}
            if fields:
                stats = torch.stack(list(fields.values())).tolist()
                pre_sub_fields = {k: {"abs": a, "rel": r} for k, (a, r, _) in zip(fields, stats, strict=True)}
            # bitwise_value_replace_checked already fails closed if any element violates max(abs_lim, rel_lim * |x|).
            pre_sub_passed = bool(
                math.isfinite(pre_sub_abs)
                and math.isfinite(pre_sub_rel)
                and pre_sub_rel <= pre_sub_rel_lim
                and (True if use_bf16 else pre_sub_abs <= pre_sub_abs_lim)
            )
            errors = {
                k: (o_hyb[k].float() - o_srv[k].float()).abs().max()
                for k in ("ll_fwd", "ll_obs", "peak_ll", "p_pred", "attrib", "frag_post", "cleavage")
                if k in o_hyb and k in o_srv and o_hyb[k].numel()
            }
            if errors:
                hybrid_fields = dict(zip(errors, torch.stack(list(errors.values())).tolist(), strict=True))
                hybrid_diff = max(x if math.isfinite(x) else math.inf for x in hybrid_fields.values())

        X_probe = torch.cat([x for _, x in chunks], dim=1).flatten(0, 1).float().cpu().numpy()
        y_probe = np.concatenate((np.ones(n_inst, dtype=np.bool_), np.zeros(n_inst, dtype=np.bool_)), axis=0)
        g_probe = np.concatenate((np.arange(n_inst, dtype=np.int64), np.arange(n_inst, dtype=np.int64)), axis=0)
        probe = audit_k_grad_leak(X_probe, y_probe, group_ids=g_probe, max_auroc=max_auroc, seed=seed)
    finally:
        if was_train:
            joint_model.train()
        else:
            joint_model.eval()

    same_m_lim = 1e-4 if dev.type == "cuda" else 0.0
    passed = bool(max_diff <= same_m_lim and hybrid_diff == 0.0 and pre_sub_passed and probe["passed"])
    return {
        "status": "ok" if passed else ("vacuous" if probe.get("status") == "vacuous" else "failed"),
        "passed": passed,
        "max_abs_diff": max_diff,
        "hybrid_max_abs_diff": hybrid_diff,
        "hybrid_per_key": hybrid_fields,
        "pre_sub_max_abs_diff": pre_sub_abs,
        "pre_sub_max_rel_diff": pre_sub_rel,
        "pre_sub_max_abs_limit": pre_sub_abs_lim,
        "pre_sub_max_rel_limit": pre_sub_rel_lim,
        "pre_sub_passed": pre_sub_passed,
        "pre_sub_per_key": pre_sub_fields,
        "matched_k_grad_replay": jc.matched_k_grad_replay,
        "selected_mask_sha256": selected_sha256,
        "per_key_diff": per_key_diff,
        "probe_auroc": probe["cv_auroc"],
        "max_auroc_threshold": float(max_auroc),
        "bf16_tested": use_bf16,
        "train_mode_tested": True,
    }


def _spearman_rank_corr_1d(x: np.ndarray, y: np.ndarray) -> float | None:
    """Exact tie-averaged Spearman rank correlation in pure NumPy (returns None if <3 pts or constant)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(x.size)
    if n < 3 or y.size != n:
        return None

    def _avg_ranks(v: np.ndarray) -> np.ndarray:
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (counts.cumsum() - 0.5 * (counts + 1))[inverse]

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    den = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if den <= 1e-12:
        return None
    return float(np.dot(dx, dy) / den)


def _collect_decoy_abs_penalty_spearman(
    out: Mapping[str, torch.Tensor],
    bag_corrs: list[float],
    *,
    p_pred_thresh: float = 0.02,
) -> None:
    """Append per-bag decoy Spearman correlation between ``n_pred_abs`` and total ``absent_log_1m_p``."""
    if not all(k in out for k in ("p_pred", "absent_log_1m_p", "peak_is_absent", "peak_valid", "cand_valid", "target")):
        return
    pp = out["p_pred"].detach().float().cpu().numpy()
    abs_lp = out["absent_log_1m_p"].detach().float().cpu().numpy()
    is_abs = out["peak_is_absent"].detach().cpu().numpy().astype(bool)
    pv = out["peak_valid"].detach().cpu().numpy().astype(bool)
    cv = out["cand_valid"].detach().cpu().numpy().astype(bool)
    tgt = out["target"].detach().cpu().numpy().astype(np.int64)
    B, C, _ = pp.shape
    for bi in range(B):
        abs_m = is_abs[bi] & pv[bi]
        if not np.any(abs_m):
            continue
        decoy_m = cv[bi].copy()
        t_i = int(tgt[bi])
        if 0 <= t_i < C:
            decoy_m[t_i] = False
        if int(decoy_m.sum()) < 3:
            continue
        n_pred = (pp[bi][decoy_m][:, abs_m] >= float(p_pred_thresh)).sum(axis=-1).astype(np.float64)
        abs_pen = abs_lp[bi][decoy_m][:, abs_m].sum(axis=-1).astype(np.float64)
        rho = _spearman_rank_corr_1d(n_pred, abs_pen)
        if rho is not None and math.isfinite(rho):
            bag_corrs.append(rho)


def _swap_cluster_ci95(
    values: Sequence[float],
    clusters: Sequence[int],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Resample whole matched groups, retaining bag weighting and all repeat swaps."""
    if not len(values):
        return 0.5, 0.5
    _, idx = np.unique(clusters, return_inverse=True)
    totals = np.bincount(idx, weights=values)
    counts = np.bincount(idx)
    draws = np.random.default_rng(seed).integers(len(counts), size=(max(10, n_bootstrap), len(counts)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(float(lo), 4), round(float(hi), 4)


@dataclass
class ValidationPrefetch:
    """Bounded CPU packing, with consumer wait measured separately from model work."""

    workers: int = 2
    depth: int = 2
    batches: int = 0
    bags: int = 0
    max_buffer_bytes: int = 0
    wait_s: float = 0.0

    def __post_init__(self) -> None:
        from casmi.compile_cache import grant

        if self.workers < 1 or self.depth < 1:
            raise ValueError("Validation prefetch requires positive workers and depth")
        self.workers = min(self.workers, self.depth, grant())


def _validation_batches(
    model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    step: int,
    prefetch: ValidationPrefetch | None,
) -> Iterator[tuple[int, Sequence[JointBagSpec], Any]]:
    """Preserve the exact batch boundaries, order and scan assignment of each validation pass."""
    starts = range(0, len(bags), step)
    if prefetch is None:
        for start in starts:
            yield start, bags[start : start + step], None
        return

    from casmi.v33.async_pack import AsyncJointBatchPrefetcher

    batches = [bags[start : start + step] for start in starts]
    with AsyncJointBatchPrefetcher(
        batches, ms, spectra, model.joint_cfg, model.pairformer.cfg,
        training=False, num_workers=prefetch.workers, prefetch_depth=prefetch.depth, read_ahead=True,
    ) as stream:
        then = time.perf_counter()
        for start, (actual, host) in zip(starts, stream, strict=True):
            prefetch.wait_s += time.perf_counter() - then
            # Always give forward() the original objects. Its prepacked_all
            # guard also checks the ordered scan/candidate/formula snapshots.
            expected = bags[start : start + step]
            if host is None or len(actual) != len(expected) or any(
                a is not b for a, b in zip(actual, expected, strict=True)
            ):
                raise ValueError("Validation prefetch returned a different slate or query order")
            prefetch.batches += 1
            prefetch.bags += len(expected)
            prefetch.max_buffer_bytes = max(prefetch.max_buffer_bytes, host.nbytes)
            yield start, expected, host
            del host
            then = time.perf_counter()


@torch.no_grad()
def audit_joint_same_formula_swap(
    joint_model: JointForwardPairformerV33,
    val_bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    max_auroc: float = 0.52,
    n_perms: int = 3,
    n_bootstrap: int = 200,
    seed: int = 20261212,
    batch_size: int = 8,
    pmz_tol_da: float = 0.05,
    prefetch: ValidationPrefetch | None = None,
) -> dict[str, Any]:
    """FULL JOINT Same-Formula Query-Swap AUROC Gate (<= 0.52) on BOTH ``ll_phys`` AND ``ll_total``!

    Swaps spectra (``scan_ids``, ``templates``, raw/suppressed peaks, instrument IDs) strictly between
    DIFFERENT validation bags sharing the same molecular formula (or strict ``<= 0.05 Da`` precursor
    mass fallback when formula strings are empty), re-runs the FULL JOINT model (Forward + Pairformer
    with ``ctx_feat``, ``cand_phys_extra``, and swapped templates), and computes bootstrap 95% CIs on
    BOTH ``ll_phys`` (Stream A) AND ``ll_total`` (full model). Requires at least one same-formula rival.
    """
    was_train = joint_model.training
    joint_model.eval()
    B = len(val_bags)
    step = max(1, int(batch_size))

    acc: dict[str, dict[str, list]] = {
        "ll_phys": {"all_sc": [], "all_y": [], "bag_aucs": [], "sf_bag_aucs": []},
        "ll_total": {"all_sc": [], "all_y": [], "bag_aucs": [], "sf_bag_aucs": []},
    }
    decoy_abs_spearmans: list[float] = []
    n_matched = 0
    bag_clusters: list[int] = []
    sf_clusters: list[int] = []

    try:
        gen = torch.Generator().manual_seed(int(seed))
        groups: dict[str, list[int]] = {}
        has_formula_groups = any(bool(b.bag_formula) for b in val_bags)
        if has_formula_groups:
            for bi, b in enumerate(val_bags):
                if b.bag_formula:
                    groups.setdefault(str(b.bag_formula), []).append(bi)
        else:
            pmz_list = [float(spectra.precursor_mz[int(b.scan_ids[0])]) if len(b.scan_ids) > 0 else 300.0 for b in val_bags]
            idxs = sorted(range(B), key=lambda i: pmz_list[i])
            cid = 0
            if idxs:
                cur = [idxs[0]]
                for bi in idxs[1:]:
                    if (pmz_list[bi] - pmz_list[cur[0]]) <= float(pmz_tol_da) and len(cur) < 16:
                        cur.append(bi)
                    else:
                        groups[f"pmz_{cid}"] = cur
                        cid += 1
                        cur = [bi]
                groups[f"pmz_{cid}"] = cur

        eligible = [members for members in groups.values() if len(members) >= 2]
        cluster_for = {i: c for c, members in enumerate(eligible) for i in members}
        n_matched = len(cluster_for)
        for _ in range(max(1, int(n_perms))):
            swap_src = list(range(B))
            for members in eligible:
                for dst_i, src_i in zip(members, _derange_list(members, gen), strict=True):
                    swap_src[dst_i] = src_i

            swapped_bags: list[JointBagSpec] = []
            swapped_clusters: list[int] = []
            for dst_i in range(B):
                src_i = swap_src[dst_i]
                b_dst = val_bags[dst_i]
                b_src = val_bags[src_i]
                phys_ex = b_dst.cand_phys_extra
                p_ord = torch.randperm(len(b_dst.cand_mc_rows), generator=gen).numpy() if len(b_dst.cand_mc_rows) > 1 else None
                # Keep the RNG stream identical across permutations. A singleton
                # has no legitimate swap and contributes no observation.
                if dst_i not in cluster_for or b_dst.target < 0:
                    continue
                swapped_clusters.append(cluster_for[dst_i])
                if phys_ex is not None and p_ord is not None:
                    phys_ex = np.asarray(phys_ex)[p_ord]
                ctx_sw = b_dst.ctx_feat
                if ctx_sw is not None:
                    ctx_sw = np.asarray(ctx_sw, dtype=np.float32).copy()
                    # Clear DB/catalogue priors so legitimate priors don't trigger swap gate, and
                    # permute destination-spectrum-derived c1_* (cols 12..15) so destination C1 hits can't leak.
                    d_c = ctx_sw.shape[-1]
                    if d_c >= 18:
                        ctx_sw[:, 1:12] = 0.0
                        ctx_sw[:, 16:18] = 0.0
                        if p_ord is not None:
                            ctx_sw[:, 12:16] = ctx_sw[p_ord, 12:16]
                    else:
                        pf_cfg = joint_model.pairformer.cfg
                        clear_idxs = set(int(i) for i in pf_cfg.prior_clear_col_indices)
                        clear_idxs.add(int(pf_cfg.np_likeness_col_idx))
                        for ci in clear_idxs:
                            if 0 <= ci < d_c:
                                ctx_sw[:, ci] = 0.0
                swapped_bags.append(
                    replace(
                        b_dst,
                        scan_ids=b_src.scan_ids,
                        cand_phys_extra=phys_ex,
                        ctx_feat=ctx_sw,
                        templates=b_src.templates,
                        scan_raw_mz=b_src.scan_raw_mz,
                        scan_suppressed_mz=b_src.scan_suppressed_mz,
                        scan_instrument_ids=b_src.scan_instrument_ids,
                    )
                )

            for i0, sub_bags, host in _validation_batches(joint_model, swapped_bags, ms, spectra, step, prefetch):
                # clear_priors=True + zeroed DB prior / permuted c1_* cols tests whether ANYTHING
                # outside legitimate DB priors & spectrum-matched c1_* leaks into ll_phys OR ll_total!
                out = joint_model(sub_bags, ms, spectra, clear_priors=True, return_debug=True, prepacked_all=host)
                del host
                _collect_decoy_abs_penalty_spearman(out, decoy_abs_spearmans)
                cv_np = out["cand_valid"].detach().cpu().numpy().astype(bool)
                target = out["target"]
                rows = torch.arange(len(sub_bags), device=target.device)
                sf_np = out["same_formula"][rows, target.clamp_min(0)].cpu().numpy()
                tgt_np = target.cpu().numpy()
                sc_by_key = {
                    "ll_phys": out["ll_phys"].detach().float().cpu().numpy(),
                    "ll_total": out["ll_total"].detach().float().cpu().numpy(),
                }

                for li in range(len(sub_bags)):
                    t_i = int(tgt_np[li])
                    if t_i < 0 or t_i >= cv_np.shape[1] or not bool(cv_np[li, t_i]):
                        continue
                    vm = cv_np[li]
                    if int(vm.sum()) < 2:
                        continue
                    y_full = np.zeros(cv_np.shape[1], dtype=np.bool_)
                    y_full[t_i] = True
                    sf_m = sf_np[li] & vm
                    has_sf = int(sf_m.sum()) >= 2 and bool(sf_m[t_i])
                    bag_clusters.append(swapped_clusters[i0 + li])
                    if has_sf:
                        sf_clusters.append(swapped_clusters[i0 + li])

                    for sk, sc_np in sc_by_key.items():
                        acc[sk]["all_sc"].append(sc_np[li, vm].astype(np.float64))
                        acc[sk]["all_y"].append(y_full[vm])
                        acc[sk]["bag_aucs"].append(_binary_auroc_exact(y_full[vm], sc_np[li, vm]))
                        if has_sf:
                            acc[sk]["sf_bag_aucs"].append(_binary_auroc_exact(y_full[sf_m], sc_np[li, sf_m]))
    finally:
        if was_train:
            joint_model.train()

    def _summarize(sk: str, boot_seed: int) -> dict[str, Any]:
        d = acc[sk]
        n_p = len(d["bag_aucs"])
        if n_matched <= 0 or n_p == 0:
            return {
                "status": "vacuous",
                "passed": False,
                "overall_auroc": 0.5,
                "per_bag_auroc": 0.5,
                "same_formula_auroc": None,
                "same_formula_n_pairs": 0,
                "ci95_lo": 0.5,
                "ci95_hi": 0.5,
                "n_pairs": 0,
            }
        ov = _binary_auroc_exact(np.concatenate(d["all_y"]), np.concatenate(d["all_sc"]))
        pb = float(np.mean(d["bag_aucs"]))
        sf = float(np.mean(d["sf_bag_aucs"])) if d["sf_bag_aucs"] else None
        ci_lo, ci_hi = _swap_cluster_ci95(
            d["bag_aucs"], bag_clusters, n_bootstrap=n_bootstrap, seed=boot_seed
        )
        sf_ci = _swap_cluster_ci95(
            d["sf_bag_aucs"], sf_clusters, n_bootstrap=n_bootstrap, seed=boot_seed
        )
        ok = sf is not None and all(v <= float(max_auroc) for v in (ov, pb, sf))
        return {
            "status": "vacuous" if sf is None else ("ok" if ok else "failed"),
            "passed": bool(ok),
            "overall_auroc": round(ov, 4),
            "per_bag_auroc": round(pb, 4),
            "same_formula_auroc": round(sf, 4) if sf is not None else None,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "n_clusters": len(set(bag_clusters)),
            "same_formula_ci95": sf_ci if sf_clusters else None,
            "same_formula_n_pairs": len(sf_clusters),
            "n_pairs": n_p,
        }

    phys_rep = _summarize("ll_phys", seed + 101)
    tot_rep = _summarize("ll_total", seed + 101)
    n_pairs = phys_rep["n_pairs"]
    is_vacuous = not sf_clusters
    passed = (not is_vacuous) and bool(phys_rep["passed"]) and bool(tot_rep["passed"])
    return {
        "status": "vacuous" if is_vacuous else ("ok" if passed else "failed"),
        "passed": bool(passed),
        "max_auroc_threshold": float(max_auroc),
        "pmz_tol_da": float(pmz_tol_da),
        "n_matched_bags": int(n_matched),
        "ci_cluster": "formula" if has_formula_groups else "precursor_group",
        "n_pairs": int(n_pairs),
        "ll_phys": phys_rep,
        "ll_total": tot_rep,
        "decoy_abs_penalty_npred_spearman": round(float(np.mean(decoy_abs_spearmans)), 4) if decoy_abs_spearmans else 0.0,
        "decoy_abs_penalty_npred_n_bags": len(decoy_abs_spearmans),
        # Top-level summary mirrors ll_phys for backward compatibility
        "overall_auroc": phys_rep["overall_auroc"],
        "per_bag_auroc": phys_rep["per_bag_auroc"],
        "same_formula_auroc": phys_rep["same_formula_auroc"],
    }


@torch.no_grad()
def audit_train_truth_rival_bias(
    joint_model: JointForwardPairformerV33,
    val_bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    train_truth_ik14s: set[str] | frozenset[str],
    *,
    max_bias_nats: float = 0.15,
    batch_size: int = 8,
    score_key: str = "ll_phys",
    score_override: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit owner-disjoint validation for structure-memorization bias on rivals that were training truths.

    For each validation bag containing BOTH same-formula non-truth rivals whose ``ik14 in train_truth_ik14s``
    AND matched same-formula non-truth rivals whose ``ik14 not in train_truth_ik14s``, measures
    ``mean(score[seen_rivals]) - mean(score[unseen_rivals])`` and flags if absolute bias exceeds ``max_bias_nats`` (0.15 nats).
    Fails closed (``status='vacuous', passed=False``) when 0 testable bags exist!
    """
    was_train = joint_model.training
    joint_model.eval()
    B = len(val_bags)
    step = max(1, int(batch_size))
    bag_diffs: list[float] = []
    seen_all: list[float] = []
    unseen_all: list[float] = []
    train_set = {str(x).strip().upper()[:14] for x in train_truth_ik14s if str(x).strip()}

    try:
        for i0 in range(0, B, step):
            i1 = min(B, i0 + step)
            sub_bags = val_bags[i0:i1]
            if score_override is None:
                out = joint_model(sub_bags, ms, spectra, clear_priors=True)
                sc_batch = out[score_key].detach().float().cpu().numpy()
                sf_batch = out["same_formula"].detach().cpu().numpy().astype(bool)
            else:
                sc_batch = None
                sf_batch = None

            for li, bag in enumerate(sub_bags):
                b_eff = truncate_bag_candidates_unbiased(bag, joint_model.joint_cfg.k_total, eval_mode=True)
                if b_eff.cand_ik14 is None:
                    continue
                k_b = min(len(b_eff.cand_mc_rows), len(b_eff.cand_ik14))
                t_i = int(b_eff.target)
                if t_i < 0 or t_i >= k_b:
                    continue
                if score_override is not None:
                    sc = np.asarray(score_override[i0 + li], dtype=np.float64)[:k_b]
                    fids = np.asarray(b_eff.formula_ids, dtype=np.int64)[:k_b]
                    sf_m = fids == fids[t_i]
                else:
                    assert sc_batch is not None and sf_batch is not None
                    sc = sc_batch[li, :k_b].astype(np.float64)
                    sf_m = sf_batch[li, t_i, :k_b]

                seen_sc: list[float] = []
                unseen_sc: list[float] = []
                for c_i in range(k_b):
                    if c_i == t_i or not bool(sf_m[c_i]):
                        continue
                    ik = str(b_eff.cand_ik14[c_i]).strip().upper()[:14]
                    if ik in train_set:
                        seen_sc.append(float(sc[c_i]))
                    else:
                        unseen_sc.append(float(sc[c_i]))
                if seen_sc and unseen_sc:
                    bag_diffs.append(float(np.mean(seen_sc) - np.mean(unseen_sc)))
                    seen_all.extend(seen_sc)
                    unseen_all.extend(unseen_sc)
    finally:
        if was_train:
            joint_model.train()

    if not bag_diffs:
        return {
            "status": "vacuous",
            "passed": False,
            "mean_bag_bias_nats": 0.0,
            "pooled_bias_nats": 0.0,
            "max_bias_threshold_nats": float(max_bias_nats),
            "n_compared_bags": 0,
            "n_seen_rivals": 0,
            "n_unseen_rivals": 0,
        }

    mean_bag_bias = float(np.mean(bag_diffs))
    pooled_bias = float(np.mean(seen_all) - np.mean(unseen_all))
    passed = bool(abs(mean_bag_bias) <= float(max_bias_nats))
    return {
        "status": "ok" if passed else "failed",
        "passed": passed,
        "mean_bag_bias_nats": round(mean_bag_bias, 4),
        "pooled_bias_nats": round(pooled_bias, 4),
        "max_bias_threshold_nats": float(max_bias_nats),
        "n_compared_bags": len(bag_diffs),
        "n_seen_rivals": len(seen_all),
        "n_unseen_rivals": len(unseen_all),
    }


@torch.no_grad()
def evaluate_joint_v33_cleared_prior(
    joint_model: JointForwardPairformerV33,
    val_bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    batch_size: int = 8,
    full_scores_out: dict[str, np.ndarray] | None = None,
    prefetch: ValidationPrefetch | None = None,
) -> dict[str, Any]:
    """Score a validation roster and optionally retain scores for the panel and rival audit.

    The exported matrices follow eval truncation order, zero padded to the widest
    slate in the batch sequence. Use cand_valid before reading a row.

    Clearing priors affects only Stream B in a dual-stream model. All diagnostics
    then share one invocation of Forward and the Pairformer trunk per batch.
    """
    was_train = joint_model.training
    joint_model.eval()
    step = max(1, int(batch_size))
    n = len(val_bags)
    cap = joint_model.joint_cfg.k_total
    width = max((min(len(b.cand_mc_rows), cap) for b in val_bags), default=0)
    pf = joint_model.pairformer
    metrics = {
        "full_total": "ll_total",
        "cleared_prior_total": "cleared_ll_total",
        "stream_a_phys": "ll_phys",
        "forward_live": "ll_fwd",
    }
    fields = list(metrics.values())
    if full_scores_out is not None:
        fields.append("delta_ctx")
        if pf.cfg.context_mode == "context_in_trunk":
            fields.append("cleared_ll_phys")
    scores = {k: np.zeros((n, width), dtype=np.float32) for k in fields}
    cv = np.zeros((n, width), dtype=bool)
    # The diagnostic only needs same-formula status relative to the truth.
    sf = np.zeros_like(cv)
    tgt = np.full(n, -1, dtype=np.int64)
    outside = np.full(n, np.nan, dtype=np.float32) if joint_model.joint_cfg.w_outside else None
    decoy_abs_spearmans: list[float] = []
    try:
        for start, sub, host in _validation_batches(joint_model, val_bags, ms, spectra, step, prefetch):
            rows = slice(start, min(start + step, n))
            full = joint_model(sub, ms, spectra, clear_priors=False, return_debug=True, prepacked_all=host)
            _collect_decoy_abs_penalty_spearman(full, decoy_abs_spearmans)
            if pf.cfg.context_mode == "dual_stream":
                cleared = pf.forward_stream_b_from_oof(
                    full["ll_phys"],
                    full.get("ctx_feat"),
                    full["cand_valid"],
                    full["same_formula"],
                    full["bag_unexp_summary"],
                    full["precursor_survival"],
                    clear_priors=True,
                )
            elif pf.cfg.context_mode == "context_in_trunk":
                cleared = joint_model(sub, ms, spectra, clear_priors=True, prepacked_all=host)
            else:  # posthoc_pi_only does not read context
                cleared = full
            del host

            w = full["cand_valid"].shape[1]
            target = full["target"]
            batch_rows = torch.arange(len(sub), device=target.device)
            sf_row = full["same_formula"][batch_rows, target.clamp_min(0)]
            sf[rows, :w] = sf_row.cpu().numpy()
            cv[rows, :w] = full["cand_valid"].cpu().numpy()
            tgt[rows] = target.cpu().numpy()
            if outside is not None:
                outside[rows] = full["outside_logit"].float().cpu().numpy()
            values = [
                cleared[k.removeprefix("cleared_")] if k.startswith("cleared_") else full[k]
                for k in fields
            ]
            for k, values_cpu in zip(fields, torch.stack(values).float().cpu().numpy(), strict=True):
                scores[k][rows, :w] = values_cpu
    finally:
        joint_model.train(was_train)

    if full_scores_out is not None:
        full_scores_out.update(scores)
        full_scores_out["cand_valid"] = cv
        full_scores_out["cleared_ll_phys"] = scores.get("cleared_ll_phys", scores["ll_phys"])
    report = {
        **{name: _eval_ranking_metrics(scores[k], cv, sf, tgt) for name, k in metrics.items()},
        "decoy_abs_penalty_npred_spearman": (
            round(float(np.mean(decoy_abs_spearmans)), 4) if decoy_abs_spearmans else 0.0
        ),
    }
    if outside is not None and n:
        from casmi.v33.outside import outside_metrics

        report["outside"] = outside_metrics(outside, tgt)
        if full_scores_out is not None:
            full_scores_out["outside_logit"] = outside
    return report


def audit_hybrid_vs_full_gradient_parity(
    joint_model: JointForwardPairformerV33,
    bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    *,
    max_bags: int = 16,
    max_k_total: int | None = None,
    is_c3_col_idx: int | None = None,
    use_bf16: bool = False,
    seed: int = 1337,
) -> dict[str, Any]:
    """Compare hybrid ``K_grad`` gradients against exact all-candidate gradients at identical weights.

    Measures:
      1. Parameter-group gradient cosine similarity and relative L2 error
         (Forward GNN, Forward heads, Forward total, Pairformer).
      2. Candidate-level missed gradient mass ``|dL/d(ll_fwd_c)|`` falling outside ``K_grad``,
         and the share of that missed gradient sitting on generated (``is_c3``) rivals.
      3. Fraction of top-8 non-truth rivals by final score excluded from ``K_grad``.
    """
    was_train = joint_model.training
    orig_cfg = joint_model.joint_cfg
    orig_k_grad = int(orig_cfg.k_grad)
    orig_k_total = int(orig_cfg.k_total)
    eff_k_total = orig_k_total if max_k_total is None else min(orig_k_total, max(2, int(max_k_total)))
    dev = next(joint_model.parameters()).device

    # The audit compares gradients of the *same supervised problem*. Sample
    # negatives once, keeping the truth at a random position. Sharing a seed
    # alone fails because only the hybrid path draws K_grad indices.
    rng = np.random.default_rng(seed)
    use_bags = []
    for bag in bags:
        n = len(bag.cand_mc_rows)
        if min(n, eff_k_total) < 2 or not 0 <= bag.target < n:
            continue
        if n > eff_k_total:
            keep = rng.permutation(n)[:eff_k_total]
            if bag.target not in keep:
                keep[rng.integers(eff_k_total)] = bag.target
            bag = take_bag_candidates(bag, keep)
        use_bags.append(bag)
        if len(use_bags) >= max_bags:
            break
    if not use_bags:
        return {"n_bags": 0, "skipped": True}

    gnn_names: set[str] = set()
    fwd_head_names: set[str] = set()
    pf_names: set[str] = set()
    for n, p in joint_model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("forward_model."):
            sub = n[len("forward_model.") :]
            if is_forward_gnn_param(sub):
                gnn_names.add(n)
            else:
                fwd_head_names.add(n)
        else:
            pf_names.add(n)

    def _run_mode(full_grad: bool):
        cand_grads = []
        k_masks = []
        scores = []
        gen = torch.Generator().manual_seed(seed)
        torch.default_generator.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.default_generators[dev.index].manual_seed(seed)
        joint_model.train()
        joint_model.zero_grad(set_to_none=True)
        for bag in use_bags:
            k_b = len(bag.cand_mc_rows)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                out = joint_model(
                    [bag],
                    ms,
                    spectra,
                    k_grad_override=k_b if full_grad else min(orig_k_grad, k_b),
                    clear_priors=False,
                    generator=gen,
                )
                ll_fwd_t = out["ll_fwd"]
                if full_grad and ll_fwd_t.requires_grad:
                    ll_fwd_t.retain_grad()
                loss, _ = joint_v33_loss(
                    out,
                    w_phys=orig_cfg.w_phys,
                    w_sf=orig_cfg.w_sf,
                    w_aux_nll=orig_cfg.w_aux_nll,
                    w_occ_bce=orig_cfg.w_occ_bce,
                    w_outside=orig_cfg.w_outside,
                    w_l2sp=0.0,
                    residual_l2=orig_cfg.residual_l2,
                    temperature=orig_cfg.temperature,
                )
            (loss / len(use_bags)).backward()
            if full_grad:
                if ll_fwd_t.grad is not None:
                    cand_grads.append(ll_fwd_t.grad[0].detach().float().abs().cpu().numpy())
                else:
                    cand_grads.append(np.zeros(k_b, dtype=np.float32))
            else:
                k_masks.append(out["is_in_k_grad"][0].detach().cpu().numpy().astype(bool))
            scores.append(out["ll_total"][0].detach().float().cpu().numpy())

        # Autograd has already accumulated the group gradient on device.
        # Detach before zero_grad(set_to_none=True) and reduce in place on device.
        grads = {n: p.grad.detach() for n, p in joint_model.named_parameters() if p.grad is not None}
        return grads, cand_grads, k_masks, scores

    devices = [dev.index] if dev.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            g_full, cand_g_full, _, ll_full = _run_mode(full_grad=True)
            g_hyb, _, k_masks_hyb, ll_hyb = _run_mode(full_grad=False)
    finally:
        joint_model.zero_grad(set_to_none=True)
        joint_model.train(was_train)

    def _group_stats(names: set[str]) -> dict[str, float]:
        terms = []
        for n in sorted(names):
            gf = g_full.get(n)
            gh = g_hyb.get(n)
            if gf is None and gh is None:
                continue
            if gf is None:
                gf = torch.zeros_like(gh)
            if gh is None:
                gh = torch.zeros_like(gf)
            terms.append(torch.stack(((gf * gh).sum(), gf.square().sum(), gh.square().sum(), (gf - gh).square().sum())))
        dot, n_full_sq, n_hyb_sq, diff_sq = torch.stack(terms).sum(0).tolist() if terms else (0.0,) * 4
        nf, nh = math.sqrt(n_full_sq), math.sqrt(n_hyb_sq)
        cos = dot / (nf * nh) if nf > 0 and nh > 0 else float("nan")
        rel = math.sqrt(diff_sq) / nf if nf > 0 else float("nan")
        return {"cosine": cos, "rel_l2_err": rel, "full_norm": nf, "hybrid_norm": nh}

    fwd_gnn = _group_stats(gnn_names)
    fwd_head = _group_stats(fwd_head_names)

    tot_cand_g = 0.0
    missed_cand_g = 0.0
    missed_c3_g = 0.0
    tot_c3_g = 0.0
    top8_rivals_total = 0
    top8_rivals_missed = 0
    top8_c3_rivals_total = 0
    top8_c3_rivals_missed = 0
    for bag, cg, km, llf in zip(use_bags, cand_g_full, k_masks_hyb, ll_full, strict=True):
        k_b = int(cg.shape[0])
        tot_cand_g += float(np.sum(cg))
        miss = ~km
        missed_cand_g += float(np.sum(cg[miss]))
        is_c3 = np.zeros(k_b, dtype=bool)
        if bag.is_gen is not None:
            is_c3 = np.asarray(bag.is_gen, dtype=bool)
        elif is_c3_col_idx is not None and bag.ctx_feat is not None:
            ctx = np.asarray(bag.ctx_feat, dtype=np.float32)[:k_b]
            if 0 <= int(is_c3_col_idx) < ctx.shape[-1]:
                is_c3 = ctx[:, int(is_c3_col_idx)] > 0.5
        tot_c3_g += float(np.sum(cg[is_c3]))
        missed_c3_g += float(np.sum(cg[miss & is_c3]))
        tgt = int(bag.target)
        rival_idx = np.array([i for i in range(k_b) if i != tgt], dtype=np.int64)
        if rival_idx.size > 0:
            order = rival_idx[np.argsort(-llf[rival_idx], kind="mergesort")][:8]
            top8_rivals_total += int(order.size)
            top8_rivals_missed += int(np.sum(miss[order]))
            c3_ord = order[is_c3[order]]
            top8_c3_rivals_total += int(c3_ord.size)
            top8_c3_rivals_missed += int(np.sum(miss[c3_ord]))

    return {
        "n_bags": len(use_bags),
        "k_grad": orig_k_grad,
        "eff_k_total": eff_k_total,
        "max_abs_total_diff": max(float(np.abs(a - b).max()) for a, b in zip(ll_full, ll_hyb, strict=True)),
        "top8_score": "ll_total",
        "fwd_gnn": fwd_gnn,
        "fwd_head": fwd_head,
        "fwd_total": _group_stats(gnn_names | fwd_head_names),
        "pairformer": _group_stats(pf_names),
        "missed_ll_fwd_grad_share": float(missed_cand_g / max(tot_cand_g, 1e-12)) if tot_cand_g > 0 else 0.0,
        "missed_grad_c3_share_of_missed": float(missed_c3_g / max(missed_cand_g, 1e-12)) if missed_cand_g > 0 else 0.0,
        "c3_share_of_total_grad": float(tot_c3_g / max(tot_cand_g, 1e-12)) if tot_cand_g > 0 else 0.0,
        "top8_rival_missed_rate": float(top8_rivals_missed / max(top8_rivals_total, 1)),
        "top8_c3_rival_missed_rate": float(top8_c3_rivals_missed / max(top8_c3_rivals_total, 1)) if top8_c3_rivals_total > 0 else float("nan"),
        "top8_c3_rivals_total": int(top8_c3_rivals_total),
    }
