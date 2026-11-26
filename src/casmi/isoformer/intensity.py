"""Exact continuous MS/MS peak-intensity physics and competitor-relative readout for IsoFormer.

Extracts zero-extra-backbone-cost continuous intensity distribution matching directly from
Omni's kinetic `EdgeTable` (`log_share`, `rp.log_mass`) and per-peak Bayes evidence offset
(`log_range - 0.5*log(2*pi*var) - gate`), strictly in float32 (SM75/FP16 safe):

1. Per-peak `(B_q, K, P)` continuous features (injected zero-init into `Stream A` before
   `AxialLayer` + `AxialPeakAtomRefresh`, and aggregated via an intensity-weighted sum
   `sum_p w_p * h_phys(feat)` matching `fwd_readout` / `R_list`'s inductive bias):
   - Pure predicted continuous peak probability `log_p_hat(c, p) = logsumexp_{e->p} log_share(e)`
     (uncontaminated by mass-accuracy `dmz`).
   - Signed continuous log-intensity residual `delta_I = log_p_hat - log(w_scan)` and `|delta_I|`.
   - Exact per-peak Bayes log-odds `d_odds = where(has_grid, lm_grid + offset, -30.0)` and
     continuous posterior explained probability `p_expl = where(has_grid, sigmoid(d_odds), 0.0)`.
   - Continuous competitor density `soft_reach_ctx = mean_{ctx}(p_expl)`, exact tie-safe
     leave-one-out log-odds margin `tanh((d_odds - best_other_d_odds_ctx) / 8)`, signed
     leave-one-out smoking-gun surprise `w_scan * (p_expl - best_other_p_expl_ctx)`, intensity
     margin vs best rival `log_p_hat - max_ctx(log_p_hat)`, and deterministic continuous
     fractional rank `peak_rank_ctx in [0, 1]`.

2. Exact full-spectrum, ALL-scan (`S_all`, computed on `P_inst` BEFORE `PeakBag` `p_max=160`
   truncation and `peak_dropout=0.10`, then gathered via `bag.inst_for_all`) continuous
   distribution matching:
   - Posterior-gated predicted mass `p_hat_eff = p_expl * p_hat_raw` normalized safely against
     multi-peak window double-counting (`p_tot = sum p_hat_eff`, `missing_mass = (1 - p_tot).clamp(min=0)`).
   - Exact per-scan `explained_prob`, `missing_mass`, `bhattacharyya(w, p_hat)`, closed-form
     `jsd_sim(w, p_hat)` (including `0.5 * log(2) * missing_mass`), closed-form `tv_sim(w, p_hat)`,
     and `unexpl_surprise_{sum,max}`.
   - Aggregated over all `S_all` scans (`rho_all`-weighted mean, worst-scan `min` veto, best-scan `max`)
     plus additive-bias-invariant `ll_veto = min_s(ll) - mean_s(ll)` and `ll_spread = max_s(ll) - min_s(ll)`
     (ZERO raw `spec_ll` inside `r_iso`, preserving exact algebraic donor-centring gauge invariance!),
     plus `ctx_mask`-relative gaps into `pooled` and a zero-init C3 delta into `absent_head`.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.forward.peak_mass import PeakMass, retained_peak_mass
from casmi.isoformer.backbone import BackboneOut
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import LOG_SHARE_MIN, Responsibilities

PEAK_PHYS_DIM = 12  # per-peak continuous intensity & competitor-relative features (incl. rank_ctx)
SCAN_DIST_METRICS = 10  # explained, missing, bhatt, jsd, tv, unexpl_sum, unexpl_max, lin_expl, lin_unexpl, lin_bhatt
# Candidate-level continuous distribution features:
#   10 rho-weighted means + 6 worst-scan good mins + 2 worst-scan bad maxes + 4 best-scans
#   + 2 bias-invariant ll contrasts (veto, spread) + 9 ctx-relative gaps = 33
CAND_DIST_DIM = 33
# Query-level C3 absence features (computed over ctx_mask):
#   12 top-weighted core metrics + 5 best-in-ctx (explained, bhatt, jsd, tv, lin_bhatt)
#   + 3 min-in-ctx (missing, unexpl_max, lin_unexpl) = 20
ABSENT_DIST_DIM = 20

_LN2 = math.log(2.0)


@lru_cache
def _dist_columns(device: torch.device) -> tuple[torch.Tensor, ...]:
    # These column orders are independent of the acquisition and candidates.
    groups = ((0, 2, 3, 4, 7, 9), (1, 8), (0, 2, 3, 9), (0, 2, 3, 4, 9), (1, 6, 8))
    return tuple(torch.tensor(group, device=device) for group in groups)


class IntensityPhysicsOut(NamedTuple):
    stream_delta: torch.Tensor  # (B_q, K, P, d_model) zero-init additive residual into Stream A
    pooled_delta: torch.Tensor  # (B_q, K, d_model) zero-init additive residual into pooled (peak_readout + dist)
    absent_delta: torch.Tensor | None  # optional (B_q,) zero-init additive delta on z_absent


def _leave_one_out_max(val: torch.Tensor, in_ctx: torch.Tensor, fill: float = -1e9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact K-equivariant, tie-safe, tail-decoy-immune `(top1, best_other, has_other)` along dim=1."""
    K = val.shape[1]
    masked = torch.where(in_ctx, val, torch.full_like(val, fill))
    top1_val, top1_idx = masked.max(dim=1, keepdim=True)
    is_top1 = (torch.arange(K, device=val.device)[None, :, None] == top1_idx) & in_ctx
    top2_val = torch.where(is_top1, torch.full_like(val, fill), masked).max(dim=1, keepdim=True).values
    best_other = torch.where(is_top1, top2_val, top1_val)
    n_ctx = in_ctx.long().sum(dim=1, keepdim=True)
    has_other = (n_ctx - in_ctx.long()) > 0
    return top1_val, best_other, has_other


def _ctx_fractional_rank(val: torch.Tensor, in_ctx: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Deterministic continuous fractional rank in [0, 1] of `val` among `in_ctx` candidates along dim=1.

    Uses `O(B_q * K * P * log K)` sorting + `searchsorted` (zero `(B, K, K, P)` memory, SM75-safe,
    100% K-equivariant with exact mid-rank tie handling and 100% tail-decoy immunity).
    """
    B_q, K, P = val.shape
    # Work on (B_q * P, K) so torch.searchsorted runs natively on the last dim
    v_bp = val.permute(0, 2, 1).reshape(B_q * P, K).contiguous()
    ctx_bp = in_ctx.permute(0, 2, 1).reshape(B_q * P, K)
    ok_bp = ok.permute(0, 2, 1).reshape(B_q * P, K)
    # Place non-ctx entries at +inf so sorted ctx entries occupy contiguous prefix [0 .. n_ctx - 1]
    ctx_sorted = torch.where(ctx_bp, v_bp, torch.full_like(v_bp, float("inf"))).sort(dim=-1).values.contiguous()
    n_ctx = ctx_bp.sum(dim=-1, keepdim=True).float()  # (B*P, 1)
    # For each candidate (in or out of ctx), count strictly smaller & <= entries in ctx_sorted
    lt = torch.searchsorted(ctx_sorted, v_bp, right=False).float()
    le = torch.searchsorted(ctx_sorted, v_bp, right=True).float()
    # Clamp against n_ctx in case v_bp is +inf (never happens for finite d_odds)
    lt = torch.minimum(lt, n_ctx)
    le = torch.minimum(le, n_ctx)
    # Exclude self when candidate is in ctx (reduces <= count by 1 so mid-rank is in [0, 1])
    le_other = (le - ctx_bp.float()).clamp(min=0.0)
    denom = (n_ctx - ctx_bp.float()).clamp(min=1.0)
    # Higher val -> rank closer to 1.0
    rank = 0.5 * (lt + le_other) / denom
    has_ref = (n_ctx - ctx_bp.float()) > 0
    rank = torch.where(ok_bp & has_ref, rank.clamp(0.0, 1.0), torch.zeros_like(rank))
    return rank.view(B_q, P, K).permute(0, 2, 1)


def compute_inst_peak_arrays(
    bb: BackboneOut, t_live: EdgeTable, rp: Responsibilities
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-instance-peak `(log_p_hat, p_hat_raw, d_odds, p_expl)` `(P_inst,)` in fp32."""
    P_inst = bb.peak_w.shape[0]
    dev = bb.peak_w.device
    has_inst = rp.n_edges > 0

    ls = torch.where(rp.real, t_live.log_share.float(), 0.0).clamp(min=LOG_SHARE_MIN)
    ls_max = torch.full((P_inst + 1,), -torch.inf, device=dev, dtype=torch.float32)
    ls_max = ls_max.scatter_reduce(
        0, rp.dead, torch.where(rp.real, ls.detach(), torch.full_like(ls, -torch.inf)), reduce="amax", include_self=True
    )[:P_inst]
    ls_top = torch.where(has_inst & torch.isfinite(ls_max), ls_max, torch.zeros_like(ls_max)).detach()
    exp_ls = torch.where(rp.real, torch.exp((ls - ls_top[rp.peak]).clamp(max=0.0)), 0.0)
    sum_exp = segment_pool(exp_ls[:, None], rp.dead, P_inst, presorted=True)[:, 0]
    log_p_hat = torch.where(has_inst, torch.log(sum_exp.clamp(min=1e-30)) + ls_top, -30.0)
    p_hat_raw = torch.where(has_inst, torch.exp(log_p_hat.clamp(min=-30.0, max=0.0)), 0.0)

    if bb.peak_evidence_offset is not None:
        pu = bb.peak_u.clamp(0, bb.peak_evidence_offset.shape[0] - 1)
        # Every candidate reuses the same measured peaks. A row gather
        # reduces those candidate adjoints without contending on peak rows.
        offset_inst = gather(bb.peak_evidence_offset.float(), pu)
        d_odds = torch.where(has_inst, rp.log_mass.float() + offset_inst, -30.0)
    else:
        # Fallback when synthetic unit tests omit peak_evidence_offset: use gate-relative log_mass
        pu = bb.peak_u.clamp(0, bb.gate.shape[0] - 1)
        d_odds = torch.where(has_inst, rp.log_mass.float() - gather(bb.gate.float(), pu), -30.0)
    d_odds = d_odds.clamp(-30.0, 30.0)
    p_expl = torch.where(has_inst, torch.sigmoid(d_odds), 0.0)
    return log_p_hat, p_hat_raw, d_odds, p_expl


def compute_conserved_peak_mass(bb: BackboneOut, t_live: EdgeTable) -> PeakMass | None:
    """Compute exact isotope-item conserved projected peak mass & linear JSD (`casmi.forward.peak_mass`)."""
    if bb.peak_mz is None:
        return None
    spec_valid = (
        bb.spec_valid.bool()
        if bb.spec_valid is not None
        else bb.u_valid[bb.inst_spec.clamp(0, bb.u_valid.shape[0] - 1)]
    )
    safe_pk = t_live.peak.long().clamp(0, max(bb.peak_spec.shape[0] - 1, 0))
    inst_e = bb.peak_spec[safe_pk].long()
    # Exact 63-bit injective (instance, table_row, col, iso) isotope-item identity
    item_id = (
        (((inst_e << 28) | (t_live.table_row.long() & 0xFFFFFFF)) << 8)
        | ((t_live.col.long() & 0x3F) << 2)
        | (t_live.iso.long() & 0x3)
    )
    return retained_peak_mass(
        item_id,
        t_live.peak,
        t_live.log_share,
        t_live.dmz,
        t_live.n,
        bb.peak_mz,
        bb.peak_spec,
        spec_valid,
        bb.peak_w,
    )


def compute_scan_distribution_stats(
    bb: BackboneOut,
    p_hat_raw_inst: torch.Tensor,
    p_expl_inst: torch.Tensor,
    inst_for_all: torch.Tensor | None,
    all_scan_valid: torch.Tensor,
    all_scan_ll: torch.Tensor,
    rho_all: torch.Tensor,
    cand_valid: torch.Tensor,
    ctx_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-spectrum, ALL-scan continuous distribution matching on `P_inst` in fp32.

    Returns:
        cand_dist: `(B_q, K, CAND_DIST_DIM)` float32 (zero raw `spec_ll`, exact donor-centring invariant)
        scan_summary_ctx: `(B_q, K, 9)` float32 per-candidate core metrics for `absent_head` top-weighting
    """
    B_q, K, S_all = all_scan_ll.shape
    dev = all_scan_ll.device
    S_inst = bb.spec_ll.shape[0]
    p_spec = bb.peak_spec.long()
    # Native expanded batches group peaks by instance and put padding last.
    # Synthetic or legacy callers may supply an unordered peak layout.
    presorted = bb.instance_ordered_peaks
    valid_p = (p_spec >= 0) & (p_spec < S_inst)
    p_spec_safe = torch.where(valid_p, p_spec, S_inst)
    w_p = torch.where(valid_p, bb.peak_w.float().clamp(min=0.0), 0.0)

    # Posterior-gated predicted mass per peak (blocks 25-ppm garbage edges from faking spectral overlap)
    p_hat_eff = torch.where(valid_p, p_expl_inst * p_hat_raw_inst, 0.0)
    # Pass 1: total matched predicted mass & observed weight sum per instance (handles multi-peak double-counting)
    sums1 = segment_pool(torch.stack([p_hat_eff, w_p], dim=-1), p_spec_safe, S_inst, presorted=presorted)
    p_tot = sums1[:, 0]
    w_tot = sums1[:, 1].clamp(min=1e-8)
    missing_mass = (1.0 - p_tot).clamp(0.0, 1.0)
    p_den = p_tot.clamp(min=1.0)
    spec_idx = p_spec.clamp(0, S_inst - 1)
    normalizers = torch.stack((p_den, w_tot, 1.0 - missing_mass), dim=-1)
    p_den_peak, w_den_peak, p_lin_scale = gather(normalizers, spec_idx, presorted=presorted).unbind(-1)
    p_hat_n = p_hat_eff / p_den_peak
    w_n = w_p / w_den_peak

    # Exact linear I^1.0 weights (since bb.peak_w is I^0.5, squaring recovers exact I^1.0 base-peak weighting!)
    w_sq = w_n.square()
    p_sq = p_hat_n.square()
    sq_sums = segment_pool(torch.stack([w_sq, p_sq], dim=-1), p_spec_safe, S_inst, presorted=presorted)
    w_sq_den, p_sq_den = gather(sq_sums.clamp(min=1e-12), spec_idx, presorted=presorted).unbind(-1)
    w_lin = w_sq / w_sq_den
    p_lin = (p_sq / p_sq_den) * p_lin_scale

    # Pass 2: exact continuous distribution similarity metrics per (candidate, scan) instance
    eps = 1e-8
    m_p = 0.5 * (w_n + p_hat_n)
    jsd_term = 0.5 * (
        torch.where(w_n > 0, w_n * torch.log((w_n + eps) / (m_p + eps)), 0.0)
        + torch.where(p_hat_n > 0, p_hat_n * torch.log((p_hat_n + eps) / (m_p + eps)), 0.0)
    )
    bhatt_term = torch.sqrt((w_n * p_hat_n).clamp(min=0.0))
    l1_term = (w_n - p_hat_n).abs()
    expl_term = w_n * p_expl_inst
    unexpl_term = w_n * (1.0 - p_expl_inst)
    lin_expl_term = w_lin * p_expl_inst
    lin_unexpl_term = w_lin * (1.0 - p_expl_inst)
    lin_bhatt_term = torch.sqrt((w_lin * p_lin).clamp(min=0.0))

    sums2 = segment_pool(
        torch.stack(
            [expl_term, bhatt_term, jsd_term, l1_term, unexpl_term, lin_expl_term, lin_unexpl_term, lin_bhatt_term],
            dim=-1,
        ),
        p_spec_safe,
        S_inst,
        presorted=presorted,
    )  # (S_inst, 8)
    explained_prob = sums2[:, 0].clamp(0.0, 1.0)
    bhattacharyya = sums2[:, 1].clamp(0.0, 1.0)
    jsd_full = (sums2[:, 2] + 0.5 * _LN2 * missing_mass).clamp(0.0, _LN2)
    jsd_sim = (1.0 - jsd_full / _LN2).clamp(0.0, 1.0)
    tv_sim = (1.0 - 0.5 * (sums2[:, 3] + missing_mass)).clamp(0.0, 1.0)
    unexpl_sum = sums2[:, 4].clamp(0.0, 1.0)
    lin_expl = sums2[:, 5].clamp(0.0, 1.0)
    lin_unexpl = sums2[:, 6].clamp(0.0, 1.0)
    lin_bhatt = sums2[:, 7].clamp(0.0, 1.0)

    unexpl_max = torch.zeros(S_inst + 1, device=dev, dtype=torch.float32)
    unexpl_max = unexpl_max.scatter_reduce(0, p_spec_safe, unexpl_term, reduce="amax", include_self=True)[:S_inst]

    inst_metrics = torch.stack(
        [
            explained_prob, missing_mass, bhattacharyya, jsd_sim, tv_sim, unexpl_sum, unexpl_max,
            lin_expl, lin_unexpl, lin_bhatt,
        ],
        dim=-1,
    )  # (S_inst, 10)

    if inst_for_all is not None:
        has_scan = (inst_for_all >= 0) & (inst_for_all < S_inst) & all_scan_valid[:, None, :] & cand_valid[:, :, None]
        idx_safe = inst_for_all.clamp(0, S_inst - 1)
        scan_m = gather(inst_metrics, idx_safe.flatten()).view(B_q, K, S_all, SCAN_DIST_METRICS)
        scan_m = scan_m * has_scan[..., None].float()
    else:
        has_scan = all_scan_valid[:, None, :] & cand_valid[:, :, None]
        scan_m = torch.zeros((B_q, K, S_all, SCAN_DIST_METRICS), device=dev, dtype=torch.float32)

    # Rho-weighted mean across ALL scans of the query (exact scan-weighting alignment with ll_weighted!)
    rw = rho_all[:, None, :].float() * has_scan.float()  # (B_q, K, S_all)
    rw_sum = rw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    rw_norm = rw / rw_sum
    m_mean = (rw_norm[..., None] * scan_m).sum(dim=2)  # (B_q, K, 10)

    has_any_s = has_scan.any(dim=-1)  # (B_q, K)
    # Worst-scan vetoes: min of (explained, bhatt, jsd_sim, tv_sim, lin_expl, lin_bhatt), max of (missing_mass, lin_unexpl)
    good_idx, bad_idx, best_idx, _, _ = _dist_columns(dev)
    m_good = scan_m.index_select(-1, good_idx)
    good_min = torch.where(has_scan[..., None], m_good, torch.ones_like(m_good)).amin(dim=2) * has_any_s[..., None].float()
    m_bad = scan_m.index_select(-1, bad_idx)
    bad_max = torch.where(has_scan[..., None], m_bad, torch.zeros_like(m_bad)).amax(dim=2) * has_any_s[..., None].float()
    # Best-scan highs: max of (explained, bhatt, jsd_sim, lin_bhatt)
    m_best = scan_m.index_select(-1, best_idx)
    good_max = torch.where(has_scan[..., None], m_best, torch.zeros_like(m_best)).amax(dim=2) * has_any_s[..., None].float()

    # Additive-bias-invariant intra-candidate scan LL contrasts (100% invariant to any scan-independent b(c)!)
    ll_f = all_scan_ll.float()
    ll_mean = (rw_norm * ll_f).sum(dim=-1)
    ll_min = torch.where(has_scan, ll_f, torch.full_like(ll_f, 1e9)).amin(dim=-1)
    ll_max = torch.where(has_scan, ll_f, torch.full_like(ll_f, -1e9)).amax(dim=-1)
    has_multi = has_scan.sum(dim=-1) >= 2
    ll_veto = torch.where(has_multi, (ll_min - ll_mean).clamp(-50.0, 0.0) / 10.0, 0.0)
    ll_spread = torch.where(has_multi, (ll_max - ll_min).clamp(0.0, 50.0) / 10.0, 0.0)

    # Context-relative gaps strictly over `ctx_mask` (K-equivariant, tail-decoy immune!)
    ctx_ok = ctx_mask & cand_valid & has_any_s
    has_ctx = ctx_ok.any(dim=1, keepdim=True)
    gap_src = torch.stack(
        [
            m_mean[..., 0],   # explained_prob (I^0.5)
            -m_mean[..., 1],  # -missing_mass
            m_mean[..., 2],   # bhattacharyya (I^0.5)
            m_mean[..., 3],   # jsd_sim
            m_mean[..., 4],   # tv_sim
            m_mean[..., 7],   # lin_expl (I^1.0)
            m_mean[..., 9],   # lin_bhatt (I^1.0)
            good_min[..., 1], # worst-scan bhattacharyya
            ll_veto,          # worst-scan ll veto
        ],
        dim=-1,
    )  # (B_q, K, 9)
    ctx_best = torch.where(ctx_ok[..., None], gap_src, torch.full_like(gap_src, -1e9)).amax(dim=1, keepdim=True)
    ctx_gaps = torch.where((cand_valid & has_any_s)[..., None] & has_ctx[..., None], (gap_src - ctx_best).clamp(-5.0, 5.0), 0.0)

    cand_dist = torch.cat(
        [m_mean, good_min, bad_max, good_max, ll_veto[..., None], ll_spread[..., None], ctx_gaps],
        dim=-1,
    ) * cand_valid[..., None].float()  # (B_q, K, 33)
    core_for_absent = torch.cat([m_mean, ll_veto[..., None], ll_spread[..., None]], dim=-1) * cand_valid[..., None].float()  # (B_q, K, 12)
    return cand_dist, core_for_absent


def compute_peak_physics_features(
    log_p_hat_inst: torch.Tensor,
    d_odds_inst: torch.Tensor,
    p_expl_inst: torch.Tensor,
    inst_peak: torch.Tensor,
    bag_w: torch.Tensor,
    bag_scan_idx: torch.Tensor,
    n_scans_bag: int,
    has_grid: torch.Tensor,
    ok: torch.Tensor,
    ctx_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute `(B_q, K, P, PEAK_PHYS_DIM)` exact continuous intensity & competitor features in fp32."""
    B_q, K, P = inst_peak.shape
    P_inst = log_p_hat_inst.shape[0]
    ip_safe = torch.where(ok, inst_peak.clamp(0, P_inst - 1), 0)

    values = torch.stack((log_p_hat_inst, d_odds_inst, p_expl_inst), dim=-1)
    log_p_hat, d_odds, p_expl = gather(values, ip_safe.flatten()).view(B_q, K, P, 3).unbind(-1)
    log_p_hat = torch.where(has_grid, log_p_hat, -30.0)
    d_odds = torch.where(has_grid, d_odds, -30.0)
    p_expl = torch.where(has_grid, p_expl, 0.0)

    # Normalize bag peak weights within each scan slot so delta_I compares matching distributions
    s_oh = F.one_hot(bag_scan_idx.clamp(0, max(n_scans_bag - 1, 0)), max(n_scans_bag, 1)).float()  # (B_q, P, S_bag)
    w_b = bag_w.float().clamp(min=0.0)
    scan_w_sum = (w_b[..., None] * s_oh).sum(dim=1, keepdim=True).clamp(min=1e-8)  # (B_q, 1, S_bag)
    w_scan = (w_b / (scan_w_sum * s_oh).sum(dim=-1).clamp(min=1e-8))[:, None, :].expand(B_q, K, P)
    log_w_scan = torch.log(w_scan.clamp(min=1e-8))

    delta_i = torch.where(has_grid, (log_p_hat - log_w_scan).clamp(-10.0, 10.0) / 5.0, 0.0)
    abs_delta_i = delta_i.abs()
    unexpl_surp = torch.where(ok, w_scan * (1.0 - p_expl), 0.0)

    # Context-relative continuous competitor features strictly over `ctx_mask & ok`
    in_ctx = ctx_mask[:, :, None] & ok
    n_ctx = in_ctx.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    soft_reach = (p_expl * in_ctx.float()).sum(dim=1, keepdim=True) / n_ctx  # (B_q, 1, P)

    best_d, best_other_d, has_other = _leave_one_out_max(d_odds, in_ctx, fill=-30.0)
    rel_best_d = torch.where(ok & (in_ctx.any(dim=1, keepdim=True)), torch.tanh((d_odds - best_d) / 8.0), 0.0)
    rel_other_d = torch.where(ok & has_other, torch.tanh((d_odds - best_other_d) / 8.0), 0.0)

    _, best_other_pe, _ = _leave_one_out_max(p_expl, in_ctx, fill=0.0)
    # Signed leave-one-out smoking-gun surprise: +w if unique explainer, -w if rival explains and c misses!
    comp_surp = torch.where(ok & has_other, w_scan * (p_expl - best_other_pe), 0.0)

    in_ctx_hit = in_ctx & has_grid
    best_lph = torch.where(in_ctx_hit, log_p_hat, torch.full_like(log_p_hat, -30.0)).amax(dim=1, keepdim=True)
    has_ctx_hit = in_ctx_hit.any(dim=1, keepdim=True)
    lph_rel = torch.where(has_grid & has_ctx_hit, (log_p_hat - best_lph).clamp(-10.0, 10.0) / 5.0, 0.0)

    rank_ctx = _ctx_fractional_rank(d_odds, in_ctx, ok)

    feats = torch.stack(
        [
            torch.where(has_grid, log_p_hat.clamp(-20.0, 0.0) / 10.0, 0.0),
            delta_i,
            abs_delta_i,
            torch.where(ok, torch.tanh(d_odds / 8.0), 0.0),
            p_expl,
            unexpl_surp,
            soft_reach.expand_as(p_expl),
            rel_best_d,
            rel_other_d,
            comp_surp,
            lph_rel,
        ],
        dim=-1,
    )
    return torch.cat([feats, rank_ctx[..., None]], dim=-1) * ok[..., None].float()


class IntensityPhysics(nn.Module):
    """Zero-init continuous MS2 intensity physics & `fwd_readout`-style intensity-weighted peak readout."""

    def __init__(self, d_model: int, d_hidden: int = 64, *, use_absent: bool = True):
        super().__init__()
        self.d_model = d_model
        # 1. Per-peak injection into Stream A (before AxialLayer & AxialPeakAtomRefresh), zero-init
        self.peak_to_stream = nn.Sequential(
            nn.Linear(PEAK_PHYS_DIM, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model, bias=False),
        )
        nn.init.zeros_(self.peak_to_stream[-1].weight)

        # 2. Dual-scale (I^0.5 + I^1.0) intensity-weighted additive peak readout (`fwd_readout` / `R_list` bias)
        self.peak_readout = nn.Sequential(
            nn.Linear(PEAK_PHYS_DIM, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
        )
        self.peak_readout_proj = nn.Linear(2 * d_hidden, d_model, bias=False)
        nn.init.zeros_(self.peak_readout_proj.weight)

        # 3. Full-spectrum ALL-scan continuous distribution projection into `pooled`, zero-init
        self.cand_dist_proj = nn.Sequential(
            nn.Linear(CAND_DIST_DIM, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model, bias=False),
        )
        nn.init.zeros_(self.cand_dist_proj[-1].weight)

        # 4. Pure-spectral direct logit `s_int` (zero tok_h/glob/formula-prior features!) + zero-init scalar gate
        # Breaks frozen-Omni 93.7% in-sample gradient starvation via decoupled-temperature `intensity_aux_loss`.
        self.direct_int_head = nn.Sequential(
            nn.Linear(2 * d_hidden + CAND_DIST_DIM, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.direct_int_scale = nn.Parameter(torch.zeros(()))
        self.direct_int_scale.scalar = True
        self.log_tau_int = nn.Parameter(torch.zeros(()))
        self.log_tau_int.scalar = True

        # 5. Zero-init C3 absence delta from full-spectrum continuous distribution matching
        self.absent_dist_head = (
            nn.Sequential(nn.Linear(ABSENT_DIST_DIM, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1))
            if use_absent
            else None
        )
        if self.absent_dist_head is not None:
            nn.init.zeros_(self.absent_dist_head[-1].weight)
            nn.init.zeros_(self.absent_dist_head[-1].bias)

        outs: list[nn.Linear] = [self.peak_to_stream[-1], self.peak_readout_proj, self.cand_dist_proj[-1]]
        if self.absent_dist_head is not None:
            outs.append(self.absent_dist_head[-1])
        self.output_layers: tuple[nn.Linear, ...] = tuple(outs)

    def stream_features(
        self,
        bb: BackboneOut,
        t_live: EdgeTable,
        rp: Responsibilities,
        inst_peak: torch.Tensor,
        bag_w: torch.Tensor,
        bag_scan_idx: torch.Tensor,
        n_scans_bag: int,
        has_grid: torch.Tensor,
        ok: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute per-peak `stream_delta (B, K, P, d)` and `peak_readout_core (B, K, 2*d_h)` plus `P_inst` arrays."""
        dev = bag_w.device
        with torch.autocast(dev.type, enabled=False):
            log_p_hat_inst, p_hat_raw_inst, d_odds_inst, p_expl_inst = compute_inst_peak_arrays(bb, t_live, rp)
            peak_phys = compute_peak_physics_features(
                log_p_hat_inst, d_odds_inst, p_expl_inst, inst_peak, bag_w, bag_scan_idx,
                n_scans_bag, has_grid, ok, ctx_mask,
            )
            stream_delta = self.peak_to_stream(peak_phys) * ok[..., None].float()
            # Dual-scale intensity-weighted sums over bag peaks: I^0.5 (`w_norm`) + I^1.0 (`w_lin_norm`)
            h_pk = self.peak_readout(peak_phys)  # (B, K, P, d_hidden)
            w_ok = bag_w.float()[:, None, :] * ok.float()
            w_norm = w_ok / w_ok.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            w_sq = w_ok.square()
            w_lin_norm = w_sq / w_sq.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            peak_core = torch.cat(
                [(w_norm[..., None] * h_pk).sum(dim=2), (w_lin_norm[..., None] * h_pk).sum(dim=2)],
                dim=-1,
            )  # (B, K, 2 * d_hidden)
        return stream_delta, peak_core, (log_p_hat_inst, p_hat_raw_inst, p_expl_inst)

    def readout_features(
        self,
        bb: BackboneOut,
        inst_arrays: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        peak_readout_core: torch.Tensor,
        inst_for_all: torch.Tensor | None,
        all_scan_valid: torch.Tensor,
        all_scan_ll: torch.Tensor,
        rho_all: torch.Tensor,
        cand_valid: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(pooled_delta, core_for_absent, s_int, r_int)` in fp32."""
        dev = all_scan_ll.device
        _log_p_hat_inst, p_hat_raw_inst, p_expl_inst = inst_arrays
        with torch.autocast(dev.type, enabled=False):
            cand_dist, core_for_absent = compute_scan_distribution_stats(
                bb, p_hat_raw_inst, p_expl_inst, inst_for_all, all_scan_valid, all_scan_ll,
                rho_all, cand_valid, ctx_mask,
            )
            cv_f = cand_valid.float()
            pooled_delta = (self.peak_readout_proj(peak_readout_core) + self.cand_dist_proj(cand_dist)) * cv_f[..., None]
            s_int = self.direct_int_head(torch.cat([peak_readout_core, cand_dist], dim=-1)).squeeze(-1) * cv_f
            # 5x multiplier lets AdamW (3e-4) smoothly open r_int to ±1-2 nats inside fast <=15m fits while keeping step-0 = 0!
            r_int = (5.0 * self.direct_int_scale.float() * s_int) * cv_f
        return pooled_delta, core_for_absent, s_int, r_int

    def absent_delta(
        self, core_for_absent: torch.Tensor, p_ctx: torch.Tensor, ref: torch.Tensor
    ) -> torch.Tensor | None:
        """Compute zero-init C3 absence logit delta `(B_q,)` from full-spectrum distribution fit."""
        if self.absent_dist_head is None:
            return None
        with torch.autocast(core_for_absent.device.type, enabled=False):
            top_core = (p_ctx[..., None] * core_for_absent).sum(dim=1)  # (B_q, 12)
            _, _, _, good, bad = _dist_columns(core_for_absent.device)
            good5 = core_for_absent.index_select(-1, good)  # explained, bhatt, jsd_sim, tv_sim, lin_bhatt
            best5 = torch.where(ref[..., None], good5, torch.zeros_like(good5)).amax(dim=1)  # (B_q, 5)
            bad3 = core_for_absent.index_select(-1, bad)  # missing_mass, unexpl_max, lin_unexpl
            min3 = torch.where(ref[..., None], bad3, torch.ones_like(bad3)).amin(dim=1)  # (B_q, 3)
            abs_in = torch.cat([top_core, best5, min3], dim=-1)  # (B_q, 20)
            has_any = ref.any(dim=1)
            return torch.where(has_any, self.absent_dist_head(abs_in).squeeze(-1), torch.zeros(core_for_absent.shape[0], device=core_for_absent.device))


def truth_instance_mask(
    inst_for_all: torch.Tensor | None,
    all_scan_valid: torch.Tensor,
    truth_idx: torch.Tensor,
    bag_has_truth: torch.Tensor,
    n_inst: int,
) -> torch.Tensor:
    """Build `(S_inst,)` bool mask marking all valid `(truth_mol, scan)` instances in the batch (zero host syncs)."""
    dev = all_scan_valid.device
    if inst_for_all is None or n_inst <= 0:
        return torch.zeros((max(n_inst, 0),), device=dev, dtype=torch.bool)
    B_q, K, S_all = inst_for_all.shape
    has_t = bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < K)
    t_idx = truth_idx.clamp(0, K - 1)[:, None, None].expand(B_q, 1, S_all)
    t_inst = inst_for_all.gather(1, t_idx).squeeze(1)  # (B_q, S_all)
    live = has_t[:, None] & all_scan_valid.bool() & (t_inst >= 0) & (t_inst < n_inst)
    # Use int8 amax scatter_reduce (padded entries map to sentinel index n_inst, NEVER overwriting live instance 0!)
    idx = torch.where(live, t_inst, n_inst).reshape(-1)
    buf = torch.zeros((n_inst + 1,), device=dev, dtype=torch.int8)
    buf.scatter_reduce_(0, idx, live.to(torch.int8).reshape(-1), reduce="amax", include_self=True)
    return buf[:n_inst].bool()


def generative_bilateral_loss(
    bb: BackboneOut,
    log_p_hat_inst: torch.Tensor,
    p_hat_raw_inst: torch.Tensor,
    p_expl_inst: torch.Tensor,
    truth_inst_mask: torch.Tensor,
    *,
    lin_int_weight: float = 0.5,
    missing_mass_weight: float = 0.5,
    conserved_pm: PeakMass | None = None,
) -> torch.Tensor:
    """Generative bilateral MS2 peak-intensity anchor `L_gen` on truth instances already inside S2/S3 batches.

    Zero extra forward pass, zero host syncs; anchors end-to-end unfrozen `S + Q + E` strictly onto MS2 physics
    (protecting `perm_mrr25 <= 0.105`) while fixing `PEAK_POWER=0.5` base-peak dilution & false-positive missing peaks:
      1. `L_nll_sqrt`: exact kinetic `-spec_ll` on truth instances (`I^0.5` + mass accuracy + noise gate).
      2. When `conserved_pm` is supplied (`casmi.forward.peak_mass.retained_peak_mass`), uses exact isotope-item
         conserved linear-intensity JSD (`divergence / ln 2`) + conserved `missing` mass with zero overlapping-peak
         double-counting; otherwise uses `L_lin_int` + `L_miss`.
    """
    dev = bb.spec_ll.device
    with torch.autocast(dev.type, enabled=False):
        t_mask = truth_inst_mask.bool()
        t_f = t_mask.float()
        n_t = t_f.sum()
        denom = n_t.clamp(min=1.0)
        has_any = (n_t > 0).float()

        # 1. Exact kinetic NLL anchor on truth scans
        l_nll = -(bb.spec_ll.float() * t_f).sum() / denom

        if conserved_pm is not None:
            l_jsd = ((conserved_pm.divergence.float() / _LN2) * t_f).sum() / denom
            l_miss = (conserved_pm.missing.float() * t_f).sum() / denom
            return has_any * (l_nll + lin_int_weight * l_jsd + missing_mass_weight * l_miss)

        # 2. Linear I^1.0 cross-entropy + explicit missing-mass FP veto (live grads through `log_p_hat` & `p_hat_raw`)
        S_inst = bb.spec_ll.shape[0]
        p_spec = bb.peak_spec.long()
        valid_p = (p_spec >= 0) & (p_spec < S_inst)
        p_spec_safe = torch.where(valid_p, p_spec, S_inst)
        spec_idx = p_spec.clamp(0, S_inst - 1)
        w_p = torch.where(valid_p, bb.peak_w.detach().float().clamp(min=0.0), 0.0)
        w_sq = w_p.square()
        w_sq_tot = segment_pool(w_sq[:, None], p_spec_safe, S_inst)[:, 0].clamp(min=1e-12)
        w_lin = torch.where(valid_p, w_sq / w_sq_tot[spec_idx], 0.0)

        p_expl_det = torch.where(valid_p, p_expl_inst.detach().float(), 0.0)
        w_expl = w_lin * p_expl_det
        nll_pk = -w_expl * log_p_hat_inst.float().clamp(min=-15.0)
        p_eff = p_expl_det * p_hat_raw_inst.float()

        sums = segment_pool(torch.stack([nll_pk, w_expl, p_eff], dim=-1), p_spec_safe, S_inst)  # (S_inst, 3)
        expl_w_s = sums[:, 1]
        has_expl = t_mask & (expl_w_s >= 0.05)
        n_expl = has_expl.float().sum().clamp(min=1.0)
        l_lin = torch.where(has_expl, sums[:, 0] / expl_w_s.clamp(min=0.05), 0.0).sum() / n_expl

        missing_s = (1.0 - sums[:, 2]).clamp(0.0, 1.0)
        l_miss = (missing_s * t_f).sum() / denom

        return has_any * (l_nll + lin_int_weight * l_lin + missing_mass_weight * l_miss)
