"""SpecDuel: comparative set-arbitrator with absent-peak falsification & WL structural difference attention.

Architecture overview:
  1. ForwardEvidenceExtractor: frozen zero-exposure Forward-v4.0 trunk + lightweight trainable
     zero-init ChemAdapter (fragment embedding + bounded condition-modulated ion logit residual).
     Runs exact Triton match_likelihood(..., per_peak=True, peak_signal=True, edge_table=True)
     and extracts both observed peak evidence and top-N_top predicted-but-ABSENT ions per instance.
  2. ComparativeArbitrator: operates on bag-grouped candidate x scan evidence for arbitrary K >= 2:
     - Observed differential tensor O[p, k] with within-set contrasts (x - mean_k, x - max_k),
       edge-pooled WL structural uniqueness u_obs and fragment embedding e_obs.
     - Comparative Predicted-ABSENT falsification tensor U[g, j, k] using exact 1/mult(j)
       multiplicity-normalized union across finalists (cancelling shared absent peaks while
       isolating candidate-specific falsified peaks), with WL uniqueness u_abs and e_abs.
     - Axial Candidate x (Observed+Absent) layers with strict zero-mean candidate centering.
     - O(G) 2D multi-scan breakdown kinetics (low/mid/high CE regimes) + candidate-symmetric
       scan-reliability gate suppressing dead/ringing scans.
     - Strictly spectrum-gated antisymmetric pairwise arbitrator:
         A(i, j | S) = beta_fwd * (LL_i - LL_j) + (g(i, j, S) - g(j, i, S))
       initialized to exact Forward-v4.0 parity at step 0, with Copeland score s_i = mean_{j!=i} A(i, j).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.e2s.gpumatch import columns, expand, item_mz, segments
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardModel, scatter_lse
from casmi.kernels.gather import gather as safe_gather
from casmi.kernels.gather import segment_pool as safe_segment_pool
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specduel.wl import (
    N_WL_FEATURES,
    compute_wl_hashes,
    project_fragment_uniqueness,
    within_set_uniqueness,
)


@dataclass(frozen=True)
class SpecDuelConfig:
    d_pair: int = 128
    d_cond: int = 256
    d_frag_emb: int = 32
    d_model: int = 64
    n_heads: int = 4
    n_axial_layers: int = 2
    top_ions: int = 32
    absent_per_cand: int = 5
    absent_prob_floor: float = 0.005
    absent_tol_ppm: float = 15.0
    absent_tol_abs: float = 0.003
    logit_adapter_bound: float = 4.0
    adapt_row_logits: bool = False
    wl_atom_cap: int = 96
    max_absent_channels: int = 32


def _gather_nd(x: torch.Tensor, idx: torch.Tensor, presorted: bool = False) -> torch.Tensor:
    """Atomic-free gather supporting arbitrary-rank index tensors and 1D/ND value tensors."""
    if not x.requires_grad:
        return x[idx]
    idx_shape = idx.shape
    flat_idx = idx.reshape(-1)
    if x.ndim == 1:
        out = safe_gather(x[:, None], flat_idx, presorted=presorted and idx.ndim == 1)[:, 0]
        return out.view(idx_shape)
    tail = x.shape[1:]
    flat_x = x.reshape(x.shape[0], -1)
    out = safe_gather(flat_x, flat_idx, presorted=presorted and idx.ndim == 1)
    return out.view(*idx_shape, *tail)


def _seg_sum(x: torch.Tensor, seg: torch.Tensor, n_seg: int, presorted: bool = False) -> torch.Tensor:
    """Deterministic atomic-free segmented sum along dim 0: (N, ...) -> (n_seg, ...). Drops indices outside [0, n_seg)."""
    if not x.requires_grad:
        in_range = (seg >= 0) & (seg < n_seg)
        safe_seg = seg.clamp(0, n_seg - 1)
        vals = x.masked_fill(~in_range.view(-1, *([1] * (x.ndim - 1))), 0) if x.is_floating_point() else torch.where(in_range.view(-1, *([1] * (x.ndim - 1))), x, torch.zeros_like(x))
        out = x.new_zeros((n_seg, *x.shape[1:]))
        return out.index_add(0, safe_seg, vals)
    if x.ndim == 1:
        return safe_segment_pool(x[:, None], seg, n_seg, presorted=presorted)[:, 0]
    tail = x.shape[1:]
    return safe_segment_pool(x.reshape(x.shape[0], -1), seg, n_seg, presorted=presorted).view(n_seg, *tail)


def _seg_max(x: torch.Tensor, seg: torch.Tensor, n_seg: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Segmented max along dim 0, returning 0 for empty segments."""
    vals = x if valid is None else x.masked_fill(~valid.view(-1, *([1] * (x.ndim - 1))), -torch.inf)
    idx = seg.view(-1, *([1] * (x.ndim - 1))).expand_as(vals)
    out = vals.new_full((n_seg, *x.shape[1:]), -torch.inf)
    out = out.scatter_reduce(0, idx, vals, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _seg_softmax(
    logits: torch.Tensor,
    seg: torch.Tensor,
    n_seg: int,
    valid: torch.Tensor,
    presorted: bool = False,
) -> torch.Tensor:
    """Numerically stable segmented softmax along dim 0; invalid entries get weight 0."""
    masked = logits.float().masked_fill(~valid, -torch.inf)
    idx = seg.view(-1, *([1] * (logits.ndim - 1))).expand_as(masked)
    mx = masked.new_full((n_seg, *logits.shape[1:]), -torch.inf)
    mx = mx.scatter_reduce(0, idx, masked, reduce="amax", include_self=True)
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx)).detach()
    ex = torch.where(valid, torch.exp((masked - mx_safe[seg]).clamp(max=0.0)), torch.zeros_like(masked))
    denom = _seg_sum(ex, seg, n_seg, presorted=presorted).clamp_min(1e-12)
    return torch.where(valid, ex / _gather_nd(denom, seg, presorted=presorted), torch.zeros_like(ex))


def _masked_mean_k(x: torch.Tensor, valid: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Mean across valid candidates along `dim`, broadcasting back to x's shape."""
    v = valid.unsqueeze(-1).to(x.dtype) if x.ndim == valid.ndim + 1 else valid.to(x.dtype)
    denom = v.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (x * v).sum(dim=dim, keepdim=True) / denom


def _masked_max_k(x: torch.Tensor, valid: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Max across valid candidates along `dim`, returning 0 where all invalid."""
    mask = valid.unsqueeze(-1) if x.ndim == valid.ndim + 1 else valid
    out = x.masked_fill(~mask, -torch.inf).amax(dim=dim, keepdim=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _masked_min_k(x: torch.Tensor, valid: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Min across valid candidates along `dim`, returning 0 where all invalid."""
    mask = valid.unsqueeze(-1) if x.ndim == valid.ndim + 1 else valid
    out = x.masked_fill(~mask, torch.inf).amin(dim=dim, keepdim=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


class ChemAdapter(nn.Module):
    """Lightweight trainable chemistry adapter on Forward-v4.0 fragment states.

    Zero-initialized residual on row_logits guarantees exact Forward-v4.0 parity at step 0,
    while allowing gradients from observed peaks and absent-peak falsifications to adapt
    fragment chemistry representations and ion emission logits.
    """

    def __init__(self, cfg: SpecDuelConfig):
        super().__init__()
        self.cfg = cfg
        de = cfg.d_frag_emb
        self.frag_proj = nn.Sequential(
            nn.LayerNorm(cfg.d_pair),
            nn.Linear(cfg.d_pair, 2 * de),
            nn.SiLU(),
            nn.Linear(2 * de, de),
            nn.LayerNorm(de),
        )
        self.cond_film = nn.Linear(cfg.d_cond, 2 * de)
        nn.init.zeros_(self.cond_film.weight)
        nn.init.zeros_(self.cond_film.bias)
        self.item_delta = nn.Sequential(
            nn.SiLU(),
            nn.Linear(de, ITEMS, bias=False),
        )
        nn.init.zeros_(self.item_delta[-1].weight)

    def encode_fragments(self, projected: torch.Tensor) -> torch.Tensor:
        return self.frag_proj(projected)

    def row_delta(self, row_emb: torch.Tensor, cond: torch.Tensor, row_spec: torch.Tensor) -> torch.Tensor:
        gb = _gather_nd(self.cond_film(cond), row_spec, presorted=True)
        gamma, beta = gb.chunk(2, dim=-1)
        h = row_emb * (1.0 + torch.tanh(gamma)) + beta
        raw = self.item_delta(h).float()
        b = self.cfg.logit_adapter_bound
        return b * torch.tanh(raw / b)


class CandidateAxisBlock(nn.Module):
    """Permutation-equivariant candidate-axis contrast attention + zero-mean centering + FFN."""

    def __init__(self, d: int, n_heads: int, *, layerscale_init: float = 0.0):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        if layerscale_init > 0.0:
            self.ls_attn = nn.Parameter(torch.full((d,), float(layerscale_init)))
            self.ls_ffn = nn.Parameter(torch.full((d,), float(layerscale_init)))
        else:
            self.ls_attn = None
            self.ls_ffn = None

    def forward(self, x: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        """Args: x (..., K, d), cand_valid (..., K) bool."""
        orig_shape = x.shape
        K, d = orig_shape[-2], orig_shape[-1]
        N = x.numel() // (K * d)
        x2 = x.reshape(N, K, d)
        v2 = cand_valid.reshape(N, K)

        h = self.norm1(x2)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(N, K, self.n_heads, self.hd).transpose(1, 2)  # (N, H, K, hd)
        k = k.view(N, K, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(N, K, self.n_heads, self.hd).transpose(1, 2)
        # Mask invalid keys; if a row has no valid keys, allow self so softmax is finite.
        # Uses F.scaled_dot_product_attention with boolean mask -> safe in BF16, FP16, and FP32 (no -1e9 overflow!).
        any_v = v2.any(dim=-1, keepdim=True)  # (N, 1)
        key_ok = v2[:, None, None, :] | ~any_v[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_ok).transpose(1, 2).reshape(N, K, d)
        upd_attn = self.out(y)
        if self.ls_attn is not None:
            upd_attn = upd_attn * self.ls_attn.to(upd_attn.dtype)
        x2 = x2 + upd_attn
        # Strip shared candidate baseline at every channel.
        x2 = (x2 - _masked_mean_k(x2, v2, dim=1)) * v2[:, :, None].to(x2.dtype)
        upd_ffn = self.ffn(self.norm2(x2))
        if self.ls_ffn is not None:
            upd_ffn = upd_ffn * self.ls_ffn.to(upd_ffn.dtype)
        x2 = x2 + upd_ffn
        x2 = (x2 - _masked_mean_k(x2, v2, dim=1)) * v2[:, :, None].to(x2.dtype)
        return x2.view(orig_shape)


class ForwardEvidenceExtractor(nn.Module):
    """Frozen Forward-v4.0 trunk + trainable ChemAdapter producing observed & absent evidence."""

    def __init__(self, forward_model: ForwardModel, cfg: SpecDuelConfig):
        super().__init__()
        if forward_model.cfg.library or not forward_model.per_peak_noise or forward_model.residual is not None:
            raise ValueError("SpecDuel requires library-blind peak-noise monoisotopic Forward-v4.0")
        self.forward_model = forward_model.eval().requires_grad_(False)
        self.cfg = cfg
        self.adapter = ChemAdapter(cfg)

    def forward(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        row_wl_u: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, physical = expand(raw, shape)
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        model = self.forward_model
        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        Q = indexed["peak_spec"].shape[0]
        dev = indexed["row_spec"].device

        with torch.no_grad():
            frag, glob = model.fragment_states(indexed)
            with torch.autocast(dev.type, enabled=False):
                cond = model.cond(
                    indexed["adduct_id"], indexed["lib_id"], indexed["domain_id"],
                    indexed["mode"], indexed["ce"], indexed["precursor_mz"],
                )
                gamma, beta = model.film(cond).chunk(2, -1)
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            row_spec = indexed["row_spec"]
            pair_row = indexed["pair_row"]
            pair_frag = indexed["pair_frag"]
            pair_spec = row_spec[pair_row]
            pair_x = projected[pair_frag]
            h = pair_x * (1.0 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
            hidden = model.item_hidden(h)
            with torch.autocast(dev.type, enabled=False):
                raw_pair_logits = model.item_out(hidden.float())
                pair_logits = LOGIT_CAP * torch.tanh(raw_pair_logits / LOGIT_CAP)
            base_row_logits = scatter_lse(pair_logits, pair_row, R)
            noise = model.noise_logits(indexed, glob, cond).contiguous()

            # Softmax responsibility of each fragment within its formula row (for pooling emb & WL).
            pair_score = pair_logits.amax(dim=-1)
            pair_valid = pair_row < (R - 1)
            pair_w = _seg_softmax(pair_score, pair_row, R, pair_valid)

        # Trainable ChemAdapter: pool fragment embeddings per unique (mol, formula) once (SL -> U -> R)
        # using atomic-free segment_pool & gather. Keep Forward-v4.0's physical row_logits uncorrupted
        # by default (adapt_row_logits=False) so gradients reach chemistry via e_obs & e_abs without
        # distorting Forward-v4.0's calibrated generative emission or SwapGuard invariance.
        U = shape.formulas
        slot_form = physical["slot_formula"]  # (SL,), U for padding slots (dropped by segment_pool)
        slot_real = slot_form < U
        frag_emb = self.adapter.encode_fragments(projected.detach())  # (SL, d_frag_emb)
        form_cnt = _seg_sum(slot_real.float(), slot_form.clamp(max=U - 1), U).clamp_min(1.0)
        form_emb = _seg_sum(frag_emb.masked_fill(~slot_real[:, None], 0.0), slot_form, U) / form_cnt[:, None].to(frag_emb.dtype)
        row_emb = _gather_nd(form_emb, physical["row_formula"])  # (R, d_frag_emb) atomic-free!
        if self.cfg.adapt_row_logits:
            delta_logits = self.adapter.row_delta(row_emb, cond.detach(), row_spec)  # (R, ITEMS) fp32
            row_logits = (base_row_logits + delta_logits).float().contiguous()
        else:
            row_logits = base_row_logits.detach().float().contiguous()

        measured = match_likelihood(
            batch | physical, row_logits, noise,
            model.offset_ppm, model.log_sigma_ppm, model.log_sigma_abs,
            edges=shape.edges, hits=hits, per_peak=True, peak_signal=True, edge_table=True,
        )
        torch._assert_async(
            (measured["edge_overflow"] == 0) & (measured["hit_overflow"] == 0),
            "SpecDuel fragment matching overflow",
        )

        # Per-observed-peak differential quantities (finite & differentiable everywhere).
        peak_spec = indexed["peak_spec"]
        peak_u = physical["peak_u"]
        peak_mz = physical["peak_mz"].float()
        spec_valid = batch["spec_valid"]
        peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1)
        signal = measured["peak_signal"]
        supported = signal.isfinite() & peak_valid
        log_ratio = torch.where(supported, signal + batch["log_range"][peak_spec], torch.full_like(signal, -40.0))
        gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
        resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))

        # Edge-pooled fragment embedding, WL uniqueness, and mass error per observed peak.
        e_peak = measured["e_peak"].long()
        e_item = measured["e_item"].long()
        e_dmz = measured["e_dmz"].float()
        e_mz = measured["e_mz"].float()
        n_edges = measured["edges"]
        real_e = torch.arange(e_peak.shape[0], device=dev) < n_edges
        e_row = torch.where(real_e, e_item // ITEMS, R - 1)
        e_col = torch.where(real_e, e_item % ITEMS, 0)
        e_logit = row_logits.detach()[e_row, e_col]
        e_ppm = (e_dmz.abs() / e_mz.clamp_min(1.0) * 1e6).clamp(max=30.0)
        e_score = e_logit - 0.05 * e_ppm
        ew = _seg_softmax(e_score, e_peak, Q, real_e)  # (E,)
        e_obs = _seg_sum(ew[:, None].to(row_emb.dtype) * _gather_nd(row_emb, e_row), e_peak, Q, presorted=True)
        e_obs = e_obs.masked_fill(~supported[:, None], 0.0)
        if row_wl_u is None:
            row_wl_u = torch.zeros((R, N_WL_FEATURES), dtype=torch.float32, device=dev)
        u_obs = _seg_sum(ew[:, None] * row_wl_u[e_row], e_peak, Q)
        u_obs = u_obs.masked_fill(~supported[:, None], 0.0)
        dmz_ppm = _seg_sum(ew * (e_ppm / 15.0), e_peak, Q)
        dmz_ppm = torch.where(supported, dmz_ppm, torch.zeros_like(dmz_ppm))

        # Extract top-T_ion predicted-but-ABSENT ions per instance via exact int64 radix sort.
        item_valid_bits = measured["item_valid"]  # (R,) int64 bitmask
        col_bits = torch.ones((), dtype=torch.int64, device=dev) << torch.arange(ITEMS, device=dev)
        item_ok = ((item_valid_bits[:, None] & col_bits[None, :]) != 0) & (spec_valid[row_spec] & (row_spec < S - 1))[:, None]

        # Exact instance partition normalizer Z_inst = logsumexp over valid (row, col) per instance.
        row_lse = row_logits.masked_fill(~item_ok, -torch.inf).logsumexp(dim=-1)  # (R,)
        row_has_valid = item_ok.any(dim=-1)
        # Segmented logsumexp over rows of each instance.
        inst_max = _seg_max(row_lse.detach(), row_spec, S, row_has_valid)
        row_exp = torch.where(row_has_valid, torch.exp((row_lse - inst_max[row_spec]).clamp(max=0.0)), torch.zeros_like(row_lse))
        Z_inst = inst_max + _seg_sum(row_exp, row_spec, S, presorted=True).clamp_min(1e-30).log()  # (S,)

        # Identify observed items directly from edge_table (zero extra search!).
        item_obs = torch.zeros(R * ITEMS, dtype=torch.bool, device=dev)
        safe_item = torch.where(real_e, e_item, 0)
        item_obs.scatter_(0, safe_item, real_e)
        item_obs_2d = item_obs.view(R, ITEMS)
        absent_ok = item_ok & ~item_obs_2d

        # Per formula row, pick its strongest unobserved ion column (captures main absent ion per formula).
        abs_logits = row_logits.masked_fill(~absent_ok, -torch.inf)
        best_abs_logit, best_abs_col = abs_logits.max(dim=-1)  # (R,)
        row_has_abs = absent_ok.any(dim=-1)
        z_per_row = _gather_nd(Z_inst, row_spec, presorted=True)
        best_abs_logp = torch.where(row_has_abs, best_abs_logit - z_per_row, torch.full_like(best_abs_logit, -31.0))

        # Exact ion m/z (float64) of each row's strongest absent column.
        shift_c, loss_c, carrier_c = columns(dev, torch.float64)
        rs_long = row_spec
        best_abs_mz = item_mz(
            physical["row_mass"],
            physical["spec_charge"][rs_long].to(torch.float64),
            physical["spec_carrier_mass"][rs_long],
            shift_c[best_abs_col],
            loss_c[best_abs_col],
            carrier_c[best_abs_col],
        )

        # Vectorized segmented top-T_ion per instance via exact int64 radix sort.
        T_ion = self.cfg.top_ions
        neg_lp_q = ((-best_abs_logp.detach().clamp(-31.0, 0.0)) * 65536.0).to(torch.int64)
        # Rows with no absent item get max penalty so real absent ions always sort first.
        neg_lp_q = torch.where(row_has_abs, neg_lp_q, torch.full_like(neg_lp_q, (1 << 31) - 1))
        sort_key = (row_spec.to(torch.int64) << 32) | neg_lp_q
        order = torch.argsort(sort_key)

        row_counts = _seg_sum(torch.ones(R, dtype=torch.int64, device=dev), row_spec, S)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        t_ar = torch.arange(T_ion, device=dev)[None, :]  # (1, T_ion)
        in_seg = (t_ar < row_counts[:, None]) & spec_valid[:, None]
        pos = (row_starts[:, None] + t_ar).clamp(max=R - 1)
        top_row = order[pos]  # (S, T_ion)
        top_valid = in_seg & row_has_abs[top_row]
        top_logp = torch.where(top_valid, _gather_nd(best_abs_logp, top_row), torch.full((S, T_ion), -31.0, device=dev))
        top_p = torch.where(top_valid, torch.exp(top_logp.clamp(max=0.0)), torch.zeros_like(top_logp))
        top_mz = torch.where(top_valid, best_abs_mz[top_row], torch.zeros((S, T_ion), dtype=torch.float64, device=dev))
        top_u = row_wl_u[top_row].masked_fill(~top_valid[:, :, None], 0.0)  # (S, T_ion, 16)
        top_e = _gather_nd(row_emb, top_row).masked_fill(~top_valid[:, :, None], 0.0)  # (S, T_ion, d_frag_emb)

        # Scan condition features per instance (stepped-CE & detection-floor aware, zero library leakage).
        ce = batch["ce"]
        ce_known = ce.isfinite()
        ce_clean = ce.masked_fill(~ce_known, 0.0).float()
        ce_cnt = ce_known.sum(dim=-1).float()
        ce_mean = ce_clean.sum(dim=-1) / ce_cnt.clamp_min(1.0)
        has_ce = (ce_cnt > 0.5).float()
        ce_lo = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, 1e4)).amin(dim=-1) * has_ce
        ce_hi = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, -1e4)).amax(dim=-1) * has_ce
        ce_span = ((ce_hi - ce_lo).clamp_min(0.0) * has_ce) / 100.0
        is_stepped = (ce_cnt > 1.5).float()

        # Per-scan detection floor (min observed peak weight) & inverse Simpson grass/concentration metric.
        # Avoids leaking raw n_peaks / library identity while informing absent-peak falsification of floor depth.
        pw_valid = torch.where(peak_valid, batch["peak_w"], torch.full_like(batch["peak_w"], 1e4))
        scan_min_w = _seg_max(-pw_valid, peak_spec, S, peak_valid)
        scan_min_w = torch.where(scan_min_w < 0.0, (-scan_min_w).clamp(0.0, 1.0), torch.zeros_like(scan_min_w))
        pw_sq = torch.where(peak_valid, batch["peak_w"].square(), torch.zeros_like(batch["peak_w"]))
        scan_conc = _seg_sum(pw_sq, peak_spec, S).clamp(0.0, 1.0)  # sum(w^2) in [0, 1]: high=sparse, low=grassy

        scan_feat = torch.cat((
            ce_clean / 100.0,
            ce_known.float(),
            physical["spec_charge"][:, None].float(),
            batch["precursor_mz"][:, None] / 500.0,
            has_ce[:, None],
            (ce_mean * has_ce)[:, None] / 100.0,
            ce_span[:, None],
            is_stepped[:, None],
            scan_min_w[:, None],
            scan_conc[:, None],
        ), dim=-1)  # (S, 2*MAX_CE_VALUES + 8)

        return {
            "spec_ll": measured["spec_ll"],
            "explained": measured["explained"],
            "spec_valid": spec_valid,
            "precursor_mz": batch["precursor_mz"],
            "scan_feat": scan_feat,
            "ce_vals": ce_clean,
            "ce_known": ce_known,
            "scan_min_w": scan_min_w,
            "scan_conc": scan_conc,
            "gain": gain,
            "resp": resp,
            "supported": supported.float(),
            "dmz_ppm": dmz_ppm,
            "u_obs": u_obs,
            "e_obs": e_obs,
            "noise": noise,
            "peak_w": batch["peak_w"],
            "peak_mz": peak_mz,
            "peak_feat": raw["p_feat"][peak_u],
            "peak_spec": peak_spec,
            "top_mz": top_mz,
            "top_p": top_p,
            "top_valid": top_valid,
            "top_u": top_u,
            "top_e": top_e,
            "pair_w": pair_w,
            "pair_row": pair_row,
            "pair_frag": pair_frag,
        }


def build_comparative_absent_tensor(
    top_mz: torch.Tensor,
    top_p: torch.Tensor,
    top_valid: torch.Tensor,
    top_u: torch.Tensor,
    top_e: torch.Tensor,
    cand_valid: torch.Tensor,
    prec_mz: torch.Tensor,
    *,
    absent_per_cand: int = 5,
    prob_floor: float = 0.005,
    tol_ppm: float = 15.0,
    tol_abs: float = 0.003,
    max_channels: int = 32,
) -> dict[str, torch.Tensor]:
    """Construct the exact permutation-equivariant Comparative Predicted-ABSENT Tensor U[g, j, k].

    For small/medium K (K * absent_per_cand <= max_channels, e.g. training K=5 -> J=25):
      Takes each valid candidate's top `absent_per_cand` absent ions as proposals and weights
      every channel j by exact 1 / mult(j), where mult(j) counts proposals within tol(m_j).
      Strictly permutation-equivariant, zero loops, exact shared-absent cancellation!

    For wide inference bags (K * absent_per_cand > max_channels, e.g. K=25..128):
      Selects the top `max_channels` strongest proposals sorted by (P, -mz) (candidate-order
      invariant!) and weights by exact 1 / mult(j).

    Args:
        top_mz: (G, K, T) float64
        top_p: (G, K, T) float32 (differentiable!)
        top_valid: (G, K, T) bool
        top_u: (G, K, T, 16) float32
        top_e: (G, K, T, de) float32 (differentiable!)
        cand_valid: (G, K) bool
        prec_mz: (G,) float32

    Returns:
        dict with P_k (G, J, K), chan_w (G, J), chan_valid (G, J), mz (G, J),
        u_abs (G, J, K, 16), e_abs (G, J, K, de), P_diff_mean (G, J, K), P_diff_min (G, J, K).
    """
    G, K, T = top_mz.shape
    de = top_e.shape[-1]
    dev = top_p.device
    j_per = min(absent_per_cand, T)

    # Proposed absent channels from every valid candidate's top j_per absent ions.
    prop_mz = top_mz[:, :, :j_per].reshape(G, K * j_per)  # (G, J_raw) float64
    prop_p = top_p[:, :, :j_per].detach().reshape(G, K * j_per)
    prop_ok = (top_valid[:, :, :j_per] & cand_valid[:, :, None] & (top_p[:, :, :j_per].detach() >= prob_floor)).reshape(G, K * j_per)

    J_raw = K * j_per
    if J_raw > max_channels:
        # Candidate-order-invariant selection of top max_channels by (P desc, mz asc).
        # Tie-breaking by mz (never by candidate index k) preserves exact permutation equivariance.
        score = torch.where(prop_ok, prop_p.to(torch.float64) - 1e-12 * prop_mz, torch.full_like(prop_mz, -1.0))
        _, sel = torch.topk(score, k=max_channels, dim=-1)
        chan_mz = torch.gather(prop_mz, 1, sel)
        chan_valid = torch.gather(prop_ok, 1, sel)
    else:
        chan_mz = prop_mz
        chan_valid = prop_ok

    J = chan_mz.shape[1]
    tol = torch.clamp(chan_mz * (tol_ppm * 1e-6), min=tol_abs)  # (G, J) float64

    # Exact multiplicity across valid proposed channels: mult(j) = count_{j' valid: |m_j' - m_j| <= tol_j}.
    pair_close = ((chan_mz[:, :, None] - chan_mz[:, None, :]).abs() <= tol[:, :, None]) & chan_valid[:, None, :] & chan_valid[:, :, None]
    mult = pair_close.sum(dim=-1).clamp_min(1).to(torch.float32)  # (G, J)
    chan_w = torch.where(chan_valid, 1.0 / mult, torch.zeros_like(mult))  # (G, J)

    # Match every channel m_j against EVERY candidate k's top-T absent ions.
    # Shapes: chan_mz (G, J, 1, 1) vs top_mz (G, 1, K, T) -> match (G, J, K, T).
    # Process J in chunks if G*J*K*T is large (wide inference bags).
    match = ((top_mz[:, None, :, :] - chan_mz[:, :, None, None]).abs() <= tol[:, :, None, None])
    match = match & top_valid[:, None, :, :] & cand_valid[:, None, :, None] & chan_valid[:, :, None, None]
    w_match = torch.where(match, top_p[:, None, :, :], torch.zeros((G, J, K, T), dtype=top_p.dtype, device=dev))
    P_k = w_match.sum(dim=-1)  # (G, J, K) differentiable!
    P_norm = P_k.clamp_min(1e-8)
    w_norm = w_match / P_norm[:, :, :, None]  # (G, J, K, T)

    # Weighted WL uniqueness and differentiable fragment embedding for each matched absent channel.
    # (G, J, K, T) @ (G, K, T, C) via einsum.
    u_abs = torch.einsum("gjkt,gktc->gjkc", w_norm, top_u)  # (G, J, K, 16)
    e_abs = torch.einsum("gjkt,gktc->gjkc", w_norm.to(top_e.dtype), top_e)  # (G, J, K, de)
    has_p = P_k > 0.0
    u_abs = u_abs.masked_fill(~has_p[:, :, :, None], 0.0)
    e_abs = e_abs.masked_fill(~has_p[:, :, :, None], 0.0)

    cv = cand_valid[:, None, :]  # (G, 1, K)
    P_mean = _masked_mean_k(P_k, cv, dim=-1)
    P_min = _masked_min_k(P_k, cv, dim=-1)
    P_diff_mean = torch.where(cv & chan_valid[:, :, None], P_k - P_mean, torch.zeros_like(P_k))
    P_diff_min = torch.where(cv & chan_valid[:, :, None], P_k - P_min, torch.zeros_like(P_k))

    return {
        "P_k": P_k,
        "P_diff_mean": P_diff_mean,
        "P_diff_min": P_diff_min,
        "chan_w": chan_w,
        "chan_valid": chan_valid,
        "chan_mz": chan_mz.float(),
        "prec_mz": prec_mz,
        "u_abs": u_abs,
        "e_abs": e_abs,
    }


class ComparativeArbitrator(nn.Module):
    """Comparative set-arbitrator over K finalists and M physical scans.

    Strictly candidate-permutation equivariant and algebraically antisymmetric:
        A(i, j | S) = beta_fwd * (LL_i - LL_j) + (g(i, j, S) - g(j, i, S))
    Initialized so step 0 reproduces Forward-v4.0 exactly.
    """

    def __init__(self, cfg: SpecDuelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        de = cfg.d_frag_emb
        uw = N_WL_FEATURES  # 16
        scan_dim = 2 * MAX_CE_VALUES + 8

        # Observed channel feature dimension:
        # 9 scalars (gain, gain-mean, gain-max, resp, resp-mean, supp, supp-mean, dmz, dmz-mean)
        # + 18 peak_meta (peak_w, mz/500, mz/prec, noise, p_feat[14])
        # + 2*16 (u_obs, u_obs-mean) + 2*de (e_obs, e_obs-mean)
        obs_in = 9 + (N_PEAK_FEATURES + 4) + 2 * uw + 2 * de
        # Absent channel feature dimension:
        # 10 scalars (P_k, P-mean, P-min, P_above_floor, P_above_floor-mean, logP, logP-mean, mz/500, mz/prec, scan_min_w)
        # + 2*16 (u_abs, u_abs-mean) + 2*de (e_abs, e_abs-mean)
        abs_in = 10 + 2 * uw + 2 * de

        self.scan_enc = nn.Sequential(nn.Linear(scan_dim, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.obs_in = nn.Sequential(nn.Linear(obs_in, d), nn.LayerNorm(d), nn.SiLU())
        self.abs_in = nn.Sequential(nn.Linear(abs_in, d), nn.LayerNorm(d), nn.SiLU())

        self.obs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))
        self.abs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))

        # Attention pooling queries across observed peaks and absent channels.
        self.obs_pool_q = nn.Linear(d, 1)
        self.abs_pool_q = nn.Linear(d, 1)

        # Combine per-scan observed + absent pooled vectors + 6 physical scan contrast scalars.
        self.scan_fuse = nn.Sequential(nn.Linear(2 * d + 6, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        # 2D Multi-scan breakdown kinetics block (low/mid/high CE regimes + bag consensus).
        self.ce_centers = nn.Parameter(torch.tensor([10.0, 25.0, 45.0]), requires_grad=False)
        self.ce_log_width = nn.Parameter(torch.tensor(math.log(12.0)))
        self.kinetics = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.kinetics[-1].weight)
        nn.init.zeros_(self.kinetics[-1].bias)
        self.kinetics_norm = nn.LayerNorm(d)

        # Candidate-symmetric scan-reliability gate (zero-init -> uniform 1/M_b at step 0).
        self.rel_gate = nn.Sequential(
            nn.Linear(scan_dim + 2 * d + 3, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.rel_gate[-1].weight)
        nn.init.zeros_(self.rel_gate[-1].bias)

        # Candidate-symmetric Spectrum-Support Gate: reads pure physical match strength
        # (max_k explained, mean_k explained, max_k spec_ll, ll_gap, max_k weighted obs gain)
        # to smoothly shut down absent-peak falsification & A_neural on foreign or dead scans!
        self.spec_gate = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.spec_gate[-1].weight)
        nn.init.constant_(self.spec_gate[-1].bias, 1.0)  # sigmoid(1.0) = 0.73 open at step 0

        # Antisymmetric pairwise arbitration MLP g_theta(Z_i, Z_j, D_ij).
        # Direct pairwise differential vector D_ij has 12 physical terms.
        pair_in = 5 * d + 12
        self.duel_mlp = nn.Sequential(
            nn.Linear(pair_in, 2 * d),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, 1, bias=False),
        )
        # Zero-init guarantees step-0 A_neural == 0 -> exact Forward-v4.0!
        nn.init.zeros_(self.duel_mlp[-1].weight)

        # Anchor Forward-v4.0 slope strictly >= 1.0 (1.0 at init) so foreign-spectrum null loss can never
        # crush the calibrated physical likelihood backbone.
        self.beta_fwd_raw = nn.Parameter(torch.tensor(-15.0))
        # Learnable scale for combining with incumbent margin during training/serving.
        self.anchor_scale_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))

    @property
    def beta_fwd(self) -> torch.Tensor:
        return 1.0 + F.softplus(self.beta_fwd_raw)

    @property
    def anchor_scale(self) -> torch.Tensor:
        return F.softplus(self.anchor_scale_raw)

    def forward(
        self,
        *,
        # Group-level tensors (G scan groups, K candidates)
        group_bag: torch.Tensor,      # (G,) int64 in [0, B)
        group_valid: torch.Tensor,    # (G, K) bool
        group_real: torch.Tensor,     # (G,) bool
        n_bags: int,
        bag_cand_valid: torch.Tensor, # (B, K) bool
        spec_ll: torch.Tensor,        # (G, K) float32
        explained: torch.Tensor,      # (G, K) float32
        scan_feat: torch.Tensor,      # (G, scan_dim) float32
        ce_vals: torch.Tensor,        # (G, MAX_CE_VALUES) float32
        ce_known: torch.Tensor,       # (G, MAX_CE_VALUES) bool
        scan_min_w: torch.Tensor,     # (G,) float32 per-scan detection floor
        prec_mz: torch.Tensor,        # (G,) float32
        # Observed peak tensors aligned across K candidates (P_grp unique group-peaks)
        gpeak_group: torch.Tensor,    # (P_grp,) int64 in [0, G)
        gpeak_valid: torch.Tensor,    # (P_grp,) bool
        gain: torch.Tensor,           # (P_grp, K) float32
        resp: torch.Tensor,           # (P_grp, K) float32
        supported: torch.Tensor,      # (P_grp, K) float32
        dmz_ppm: torch.Tensor,        # (P_grp, K) float32
        u_obs: torch.Tensor,          # (P_grp, K, 16) float32
        e_obs: torch.Tensor,          # (P_grp, K, de) float32
        peak_w: torch.Tensor,         # (P_grp,) float32
        peak_mz: torch.Tensor,        # (P_grp,) float32
        peak_noise: torch.Tensor,     # (P_grp,) float32
        peak_feat: torch.Tensor,      # (P_grp, 14) float32
        # Top-T predicted-but-ABSENT ions per (G, K, T)
        top_mz: torch.Tensor,         # (G, K, T) float64
        top_p: torch.Tensor,          # (G, K, T) float32
        top_valid: torch.Tensor,      # (G, K, T) bool
        top_u: torch.Tensor,          # (G, K, T, 16) float32
        top_e: torch.Tensor,          # (G, K, T, de) float32
    ) -> dict[str, torch.Tensor]:
        G, K = group_valid.shape
        B = n_bags
        dev = spec_ll.device
        dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.scan_enc[0].weight.dtype

        scan_emb = self.scan_enc(scan_feat.to(dtype))  # (G, d)

        # ---- 1. Comparative Observed Peak Differential Tensor O[p, k] ----
        pk_cand_ok = group_valid[gpeak_group] & gpeak_valid[:, None]  # (P_grp, K)
        gain_m = gain - _masked_mean_k(gain, pk_cand_ok, dim=1)
        gain_mx = gain - _masked_max_k(gain, pk_cand_ok, dim=1)
        resp_m = resp - _masked_mean_k(resp, pk_cand_ok, dim=1)
        supp_m = supported - _masked_mean_k(supported, pk_cand_ok, dim=1)
        dmz_m = dmz_ppm - _masked_mean_k(dmz_ppm, pk_cand_ok, dim=1)
        u_obs_m = u_obs - _masked_mean_k(u_obs, pk_cand_ok, dim=1)
        e_obs_m = e_obs - _masked_mean_k(e_obs, pk_cand_ok, dim=1)

        pmz_g = prec_mz[gpeak_group].clamp_min(1.0)
        p_meta = torch.cat((
            peak_feat.float(),
            torch.stack((peak_w, peak_mz / 500.0, peak_mz / pmz_g, peak_noise / 6.0), dim=-1),
        ), dim=-1)  # (P_grp, 18)
        p_meta_k = p_meta[:, None, :].expand(-1, K, -1)

        obs_scalars = torch.stack((
            gain.asinh(), gain_m.asinh(), gain_mx.asinh(),
            resp, resp_m, supported, supp_m, dmz_ppm, dmz_m,
        ), dim=-1)
        O_raw = torch.cat((obs_scalars, p_meta_k, u_obs, u_obs_m, e_obs.float(), e_obs_m.float()), dim=-1)
        O_raw = O_raw.masked_fill(~pk_cand_ok[:, :, None], 0.0)
        H_obs = self.obs_in(O_raw.to(dtype)) + _gather_nd(scan_emb, gpeak_group, presorted=True)[:, None, :]
        H_obs = H_obs.masked_fill(~pk_cand_ok[:, :, None], 0.0)
        for layer in self.obs_axial:
            H_obs = layer(H_obs, pk_cand_ok)

        # Intensity-biased attention pooling of observed channels per scan group g.
        obs_q = self.obs_pool_q(H_obs).squeeze(-1).float() + torch.log(peak_w.clamp_min(1e-5))[:, None]  # (P_grp, K)
        # Segmented softmax per (group g, candidate k) over peaks in group g.
        # Compute candidate-symmetric peak importance weight + per-cand attention.
        obs_att = _seg_softmax(obs_q, gpeak_group, G, pk_cand_ok)  # (P_grp, K)
        z_obs = _seg_sum(obs_att[:, :, None].to(H_obs.dtype) * H_obs, gpeak_group, G, presorted=True)  # (G, K, d)

        # ---- 2. Comparative Predicted-ABSENT Falsification Tensor U[g, j, k] ----
        absent = build_comparative_absent_tensor(
            top_mz, top_p, top_valid, top_u, top_e, group_valid, prec_mz,
            absent_per_cand=self.cfg.absent_per_cand,
            prob_floor=self.cfg.absent_prob_floor,
            tol_ppm=self.cfg.absent_tol_ppm,
            tol_abs=self.cfg.absent_tol_abs,
            max_channels=self.cfg.max_absent_channels,
        )
        P_k = absent["P_k"]              # (G, J, K)
        P_dm = absent["P_diff_mean"]     # (G, J, K)
        P_dmin = absent["P_diff_min"]    # (G, J, K)
        chan_w = absent["chan_w"]         # (G, J)
        chan_valid = absent["chan_valid"] # (G, J)
        chan_mz = absent["chan_mz"]       # (G, J)
        u_abs = absent["u_abs"]          # (G, J, K, 16)
        e_abs = absent["e_abs"]          # (G, J, K, de)

        abs_cand_ok = group_valid[:, None, :] & chan_valid[:, :, None]  # (G, J, K)
        floor_g = scan_min_w[:, None, None]  # (G, 1, 1)
        P_above = (P_k - floor_g).clamp_min(0.0)
        P_above_m = torch.where(abs_cand_ok, P_above - _masked_mean_k(P_above, abs_cand_ok, dim=2), torch.zeros_like(P_above))
        logP = torch.log1p(P_k / 0.01)
        logP_m = logP - _masked_mean_k(logP, abs_cand_ok, dim=2)
        u_abs_m = u_abs - _masked_mean_k(u_abs, abs_cand_ok, dim=2)
        e_abs_m = e_abs - _masked_mean_k(e_abs, abs_cand_ok, dim=2)
        mz_500 = (chan_mz / 500.0)[:, :, None].expand(-1, -1, K)
        mz_rel = (chan_mz / prec_mz.clamp_min(1.0)[:, None])[:, :, None].expand(-1, -1, K)
        floor_b = floor_g.expand(-1, P_k.shape[1], K)

        abs_scalars = torch.stack((P_k, P_dm, P_dmin, P_above, P_above_m, logP, logP_m, mz_500, mz_rel, floor_b), dim=-1)
        U_raw = torch.cat((abs_scalars, u_abs, u_abs_m, e_abs.float(), e_abs_m.float()), dim=-1)
        U_raw = U_raw.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        H_abs = self.abs_in(U_raw.to(dtype)) + scan_emb[:, None, None, :]
        H_abs = H_abs.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        for layer in self.abs_axial:
            H_abs = layer(H_abs, abs_cand_ok)

        # Multiplicity-normalized attention pooling over absent channels j.
        p_max_j = _masked_max_k(P_k, abs_cand_ok, dim=2).squeeze(-1)  # (G, J)
        abs_prior = torch.log((chan_w * p_max_j).clamp_min(1e-7))[:, :, None]
        abs_q = self.abs_pool_q(H_abs).squeeze(-1).float() + abs_prior  # (G, J, K)
        any_abs_j = abs_cand_ok.any(dim=1, keepdim=True)  # (G, 1, K)
        abs_att = torch.softmax(abs_q.masked_fill(~(abs_cand_ok | ~any_abs_j), -1e9), dim=1)
        abs_att = torch.where(abs_cand_ok, abs_att, torch.zeros_like(abs_att))
        z_abs = (abs_att[:, :, :, None].to(H_abs.dtype) * H_abs).sum(dim=1)  # (G, K, d)

        # ---- 3. Physical Scan-Level Contrast Summaries + Candidate-Symmetric Spectrum-Support Gate ----
        gv = group_valid & group_real[:, None]
        expl_max_g = _masked_max_k(explained, gv, dim=1).squeeze(1)    # (G,)
        expl_mean_g = _masked_mean_k(explained, gv, dim=1).squeeze(1)  # (G,)
        ll_max_g = _masked_max_k(spec_ll, gv, dim=1).squeeze(1)        # (G,)
        ll_mean_g = _masked_mean_k(spec_ll, gv, dim=1).squeeze(1)      # (G,)
        obs_gain_g = _seg_sum((peak_w[:, None] * gain).masked_fill(~pk_cand_ok, 0.0), gpeak_group, G, presorted=True)
        gain_max_g = _masked_max_k(obs_gain_g, gv, dim=1).squeeze(1)   # (G,)
        gate_in = torch.stack((
            expl_max_g,
            expl_mean_g,
            (ll_max_g / 10.0).clamp(-3.0, 3.0),
            ((ll_max_g - ll_mean_g) / 10.0).clamp(0.0, 3.0),
            gain_max_g.asinh(),
        ), dim=-1)
        spec_gate_g = torch.sigmoid(self.spec_gate(gate_in.to(dtype)).squeeze(-1).float())  # (G,) in (0, 1)
        spec_gate_g = torch.where(group_real, spec_gate_g, torch.zeros_like(spec_gate_g))

        # Gate absent-peak falsification by physical scan explanation strength:
        # on foreign/unexplained scans, absent peaks carry structure bias, not physical falsification!
        z_abs = z_abs * spec_gate_g[:, None, None].to(z_abs.dtype)

        ll_diff = torch.where(gv, spec_ll - ll_mean_g[:, None], torch.zeros_like(spec_ll))
        expl_diff = torch.where(gv, explained - expl_mean_g[:, None], torch.zeros_like(explained))
        abs_mass_g = (chan_w[:, :, None] * P_k).sum(dim=1) * spec_gate_g[:, None]  # (G, K)
        abs_mass_diff = torch.where(gv, abs_mass_g - _masked_mean_k(abs_mass_g, gv, dim=1), torch.zeros_like(abs_mass_g))
        abs_max_diff = torch.where(gv, P_dmin.amax(dim=1) * spec_gate_g[:, None], torch.zeros_like(abs_mass_g))

        # WL-uniqueness weighted observed & absent evidence per scan.
        u_obs_scalar = u_obs[:, :, :4].mean(dim=-1)  # mean over 4 radii of u_in
        uniq_obs_g = _seg_sum((peak_w[:, None] * gain * u_obs_scalar).masked_fill(~pk_cand_ok, 0.0), gpeak_group, G)
        uniq_obs_diff = torch.where(gv, uniq_obs_g - _masked_mean_k(uniq_obs_g, gv, dim=1), torch.zeros_like(uniq_obs_g))
        u_abs_scalar = u_abs[:, :, :, :4].mean(dim=-1)
        uniq_abs_g = (chan_w[:, :, None] * P_k * u_abs_scalar).sum(dim=1) * spec_gate_g[:, None]
        uniq_abs_diff = torch.where(gv, uniq_abs_g - _masked_mean_k(uniq_abs_g, gv, dim=1), torch.zeros_like(uniq_abs_g))

        phys_g = torch.stack((
            ll_diff.asinh(), expl_diff, abs_mass_diff, abs_max_diff, uniq_obs_diff.asinh(), uniq_abs_diff,
        ), dim=-1)
        z_scan = self.scan_fuse(torch.cat((z_obs, z_abs, phys_g.to(dtype)), dim=-1))
        z_scan = (z_scan - _masked_mean_k(z_scan, gv, dim=1)) * gv[:, :, None].to(dtype)

        # ---- 4. 2D Multi-Scan Breakdown Kinetics & Candidate-Symmetric Scan-Reliability Gate ----
        # Stepped-CE-aware RBF regime weights: average Gaussian kernel over ALL finite CE values in ce_vals (G, 6)
        # so stepped scans like [20, 40, 60] properly activate both mid and high collision-energy regimes.
        ce_width = self.ce_log_width.exp().clamp(2.0, 50.0)
        # (G, 6, 1) vs (1, 1, 3) -> (G, 6, 3)
        rbf = torch.exp(-0.5 * ((ce_vals[:, :, None] - self.ce_centers[None, None, :]) / ce_width) ** 2)
        rbf = rbf * ce_known[:, :, None].float()
        ce_w = rbf.sum(dim=1)  # (G, 3)
        has_any_ce = ce_known.any(dim=-1, keepdim=True)
        ce_w = torch.where(has_any_ce, ce_w / ce_w.sum(dim=-1, keepdim=True).clamp_min(1e-6), torch.full_like(ce_w, 1.0 / 3.0))
        ce_w = ce_w * group_real[:, None].float()

        # Bag-level mean & CE-regime means in O(G) (zero padding, handles M=1..652 scans!).
        bag_cnt = _seg_sum(group_real.float(), group_bag, B).clamp_min(1.0)  # (B,)
        bag_mean = _seg_sum(z_scan.float() * group_real[:, None, None].float(), group_bag, B) / bag_cnt[:, None, None]
        ce_reg = []
        for r_idx in range(3):
            rw = ce_w[:, r_idx]
            r_den = _seg_sum(rw, group_bag, B).clamp_min(1e-6)
            r_pool = _seg_sum(z_scan.float() * rw[:, None, None], group_bag, B) / r_den[:, None, None]
            ce_reg.append(r_pool)
        b_low, b_mid, b_high = ce_reg
        kin_in = torch.cat((
            z_scan.float(),
            _gather_nd(bag_mean, group_bag),
            _gather_nd(b_low - b_high, group_bag),
            _gather_nd(b_mid - b_high, group_bag),
        ), dim=-1).to(dtype)
        z_kin = self.kinetics_norm(z_scan + self.kinetics(kin_in))
        z_kin = (z_kin - _masked_mean_k(z_kin, gv, dim=1)) * gv[:, :, None].to(dtype)

        # Candidate-symmetric scan-reliability gate (invariant to candidate permutation!).
        z_kin_f = z_kin.float()
        z_mean_k = _masked_mean_k(z_kin_f, gv, dim=1).squeeze(1)  # (G, d)
        z_var_k = _masked_mean_k((z_kin_f - z_mean_k[:, None, :]) ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()  # (G, d)
        ll_std_k = _masked_mean_k(ll_diff ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()  # (G,)
        expl_mean_k = _masked_mean_k(explained, gv, dim=1).squeeze(1)  # (G,)
        abs_std_k = _masked_mean_k(abs_mass_diff ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()  # (G,)
        rel_in = torch.cat((
            scan_feat.float(), z_mean_k, z_var_k,
            torch.stack((ll_std_k.asinh(), expl_mean_k, abs_std_k), dim=-1),
        ), dim=-1).to(dtype)
        rel_logit = self.rel_gate(rel_in).squeeze(-1).float()  # (G,) zero-init!
        alpha_g = _seg_softmax(rel_logit, group_bag, B, group_real)  # (G,) sums to 1 per bag
        # Scale factor for LL: exact 1.0 when alpha_g is uniform 1/M_b!
        ll_weight_g = alpha_g * bag_cnt[group_bag]  # (G,)

        # Pool scan representations & physical LL across scans of each bag.
        Z = _seg_sum(alpha_g[:, None, None] * z_kin_f, group_bag, B)  # (B, K, d)
        Z_max = _seg_max(alpha_g[:, None, None] * z_kin_f, group_bag, B, group_real)  # (B, K, d)
        Z = (Z - _masked_mean_k(Z, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
        Z_max = (Z_max - _masked_mean_k(Z_max, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
        LL = _seg_sum(ll_weight_g[:, None] * ll_diff, group_bag, B)  # (B, K)
        LL = (LL - _masked_mean_k(LL, bag_cand_valid, dim=1)) * bag_cand_valid.float()
        abs_mass_bag = _seg_sum(alpha_g[:, None] * abs_mass_diff, group_bag, B)
        expl_bag = _seg_sum(alpha_g[:, None] * expl_diff, group_bag, B)

        # ---- 5. Direct Pairwise Observed + Absent Differential Vector D_ij (B, K, K, 12) ----
        # Computed chunked along K if K is large (inference K=64..128) to bound memory.
        pw_obs_win = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
        pw_obs_uniq = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
        pw_abs_pen = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
        pw_abs_uniq = torch.zeros((B, K, K), dtype=torch.float32, device=dev)

        pk_alpha = _gather_nd(alpha_g, gpeak_group, presorted=True) * peak_w * gpeak_valid.float()  # (P_grp,)
        pk_bag = group_bag[gpeak_group]  # (P_grp,)
        abs_w_g = alpha_g[:, None] * spec_gate_g[:, None] * chan_w  # (G, J)

        chunk_k = 32
        for i0 in range(0, K, chunk_k):
            i1 = min(i0 + chunk_k, K)
            # Observed pairwise wins of i over j
            dg = F.relu(gain[:, i0:i1, None] - gain[:, None, :])  # (P_grp, ki, K)
            w_dg = pk_alpha[:, None, None] * dg
            pw_obs_win[:, i0:i1, :] = _seg_sum(w_dg, pk_bag, B)
            pw_obs_uniq[:, i0:i1, :] = _seg_sum(w_dg * u_obs_scalar[:, i0:i1, None], pk_bag, B)
            # Absent pairwise falsification excess of i over j (higher = i predicts more absent mass than j)
            dp = F.relu(P_k[:, :, i0:i1, None] - P_k[:, :, None, :])  # (G, J, ki, K)
            w_dp = (abs_w_g[:, :, None, None] * dp).sum(dim=1)  # (G, ki, K)
            w_dp_u = (abs_w_g[:, :, None, None] * dp * u_abs_scalar[:, :, i0:i1, None]).sum(dim=1)
            pw_abs_pen[:, i0:i1, :] = _seg_sum(w_dp, group_bag, B)
            pw_abs_uniq[:, i0:i1, :] = _seg_sum(w_dp_u, group_bag, B)

        ll_ij = LL[:, :, None] - LL[:, None, :]  # (B, K, K)
        D_ij = torch.stack((
            ll_ij.asinh(),
            ll_ij / 10.0,
            pw_obs_win.asinh(),
            pw_obs_win.transpose(1, 2).asinh(),
            pw_obs_uniq.asinh(),
            pw_obs_uniq.transpose(1, 2).asinh(),
            pw_abs_pen,
            pw_abs_pen.transpose(1, 2),
            pw_abs_uniq,
            pw_abs_uniq.transpose(1, 2),
            abs_mass_bag[:, :, None] - abs_mass_bag[:, None, :],
            expl_bag[:, :, None] - expl_bag[:, None, :],
        ), dim=-1)  # (B, K, K, 12)

        # ---- 6. Strictly Spectrum-Gated Antisymmetric Pairwise Arbitration A(i, j | S) ----
        pair_ok = bag_cand_valid[:, :, None] & bag_cand_valid[:, None, :]
        eye_k = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
        pair_off = pair_ok & ~eye_k

        # Evaluate g(i, j) in chunks over i if K > 32 so inference at K=128 uses <50 MB.
        g_raw = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
        for i0 in range(0, K, chunk_k):
            i1 = min(i0 + chunk_k, K)
            zi = Z[:, i0:i1, None, :].expand(-1, -1, K, -1)
            zj = Z[:, None, :, :].expand(-1, i1 - i0, -1, -1)
            zmi = Z_max[:, i0:i1, None, :] - Z_max[:, None, :, :]
            feat_ij = torch.cat((zi, zj, zi - zj, zi * zj, zmi, D_ij[:, i0:i1, :, :]), dim=-1)
            g_raw[:, i0:i1, :] = self.duel_mlp(feat_ij.to(dtype)).squeeze(-1).float()

        # Exact algebraic antisymmetry + smooth saturation cap (3.0 nats) + bag-level Spectrum-Support Gating:
        # tanh(-x) == -tanh(x) preserves exact antisymmetry & step-0 parity while preventing neural over-scaling
        # relative to Forward-v4.0's calibrated LL backbone.
        bag_spec_gate = _seg_sum(alpha_g * spec_gate_g, group_bag, B)  # (B,)
        raw_anti = g_raw - g_raw.transpose(1, 2)
        A_neural = (3.0 * torch.tanh(raw_anti / 3.0) * bag_spec_gate[:, None, None]).masked_fill(~pair_off, 0.0)
        A_total = (self.beta_fwd * ll_ij + A_neural).masked_fill(~pair_off, 0.0)

        # Copeland/Borda score s_i = mean_{j != i, valid} A(i, j | S): strictly zero-sum & equivariant!
        n_rivals = (bag_cand_valid.sum(dim=1, keepdim=True) - 1).clamp_min(1).float()
        scores = A_total.sum(dim=-1) / n_rivals  # (B, K)
        scores = torch.where(bag_cand_valid, scores, torch.zeros_like(scores))
        scores_neural = A_neural.sum(dim=-1) / n_rivals  # (B, K) pure neural residual score
        scores_neural = torch.where(bag_cand_valid, scores_neural, torch.zeros_like(scores_neural))

        return {
            "scores": scores,
            "scores_neural": scores_neural,
            "A": A_total,
            "A_neural": A_neural,
            "LL": LL,
            "alpha_g": alpha_g,
            "rel_logit": rel_logit,
            "bag_spec_gate": bag_spec_gate,
        }


class SpecDuel(nn.Module):
    """End-to-end SpecDuel model combining WL uniqueness, ForwardEvidenceExtractor, and ComparativeArbitrator."""

    def __init__(self, forward_model: ForwardModel, cfg: SpecDuelConfig | None = None):
        super().__init__()
        self.cfg = cfg or SpecDuelConfig()
        self.extractor = ForwardEvidenceExtractor(forward_model, self.cfg)
        self.arbitrator = ComparativeArbitrator(self.cfg)

    def trainable_parameters(self):
        if self.cfg.adapt_row_logits:
            return list(self.extractor.adapter.parameters()) + list(self.arbitrator.parameters())
        return list(self.extractor.adapter.frag_proj.parameters()) + list(self.arbitrator.parameters())

    def compute_batch_wl(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        bag_mols: torch.Tensor,      # (B_owners, K) int64 unique-mol index in batch (-1 if invalid)
        bag_valid: torch.Tensor,     # (B_owners, K) bool
        inst_owner: torch.Tensor,    # (S,) int64 owner index in [0, B_owners)
        inst_cand: torch.Tensor,     # (S,) int64 candidate index in [0, K)
        inst_valid: torch.Tensor,    # (S,) bool
    ) -> torch.Tensor:
        """Compute per-formula-row WL uniqueness row_wl_u (R, 16) directly from packed ragged arrays."""
        dev = raw["n"].device
        M = shape.mols
        S = shape.spectra
        R = shape.item_rows
        U = shape.formulas
        A_cap = self.cfg.wl_atom_cap

        # 1) WL hashes (r=0..3) per unique molecule atom in the tile.
        na = raw["m_atoms"].long()
        nb = raw["m_bonds"].long()
        am, _, av, astart = segments(na, shape.atoms)
        bm, _, bv, bstart = segments(nb, shape.bonds)
        atom_hashes = compute_wl_hashes(
            raw["atom_feat"].view(torch.uint8), av,
            raw["bonds"].long(), raw["bond_feat"].view(torch.uint8), bv,
            astart, bm,
        )  # (shape.atoms, 4)

        # 2) Gather atom hashes per (owner, cand) slot into (B_owners, K, A_cap, 4).
        B_o, K = bag_mols.shape
        safe_m = bag_mols.clamp(min=0, max=M - 1)
        slot_na = torch.where(bag_valid, na[safe_m], torch.zeros_like(safe_m))  # (B_o, K)
        a_ar = torch.arange(A_cap, device=dev)[None, None, :]  # (1, 1, A_cap)
        slot_a_valid = bag_valid[:, :, None] & (a_ar < slot_na[:, :, None])
        slot_a_idx = (astart[safe_m][:, :, None] + a_ar).clamp(max=shape.atoms - 1)
        slot_hashes = atom_hashes[slot_a_idx]  # (B_o, K, A_cap, 4)

        # 3) Within-set WL uniqueness u_k^{(r)}(a) in [0, 1].
        u_atom = within_set_uniqueness(slot_hashes, slot_a_valid, bag_valid)  # (B_o, K, A_cap, 4)
        u_atom_flat = u_atom.view(B_o * K, A_cap, -1)  # (N_slots, A_cap, 4)
        n_atoms_flat = slot_na.reshape(B_o * K)

        # 4) Map each unique molecule's fragments to each (owner, cand) slot and project WL uniqueness.
        # Compute per-slot fragment uniqueness over each slot's fragments -> aggregate to (slot, formula_local).
        # Note: sum of frags across B_o*K slots <= shape.frags when molecules are distinct across owners;
        # we cap cleanly to actual total fragments across slots.
        nf = raw["m_frags"].long()
        nu = raw["m_formulas"].long()
        _, _, _, fstart = segments(nf, shape.frags)
        _, _, _, ustart = segments(nu, U)

        slot_m = safe_m.reshape(B_o * K)
        slot_v = bag_valid.reshape(B_o * K)
        slot_nf = torch.where(slot_v, nf[slot_m], torch.zeros_like(slot_m))
        slot_nu = torch.where(slot_v, nu[slot_m], torch.zeros_like(slot_m))

        # Build compact fragment list across all valid (owner, cand) slots (total F_slot <= 2*shape.frags).
        # Use static-safe cap F_cap = shape.frags * 2 (or exact dynamic size outside graph capture;
        # wait: inside CUDA graph capture, static cap shape.frags + shape.frags // 2 is exact!).
        F_cap = int(shape.frags) + max(1024, int(shape.frags) // 4)
        fs_slot, fs_local, fs_valid, _ = segments(slot_nf, F_cap)
        src_f = (fstart[slot_m[fs_slot]] + fs_local).clamp(max=shape.frags - 1)

        cb = raw["frag_cut_bonds"][src_f].long()  # (F_cap, MAX_K)
        cb_valid = (cb >= 0) & fs_valid[:, None]
        src_b = (bstart[slot_m[fs_slot]][:, None] + cb.clamp(min=0)).clamp(max=shape.bonds - 1)
        b_ends = raw["bonds"][src_b].long()  # (F_cap, MAX_K, 2)

        frag_u = project_fragment_uniqueness(
            u_atom_flat, n_atoms_flat,
            raw["frag_lo"][src_f], raw["frag_hi"][src_f], fs_slot,
            b_ends[..., 0], b_ends[..., 1], cb_valid,
        )  # (F_cap, 16)

        # Average fragment WL uniqueness per (slot, local_formula) so every formula row gets its exact WL profile.
        U_cap = int(U) + max(512, int(U) // 4)
        slot_ustart = torch.cumsum(slot_nu, dim=0) - slot_nu
        f_u_idx = (slot_ustart[fs_slot] + raw["frag_formula"][src_f].long()).clamp(max=U_cap - 1)
        f_u_idx = torch.where(fs_valid, f_u_idx, U_cap - 1)
        su_sum = _seg_sum(frag_u.masked_fill(~fs_valid[:, None], 0.0), f_u_idx, U_cap)
        su_cnt = _seg_sum(fs_valid.float(), f_u_idx, U_cap).clamp_min(1.0)
        slot_form_u = su_sum / su_cnt[:, None]  # (U_cap, 16)

        # Map each instance's formula rows (R,) to (inst_slot, local_formula) -> row_wl_u (R, 16).
        im = torch.where(inst_valid, raw["i_mol"].long(), 0)
        rs, rl, rv, _ = segments(torch.where(inst_valid, nu[im], 0), R)
        inst_slot = (inst_owner * K + inst_cand).clamp(0, B_o * K - 1)
        r_idx = (slot_ustart[inst_slot[rs]] + rl).clamp(max=U_cap - 1)
        row_wl_u = slot_form_u[r_idx].masked_fill(~(rv & inst_valid[rs])[:, None], 0.0)
        return row_wl_u

    def forward_ragged(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        bag_mols: torch.Tensor,       # (B_owners, K) int64
        bag_valid: torch.Tensor,      # (B_owners, K) bool
        inst_owner: torch.Tensor,     # (S,) int64
        inst_cand: torch.Tensor,      # (S,) int64
        inst_group: torch.Tensor,     # (S,) int64 in [0, G] (G = dummy)
        group_bag: torch.Tensor,      # (G,) int64 in [0, 2*B_owners)
        group_spec: torch.Tensor,     # (G,) int64 unique spectrum index in [0, Su)
        group_real: torch.Tensor,     # (G,) bool
        bag_cand_valid: torch.Tensor, # (2*B_owners, K) bool
        gpeaks_cap: int,
    ) -> dict[str, torch.Tensor]:
        """Full static-shape ragged training/eval forward pass (CUDA-graph & compile friendly)."""
        dev = raw["n"].device
        S = shape.spectra
        Q = shape.peaks
        G = group_bag.shape[0]
        B_o, K = bag_mols.shape
        n_bags = bag_cand_valid.shape[0]
        n_inst = raw["n"][1]
        inst_valid = torch.arange(S, device=dev) < n_inst

        row_wl_u = self.compute_batch_wl(raw, shape, bag_mols, bag_valid, inst_owner, inst_cand, inst_valid)
        ev = self.extractor(raw, shape, hits, row_wl_u=row_wl_u)

        # Build group_inst (G, K) and group_valid (G, K) directly from (inst_group, inst_cand).
        gi_flat = torch.full(((G + 1) * K,), S - 1, dtype=torch.int64, device=dev)
        gv_flat = torch.zeros(((G + 1) * K,), dtype=torch.bool, device=dev)
        slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * K + inst_cand.clamp(0, K - 1), G * K)
        gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
        gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
        group_inst = gi_flat[: G * K].view(G, K)
        group_valid = gv_flat[: G * K].view(G, K) & group_real[:, None]

        # Build aligned observed peaks across K candidates: gpeak_inst_peak (gpeaks_cap, K).
        s_peaks = raw["s_peaks"].long()
        g_npk = torch.where(group_real, s_peaks[group_spec.clamp(0, shape.uspectra - 1)], 0)
        gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)

        inst_isp = torch.where(inst_valid, raw["i_spec"].long(), 0)
        inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
        inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk  # (S,)

        inst_rk = group_inst[gpeak_group, :]  # (gpeaks_cap, K)
        gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)  # (gpeaks_cap, K)

        # Representative valid instance per group to read scan-level shared fields.
        rep_inst = group_inst[:, 0]
        # If candidate 0 is invalid in some group (e.g. wrong view), fall back to first valid candidate.
        first_v = group_valid.float().argmax(dim=-1)
        rep_inst = group_inst[torch.arange(G, device=dev), first_v]
        rep_gp = gp_idx[torch.arange(gpeaks_cap, device=dev), first_v[gpeak_group]]

        return self.arbitrator(
            group_bag=group_bag,
            group_valid=group_valid,
            group_real=group_real,
            n_bags=n_bags,
            bag_cand_valid=bag_cand_valid,
            spec_ll=_gather_nd(ev["spec_ll"], group_inst),
            explained=ev["explained"][group_inst],
            scan_feat=ev["scan_feat"][rep_inst],
            ce_vals=ev["ce_vals"][rep_inst],
            ce_known=ev["ce_known"][rep_inst],
            scan_min_w=ev["scan_min_w"][rep_inst],
            prec_mz=ev["precursor_mz"][rep_inst],
            gpeak_group=gpeak_group,
            gpeak_valid=gpeak_valid,
            gain=_gather_nd(ev["gain"], gp_idx),
            resp=_gather_nd(ev["resp"], gp_idx),
            supported=ev["supported"][gp_idx],
            dmz_ppm=ev["dmz_ppm"][gp_idx],
            u_obs=ev["u_obs"][gp_idx],
            e_obs=_gather_nd(ev["e_obs"], gp_idx),
            peak_w=ev["peak_w"][rep_gp],
            peak_mz=ev["peak_mz"][rep_gp],
            peak_noise=ev["noise"][rep_gp],
            peak_feat=ev["peak_feat"][rep_gp],
            top_mz=ev["top_mz"][group_inst],
            top_p=_gather_nd(ev["top_p"], group_inst),
            top_valid=ev["top_valid"][group_inst],
            top_u=ev["top_u"][group_inst],
            top_e=_gather_nd(ev["top_e"], group_inst),
        )


def _key_loss(logits: torch.Tensor, positive: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Grouped conditional listwise NLL over competitive bags."""
    truth = valid & positive
    active = truth.any(dim=-1) & (valid & ~positive).any(dim=-1)
    logits = torch.where(active[:, None], logits.float(), 0.0)
    support = valid | ~active[:, None]
    hits = truth | ~active[:, None]
    loss = logits.masked_fill(~support, -torch.inf).logsumexp(dim=-1)
    loss = loss - logits.masked_fill(~hits, -torch.inf).logsumexp(dim=-1)
    return loss.sum() / active.sum().clamp_min(1)


def _pairwise_margin_loss(
    A: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
    hard_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise logistic loss on A(truth, rival | S) > 0, upweighting mined hard rivals (zero host sync)."""
    truth = valid & positive
    rival = valid & ~positive
    pair_ok = truth[:, :, None] & rival[:, None, :]  # (B, K, K)
    w = pair_ok.float()
    if hard_mask is not None:
        w = w * torch.where(hard_mask[:, None, :], 2.0, 1.0)
    per_pair = F.softplus(-A.float()) * w
    return per_pair.sum() / w.sum().clamp_min(1.0)


def specduel_loss(
    s_right: torch.Tensor,
    A_right: torch.Tensor,
    s_wrong: torch.Tensor,
    A_wrong: torch.Tensor,
    A_neural_wrong: torch.Tensor,
    *,
    incumbent: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
    mined_valid: torch.Tensor,
    wrong_valid: torch.Tensor,
    donor_truth: torch.Tensor,
    anchor_scale: torch.Tensor,
    s_neural_wrong: torch.Tensor | None = None,
    rel_logit: torch.Tensor | None = None,
    group_real: torch.Tensor | None = None,
    bag_spec_gate_right: torch.Tensor | None = None,
    bag_spec_gate_wrong: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-task SpecDuel objective:
      1. Standalone right-spectrum listwise NLL (all K valid candidates).
      2. Pairwise hard-rival margin loss on A(truth, rival | S_right).
      3. Incumbent-anchored listwise NLL on (incumbent + anchor_scale * s_right) over mined hard rivals.
      4. Reciprocal measured-pair flip loss on S_donor (listwise + pairwise A(donor, other | S_donor) > 0).
      5. Foreign-spectrum zero-arbitration null loss applied STRICTLY to the neural residual
         (s_neural_wrong entropy uniformity + ||A_neural_wrong||^2 -> 0) AND direct foreign-vs-matched
         supervision on the candidate-symmetric Spectrum-Support Gate `bag_spec_gate` (2.0 * g_foreign^2
         + 0.25 * (1 - g_matched)^2) so A_neural -> 0 on foreign spectra without distorting Forward-v4.0!
      6. Mild L2 regularization on scan-reliability logits so healthy scans stay near uniform weight.
    """
    l_standalone = _key_loss(s_right, positive, valid)
    l_pair = _pairwise_margin_loss(A_right, positive, valid, hard_mask=mined_valid)
    l_anchor = _key_loss(incumbent.float() + anchor_scale * s_right.float(), positive, valid & mined_valid)

    wv = valid & wrong_valid
    reciprocal = (wv & donor_truth).any(dim=-1)
    l_recip_list = _key_loss(s_wrong, donor_truth, wv & reciprocal[:, None])
    l_recip_pair = _pairwise_margin_loss(A_wrong, donor_truth, wv & reciprocal[:, None])
    l_recip = l_recip_list + 0.5 * l_recip_pair

    foreign = ~reciprocal & (wv.sum(dim=-1) > 1)
    f_supp = wv & foreign[:, None]
    f_size = f_supp.sum(dim=-1).clamp_min(1)
    # Apply foreign-spectrum entropy null strictly to neural residual score (never flattening Forward-v4 LL!).
    sn_w = s_wrong if s_neural_wrong is None else s_neural_wrong
    f_logits = sn_w.float().masked_fill(~f_supp, 0.0)
    f_avg = f_logits.sum(dim=-1) / f_size
    f_lse = f_logits.masked_fill(~(f_supp | ~foreign[:, None]), -torch.inf).logsumexp(dim=-1)
    l_null_ent = (f_lse - f_avg - f_size.float().log()).masked_fill(~foreign, 0.0).sum() / foreign.sum().clamp_min(1)

    # Quadratic suppression of neural pairwise arbitration on foreign spectra.
    eye = torch.eye(A_neural_wrong.shape[-1], dtype=torch.bool, device=A_neural_wrong.device)[None, :, :]
    f_pairs = f_supp[:, :, None] & f_supp[:, None, :] & ~eye
    l_null_quad = (A_neural_wrong.float().square() * f_pairs.float()).sum() / f_pairs.float().sum().clamp_min(1.0)

    # Direct foreign-vs-matched supervision on candidate-symmetric Spectrum-Support Gate:
    # Balanced 0.75 vs 0.50 gives Bayes-optimal g*(p) = p / (p + 1.5*(1-p)): ~0.90-0.97 on matched bags
    # (never starving duel_mlp / abs_axial early in training!) and <0.05 on foreign bags!
    if bag_spec_gate_right is not None and bag_spec_gate_wrong is not None:
        r_act = (valid.sum(dim=-1) > 1).float()
        f_act = foreign.float()
        rec_act = reciprocal.float()
        l_gate_f = (bag_spec_gate_wrong.float().square() * f_act).sum() / f_act.sum().clamp_min(1.0)
        l_gate_r = ((1.0 - bag_spec_gate_right.float()).square() * r_act).sum() / r_act.sum().clamp_min(1.0)
        l_gate_rec = ((1.0 - bag_spec_gate_wrong.float()).square() * rec_act).sum() / rec_act.sum().clamp_min(1.0)
        l_gate = 0.75 * l_gate_f + 0.50 * (l_gate_r + 0.5 * l_gate_rec)
        gate_r_mean = (bag_spec_gate_right.float() * r_act).sum() / r_act.sum().clamp_min(1.0)
        gate_f_mean = (bag_spec_gate_wrong.float() * f_act).sum() / f_act.sum().clamp_min(1.0)
    else:
        l_gate = l_standalone.new_zeros(())
        gate_r_mean = l_standalone.new_zeros(())
        gate_f_mean = l_standalone.new_zeros(())

    if rel_logit is not None and group_real is not None:
        l_rel = (rel_logit.float().square() * group_real.float()).sum() / group_real.float().sum().clamp_min(1.0)
    else:
        l_rel = l_standalone.new_zeros(())

    total = (
        l_standalone
        + 0.5 * l_pair
        + 0.5 * l_anchor
        + 0.5 * l_recip
        + 1.5 * l_null_ent
        + 3.0 * l_null_quad
        + l_gate
        + 0.05 * l_rel
    )
    parts = {
        "total": total.detach(),
        "standalone": l_standalone.detach(),
        "pair": l_pair.detach(),
        "anchor": l_anchor.detach(),
        "recip": l_recip.detach(),
        "null_ent": l_null_ent.detach(),
        "null_quad": l_null_quad.detach(),
        "gate_r": gate_r_mean.detach(),
        "gate_f": gate_f_mean.detach(),
    }
    return total, parts
