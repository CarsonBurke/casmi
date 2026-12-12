"""Forward-v5-Contrastive: Head-1-only peak-level contrastive forward model with shift-invariant SwapGuard.

Warm-starts directly from `runs/forward/v5-physics-v3/ema_fixed.pt`, attaches a zero-init
`LatentCEEstimator` for unknown-CE scans (`CE=NaN`), and trains Head 1 directly on V4-clean
`lists-s3-strict` same-formula bags (`K=24`) with:
  1. Same-formula listwise contrastive `bilateral_ll` loss (`L_list_fwd`) with full gradient
     reaching the molecule GNN (`forward_v5.mol`) + fragment cascade (`forward_v5.frag_set`) + kinetics.
  2. Peak-level contrastive margin loss (`L_peak_contrast`) on differentiable `peak_signal`
     over diagnostic peaks separating truth from its hardest same-formula rival.
  3. Shift-invariant SwapGuard regularization (`L_fwd_perm`) directly on `bilateral_ll`
     (`perm <= 0.095`, `median_rho <= 0.14` on `NP500-k64`) preventing corpus/catalog shortcuts.
  4. Live generative truth-scan bilateral NLL (`L_bilat_gen`) + gentle L2-SP anchor (`L_l2sp`).
  5. Auxiliary `LatentCEEstimator` Huber supervision (`ce_drop_prob=0.25, ce_aux_weight=0.15`).

Strictly compliant: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` in
chemistry, strict V4 zero-exposure, NEVER touches sealed H2.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.e2s.gpumatch import expand, segments
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import ITEMS
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    segment_lse_2d,
)
from casmi.kernels.gather import gather
from casmi.kernels.match_lik import _compact_op, _edge_op, match_likelihood
from casmi.specduel.model import _seg_sum
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import (
    ROOT,
    FastBagPacker,
    compute_domain_bag_weights,
)
from casmi.specuni.eval import mrr25_denom, mrr25_per_query, paired_family_bootstrap
from casmi.specuni.losses import _L2SPAnchors, compute_l2sp
from casmi.specuni.model import LatentCEEstimator, compute_scan_obs_stats
from casmi.specuni.train import (
    KMINE2_PACKED,
    KMINE2_SPECTRA,
    S3_STRICT_DIR,
    V5_CKPT,
    V5_RUN_DIR,
    _AsyncDevicePrefetcher,
    _build_adduct_map,
    _enable_cuda_fast_math,
    _load_s3_bags,
    _move_to_dev,
    _parse_domain_weights,
    _PrefetchBatches,
)


@dataclass
class ForwardContrastiveConfig:
    """Configuration for `ForwardContrastiveV5` (Head-1-only ForwardPhysicsV5 + LatentCEEstimator)."""

    v5: dict = field(default_factory=dict)
    adducts: list[str] = field(default_factory=list)
    use_latent_ce: bool = True
    ce_drop_prob: float = 0.25
    ce_aux_weight: float = 0.15
    p_max: int = 160
    s_max: int = 12

    @classmethod
    def from_v5_run_dir(
        cls,
        run_dir: Path,
        *,
        use_latent_ce: bool = True,
        ce_drop_prob: float = 0.25,
        ce_aux_weight: float = 0.15,
    ) -> ForwardContrastiveConfig:
        uni_cfg = SpecUniConfig.from_v5_run_dir(run_dir)
        v5_cfg = uni_cfg.to_physics_v5_config()
        return cls(
            v5=asdict(v5_cfg),
            adducts=list(uni_cfg.adducts),
            use_latent_ce=bool(use_latent_ce),
            ce_drop_prob=float(ce_drop_prob),
            ce_aux_weight=float(ce_aux_weight),
        )

    def to_physics_v5_config(self) -> PhysicsV5Config:
        return PhysicsV5Config(**self.v5)


class ForwardContrastiveOut(NamedTuple):
    ll_fwd: torch.Tensor  # (B_r, C) float32 right-bag bilateral LL
    ll_fwd_perm: torch.Tensor | None  # (B_p, C) float32 wrong-spectrum bilateral LL
    bilateral_ll_inst: torch.Tensor  # (S,) float32 per-instance bilateral LL
    spec_ll_inst: torch.Tensor  # (S,) float32 per-instance spec LL
    peak_signal: torch.Tensor  # (Q,) float32 differentiable gate-free per-peak log density
    noise: torch.Tensor  # (Q,) float32 candidate-blind per-peak noise gate logit
    log_range: torch.Tensor  # (S,) float32 per-instance log m/z range
    peak_spec: torch.Tensor  # (Q,) int64 peak -> instance index
    w_safe: torch.Tensor  # (Q,) float32 grass-safe peak weights
    group_bag: torch.Tensor  # (G,) int64
    group_real: torch.Tensor  # (G,) bool
    gpeak_group: torch.Tensor  # (G_peaks,) int64
    gpeak_valid: torch.Tensor  # (G_peaks,) bool
    gp_idx: torch.Tensor  # (G_peaks, C) int64
    rep_gp: torch.Tensor  # (G_peaks,) int64
    ce_hat: torch.Tensor | None = None
    ce_true_eff: torch.Tensor | None = None
    ce_has_true: torch.Tensor | None = None


class ForwardContrastiveLossOut(NamedTuple):
    total: torch.Tensor
    l_list: torch.Tensor
    l_peak: torch.Tensor
    l_bilat_gen: torch.Tensor
    l_fwd_perm: torch.Tensor
    l_l2sp: torch.Tensor
    l_ce_aux: torch.Tensor


class ForwardContrastiveV5(nn.Module):
    """Lightweight Head-1-only wrapper: `ForwardPhysicsV5` (~7.87M) + optional `LatentCEEstimator` (~5k)."""

    def __init__(self, cfg: ForwardContrastiveConfig):
        super().__init__()
        self.cfg = cfg
        v5_cfg = cfg.to_physics_v5_config()
        self.forward_v5 = ForwardPhysicsV5(v5_cfg)
        self.latent_ce_est = (
            LatentCEEstimator(n_energies=v5_cfg.n_energies) if cfg.use_latent_ce else None
        )

    def load_forward_v5_warm_start(self, ckpt_path: Path) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = (
            ck["weights"]
            if isinstance(ck, dict) and "weights" in ck
            else (
                ck["forward_v5"]
                if isinstance(ck, dict) and "forward_v5" in ck
                else (ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
            )
        )
        missing, unexpected = self.forward_v5.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Forward-v5 warm-start mismatch: missing={missing}, unexpected={unexpected}")

    def forward_head1_raw(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        meta: dict[str, torch.Tensor],
        *,
        hits: int = 4,
        pair_chunk: int = 400_000,
    ) -> ForwardContrastiveOut:
        """Single-pass Head-1-only forward over `B_tot = B_r + B_p` bags (zero Head 2/3/4, zero WL, zero sync)."""
        fwd = self.forward_v5
        dev = raw["n"].device
        batch, physical = expand(raw, shape)
        if "peak_feat" not in batch:
            s_peaks = raw["s_peaks"].long()
            up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
            up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
            up_feat = gpu_peak_features(
                raw["p_mz"].double(),
                raw["p_w"].float(),
                up_spec_pad,
                raw["s_pmz"].double(),
                s_peaks,
            )
            up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
            batch["peak_feat"] = up_feat[physical["peak_u"].long()]

        # Training-only consistent per-unique-scan CE=NaN dropout
        ce_orig: torch.Tensor | None = None
        ce_drop_p = float(self.cfg.ce_drop_prob)
        if self.training and ce_drop_p > 0.0 and self.latent_ce_est is not None:
            Su_n = int(shape.uspectra)
            drop_u = torch.rand(Su_n, device=dev) < ce_drop_p
            ce_orig = batch["ce"]
            i_spec_s = raw["i_spec"].long().clamp(0, max(0, Su_n - 1))
            drop_inst = drop_u[i_spec_s]
            batch = dict(batch)
            batch["ce"] = torch.where(drop_inst[:, None], torch.full_like(ce_orig, float("nan")), ce_orig)

        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        full = batch | physical
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        R = row_spec.shape[0]
        S = int(shape.spectra)
        Q = int(shape.peaks)

        ce_hat: torch.Tensor | None = None
        ce_true_eff: torch.Tensor | None = None
        ce_has_true: torch.Tensor | None = None

        with torch.autocast(dev.type, enabled=False):
            ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
            w_safe, f_obs = grass_safe_weights(
                batch["peak_w"], batch["peak_spec"], batch["spec_valid"], fwd.cfg.grass_tau, presorted=True
            )
            if self.latent_ce_est is not None:
                ps_inst = indexed["peak_spec"]
                pv_inst = (
                    (ps_inst >= 0)
                    & (ps_inst < S)
                    & batch["spec_valid"][ps_inst.clamp(0, max(0, S - 1))]
                    & (batch["peak_w"] > 0)
                )
                breakdown_feat, _ = compute_scan_obs_stats(
                    full["peak_mz"],
                    batch["peak_w"],
                    pv_inst,
                    ps_inst,
                    batch["precursor_mz"],
                    full["spec_charge"],
                    S,
                    presorted=True,
                )
                nan_ce = torch.full_like(indexed["ce"], float("nan"))
                base_ce_quad, _, base_log_pi, _ = fwd.obs.calibrate_ce(
                    nan_ce, indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_latent, log_pi_latent, ce_hat = self.latent_ce_est(
                    breakdown_feat, base_ce_quad, base_log_pi
                )
                is_known_ce = has_ce > 0.5
                ce_eff = torch.where(is_known_ce[:, None], ce_eff, ce_latent)
                log_pi = torch.where(is_known_ce[:, None], log_pi, log_pi_latent)
                ce_ref = indexed["ce"] if ce_orig is None else ce_orig
                with torch.no_grad():
                    ce_eff_o, live_o, log_pi_o, has_ce_o = fwd.obs.calibrate_ce(
                        ce_ref, indexed["precursor_mz"], indexed["domain_id"]
                    )
                    pi_o = torch.where(live_o, torch.exp(log_pi_o.clamp(min=-30.0)), torch.zeros_like(ce_eff_o))
                    ce_true_eff = (pi_o * torch.where(live_o, ce_eff_o, torch.zeros_like(ce_eff_o))).sum(dim=-1)
                    ce_has_true = (has_ce_o > 0.5).float() * batch["spec_valid"].float()

            cond_base = fwd.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
            gamma_base, beta_base = fwd.film(cond_base).chunk(2, dim=-1)
            gamma_e, beta_e = fwd.energy_cond(ce_eff, has_ce)

        # Shared pure-graph MoleculeEncoder + FragmentEncoding + 2L FragmentCascadeBlock (O(N_mol))
        frag, glob = fwd.fragment_states(indexed)
        projected = fwd.frag_proj(frag)
        if fwd.cfg.frag_layers:
            projected = fwd.fragment_context(projected, indexed, glob)

        K_E = ce_eff.shape[1]
        use_ckpt = fwd.cfg.checkpoint_energies and self.training and torch.is_grad_enabled()
        pair_frag_idx = indexed["pair_frag"]
        n_pairs = int(pair_frag_idx.shape[0])
        gb_spec = torch.cat((gamma_base, beta_base), dim=-1)

        if not self.training and n_pairs > pair_chunk:
            row_logits_k = torch.full((K_E, R, ITEMS), -torch.inf, dtype=torch.float32, device=dev)
            for p0 in range(0, n_pairs, pair_chunk):
                p1 = min(p0 + pair_chunk, n_pairs)
                ps_c = pair_spec[p0:p1]
                pf_c = pair_frag_idx[p0:p1]
                pr_c = pair_row[p0:p1]
                px_c = gather(projected, pf_c)
                gb_c = gather(gb_spec, ps_c, presorted=False)
                g_c, b_c = gb_c.chunk(2, dim=-1)
                hp_c = px_c * (1.0 + torch.tanh(g_c)) + b_c
                hi_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                with torch.autocast(dev.type, enabled=False):
                    for k in range(K_E):
                        ck = fwd._energy_capped(hi_c, gamma_e[:, k], beta_e[:, k], ps_c)
                        sub = segment_lse_2d(ck, pr_c, R, presorted=False, all_finite=False)
                        row_logits_k[k] = torch.logaddexp(row_logits_k[k], sub)
        else:
            pair_x = gather(projected, pair_frag_idx)
            gb_base = gather(gb_spec, pair_spec, presorted=True)
            g_base, b_base = gb_base.chunk(2, dim=-1)
            h_pair = pair_x * (1.0 + torch.tanh(g_base)) + b_base
            h_in = h_pair if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(h_pair)
            per_k = []
            for k in range(K_E):
                gk, bk = gamma_e[:, k], beta_e[:, k]
                if use_ckpt:
                    ck = grad_checkpoint(fwd._energy_capped, h_in, gk, bk, pair_spec, use_reentrant=False)
                else:
                    ck = fwd._energy_capped(h_in, gk, bk, pair_spec)
                per_k.append(ck)
            with torch.autocast(dev.type, enabled=False):
                capped_all = per_k[0] if K_E == 1 else torch.cat(per_k, dim=-1)
                pooled = segment_lse_2d(capped_all, pair_row, R, presorted=True, all_finite=True)
                row_logits_k = pooled.view(R, K_E, ITEMS).permute(1, 0, 2)

        noise = fwd.noise_logits(indexed, cond_base, ce_eff=ce_eff, live=live, has_ce=has_ce).contiguous()

        with torch.autocast(dev.type, enabled=False):
            if dev.type == "cuda":
                iv, ep, ei, dm, emz, info = _compact_op(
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
                    shape.edges,
                    hits,
                    None,
                    None,
                )
                log_p_det, item_valid = fwd.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    row_spec,
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                )
                transpose = torch.is_grad_enabled() and any(
                    x.requires_grad
                    for x in (log_p_det, noise, fwd.obs.offset_ppm, fwd.obs.log_sigma_ppm, fwd.obs.log_sigma_abs)
                )
                edge_out, _, peak_signal, *_ = _edge_op(
                    log_p_det.contiguous(),
                    noise.contiguous(),
                    iv,
                    full["row_spec"],
                    full["peak_spec"],
                    w_safe.contiguous(),
                    full["domain_id"],
                    full["mode"],
                    full["log_range"],
                    ep,
                    ei,
                    dm,
                    emz,
                    fwd.obs.offset_ppm,
                    fwd.obs.log_sigma_ppm,
                    fwd.obs.log_sigma_abs,
                    full["spec_valid"],
                    None,
                    True,
                    transpose,
                    True,
                )
                spec_ll = edge_out[:, 0]
                e_item = ei.long()
                n_edges = info[0]
            else:
                all_bits = torch.full((R,), (1 << ITEMS) - 1, dtype=torch.int64, device=dev)
                log_p_all, _ = fwd.combine_energies_and_observe(
                    row_logits_k,
                    all_bits,
                    full["row_mass"],
                    full["spec_pmz"],
                    row_spec,
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                )
                measured = match_likelihood(
                    full | {"peak_w": w_safe},
                    log_p_all.contiguous(),
                    noise,
                    fwd.obs.offset_ppm,
                    fwd.obs.log_sigma_ppm,
                    fwd.obs.log_sigma_abs,
                    edges=shape.edges,
                    hits=hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=True,
                )
                iv = measured["item_valid"]
                log_p_det, item_valid = fwd.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    row_spec,
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                )
                spec_ll = measured["spec_ll"]
                peak_signal = measured["peak_signal"]
                e_item = measured["e_item"].long()
                n_edges = measured["edges"]

            smooth_log_m, _ = fwd.censored_absence_score(
                log_p_det, item_valid, e_item, n_edges, row_spec, full["spec_valid"], presorted=True
            )
            bilateral_ll = spec_ll + fwd.cfg.absence_weight * smooth_log_m

            # Aggregate bilateral_ll across scans per (bag, cand)
            cand_valid = meta["cand_valid"]
            B_tot, C = cand_valid.shape
            B_r = int(meta.get("b_right", B_tot))
            B_p = int(meta.get("b_perm", 0))
            inst_to_bag = meta["inst_to_bag"]
            inst_to_cand = meta["inst_to_cand"]
            inst_valid = meta["inst_valid"]

            flat_bc = (inst_to_bag.clamp(0, B_tot - 1) * C + inst_to_cand.clamp(0, C - 1)).long()
            iv_f = inst_valid.float()
            cnt_bc = torch.zeros(B_tot * C, dtype=torch.float32, device=dev).scatter_add_(0, flat_bc, iv_f).clamp(min=1.0)
            ll_sum = torch.zeros(B_tot * C, dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc, bilateral_ll.float() * iv_f
            )
            ll_all = torch.where(cand_valid, (ll_sum / cnt_bc).view(B_tot, C), torch.zeros((B_tot, C), device=dev))
            ll_right = ll_all[:B_r]
            ll_perm = ll_all[B_r : B_r + B_p] if B_p > 0 else None

            # Cross-candidate observed-peak alignment for L_peak_contrast (zero sync!)
            G = int(meta["group_bag"].shape[0])
            inst_group = meta["inst_group"]
            gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=dev)
            gv_flat = torch.zeros(((G + 1) * C,), dtype=torch.bool, device=dev)
            slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_to_cand.clamp(0, C - 1), G * C)
            gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
            gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
            group_inst = gi_flat[: G * C].view(G, C)
            group_valid = gv_flat[: G * C].view(G, C) & meta["group_real"][:, None]

            s_peaks = raw["s_peaks"].long()
            g_npk = torch.where(meta["group_real"], s_peaks[meta["group_spec"].clamp(0, shape.uspectra - 1)], 0)
            gpeaks_cap = int(meta["gpeaks_cap"]) if "gpeaks_cap" in meta else max(int(g_npk.sum().item()), 1)
            gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)

            inst_isp = torch.where(inst_valid, raw["i_spec"].long(), 0)
            inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
            inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk

            inst_rk = group_inst[gpeak_group, :]
            gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)
            first_v = group_valid.float().argmax(dim=-1)
            rep_gp = gp_idx[torch.arange(gpeaks_cap, device=dev), first_v[gpeak_group]]

        return ForwardContrastiveOut(
            ll_fwd=ll_right,
            ll_fwd_perm=ll_perm,
            bilateral_ll_inst=bilateral_ll,
            spec_ll_inst=spec_ll,
            peak_signal=peak_signal,
            noise=noise,
            log_range=batch["log_range"].float(),
            peak_spec=indexed["peak_spec"],
            w_safe=w_safe,
            group_bag=meta["group_bag"],
            group_real=meta["group_real"],
            gpeak_group=gpeak_group,
            gpeak_valid=gpeak_valid,
            gp_idx=gp_idx,
            rep_gp=rep_gp,
            ce_hat=ce_hat,
            ce_true_eff=ce_true_eff,
            ce_has_true=ce_has_true,
        )


def same_formula_listwise_loss(
    score: torch.Tensor,  # (B_r, C)
    truth_idx: torch.Tensor,  # (B_r,)
    cand_valid: torch.Tensor,  # (B_r, C)
    cand_formula_id: torch.Tensor,  # (B_r, C)
    bag_has_truth: torch.Tensor,  # (B_r,)
    active: torch.Tensor,  # (B_r,)
) -> torch.Tensor:
    """Same-formula listwise NLL over present bags (falls back to all valid candidates if <2 share truth's formula)."""
    B_r, C = score.shape
    tgt = truth_idx.clamp(0, C - 1)
    t_fid = cand_formula_id.gather(1, tgt[:, None])
    sf_mask = cand_valid & (cand_formula_id == t_fid)
    use_sf = sf_mask.sum(dim=-1) >= 2
    eff_valid = torch.where(use_sf[:, None], sf_mask, cand_valid)
    has_t = active.bool() & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < C) & (eff_valid.sum(dim=-1) >= 2)
    masked = score.float().masked_fill(~eff_valid, -1e9)
    ce = F.cross_entropy(masked, tgt, reduction="none")
    return (ce * has_t.float()).sum() / has_t.float().sum().clamp(min=1.0)


def peak_level_contrastive_loss(
    out: ForwardContrastiveOut,
    *,
    truth_idx: torch.Tensor,  # (B_r,)
    cand_valid: torch.Tensor,  # (B_r, C)
    cand_formula_id: torch.Tensor,  # (B_r, C)
    bag_has_truth: torch.Tensor,  # (B_r,)
    active: torch.Tensor,  # (B_r,)
    margin: float = 1.5,
    diff_thresh: float = 0.05,
) -> torch.Tensor:
    """Intensity-weighted smooth-hinge peak-level contrastive margin loss vs hardest same-formula rival.

    For every observed peak `p` where truth `t` and hardest same-formula rival `r*` differ in
    differentiable `peak_gain = softplus(peak_signal + log_range - noise.detach())` (`|g_t - g_r| > diff_thresh`),
    pushes `g_t(p) - g_r(p) >= margin` with grass-safe weights normalized over each scan's diagnostic peaks.
    """
    B_r, C = out.ll_fwd.shape
    dev = out.ll_fwd.device
    tgt = truth_idx.clamp(0, C - 1)
    col_ar = torch.arange(C, device=dev)[None, :]
    t_fid = cand_formula_id.gather(1, tgt[:, None])

    is_rival = cand_valid & (col_ar != tgt[:, None])
    is_sf_rival = is_rival & (cand_formula_id == t_fid)
    has_sf = is_sf_rival.any(dim=-1)
    rival_pool = torch.where(has_sf[:, None], is_sf_rival, is_rival)
    has_t = active.bool() & bag_has_truth.bool() & (truth_idx >= 0) & (truth_idx < C) & cand_valid.gather(1, tgt[:, None]).squeeze(1)
    has_rival = has_t & rival_pool.any(dim=-1)

    rival_scores = out.ll_fwd.detach().float().masked_fill(~rival_pool, -1e9)
    hard_r = rival_scores.argmax(dim=-1)  # (B_r,)

    sig_fin = torch.isfinite(out.peak_signal)
    safe_sig = torch.where(sig_fin, out.peak_signal.float(), torch.zeros_like(out.peak_signal, dtype=torch.float32))
    log_ratio = safe_sig + out.log_range[out.peak_spec] - out.noise.detach().float()
    peak_gain = torch.where(sig_fin, F.softplus(log_ratio), torch.zeros_like(safe_sig))

    G = int(out.group_bag.shape[0])
    b_p = out.group_bag[out.gpeak_group]
    p_right = out.gpeak_valid & out.group_real[out.gpeak_group] & (b_p < B_r)
    b_safe = b_p.clamp(0, max(0, B_r - 1))

    t_c = tgt[b_safe]
    r_c = hard_r[b_safe]
    idx_t = out.gp_idx.gather(1, t_c[:, None]).squeeze(1)
    idx_r = out.gp_idx.gather(1, r_c[:, None]).squeeze(1)

    g_t = peak_gain[idx_t]
    g_r = peak_gain[idx_r]
    s_t = sig_fin[idx_t]
    s_r = sig_fin[idx_r]
    diff = g_t - g_r

    diag_mask = p_right & has_rival[b_safe] & (s_t | s_r) & (diff.detach().abs() > float(diff_thresh))
    w_p = torch.where(diag_mask, out.w_safe[out.rep_gp].float().clamp(min=0.0), torch.zeros_like(diff))
    g_wsum = _seg_sum(w_p, out.gpeak_group, G, presorted=True)
    g_right = out.group_real & (out.group_bag < B_r) & has_rival[out.group_bag.clamp(0, max(0, B_r - 1))]
    has_diag_g = (g_wsum > 1e-8) & g_right

    w_norm = torch.where(diag_mask, w_p / g_wsum[out.gpeak_group].clamp(min=1e-8), torch.zeros_like(w_p))
    per_peak_loss = F.softplus(float(margin) - diff)
    g_loss = _seg_sum(w_norm * per_peak_loss, out.gpeak_group, G, presorted=True)
    return (g_loss * has_diag_g.float()).sum() / has_diag_g.float().sum().clamp(min=1.0)


def fwd_swapguard_loss(
    ll_right: torch.Tensor,  # (B_r, C)
    ll_perm: torch.Tensor | None,  # (B_p, C)
    cand_valid_perm: torch.Tensor,  # (B_p, C)
    truth_idx: torch.Tensor,  # (B_r,)
    bag_has_truth: torch.Tensor,  # (B_r,)
    active: torch.Tensor,  # (B_r,)
    *,
    p_sd_floor: float = 0.05,
    var_weight: float = 1.0,
    truth_contrast_weight: float = 1.0,
    cov_weight: float = 0.5,
) -> torch.Tensor:
    """Shift-invariant SwapGuard anti-prior loss directly on `bilateral_ll` (no zero-mean offset penalty!)."""
    if ll_perm is None:
        return ll_right.new_zeros((), dtype=torch.float32)
    B_p, C = ll_perm.shape
    act = active[:B_p].bool() & cand_valid_perm[:B_p].any(dim=-1)
    cv = cand_valid_perm[:B_p] & act[:, None]
    r_r = ll_right[:B_p].detach().float()
    r_p = ll_perm.float()

    cnt = cv.float().sum(dim=-1, keepdim=True)
    cnt_c = cnt.clamp(min=1.0)
    has_two = cnt.squeeze(-1) >= 2.0

    r_mean = torch.where(cv, r_r, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    r_var = (torch.where(cv, (r_r - r_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    row_scale = torch.sqrt(r_var + 1e-6).detach().clamp(min=0.35)

    p_mean = torch.where(cv, r_p, 0.0).sum(dim=-1, keepdim=True) / cnt_c
    p_var = (torch.where(cv, (r_p - p_mean).square(), 0.0).sum(dim=-1, keepdim=True) / cnt_c).clamp(min=0.0)
    p_sd = torch.sqrt(p_var + 1e-8).detach().clamp(min=float(p_sd_floor))

    # 1. Shift-invariant within-bag variance under wrong spectrum (NO off_sq since LL is in nats ~ -5)
    dev_sq = torch.where(cv, ((r_p - p_mean) / row_scale).square(), 0.0).sum(dim=-1) / cnt_c.squeeze(-1)
    l_var = torch.where(act, dev_sq, 0.0).sum() / act.float().sum().clamp(min=1.0)

    # 2. Scale-normalized truth-vs-decoy contrast under wrong spectrum
    has_t = act & bag_has_truth[:B_p].bool() & (truth_idx[:B_p] >= 0) & (truth_idx[:B_p] < C)
    tgt = truth_idx[:B_p].clamp(0, C - 1)
    col_ar = torch.arange(C, device=r_p.device)[None, :]
    is_t = has_t[:, None] & (col_ar == tgt[:, None]) & cv
    is_d = cv & (~is_t)
    d_cnt = is_d.float().sum(dim=-1)
    t_ok = is_t.any(dim=-1) & (d_cnt >= 1.0)
    t_val = torch.where(is_t, r_p, 0.0).sum(dim=-1)
    d_mean = torch.where(is_d, r_p, 0.0).sum(dim=-1) / d_cnt.clamp(min=1.0)
    t_z = (t_val - d_mean) / p_sd.squeeze(-1)
    l_truth = (t_z.square() * t_ok.float()).sum() / t_ok.float().sum().clamp(min=1.0)

    # 3. Squared Pearson correlation between detached right LL and wrong-spectrum LL
    r_z = torch.where(cv, (r_r - r_mean) / row_scale, 0.0)
    p_z = torch.where(cv, (r_p - p_mean) / p_sd, 0.0)
    cov = (r_z * p_z).sum(dim=-1) / cnt_c.squeeze(-1)
    l_cov = (cov.square() * has_two.float()).sum() / has_two.float().sum().clamp(min=1.0)

    return float(var_weight) * l_var + float(truth_contrast_weight) * l_truth + float(cov_weight) * l_cov


def compute_fwd_contrastive_loss(
    out: ForwardContrastiveOut,
    *,
    truth_idx: torch.Tensor,
    cand_valid: torch.Tensor,
    cand_formula_id: torch.Tensor,
    bag_has_truth: torch.Tensor,
    active: torch.Tensor,
    truth_inst_mask: torch.Tensor | None = None,
    cand_valid_perm: torch.Tensor | None = None,
    l2sp_anchors: list[tuple[nn.Parameter, torch.Tensor]] | None = None,
    peak_weight: float = 0.35,
    peak_margin: float = 1.5,
    peak_diff_thresh: float = 0.05,
    bilat_gen_weight: float = 0.35,
    perm_weight: float = 0.50,
    l2sp_weight: float = 0.02,
    ce_aux_weight: float = 0.15,
) -> ForwardContrastiveLossOut:
    """Complete Forward-v5-Contrastive training objective."""
    l_list = same_formula_listwise_loss(
        out.ll_fwd, truth_idx, cand_valid, cand_formula_id, bag_has_truth, active
    )
    l_peak = (
        peak_level_contrastive_loss(
            out,
            truth_idx=truth_idx,
            cand_valid=cand_valid,
            cand_formula_id=cand_formula_id,
            bag_has_truth=bag_has_truth,
            active=active,
            margin=peak_margin,
            diff_thresh=peak_diff_thresh,
        )
        if peak_weight > 0.0
        else out.ll_fwd.new_zeros((), dtype=torch.float32)
    )
    if truth_inst_mask is not None and bilat_gen_weight > 0.0:
        tm = truth_inst_mask.bool()
        l_bilat_gen = (
            -torch.where(tm, out.bilateral_ll_inst.float(), torch.zeros_like(out.bilateral_ll_inst, dtype=torch.float32)).sum()
            / tm.float().sum().clamp(min=1.0)
        )
    else:
        l_bilat_gen = out.ll_fwd.new_zeros((), dtype=torch.float32)

    cv_p = cand_valid if cand_valid_perm is None else cand_valid_perm
    l_fwd_perm = (
        fwd_swapguard_loss(out.ll_fwd, out.ll_fwd_perm, cv_p, truth_idx, bag_has_truth, active)
        if perm_weight > 0.0
        else out.ll_fwd.new_zeros((), dtype=torch.float32)
    )

    l_l2sp = compute_l2sp(l2sp_anchors) if l2sp_anchors else out.ll_fwd.new_zeros((), dtype=torch.float32)

    if (
        ce_aux_weight > 0.0
        and out.ce_hat is not None
        and out.ce_true_eff is not None
        and out.ce_has_true is not None
    ):
        ce_m = out.ce_has_true.float()
        ce_err = F.smooth_l1_loss(
            out.ce_hat.float() / 25.0,
            out.ce_true_eff.detach().float() / 25.0,
            beta=0.4,
            reduction="none",
        )
        l_ce_aux = (ce_err * ce_m).sum() / ce_m.sum().clamp(min=1.0)
    else:
        l_ce_aux = out.ll_fwd.new_zeros((), dtype=torch.float32)

    total = (
        l_list
        + float(peak_weight) * l_peak
        + float(bilat_gen_weight) * l_bilat_gen
        + float(perm_weight) * l_fwd_perm
        + float(l2sp_weight) * l_l2sp
        + float(ce_aux_weight) * l_ce_aux
    )
    return ForwardContrastiveLossOut(
        total=total,
        l_list=l_list,
        l_peak=l_peak,
        l_bilat_gen=l_bilat_gen,
        l_fwd_perm=l_fwd_perm,
        l_l2sp=l_l2sp,
        l_ce_aux=l_ce_aux,
    )


def build_fwd_contrastive_param_groups(
    model: ForwardContrastiveV5,
    *,
    base_lr: float = 3e-4,
    chem_lr_scale: float = 0.5,
    obs_lr_scale: float = 0.1,
    weight_decay: float = 0.02,
) -> list[dict]:
    """Param groups: LatentCE at 1.0x, GNN+Cascade+Kinetics at 0.5x, low-DOF Obs at 0.1x."""
    ce_d, ce_nd = [], []
    ch_d, ch_nd = [], []
    ob_d, ob_nd = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "ln" in name
        if name.startswith("latent_ce_est."):
            (ce_nd if is_nd else ce_d).append(p)
        elif name.startswith("forward_v5.obs."):
            (ob_nd if is_nd else ob_d).append(p)
        else:
            (ch_nd if is_nd else ch_d).append(p)
    groups = []
    for params, lr, wd in (
        (ce_d, base_lr, weight_decay),
        (ce_nd, base_lr, 0.0),
        (ch_d, base_lr * chem_lr_scale, weight_decay),
        (ch_nd, base_lr * chem_lr_scale, 0.0),
        (ob_d, base_lr * obs_lr_scale, weight_decay),
        (ob_nd, base_lr * obs_lr_scale, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return groups


def build_fwd_l2sp_anchors(model: ForwardContrastiveV5) -> _L2SPAnchors:
    pairs = [(p, p.detach().float().clone()) for p in model.forward_v5.parameters() if p.requires_grad]
    return _L2SPAnchors(pairs)


def _ema_update_fwd(
    ema: ForwardContrastiveV5,
    model: ForwardContrastiveV5,
    decay: float,
    *,
    _cache: tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
):
    with torch.no_grad():
        if _cache is None:
            ema_p = [p.data for p in ema.parameters()]
            mod_p = [p.data for p in model.parameters()]
            bufs = list(zip(ema.buffers(), model.buffers(), strict=True))
            _cache = (ema_p, mod_p, bufs)
        ema_p, mod_p, bufs = _cache
        if ema_p:
            torch._foreach_lerp_(ema_p, mod_p, 1.0 - decay)
        for be, bm in bufs:
            be.data.copy_(bm.data)
    return _cache


@torch.no_grad()
def score_head1_panel(
    model: ForwardContrastiveV5,
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    batch_queries: int = 8,
    s_max: int = 12,
) -> pl.DataFrame:
    """Fast Head-1-only FP16 panel scorer returning per-candidate `ll_fwd`."""
    from concurrent.futures import ThreadPoolExecutor

    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
    model.eval()

    if "formula" in cdf.columns:
        f_vocab = cdf.select("formula").unique(maintain_order=True).with_row_index("_fid")
        c_work = cdf.join(f_vocab, on="formula", how="left")
    else:
        c_work = cdf.with_columns(pl.lit(0, dtype=pl.Int64).alias("_fid"))

    agg_exprs = [
        pl.col("row").alias("_rows"),
        pl.col("_fid").alias("_fids"),
        pl.col("ik14").alias("_ik14"),
    ]
    if "is_true" in c_work.columns:
        agg_exprs.append(pl.col("is_true").alias("_is_true"))
    if "qid" in c_work.columns and id_col != "qid":
        agg_exprs.append(pl.col("qid").first().alias("_qid"))

    cg = c_work.group_by(id_col, maintain_order=True).agg(agg_exprs)
    spec_col = "spectra" if "spectra" in qdf.columns else "scans"
    q_sub = qdf.select(id_col, pl.col(spec_col).alias("_spectra"))
    joined = cg.join(q_sub, on=id_col, how="inner")

    bags_meta = []
    for r in joined.iter_rows(named=True):
        scans = [int(s) for s in r["_spectra"] if 0 <= int(s) < len(spectra.kept) and spectra.kept[int(s)]][:s_max]
        if not scans:
            continue
        bags_meta.append(
            {
                "id": int(r[id_col]),
                "qid": int(r["_qid"]) if "_qid" in r else int(r[id_col]),
                "rows": [int(x) for x in r["_rows"]],
                "formula_ids": [int(x) for x in r["_fids"]],
                "ik14": list(r["_ik14"]),
                "is_true": list(r["_is_true"]) if "_is_true" in r else [False] * len(r["_rows"]),
                "spectra": scans,
            }
        )

    out_rows: dict[str, list] = {id_col: [], "ik14": [], "row": [], "is_true": [], "ll_fwd": []}
    if id_col != "qid":
        out_rows["qid"] = []

    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max)
    use_fp16 = device.type == "cuda"
    chunks = [bags_meta[i0 : i0 + batch_queries] for i0 in range(0, len(bags_meta), batch_queries)]

    def _pack_chunk(ch: list[dict]):
        c_max = max(len(b["rows"]) for b in ch)
        return packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_fp16)

    with ThreadPoolExecutor(max_workers=1) as pack_pool:
        next_fut = pack_pool.submit(_pack_chunk, chunks[0]) if chunks else None
        for step_idx, chunk in enumerate(chunks):
            if use_fp16 and step_idx > 0 and step_idx % 25 == 0:
                torch.cuda.empty_cache()
            assert next_fut is not None
            raw_cpu, shape, meta_cpu = next_fut.result()
            if step_idx + 1 < len(chunks):
                next_fut = pack_pool.submit(_pack_chunk, chunks[step_idx + 1])
            raw = _move_to_dev(raw_cpu, device)
            meta = _move_to_dev(meta_cpu, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                out = model.forward_head1_raw(raw, shape, meta)
            ll_np = out.ll_fwd.float().cpu().numpy()
            del out, raw, meta
            for b_i, b in enumerate(chunk):
                n_c = len(b["rows"])
                out_rows[id_col].extend([b["id"]] * n_c)
                if id_col != "qid":
                    out_rows["qid"].extend([b["qid"]] * n_c)
                out_rows["ik14"].extend(b["ik14"])
                out_rows["row"].extend(b["rows"])
                out_rows["is_true"].extend(b["is_true"])
                out_rows["ll_fwd"].extend(ll_np[b_i, :n_c].tolist())

    return pl.DataFrame(out_rows)


def eval_head1_all_panels(
    model: ForwardContrastiveV5,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "contrastive",
    batch_queries: int = 8,
) -> tuple[dict, dict[str, pl.DataFrame]]:
    """Evaluate standalone Head-1 model on SwapGuard NP500-k64, NP500-k128, H1-k128, and W1 (strict & disj)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res: dict = {"tag": tag}
    dfs: dict[str, pl.DataFrame] = {}

    # 1. SwapGuard NP500-k64
    arch = ROOT / "data/tmp/verifier_20261122/np500"
    sg_dfs = {}
    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        sc = score_head1_panel(model, qdf, sub, tdir / "spectra", tdir / "packed", device, id_col="qid", batch_queries=batch_queries)
        sc.write_parquet(out_dir / f"{tag}_np500_{name}_k64.parquet")
        sg_dfs[name] = sc

    rt, pm = sg_dfs["table"], sg_dfs["table_perm"]
    rp = rt.select("qid", "ik14", "is_true", pl.col("ll_fwd").alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col("ll_fwd").alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", "ll_fwd", 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", "ll_fwd", 500)
    res["swapguard_k64"] = {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
        "strict_target_pass": bool(mrr_p <= 0.095 and med_rho <= 0.140),
    }
    dfs["sg_right"] = rt
    dfs["sg_perm"] = pm
    print(f"[eval:{tag}] SWAPGUARD: {json.dumps(res['swapguard_k64'])}", flush=True)

    # 2. NP500-k128
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    t_np0 = time.monotonic()
    np_sc = score_head1_panel(
        model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=batch_queries,
    )
    np_wall = time.monotonic() - t_np0
    np_sc.write_parquet(out_dir / f"{tag}_np500_k128.parquet")
    res["np500_k128"] = {
        "mrr25": round(mrr25_denom(np_sc, "bag_id", "is_true", "ll_fwd", np_lbl_b.height), 5),
        "wall_s_5090": round(np_wall, 2),
        "ms_per_query_5090": round(1000.0 * np_wall / max(1, np_lbl_b.height), 1),
    }
    dfs["np500_k128"] = np_sc
    print(f"[eval:{tag}] NP500-k128: {json.dumps(res['np500_k128'])}", flush=True)

    # 3. H1-k128
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    h1_ids = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
    h1_c = (
        pl.read_parquet(h1_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(h1_ids))
        .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t_h10 = time.monotonic()
    h1_sc = score_head1_panel(
        model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=1,
    )
    h1_wall = time.monotonic() - t_h10
    h1_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    h1_sc.write_parquet(out_dir / f"{tag}_h1_k128.parquet")
    res["h1_k128"] = {
        "mrr25": round(mrr25_denom(h1_sc, "bag_id", "is_true", "ll_fwd", h1_lbl_b.height), 5),
        "wall_s_5090": round(h1_wall, 2),
        "peak_vram_gib": round(h1_vram, 3),
    }
    dfs["h1_k128"] = h1_sc
    print(f"[eval:{tag}] H1-k128: {json.dumps(res['h1_k128'])}", flush=True)

    # 4. W1 (strict_2736 + disjoint_1713 + w1_pool_np)
    w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_sc = score_head1_panel(
        model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
        device, id_col="bag_id", batch_queries=batch_queries,
    )
    w1_sc.write_parquet(out_dir / f"{tag}_w1.parquet")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    pack = load_w1(ROOT / "data", include_v3=True)
    agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col("ll_fwd").max().alias("_sc"))
    df_w1 = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
    per = rank_w1(pack.queries, df_w1, ("_sc",))
    strict = per.filter("guarded")
    disj = strict.filter(~pl.col("any_candidate_identity_donor"))
    np_sub = strict.filter(pl.col("pool") == "np")
    res["w1"] = {
        "strict_2736": round(float(strict["_sc"].mean()), 5),
        "disjoint_1713": round(float(disj["_sc"].mean()), 5),
        "w1_pool_np": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
    }
    dfs["w1_per"] = per
    print(f"[eval:{tag}] W1: {json.dumps(res['w1'])}", flush=True)
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    return res, dfs


def compute_paired_cis(new_dfs: dict[str, pl.DataFrame], ref_dfs: dict[str, pl.DataFrame]) -> dict:
    """Paired 5,000-draw family-cluster bootstrap CIs of `new` vs `ref` across all panels."""
    cis: dict = {}
    for key, q_col in (("sg_right", "qid"), ("np500_k128", "bag_id"), ("h1_k128", "bag_id")):
        a = mrr25_per_query(new_dfs[key], q_col, "is_true", "ll_fwd").rename({"mrr25": "m_new"})
        b = mrr25_per_query(ref_dfs[key], q_col, "is_true", "ll_fwd").rename({"mrr25": "m_ref"})
        j = a.join(b, on=q_col, how="inner")
        cis[key] = paired_family_bootstrap(j["m_new"].to_numpy(), j["m_ref"].to_numpy(), j[q_col].to_numpy())
    # W1 strict & disj (clustered by family/ik14 if present else bag_id)
    p_new = new_dfs["w1_per"].filter("guarded")
    p_ref = ref_dfs["w1_per"].filter("guarded")
    fam_col = "family" if "family" in p_new.columns else ("true_ik14" if "true_ik14" in p_new.columns else "bag_id")
    for sname, filt in (("w1_strict", None), ("w1_disj", ~pl.col("any_candidate_identity_donor"))):
        pn = p_new.filter(filt) if filt is not None else p_new
        pr = p_ref.filter(filt) if filt is not None else p_ref
        j = pn.select("bag_id", fam_col, pl.col("_sc").alias("m_new")).join(
            pr.select("bag_id", pl.col("_sc").alias("m_ref")), on="bag_id", how="inner"
        )
        cis[sname] = paired_family_bootstrap(j["m_new"].to_numpy(), j["m_ref"].to_numpy(), j[fam_col].to_numpy())
    return cis


def run_train_and_eval(args: argparse.Namespace) -> None:
    """Single combined GPU job: 8k steps Head-1-only contrastive training + 5-panel eval vs v5-physics-v3."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ForwardContrastiveConfig.from_v5_run_dir(
        V5_RUN_DIR,
        use_latent_ce=not args.no_latent_ce,
        ce_drop_prob=args.ce_drop_prob,
        ce_aux_weight=args.ce_aux_weight,
    )
    model = ForwardContrastiveV5(cfg).to(device)
    model.load_forward_v5_warm_start(V5_CKPT)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[fwd5-contrastive] initialized from {V5_CKPT} (params={n_params:,}, latent_ce={cfg.use_latent_ce}, "
        f"ce_drop={cfg.ce_drop_prob}, ce_aux={cfg.ce_aux_weight})",
        flush=True,
    )

    anchors = build_fwd_l2sp_anchors(model)
    param_groups = build_fwd_contrastive_param_groups(
        model,
        base_lr=args.lr,
        chem_lr_scale=args.chem_lr_scale,
        obs_lr_scale=args.obs_lr_scale,
        weight_decay=args.weight_decay,
    )
    opt = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    base_lrs = [g["lr"] for g in opt.param_groups]

    store = PackedStore(KMINE2_PACKED)
    spectra = PackedSpectra.load(KMINE2_SPECTRA)
    adduct_map = _build_adduct_map(spectra, cfg.adducts)
    fit_bags = _load_s3_bags(S3_STRICT_DIR, split="fit", max_cands=args.cands, max_scans=args.train_s_max, seed=args.seed)
    bag_weights = None
    if args.domain_rebalance:
        bag_weights, dom_summary = compute_domain_bag_weights(
            fit_bags, spectra, _parse_domain_weights(args.domain_weights)
        )
        print(f"[fwd5-contrastive] domain-rebalanced sampling: {json.dumps(dom_summary)}", flush=True)
    print(
        f"[fwd5-contrastive] loaded {len(fit_bags):,} S3 fit bags (K<={args.cands}, S<={args.train_s_max}, "
        f"B={args.batch_bags}, perm_b={args.perm_b})",
        flush=True,
    )

    B = args.batch_bags
    perm_b = args.perm_b
    total_steps = args.total_steps
    warmup = min(400, max(1, total_steps // 10))
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=cfg.p_max)
    pf = _AsyncDevicePrefetcher(
        _PrefetchBatches(
            packer,
            fit_bags,
            batch_bags=B,
            c_max=args.cands,
            s_max=args.train_s_max,
            perm_b=perm_b,
            seed=args.seed,
            n_workers=4,
            q_size=8,
            pin=(device.type == "cuda"),
            bag_weights=bag_weights,
        ),
        device,
    )

    log_path = out_dir / "steps.jsonl"
    ema_cache = None
    t0 = time.monotonic()
    t_win = t0
    step_win = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def _save(step_now: int, final: bool = False) -> None:
        raw_e = ema.state_dict()
        fwd_e = ema.forward_v5.state_dict()
        fname = "ema_contrastive.pt" if final else f"ema_step{step_now}.pt"
        save_atomic(
            {
                "config": asdict(cfg),
                "step": step_now,
                "model": raw_e,
                "forward_v5": fwd_e,
                "latent_ce_est": ema.latent_ce_est.state_dict() if ema.latent_ce_est is not None else None,
            },
            out_dir / fname,
        )
        if final:
            # Drop-in ForwardPhysicsV5 checkpoint loadable directly by SpecUni.load_forward_v5_warm_start!
            save_atomic(
                {"config": cfg.v5, "adducts": cfg.adducts, "step": step_now, "weights": fwd_e, "model": fwd_e},
                out_dir / "ema_forward_v5.pt",
            )

    model.train()
    try:
        for step in range(1, total_steps + 1):
            if step <= warmup:
                lr_fac = step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_fac = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * lr_fac

            raw, shape, meta = pf.next_batch()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_head1_raw(raw, shape, meta)
                loss_out = compute_fwd_contrastive_loss(
                    out,
                    truth_idx=meta["truth_idx"][:B],
                    cand_valid=meta["cand_valid"][:B],
                    cand_formula_id=meta["cand_formula_id"][:B],
                    bag_has_truth=meta["bag_has_truth"][:B],
                    active=torch.ones(B, dtype=torch.bool, device=device),
                    truth_inst_mask=meta["inst_is_truth"],
                    cand_valid_perm=meta["cand_valid"][B : B + perm_b] if perm_b > 0 else None,
                    l2sp_anchors=anchors,
                    peak_weight=args.peak_weight,
                    peak_margin=args.peak_margin,
                    peak_diff_thresh=args.peak_diff_thresh,
                    bilat_gen_weight=args.bilat_gen_weight,
                    perm_weight=args.perm_weight,
                    l2sp_weight=args.l2sp_weight,
                    ce_aux_weight=cfg.ce_aux_weight,
                )
            loss_out.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            ema_cache = _ema_update_fwd(ema, model, decay=args.ema_decay, _cache=ema_cache)

            if step % 100 == 0 and device.type == "cuda" and torch.cuda.memory_reserved(device) > 12 * (1024**3):
                torch.cuda.empty_cache()
            if step % 500 == 0:
                release_random()
            if step == 20 or step % 100 == 0 or step == total_steps:
                now = time.monotonic()
                el = now - t0
                win_ms = 1000.0 * (now - t_win) / max(1, step - step_win)
                t_win = now
                step_win = step
                vram_g = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
                rec = {
                    "step": step,
                    "lr_chem": round(opt.param_groups[2]["lr"] if len(opt.param_groups) > 2 else opt.param_groups[0]["lr"], 6),
                    "tot": round(float(loss_out.total.item()), 4),
                    "list": round(float(loss_out.l_list.item()), 4),
                    "peak": round(float(loss_out.l_peak.item()), 4),
                    "bilat": round(float(loss_out.l_bilat_gen.item()), 4),
                    "perm": round(float(loss_out.l_fwd_perm.item()), 4),
                    "l2sp": round(float(loss_out.l_l2sp.item()), 6),
                    "ce_aux": round(float(loss_out.l_ce_aux.item()), 4),
                    "win_ms": round(win_ms, 1),
                    "ms_per_step": round(1000.0 * el / step, 1),
                    "vram_gib": round(vram_g, 2),
                    "elapsed_s": round(el, 1),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[fwd5-c {step:04d}/{total_steps}] {json.dumps(rec)}", flush=True)
            if step % 2000 == 0 and step < total_steps:
                _save(step, final=False)
        _save(total_steps, final=True)
    finally:
        pf.close()

    train_wall_s = time.monotonic() - t0
    train_vram_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    print(
        f"[fwd5-contrastive] training done: {total_steps} steps in {train_wall_s:.1f}s "
        f"({1000.0 * train_wall_s / max(1, total_steps):.1f} ms/step, peak VRAM {train_vram_gib:.2f} GiB)",
        flush=True,
    )

    # Free training state before in-process 5-panel eval
    del model, opt, anchors, trainable_params, fit_bags, store, spectra, packer, pf
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_dir = out_dir / "eval"
    res_new, dfs_new = eval_head1_all_panels(ema, eval_dir, device, tag="contrastive_v1", batch_queries=args.eval_batch_queries)

    # Baseline comparison: exact v5-physics-v3 (no LatentCE, stock ema_fixed.pt) in the same process!
    cfg_base = ForwardContrastiveConfig.from_v5_run_dir(V5_RUN_DIR, use_latent_ce=False, ce_drop_prob=0.0, ce_aux_weight=0.0)
    base_model = ForwardContrastiveV5(cfg_base).to(device)
    base_model.load_forward_v5_warm_start(V5_CKPT)
    base_model.eval()
    res_base, dfs_base = eval_head1_all_panels(base_model, eval_dir, device, tag="v5_physics_v3", batch_queries=args.eval_batch_queries)

    cis = compute_paired_cis(dfs_new, dfs_base)
    summary = {
        "n_params": n_params,
        "train_steps": total_steps,
        "train_wall_s": round(train_wall_s, 1),
        "train_ms_per_step": round(1000.0 * train_wall_s / max(1, total_steps), 1),
        "train_peak_vram_gib": round(train_vram_gib, 3),
        "contrastive_v1": res_new,
        "v5_physics_v3": res_base,
        "paired_bootstrap_vs_v5": cis,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("FINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Forward-v5-Contrastive (Head-1-only peak-level contrastive training & eval)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=8000)
    p.add_argument("--batch-bags", type=int, default=6)
    p.add_argument("--perm-b", type=int, default=3)
    p.add_argument("--cands", type=int, default=24)
    p.add_argument("--train-s-max", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--chem-lr-scale", type=float, default=0.5)
    p.add_argument("--obs-lr-scale", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--peak-weight", type=float, default=0.35)
    p.add_argument("--peak-margin", type=float, default=1.5)
    p.add_argument("--peak-diff-thresh", type=float, default=0.05)
    p.add_argument("--bilat-gen-weight", type=float, default=0.35)
    p.add_argument("--perm-weight", type=float, default=0.50)
    p.add_argument("--l2sp-weight", type=float, default=0.02)
    p.add_argument("--ce-drop-prob", type=float, default=0.25)
    p.add_argument("--ce-aux-weight", type=float, default=0.15)
    p.add_argument("--no-latent-ce", action="store_true")
    p.add_argument("--domain-rebalance", action="store_true", default=True)
    p.add_argument("--no-domain-rebalance", dest="domain_rebalance", action="store_false")
    p.add_argument("--domain-weights", type=str, default=None)
    p.add_argument("--eval-only", type=Path, default=None, help="Skip training and evaluate an existing ema_contrastive.pt")
    p.add_argument("--eval-batch-queries", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.eval_only is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _enable_cuda_fast_math(device)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        cfg = ForwardContrastiveConfig(**ck["config"])
        ema = ForwardContrastiveV5(cfg).to(device)
        ema.load_state_dict(ck["model"], strict=True)
        ema.eval()
        eval_dir = out_dir / "eval"
        res_new, dfs_new = eval_head1_all_panels(ema, eval_dir, device, tag="contrastive_v1", batch_queries=args.eval_batch_queries)
        cfg_base = ForwardContrastiveConfig.from_v5_run_dir(V5_RUN_DIR, use_latent_ce=False, ce_drop_prob=0.0, ce_aux_weight=0.0)
        base_model = ForwardContrastiveV5(cfg_base).to(device)
        base_model.load_forward_v5_warm_start(V5_CKPT)
        base_model.eval()
        res_base, dfs_base = eval_head1_all_panels(base_model, eval_dir, device, tag="v5_physics_v3", batch_queries=args.eval_batch_queries)
        cis = compute_paired_cis(dfs_new, dfs_base)
        summary = {
            "ckpt": str(args.eval_only),
            "step": ck.get("step"),
            "n_params": sum(p.numel() for p in ema.parameters()),
            "contrastive_v1": res_new,
            "v5_physics_v3": res_base,
            "paired_bootstrap_vs_v5": cis,
        }
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("FINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return
    run_train_and_eval(args)


if __name__ == "__main__":
    main()
