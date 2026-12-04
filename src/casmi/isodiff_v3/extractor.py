"""Dual-Backbone (Frozen Forward-v5-10xData-ZeroCE + Anchored Latent-CE + Frozen Forward-v4.5-Hybrid-DAG)
differential evidence extractor for IsoDiff-v3.

Key upgrades over IsoDiff-v2's extractor:
  1. Trunk-once Anchored Latent-CE ({native, 15, 30, 45, 65} eV) on frozen Forward-v5:
     computes MoleculeEncoder + Hybrid DAG + base FiLM + exact FP64 compact_match + transmission ONCE,
     evaluates only the cheap energy readout at 4 constant-CE grid points, and computes exact
     candidate-permutation-invariant per-scan posterior q_s(e) on GPU (matching
     `casmi.forward.latent_ce:infer_anchored_latent_ce_bag` in FP64).
  2. Dual-backbone frozen Forward-v4.5-Hybrid-DAG (`library=False`, `noise_gate="peak"`) reusing
     Forward-v5's exact `pre_match = compact_match(...)` with ZERO duplicate binary searches,
     providing orthogonal per-scan (`v45_spec_ll`, `v45_bilat_ll`, `v45_explained`) and per-peak
     (`v45_gain`, `v45_resp`) consensus / disagreement evidence.
  3. Zero-CE-safe effective scan features (22-d) combining Anchored Latent-CE posterior
     (`ce_eff_post`, `ce_nat_mean`, `q_ge`, `q_ent`, `ce_std_post`) + candidate-blind breakdown
     physics (`compute_breakdown_features`) so 0%-CE Orbitrap bags (H1, W1 0%-CE) are never OOD.
  4. Optional bag-level CE-dropout (`ce_drop_inst_mask`) applied cleanly BEFORE both frozen
     backbones during training so 50% of training bags match 0%-CE test physics exactly.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from casmi.e2s.gpumatch import columns, expand, item_mz
from casmi.forward.data import ITEMS
from casmi.forward.latent_ce import CE_GRID_COMPACT, DEFAULT_ANCHORED_LATENT_CE_CONFIG
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardModel, scatter_lse
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    compute_breakdown_features,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.isodiff_v2.extractor import (
    _seg_softmax,
    _seg_sum,
    compute_bag_pairwise_wl,
    compute_batch_pairwise_wl,
    load_forward_v5,
    load_forward_v45,
)
from casmi.isodiff_v2.graph_diff import N_PAIR_WL_FEATURES
from casmi.kernels.gather import gather as safe_gather
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import (
    compact_match,
    compact_match_exact,
    match_likelihood,
    precomputed_match_edges,
)

ANCHORED_CE_GRID: tuple[float, ...] = CE_GRID_COMPACT  # (15.0, 30.0, 45.0, 65.0)
N_LCE_HYPS: int = 1 + len(ANCHORED_CE_GRID)  # 5: [native, 15, 30, 45, 65]
# Zero-CE-safe scan feature dimension:
#   ce_eff_post, ce_nat_mean, q_ge (5), q_ent, has_ce_raw, ce_span_eff, is_stepped,
#   spec_charge, prec_mz, scan_min_w, scan_conc, breakdown_phys (6) = 21 -> + q_nat_minus_grid = 22
N_SCAN_FEAT_V3: int = 22


@torch.no_grad()
def compute_anchored_latent_ce_gpu(
    bilat_5: torch.Tensor,          # (G, K, 5) float32/float64
    group_valid: torch.Tensor,      # (G, K) bool
    has_ce_raw: torch.Tensor,       # (G,) bool
    ce_nat_mean: torch.Tensor,      # (G,) float32
    *,
    ce_grid: tuple[float, ...] = ANCHORED_CE_GRID,
    p_native_ce: float = DEFAULT_ANCHORED_LATENT_CE_CONFIG.p_native_ce,
    p_native_nan: float = DEFAULT_ANCHORED_LATENT_CE_CONFIG.p_native_nan,
    beta: float = DEFAULT_ANCHORED_LATENT_CE_CONFIG.beta,
) -> dict[str, torch.Tensor]:
    """Exact GPU FP64 implementation of `infer_anchored_latent_ce_bag` per scan group.

    Strictly candidate-permutation-invariant (symmetric `logsumexp` over valid candidates `k`).
    Returns `(lce_bilat, lce_resid, q_ge, q_ent, ce_eff_post, ce_std_post)` in float32.
    """
    G, K, E = bilat_5.shape
    dev = bilat_5.device
    G_grid = E - 1
    L = bilat_5.double()

    p_nat = torch.where(
        has_ce_raw.bool(),
        torch.full((G,), float(p_native_ce), dtype=torch.float64, device=dev),
        torch.full((G,), float(p_native_nan), dtype=torch.float64, device=dev),
    ).clamp(1e-6, 1.0 - 1e-6)
    p_grid = (1.0 - p_nat) / float(G_grid)
    log_prior = torch.cat(
        (p_nat.log()[:, None], p_grid.log()[:, None].expand(G, G_grid)),
        dim=-1,
    )  # (G, E)

    gv = group_valid.bool()
    n_k = gv.sum(dim=1, keepdim=True).clamp_min(1).double()  # (G, 1)
    log_pi_c = -torch.log(n_k)[:, :, None]  # (G, 1, 1)

    scaled = float(beta) * L + log_pi_c  # (G, K, E)
    valid_l = gv[:, :, None] & torch.isfinite(scaled)
    has_any = valid_l.any(dim=1)  # (G, E)
    s_mask = torch.where(valid_l, scaled, torch.full_like(scaled, -torch.inf))
    mx = s_mask.amax(dim=1)  # (G, E)
    mx_safe = torch.where(has_any, mx, torch.zeros_like(mx))
    diff = torch.where(valid_l, scaled - mx_safe[:, None, :], torch.zeros_like(scaled))
    ex_sum = torch.where(valid_l, torch.exp(diff), torch.zeros_like(scaled)).sum(dim=1)
    log_ev = torch.where(has_any & (ex_sum > 0.0), torch.log(ex_sum.clamp_min(1e-300)) + mx_safe, torch.zeros_like(mx_safe))

    log_q = log_prior + log_ev
    log_q = log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)
    q_ge = torch.exp(log_q)  # (G, E) float64

    L_clean = torch.where(gv[:, :, None] & torch.isfinite(L), L, torch.zeros_like(L))
    lce_bilat = (L_clean * q_ge[:, None, :]).sum(dim=-1)  # (G, K)
    lce_resid = lce_bilat - L_clean[:, :, 0]

    q_f = q_ge.float()
    q_ent = (-(q_f * q_f.clamp_min(1e-12).log()).sum(dim=-1) / math.log(float(E))).clamp(0.0, 1.0)
    grid_t = torch.tensor(ce_grid, dtype=torch.float32, device=dev)  # (G_grid,)
    nodes = torch.cat((ce_nat_mean.float().clamp(2.0, 180.0)[:, None], grid_t[None, :].expand(G, G_grid)), dim=-1)  # (G, E)
    ce_eff_post = (q_f * nodes).sum(dim=-1)
    ce_std_post = (q_f * (nodes - ce_eff_post[:, None]).square()).sum(dim=-1).clamp_min(0.0).sqrt()

    return {
        "lce_bilat": lce_bilat.float(),
        "lce_resid": lce_resid.float(),
        "q_ge": q_f,
        "q_ent": q_ent,
        "ce_eff_post": ce_eff_post,
        "ce_std_post": ce_std_post,
    }


def build_v3_scan_features(
    *,
    ce_eff_post: torch.Tensor,   # (G,) float32
    ce_nat_mean: torch.Tensor,   # (G,) float32
    q_ge: torch.Tensor,          # (G, 5) float32
    q_ent: torch.Tensor,         # (G,) float32
    ce_std_post: torch.Tensor,   # (G,) float32
    has_ce_raw: torch.Tensor,    # (G,) bool
    ce_span_raw: torch.Tensor,   # (G,) float32 (already /100)
    is_stepped: torch.Tensor,    # (G,) float32
    spec_charge: torch.Tensor,   # (G,) float32 (+1 / -1)
    prec_mz: torch.Tensor,       # (G,) float32
    scan_min_w: torch.Tensor,    # (G,) float32
    scan_conc: torch.Tensor,     # (G,) float32
    breakdown_6: torch.Tensor,   # (G, 6) float32
) -> torch.Tensor:
    """Build 22-dim Zero-CE-safe physical scan feature vector `(G, 22)`."""
    has_f = has_ce_raw.float()
    ce_span_eff = torch.where(has_ce_raw, ce_span_raw, ce_std_post / 100.0)
    q_shift = q_ge[:, 0] - q_ge[:, 1:].amax(dim=-1)  # positive => native matches, negative => shifted single-CE wins
    return torch.cat(
        (
            (ce_eff_post / 100.0)[:, None],
            (ce_nat_mean / 100.0)[:, None],
            q_ge,
            q_ent[:, None],
            has_f[:, None],
            ce_span_eff[:, None],
            is_stepped[:, None],
            q_shift[:, None],
            spec_charge[:, None],
            (prec_mz / 500.0)[:, None],
            scan_min_w[:, None],
            scan_conc[:, None],
            breakdown_6,
        ),
        dim=-1,
    )


class DualBackboneLatentCEExtractor(nn.Module):
    """Frozen Forward-v5-10xData-ZeroCE (+ Trunk-Once Anchored Latent-CE) + Frozen Forward-v4.5-Hybrid-DAG
    evidence extractor with trainable fragment & atom projections (dropout-regularized).
    """

    def __init__(
        self,
        forward_v5: ForwardPhysicsV5,
        forward_v45: ForwardModel | None = None,
        *,
        d_frag_emb: int = 48,
        top_ions: int = 24,
        dropout: float = 0.10,
        ce_grid: tuple[float, ...] = ANCHORED_CE_GRID,
    ):
        super().__init__()
        self.forward_v5 = forward_v5.eval().requires_grad_(False)
        self.forward_v45 = forward_v45.eval().requires_grad_(False) if forward_v45 is not None else None
        self.d_pair = int(forward_v5.cfg.d_pair)
        self.d_model = int(forward_v5.cfg.d_model)
        self.d_frag_emb = int(d_frag_emb)
        self.top_ions = int(top_ions)
        self.ce_grid = tuple(float(g) for g in ce_grid)

        self.frag_proj = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, 2 * d_frag_emb),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_frag_emb, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )

    def _run_frozen_v5_and_lce(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        ce_drop_inst: torch.Tensor | None = None,
        capture_atoms: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run frozen Forward-v5 trunk ONCE + native path + 4-grid Anchored Latent-CE readouts."""
        batch, physical = expand(raw, shape)
        if ce_drop_inst is not None:
            # Bag-level CE-dropout: mask raw CE to NaN BEFORE Forward-v5 & Forward-v4.5!
            ce_in = batch["ce"].masked_fill(ce_drop_inst[:, None], float("nan"))
            batch = dict(batch)
            batch["ce"] = ce_in
        full = batch | physical
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        model = self.forward_v5
        dev = indexed["row_spec"].device
        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

        with torch.no_grad():
            with torch.autocast(dev.type, enabled=False):
                peak_keep = spec_denoise_keep_mask(
                    full["peak_mz"],
                    batch["peak_w"],
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    model.cfg.denoise_mode,
                    presorted=True,
                )
                w_safe, f_obs = grass_safe_weights(
                    batch["peak_w"],
                    batch["peak_spec"],
                    batch["spec_valid"],
                    model.cfg.grass_tau,
                    presorted=True,
                    peak_keep=peak_keep if denoise_on else None,
                )
                breakdown_all = compute_breakdown_features(
                    full["peak_mz"],
                    w_safe,
                    peak_keep,
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    presorted=True,
                )  # (S, 9); first 6 are pure candidate-blind breakdown physics
                breakdown_6 = breakdown_all[:, :6]

                ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(
                    indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_eff, log_pi, _ = model.apply_latent_ce(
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
                    presorted=True,
                )
                # Expected effective CE of native path (ALWAYS populated even when has_ce == 0!)
                pi_raw = torch.where(live, torch.exp(log_pi.clamp(-40.0, 0.0)), torch.zeros_like(log_pi))
                pi_norm = pi_raw / pi_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ce_nat_mean = (pi_norm * ce_eff).sum(dim=-1).clamp(2.0, 180.0)

            # Single MoleculeEncoder + Hybrid DAG pass
            captured: list[torch.Tensor] = []
            hook = None
            if capture_atoms:
                def _grab_mol(_mod, _inp, out):
                    captured.append(out[0])
                hook = model.mol.register_forward_hook(_grab_mol)
            try:
                frag, glob = model.fragment_states(indexed)
            finally:
                if hook is not None:
                    hook.remove()
            if capture_atoms and captured:
                tok_is_atom = indexed["tok_kind"] == 2
                atom_h_tok = captured[0] * tok_is_atom[:, None].to(captured[0].dtype)
            else:
                atom_h_tok = None

            with torch.autocast(dev.type, enabled=False):
                cond_base = model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = model.film(cond_base).chunk(2, dim=-1)
                gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)

            row_spec = indexed["row_spec"]
            pair_row = indexed["pair_row"]
            pair_spec = row_spec[pair_row]
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            pair_x = projected[indexed["pair_frag"]]
            h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec])) + beta_base[pair_spec]
            h_in = h_pair if model.cfg.energy_before_hidden else model.item_hidden_pre(h_pair)

            # Native path energy evaluation
            K_e = ce_eff.shape[1]
            per_k = [model._energy_capped(h_in, gamma_e[:, k], beta_e[:, k], pair_spec) for k in range(K_e)]
            with torch.autocast(dev.type, enabled=False):
                capped_all = per_k[0] if K_e == 1 else torch.cat(per_k, dim=-1)
                pooled = segment_lse_2d(capped_all, pair_row, R, presorted=True, all_finite=True)
                row_logits_k = pooled.view(R, K_e, ITEMS).permute(1, 0, 2)

            noise = model.noise_logits(
                indexed,
                cond_base,
                ce_eff=ce_eff,
                live=live,
                has_ce=has_ce,
                peak_valid=peak_keep if denoise_on else None,
            ).contiguous()

            with torch.autocast(dev.type, enabled=False):
                # Compute exact FP64 geometry match ONCE (reused by native, 4-grid LCE, AND Forward-v4.5!)
                if not torch.is_grad_enabled():
                    pre_match, eff_edges, eff_hits, _ = compact_match_exact(
                        full, edges=int(shape.edges), hits=int(hits)
                    )
                else:
                    eff_edges, eff_hits = int(shape.edges), int(hits)
                    pre_match = compact_match(full, edges=eff_edges, hits=eff_hits)
                if dev.type == "cuda":
                    iv, _ep, ei, _dm, _emz, info = pre_match
                    n_edges_t = info[0]
                else:
                    fields, info = pre_match
                    iv = fields["item_valid"]
                    ei = fields["e_item"]
                    n_edges_t = torch.tensor(int(info["edges"]), dtype=torch.int64, device=dev)

                trans = model.obs.transmission(
                    full["row_mass"], full["spec_pmz"], full["row_spec"], full["domain_id"], presorted=True
                )
                log_p_det, item_valid = model.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                    trans=trans,
                )

                off_c = model.obs.offset_ppm.float().contiguous()
                lsp_c = model.obs.log_sigma_ppm.float().contiguous()
                lsa_c = model.obs.log_sigma_abs.float().contiguous()
                full_ws = full | {"peak_w": w_safe}

                measured = match_likelihood(
                    full_ws,
                    log_p_det.contiguous(),
                    noise,
                    off_c,
                    lsp_c,
                    lsa_c,
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=True,
                    precomputed_match=pre_match,
                )
                torch._assert_async(
                    (measured["edge_overflow"] == 0) & (measured["hit_overflow"] == 0),
                    "IsoDiff-v3 Forward-v5 fragment matching overflow",
                )

                # Compute item_presence ONCE for native + all 4 grid hypotheses!
                ei_use = measured["e_item"]
                if denoise_on:
                    q_max = peak_keep.shape[0] - 1
                    ep_ok = peak_keep[measured["e_peak"].long().clamp(min=0, max=q_max)]
                    ei_use = torch.where(ep_ok, ei_use, torch.full_like(ei_use, (R - 1) * ITEMS))
                present_bits = item_presence(ei_use, measured["edges"], R, ITEMS)
                j_col = torch.arange(ITEMS, device=dev)
                matched_mask = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & item_valid
                floor_v = model.cfg.absence_floor_nats
                floor_shift = math.log1p(math.exp(floor_v))
                floor_t = torch.full((S,), floor_v, dtype=torch.float32, device=dev)
                spec_v = full["spec_valid"]

                def _fast_absence(lp_det: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    rm_lse = safe_row_lse(lp_det, matched_mask)
                    raw_lm = segment_lse_1d(rm_lse, row_spec, S, presorted=True)
                    has_m = torch.isfinite(raw_lm) & spec_v
                    raw_safe = torch.where(has_m, raw_lm.clamp(max=0.0), torch.full_like(raw_lm, -100.0))
                    sm_lm = torch.where(spec_v, torch.logaddexp(raw_safe, floor_t) - floor_shift, torch.zeros_like(raw_lm))
                    m_prob = torch.where(has_m, torch.exp(raw_lm.clamp(max=0.0)), torch.zeros_like(raw_lm))
                    unm = torch.where(spec_v, (1.0 - m_prob).clamp(0.0, 1.0), torch.zeros_like(raw_lm))
                    return sm_lm, unm

                smooth_log_m, unmatched_mass = _fast_absence(log_p_det)
                bilateral_ll = measured["spec_ll"] + model.cfg.absence_weight * smooth_log_m

                # Trunk-once 4-grid Anchored Latent-CE hypotheses: {15, 30, 45, 65} eV (has_ce = 1.0)
                G_len = len(self.ce_grid)
                ce_grid_vec = torch.tensor(self.ce_grid, dtype=torch.float32, device=dev).view(G_len, 1)
                has_g = torch.ones((G_len,), dtype=torch.float32, device=dev)
                ge_all, be_all = model.energy_cond(ce_grid_vec, has_g)  # (G_len, 1, d_pair)
                live_1 = torch.ones((S, 1), dtype=torch.bool, device=dev)
                log_pi_0 = torch.zeros((S, 1), dtype=torch.float32, device=dev)
                has_1 = torch.ones((S,), dtype=torch.float32, device=dev)

            # Run the 4 grid energy heads & PeakNoise under outer autocast (BF16/FP16 Tensor Cores!)
            # and keep only segment_lse_2d / observe / match_likelihood / absence in FP32 (matching serve_engines.py).
            bilat_hyps = [bilateral_ll]
            for g_i, g_val in enumerate(self.ce_grid):
                g_e = ge_all[g_i : g_i + 1, 0]  # (1, d_pair)
                b_e = be_all[g_i : g_i + 1, 0]
                h_g = h_in * (1.0 + torch.tanh(g_e.to(h_in.dtype))) + b_e.to(h_in.dtype)
                if model.cfg.energy_before_hidden:
                    h_g = model.item_hidden_pre(h_g)
                raw_lg = model.item_out(h_g).float()
                ce_g = torch.full((S, 1), float(g_val), dtype=torch.float32, device=dev)
                t_g = model.noise_logits(
                    indexed,
                    cond_base,
                    ce_eff=ce_g,
                    live=live_1,
                    has_ce=has_1,
                    peak_valid=peak_keep if denoise_on else None,
                ).float().contiguous()
                with torch.autocast(dev.type, enabled=False):
                    cap_g = LOGIT_CAP * torch.tanh(raw_lg / LOGIT_CAP)
                    rl_g = segment_lse_2d(cap_g, pair_row, R, presorted=True, all_finite=True).view(1, R, ITEMS)
                    lp_g, _ = model.combine_energies_and_observe(
                        rl_g,
                        iv,
                        full["row_mass"],
                        full["spec_pmz"],
                        full["row_spec"],
                        full["domain_id"],
                        live_1,
                        log_pi_0,
                        f_obs,
                        presorted=True,
                        trans=trans,
                    )
                    m_g = match_likelihood(
                        full_ws,
                        lp_g.contiguous(),
                        t_g,
                        off_c,
                        lsp_c,
                        lsa_c,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=False,
                        edge_table=False,
                        precomputed_match=pre_match,
                    )
                    sm_g, _ = _fast_absence(lp_g)
                    bilat_hyps.append(m_g["spec_ll"] + model.cfg.absence_weight * sm_g)
            bilat_5 = torch.stack(bilat_hyps, dim=-1)  # (S, 5)

        return {
            "batch": batch,
            "physical": physical,
            "indexed": indexed,
            "pre_match": pre_match,
            "iv_bits": iv,
            "ei_raw": ei,
            "n_edges_raw": n_edges_t,
            "atom_h_tok": atom_h_tok.detach() if atom_h_tok is not None else None,
            "projected": projected.detach(),
            "log_p_det": log_p_det.detach(),
            "item_valid": item_valid.detach(),
            "noise": noise.detach(),
            "w_safe": w_safe.detach(),
            "peak_keep": peak_keep.detach(),
            "f_obs": f_obs.detach(),
            "breakdown_6": breakdown_6.detach(),
            "ce_nat_mean": ce_nat_mean.detach(),
            "measured": measured,
            "smooth_log_m": smooth_log_m.detach(),
            "unmatched_mass": unmatched_mass.detach(),
            "bilateral_ll": bilateral_ll.detach(),
            "bilat_5": bilat_5.detach(),
        }

    def _run_frozen_v45(
        self,
        v5: dict[str, torch.Tensor],
        shape,
        hits: int,
    ) -> dict[str, torch.Tensor]:
        """Run frozen Forward-v4.5-Hybrid-DAG reusing `v5["pre_match"]` (zero duplicate matching!)."""
        model = self.forward_v45
        batch = v5["batch"]
        physical = v5["physical"]
        indexed = v5["indexed"]
        dev = indexed["row_spec"].device
        S = batch["spec_valid"].shape[0]
        Q = indexed["peak_spec"].shape[0]
        if model is None:
            return {
                "v45_spec_ll": torch.zeros(S, dtype=torch.float32, device=dev),
                "v45_bilat_ll": torch.zeros(S, dtype=torch.float32, device=dev),
                "v45_explained": torch.zeros(S, dtype=torch.float32, device=dev),
                "v45_gain": torch.zeros(Q, dtype=torch.float32, device=dev),
                "v45_resp": torch.zeros(Q, dtype=torch.float32, device=dev),
            }

        R = indexed["row_spec"].shape[0]
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        spec_valid = batch["spec_valid"]

        with torch.no_grad():
            frag, glob = model.fragment_states(indexed)
            with torch.autocast(dev.type, enabled=False):
                cond = model.cond(
                    indexed["adduct_id"],
                    indexed["lib_id"],
                    indexed["domain_id"],
                    indexed["mode"],
                    indexed["ce"],
                    indexed["precursor_mz"],
                )
                gamma, beta = model.film(cond).chunk(2, dim=-1)
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            pair_x = projected[indexed["pair_frag"]]
            h = pair_x * (1.0 + torch.tanh(gamma[pair_spec].to(pair_x.dtype))) + beta[pair_spec].to(pair_x.dtype)
            hidden = model.item_hidden(h)
            with torch.autocast(dev.type, enabled=False):
                raw_pair_logits = model.item_out(hidden.float())
                pair_logits = LOGIT_CAP * torch.tanh(raw_pair_logits / LOGIT_CAP)
                row_logits = scatter_lse(pair_logits, pair_row, R).float().contiguous()
            noise = model.noise_logits(indexed, glob, cond).float().contiguous()

            with torch.autocast(dev.type, enabled=False):
                v45_edges = precomputed_match_edges(v5["pre_match"])
                measured = match_likelihood(
                    batch | physical,
                    row_logits,
                    noise,
                    model.offset_ppm.float().contiguous(),
                    model.log_sigma_ppm.float().contiguous(),
                    model.log_sigma_abs.float().contiguous(),
                    edges=v45_edges,
                    hits=hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=False,
                    precomputed_match=v5["pre_match"],
                )

                # Fast smooth bilateral absence score for Forward-v4.5 using pre_match's item_valid & e_item
                iv_bits = v5["iv_bits"]
                j_col = torch.arange(ITEMS, device=dev)
                item_ok = (((iv_bits[:, None] >> j_col[None, :]) & 1) != 0) & (
                    spec_valid[row_spec] & (row_spec < S - 1)
                )[:, None]
                row_lse = safe_row_lse(row_logits, item_ok)
                Z_inst = segment_lse_1d(row_lse, row_spec, S, presorted=True)
                log_p45 = torch.where(item_ok, row_logits - Z_inst[row_spec][:, None], torch.full_like(row_logits, -torch.inf))
                present_bits = item_presence(v5["ei_raw"], v5["n_edges_raw"], R, ITEMS)
                matched45 = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & item_ok
                rm_lse = safe_row_lse(log_p45, matched45)
                raw_lm = segment_lse_1d(rm_lse, row_spec, S, presorted=True)
                has_m = torch.isfinite(raw_lm) & spec_valid
                floor_v = -6.0
                floor_shift = math.log1p(math.exp(floor_v))
                floor_t = torch.full((S,), floor_v, dtype=torch.float32, device=dev)
                raw_safe = torch.where(has_m, raw_lm.clamp(max=0.0), torch.full_like(raw_lm, -100.0))
                sm_lm45 = torch.where(spec_valid, torch.logaddexp(raw_safe, floor_t) - floor_shift, torch.zeros_like(raw_lm))
                v45_bilat = measured["spec_ll"] + 0.5 * sm_lm45

                peak_spec = indexed["peak_spec"]
                peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1) & v5["peak_keep"]
                signal = measured["peak_signal"]
                supported = signal.isfinite() & peak_valid
                log_ratio = torch.where(supported, signal + batch["log_range"][peak_spec], torch.full_like(signal, -40.0))
                v45_gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
                v45_resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))

        return {
            "v45_spec_ll": measured["spec_ll"].detach(),
            "v45_bilat_ll": v45_bilat.detach(),
            "v45_explained": measured["explained"].detach(),
            "v45_gain": v45_gain.detach(),
            "v45_resp": v45_resp.detach(),
        }

    def forward(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        row_pair_wl: torch.Tensor | None = None,  # (R, K, 12) or None
        *,
        ce_drop_inst: torch.Tensor | None = None,
        with_embeddings: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Extract dual-backbone observed evidence, 5-hyp LCE scores, top-T absent ions, and embeddings."""
        v5 = self._run_frozen_v5_and_lce(raw, shape, hits, ce_drop_inst=ce_drop_inst, capture_atoms=with_embeddings)
        v45 = self._run_frozen_v45(v5, shape, hits)

        batch = v5["batch"]
        physical = v5["physical"]
        indexed = v5["indexed"]
        measured = v5["measured"]
        log_p_det = v5["log_p_det"]
        item_valid = v5["item_valid"]
        noise = v5["noise"]
        w_safe = v5["w_safe"]
        peak_keep = v5["peak_keep"]
        projected = v5["projected"]

        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        Q = indexed["peak_spec"].shape[0]
        U = shape.formulas
        dev = indexed["row_spec"].device

        row_formula = physical["row_formula"]
        if with_embeddings:
            slot_form = physical["slot_formula"]
            slot_real = slot_form < U
            real_sl = torch.nonzero(slot_real, as_tuple=False).squeeze(-1)
            form_cnt = _seg_sum(slot_real.float(), slot_form.clamp(max=U - 1), U).clamp_min(1.0)
            if real_sl.numel() > 0:
                frag_emb_real = self.frag_proj(projected[real_sl])
                form_emb = _seg_sum(frag_emb_real, slot_form[real_sl], U) / form_cnt[:, None].to(frag_emb_real.dtype)
            else:
                form_emb = torch.zeros((U, self.d_frag_emb), dtype=projected.dtype, device=dev)
        else:
            form_emb = torch.zeros((U, 1), dtype=torch.float32, device=dev)

        peak_spec = indexed["peak_spec"]
        peak_u = physical["peak_u"]
        peak_mz = physical["peak_mz"].float()
        spec_valid = batch["spec_valid"]
        peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1) & peak_keep
        signal = measured["peak_signal"]
        supported = signal.isfinite() & peak_valid
        log_ratio = torch.where(supported, signal + batch["log_range"][peak_spec], torch.full_like(signal, -40.0))
        gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
        resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))

        n_edges_i = int(measured["edges"].item())
        e_peak_full = measured["e_peak"].long()
        e_item_full = measured["e_item"].long()
        if n_edges_i > 0:
            e_peak = e_peak_full[:n_edges_i]
            e_item = e_item_full[:n_edges_i]
            e_dmz = measured["e_dmz"][:n_edges_i].float()
            e_mz = measured["e_mz"][:n_edges_i].float()
            real_e = peak_valid[e_peak.clamp(max=Q - 1)]
            e_row = torch.where(real_e, e_item // ITEMS, R - 1)
            e_col = torch.where(real_e, e_item % ITEMS, 0)
            e_lp = log_p_det[e_row, e_col]
            e_ppm = (e_dmz.abs() / e_mz.clamp_min(1.0) * 1e6).clamp(max=30.0)
            e_score = torch.where(torch.isfinite(e_lp), e_lp, torch.full_like(e_lp, -30.0)) - 0.05 * e_ppm
            ew = _seg_softmax(e_score, e_peak, Q, real_e)

            if with_embeddings:
                e_form = row_formula[e_row].clamp(max=U - 1)
                e_row_emb = safe_gather(form_emb, e_form, presorted=False) if form_emb.requires_grad else form_emb[e_form]
                e_obs = _seg_sum(ew[:, None].to(form_emb.dtype) * e_row_emb, e_peak, Q, presorted=True)
                e_obs = e_obs.masked_fill(~supported[:, None], 0.0)
            else:
                e_obs = torch.zeros((Q, 1), dtype=torch.float32, device=dev)

            if row_pair_wl is not None:
                K_wl = row_pair_wl.shape[1]
                u_obs_pair = _seg_sum(
                    (ew[:, None, None] * row_pair_wl[e_row]).reshape(-1, K_wl * N_PAIR_WL_FEATURES), e_peak, Q
                ).view(Q, K_wl, N_PAIR_WL_FEATURES)
                u_obs_pair = u_obs_pair.masked_fill(~supported[:, None, None], 0.0)
            else:
                u_obs_pair = None

            dmz_ppm = _seg_sum(ew * (e_ppm / 15.0), e_peak, Q)
            dmz_ppm = torch.where(supported, dmz_ppm, torch.zeros_like(dmz_ppm))
        else:
            e_item = e_item_full[:0]
            real_e = torch.zeros(0, dtype=torch.bool, device=dev)
            e_obs = torch.zeros(
                (Q, self.d_frag_emb if with_embeddings else 1),
                dtype=form_emb.dtype if with_embeddings else torch.float32,
                device=dev,
            )
            u_obs_pair = (
                torch.zeros((Q, row_pair_wl.shape[1], N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
                if row_pair_wl is not None
                else None
            )
            dmz_ppm = torch.zeros((Q,), dtype=torch.float32, device=dev)

        # Top-T predicted-but-ABSENT ions per instance (exact Forward-v5 log_p_det)
        row_spec = indexed["row_spec"]
        item_ok = item_valid & (spec_valid[row_spec] & (row_spec < S - 1))[:, None]
        item_obs = torch.zeros(R * ITEMS, dtype=torch.bool, device=dev)
        if n_edges_i > 0:
            safe_item = torch.where(real_e, e_item, 0)
            item_obs.scatter_(0, safe_item, real_e)
        absent_ok = item_ok & ~item_obs.view(R, ITEMS)

        abs_logp = log_p_det.masked_fill(~absent_ok, -torch.inf)
        best_abs_logp, best_abs_col = abs_logp.max(dim=-1)
        row_has_abs = absent_ok.any(dim=-1) & torch.isfinite(best_abs_logp)
        best_abs_logp = torch.where(row_has_abs, best_abs_logp.clamp(-31.0, 0.0), torch.full_like(best_abs_logp, -31.0))

        shift_c, loss_c, carrier_c = columns(dev, torch.float64)
        best_abs_mz = item_mz(
            physical["row_mass"],
            physical["spec_charge"][row_spec].to(torch.float64),
            physical["spec_carrier_mass"][row_spec],
            shift_c[best_abs_col],
            loss_c[best_abs_col],
            carrier_c[best_abs_col],
        )

        T_ion = self.top_ions
        neg_lp_q = ((-best_abs_logp.clamp(-31.0, 0.0)) * 65536.0).to(torch.int64)
        neg_lp_q = torch.where(row_has_abs, neg_lp_q, torch.full_like(neg_lp_q, (1 << 31) - 1))
        sort_key = (row_spec.to(torch.int64) << 32) | neg_lp_q
        order = torch.argsort(sort_key)

        row_counts = _seg_sum(torch.ones(R, dtype=torch.int64, device=dev), row_spec, S)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        t_ar = torch.arange(T_ion, device=dev)[None, :]
        in_seg = (t_ar < row_counts[:, None]) & spec_valid[:, None]
        pos = (row_starts[:, None] + t_ar).clamp(max=R - 1)
        top_row = order[pos]
        top_valid = in_seg & row_has_abs[top_row]
        top_logp = torch.where(top_valid, best_abs_logp[top_row], torch.full((S, T_ion), -31.0, device=dev))
        top_p = torch.where(top_valid, torch.exp(top_logp.clamp(max=0.0)), torch.zeros_like(top_logp))
        top_mz = torch.where(top_valid, best_abs_mz[top_row], torch.zeros((S, T_ion), dtype=torch.float64, device=dev))

        if with_embeddings:
            tr_form = row_formula[top_row.reshape(-1)].clamp(max=U - 1)
            te_flat = safe_gather(form_emb, tr_form, presorted=False) if form_emb.requires_grad else form_emb[tr_form]
            top_e = te_flat.view(S, T_ion, -1).masked_fill(~top_valid[:, :, None], 0.0)
        else:
            top_e = torch.zeros((S, T_ion, 1), dtype=torch.float32, device=dev)

        if row_pair_wl is not None:
            top_u_pair = row_pair_wl[top_row].masked_fill(~top_valid[:, :, None, None], 0.0)
        else:
            top_u_pair = None

        # Raw CE summary (post bag-level CE-dropout) + scan floor/concentration
        ce = batch["ce"]
        ce_known = ce.isfinite() & (ce > 0.0)
        ce_clean = ce.masked_fill(~ce_known, 0.0).float()
        ce_cnt = ce_known.sum(dim=-1).float()
        has_ce_raw = ce_cnt > 0.5
        has_f = has_ce_raw.float()
        ce_lo = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, 1e4)).amin(dim=-1) * has_f
        ce_hi = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, -1e4)).amax(dim=-1) * has_f
        ce_span_raw = ((ce_hi - ce_lo).clamp_min(0.0) * has_f) / 100.0
        is_stepped = (ce_cnt > 1.5).float()

        scan_min_w = v5["f_obs"].float().clamp(0.0, 1.0)
        pw_sq = torch.where(peak_valid, w_safe.square(), torch.zeros_like(w_safe))
        scan_conc = _seg_sum(pw_sq, peak_spec, S).clamp(0.0, 1.0)
        spec_charge = physical["spec_charge"].float()

        atom_h_proj = self.atom_proj(v5["atom_h_tok"]) if with_embeddings else None

        return {
            "spec_ll": measured["spec_ll"],
            "smooth_log_m": v5["smooth_log_m"],
            "bilateral_ll": v5["bilateral_ll"],
            "bilat_5": v5["bilat_5"],
            "explained": measured["explained"],
            "unmatched_mass": v5["unmatched_mass"],
            "v45_spec_ll": v45["v45_spec_ll"],
            "v45_bilat_ll": v45["v45_bilat_ll"],
            "v45_explained": v45["v45_explained"],
            "v45_gain": v45["v45_gain"],
            "v45_resp": v45["v45_resp"],
            "spec_valid": spec_valid,
            "spec_charge": spec_charge,
            "precursor_mz": batch["precursor_mz"],
            "ce_vals": ce_clean,
            "ce_known": ce_known,
            "has_ce_raw": has_ce_raw,
            "ce_span_raw": ce_span_raw,
            "is_stepped": is_stepped,
            "ce_nat_mean": v5["ce_nat_mean"],
            "breakdown_6": v5["breakdown_6"],
            "scan_min_w": scan_min_w,
            "scan_conc": scan_conc,
            "gain": gain,
            "resp": resp,
            "supported": supported.float(),
            "dmz_ppm": dmz_ppm,
            "u_obs_pair": u_obs_pair,
            "e_obs": e_obs,
            "noise": noise,
            "peak_w": w_safe,
            "peak_keep": peak_keep,
            "peak_mz": peak_mz,
            "peak_feat": raw["p_feat"][peak_u],
            "peak_spec": peak_spec,
            "top_mz": top_mz,
            "top_p": top_p,
            "top_valid": top_valid,
            "top_u_pair": top_u_pair,
            "top_e": top_e,
            "atom_h_tok": atom_h_proj,
            "tok_mol": indexed["tok_mol"],
            "tok_kind": indexed["tok_kind"],
        }


__all__ = [
    "ANCHORED_CE_GRID",
    "DualBackboneLatentCEExtractor",
    "N_LCE_HYPS",
    "N_SCAN_FEAT_V3",
    "build_v3_scan_features",
    "compute_anchored_latent_ce_gpu",
    "compute_bag_pairwise_wl",
    "compute_batch_pairwise_wl",
    "load_forward_v45",
    "load_forward_v5",
]
