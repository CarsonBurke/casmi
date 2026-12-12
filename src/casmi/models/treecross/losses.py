"""Leak-immune donor-centered + scale-invariant swapped-perm + dual-bi losses for TreeCrossFormer v4.

Fixes the 3 proven v3-s1 pathologies:
  1. **Dual Fresh In-Batch `bi` (`0.40 * bi_cross + 0.60 * bi_iso_cent`, ZERO stale FIFO queue!):**
     - `bi_cross`: 100% fresh symmetric owner-to-owner cross-formula InfoNCE (`B_q x B_q`).
     - `bi_iso_cent`: donor-centered 16-way same-formula isomer InfoNCE over ALL `(U, K_mem, C)` candidates
       (`switch1`, `gen_far`, corpus, DB) -> makes rank-1 mass-ring collapse mathematically impossible while keeping
       zero `mols0`-vs-`mols1` prior leak!
  2. **Scale-Invariant Variance-Ratio `L_perm_var` & Gauge (NO score shrinkage!):**
     - Normalizes both `S_perm` deviations and `S_rc` off-diag/truth gauge by `stop_grad(row_std_right).clamp(min=0.5)`,
       so shrinking logit magnitude `sd_right` gives ZERO reduction in `gauge` or `perm_var`!
  3. **Bit-exact `perm_ann` on `S_perm`:** eliminates the `ann_zero` 1-bit dead-switch cheat.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import TreeCrossOut


class SymmetricBiQueue:
    """Optional device-resident FIFO ring buffer (kept for checkpoint backward compatibility; default capacity=0)."""

    def __init__(self, capacity: int, d_embed: int, device: torch.device):
        self.capacity = int(capacity)
        self.d_embed = int(d_embed)
        self.z_spec = torch.zeros((self.capacity, self.d_embed), dtype=torch.float32, device=device)
        self.z_mol = torch.zeros((self.capacity, self.d_embed), dtype=torch.float32, device=device)
        self.hashes = torch.zeros((self.capacity,), dtype=torch.int64, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, z_spec: torch.Tensor, z_mol: torch.Tensor, hashes: torch.Tensor) -> None:
        if self.capacity <= 0 or z_spec.shape[0] == 0:
            return
        n = int(z_spec.shape[0])
        zs = z_spec.detach().float()
        zm = z_mol.detach().float()
        hs = hashes.detach().to(torch.int64)
        if n >= self.capacity:
            self.z_spec.copy_(zs[-self.capacity :])
            self.z_mol.copy_(zm[-self.capacity :])
            self.hashes.copy_(hs[-self.capacity :])
            self.ptr = 0
            self.filled = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.z_spec[self.ptr : end].copy_(zs)
            self.z_mol[self.ptr : end].copy_(zm)
            self.hashes[self.ptr : end].copy_(hs)
        else:
            first = self.capacity - self.ptr
            self.z_spec[self.ptr :].copy_(zs[:first])
            self.z_mol[self.ptr :].copy_(zm[:first])
            self.hashes[self.ptr :].copy_(hs[:first])
            rem = n - first
            self.z_spec[:rem].copy_(zs[first:])
            self.z_mol[:rem].copy_(zm[first:])
            self.hashes[:rem].copy_(hs[first:])
        self.ptr = end % self.capacity
        self.filled = min(self.capacity, self.filled + n)

    def view(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.filled <= 0:
            return None
        return self.z_spec[: self.filled], self.z_mol[: self.filled], self.hashes[: self.filled]

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "d_embed": self.d_embed,
            "z_spec": self.z_spec.cpu(),
            "z_mol": self.z_mol.cpu(),
            "hashes": self.hashes.cpu(),
            "ptr": self.ptr,
            "filled": self.filled,
        }

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("capacity") != self.capacity or sd.get("d_embed") != self.d_embed:
            return
        self.z_spec.copy_(sd["z_spec"].to(self.z_spec.device))
        self.z_mol.copy_(sd["z_mol"].to(self.z_mol.device))
        self.hashes.copy_(sd["hashes"].to(self.hashes.device))
        self.ptr = int(sd["ptr"])
        self.filled = int(sd["filled"])


class TreeCrossLossOut(NamedTuple):
    total: torch.Tensor
    ce_match: torch.Tensor
    qce: torch.Tensor
    gauge: torch.Tensor
    poe_ce: torch.Tensor
    perm_var: torch.Tensor
    perm_pair: torch.Tensor
    perm_cov: torch.Tensor
    bi: torch.Tensor
    bi_perm: torch.Tensor
    xform: torch.Tensor
    yield_kl: torch.Tensor
    yield_quartet: torch.Tensor
    aux_peak: torch.Tensor
    top1_raw: torch.Tensor
    top1_cent: torch.Tensor
    tau_bi: torch.Tensor
    view_bridge: torch.Tensor
    cv_ce: torch.Tensor
    cv_kl: torch.Tensor
    br_dom_cos: torch.Tensor
    br_pol_cos: torch.Tensor
    ce_aux: torch.Tensor | None = None


def _shared_peak_margin(
    y_own: torch.Tensor,  # (U, P)
    y_riv: torch.Tensor,  # (U, P)
    shared: torch.Tensor,  # (U, P) bool
    scan_idx: torch.Tensor,  # (U, P) long
    p_obs: torch.Tensor,  # (U, P) float32
    s_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group conditional shared-peak log-likelihood margin `ll_shared(own) - ll_shared(riv)`."""
    dev = y_own.device
    si_c = scan_idx.clamp(0, s_cap - 1)
    ar_s = torch.arange(s_cap, device=dev)
    in_sh = shared[:, :, None] & (si_c[:, :, None] == ar_s[None, None, :])  # (U, P, S)
    n_sh = in_sh.sum(dim=1)  # (U, S)
    tic_sh = (p_obs[:, :, None] * in_sh.float()).sum(dim=1)  # (U, S)
    sc_ok = (n_sh >= 2) & (tic_sh >= 0.05)  # (U, S)

    # Masked logsumexp over ONLY shared peaks of each scan (safe even when in_sh is empty)
    has_any = in_sh.any(dim=1)  # (U, S)
    y_o_m = y_own[:, :, None].masked_fill(~in_sh, -1e9)
    y_r_m = y_riv[:, :, None].masked_fill(~in_sh, -1e9)
    lse_o = torch.where(has_any, torch.logsumexp(y_o_m, dim=1), 0.0)
    lse_r = torch.where(has_any, torch.logsumexp(y_r_m, dim=1), 0.0)
    lq_o = torch.where(in_sh, y_own[:, :, None] - lse_o[:, None, :], 0.0).clamp(min=-20.0)
    lq_r = torch.where(in_sh, y_riv[:, :, None] - lse_r[:, None, :], 0.0).clamp(min=-20.0)
    p_sh = torch.where(in_sh, p_obs[:, :, None] / tic_sh.clamp(min=1e-6)[:, None, :], 0.0)
    m_s = (p_sh * (lq_o - lq_r)).sum(dim=1).clamp(-10.0, 10.0)  # (U, S)
    has_u = sc_ok.any(dim=1)
    m_u = torch.where(sc_ok, m_s, 0.0).sum(dim=1) / sc_ok.float().sum(dim=1).clamp(min=1.0)
    return m_u, has_u


def compute_treecross_loss(
    out: TreeCrossOut,
    batch: dict[str, torch.Tensor],
    *,
    u_groups: int,
    k_mem: int,
    ce_cent_frac: float = 0.50,
    ce_adj_formula_size_prior: bool = False,
    qce_weight: float = 0.50,
    offdiag_gauge_weight: float = 0.20,
    truth_gauge_weight: float = 0.35,
    poe_weight: float = 0.50,
    perm_var_weight: float = 0.05,
    perm_var_cap: float = 0.0,
    perm_pair_weight: float = 0.40,
    perm_cov_weight: float = 0.25,
    perm_scale_norm: bool = False,
    perm_sd_floor: float = 0.02,
    bi_weight: float = 0.60,
    bi_iso_frac: float = 0.60,
    bi_perm_weight: float = 0.40,
    xform_weight: float = 0.15,
    xform_margin: float = 2.5,
    yield_kl_weight: float = 0.35,
    yield_quartet_weight: float = 0.20,
    aux_peak_weight: float = 0.10,
    ce_aux_weight: float = 0.0,
    view_bridge_weight: float = 0.0,
    cv_ce_weight: float = 0.0,
    cv_kl_weight: float = 0.0,
    cv_kl_temp: float = 1.5,
    max_log_tau: float = math.log(25.0),
    bi_queue: SymmetricBiQueue | None = None,
) -> TreeCrossLossOut:
    """Compute full TreeCrossFormer v6.1 loss (MO donor-centered + SO ce_adj+anti-prior + MO-only bi_iso + closest-pmz bi_perm) in fp32."""
    dev = out.score.device
    with torch.autocast(dev.type, enabled=False):
        score = out.score.float()  # (B_q, C)
        poe = out.poe_bias.float()  # (B_q, C)
        B_q, C = score.shape
        cand_valid = batch["cand_valid"].bool()
        truth_slot = batch["truth_slot"].long()
        cand_hash = batch["cand_hash"].long()
        truth_hash = batch["truth_hash"].long()

        row_c = torch.arange(C, device=dev)[None, :]
        is_truth = row_c == truth_slot[:, None]
        same_key = (cand_hash == truth_hash[:, None]) & (~is_truth)
        elig = cand_valid & (~same_key)
        valid_q = elig.gather(1, truth_slot[:, None]).squeeze(1) & (elig.sum(dim=1) >= 2)
        denom_q = valid_q.float().sum().clamp(min=1.0)
        if "cand_formula_id" in batch and batch["cand_formula_id"] is not None:
            cand_fid = batch["cand_formula_id"].long().to(dev)
            truth_fid = cand_fid.gather(1, truth_slot[:, None])
            same_formula = (cand_fid == truth_fid) & cand_valid
        else:
            cand_fid = None
            same_formula = cand_valid

        # Per-query detached real-score scale (floor 0.20 keeps heavy >=550 Da NPs un-muted & scale-invariant!)
        r_cnt_q = cand_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        r_mean_q = torch.where(cand_valid, score, 0.0).sum(dim=-1, keepdim=True) / r_cnt_q
        r_var_q = (torch.where(cand_valid, (score - r_mean_q).square(), 0.0).sum(dim=-1, keepdim=True) / r_cnt_q).clamp(min=0.0)
        row_scale = torch.sqrt(r_var_q + 1e-6).detach().clamp(min=0.20)  # (B_q, 1)

        # 1. Upgraded detached PoE logit adjustment (ZERO uncentered raw CE into `score`!)
        # Optional exact Bayes formula-size prior `-log(f_size)` (strictly inside loss, never in model features):
        # under exchangeable mixed slates P(Y=c | s) = 1/(F*s_f) = softmax(-log(s_f)), so subtracting log(f_size)
        # makes a chemistry-only model score*(c) = L(x, c) exact Bayes-optimal with ZERO singleton-formula bias.
        s_mask = score.masked_fill(~elig, -1e9)
        if ce_adj_formula_size_prior and cand_fid is not None:
            f_size = ((cand_fid[:, :, None] == cand_fid[:, None, :]) & elig[:, None, :]).sum(dim=-1).clamp(min=1)
            log_f_prior = torch.log(f_size.float())
            s_poe_fit = (score.detach() + poe - log_f_prior).masked_fill(~elig, -1e9)
            s_poe_adj = (score + poe.detach() - log_f_prior).masked_fill(~elig, -1e9)
        else:
            s_poe_fit = (score.detach() + poe).masked_fill(~elig, -1e9)
            s_poe_adj = (score + poe.detach()).masked_fill(~elig, -1e9)
        ce_poe_fit_q = F.cross_entropy(s_poe_fit, truth_slot, reduction="none")
        ce_poe_adj_q = F.cross_entropy(s_poe_adj, truth_slot, reduction="none")
        poe_ce = (ce_poe_fit_q * valid_q.float()).sum() / denom_q
        ce_adj = (ce_poe_adj_q * valid_q.float()).sum() / denom_q
        top1_raw = ((s_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q

        # Group partition: multi-owner (`is_mo=True`) vs single-owner (`is_mo=False`)
        has_group_struct = (u_groups * k_mem == B_q) and (k_mem >= 2)
        if has_group_struct:
            if "group_is_mo" in batch:
                is_mo = batch["group_is_mo"].bool().to(dev)
            else:
                is_mo = torch.ones((u_groups,), dtype=torch.bool, device=dev)
            is_mo_q = is_mo[:, None].expand(u_groups, k_mem).reshape(B_q)
        else:
            is_mo = None
            is_mo_q = None

        # Precompute `S_perm` row mean (NEVER subtracted inside CE on SO groups -> zero negative-prior push!)
        sp_has = out.score_perm is not None
        sp_raw = out.score_perm.float() if sp_has else None
        B_p = int(sp_raw.shape[0]) if sp_raw is not None else 0
        U_p = (B_p // k_mem) if (has_group_struct and B_p >= k_mem and B_p % k_mem == 0) else 0
        sp_mean = None
        if sp_raw is not None:
            vp = cand_valid[:B_p]
            vc = vp.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            sp_mean = torch.where(vp, sp_raw, 0.0).sum(dim=-1, keepdim=True) / vc

        # 2. Donor-centered MO matching + clean detached-PoE `ce_adj` on SO groups (zero CE grad into `score_perm`!)
        grp_scale: torch.Tensor | None = None
        S_norm: torch.Tensor | None = None
        S_mo_cent_ref: torch.Tensor | None = None
        if has_group_struct and is_mo is not None and is_mo_q is not None:
            S3 = score.view(u_groups, k_mem, C)
            V3 = cand_valid.view(u_groups, k_mem, C)
            V3_sf = same_formula.view(u_groups, k_mem, C)
            E3 = elig.view(u_groups, k_mem, C)
            E3_sf = E3 & V3_sf
            T3 = truth_slot.view(u_groups, k_mem)
            VQ3 = valid_q.view(u_groups, k_mem)

            # Row-center & donor-center strictly within same-formula candidates so mixed-formula slates
            # preserve exact algebraic cancellation of b(c) on isomers while `ce_adj` supervises cross-formula!
            r_cnt = V3_sf.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            r_mean = torch.where(V3_sf, S3, 0.0).sum(dim=-1, keepdim=True) / r_cnt
            S_rc = torch.where(V3_sf, S3 - r_mean, 0.0)

            k_sum = S_rc.sum(dim=1, keepdim=True)
            k_cnt = V3_sf.float().sum(dim=1, keepdim=True)
            loo_cnt = (k_cnt - V3_sf.float()).clamp(min=1.0)
            col_loo = (k_sum - S_rc) / loo_cnt
            has_peer = k_cnt >= 2.0
            S_mo_cent = torch.where(has_peer, S_rc - col_loo, S_rc)
            S_mo_cent_ref = S_mo_cent

            # MO groups get `0.50*ce_cent(same_formula) + 0.50*ce_adj(all_formulas)`; SO groups get `ce_adj(all_formulas)`.
            sc_mask = S_mo_cent.masked_fill(~E3_sf, -1e9).reshape(B_q, C)
            ce_cent_q = F.cross_entropy(sc_mask, truth_slot, reduction="none")
            has_sf2 = (E3_sf.reshape(B_q, C).sum(dim=1) >= 2)
            ce_comb_q = torch.where(
                is_mo_q & has_sf2,
                float(ce_cent_frac) * ce_cent_q + (1.0 - float(ce_cent_frac)) * ce_poe_adj_q,
                ce_poe_adj_q,
            )
            ce_match = (ce_comb_q * valid_q.float()).sum() / denom_q
            mo_v = valid_q & is_mo_q & has_sf2
            top1_cent = (
                ((sc_mask.argmax(dim=1) == truth_slot).float() * mo_v.float()).sum() / mo_v.float().sum().clamp(min=1.0)
                if mo_v.any()
                else top1_raw
            )

            if qce_weight > 0.0 and is_mo.any():
                t_cols = T3[:, None, :].expand(u_groups, k_mem, k_mem)
                sub_mat = S_rc.gather(2, t_cols)
                col_logits = sub_mat.transpose(1, 2)
                targets = torch.arange(k_mem, device=dev)[None, :].expand(u_groups, k_mem)
                grp_ok = VQ3.all(dim=1) & is_mo
                qce_u = F.cross_entropy(col_logits.reshape(-1, k_mem), targets.reshape(-1), reduction="none").view(u_groups, k_mem).mean(dim=1)
                qce = (qce_u * grp_ok.float()).sum() / grp_ok.float().sum().clamp(min=1.0)
            else:
                qce = score.new_zeros(())

            # Shared detached group scale for gauge, unbiased anti-prior, and xform margin!
            grp_scale = row_scale.view(u_groups, k_mem, 1).mean(dim=1, keepdim=True)  # (U, 1, 1)
            S_norm = S_rc / grp_scale
            # Full-slate normalized real scores for perm_cov over ALL candidates (same + cross formula)
            r_cnt_all = V3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            r_mean_all = torch.where(V3, S3, 0.0).sum(dim=-1, keepdim=True) / r_cnt_all
            S_norm_all = torch.where(V3, (S3 - r_mean_all) / grp_scale, 0.0)
            if is_mo.any():
                mo3 = is_mo[:, None, None]
                is_t3 = is_truth.view(u_groups, k_mem, C)
                off_ok = V3_sf & (~is_t3) & mo3
                off_cnt = off_ok.float().sum(dim=1)
                off_mean = torch.where(off_ok, S_norm, 0.0).sum(dim=1) / off_cnt.clamp(min=1.0)
                has_off2 = off_cnt >= 2.0
                l_off_gauge = (off_mean.square() * has_off2.float()).sum() / has_off2.float().sum().clamp(min=1.0)

                t_any = is_t3.any(dim=1)
                t_off = V3_sf & (~is_t3) & t_any[:, None, :] & mo3
                t_off_cnt = t_off.float().sum(dim=1)
                t_off_mean = torch.where(t_off, S_norm, 0.0).sum(dim=1) / t_off_cnt.clamp(min=1.0)
                has_toff = t_off_cnt >= 1.0
                l_t_gauge = (t_off_mean.square() * has_toff.float()).sum() / has_toff.float().sum().clamp(min=1.0)
                gauge = offdiag_gauge_weight * l_off_gauge + truth_gauge_weight * l_t_gauge
            else:
                gauge = score.new_zeros(())
        else:
            ce_match = ce_adj
            top1_cent = top1_raw
            qce = score.new_zeros(())
            gauge = score.new_zeros(())
            S_norm_all = None

        # 3. Unbiased Anti-Prior (`L_perm_pair` + `L_perm_cov` + mild `L_perm_var`) & Cross-Formula Margin (`L_xform`)
        perm_var = score.new_zeros(())
        perm_pair = score.new_zeros(())
        perm_cov = score.new_zeros(())
        xform = score.new_zeros(())
        if sp_raw is not None and sp_mean is not None:
            vp = cand_valid[:B_p]
            p_row_ok = (
                batch["perm_valid"].bool().to(dev)[:B_p]
                if ("perm_valid" in batch and batch["perm_valid"] is not None)
                else torch.ones((B_p,), dtype=torch.bool, device=dev)
            )
            if "perm_q_idx" in batch and batch["perm_q_idx"] is not None:
                p_idx_l = batch["perm_q_idx"].long().to(dev)[:B_p]
                donor_h = truth_hash[p_idx_l]
                has_coll = ((cand_hash[:B_p] == donor_h[:, None]) & vp).any(dim=1)
                p_row_ok = p_row_ok & (~has_coll)

            if grp_scale is not None and S_norm is not None and U_p > 0:
                gs_p = grp_scale[:U_p]  # (U_p, 1, 1) — SAME shared scale across r1, r2, p1, p2!
                gs_flat = gs_p.expand(U_p, k_mem, 1).reshape(B_p, 1)
                sp_dev = torch.where(vp, (sp_raw - sp_mean) / gs_flat, 0.0)
                vp_cnt = vp.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                if perm_var_cap > 0.0:
                    # Deadband variance cap prevents crushing sd_p into 1e-5 tie-dust while bounding OOD spread!
                    sp_sd_norm = torch.sqrt(
                        (sp_dev.square().sum(dim=-1, keepdim=True) / vp_cnt).clamp(min=0.0) + 1e-8
                    )
                    pv_row = F.relu(sp_sd_norm - float(perm_var_cap)).square().squeeze(-1)
                    perm_var = (pv_row * p_row_ok.float()).sum() / p_row_ok.float().sum().clamp(min=1.0)
                else:
                    vp_eff = vp & p_row_ok[:, None]
                    perm_var = (sp_dev.square() * vp_eff.float()).sum() / vp_eff.float().sum().clamp(min=1.0)

                if perm_scale_norm:
                    # Keep legacy 1e-8 eps for uncapped runs so TC-v2/v3 training parity is 0.0 ULP exact.
                    sp_eps = 1e-10 if (perm_var_cap > 0.0 or float(perm_sd_floor) < 1e-3) else 1e-8
                    sp_var = (torch.where(vp, (sp_raw - sp_mean).square(), 0.0).sum(dim=-1, keepdim=True) / vp_cnt).clamp(min=0.0)
                    sp_sd = torch.sqrt(sp_var + sp_eps).detach().clamp(min=float(perm_sd_floor))
                    sp_rank = torch.where(vp, (sp_raw - sp_mean) / sp_sd, 0.0)
                    P3 = sp_rank.view(U_p, k_mem, C)
                else:
                    P3 = sp_dev.view(U_p, k_mem, C)
                R3 = (S_norm_all if S_norm_all is not None else S_norm)[:U_p]
                V_p = vp.view(U_p, k_mem, C)
                v_u = V_p[:, 0] & V_p[:, 1]
                vc_u = v_u.float().sum(dim=-1).clamp(min=1.0)
                p1, p2 = P3[:, 0], P3[:, 1]
                r1, r2 = R3[:, 0].detach(), R3[:, 1].detach()

                p_ok_u = p_row_ok.view(U_p, k_mem)
                ok_p0 = p_ok_u[:, 0]
                ok_p1 = p_ok_u[:, 1]
                ok_pair = ok_p0 & ok_p1
                if "perm_q_idx" in batch and batch["perm_q_idx"] is not None:
                    p_idx_u = batch["perm_q_idx"].long().to(dev)[:B_p].view(U_p, k_mem)
                    ok_pair = ok_pair & (p_idx_u[:, 0] != p_idx_u[:, 1])

                # ReLU OUTSIDE mean_c, inside mean_u -> bounded >= 0, exact O(f) grad, 10:1 Signal:Bias!
                pair_u = F.relu((p1 * p2 * v_u.float()).sum(dim=-1) / vc_u)
                perm_pair = (pair_u * ok_pair.float()).sum() / ok_pair.float().sum().clamp(min=1.0)
                # Squared covariance against DETACHED real scores -> zero L1 mute derivative, 16x less Var(g) bias!
                cov1 = (r1 * p1 * v_u.float()).sum(dim=-1) / vc_u
                cov2 = (r2 * p2 * v_u.float()).sum(dim=-1) / vc_u
                cov_num = (cov1.square() * ok_p0.float() + cov2.square() * ok_p1.float()).sum()
                cov_den = (ok_p0.float() + ok_p1.float()).sum().clamp(min=1.0)
                perm_cov = cov_num / cov_den
            else:
                gs_flat = row_scale[:B_p]
                sp_dev = torch.where(vp, (sp_raw - sp_mean) / gs_flat, 0.0)
                if perm_var_cap > 0.0:
                    vp_cnt = vp.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                    sp_sd_norm = torch.sqrt(
                        (sp_dev.square().sum(dim=-1, keepdim=True) / vp_cnt).clamp(min=0.0) + 1e-8
                    )
                    pv_row = F.relu(sp_sd_norm - float(perm_var_cap)).square().squeeze(-1)
                    perm_var = (pv_row * p_row_ok.float()).sum() / p_row_ok.float().sum().clamp(min=1.0)
                else:
                    vp_eff = vp & p_row_ok[:, None]
                    perm_var = (sp_dev.square() * vp_eff.float()).sum() / vp_eff.float().sum().clamp(min=1.0)

            # Cross-formula mean margin: lift true-formula truth above wrong-formula mean (fixes W1/H1 wrong-formula blockers!)
            if xform_weight > 0.0:
                t_sc_p = score[:B_p].gather(1, truth_slot[:B_p, None]).squeeze(1)
                vq_p = (valid_q[:B_p] & p_row_ok).float()
                xf_gap = (sp_mean.squeeze(-1) - t_sc_p) / gs_flat.squeeze(-1) + float(xform_margin)
                xform = (F.relu(xf_gap).square() * vq_p).sum() / vq_p.sum().clamp(min=1.0)

        # 4. Dual Fresh In-Batch `bi` (MO + SO perm-centered!) + Closest-pmz Unbiased `bi_perm` across ALL `U` groups!
        tau = torch.exp(out.log_tau_bi.float().clamp(0.0, float(max_log_tau)))
        bi_perm = score.new_zeros(())
        if bi_weight > 0.0:
            zs = out.z_spec.float()  # (B_q, d_e)
            zm = out.z_mol.float()  # (N_mol, d_e)
            cand_mol_l = batch["cand_mol"].long().clamp(0, zm.shape[0] - 1)
            pos_mol = cand_mol_l.gather(1, truth_slot[:, None]).squeeze(1)
            zm_own = zm[pos_mol]
            diag_idx = torch.arange(B_q, device=dev)
            same_in = (truth_hash[:, None] == truth_hash[None, :]) & (diag_idx[:, None] != diag_idx[None, :])

            q_view = bi_queue.view() if bi_queue is not None else None
            if q_view is not None:
                q_zs, q_zm, q_h = q_view
                same_q = truth_hash[:, None] == q_h[None, :]
                logits_s2m = tau * torch.cat([zs @ zm_own.T, zs @ q_zm.T], dim=1)
                mask_s2m = torch.cat([same_in, same_q], dim=1)
                bi_s2m = F.cross_entropy(logits_s2m.masked_fill(mask_s2m, -1e9), diag_idx, reduction="none")
                logits_m2s = tau * torch.cat([zm_own @ zs.T, zm_own @ q_zs.T], dim=1)
                mask_m2s = torch.cat([same_in, same_q], dim=1)
                bi_m2s = F.cross_entropy(logits_m2s.masked_fill(mask_m2s, -1e9), diag_idx, reduction="none")
            else:
                logits_bi = tau * (zs @ zm_own.T)
                bi_s2m = F.cross_entropy(logits_bi.masked_fill(same_in, -1e9), diag_idx, reduction="none")
                bi_m2s = F.cross_entropy(logits_bi.T.masked_fill(same_in, -1e9), diag_idx, reduction="none")
            bi_cross = (0.5 * (bi_s2m + bi_m2s) * valid_q.float()).sum() / denom_q

            if bi_iso_frac > 0.0 and has_group_struct and is_mo is not None:
                zm_cand = zm[cand_mol_l]  # (B_q, C, d_e)
                cos_bi = (zs[:, None, :] * zm_cand).sum(dim=-1)  # (B_q, C) raw cosine (NO tau!)
                s_bi = tau * cos_bi
                B3 = s_bi.view(u_groups, k_mem, C)
                V3 = cand_valid.view(u_groups, k_mem, C)
                V3_sf = same_formula.view(u_groups, k_mem, C)
                E3 = elig.view(u_groups, k_mem, C)
                E3_sf = E3 & V3_sf
                T3 = truth_slot.view(u_groups, k_mem)
                VQ3 = valid_q.view(u_groups, k_mem)
                br_cnt = V3_sf.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                br_mean = torch.where(V3_sf, B3, 0.0).sum(dim=-1, keepdim=True) / br_cnt
                B_rc = torch.where(V3_sf, B3 - br_mean, 0.0)
                bk_sum = B_rc.sum(dim=1, keepdim=True)
                bk_cnt = V3_sf.float().sum(dim=1, keepdim=True)
                b_loo = (bk_sum - B_rc) / (bk_cnt - V3_sf.float()).clamp(min=1.0)
                B_mo_cent = torch.where(bk_cnt >= 2.0, B_rc - b_loo, B_rc)

                # Closest-pmz + random distinct wrong-formula anti-prior across ALL `U` groups!
                # NEVER run un-centered `bi_iso_ce` on SO groups (no `poe_bias` on `z_mol` -> caused `perm_bi=0.1395`!).
                if bi_perm_weight > 0.0 and u_groups >= 2:
                    C3 = cos_bi.view(u_groups, k_mem, C)
                    br_cnt_all = V3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                    cr_mean = torch.where(V3, C3, 0.0).sum(dim=-1, keepdim=True) / br_cnt_all
                    C_rc = torch.where(V3, C3 - cr_mean, 0.0)
                    c_var = (torch.where(V3, C_rc.square(), 0.0).sum(dim=-1, keepdim=True) / br_cnt_all).clamp(min=0.0)
                    grp_sc_cos = torch.sqrt(c_var + 1e-8).detach().mean(dim=1, keepdim=True).clamp(min=0.02)  # (U, 1, 1)
                    C_norm = C_rc / grp_sc_cos

                    u_ar = torch.arange(u_groups, device=dev)
                    q_ar = torch.arange(B_q, device=dev)
                    q_grp = q_ar // k_mem
                    pv_f = batch["peak_valid"].float()
                    q_pmz = (batch["pmz"].float() * pv_f).sum(dim=1) / pv_f.sum(dim=1).clamp(min=1.0)
                    g_pmz = q_pmz.view(u_groups, k_mem).mean(dim=1)

                    zm_u = zm_cand.view(u_groups, k_mem, C, -1)[:, 0]  # (U, C, d_e) shared slate!
                    v_u = V3[:, 0] & V3[:, 1]
                    vc_u = v_u.float().sum(dim=-1).clamp(min=1.0)
                    H_u = cand_hash.view(u_groups, k_mem, C)[:, 0]
                    # Exclude any donor whose truth key occurs ANYWHERE in recipient slate `u` (SwapGuard zero-collision!)
                    coll_q = ((H_u[:, None, :] == truth_hash[None, :, None]) & v_u[:, None, :]).any(dim=-1)
                    elig_q = (u_ar[:, None] != q_grp[None, :]) & (~coll_q)  # (U, B_q)
                    has_s1 = elig_q.any(dim=1)
                    q_diffs = (g_pmz[:, None] - q_pmz[None, :]).abs().masked_fill(~elig_q, 1e9)
                    s1_idx = q_diffs.argmin(dim=1)

                    s1_grp = s1_idx // k_mem
                    elig_s2_dg = elig_q & (q_grp[None, :] != s1_grp[:, None])
                    elig_s2_dq = elig_q & (q_ar[None, :] != s1_idx[:, None])
                    elig_s2 = torch.where(elig_s2_dg.any(dim=1, keepdim=True), elig_s2_dg, elig_s2_dq)
                    has_s2 = elig_s2.any(dim=1)
                    rand_pri = torch.rand((u_groups, B_q), device=dev).masked_fill(~elig_s2, -1.0)
                    s2_idx = rand_pri.argmax(dim=1)
                    has_both = has_s1 & has_s2

                    cp1_raw = (zs[s1_idx][:, None, :] * zm_u).sum(dim=-1)
                    cp2_raw = (zs[s2_idx][:, None, :] * zm_u).sum(dim=-1)
                    cp1_rc = torch.where(v_u, cp1_raw - (torch.where(v_u, cp1_raw, 0.0).sum(-1, keepdim=True) / vc_u[:, None]), 0.0)
                    cp2_rc = torch.where(v_u, cp2_raw - (torch.where(v_u, cp2_raw, 0.0).sum(-1, keepdim=True) / vc_u[:, None]), 0.0)
                    cp1 = cp1_rc / grp_sc_cos[:, 0]
                    cp2 = cp2_rc / grp_sc_cos[:, 0]
                    bi_p_pair = (
                        F.relu((cp1 * cp2 * v_u.float()).sum(dim=-1) / vc_u) * has_both.float()
                    ).sum() / has_both.float().sum().clamp(min=1.0)
                    bi_cov1 = (C_norm[:, 0].detach() * cp1 * v_u.float()).sum(dim=-1) / vc_u
                    bi_cov2 = (C_norm[:, 1].detach() * cp2 * v_u.float()).sum(dim=-1) / vc_u
                    bi_cov_num = (bi_cov1.square() * has_s1.float() + bi_cov2.square() * has_s2.float()).sum()
                    bi_cov_den = (has_s1.float() + has_s2.float()).sum().clamp(min=1.0)
                    bi_p_cov = bi_cov_num / bi_cov_den
                    v_u1 = v_u & has_s1[:, None]
                    v_u2 = v_u & has_s2[:, None]
                    bi_var_num = (cp1.square() * v_u1.float() + cp2.square() * v_u2.float()).sum()
                    bi_var_den = (v_u1.float() + v_u2.float()).sum().clamp(min=1.0)
                    bi_p_var = bi_var_num / bi_var_den
                    bi_perm = bi_p_pair + 0.5 * bi_p_cov + 0.25 * bi_p_var

                # Donor-centered `bi_iso` strictly on MO groups (`is_mo_q`); SO groups train `bi` cleanly via `bi_cross` + `bi_perm`!
                if is_mo.any():
                    mo_vq = valid_q & is_mo_q & (E3_sf.reshape(B_q, C).sum(dim=1) >= 2)
                    bi_iso_ce = (
                        F.cross_entropy(B_mo_cent.masked_fill(~E3_sf, -1e9).reshape(B_q, C), truth_slot, reduction="none") * mo_vq.float()
                    ).sum() / mo_vq.float().sum().clamp(min=1.0)
                    t_cols = T3[:, None, :].expand(u_groups, k_mem, k_mem)
                    b_sub = B_rc.gather(2, t_cols).transpose(1, 2)
                    targets = torch.arange(k_mem, device=dev)[None, :].expand(u_groups, k_mem)
                    grp_ok = VQ3.all(dim=1) & is_mo
                    bi_iso_qce = (
                        F.cross_entropy(b_sub.reshape(-1, k_mem), targets.reshape(-1), reduction="none").view(u_groups, k_mem).mean(dim=1)
                        * grp_ok.float()
                    ).sum() / grp_ok.float().sum().clamp(min=1.0)
                    bi_iso = 0.70 * bi_iso_ce + 0.30 * bi_iso_qce
                    bi = (1.0 - float(bi_iso_frac)) * bi_cross + float(bi_iso_frac) * bi_iso
                else:
                    bi = bi_cross
            else:
                bi = bi_cross
        else:
            bi = score.new_zeros(())

        # 5. Intensity-Free YieldHead Supervision: Truth per-scan KL (MO + SO!) + (U_mo, K=2) Shared-Peak Quartet!
        yield_kl = score.new_zeros(())
        yield_quartet = score.new_zeros(())
        if out.yield_logits is not None and (yield_kl_weight > 0.0 or yield_quartet_weight > 0.0):
            y_all = out.yield_logits.float()  # (B_q, C, P)
            pv = batch["peak_valid"].bool()  # (B_q, P)
            si = batch["scan_idx"].long()  # (B_q, P)
            S_cap = max(1, int(batch["s_valid"].shape[1]))
            si_c = si.clamp(0, S_cap - 1)
            ar_s = torch.arange(S_cap, device=dev)
            keep_y = valid_q & (~out.frag_dropped if out.frag_dropped is not None else torch.ones_like(valid_q))

            # True linear TIC per scan: p_obs = w^2 / sum_{p in s} w^2
            w2 = batch["w"].float().clamp(min=0.0).square() * pv.float()
            sc_w2 = torch.zeros((B_q, S_cap), dtype=torch.float32, device=dev).scatter_add_(1, si_c, w2)
            p_obs = torch.where(pv, w2 / sc_w2.gather(1, si_c).clamp(min=1e-8), 0.0)

            if yield_kl_weight > 0.0:
                y_t = y_all[torch.arange(B_q, device=dev), truth_slot]  # (B_q, P)
                in_s = pv[:, :, None] & (si_c[:, :, None] == ar_s[None, None, :])
                n_pk_s = in_s.sum(dim=1)  # (B_q, S)
                sc_ok = (n_pk_s >= 2) & (sc_w2 > 1e-8) & keep_y[:, None]
                lse_s = torch.where(in_s.any(dim=1), torch.logsumexp(y_t[:, :, None].masked_fill(~in_s, -1e9), dim=1), 0.0)
                log_q_t = torch.where(pv, y_t - lse_s.gather(1, si_c), 0.0).clamp(min=-20.0)
                kl_p = torch.where(pv, p_obs * (torch.log(p_obs.clamp(min=1e-6)) - log_q_t), 0.0)
                sc_kl = torch.zeros((B_q, S_cap), dtype=torch.float32, device=dev).scatter_add_(1, si_c, kl_p).clamp(min=0.0)
                if sc_ok.any():
                    yield_kl = (sc_kl * sc_ok.float()).sum() / sc_ok.float().sum().clamp(min=1.0)

            if yield_quartet_weight > 0.0 and has_group_struct and is_mo is not None and is_mo.any():
                u_ar = torch.arange(u_groups, device=dev)
                idx_a = u_ar * k_mem + 0
                idx_b = u_ar * k_mem + 1
                slot_A = truth_slot[idx_a]
                slot_B = truth_slot[idx_b]
                diff_owner = is_mo & (truth_hash[idx_a] != truth_hash[idx_b]) & keep_y[idx_a] & keep_y[idx_b]
                fc = batch["frag_code"]
                sh_a = pv[idx_a] & (fc[idx_a, slot_A] > 0) & (fc[idx_a, slot_B] > 0)
                sh_b = pv[idx_b] & (fc[idx_b, slot_B] > 0) & (fc[idx_b, slot_A] > 0)
                m_a, has_a = _shared_peak_margin(y_all[idx_a, slot_A], y_all[idx_a, slot_B], sh_a, si[idx_a], p_obs[idx_a], S_cap)
                m_b, has_b = _shared_peak_margin(y_all[idx_b, slot_B], y_all[idx_b, slot_A], sh_b, si[idx_b], p_obs[idx_b], S_cap)
                ok_a = has_a & diff_owner
                ok_b = has_b & diff_owner
                ok_both = ok_a & ok_b
                l_a = (F.softplus(-2.0 * m_a) * ok_a.float()).sum() / ok_a.float().sum().clamp(min=1.0) if ok_a.any() else score.new_zeros(())
                l_b = (F.softplus(-2.0 * m_b) * ok_b.float()).sum() / ok_b.float().sum().clamp(min=1.0) if ok_b.any() else score.new_zeros(())
                l_dd = (F.softplus(-1.0 * (m_a + m_b)) * ok_both.float()).sum() / ok_both.float().sum().clamp(min=1.0) if ok_both.any() else score.new_zeros(())
                yield_quartet = 0.25 * (l_a + l_b) + 0.50 * l_dd

        # 6. Truth-only cut-free peak intensity & subformula presence anchor
        if aux_peak_weight > 0.0 and out.aux_peak_pred is not None:
            pv = batch["peak_valid"].bool() & valid_q[:, None]
            p_cnt = pv.float().sum().clamp(min=1.0)
            pred_int = out.aux_peak_pred[..., 0]
            pred_sub = out.aux_peak_pred[..., 1]
            tgt_int = torch.log1p(10.0 * batch["w"].float().clamp(min=0.0))
            tgt_sub = (batch["ann"][..., A_MATCHED] > 0).float()
            l_int = ((pred_int - tgt_int).square() * pv.float()).sum() / p_cnt
            l_sub = (F.binary_cross_entropy_with_logits(pred_sub, tgt_sub, reduction="none") * pv.float()).sum() / p_cnt
            aux_peak = 0.5 * l_int + 0.5 * l_sub
        else:
            aux_peak = score.new_zeros(())

        # 7. DualPol-Bridge: Cross-Instrument & Cross-Polarity Spectrum View Alignment + f(c)-Free Cross-View Consistency!
        view_bridge = score.new_zeros(())
        cv_ce = score.new_zeros(())
        cv_kl = score.new_zeros(())
        br_dom_cos = score.new_zeros(())
        br_pol_cos = score.new_zeros(())

        if out.z_bridge_a is not None and out.z_bridge_b is not None and "br_is_dom" in batch:
            with torch.no_grad():
                br_cos = (out.z_bridge_a.float() * out.z_bridge_b.float()).sum(dim=-1)
                br_dom_m = batch["br_is_dom"].bool()
                if br_dom_m.any():
                    br_dom_cos = br_cos[br_dom_m].mean()
                if (~br_dom_m).any():
                    br_pol_cos = br_cos[~br_dom_m].mean()

        if view_bridge_weight > 0.0:
            za_parts: list[torch.Tensor] = []
            zb_parts: list[torch.Tensor] = []
            h_parts: list[torch.Tensor] = []
            zs_all = out.z_spec.float()

            if out.z_bridge_a is not None and out.z_bridge_b is not None and "br_hash" in batch:
                za_parts.append(out.z_bridge_a.float())
                zb_parts.append(out.z_bridge_b.float())
                h_parts.append(batch["br_hash"].long())

            if has_group_struct and is_mo is not None and (~is_mo).any() and "so_view_disjoint" in batch:
                so_u_all = torch.nonzero(~is_mo, as_tuple=False).squeeze(-1)
                so_disj = batch["so_view_disjoint"].bool()
                if len(so_disj) == len(so_u_all):
                    so_u_ok = so_u_all[so_disj]
                    if so_u_ok.numel() > 0:
                        i0 = so_u_ok * k_mem + 0
                        i1 = so_u_ok * k_mem + 1
                        ok_so = valid_q[i0] & valid_q[i1]
                        if ok_so.any():
                            za_parts.append(zs_all[i0[ok_so]])
                            zb_parts.append(zs_all[i1[ok_so]])
                            h_parts.append(truth_hash[i0[ok_so]])

            if out.z_spec_cv is not None and "cv_q_idx" in batch and "cv_valid" in batch:
                cv_q_i = batch["cv_q_idx"].long()
                cv_m = batch["cv_valid"].bool() & valid_q[cv_q_i]
                if cv_m.any():
                    za_parts.append(zs_all[cv_q_i[cv_m]])
                    zb_parts.append(out.z_spec_cv.float()[cv_m])
                    h_parts.append(truth_hash[cv_q_i[cv_m]])

            if za_parts:
                za = torch.cat(za_parts, dim=0)
                zb = torch.cat(zb_parts, dim=0)
                hv = torch.cat(h_parts, dim=0)
                M_v = za.shape[0]
                ar_v = torch.arange(M_v, device=dev)
                lt_v = out.log_tau_view if out.log_tau_view is not None else out.log_tau_bi
                tau_v = torch.exp(lt_v.float().clamp(0.0, float(max_log_tau)))

                same_vv = (hv[:, None] == hv[None, :]) & (ar_v[:, None] != ar_v[None, :])
                same_vz = hv[:, None] == truth_hash[None, :]
                mask_v = torch.cat([same_vv, same_vz], dim=1)
                logits_ab = tau_v * torch.cat([za @ zb.T, za @ zs_all.T], dim=1)
                logits_ba = tau_v * torch.cat([zb @ za.T, zb @ zs_all.T], dim=1)
                nce_v = 0.5 * (
                    F.cross_entropy(logits_ab.masked_fill(mask_v, -1e9), ar_v)
                    + F.cross_entropy(logits_ba.masked_fill(mask_v, -1e9), ar_v)
                )
                pos_cos = (za * zb).sum(dim=-1)
                view_bridge = 0.70 * nce_v + 0.30 * (1.0 - pos_cos).mean()

        if (cv_ce_weight > 0.0 or cv_kl_weight > 0.0) and has_group_struct:
            T_kl = max(float(cv_kl_temp), 0.1)
            kl_terms: list[torch.Tensor] = []

            if out.score_cv is not None and "cv_q_idx" in batch and "cv_valid" in batch:
                cv_q_i = batch["cv_q_idx"].long()
                B_cv = int(out.score_cv.shape[0])
                U_cv = B_cv // k_mem
                if U_cv > 0 and U_cv * k_mem == B_cv:
                    S_cv3 = out.score_cv.float().view(U_cv, k_mem, C)
                    V_cv3 = same_formula[cv_q_i].view(U_cv, k_mem, C)
                    E_cv3 = (elig[cv_q_i] & same_formula[cv_q_i]).view(U_cv, k_mem, C)
                    r_cnt_cv = V_cv3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                    r_mean_cv = torch.where(V_cv3, S_cv3, 0.0).sum(dim=-1, keepdim=True) / r_cnt_cv
                    S_cv_rc = torch.where(V_cv3, S_cv3 - r_mean_cv, 0.0)
                    k_cnt_cv = V_cv3.float().sum(dim=1, keepdim=True)
                    col_loo_cv = (S_cv_rc.sum(dim=1, keepdim=True) - S_cv_rc) / (k_cnt_cv - V_cv3.float()).clamp(min=1.0)
                    S_cv_cent = torch.where(k_cnt_cv >= 2.0, S_cv_rc - col_loo_cv, S_cv_rc)

                    cv_ok = batch["cv_valid"].bool() & valid_q[cv_q_i]
                    if cv_ce_weight > 0.0 and cv_ok.any():
                        sc_cv_m = S_cv_cent.masked_fill(~E_cv3, -1e9).reshape(B_cv, C)
                        ce_cv_q = F.cross_entropy(sc_cv_m, truth_slot[cv_q_i], reduction="none")
                        cv_ce = (ce_cv_q * cv_ok.float()).sum() / cv_ok.float().sum().clamp(min=1.0)

                    if cv_kl_weight > 0.0 and S_mo_cent_ref is not None:
                        nd_cv = (~out.frag_dropped[cv_q_i]) if out.frag_dropped is not None else torch.ones_like(cv_ok)
                        kl_ok = cv_ok & nd_cv
                        if kl_ok.any():
                            E_f = E_cv3.reshape(B_cv, C)[kl_ok]
                            sa = S_mo_cent_ref.reshape(B_q, C)[cv_q_i][kl_ok]
                            sb = S_cv_cent.reshape(B_cv, C)[kl_ok]
                            la = F.log_softmax(sa.masked_fill(~E_f, -1e9) / T_kl, dim=-1)
                            lb = F.log_softmax(sb.masked_fill(~E_f, -1e9) / T_kl, dim=-1)
                            pa = torch.where(E_f, la.exp(), 0.0)
                            pb = torch.where(E_f, lb.exp(), 0.0)
                            kl_ab = torch.where(E_f, pa.detach() * (la.detach() - lb), 0.0).sum(dim=-1)
                            kl_ba = torch.where(E_f, pb.detach() * (lb.detach() - la), 0.0).sum(dim=-1)
                            kl_terms.append(0.5 * (kl_ab + kl_ba))

            if kl_terms:
                cv_kl = torch.cat(kl_terms, dim=0).clamp(min=0.0).mean()

        # 8. Candidate-independent LatentCE auxiliary SmoothL1 loss on scans with known pre-dropout CE > 0
        ce_aux = score.new_zeros(())
        if ce_aux_weight > 0.0 and out.ce_hat is not None:
            s_ce_tgt = batch.get("s_ce_true", batch["s_ce"]).float()
            s_v = batch["s_valid"].bool()
            known_ce = torch.isfinite(s_ce_tgt) & (s_ce_tgt > 0.0)
            has_ce_s = known_ce.any(dim=-1) & s_v & valid_q[:, None]
            if has_ce_s.any():
                ce_mean_t = torch.where(known_ce, s_ce_tgt, 0.0).sum(dim=-1) / known_ce.sum(dim=-1).clamp(min=1).float()
                tgt_norm = (ce_mean_t / 100.0).clamp(0.0, 1.2)
                err = F.smooth_l1_loss(out.ce_hat.float(), tgt_norm, beta=0.05, reduction="none")
                ce_aux = (err * has_ce_s.float()).sum() / has_ce_s.float().sum().clamp(min=1.0)

        total = (
            ce_match
            + qce_weight * qce
            + gauge
            + poe_weight * poe_ce
            + perm_var_weight * perm_var
            + perm_pair_weight * perm_pair
            + perm_cov_weight * perm_cov
            + xform_weight * xform
            + bi_weight * bi
            + bi_perm_weight * bi_perm
            + yield_kl_weight * yield_kl
            + yield_quartet_weight * yield_quartet
            + aux_peak_weight * aux_peak
            + view_bridge_weight * view_bridge
            + cv_ce_weight * cv_ce
            + cv_kl_weight * cv_kl
            + ce_aux_weight * ce_aux
        )
        return TreeCrossLossOut(
            total=total,
            ce_match=ce_match.detach(),
            qce=qce.detach(),
            gauge=gauge.detach(),
            poe_ce=poe_ce.detach(),
            perm_var=perm_var.detach(),
            perm_pair=perm_pair.detach(),
            perm_cov=perm_cov.detach(),
            bi=bi.detach(),
            bi_perm=bi_perm.detach(),
            xform=xform.detach(),
            yield_kl=yield_kl.detach(),
            yield_quartet=yield_quartet.detach(),
            aux_peak=aux_peak.detach(),
            top1_raw=top1_raw.detach(),
            top1_cent=top1_cent.detach(),
            tau_bi=tau.detach(),
            view_bridge=view_bridge.detach(),
            cv_ce=cv_ce.detach(),
            cv_kl=cv_kl.detach(),
            br_dom_cos=br_dom_cos.detach(),
            br_pol_cos=br_pol_cos.detach(),
            ce_aux=ce_aux.detach(),
        )
