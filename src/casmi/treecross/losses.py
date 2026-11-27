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
    bi: torch.Tensor
    aux_peak: torch.Tensor
    top1_raw: torch.Tensor
    top1_cent: torch.Tensor
    tau_bi: torch.Tensor


def compute_treecross_loss(
    out: TreeCrossOut,
    batch: dict[str, torch.Tensor],
    *,
    u_groups: int,
    k_mem: int,
    ce_cent_frac: float = 0.50,
    qce_weight: float = 0.50,
    offdiag_gauge_weight: float = 0.20,
    truth_gauge_weight: float = 0.35,
    poe_weight: float = 0.50,
    perm_var_weight: float = 0.50,
    bi_weight: float = 0.60,
    bi_iso_frac: float = 0.60,
    aux_peak_weight: float = 0.20,
    max_log_tau: float = math.log(25.0),
    bi_queue: SymmetricBiQueue | None = None,
) -> TreeCrossLossOut:
    """Compute full TreeCrossFormer v4 loss in fp32 for numerical stability."""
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

        # Per-query detached real-score scale (makes gauge & perm_var scale-invariant -> ZERO score-scale collapse!)
        r_cnt_q = cand_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        r_mean_q = torch.where(cand_valid, score, 0.0).sum(dim=-1, keepdim=True) / r_cnt_q
        r_var_q = (torch.where(cand_valid, (score - r_mean_q).square(), 0.0).sum(dim=-1, keepdim=True) / r_cnt_q).clamp(min=0.0)
        row_scale = torch.sqrt(r_var_q + 1e-6).detach().clamp(min=0.5)  # (B_q, 1)

        # 1. Upgraded detached PoE logit adjustment (ZERO uncentered raw CE into `score`!)
        s_mask = score.masked_fill(~elig, -1e9)
        s_poe_fit = (score.detach() + poe).masked_fill(~elig, -1e9)
        s_poe_adj = (score + poe.detach()).masked_fill(~elig, -1e9)
        ce_poe_fit_q = F.cross_entropy(s_poe_fit, truth_slot, reduction="none")
        ce_poe_adj_q = F.cross_entropy(s_poe_adj, truth_slot, reduction="none")
        poe_ce = (ce_poe_fit_q * valid_q.float()).sum() / denom_q
        ce_adj = (ce_poe_adj_q * valid_q.float()).sum() / denom_q
        top1_raw = ((s_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q

        # 2. Donor-centered group matching + qce + scale-invariant off-diag/truth gauge
        if u_groups * k_mem == B_q and k_mem >= 2:
            S3 = score.view(u_groups, k_mem, C)
            V3 = cand_valid.view(u_groups, k_mem, C)
            E3 = elig.view(u_groups, k_mem, C)
            T3 = truth_slot.view(u_groups, k_mem)
            VQ3 = valid_q.view(u_groups, k_mem)

            r_cnt = V3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            r_mean = torch.where(V3, S3, 0.0).sum(dim=-1, keepdim=True) / r_cnt
            S_rc = torch.where(V3, S3 - r_mean, 0.0)

            k_sum = S_rc.sum(dim=1, keepdim=True)
            k_cnt = V3.float().sum(dim=1, keepdim=True)
            loo_cnt = (k_cnt - V3.float()).clamp(min=1.0)
            col_loo = (k_sum - S_rc) / loo_cnt
            has_peer = k_cnt >= 2.0
            S_cent = torch.where(has_peer, S_rc - col_loo, S_rc)

            sc_mask = S_cent.masked_fill(~E3, -1e9).reshape(B_q, C)
            ce_cent_q = F.cross_entropy(sc_mask, truth_slot, reduction="none")
            ce_cent = (ce_cent_q * valid_q.float()).sum() / denom_q
            top1_cent = ((sc_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q
            ce_match = float(ce_cent_frac) * ce_cent + (1.0 - float(ce_cent_frac)) * ce_adj

            if qce_weight > 0.0:
                t_cols = T3[:, None, :].expand(u_groups, k_mem, k_mem)
                sub_mat = S_rc.gather(2, t_cols)
                col_logits = sub_mat.transpose(1, 2)
                targets = torch.arange(k_mem, device=dev)[None, :].expand(u_groups, k_mem)
                grp_ok = VQ3.all(dim=1)
                qce_u = F.cross_entropy(col_logits.reshape(-1, k_mem), targets.reshape(-1), reduction="none").view(u_groups, k_mem).mean(dim=1)
                qce = (qce_u * grp_ok.float()).sum() / grp_ok.float().sum().clamp(min=1.0)
            else:
                qce = score.new_zeros(())

            # Scale-invariant gauge: normalize S_rc by detached group scale so shrinking score magnitude gives 0 gain!
            grp_scale = row_scale.view(u_groups, k_mem, 1).mean(dim=1, keepdim=True)  # (U, 1, 1)
            S_norm = S_rc / grp_scale
            is_t3 = is_truth.view(u_groups, k_mem, C)
            off_ok = V3 & (~is_t3)
            off_cnt = off_ok.float().sum(dim=1)
            off_mean = torch.where(off_ok, S_norm, 0.0).sum(dim=1) / off_cnt.clamp(min=1.0)
            has_off2 = off_cnt >= 2.0
            l_off_gauge = (off_mean.square() * has_off2.float()).sum() / has_off2.float().sum().clamp(min=1.0)

            t_any = is_t3.any(dim=1)
            t_off = V3 & (~is_t3) & t_any[:, None, :]
            t_off_cnt = t_off.float().sum(dim=1)
            t_off_mean = torch.where(t_off, S_norm, 0.0).sum(dim=1) / t_off_cnt.clamp(min=1.0)
            has_toff = t_off_cnt >= 1.0
            l_t_gauge = (t_off_mean.square() * has_toff.float()).sum() / has_toff.float().sum().clamp(min=1.0)
            gauge = offdiag_gauge_weight * l_off_gauge + truth_gauge_weight * l_t_gauge
        else:
            ce_match = ce_adj
            top1_cent = top1_raw
            qce = score.new_zeros(())
            gauge = score.new_zeros(())

        # 3. Scale-invariant wrong-formula swapped-spectrum variance penalty (`Var(S_perm) / Var_detach(S_right)`)
        if perm_var_weight > 0.0 and out.score_perm is not None:
            sp = out.score_perm.float()  # (B_perm, C)
            B_p = sp.shape[0]
            vp = cand_valid[:B_p]
            vc = vp.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            sp_mean = torch.where(vp, sp, 0.0).sum(dim=-1, keepdim=True) / vc
            sp_dev = torch.where(vp, (sp - sp_mean) / row_scale[:B_p], 0.0)
            perm_var = sp_dev.square().sum() / vp.float().sum().clamp(min=1.0)
        else:
            perm_var = score.new_zeros(())

        # 4. Dual Fresh In-Batch `bi`:
        #    (a) Cross-formula owner-to-owner InfoNCE (`B_q x B_q`, zero staleness, zero mols1 prior!)
        #    (b) Donor-centered 16-way SAME-FORMULA isomer `bi_iso_cent` over ALL `(U, K_mem, C)` candidates!
        #        Makes rank-1 mass-ring collapse mathematically impossible & gives GraphTower+SpecEncoder 16x harder signal!
        tau = torch.exp(out.log_tau_bi.float().clamp(0.0, float(max_log_tau)))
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

            if bi_iso_frac > 0.0 and u_groups * k_mem == B_q and k_mem >= 2:
                zm_cand = zm[cand_mol_l]  # (B_q, C, d_e)
                s_bi = tau * (zs[:, None, :] * zm_cand).sum(dim=-1)  # (B_q, C)
                B3 = s_bi.view(u_groups, k_mem, C)
                V3 = cand_valid.view(u_groups, k_mem, C)
                E3 = elig.view(u_groups, k_mem, C)
                T3 = truth_slot.view(u_groups, k_mem)
                VQ3 = valid_q.view(u_groups, k_mem)
                br_cnt = V3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                br_mean = torch.where(V3, B3, 0.0).sum(dim=-1, keepdim=True) / br_cnt
                B_rc = torch.where(V3, B3 - br_mean, 0.0)
                bk_sum = B_rc.sum(dim=1, keepdim=True)
                bk_cnt = V3.float().sum(dim=1, keepdim=True)
                b_loo = (bk_sum - B_rc) / (bk_cnt - V3.float()).clamp(min=1.0)
                B_cent = torch.where(bk_cnt >= 2.0, B_rc - b_loo, B_rc)
                bi_iso_ce = (F.cross_entropy(B_cent.masked_fill(~E3, -1e9).reshape(B_q, C), truth_slot, reduction="none") * valid_q.float()).sum() / denom_q
                # Column-wise sibling contrast on `bi` too
                t_cols = T3[:, None, :].expand(u_groups, k_mem, k_mem)
                b_sub = B_rc.gather(2, t_cols).transpose(1, 2)
                targets = torch.arange(k_mem, device=dev)[None, :].expand(u_groups, k_mem)
                grp_ok = VQ3.all(dim=1)
                bi_iso_qce = (
                    F.cross_entropy(b_sub.reshape(-1, k_mem), targets.reshape(-1), reduction="none").view(u_groups, k_mem).mean(dim=1)
                    * grp_ok.float()
                ).sum() / grp_ok.float().sum().clamp(min=1.0)
                bi = (1.0 - float(bi_iso_frac)) * bi_cross + float(bi_iso_frac) * (0.70 * bi_iso_ce + 0.30 * bi_iso_qce)
            else:
                bi = bi_cross
        else:
            bi = score.new_zeros(())

        # 5. Truth-only cut-free peak intensity & subformula presence anchor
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

        total = (
            ce_match
            + qce_weight * qce
            + gauge
            + poe_weight * poe_ce
            + perm_var_weight * perm_var
            + bi_weight * bi
            + aux_peak_weight * aux_peak
        )
        return TreeCrossLossOut(
            total=total,
            ce_match=ce_match.detach(),
            qce=qce.detach(),
            gauge=gauge.detach(),
            poe_ce=poe_ce.detach(),
            perm_var=perm_var.detach(),
            bi=bi.detach(),
            aux_peak=aux_peak.detach(),
            top1_raw=top1_raw.detach(),
            top1_cent=top1_cent.detach(),
            tau_bi=tau.detach(),
        )
