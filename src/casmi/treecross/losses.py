"""Leak-immune donor-centered + swapped-spectrum zero-prior + queued-bi losses for TreeCrossFormer v3.

Combines five complementary objectives:
  1. Balanced donor-centered + upgraded-PoE listwise matching (`0.50 * ce_cent + 0.50 * ce_adj`) over `(U, K_mem, C)`,
     where `poe_head` reads `[z_mol, a_mean, log1p(n_atoms), log1p(n_frags)]` detached (`poe_weight=0.50`), absorbing
     static molecule priors while letting `ce_adj` deliver full shared-motif spectral evidence against all 14 decoys.
  2. Column-wise sibling contrast (`qce`) + strong off-diagonal & truth gauge penalties (`l_off=0.40, l_t=0.80`) that
     kill match-gated same-formula priors `f_1(c)`.
  3. Wrong-formula swapped-spectrum zero-prior variance penalty (`L_perm_var`, weight `0.60`) on a `25%` checkpointed
     slice with zeroed `ann` and exact GPU `match_fragments`, driving `Var_c(score(q_perm, c)) -> 0` and killing `f_0(c)`.
  4. 100% owner-to-owner symmetric cross-formula `bi` InfoNCE backed by a `Q = 2048` paired `(z_spec_q, z_mol_q, hash_q)`
     FIFO queue (hash-masked, dynamically filled after step 400 -> 32x larger clean negative pool at 16 MB VRAM!).
  5. Truth-only cut-free peak intensity & subformula-presence anchor (`aux_peak_pred`).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import TreeCrossOut


class SymmetricBiQueue:
    """Device-resident paired `(z_spec, z_mol, truth_hash)` FIFO ring buffer for clean owner-only `bi` InfoNCE."""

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
    offdiag_gauge_weight: float = 0.40,
    truth_gauge_weight: float = 0.80,
    poe_weight: float = 0.50,
    perm_var_weight: float = 0.60,
    bi_weight: float = 0.40,
    aux_peak_weight: float = 0.20,
    max_log_tau: float = math.log(25.0),
    bi_queue: SymmetricBiQueue | None = None,
) -> TreeCrossLossOut:
    """Compute full TreeCrossFormer v3 loss in fp32 for numerical stability."""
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

        # 1. Upgraded detached PoE logit adjustment (ZERO uncentered raw CE into `score`!)
        s_mask = score.masked_fill(~elig, -1e9)
        s_poe_fit = (score.detach() + poe).masked_fill(~elig, -1e9)
        s_poe_adj = (score + poe.detach()).masked_fill(~elig, -1e9)
        ce_poe_fit_q = F.cross_entropy(s_poe_fit, truth_slot, reduction="none")
        ce_poe_adj_q = F.cross_entropy(s_poe_adj, truth_slot, reduction="none")
        poe_ce = (ce_poe_fit_q * valid_q.float()).sum() / denom_q
        ce_adj = (ce_poe_adj_q * valid_q.float()).sum() / denom_q
        top1_raw = ((s_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q

        # 2. Donor-centered group matching + column-wise qce + strong off-diag/truth gauge (kills same-pmz f_1(c)!)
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

            is_t3 = is_truth.view(u_groups, k_mem, C)
            off_ok = V3 & (~is_t3)
            off_cnt = off_ok.float().sum(dim=1)
            off_mean = torch.where(off_ok, S_rc, 0.0).sum(dim=1) / off_cnt.clamp(min=1.0)
            has_off2 = off_cnt >= 2.0
            l_off_gauge = (off_mean.square() * has_off2.float()).sum() / has_off2.float().sum().clamp(min=1.0)

            t_any = is_t3.any(dim=1)
            t_off = V3 & (~is_t3) & t_any[:, None, :]
            t_off_cnt = t_off.float().sum(dim=1)
            t_off_mean = torch.where(t_off, S_rc, 0.0).sum(dim=1) / t_off_cnt.clamp(min=1.0)
            has_toff = t_off_cnt >= 1.0
            l_t_gauge = (t_off_mean.square() * has_toff.float()).sum() / has_toff.float().sum().clamp(min=1.0)
            gauge = offdiag_gauge_weight * l_off_gauge + truth_gauge_weight * l_t_gauge
        else:
            ce_match = ce_adj
            top1_cent = top1_raw
            qce = score.new_zeros(())
            gauge = score.new_zeros(())

        # 3. Wrong-formula swapped-spectrum zero-prior variance penalty (`L_perm_var`: drives f_0(c) -> 0!)
        if perm_var_weight > 0.0 and out.score_perm is not None:
            sp = out.score_perm.float()  # (B_perm, C)
            B_p = sp.shape[0]
            vp = cand_valid[:B_p]
            vc = vp.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            sp_mean = torch.where(vp, sp, 0.0).sum(dim=-1, keepdim=True) / vc
            sp_dev = torch.where(vp, sp - sp_mean, 0.0)
            perm_var = sp_dev.square().sum() / vp.float().sum().clamp(min=1.0)
        else:
            perm_var = score.new_zeros(())

        # 4. 100% Symmetric owner-to-owner cross-formula `bi` InfoNCE with optional `Q=2048` paired FIFO queue!
        tau = torch.exp(out.log_tau_bi.float().clamp(0.0, float(max_log_tau)))
        if bi_weight > 0.0:
            zs = out.z_spec.float()  # (B_q, d_e)
            zm = out.z_mol.float()  # (N_mol, d_e)
            pos_mol = batch["cand_mol"].long().gather(1, truth_slot[:, None]).squeeze(1)
            zm_own = zm[pos_mol]  # (B_q, d_e)
            diag_idx = torch.arange(B_q, device=dev)
            same_in = (truth_hash[:, None] == truth_hash[None, :]) & (diag_idx[:, None] != diag_idx[None, :])

            q_view = bi_queue.view() if bi_queue is not None else None
            if q_view is not None:
                q_zs, q_zm, q_h = q_view
                same_q = truth_hash[:, None] == q_h[None, :]  # (B_q, Q_fill)
                # s2m: zs (B_q) vs [zm_own (B_q), q_zm (Q_fill)]
                logits_s2m = tau * torch.cat([zs @ zm_own.T, zs @ q_zm.T], dim=1)
                mask_s2m = torch.cat([same_in, same_q], dim=1)
                bi_s2m = F.cross_entropy(logits_s2m.masked_fill(mask_s2m, -1e9), diag_idx, reduction="none")
                # m2s: zm_own (B_q) vs [zs (B_q), q_zs (Q_fill)]
                logits_m2s = tau * torch.cat([zm_own @ zs.T, zm_own @ q_zs.T], dim=1)
                mask_m2s = torch.cat([same_in, same_q], dim=1)
                bi_m2s = F.cross_entropy(logits_m2s.masked_fill(mask_m2s, -1e9), diag_idx, reduction="none")
            else:
                logits_bi = tau * (zs @ zm_own.T)
                bi_s2m = F.cross_entropy(logits_bi.masked_fill(same_in, -1e9), diag_idx, reduction="none")
                bi_m2s = F.cross_entropy(logits_bi.T.masked_fill(same_in, -1e9), diag_idx, reduction="none")
            bi = (0.5 * (bi_s2m + bi_m2s) * valid_q.float()).sum() / denom_q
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
