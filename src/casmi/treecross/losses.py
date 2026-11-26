"""Leak-immune donor-centered losses for TreeCrossFormer.

Combines four complementary objectives:
  1. Donor-centered formula-group listwise matching (`ce + qce`) over `(U, K_mem, C)` where all `K_mem` distinct
     same-formula owners share the EXACT same `C` candidates, PLUS explicit `offdiag_gauge` and `truth_gauge`
     penalties that algebraically pin any query-independent candidate bias `b(c) = 0`.
  2. Training-only PoE raw CE (`score + poe_bias(stop_grad(z_mol))`), absorbing any residual corpus-vs-DB prior
     into `poe_head` (which is discarded at eval time!).
  3. Cross-formula symmetric `bi` InfoNCE over `(z_spec, z_mol)` (`csls_alpha=0`, `tau <= 25`), shaping all 6
     GraphTower and 6 SpectrumEncoder layers across diverse chemistry without needing bond-cut matches.
  4. Truth-only cut-free peak intensity & subformula-presence anchor (`aux_peak_pred`), preventing `K_mem=2`
     donor-centering from degenerating into pure 2-way sibling contrast.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import TreeCrossOut


class TreeCrossLossOut(NamedTuple):
    total: torch.Tensor
    ce_match: torch.Tensor
    qce: torch.Tensor
    gauge: torch.Tensor
    poe_ce: torch.Tensor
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
    qce_weight: float = 0.50,
    offdiag_gauge_weight: float = 0.15,
    truth_gauge_weight: float = 0.20,
    poe_weight: float = 0.25,
    bi_weight: float = 0.50,
    aux_peak_weight: float = 0.20,
    max_log_tau: float = math.log(25.0),
) -> TreeCrossLossOut:
    """Compute full TreeCrossFormer loss in fp32 for numerical stability."""
    dev = out.score.device
    with torch.autocast(dev.type, enabled=False):
        score = out.score.float()  # (B_q, C)
        poe = out.poe_bias.float()  # (B_q, C)
        B_q, C = score.shape
        cand_valid = batch["cand_valid"].bool()  # (B_q, C)
        truth_slot = batch["truth_slot"].long()  # (B_q,)
        cand_hash = batch["cand_hash"].long()  # (B_q, C)
        truth_hash = batch["truth_hash"].long()  # (B_q,)

        # Mask duplicate metric_keys (other than the designated truth slot) from denominator
        row_c = torch.arange(C, device=dev)[None, :]
        is_truth = row_c == truth_slot[:, None]
        same_key = (cand_hash == truth_hash[:, None]) & (~is_truth)
        elig = cand_valid & (~same_key)
        valid_q = elig.gather(1, truth_slot[:, None]).squeeze(1) & (elig.sum(dim=1) >= 2)

        # 1. Detached PoE logit adjustment (ZERO uncentered corpus-vs-DB prior gradient into `score`!)
        #    - `poe_head` learns static molecule-only prior via `CE(score.detach() + poe, truth)`.
        #    - `score` gets calibrated cross-formula/full-slate signal via `CE(score + poe.detach(), truth)`,
        #      where `poe.detach()` already absorbs any corpus-vs-DB or real-vs-switch static prior!
        s_mask = score.masked_fill(~elig, -1e9)
        s_poe_fit = (score.detach() + poe).masked_fill(~elig, -1e9)
        s_poe_adj = (score + poe.detach()).masked_fill(~elig, -1e9)
        ce_poe_fit_q = F.cross_entropy(s_poe_fit, truth_slot, reduction="none")
        ce_poe_adj_q = F.cross_entropy(s_poe_adj, truth_slot, reduction="none")
        denom_q = valid_q.float().sum().clamp(min=1.0)
        poe_ce = (ce_poe_fit_q * valid_q.float()).sum() / denom_q
        ce_adj = (ce_poe_adj_q * valid_q.float()).sum() / denom_q
        top1_raw = ((s_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q

        # 2. Donor-centered group matching (U, K_mem, C): subtract shared column mean across K_mem owners!
        if u_groups * k_mem == B_q and k_mem >= 2:
            S3 = score.view(u_groups, k_mem, C)
            V3 = cand_valid.view(u_groups, k_mem, C)
            E3 = elig.view(u_groups, k_mem, C)
            T3 = truth_slot.view(u_groups, k_mem)  # (U, K)
            VQ3 = valid_q.view(u_groups, k_mem)  # (U, K)

            # Row-centered scores over valid candidates per query
            r_cnt = V3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            r_mean = torch.where(V3, S3, 0.0).sum(dim=-1, keepdim=True) / r_cnt
            S_rc = torch.where(V3, S3 - r_mean, 0.0)  # (U, K, C)

            # Leave-one-out donor column mean (zero leakage of query k's own score into its centering baseline!)
            k_sum = S_rc.sum(dim=1, keepdim=True)  # (U, 1, C)
            k_cnt = V3.float().sum(dim=1, keepdim=True)  # (U, 1, C)
            loo_cnt = (k_cnt - V3.float()).clamp(min=1.0)
            col_loo = (k_sum - S_rc) / loo_cnt  # (U, K, C)
            has_peer = k_cnt >= 2.0
            S_cent = torch.where(has_peer, S_rc - col_loo, S_rc)

            sc_mask = S_cent.masked_fill(~E3, -1e9).reshape(B_q, C)
            ce_cent_q = F.cross_entropy(sc_mask, truth_slot, reduction="none")
            ce_cent = (ce_cent_q * valid_q.float()).sum() / denom_q
            top1_cent = ((sc_mask.argmax(dim=1) == truth_slot).float() * valid_q.float()).sum() / denom_q
            # Zero raw uncentered CE on `score`: combine 0.65 donor-centered + 0.35 PoE-adjusted!
            ce_match = 0.65 * ce_cent + 0.35 * ce_adj

            # Column-wise query CE (`qce`): given candidate column c = truth of owner k, pick owner k over the other K-1!
            # Only over the K_mem truth columns of each group: (U, K_q, K_c) -> diagonal must win!
            if qce_weight > 0.0:
                # Gather truth columns for each group: (U, K_q, K_c)
                t_cols = T3[:, None, :].expand(u_groups, k_mem, k_mem)  # (U, K_q, K_c)
                sub_mat = S_rc.gather(2, t_cols)  # (U, K_q, K_c): score of query q on owner c's truth
                # Column softmax across queries q for each candidate c
                col_logits = sub_mat.transpose(1, 2)  # (U, K_c, K_q)
                targets = torch.arange(k_mem, device=dev)[None, :].expand(u_groups, k_mem)
                grp_ok = VQ3.all(dim=1)  # (U,)
                qce_u = F.cross_entropy(col_logits.reshape(-1, k_mem), targets.reshape(-1), reduction="none").view(u_groups, k_mem).mean(dim=1)
                qce = (qce_u * grp_ok.float()).sum() / grp_ok.float().sum().clamp(min=1.0)
            else:
                qce = score.new_zeros(())

            # Explicit off-diagonal & truth gauge penalties (pins b(c) = 0 cleanly on both decoys & truths!)
            is_t3 = is_truth.view(u_groups, k_mem, C)
            # Off-diagonal gauge: non-truth columns should have zero mean across the K_mem queries
            off_ok = V3 & (~is_t3)
            off_cnt = off_ok.float().sum(dim=1)  # (U, C)
            off_mean = torch.where(off_ok, S_rc, 0.0).sum(dim=1) / off_cnt.clamp(min=1.0)
            has_off2 = off_cnt >= 2.0
            l_off_gauge = (off_mean.square() * has_off2.float()).sum() / has_off2.float().sum().clamp(min=1.0)

            # Truth gauge: for each truth column c = T3[u, k], its off-diagonal scores under the OTHER queries k' != k
            # must also have zero excess over the decoy mean (kills corpus-owner vs DB-decoy prior!)
            t_any = is_t3.any(dim=1)  # (U, C): columns that are truth for some member of group u
            t_off = V3 & (~is_t3) & t_any[:, None, :]
            t_off_cnt = t_off.float().sum(dim=1)  # (U, C)
            t_off_mean = torch.where(t_off, S_rc, 0.0).sum(dim=1) / t_off_cnt.clamp(min=1.0)
            has_toff = t_off_cnt >= 1.0
            l_t_gauge = (t_off_mean.square() * has_toff.float()).sum() / has_toff.float().sum().clamp(min=1.0)
            gauge = offdiag_gauge_weight * l_off_gauge + truth_gauge_weight * l_t_gauge
        else:
            ce_match = ce_adj
            top1_cent = top1_raw
            qce = score.new_zeros(())
            gauge = score.new_zeros(())

        # 3. 100% Symmetric owner-to-owner cross-formula `bi` InfoNCE (ZERO mols0-vs-mols1 asymmetry in bi!)
        tau = torch.exp(out.log_tau_bi.float().clamp(0.0, float(max_log_tau)))
        if bi_weight > 0.0:
            zs = out.z_spec.float()  # (B_q, d_e)
            zm = out.z_mol.float()  # (N_mol, d_e)
            pos_mol = batch["cand_mol"].long().gather(1, truth_slot[:, None]).squeeze(1)  # (B_q,)
            zm_own = zm[pos_mol]  # (B_q, d_e): ONLY the B_q corpus owners in this batch!
            logits_bi = tau * (zs @ zm_own.T)  # (B_q, B_q)
            diag_idx = torch.arange(B_q, device=dev)
            same_th = (truth_hash[:, None] == truth_hash[None, :]) & (diag_idx[:, None] != diag_idx[None, :])
            bi_s2m = F.cross_entropy(logits_bi.masked_fill(same_th, -1e9), diag_idx, reduction="none")
            bi_m2s = F.cross_entropy(logits_bi.T.masked_fill(same_th, -1e9), diag_idx, reduction="none")
            bi = (0.5 * (bi_s2m + bi_m2s) * valid_q.float()).sum() / denom_q
        else:
            bi = score.new_zeros(())

        # 4. Truth-only cut-free peak intensity & subformula presence anchor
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
            + bi_weight * bi
            + aux_peak_weight * aux_peak
        )
        return TreeCrossLossOut(
            total=total,
            ce_match=ce_match.detach(),
            qce=qce.detach(),
            gauge=gauge.detach(),
            poe_ce=poe_ce.detach(),
            bi=bi.detach(),
            aux_peak=aux_peak.detach(),
            top1_raw=top1_raw.detach(),
            top1_cent=top1_cent.detach(),
            tau_bi=tau.detach(),
        )
