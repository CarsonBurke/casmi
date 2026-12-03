"""Copy-closed spectral-library RAG adapter (`TreeCross-v6b`) reusing certified v3 `LibrarySidecar` & `LibraryDonorReadout`.

Key property: separates formula-grouped backbone encoding (`h_base`, 3D `ann`, exact multi-scan fragment match) from
full-bag `LibraryDonorReadout` (all formulas & candidates of a bag together so `ctx_gap`/`ctx_fgap`/`tan_rel` have
zero cross-formula chunk distortion and `norag` + `rag` scores come from ONE backbone pass!).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.isoformer.library import (
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryDonorReadout,
    LibraryEvidence,
    LibraryReadoutOut,
)
from casmi.isoformer.library_data import LibrarySidecar, _lookup
from casmi.isoformer.model import ReLU2, _neg_mask


class FormulaDonorDiffRefiner(nn.Module):
    """Same-formula comparative regioisomer refiner fusing frozen TreeCross physics with SpecEmbed-ANN v2 donors.

    Targets the dominant Top-5 -> Top-1 failure mode (93-97% same-formula regioisomer ties) using strictly
    O(B*K*R) memory (no 4D K*K*R tensor):
      1. Computes 10 leak-free, K-equivariant within-formula differential donor features (`w2_f_diff`, `w4_f_diff`,
         `w4_f_gap`, `top1_f_diff`, `win_frac`, `f_tan_sd`, `s0_fgap`, `s0_fmargin`, `s_ana_fgap`, `s1_best`)
         strictly over `analog_ok` (never `same_key` or `same_metric_key`).
      2. Runs 1 QK-RMSNorm same-formula multi-head self-attention + ReLU2 FFN block over
         `[LN(proj_h(h_base)), proj_pool(lib_out.pooled), proj_fdiff(f_diff)]`.
      3. Emits a zero-init, `s1_best`-gated, EXACTLY within-formula zero-mean scalar refinement `r_regio`
         (`== 0.0` identically when `library=None`, `~has_analog`, `s1_best==0`, or singleton formula), guaranteeing
         zero cross-formula distortion and bit-exact NoRAG / SwapGuard preservation.
    """

    N_FDIFF = 10

    def __init__(self, d_model: int, d_reg: int = 64, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        if d_reg % n_heads != 0:
            raise ValueError(f"d_reg ({d_reg}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.d_reg = int(d_reg)
        self.n_heads = int(n_heads)
        self.hd = self.d_reg // self.n_heads

        self.h_ln = nn.LayerNorm(self.d_model)
        self.h_proj = nn.Linear(self.d_model, self.d_reg)
        self.pool_proj = nn.Linear(self.d_model, self.d_reg, bias=False)
        self.fdiff_proj = nn.Sequential(
            nn.Linear(self.N_FDIFF, self.d_reg),
            nn.GELU(),
            nn.Linear(self.d_reg, self.d_reg),
        )

        self.attn_ln = nn.LayerNorm(self.d_reg)
        self.qkv = nn.Linear(self.d_reg, 3 * self.d_reg)
        self.attn_out = nn.Linear(self.d_reg, self.d_reg)
        self.drop = nn.Dropout(dropout)

        self.ffn_ln = nn.LayerNorm(self.d_reg)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_reg, 2 * self.d_reg),
            ReLU2(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_reg, self.d_reg),
        )
        self.out_ln = nn.LayerNorm(self.d_reg)
        self.out_head = nn.Linear(self.d_reg, 1, bias=False)

        # Zero-init residual branches & final scalar head so step-0 refinement is bit-exact 0.0!
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        nn.init.zeros_(self.out_head.weight)

    @staticmethod
    def _donor_valid_mask(evidence: LibraryEvidence, peak_valid: torch.Tensor) -> torch.Tensor:
        r_peak = evidence.peak.shape[2]
        r_donor = evidence.donor.shape[1]
        measured = evidence.peak_valid & peak_valid[:, :, None]
        peak_donor_valid = measured.any(dim=1)
        if evidence.donor_valid is None:
            return peak_donor_valid
        if r_donor > r_peak:
            tail_valid = evidence.donor_valid[:, r_peak:].bool() & peak_valid.any(dim=1, keepdim=True)
            return torch.cat((peak_donor_valid, tail_valid), dim=1)
        return peak_donor_valid & evidence.donor_valid.bool()

    def forward(
        self,
        h_base: torch.Tensor,  # (B, K, d_model)
        score_0: torch.Tensor,  # (B, K)
        lib_out: LibraryReadoutOut,
        evidence: LibraryEvidence,
        peak_valid: torch.Tensor,  # (B, P)
        cand_valid: torch.Tensor,  # (B, K)
        cand_formula_id: torch.Tensor | None = None,  # (B, K)
    ) -> torch.Tensor:
        B, K = cand_valid.shape
        dev = cand_valid.device
        R = evidence.donor.shape[1]
        if R == 0 or K < 2 or lib_out.has_analog is None or not bool(lib_out.has_analog.any()):
            return torch.zeros((B, K), dtype=torch.float32, device=dev)

        with torch.autocast(dev.type, enabled=False):
            donor_valid = self._donor_valid_mask(evidence, peak_valid)  # (B, R)
            pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]  # (B, K, R)
            analog_ok = pair_valid & (~evidence.same_key) & lib_out.has_analog[:, None, None]
            if evidence.same_metric_key is not None:
                analog_ok = analog_ok & (~evidence.same_metric_key)

            mcos = evidence.donor[:, :, 1].float().clamp(min=0.0).masked_fill(~donor_valid, 0.0)  # (B, R)
            if evidence.flash_entropy is not None:
                fl = evidence.flash_entropy.float().clamp(min=0.0).masked_fill(~donor_valid, 0.0)
                sim_q = torch.maximum(mcos, fl)
            else:
                sim_q = mcos
            s1_best = sim_q.amax(dim=-1)  # (B,) strictly over donor_valid (zero self-key leak!)

            # Same-formula peer matrix `(B, K, K)` & compact formula-group leader index `(B, K)`
            if cand_formula_id is not None:
                vf = cand_valid & (cand_formula_id >= 0)
                sf = (cand_formula_id[:, :, None] == cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]
            else:
                sf = cand_valid[:, :, None] & cand_valid[:, None, :]

            sim_bkr = sim_q[:, None, :].expand(B, K, R)
            ok = analog_ok & (sim_bkr > 0.0)
            has_a_cell = ok.any(dim=-1) & cand_valid  # (B, K)
            sf_a = sf & has_a_cell[:, :, None] & has_a_cell[:, None, :]
            n_sf_a = sf_a.sum(dim=2)  # (B, K)
            active = has_a_cell & (n_sf_a >= 2) & (s1_best[:, None] > 1e-6)
            if not bool(active.any()):
                return torch.zeros((B, K), dtype=torch.float32, device=dev)

            sf_f = sf.float()
            tan = torch.where(ok, evidence.pair[..., 0].float().clamp(0.0, 1.0), 0.0)  # (B, K, R)
            ok_f = ok.float()

            # O(B*K*R) within-formula mean & max Tanimoto per donor r (zero 4D K*K*R allocation!)
            f_ok_cnt = torch.bmm(sf_f, ok_f).clamp(min=1.0)
            f_tan_mean = torch.bmm(sf_f, tan) / f_ok_cnt

            slots = torch.arange(K, device=dev)
            grp = torch.where(sf, slots, K).amin(dim=-1).clamp_max(K - 1)  # (B, K)
            grp_r = grp[..., None].expand(B, K, R)
            neg_big = torch.full((B, K, R), -1e9, device=dev, dtype=torch.float32)
            f_tan_max = neg_big.scatter_reduce(
                1, grp_r, torch.where(ok, tan, neg_big), reduce="amax"
            ).gather(1, grp_r)
            f_tan_max = torch.where(f_tan_max > -1e8, f_tan_max, 0.0)

            tan_f_diff = torch.where(ok, tan - f_tan_mean, 0.0)
            tan_f_gap = torch.where(ok, tan - f_tan_max, 0.0)
            is_win = (ok & (tan >= f_tan_max - 0.01)).float()

            s_ok = torch.where(ok, sim_bkr, 0.0)
            w2 = s_ok.square()
            w4 = w2.square()
            w2_den = w2.sum(dim=-1).clamp(min=1e-8)
            w4_den = w4.sum(dim=-1).clamp(min=1e-8)

            w2_f_diff = (w2 * tan_f_diff).sum(dim=-1) / w2_den
            w4_f_diff = (w4 * tan_f_diff).sum(dim=-1) / w4_den
            w4_f_gap = (w4 * tan_f_gap).sum(dim=-1) / w4_den
            win_frac = (w2 * is_win).sum(dim=-1) / w2_den

            top1_idx = torch.where(ok, sim_bkr, torch.full_like(sim_bkr, -1.0)).argmax(dim=-1, keepdim=True)
            top1_f_diff = torch.where(has_a_cell, tan_f_diff.gather(-1, top1_idx).squeeze(-1), 0.0)

            # Within-formula spread of w4_tan (indicates whether donors actually separate this formula's isomers)
            w4_tan = (w4 * tan).sum(dim=-1) / w4_den
            w4_f_mean = torch.bmm(sf_a.float(), (w4_tan * active.float())[..., None]).squeeze(-1) / n_sf_a.clamp(min=1).float()
            w4_f_var = (
                torch.bmm(sf_a.float(), ((w4_tan - w4_f_mean).square() * active.float())[..., None]).squeeze(-1)
                / n_sf_a.clamp(min=1).float()
            )
            f_tan_sd = torch.sqrt(w4_f_var.clamp(min=0.0) + 1e-8) * active.float()

            # Within-formula TreeCross base score gap & top1-top2 margin (tells refiner where regioisomers are tied!)
            s0 = score_0.detach().float()
            neg_1d = torch.full((B, K), -1e9, device=dev, dtype=torch.float32)
            s0_fmax = neg_1d.scatter_reduce(1, grp, torch.where(cand_valid, s0, neg_1d), reduce="amax").gather(1, grp)
            at_max = cand_valid & (s0 >= s0_fmax - 1e-6)
            n_at_max = torch.zeros((B, K), dtype=torch.int32, device=dev).scatter_add(1, grp, at_max.int()).gather(1, grp)
            s0_fsec = neg_1d.scatter_reduce(
                1, grp, torch.where(cand_valid & (~at_max), s0, neg_1d), reduce="amax"
            ).gather(1, grp)
            s0_fsec = torch.where((n_at_max == 1) & (s0_fsec > -1e8), s0_fsec, s0_fmax)
            s0_fgap = torch.where(cand_valid, (s0 - s0_fmax).clamp(-20.0, 0.0) / 5.0, 0.0)
            s0_fmargin = torch.where(cand_valid, (s0_fmax - s0_fsec).clamp(0.0, 20.0) / 5.0, 0.0)

            # Within-formula raw analog gap from LibraryDonorReadout
            if lib_out.s_analog is not None:
                sa = lib_out.s_analog.float()
                sa_fmax = neg_1d.scatter_reduce(1, grp, torch.where(has_a_cell, sa, neg_1d), reduce="amax").gather(1, grp)
                s_ana_fgap = torch.where(has_a_cell & (sa_fmax > -1e8), (sa - sa_fmax).clamp(-20.0, 0.0) / 5.0, 0.0)
            else:
                s_ana_fgap = torch.zeros((B, K), dtype=torch.float32, device=dev)

            f_diff_feat = torch.stack(
                [
                    w2_f_diff,
                    w4_f_diff,
                    w4_f_gap,
                    top1_f_diff,
                    win_frac,
                    f_tan_sd,
                    s0_fgap,
                    s0_fmargin,
                    s_ana_fgap,
                    s1_best[:, None].expand(B, K),
                ],
                dim=-1,
            ) * active[..., None].float()

            u = (
                self.h_proj(self.h_ln(h_base.detach().float()))
                + self.pool_proj(lib_out.pooled.float())
                + self.fdiff_proj(f_diff_feat)
            ) * active[..., None].float()

            # 1 same-formula QK-RMSNorm multi-head comparative self-attention + ReLU2 FFN block
            h_in = self.attn_ln(u)
            q, k, v = self.qkv(h_in).view(B, K, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
            q = F.rms_norm(q, (self.hd,))
            k = F.rms_norm(k, (self.hd,))
            eye = torch.eye(K, device=dev, dtype=torch.bool)[None, :, :]
            attn_mask = (sf_a | eye)[:, None, :, :]
            attn_bias = torch.zeros((B, 1, K, K), device=dev, dtype=torch.float32).masked_fill(
                ~attn_mask, _neg_mask(torch.float32)
            )
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            u = u + self.drop(self.attn_out(a.transpose(1, 2).reshape(B, K, self.d_reg))) * active[..., None].float()
            u = u + self.ffn(self.ffn_ln(u)) * active[..., None].float()

            raw = self.out_head(self.out_ln(u)).squeeze(-1) * active.float()
            # Exact within-formula zero-mean centering -> mathematically ZERO cross-formula offset!
            sf_act_f = (sf & active[:, :, None] & active[:, None, :]).float()
            act_cnt = sf_act_f.sum(dim=-1).clamp(min=1.0)
            f_mean = torch.bmm(sf_act_f, raw[..., None]).squeeze(-1) / act_cnt
            centered = torch.where(active, raw - f_mean, 0.0)
            return centered * (s1_best[:, None] * active.float())


def assemble_sidecar_for_treecross(
    sidecar: LibrarySidecar,
    bag_ids: np.ndarray,
    cand_rows: np.ndarray,
    peak_sid: np.ndarray,
    peak_local_pos: np.ndarray,
    peak_valid: np.ndarray,
) -> LibraryEvidence:
    """Assemble certified `LibraryEvidence` directly from a v3 `LibrarySidecar` in TreeCross full-bag layout."""
    bag_ids = np.asarray(bag_ids, dtype=np.int64)
    cand_rows = np.asarray(cand_rows, dtype=np.int64)
    peak_sid = np.asarray(peak_sid, dtype=np.int64)
    peak_local_pos = np.asarray(peak_local_pos, dtype=np.int64)
    peak_valid = np.asarray(peak_valid, dtype=bool)

    B, C = cand_rows.shape
    P = peak_valid.shape[1]
    R = int(sidecar.donor.shape[1])
    R_peak = int(sidecar.peak.shape[1])

    peak_arr = np.zeros((B, P, R_peak, PEAK_FEATURES), dtype=sidecar.peak.dtype)
    pv_arr = np.zeros((B, P, R_peak), dtype=bool)
    direct_arr = np.zeros((B, P, R_peak), dtype=bool)
    donor_arr = np.zeros((B, R, DONOR_FEATURES), dtype=sidecar.donor.dtype)
    pair_arr = np.zeros((B, C, R, PAIR_FEATURES), dtype=sidecar.pair.dtype)
    same_key_arr = np.zeros((B, C, R), dtype=bool)
    donor_valid_arr = np.zeros((B, R), dtype=bool) if sidecar.donor_present is not None else None
    flash_arr = np.zeros((B, R), dtype=sidecar.flash_entropy.dtype) if sidecar.flash_entropy is not None else None
    same_mk_arr = np.zeros((B, C, R), dtype=bool) if sidecar.same_metric_key is not None else None

    active = bag_ids >= 0
    if active.any():
        b_idx, _ = _lookup(sidecar.bag_ids.reshape(-1, 1), bag_ids[active, None], required="bag")
        donor_arr[active] = sidecar.donor[b_idx]
        if donor_valid_arr is not None and sidecar.donor_present is not None:
            donor_valid_arr[active] = sidecar.donor_present[b_idx]
        if flash_arr is not None and sidecar.flash_entropy is not None:
            flash_arr[active] = sidecar.flash_entropy[b_idx]

    cb, ck = np.nonzero(cand_rows >= 0)
    if len(cb) > 0:
        c_idx, _ = _lookup(sidecar.candidate_keys, np.column_stack((bag_ids[cb], cand_rows[cb, ck])), required="candidate")
        pair_arr[cb, ck] = sidecar.pair[c_idx]
        same_key_arr[cb, ck] = sidecar.same_key[c_idx]
        if same_mk_arr is not None and sidecar.same_metric_key is not None:
            same_mk_arr[cb, ck] = sidecar.same_metric_key[c_idx]

    pb, pp = np.nonzero(peak_valid & (peak_sid >= 0) & (peak_local_pos >= 0))
    if len(pb) > 0:
        scan_q = np.column_stack((bag_ids[pb], peak_sid[pb, pp]))
        # Authorize every referenced physical acquisition against the signed sidecar manifest!
        _lookup(sidecar.scan_keys, scan_q, required="query scan")
        p_idx, hit = _lookup(sidecar.peak_keys, np.column_stack((scan_q, peak_local_pos[pb, pp])))
        if hit.any():
            ob, op, idx = pb[hit], pp[hit], p_idx[hit]
            peak_arr[ob, op] = sidecar.peak[idx]
            pv_arr[ob, op] = sidecar.peak_valid[idx]
            direct_arr[ob, op] = sidecar.direct[idx]

    return LibraryEvidence(
        peak=torch.from_numpy(peak_arr),
        peak_valid=torch.from_numpy(pv_arr),
        direct=torch.from_numpy(direct_arr),
        donor=torch.from_numpy(donor_arr),
        pair=torch.from_numpy(pair_arr),
        same_key=torch.from_numpy(same_key_arr),
        donor_valid=torch.from_numpy(donor_valid_arr) if donor_valid_arr is not None else None,
        flash_entropy=torch.from_numpy(flash_arr) if flash_arr is not None else None,
        same_metric_key=torch.from_numpy(same_mk_arr) if same_mk_arr is not None else None,
    )


def apply_rag_head(
    model,
    h_base: torch.Tensor,
    library: LibraryEvidence,
    peak_valid: torch.Tensor,
    cand_valid: torch.Tensor,
    w_peak: torch.Tensor,
    cand_formula_id: torch.Tensor | None = None,
    *,
    score_0: torch.Tensor | None = None,
    score_0_c1: torch.Tensor | None = None,
    explained_bag: torch.Tensor | None = None,
    bag_spec_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, LibraryReadoutOut]:
    """Run full-bag `LibraryDonorReadout` + optional `FormulaDonorDiffRefiner` + frozen `final_ln`/`score_head`."""
    assert model.lib_readout is not None
    with torch.autocast(h_base.device.type, enabled=False):
        h_f = h_base.float()
        need_s0 = bool(
            getattr(model.lib_readout, "use_c1_readout", False)
            or getattr(model, "regio_refiner", None) is not None
        )
        if score_0 is None and need_s0:
            with torch.no_grad():
                h0 = model.apply_post_cand(h_f, cand_valid, cand_formula_id)
                score_0 = model.score_head(model.final_ln(h0)).squeeze(-1)

        tc_ctx = None
        if getattr(model.lib_readout, "use_c1_readout", False) and score_0 is not None:
            s0_for_c1 = score_0 if score_0_c1 is None else score_0_c1.float()
            expl = (
                explained_bag.float()
                if explained_bag is not None
                else torch.zeros_like(s0_for_c1)
            )
            gate = (
                bag_spec_gate.float()
                if bag_spec_gate is not None
                else (peak_valid.float().sum(dim=-1) / 20.0).clamp(0.0, 1.0)
            )
            tc_ctx = (s0_for_c1, expl, gate)

        lib_out = model.lib_readout.forward_detailed(
            library,
            peak_valid,
            cand_valid,
            cand_valid,
            w_peak,
            cand_formula_id=cand_formula_id,
            specuni_ctx=tc_ctx,
        )
        h = h_f + lib_out.pooled.float()
        h = model.apply_post_cand(h, cand_valid, cand_formula_id)
        sc = model.score_head(model.final_ln(h)).squeeze(-1)
        if lib_out.r_lib is not None:
            sc = sc + lib_out.r_lib.float()
        refiner = getattr(model, "regio_refiner", None)
        if refiner is not None and score_0 is not None:
            r_regio = refiner(h_f, score_0, lib_out, library, peak_valid, cand_valid, cand_formula_id)
            sc = sc + r_regio
        return sc, lib_out


def compute_analog_zero_mean_loss(
    lib_out: LibraryReadoutOut | None,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Zero-mean L2 regularizer on per-bag mean `r_lib_analog` preventing shift-invariant query-constant OOD drift."""
    zero = cand_valid.new_zeros((), dtype=torch.float32)
    if (
        lib_out is None
        or lib_out.r_lib_analog is None
        or lib_out.has_analog is None
        or not bool(lib_out.has_analog.any())
    ):
        return zero
    with torch.autocast(cand_valid.device.type, enabled=False):
        r_a = lib_out.r_lib_analog.float()
        valid_f = cand_valid.float()
        mean_a = (r_a * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
        return (mean_a[lib_out.has_analog] ** 2).mean()


def multi_truth_list_ce(
    logits: torch.Tensor,
    is_true: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Listwise cross-entropy supporting >=1 true candidates per bag (uniform target over true rows)."""
    with torch.autocast(logits.device.type, enabled=False):
        log_p = F.log_softmax(logits.float().masked_fill(~cand_valid, -1e9), dim=-1)
        t_f = (is_true & cand_valid).float()
        t_cnt = t_f.sum(dim=-1, keepdim=True)
        has_t = (t_cnt.squeeze(-1) > 0.5) & (cand_valid.sum(dim=-1) >= 2)
        if not has_t.any():
            return logits.new_zeros((), dtype=torch.float32)
        y = t_f / t_cnt.clamp(min=1.0)
        ce_q = -(y * torch.where(is_true & cand_valid, log_p, 0.0)).sum(dim=-1)
        return (ce_q * has_t.float()).sum() / has_t.float().sum().clamp(min=1.0)


def compute_rag_aux_loss(
    lib_out: LibraryReadoutOut | None,
    readout: LibraryDonorReadout | None,
    elig: torch.Tensor,
    truth_slot: torch.Tensor,
    valid_q: torch.Tensor,
    *,
    is_true: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute decoupled analog + exact auxiliary ranking CE (`lib_aux_ce`) matching `isoformer`."""
    zero = elig.new_zeros((), dtype=torch.float32)
    if lib_out is None or readout is None or lib_out.s_analog is None or lib_out.s_exact is None:
        return zero
    loss = zero
    if lib_out.has_analog is not None and readout.log_tau_analog is not None:
        ok_a = valid_q & lib_out.has_analog
        if ok_a.any():
            tau_a = torch.exp(readout.log_tau_analog.float().clamp(-2.0, 3.0))
            logits_a = tau_a * lib_out.s_analog.float()
            if is_true is not None:
                loss = loss + multi_truth_list_ce(logits_a[ok_a], is_true[ok_a], elig[ok_a])
            else:
                ce_a = F.cross_entropy(logits_a.masked_fill(~elig, -1e9), truth_slot, reduction="none")
                loss = loss + (ce_a * ok_a.float()).sum() / ok_a.float().sum().clamp(min=1.0)
    if lib_out.has_exact is not None and readout.log_tau_exact is not None:
        ok_e = valid_q & lib_out.has_exact
        if ok_e.any():
            tau_e = torch.exp(readout.log_tau_exact.float().clamp(-2.0, 3.0))
            logits_e = tau_e * lib_out.s_exact.float()
            if is_true is not None:
                loss = loss + multi_truth_list_ce(logits_e[ok_e], is_true[ok_e], elig[ok_e])
            else:
                ce_e = F.cross_entropy(logits_e.masked_fill(~elig, -1e9), truth_slot, reduction="none")
                loss = loss + (ce_e * ok_e.float()).sum() / ok_e.float().sum().clamp(min=1.0)
    return loss
