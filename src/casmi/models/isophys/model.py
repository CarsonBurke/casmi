from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.e2s.gpumatch import expand
from casmi.models.isophys.bilateral import (
    CANONICAL_NL_MASSES,
    BilateralBagHead,
    extract_peak_edge_features,
    pack_bilateral_bag_tokens,
)
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.isophys.physics import ForwardPhysicsTrunk


def aggregate_bag_scores(
    spec_ll: torch.Tensor,
    spec_valid: torch.Tensor,
    spec_pair: torch.Tensor,
    spec_weight: torch.Tensor,
    n_pairs: int,
) -> torch.Tensor:
    dev = spec_ll.device
    sp = spec_pair.long().clamp(0, max(n_pairs - 1, 0))
    w = torch.where(spec_valid.bool(), spec_weight.float(), torch.zeros_like(spec_weight, dtype=torch.float32))
    num = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, sp, spec_ll.float() * w)
    den = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, sp, w).clamp(min=1e-6)
    return num / den


class _SlatePeakBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.d = int(d)
        self.heads = int(heads)
        self.hd = self.d // self.heads
        self.ln1 = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
        self.out_proj = nn.Linear(self.d, self.d, bias=False)
        self.pair_proj = nn.Linear(4, self.heads, bias=False)
        self.ln2 = nn.LayerNorm(self.d)
        self.ffn = nn.Sequential(nn.Linear(self.d, 2 * self.d), nn.GELU(), nn.Linear(2 * self.d, self.d))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        nn.init.zeros_(self.pair_proj.weight)

    def forward(self, x: torch.Tensor, pair_f: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, K, P, D = x.shape
        H, hd = self.heads, self.hd
        xf = x.reshape(B * K, P, D)
        vf = valid.reshape(B * K, P)
        h = self.ln1(xf)
        q, k, v = self.qkv(h).view(B * K, P, 3, H, hd).unbind(dim=2)
        q = F.rms_norm(q, (hd,)).transpose(1, 2)
        k = F.rms_norm(k, (hd,)).transpose(1, 2)
        v = v.transpose(1, 2)
        pb = self.pair_proj(pair_f).permute(0, 3, 1, 2)[:, None, :, :, :].expand(B, K, H, P, P).reshape(B * K, H, P, P)
        p0 = torch.arange(P, device=x.device)[None, :] == 0
        has_any = vf.any(dim=-1, keepdim=True)
        key_ok = vf | (p0 & (~has_any))
        mask = torch.where(key_ok[:, None, None, :], torch.zeros((1,), device=x.device, dtype=xf.dtype), torch.full((1,), -1e4, device=x.device, dtype=xf.dtype))
        attn_bias = (pb.to(xf.dtype) + mask).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(B * K, P, D)
        xf = xf + self.out_proj(out) * vf[..., None].to(xf.dtype)
        xf = xf + self.ffn(self.ln2(xf)) * vf[..., None].to(xf.dtype)
        return xf.view(B, K, P, D)


class SlateDiffHead(nn.Module):
    def __init__(
        self,
        d: int = 64,
        tau: float = 2.0,
        bound: float = 0.0,
        nonneg_gate: bool = False,
        v2: bool = False,
        v3: bool = False,
        v4: bool = False,
        v5: bool = False,
        attn_layers: int = 1,
        p_max: int = 64,
    ):
        super().__init__()
        self.d = int(d)
        self.tau = float(tau)
        self.bound = float(bound)
        self.nonneg_gate = bool(nonneg_gate)
        self.v5 = bool(v5)
        self.v4 = bool(v4 or v5)
        self.v3 = bool(v3 or v4 or v5)
        self.v2 = bool(v2 or v3 or v4 or v5)
        self.p_max = int(p_max)
        in_dim = 22 if self.v4 else (16 if self.v3 else (14 if self.v2 else 12))
        sum_dim = 18 if self.v5 else (12 if self.v4 else (10 if self.v3 else (9 if self.v2 else 4)))
        self.peak_mlp = nn.Sequential(
            nn.Linear(in_dim, self.d),
            nn.GELU(),
            nn.LayerNorm(self.d),
            nn.Linear(self.d, self.d),
            nn.GELU(),
        )
        if self.v4 and attn_layers > 0:
            heads = 4 if (self.d % 4 == 0) else 2
            self.peak_blocks: nn.ModuleList | None = nn.ModuleList(_SlatePeakBlock(self.d, heads=heads) for _ in range(int(attn_layers)))
            self.register_buffer("nl_masses", torch.tensor(CANONICAL_NL_MASSES, dtype=torch.float32), persistent=False)
        else:
            self.peak_blocks = None
        self.peak_gate = nn.Linear(self.d, 2)
        self.out_head = nn.Sequential(
            nn.Linear(2 * self.d + sum_dim, self.d),
            nn.GELU(),
            nn.LayerNorm(self.d),
            nn.Linear(self.d, 1),
        )
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)
        self.slate_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.slate_scale.scalar = True

    def forward(
        self,
        u_cp: torch.Tensor,
        has_cp: torch.Tensor,
        an_cp: torch.Tensor,
        peak_w: torch.Tensor,
        peak_valid: torch.Tensor,
        is_prec: torch.Tensor,
        ll_gen: torch.Tensor,
        cand_valid: torch.Tensor,
        cal_cp: torch.Tensor | None = None,
        bag_regime: torch.Tensor | None = None,
        ek_cp: torch.Tensor | None = None,
        cut_cp: torch.Tensor | None = None,
        ppm_cp: torch.Tensor | None = None,
        mz_cp: torch.Tensor | None = None,
        scan_cp: torch.Tensor | None = None,
        ll_miss_c: torch.Tensor | None = None,
        miss_summary: torch.Tensor | None = None,
        scan_ll_cp: torch.Tensor | None = None,
        scan_w_cp: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dev = u_cp.device
        B, K, P = u_cp.shape
        if K <= 1:
            z = torch.zeros((B, K), device=dev, dtype=torch.float32)
            return (z, z) if return_raw else z

        if self.v2:
            with torch.no_grad():
                u = u_cp.detach().float().clamp(-15.0, 30.0)
                e_cp = F.logsigmoid(u).clamp(-15.0, 0.0)
                cal = cal_cp.detach().float().clamp(-10.0, 0.0) if cal_cp is not None else torch.full_like(u, -5.0)
                an = an_cp.detach().float().clamp(-5.0, 5.0)
                is_frag = (1.0 - is_prec.detach().float()).clamp(0.0, 1.0)
                frag_valid = peak_valid & (is_frag > 0.5)
                hf = (has_cp & frag_valid).float()
                pw_raw = torch.where(frag_valid, peak_w.detach().float().clamp(min=0.0), torch.zeros_like(peak_w, dtype=torch.float32))
                pw_sum = pw_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                pw = pw_raw / pw_sum
                cv = cand_valid.bool()
                ll = ll_gen.detach().float()

                w_frag_hit = (pw * hf).sum(dim=-1)
                has_frag = pw_raw.sum(dim=-1) > 1e-6
                gate = torch.sigmoid((w_frag_hit - 0.15) / 0.05) * ((w_frag_hit > 1e-4) & has_frag).float()

                ek = ek_cp.detach().float().clamp(-3.0, 3.0) if (self.v4 and ek_cp is not None) else None
                cut = cut_cp.detach().float().clamp(0.0, 1.0) if (self.v4 and cut_cp is not None) else None
                ppm = (-ppm_cp.detach().float().clamp(0.0, 20.0) / 5.0) if (self.v4 and ppm_cp is not None) else None
                mz_s = mz_cp.detach().float() if (self.v4 and mz_cp is not None) else None
                sc_s = scan_cp.detach().long() if (self.v4 and scan_cp is not None) else None

                if self.v4 and self.peak_blocks is not None and self.p_max < P:
                    pw_bag = torch.where(cv[..., None], pw, torch.zeros_like(pw)).amax(dim=1)
                    fv_bag = (frag_valid & cv[..., None]).any(dim=1)
                    top_idx = torch.topk(pw_bag.masked_fill(~fv_bag, -1.0), k=self.p_max, dim=-1, sorted=True).indices
                    g_idx = top_idx[:, None, :].expand(B, K, self.p_max)
                    u = torch.gather(u, 2, g_idx)
                    e_cp = torch.gather(e_cp, 2, g_idx)
                    cal = torch.gather(cal, 2, g_idx)
                    an = torch.gather(an, 2, g_idx)
                    frag_valid = torch.gather(frag_valid, 2, g_idx)
                    hf = torch.gather(hf, 2, g_idx)
                    pw_sub = torch.gather(pw, 2, g_idx)
                    pw = pw_sub / pw_sub.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    if ek is not None:
                        ek = torch.gather(ek, 2, g_idx[..., None].expand(B, K, self.p_max, 4))
                    if cut is not None:
                        cut = torch.gather(cut, 2, g_idx)
                    if ppm is not None:
                        ppm = torch.gather(ppm, 2, g_idx)
                    if mz_s is not None:
                        mz_s = torch.gather(mz_s, 2, g_idx)
                    if sc_s is not None:
                        sc_s = torch.gather(sc_s, 2, g_idx)
                    P = self.p_max

                if self.v4:
                    if ek is None:
                        ek = torch.zeros((B, K, P, 4), device=dev, dtype=torch.float32)
                    if cut is None:
                        cut = torch.ones((B, K, P), device=dev, dtype=torch.float32)
                    if ppm is None:
                        ppm = torch.full((B, K, P), -2.0, device=dev, dtype=torch.float32)

                if K <= 256:
                    e_diff = (e_cp[:, :, None, :] - e_cp[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                    cal_diff = (cal[:, :, None, :] - cal[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                    an_diff = (an[:, :, None, :] - an[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                    is_clone = (e_diff < 1e-3) & (cal_diff < 1e-3) & (an_diff < 1e-3)
                    if self.v3:
                        u_diff = (u[:, :, None, :] - u[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                        is_clone = is_clone & (u_diff < 1e-3)
                    if self.v4:
                        assert ek is not None and cut is not None and ppm is not None
                        cut_diff = (cut[:, :, None, :] - cut[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                        ppm_diff = (ppm[:, :, None, :] - ppm[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                        ek_diff = torch.zeros((B, K, K), device=dev, dtype=torch.float32)
                        for f_i in range(4):
                            ek_i = (ek[:, :, None, :, f_i] - ek[:, None, :, :, f_i]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                            ek_diff = torch.maximum(ek_diff, ek_i)
                        is_clone = is_clone & (cut_diff < 1e-3) & (ppm_diff < 1e-3) & (ek_diff < 1e-3)
                    if self.v5:
                        if ll_miss_c is not None:
                            llm_c = ll_miss_c.detach().float().clamp(-20.0, 0.0)
                            is_clone = is_clone & ((llm_c[:, :, None] - llm_c[:, None, :]).abs() < 1e-3)
                        if miss_summary is not None:
                            ms_c = miss_summary.detach().float()
                            is_clone = is_clone & ((ms_c[:, :, None, :] - ms_c[:, None, :, :]).abs().amax(dim=-1) < 1e-3)
                        if scan_ll_cp is not None and scan_w_cp is not None:
                            sll_c = scan_ll_cp.detach().float().clamp(-30.0, 10.0)
                            sw_m = (scan_w_cp.detach().float() > 1e-5)[:, :, None, :]
                            is_clone = is_clone & ((sll_c[:, :, None, :] - sll_c[:, None, :, :]).abs().masked_fill(~sw_m, 0.0).amax(dim=-1) < 1e-3)
                    clone_cnt = (is_clone & cv[:, None, :]).float().sum(dim=-1).clamp(min=1.0)
                else:
                    clone_cnt = torch.ones((B, K), device=dev, dtype=torch.float32)
                    chunk_k = 128
                    for c0 in range(0, K, chunk_k):
                        c1 = min(c0 + chunk_k, K)
                        pv_c = frag_valid[:, c0:c1, None, :]
                        e_dc = (e_cp[:, c0:c1, None, :] - e_cp[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                        cal_dc = (cal[:, c0:c1, None, :] - cal[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                        an_dc = (an[:, c0:c1, None, :] - an[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                        cl_c = (e_dc < 1e-3) & (cal_dc < 1e-3) & (an_dc < 1e-3)
                        if self.v3:
                            u_dc = (u[:, c0:c1, None, :] - u[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                            cl_c = cl_c & (u_dc < 1e-3)
                        if self.v4:
                            assert ek is not None and cut is not None and ppm is not None
                            cut_dc = (cut[:, c0:c1, None, :] - cut[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                            ppm_dc = (ppm[:, c0:c1, None, :] - ppm[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                            ek_dc = torch.zeros((B, c1 - c0, K), device=dev, dtype=torch.float32)
                            for f_i in range(4):
                                ek_ic = (ek[:, c0:c1, None, :, f_i] - ek[:, None, :, :, f_i]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                                ek_dc = torch.maximum(ek_dc, ek_ic)
                            cl_c = cl_c & (cut_dc < 1e-3) & (ppm_dc < 1e-3) & (ek_dc < 1e-3)
                        if self.v5:
                            if ll_miss_c is not None:
                                llm_c = ll_miss_c.detach().float().clamp(-20.0, 0.0)
                                cl_c = cl_c & ((llm_c[:, c0:c1, None] - llm_c[:, None, :]).abs() < 1e-3)
                            if miss_summary is not None:
                                ms_c = miss_summary.detach().float()
                                cl_c = cl_c & ((ms_c[:, c0:c1, None, :] - ms_c[:, None, :, :]).abs().amax(dim=-1) < 1e-3)
                            if scan_ll_cp is not None and scan_w_cp is not None:
                                sll_c = scan_ll_cp.detach().float().clamp(-30.0, 10.0)
                                sw_mc = (scan_w_cp.detach().float() > 1e-5)[:, c0:c1, None, :]
                                cl_c = cl_c & ((sll_c[:, c0:c1, None, :] - sll_c[:, None, :, :]).abs().masked_fill(~sw_mc, 0.0).amax(dim=-1) < 1e-3)
                        clone_cnt[:, c0:c1] = (cl_c & cv[:, None, :]).float().sum(dim=-1).clamp(min=1.0)
                log_mult = torch.log(clone_cnt)
                n_uniq = (cv.float() / clone_cnt).sum(dim=-1, keepdim=True)
                has_rival = (n_uniq >= 1.5) & cv

                tau_b = max(self.tau, 2.5) if self.v5 else max(self.tau, 0.1)
                tau_t = 1.5 if self.v5 else 0.5
                wb = F.softmax((ll / tau_b - log_mult).masked_fill(~cv, -1e9), dim=-1) * cv.float()
                wb = wb / wb.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                wt = F.softmax((ll / tau_t - log_mult).masked_fill(~cv, -1e9), dim=-1) * cv.float()
                wt = wt / wt.sum(dim=-1, keepdim=True).clamp(min=1e-6)

                e_ref_b = torch.einsum("bk,bkp->bp", wb, e_cp)[:, None, :]
                e_ref_t = torch.einsum("bk,bkp->bp", wt, e_cp)[:, None, :]
                cal_ref_b = torch.einsum("bk,bkp->bp", wb, cal)[:, None, :]
                cal_ref_t = torch.einsum("bk,bkp->bp", wt, cal)[:, None, :]
                hf_ref_b = torch.einsum("bk,bkp->bp", wb, hf)[:, None, :]
                an_ref_b = torch.einsum("bk,bkp->bp", wb, an)[:, None, :]
                an_ref_t = torch.einsum("bk,bkp->bp", wt, an)[:, None, :]

                me_top = torch.tanh((e_cp - e_ref_t) / 2.0)
                me_broad = torch.tanh((e_cp - e_ref_b) / 2.0)
                mc_top = torch.tanh((cal - cal_ref_t) / 1.5)
                mc_broad = torch.tanh((cal - cal_ref_b) / 1.5)
                uniq_hit = hf * (1.0 - hf_ref_b)
                uniq_miss = (1.0 - hf) * hf_ref_b
                an_m_top = torch.tanh(an - an_ref_t)
                an_m_broad = torch.tanh(an - an_ref_b)

                feat_list = [
                    me_top,
                    me_broad,
                    mc_top,
                    mc_broad,
                    uniq_hit,
                    uniq_miss,
                    hf_ref_b.expand_as(hf),
                    an_m_top,
                    an_m_broad,
                    pw,
                    torch.log(pw.clamp(min=1e-6)) / 5.0,
                    hf,
                    e_cp / 10.0,
                    cal / 5.0,
                ]
                sum_list = [
                    (me_broad * pw).sum(dim=-1),
                    (mc_broad * pw).sum(dim=-1),
                    (uniq_hit * pw).sum(dim=-1),
                    (uniq_miss * pw).sum(dim=-1),
                    (an_m_broad * pw).sum(dim=-1),
                ]
                if self.v3:
                    u_ref_b = torch.einsum("bk,bkp->bp", wb, u)[:, None, :]
                    u_ref_t = torch.einsum("bk,bkp->bp", wt, u)[:, None, :]
                    mu_top = torch.tanh((u - u_ref_t) / 3.0)
                    mu_broad = torch.tanh((u - u_ref_b) / 3.0)
                    feat_list.extend((mu_top, mu_broad))
                    sum_list.append((mu_broad * pw).sum(dim=-1))
                if self.v4:
                    assert ek is not None and cut is not None and ppm is not None
                    ek_ref_b = torch.einsum("bk,bkpf->bpf", wb, ek)[:, None, :, :]
                    ek_m = torch.tanh(ek - ek_ref_b)
                    cut_ref_b = torch.einsum("bk,bkp->bp", wb, cut)[:, None, :]
                    cut_m = torch.tanh((cut_ref_b - cut) * 3.0) * hf
                    ppm_ref_b = torch.einsum("bk,bkp->bp", wb, ppm)[:, None, :]
                    ppm_m = torch.tanh(ppm - ppm_ref_b) * hf
                    for f_i in range(4):
                        feat_list.append(ek_m[..., f_i])
                    feat_list.extend((cut_m, ppm_m))
                    sum_list.extend(((cut_m * pw).sum(dim=-1), (ppm_m * pw).sum(dim=-1)))
                if self.v5:
                    llm = ll_miss_c.detach().float().clamp(-20.0, 0.0) if ll_miss_c is not None else torch.zeros((B, K), device=dev, dtype=torch.float32)
                    llm_ref = (wb * llm).sum(dim=-1, keepdim=True)
                    miss_ll_m = torch.tanh((llm - llm_ref) / 1.0)
                    if miss_summary is not None:
                        ms = miss_summary.detach().float()
                        m_exc = ms[..., 0].clamp(-15.0, 15.0)
                        m_cnt = ms[..., 1].clamp(0.0, 10.0)
                    else:
                        m_exc = torch.zeros((B, K), device=dev, dtype=torch.float32)
                        m_cnt = torch.zeros((B, K), device=dev, dtype=torch.float32)
                    m_exc_ref = (wb * m_exc).sum(dim=-1, keepdim=True)
                    m_cnt_ref = (wb * m_cnt).sum(dim=-1, keepdim=True)
                    miss_exc_m = torch.tanh((m_exc_ref - m_exc) / 2.0)
                    miss_cnt_m = torch.tanh((m_cnt_ref - m_cnt) * 2.0)
                    if scan_ll_cp is not None and scan_w_cp is not None:
                        sll = scan_ll_cp.detach().float().clamp(-30.0, 10.0)
                        sw_c = scan_w_cp.detach().float().clamp(min=0.0)
                        s_act = (sw_c > 1e-5) & cv[..., None]
                        sll_ref = torch.einsum("bk,bks->bs", wb, sll)[:, None, :]
                        d_s = (sll - sll_ref).clamp(-10.0, 10.0)
                        n_s_act = s_act.float().sum(dim=-1).clamp(min=1.0)
                        has_s_act = s_act.any(dim=-1)
                        neg_ds = (-d_s / 0.5).masked_fill(~s_act, -1e9)
                        s_softmin = torch.where(has_s_act, -0.5 * (torch.logsumexp(neg_ds, dim=-1) - torch.log(n_s_act)), torch.zeros((B, K), device=dev))
                        s_max_d = torch.where(has_s_act, d_s.masked_fill(~s_act, -1e9).amax(dim=-1), torch.zeros((B, K), device=dev))
                        s_min_d = torch.where(has_s_act, d_s.masked_fill(~s_act, 1e9).amin(dim=-1), torch.zeros((B, K), device=dev))
                        scan_veto_min = torch.tanh(s_softmin / 2.0)
                        scan_veto_spread = torch.tanh((s_max_d - s_min_d).clamp(min=0.0) / 3.0)
                    else:
                        scan_veto_min = torch.zeros((B, K), device=dev, dtype=torch.float32)
                        scan_veto_spread = torch.zeros((B, K), device=dev, dtype=torch.float32)
                    assert cut is not None
                    w_c12 = (pw * hf * (cut <= 0.75).float()).sum(dim=-1)
                    w_c12_ref = (wb * w_c12).sum(dim=-1, keepdim=True)
                    c12_pars_m = torch.tanh((w_c12 - w_c12_ref) * 4.0)
                    sum_list.extend((miss_ll_m, miss_exc_m, miss_cnt_m, scan_veto_min, scan_veto_spread, c12_pars_m))
                feat = torch.stack(feat_list, dim=-1) * frag_valid.float()[..., None]
                reg = bag_regime.detach().float() if bag_regime is not None else torch.zeros((B, K, 4), device=dev, dtype=torch.float32)
                cand_sum = torch.cat((torch.stack(sum_list, dim=-1), reg), dim=-1)

                pair_f: torch.Tensor | None = None
                if self.v4 and self.peak_blocks is not None:
                    if mz_s is not None:
                        mz_b = torch.where(cv[..., None], mz_s, torch.zeros_like(mz_s)).amax(dim=1)
                        dmz_ij = (mz_b[:, :, None] - mz_b[:, None, :]).abs()
                        nl_hit = torch.exp(-0.5 * ((dmz_ij[..., None] - self.nl_masses) / 0.015).square()).amax(dim=-1)
                        if sc_s is not None:
                            first_k = cv.float().argmax(dim=1)
                            sc_b = sc_s[torch.arange(B, device=dev), first_k]
                            same_s = (sc_b[:, :, None] == sc_b[:, None, :]).float()
                        else:
                            same_s = torch.ones((B, P, P), device=dev, dtype=torch.float32)
                        same_mz = torch.exp(-0.5 * (dmz_ij / 0.01).square()) * (1.0 - same_s)
                        pair_f = torch.stack((same_s, 1.0 - same_s, same_mz, nl_hit), dim=-1)
                    else:
                        pair_f = torch.zeros((B, P, P, 4), device=dev, dtype=torch.float32)

            with torch.autocast(dev.type, enabled=False):
                h = self.peak_mlp(feat)
                if self.peak_blocks is not None and pair_f is not None:
                    for blk in self.peak_blocks:
                        h = blk(h, pair_f, frag_valid)
                att = self.peak_gate(h).masked_fill(~frag_valid[..., None], -1e9)
                w_att = F.softmax(att, dim=2)
                w_att = torch.where(frag_valid.any(dim=2, keepdim=True)[..., None], w_att, torch.zeros_like(w_att))
                pooled = torch.einsum("bcph,bcpd->bchd", w_att, h).reshape(B, K, 2 * self.d)
                raw = self.out_head(torch.cat((pooled, cand_sum), dim=-1)).squeeze(-1)
                if self.bound > 0.0:
                    b_s = float(self.bound)
                    s_s = self.slate_scale.float().abs()
                    r_c = s_s * (b_s * torch.tanh(raw / b_s))
                    r_use = 0.5 * (r_c + s_s * b_s) if self.nonneg_gate else r_c
                else:
                    r_use = self.slate_scale.float() * raw
                out_sc = torch.where(has_rival, r_use * gate, torch.zeros_like(raw))
                if return_raw:
                    return out_sc, torch.where(has_rival, raw, torch.zeros_like(raw))
                return out_sc

        with torch.no_grad():
            u = u_cp.detach().float().clamp(-15.0, 30.0)
            an = an_cp.detach().float().clamp(-5.0, 5.0)
            is_frag = (1.0 - is_prec.detach().float()).clamp(0.0, 1.0)
            frag_valid = peak_valid & (is_frag > 0.5)
            hf = (has_cp & frag_valid).float()
            pw = torch.where(frag_valid, peak_w.detach().float().clamp(min=0.0), torch.zeros_like(peak_w, dtype=torch.float32))
            cv = cand_valid.bool()
            ll = ll_gen.detach().float()

            w_frag_tot = pw.sum(dim=-1).clamp(min=1e-6)
            w_frag_hit = (pw * hf).sum(dim=-1) / w_frag_tot
            gate = torch.sigmoid((w_frag_hit - 0.15) / 0.05) * (w_frag_hit > 1e-4).float()

            not_self = ~torch.eye(K, device=dev, dtype=torch.bool)[None, :, :]
            base_rival = cv[:, None, :] & not_self
            if K <= 256:
                u_diff = (u[:, :, None, :] - u[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                an_diff = (an[:, :, None, :] - an[:, None, :, :]).abs().masked_fill(~frag_valid[:, :, None, :], 0.0).amax(dim=-1)
                is_clone = (u_diff < 1e-3) & (an_diff < 1e-3)
                clone_cnt = (is_clone & cv[:, None, :]).float().sum(dim=-1).clamp(min=1.0)
                log_mult = torch.log(clone_cnt)
                rival_nc = base_rival & (~is_clone)
                has_nc = rival_nc.any(dim=-1, keepdim=True)
                rival_ok = torch.where(has_nc, rival_nc, base_rival)
                has_rival = rival_ok.any(dim=-1) & cv
                ll_r_base = ll[:, None, :].expand(B, K, K)
                lm_r = log_mult[:, None, :].expand(B, K, K)
                rw_logits = (ll_r_base / max(self.tau, 0.1) - lm_r).masked_fill(~rival_ok, -1e9)
                rw = F.softmax(rw_logits, dim=-1) * rival_ok.float()
                rw = rw / rw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                rwt_logits = (ll_r_base / 0.5 - lm_r).masked_fill(~rival_ok, -1e9)
                rw_top = F.softmax(rwt_logits, dim=-1) * rival_ok.float()
                rw_top = rw_top / rw_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                u_r_mean = torch.einsum("bck,bkp->bcp", rw, u)
                hf_r_mean = torch.einsum("bck,bkp->bcp", rw, hf)
                an_r_mean = torch.einsum("bck,bkp->bcp", rw, an)
                u_r_top = torch.einsum("bck,bkp->bcp", rw_top, u)
                an_r_top = torch.einsum("bck,bkp->bcp", rw_top, an)
            else:
                has_rival = torch.zeros((B, K), device=dev, dtype=torch.bool)
                u_r_mean = torch.zeros_like(u)
                hf_r_mean = torch.zeros_like(hf)
                an_r_mean = torch.zeros_like(an)
                u_r_top = torch.full_like(u, -15.0)
                an_r_top = torch.full_like(an, -5.0)
                clone_cnt = torch.ones((B, K), device=dev, dtype=torch.float32)
                chunk_k = 128
                for c0 in range(0, K, chunk_k):
                    c1 = min(c0 + chunk_k, K)
                    pv_c = frag_valid[:, c0:c1, None, :]
                    u_dc = (u[:, c0:c1, None, :] - u[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                    an_dc = (an[:, c0:c1, None, :] - an[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                    clone_cnt[:, c0:c1] = (((u_dc < 1e-3) & (an_dc < 1e-3)) & cv[:, None, :]).float().sum(dim=-1).clamp(min=1.0)
                log_mult = torch.log(clone_cnt)
                for c0 in range(0, K, chunk_k):
                    c1 = min(c0 + chunk_k, K)
                    pv_c = frag_valid[:, c0:c1, None, :]
                    u_dc = (u[:, c0:c1, None, :] - u[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                    an_dc = (an[:, c0:c1, None, :] - an[:, None, :, :]).abs().masked_fill(~pv_c, 0.0).amax(dim=-1)
                    br_c = base_rival[:, c0:c1, :]
                    rnc_c = br_c & ~((u_dc < 1e-3) & (an_dc < 1e-3))
                    rok_c = torch.where(rnc_c.any(dim=-1, keepdim=True), rnc_c, br_c)
                    has_rival[:, c0:c1] = rok_c.any(dim=-1) & cv[:, c0:c1]
                    ll_rc = ll[:, None, :].expand(B, c1 - c0, K)
                    lm_rc = log_mult[:, None, :].expand(B, c1 - c0, K)
                    rw_c = F.softmax((ll_rc / max(self.tau, 0.1) - lm_rc).masked_fill(~rok_c, -1e9), dim=-1) * rok_c.float()
                    rw_c = rw_c / rw_c.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    rwt_c = F.softmax((ll_rc / 0.5 - lm_rc).masked_fill(~rok_c, -1e9), dim=-1) * rok_c.float()
                    rwt_c = rwt_c / rwt_c.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    u_r_mean[:, c0:c1] = torch.einsum("bck,bkp->bcp", rw_c, u)
                    hf_r_mean[:, c0:c1] = torch.einsum("bck,bkp->bcp", rw_c, hf)
                    an_r_mean[:, c0:c1] = torch.einsum("bck,bkp->bcp", rw_c, an)
                    u_r_top[:, c0:c1] = torch.einsum("bck,bkp->bcp", rwt_c, u)
                    an_r_top[:, c0:c1] = torch.einsum("bck,bkp->bcp", rwt_c, an)

            m_max = torch.tanh((u - u_r_top) / 3.0)
            m_mean = torch.tanh((u - u_r_mean) / 3.0)
            uniq_hit = hf * (1.0 - hf_r_mean)
            uniq_miss = (1.0 - hf) * hf_r_mean
            an_m_max = torch.tanh(an - an_r_top)
            an_m_mean = torch.tanh(an - an_r_mean)

            feat = torch.stack(
                (
                    m_max,
                    m_mean,
                    uniq_hit,
                    uniq_miss,
                    hf_r_mean,
                    an_m_max,
                    an_m_mean,
                    pw,
                    torch.log(pw.clamp(min=1e-6)) / 5.0,
                    is_frag,
                    hf,
                    u / 10.0,
                ),
                dim=-1,
            )
            pv_f = frag_valid.float()
            feat = feat * pv_f[..., None]

            pw_den = pw.sum(dim=-1).clamp(min=1e-6)
            s_m_mean = (m_mean * pw).sum(dim=-1) / pw_den
            s_uniq_h = (uniq_hit * pw).sum(dim=-1) / pw_den
            s_uniq_m = (uniq_miss * pw).sum(dim=-1) / pw_den
            s_an_m = (an_m_mean * pw).sum(dim=-1) / pw_den
            cand_sum = torch.stack((s_m_mean, s_uniq_h, s_uniq_m, s_an_m), dim=-1)

        with torch.autocast(dev.type, enabled=False):
            h = self.peak_mlp(feat)
            att = self.peak_gate(h).masked_fill(~frag_valid[..., None], -1e9)
            w_att = F.softmax(att, dim=2)
            w_att = torch.where(frag_valid.any(dim=2, keepdim=True)[..., None], w_att, torch.zeros_like(w_att))
            pooled = torch.einsum("bcph,bcpd->bchd", w_att, h).reshape(B, K, 2 * self.d)
            raw = self.out_head(torch.cat((pooled, cand_sum), dim=-1)).squeeze(-1)
            if self.bound > 0.0:
                b_s = float(self.bound)
                s_s = self.slate_scale.float().abs()
                r_c = s_s * (b_s * torch.tanh(raw / b_s))
                r_use = 0.5 * (r_c + s_s * b_s) if self.nonneg_gate else r_c
            else:
                r_use = self.slate_scale.float() * raw
            out_sc = torch.where(has_rival, r_use * gate, torch.zeros_like(raw))
            if return_raw:
                return out_sc, torch.where(has_rival, raw, torch.zeros_like(raw))
            return out_sc


class IsoPhysModel(nn.Module):
    def __init__(self, cfg: IsoPhysConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = ForwardPhysicsTrunk(cfg)
        self.bilateral = BilateralBagHead(cfg) if (cfg.bilat_enabled and not cfg.bilat_head_disabled) else None
        self.slate_diff = (
            SlateDiffHead(
                d=cfg.slate_diff_d,
                tau=cfg.slate_diff_tau,
                bound=cfg.slate_diff_bound,
                nonneg_gate=cfg.slate_nonneg_gate,
                v2=cfg.slate_diff_v2,
                v3=cfg.slate_diff_v3,
                v4=cfg.slate_diff_v4,
                v5=cfg.slate_diff_v5,
                attn_layers=cfg.slate_diff_attn_layers,
                p_max=cfg.slate_diff_p_max,
            )
            if cfg.slate_diff_enabled
            else None
        )

    @property
    def output_layers(self) -> tuple[nn.Module, ...]:
        outs = list(self.trunk.output_layers)
        if self.bilateral is not None:
            outs.append(self.bilateral.head[-1])
        if self.slate_diff is not None:
            outs.append(self.slate_diff.out_head[-1])
        return tuple(outs)

    def encode_molecules_full(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        return self.trunk.encode_molecules_full(batch)

    def encode_molecules(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk.encode_molecules(batch)

    def score_projected_bags(
        self,
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        spec_bag: torch.Tensor,
        spec_pair: torch.Tensor,
        spec_weight: torch.Tensor,
        n_bags: int,
        n_pairs: int,
        *,
        edges: int,
        hits: int = 32,
        presorted: bool = True,
        ce_true: torch.Tensor | None = None,
        use_bilateral: bool = True,
        bilat_grad_scale: float | None = None,
        atom_h: torch.Tensor | None = None,
        delta_ppm: float = 0.0,
        ce_shift: float = 0.0,
        return_peak_contrast: bool = False,
        return_slate_inputs: bool = False,
        return_frag_cal: bool = False,
        return_rich: bool = False,
        analog_inputs: dict[str, torch.Tensor] | None = None,
        analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        run_bilat_head = bool(use_bilateral and self.bilateral is not None)
        need_pack = bool(
            run_bilat_head
            or return_rich
            or (use_bilateral and self.slate_diff is not None and (return_slate_inputs or return_peak_contrast))
        )
        t_out = self.trunk.score_from_projected(
            projected,
            fg_slot_bias,
            batch,
            matching,
            spec_pair,
            n_pairs,
            edges=edges,
            hits=hits,
            presorted=presorted,
            ce_true=ce_true,
            return_bilateral_inputs=need_pack,
            return_frag_cal=return_frag_cal,
            delta_ppm=delta_ppm,
            ce_shift=ce_shift,
            spec_pair=spec_pair,
            spec_weight=spec_weight,
            n_pairs=n_pairs,
        )
        ll_gen_bag = aggregate_bag_scores(t_out["ll_gen"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)
        ll_obs_bag = aggregate_bag_scores(t_out["spec_ll"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)
        ll_miss_bag = aggregate_bag_scores(t_out["ll_miss"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)
        expl_bag = aggregate_bag_scores(t_out["explained"], batch["spec_valid"], spec_pair, spec_weight, n_pairs)

        packed: dict[str, torch.Tensor] | None = None
        if need_pack:
            if run_bilat_head and self.cfg.bilat_peak_atom and atom_h is None:
                raise ValueError("bilat_peak_atom=True requires atom_h")
            g_scale = self.cfg.bilat_trunk_grad_scale if bilat_grad_scale is None else float(bilat_grad_scale)
            peak_edge = extract_peak_edge_features(
                t_out,
                batch,
                matching,
                self.trunk.n_items,
                self.trunk.lane_carrier,
                grad_scale=g_scale if run_bilat_head else 0.0,
                delta_ppm=delta_ppm,
                aprotic_carrier_nl=bool(self.cfg.aprotic_carrier_nl),
            )
            packed = pack_bilateral_bag_tokens(
                t_out,
                peak_edge,
                batch,
                matching,
                spec_pair,
                n_pairs,
                self.cfg.bilat_p_obs,
                self.cfg.bilat_m_miss,
                self.cfg.n_energies,
                grad_scale=g_scale if run_bilat_head else 0.0,
                use_cut_feats=self.cfg.bilat_cut_feats,
                use_rel_ppm=self.cfg.bilat_rel_ppm,
                use_analog=self.cfg.bilat_analog,
                m_tmpl=self.cfg.bilat_m_tmpl,
                analog_inputs=analog_inputs,
                analog_gpu_tables=analog_gpu_tables,
                atom_h=atom_h if (run_bilat_head and self.cfg.bilat_peak_atom) else None,
                atom_max=self.cfg.bilat_atom_max,
                need_frag_masks=(run_bilat_head and (self.cfg.bilat_peak_atom or self.cfg.bilat_v3_pair_bias)) or self.cfg.bilat_analog,
                need_scan_veto=run_bilat_head and self.cfg.bilat_scan_veto,
                inst_bag=spec_bag,
                n_bags=n_bags,
                spec_weight=spec_weight,
                bilat_v4_norm=bool(self.cfg.bilat_v4_norm),
                skip_miss_sort=(not run_bilat_head) and (not return_rich),
                need_slate_v5=bool(self.cfg.slate_diff_v5),
                return_rich=return_rich,
            )
            if run_bilat_head:
                assert self.bilateral is not None
                r_bilat, r_bilat_raw = self.bilateral(packed, return_raw=True)
            else:
                r_bilat = torch.zeros_like(ll_gen_bag)
                r_bilat_raw = torch.zeros_like(ll_gen_bag)
            w_matched_frag = packed["w_matched_frag"]
        else:
            r_bilat = torch.zeros_like(ll_gen_bag)
            r_bilat_raw = torch.zeros_like(ll_gen_bag)
            w_matched_frag = torch.zeros_like(ll_gen_bag)

        out_d = {
            "ll_gen_bag": ll_gen_bag,
            "ll_obs_bag": ll_obs_bag,
            "ll_miss_bag": ll_miss_bag,
            "expl_bag": expl_bag,
            "w_matched_frag": w_matched_frag,
            "r_bilat": r_bilat,
            "r_bilat_raw": r_bilat_raw,
            "score": ll_gen_bag + r_bilat,
            "spec_ll": t_out["spec_ll"],
            "ll_gen": t_out["ll_gen"],
            "ll_miss": t_out["ll_miss"],
            "smooth_log_m": t_out["smooth_log_m"],
            "ce_aux_loss": t_out["ce_aux_loss"],
            "cos_loss": t_out["cos_loss"],
            "frag_kl": t_out["frag_kl"],
            "frag_kl_valid": t_out["frag_kl_valid"],
            "explained": t_out["explained"],
            "unmatched_mass": t_out["unmatched_mass"],
            "edges": t_out["edges"],
            "edge_overflow": t_out["edge_overflow"],
            "hit_overflow": t_out["hit_overflow"],
        }
        if return_frag_cal:
            f_v = batch["spec_valid"].bool() & t_out["frag_kl_valid"].bool()
            out_d["frag_cal_bag"] = aggregate_bag_scores(-t_out["frag_kl"], f_v, spec_pair, spec_weight, n_pairs)
            sp_c = spec_pair.long().clamp(0, max(n_pairs - 1, 0))
            cnt_c = torch.zeros((n_pairs,), device=ll_gen_bag.device, dtype=torch.float32).index_add_(0, sp_c, f_v.float())
            out_d["frag_cal_valid"] = cnt_c > 0.5
        if (return_peak_contrast or return_slate_inputs) and packed is not None:
            out_d["obs_q_lp_raw"] = packed["obs_q_lp_raw"]
            out_d["obs_q_has"] = packed["obs_q_has"]
            out_d["obs_q_valid"] = packed["obs_valid"]
            out_d["obs_q_w"] = packed["obs_q_w"]
            out_d["obs_q_is_prec"] = packed["obs_q_is_prec"]
            out_d["obs_u_cp"] = packed["obs_u_cp"]
            out_d["obs_an_cp"] = packed["obs_an_cp"]
            out_d["obs_cal_cp"] = packed["obs_cal_cp"]
            out_d["obs_ek_cp"] = packed["obs_ek_cp"]
            out_d["obs_cut_cp"] = packed["obs_cut_cp"]
            out_d["obs_ppm_cp"] = packed["obs_ppm_cp"]
            out_d["obs_mz"] = packed["obs_mz"]
            out_d["obs_scan"] = packed["obs_scan"]
            out_d["obs_pw_eff"] = packed["obs_pw_eff"]
            out_d["bag_regime"] = packed["bag_regime"]
            if "miss_summary" in packed:
                out_d["miss_summary"] = packed["miss_summary"]
            if "scan_ll_cp" in packed:
                out_d["scan_ll_cp"] = packed["scan_ll_cp"]
                out_d["scan_w_cp"] = packed["scan_w_cp"]
        if return_rich:
            out_d["ce_hat"] = t_out["ce_hat"]
            if packed is not None:
                out_d["rich_summary"] = packed["summary"]
                out_d["rich_bag_regime"] = packed["bag_regime"]
                out_d["rich_miss_feat"] = packed["miss_feat"]
                out_d["rich_miss_valid"] = packed["miss_valid"]
                out_d["rich_obs"] = packed["obs_rich"]
                out_d["rich_obs_mz"] = packed["obs_mz"]
                out_d["rich_obs_pmz"] = packed["obs_pmz"]
                out_d["rich_obs_nl"] = packed["obs_nl"]
                out_d["rich_obs_ce"] = packed["obs_ce"]
                out_d["rich_obs_pw"] = packed["obs_pw_eff"]
                out_d["rich_obs_is_prec"] = packed["obs_q_is_prec"]
                out_d["rich_obs_valid"] = packed["obs_valid"]
                out_d["rich_obs_charge"] = packed["obs_charge"]
                out_d["rich_obs_add"] = packed["obs_add"]
                if "tmpl_feat" in packed and "tmpl_valid" in packed:
                    out_d["rich_tmpl_feat"] = packed["tmpl_feat"]
                    out_d["rich_tmpl_valid"] = packed["tmpl_valid"]
        return out_d

    def score_slate_diff(
        self,
        u_cp: torch.Tensor,
        has_cp: torch.Tensor,
        an_cp: torch.Tensor,
        peak_w: torch.Tensor,
        peak_valid: torch.Tensor,
        is_prec: torch.Tensor,
        ll_gen: torch.Tensor,
        cand_valid: torch.Tensor,
        cal_cp: torch.Tensor | None = None,
        bag_regime: torch.Tensor | None = None,
        ek_cp: torch.Tensor | None = None,
        cut_cp: torch.Tensor | None = None,
        ppm_cp: torch.Tensor | None = None,
        mz_cp: torch.Tensor | None = None,
        scan_cp: torch.Tensor | None = None,
        ll_miss_c: torch.Tensor | None = None,
        miss_summary: torch.Tensor | None = None,
        scan_ll_cp: torch.Tensor | None = None,
        scan_w_cp: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.slate_diff is None:
            z = torch.zeros_like(ll_gen)
            return (z, z) if return_raw else z
        return self.slate_diff(
            u_cp,
            has_cp,
            an_cp,
            peak_w,
            peak_valid,
            is_prec,
            ll_gen,
            cand_valid,
            cal_cp=cal_cp,
            bag_regime=bag_regime,
            ek_cp=ek_cp,
            cut_cp=cut_cp,
            ppm_cp=ppm_cp,
            mz_cp=mz_cp,
            scan_cp=scan_cp,
            ll_miss_c=ll_miss_c,
            miss_summary=miss_summary,
            scan_ll_cp=scan_ll_cp,
            scan_w_cp=scan_w_cp,
            return_raw=return_raw,
        )

    def forward_ragged(
        self,
        v: dict[str, torch.Tensor],
        shape,
        *,
        n_bags: int | None = None,
        n_pairs: int | None = None,
        hits: int = 32,
        ce_true: torch.Tensor | None = None,
        use_bilateral: bool = False,
        bilat_grad_scale: float | None = None,
        delta_ppm: float = 0.0,
        ce_shift: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        batch, matching = expand(v, shape)
        enc = self.encode_molecules_full(batch)
        projected = enc["projected"]
        fg_slot_bias = enc["fg_slot_bias"]
        atom_h = enc["atom_h"]
        S = batch["spec_valid"].shape[0]
        dev = projected.device
        spec_bag = v["i_bag"].long() if "i_bag" in v else torch.arange(S, device=dev)
        spec_pair = v["i_pair"].long() if "i_pair" in v else batch["spec_mol"].long()
        spec_weight = v["i_weight"].float() if "i_weight" in v else torch.ones((S,), device=dev, dtype=torch.float32)
        nb = int(shape.mols) if n_bags is None else int(n_bags)
        np_ = int(shape.mols) if n_pairs is None else int(n_pairs)
        return self.score_projected_bags(
            projected,
            fg_slot_bias,
            batch,
            matching,
            spec_bag,
            spec_pair,
            spec_weight,
            nb,
            np_,
            edges=shape.edges,
            hits=hits,
            presorted=True,
            ce_true=ce_true,
            use_bilateral=use_bilateral,
            bilat_grad_scale=bilat_grad_scale,
            atom_h=atom_h,
            delta_ppm=delta_ppm,
            ce_shift=ce_shift,
        )


def listwise_loss(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    bag_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    neg = -1e9
    valid = cand_valid.bool()
    bag_ok = valid[:, 0] & (valid.sum(dim=1) >= 2)
    masked = scores.float().masked_fill(~valid, neg)
    masked = torch.where(bag_ok[:, None], masked, torch.zeros_like(masked))
    log_p = F.log_softmax(masked, dim=1)
    nll = -log_p[:, 0]
    if label_smoothing > 0.0:
        cnt = valid.sum(dim=1).clamp(min=1).float()
        uni = -torch.where(valid, log_p, torch.zeros_like(log_p)).sum(dim=1) / cnt
        ce = (1.0 - float(label_smoothing)) * nll + float(label_smoothing) * uni
    else:
        ce = nll
    w = bag_ok.float() if bag_weight is None else bag_ok.float() * bag_weight.float()
    return (ce * w).sum() / w.sum().clamp(min=1.0)


def swap_variance_loss(
    scores_wrong: torch.Tensor,
    cand_valid: torch.Tensor,
    bag_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = cand_valid.bool()
    cnt = valid.sum(dim=1)
    bag_ok = cnt >= 2
    sf = torch.where(valid, scores_wrong.float(), torch.zeros_like(scores_wrong, dtype=torch.float32))
    mean = sf.sum(dim=1, keepdim=True) / cnt.clamp(min=1).float()[:, None]
    var = torch.where(valid, (sf - mean).square(), torch.zeros_like(sf)).sum(dim=1) / cnt.clamp(min=1).float()
    w = bag_ok.float() if bag_weight is None else bag_ok.float() * bag_weight.float()
    return (var * w).sum() / w.sum().clamp(min=1.0)


def peak_contrast_loss(
    obs_q_lp: torch.Tensor,
    obs_q_has: torch.Tensor,
    obs_q_valid: torch.Tensor,
    obs_q_w: torch.Tensor,
    obs_q_is_prec: torch.Tensor,
    cand_valid: torch.Tensor,
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    B, K = cand_valid.shape
    P = obs_q_lp.shape[-1]
    lp = obs_q_lp.float().view(B, K, P)
    has = obs_q_has.bool().view(B, K, P)
    val = obs_q_valid.bool().view(B, K, P)
    w = obs_q_w.float().view(B, K, P)
    is_prec = obs_q_is_prec.float().view(B, K, P)

    d_ok = cand_valid.bool()[:, 1:, None]
    has_d = d_ok.any(dim=1)
    lp_t = lp[:, 0, :]
    lp_d = lp[:, 1:, :].masked_fill(~d_ok, -1e9)
    max_d = lp_d.amax(dim=1)

    active = cand_valid.bool()[:, 0:1] & has_d & val[:, 0, :] & has[:, 0, :] & (is_prec[:, 0, :] < 0.5)
    hinge = F.relu(float(margin) - (lp_t - max_d))
    pw = torch.where(active, w[:, 0, :], torch.zeros_like(lp_t))
    return (hinge * pw).sum() / pw.sum().clamp(min=1e-6)
