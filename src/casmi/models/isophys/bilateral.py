from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.models.forward.data import ITEMS_V8, M_H
from casmi.models.isophys.analog import N_PEAK_ANALOG_FEAT, N_TMPL_FEAT
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.kernels.gather import segment_amax, segment_pool
from casmi.nn.transformer import ReLU2

N_OBS_FEAT = 16
N_OBS_CUT_FEAT = 4
N_REL_PPM_FEAT = 8
N_MISS_FEAT = 4
N_PAIR_BIAS_FEAT = 8
N_BAG_SUMMARY = 8
MAX_SCANS_VETO = 8
N_SCAN_VETO_FEAT = 12

CANONICAL_NL_MASSES: tuple[float, ...] = (
    1.00783,
    2.01565,
    14.01565,
    15.02348,
    16.03130,
    17.00274,
    17.02655,
    18.01056,
    26.01565,
    27.01090,
    27.99491,
    28.00615,
    28.03130,
    30.01056,
    31.04220,
    32.02621,
    33.98772,
    35.97668,
    42.01056,
    42.04695,
    43.00581,
    43.98983,
    44.02621,
    46.00548,
    56.06260,
    60.02113,
    79.95682,
    86.00039,
    132.04226,
    146.05791,
    162.05282,
    176.03209,
)
N_V3_PAIR_BIAS_FEAT = N_PAIR_BIAS_FEAT + len(CANONICAL_NL_MASSES) + 4


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad * ctx.scale, None


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    if scale == 0.0:
        return x.detach()
    return _GradScale.apply(x, scale)


class MassRoPEPhase(nn.Module):
    def __init__(self, n_heads: int, head_dim: int, lo: float = 0.02, hi: float = 1000.0):
        super().__init__()
        assert head_dim % 4 == 0
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        n_freq = head_dim // 4
        periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), n_freq, dtype=torch.float64))
        self.register_buffer("freq", 2.0 * math.pi / periods, persistent=False)

    def forward(self, mz: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, P = mz.shape
        H, D = self.n_heads, self.head_dim
        q = D // 4
        ang = torch.remainder(mz.double()[..., None] * self.freq, 2.0 * math.pi).float()
        c = torch.where(active[..., None], torch.cos(ang), torch.ones_like(ang))
        s = torch.where(active[..., None], torch.sin(ang), torch.zeros_like(ang))
        cos_d = torch.cat((c, c, torch.ones((B, P, D - 2 * q), device=mz.device, dtype=torch.float32)), dim=-1)
        sin_d = torch.cat((-s, s, torch.zeros((B, P, D - 2 * q), device=mz.device, dtype=torch.float32)), dim=-1)
        return cos_d[:, None, :, :].expand(B, H, P, D).contiguous(), sin_d[:, None, :, :].expand(B, H, P, D).contiguous()


class _BilateralBlock(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        ffn_mult: int,
        dropout: float,
        *,
        attn_gate: bool = False,
        x0_resid: bool = False,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            ReLU2(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d, d),
        )
        self.drop = nn.Dropout(dropout)
        if attn_gate:
            self.head_gate: nn.Linear | None = nn.Linear(d, self.n_heads)
            nn.init.zeros_(self.head_gate.weight)
            nn.init.constant_(self.head_gate.bias, 2.0)
        else:
            self.head_gate = None
        if x0_resid:
            self.x0_lambda: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.x0_lambda.scalar = True
        else:
            self.x0_lambda = None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.x0_lambda is not None and x0 is not None:
            x = x + (0.25 * torch.tanh(self.x0_lambda)).to(x.dtype) * x0
        B, L, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (hd,)).to(v.dtype)
        k = F.rms_norm(k, (hd,)).to(v.dtype)
        q = _apply_mass_rope(q, cos, sin)
        k = _apply_mass_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(v.dtype))
        if self.head_gate is not None:
            g = torch.sigmoid(self.head_gate(h)).transpose(1, 2).unsqueeze(-1).to(out.dtype)
            out = out * g
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, L, D)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


def _apply_mass_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    D = x.shape[-1]
    q = D // 4
    x_f = x.float()
    x1, x2, rest = x_f[..., :q], x_f[..., q : 2 * q], x_f[..., 2 * q :]
    c1, c2 = cos[..., :q], cos[..., q : 2 * q]
    s1, s2 = sin[..., :q], sin[..., q : 2 * q]
    y1 = x1 * c1 + x2 * s1
    y2 = x2 * c2 + x1 * s2
    return torch.cat((y1, y2, rest), dim=-1).to(x.dtype)


def _unpack_frag_mask(lo: torch.Tensor, hi: torch.Tensor, a_max: int) -> torch.Tensor:
    dev = lo.device
    n_lo = min(64, a_max)
    b_lo = torch.arange(n_lo, device=dev, dtype=torch.int64)
    m_lo = ((lo[..., None] >> b_lo) & 1) != 0
    if a_max <= 64:
        return m_lo.float()
    b_hi = torch.arange(a_max - 64, device=dev, dtype=torch.int64)
    m_hi = ((hi[..., None] >> b_hi) & 1) != 0
    return torch.cat((m_lo, m_hi), dim=-1).float()


class _PeakAtomCrossBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d // n_heads
        self.h_ion = self.n_heads // 3
        self.h_nl = self.n_heads // 3
        self.h_free = self.n_heads - self.h_ion - self.h_nl
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.kv_proj = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            ReLU2(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d, d),
        )
        self.drop = nn.Dropout(dropout)
        self.beta_in = nn.Parameter(torch.full((self.h_ion,), 1.5, dtype=torch.float32))
        self.beta_nl = nn.Parameter(torch.full((self.h_nl,), 1.5, dtype=torch.float32))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        atom_kv: torch.Tensor,
        atom_valid: torch.Tensor,
        p_in_frag: torch.Tensor,
        tok_has_frag: torch.Tensor,
        tok_free_ok: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = x.shape
        A = atom_kv.shape[1]
        H, hd = self.n_heads, self.head_dim
        dev = x.device

        q = self.q_proj(self.ln_q(x)).view(B, L, H, hd).transpose(1, 2)
        k, v = self.kv_proj(self.ln_kv(atom_kv)).view(B, A, 2, H, hd).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (hd,)).to(v.dtype)
        k = F.rms_norm(k, (hd,)).to(v.dtype)
        v = v * atom_valid[:, None, :, None].to(v.dtype)

        a0 = torch.arange(A, device=dev)[None, :] == 0
        safe_valid = atom_valid | a0
        base_mask = torch.where(safe_valid[:, None, None, :], torch.zeros((1,), device=dev, dtype=torch.float32), torch.full((1,), -1e4, device=dev, dtype=torch.float32))

        b_in = F.softplus(self.beta_in).view(1, self.h_ion, 1, 1) * p_in_frag[:, None, :, :]
        b_nl = F.softplus(self.beta_nl).view(1, self.h_nl, 1, 1) * (1.0 - p_in_frag[:, None, :, :])
        b_free = torch.zeros((B, self.h_free, L, A), device=dev, dtype=torch.float32)
        attn_bias = base_mask + torch.cat((b_in, b_nl, b_free), dim=1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(v.dtype))

        pair_has_atoms = atom_valid.any(dim=1)[:, None, None, None]
        m_frag = (tok_has_frag[:, None, :, None] & pair_has_atoms).expand(B, self.h_ion + self.h_nl, L, 1)
        m_free = (tok_free_ok[:, None, :, None] & pair_has_atoms).expand(B, self.h_free, L, 1)
        head_mask = torch.cat((m_frag, m_free), dim=1).to(out.dtype)
        out = out * head_mask

        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, L, D)))
        x = x + self.drop(self.ffn(self.ln_ffn(x)))
        return x


def extract_peak_edge_features(
    trunk_out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    n_items: int,
    lane_carrier: torch.Tensor,
    grad_scale: float = 0.1,
    delta_ppm: float = 0.0,
    aprotic_carrier_nl: bool = False,
) -> dict[str, torch.Tensor]:
    dev = batch["peak_w"].device
    Q = batch["peak_w"].shape[0]
    ep = trunk_out["ep"].long()
    ei = trunk_out["ei"].long()
    dm = trunk_out["dm"].float()
    emz = trunk_out["emz"].float()
    n_edges = trunk_out["edges"]
    E = ep.shape[0]

    log_p_raw_full = trunk_out["log_p_use"].float()
    log_p_use = scale_grad(log_p_raw_full, grad_scale)
    row_logits_k = scale_grad(trunk_out["row_logits_k"].float(), grad_scale)
    norm_k_bias = scale_grad(trunk_out["norm_k_bias"].float(), grad_scale)
    iso_perm = trunk_out["iso_perm"]
    K_e, R_base, _ = row_logits_k.shape
    R_use = log_p_use.shape[0]

    valid_e = torch.arange(E, device=dev, dtype=torch.int64) < n_edges.long()
    q_tail = max(Q - 1, 0)
    ep_safe = torch.where(valid_e, ep.clamp(0, q_tail), torch.full_like(ep, q_tail))
    ei_safe = torch.where(valid_e, ei.clamp(0, max(R_use * n_items - 1, 0)), torch.zeros_like(ei))
    ep_presorted = dev.type == "cuda"

    edge_lp_raw = log_p_raw_full.reshape(-1)[ei_safe]
    edge_lp_raw_m = torch.where(valid_e & torch.isfinite(edge_lp_raw), edge_lp_raw, torch.full_like(edge_lp_raw, -torch.inf))
    peak_max_lp = segment_amax(edge_lp_raw_m, ep_safe, Q)
    peak_has = torch.isfinite(peak_max_lp) & trunk_out["peak_matched"].bool()
    safe_max = torch.where(peak_has, peak_max_lp, torch.zeros_like(peak_max_lp))
    shifted_raw = torch.where(valid_e & torch.isfinite(edge_lp_raw_m), edge_lp_raw_m - safe_max[ep_safe], torch.full_like(edge_lp_raw_m, -100.0))
    ew_raw = torch.where(valid_e & torch.isfinite(edge_lp_raw_m), torch.exp(shifted_raw.clamp(max=0.0)), torch.zeros_like(edge_lp_raw_m))
    ew_sum_raw = segment_pool(ew_raw[:, None], ep_safe, Q, presorted=ep_presorted)[:, 0].clamp(min=1e-12)
    peak_log_p_raw = torch.where(peak_has, torch.log(ew_sum_raw) + safe_max, torch.full_like(safe_max, -20.0))
    peak_log_p = scale_grad(peak_log_p_raw, grad_scale)

    if grad_scale == 0.0:
        edge_lp_m = edge_lp_raw_m.detach()
        ew = ew_raw.detach()
        ew_sum = ew_sum_raw.detach()
    else:
        edge_lp = log_p_use.reshape(-1)[ei_safe]
        edge_lp_m = torch.where(valid_e & torch.isfinite(edge_lp), edge_lp, torch.full_like(edge_lp, -torch.inf))
        safe_max_s = scale_grad(safe_max, grad_scale)
        shifted = torch.where(valid_e & torch.isfinite(edge_lp_m), edge_lp_m - safe_max_s[ep_safe], torch.full_like(edge_lp_m, -100.0))
        ew = torch.where(valid_e & torch.isfinite(edge_lp_m), torch.exp(shifted.clamp(max=0.0)), torch.zeros_like(edge_lp_m))
        ew_sum = segment_pool(ew[:, None], ep_safe, Q, presorted=ep_presorted)[:, 0].clamp(min=1e-12)

    q_e = ew / ew_sum[ep_safe]
    if "spec_delta_ppm_hat" in trunk_out:
        ep_s_cal = batch["peak_spec"].long()[ep_safe]
        dmz_ppm_e = (dm / emz.clamp(min=50.0) * 1e6 - trunk_out["spec_delta_ppm_hat"].detach().float()[ep_s_cal]).clamp(-30.0, 30.0)
    else:
        dmz_ppm_e = (dm / emz.clamp(min=50.0) * 1e6 - float(delta_ppm)).clamp(-30.0, 30.0)
    edge_row = ei_safe // n_items
    edge_col = ei_safe % n_items
    base_row = (iso_perm[edge_row] % R_base) if iso_perm is not None else edge_row
    car_e = lane_carrier[edge_col]
    if aprotic_carrier_nl and n_items > ITEMS_V8:
        ep_spec = batch["peak_spec"].long()[ep_safe]
        cm_e = matching["spec_carrier_mass"][ep_spec]
        is_ap_e = (
            (matching["spec_charge"][ep_spec] > 0)
            & torch.isfinite(cm_e)
            & (cm_e > 5.0)
            & (matching["spec_carrier_h"][ep_spec] == 0)
        )
        car_e = torch.where(is_ap_e & (edge_col >= ITEMS_V8), torch.ones_like(car_e), car_e)

    ek_raw = row_logits_k[:, base_row, edge_col] + norm_k_bias[:, base_row]
    ek_t = ek_raw.transpose(0, 1)
    ek_fin = torch.where(torch.isfinite(ek_t), ek_t, torch.full_like(ek_t, -20.0))

    if "row_min_cut" in trunk_out:
        cut_e = trunk_out["row_min_cut"].float()[base_row]
        c_exp = cut_e / 3.0
        c1 = (cut_e == 1.0).float()
        c2 = (cut_e == 2.0).float()
        c3 = (cut_e >= 3.0).float()
    else:
        z_e = torch.zeros_like(car_e)
        c_exp, c1, c2, c3 = z_e, z_e, z_e, z_e

    weighted = torch.cat(
        (
            (q_e * dmz_ppm_e)[:, None],
            (q_e * dm.clamp(-0.05, 0.05))[:, None],
            (q_e * car_e)[:, None],
            (q_e * c_exp)[:, None],
            (q_e * c1)[:, None],
            (q_e * c2)[:, None],
            (q_e * c3)[:, None],
            q_e[:, None] * ek_fin,
        ),
        dim=-1,
    )
    agg = segment_pool(weighted, ep_safe, Q, presorted=ep_presorted)
    peak_dmz_ppm = torch.where(peak_has, agg[:, 0], torch.zeros_like(agg[:, 0]))
    peak_dmz_da = torch.where(peak_has, agg[:, 1], torch.zeros_like(agg[:, 1]))
    peak_carrier = torch.where(peak_has, agg[:, 2], torch.zeros_like(agg[:, 2]))
    peak_cuts = torch.where(peak_has[:, None], agg[:, 3:7], torch.zeros((Q, 4), device=dev, dtype=torch.float32))
    peak_ek = torch.where(peak_has[:, None], agg[:, 7 : 7 + K_e], torch.full((Q, K_e), -20.0, device=dev, dtype=torch.float32))
    res = {
        "peak_log_p": peak_log_p,
        "peak_log_p_raw": peak_log_p_raw,
        "peak_dmz_ppm": peak_dmz_ppm,
        "peak_dmz_da": peak_dmz_da,
        "peak_carrier": peak_carrier,
        "peak_cuts": peak_cuts,
        "peak_ek": peak_ek,
        "peak_has": peak_has,
    }
    if "row_lo_1" in trunk_out or "form_lo_1" in trunk_out:
        with torch.no_grad():
            ew_q = (q_e.detach().clamp(0.0, 1.0) * 1e9).long().clamp(0, (1 << 30) - 1)
            ekey = torch.where(
                valid_e & torch.isfinite(edge_lp_m),
                (ew_q << 32) | torch.arange(E, device=dev, dtype=torch.int64),
                torch.full((E,), -1, device=dev, dtype=torch.int64),
            )
            peak_top_ekey = torch.full((Q,), -1, device=dev, dtype=torch.int64)
            peak_top_ekey.scatter_reduce_(0, ep_safe, ekey, reduce="amax", include_self=True)
            top_ok = (peak_top_ekey >= 0) & peak_has
            top_e = (peak_top_ekey & ((1 << 32) - 1)).clamp(0, max(E - 1, 0))
            z_q = torch.zeros((Q,), device=dev, dtype=torch.int64)
            if "row_lo_1" in trunk_out:
                top_r = base_row[top_e]
                res["peak_lo_1"] = torch.where(top_ok, trunk_out["row_lo_1"][top_r], z_q)
                res["peak_hi_1"] = torch.where(top_ok, trunk_out["row_hi_1"][top_r], z_q)
                res["peak_lo_2"] = torch.where(top_ok, trunk_out["row_lo_2"][top_r], z_q)
                res["peak_hi_2"] = torch.where(top_ok, trunk_out["row_hi_2"][top_r], z_q)
            else:
                top_form = matching["row_formula"].long()[base_row[top_e]]
                res["peak_lo_1"] = torch.where(top_ok, trunk_out["form_lo_1"][top_form], z_q)
                res["peak_hi_1"] = torch.where(top_ok, trunk_out["form_hi_1"][top_form], z_q)
                res["peak_lo_2"] = torch.where(top_ok, trunk_out["form_lo_2"][top_form], z_q)
                res["peak_hi_2"] = torch.where(top_ok, trunk_out["form_hi_2"][top_form], z_q)
    return res


def pack_bilateral_bag_tokens(
    trunk_out: dict[str, torch.Tensor],
    peak_edge: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    inst_pair: torch.Tensor,
    n_pairs: int,
    p_obs: int,
    m_miss: int,
    n_energies: int,
    *,
    grad_scale: float = 0.1,
    use_cut_feats: bool = False,
    use_rel_ppm: bool = False,
    use_analog: bool = False,
    m_tmpl: int = 8,
    analog_inputs: dict[str, torch.Tensor] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    atom_h: torch.Tensor | None = None,
    atom_max: int = 128,
    need_frag_masks: bool = False,
    need_scan_veto: bool = False,
    inst_bag: torch.Tensor | None = None,
    n_bags: int | None = None,
    spec_weight: torch.Tensor | None = None,
    bilat_v4_norm: bool = False,
    skip_miss_sort: bool = False,
    need_slate_v5: bool = False,
    return_rich: bool = False,
) -> dict[str, torch.Tensor]:
    dev = batch["peak_w"].device
    S = batch["spec_valid"].shape[0]
    Q = batch["peak_w"].shape[0]
    ps = batch["peak_spec"].long()
    sv = batch["spec_valid"].bool()
    ip = inst_pair.long().clamp(0, max(n_pairs - 1, 0))

    w_safe = trunk_out["peak_w_safe"].float()
    mz = matching["peak_mz"].float()
    pmz_s = matching["spec_pmz"].float().clamp(min=50.0)
    pv = sv[ps] & (w_safe > 0.0)
    p_pair = ip[ps]

    scans_per_pair = torch.zeros((n_pairs,), device=dev, dtype=torch.int64).index_add_(0, ip, sv.long()).clamp(min=1)
    scan_quota = torch.div(p_obs + scans_per_pair[ip] - 1, scans_per_pair[ip], rounding_mode="floor").clamp(min=1, max=p_obs)

    w_qi = torch.round(w_safe.float().clamp(0.0, 1.0) * 65535.0).long().clamp(0, 65535)
    s_key = torch.where(pv, (ps << 16) | (65535 - w_qi), torch.full_like(ps, (S + 1) << 16))
    s_ord = torch.argsort(s_key, stable=True)
    ps_ord = ps[s_ord]
    pv_ord = pv[s_ord]
    s_cnt = torch.zeros((S,), device=dev, dtype=torch.int64).index_add_(0, ps, pv.long())
    s_off = torch.cumsum(s_cnt, 0) - s_cnt
    pos_all = torch.arange(Q, device=dev, dtype=torch.int64)
    in_scan_rk = pos_all - s_off[ps_ord]
    keep_ord = pv_ord & (in_scan_rk < scan_quota[ps_ord])

    keep_q = torch.zeros((Q,), device=dev, dtype=torch.bool)
    keep_q.scatter_(0, s_ord, keep_ord)
    rk_q = torch.empty_like(in_scan_rk)
    rk_q.scatter_(0, s_ord, in_scan_rk)

    p_key = torch.where(
        keep_q,
        (((p_pair << 12) | rk_q.clamp(0, 4095)) << 16) | (65535 - w_qi),
        torch.full_like(p_pair, (n_pairs + 1) << 28),
    )
    p_ord = torch.argsort(p_key, stable=True)
    pp_ord = p_pair[p_ord]
    kp_ord = keep_q[p_ord]
    p_cnt = torch.zeros((n_pairs,), device=dev, dtype=torch.int64).index_add_(0, p_pair, keep_q.long())
    p_off = torch.cumsum(p_cnt, 0) - p_cnt
    in_pair_rk = pos_all - p_off[pp_ord]
    slot_ok = kp_ord & (in_pair_rk < p_obs)

    obs_sent = n_pairs * p_obs
    obs_q_buf = torch.zeros((obs_sent + 1,), device=dev, dtype=torch.int64)
    obs_v_buf = torch.zeros((obs_sent + 1,), device=dev, dtype=torch.bool)
    flat_idx = torch.where(slot_ok, pp_ord * p_obs + in_pair_rk.clamp(0, p_obs - 1), torch.full_like(pp_ord, obs_sent))
    obs_q_buf.scatter_(0, flat_idx, p_ord)
    obs_v_buf.scatter_(0, flat_idx, slot_ok)
    obs_q = obs_q_buf[:obs_sent].view(n_pairs, p_obs)
    obs_valid = obs_v_buf[:obs_sent].view(n_pairs, p_obs)

    q_idx = obs_q
    q_s = ps[q_idx]
    q_mz = mz[q_idx]
    q_pmz = pmz_s[q_s]
    q_nl = (q_pmz - q_mz).clamp(min=-5.0)
    q_w = w_safe[q_idx].clamp(min=1e-6)
    q_log_w = torch.log(q_w)
    q_is_prec = (q_mz >= (q_pmz - 0.5)).float()
    ce_hat_s = scale_grad(trunk_out["ce_hat"].float(), grad_scale)
    q_ce = ce_hat_s[q_s]
    q_add = batch["adduct_id"].long()[q_s]
    q_charge = matching["spec_charge"].float()[q_s]

    q_has = peak_edge["peak_has"][q_idx] & obs_valid
    q_has_f = q_has.float()
    q_lp = torch.where(q_has, peak_edge["peak_log_p"][q_idx].clamp(-20.0, 0.0), torch.zeros_like(q_w))
    q_lp_raw = torch.where(q_has, peak_edge["peak_log_p_raw"][q_idx].clamp(-20.0, 0.0), torch.full_like(q_w, -20.0))
    with torch.no_grad():
        m_frag_all = peak_edge["peak_has"] & pv & (mz < (pmz_s[ps] - 0.5))
        lp_raw_all = peak_edge["peak_log_p_raw"].detach().float().clamp(-20.0, 0.0)
        p_prob_m_all = torch.where(m_frag_all, torch.exp(lp_raw_all), torch.zeros_like(w_safe))
        frag_s_agg = segment_pool(
            torch.stack((m_frag_all.float(), torch.where(m_frag_all, w_safe, torch.zeros_like(w_safe)), p_prob_m_all), dim=-1),
            ps,
            S,
            presorted=True,
        )
        n_m_frag_s = frag_s_agg[:, 0]
        obs_w_sum_s = frag_s_agg[:, 1].clamp(min=1e-6)
        p_prob_sum_s = frag_s_agg[:, 2].clamp(min=1e-12)
        obs_log_rel_all = torch.log((w_safe / obs_w_sum_s[ps]).clamp(min=1e-6))
        pred_log_rel_all = (lp_raw_all - torch.log(p_prob_sum_s[ps])).clamp(-15.0, 0.0)
        cal_raw = -F.smooth_l1_loss(pred_log_rel_all, obs_log_rel_all, beta=0.5, reduction="none").clamp(max=10.0)
        cal_all = torch.where(
            m_frag_all & (n_m_frag_s[ps] >= 1.5),
            cal_raw,
            torch.where(m_frag_all, torch.full_like(w_safe, -0.5), torch.full_like(w_safe, -5.0)),
        )
        obs_cal_cp = torch.where(q_has & (q_is_prec < 0.5), cal_all[q_idx], torch.full_like(q_w, -5.0))
        sw_s = spec_weight.detach().float().clamp(min=0.0) if spec_weight is not None else torch.ones((S,), device=dev, dtype=torch.float32)
        obs_pw_eff = torch.where(obs_valid, q_w * sw_s[q_s], torch.zeros_like(q_w))
        is_pos_s = (matching["spec_charge"].float() > 0).float()
        is_neg_s = (matching["spec_charge"].float() < 0).float()
        car_m_s = matching["spec_carrier_mass"].float()
        has_car_s = (torch.isfinite(car_m_s) & (car_m_s.abs() > 0.5)).float()
        is_mh_s = is_pos_s * (1.0 - has_car_s)
        sw_v = sw_s * sv.float()
        sw_pair_den = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, ip, sw_v).clamp(min=1e-6)
        reg_stack = torch.stack((is_pos_s, is_neg_s, is_mh_s, has_car_s), dim=-1) * sw_v[:, None]
        bag_regime = torch.zeros((n_pairs, 4), device=dev, dtype=torch.float32).index_add_(0, ip, reg_stack) / sw_pair_den[:, None]
    if bilat_v4_norm:
        m_all_b = peak_edge["peak_has"] & pv
        p_all_g = torch.where(m_all_b, torch.exp(peak_edge["peak_log_p"].clamp(-20.0, 0.0)), torch.zeros_like(w_safe))
        v4_agg = segment_pool(
            torch.stack((torch.where(m_all_b, w_safe, torch.zeros_like(w_safe)), p_all_g), dim=-1),
            ps,
            S,
            presorted=True,
        )
        obs_ws_all = v4_agg[:, 0].clamp(min=1e-6)
        p_sum_g = v4_agg[:, 1].clamp(min=1e-12)
        q_log_w_rel = torch.log((q_w / obs_ws_all[q_s]).clamp(min=1e-6))
        q_lp_rel = (q_lp - torch.log(p_sum_g[q_s])).clamp(-15.0, 0.0)
        q_res = torch.where(q_has, (q_log_w_rel - q_lp_rel).clamp(-15.0, 15.0), torch.zeros_like(q_w))
    else:
        q_res = torch.where(q_has, (q_log_w - q_lp).clamp(-15.0, 15.0), torch.zeros_like(q_w))
    peak_expl_s = scale_grad(trunk_out["peak_explained"].float(), grad_scale)
    q_expl = torch.where(q_has, peak_expl_s[q_idx], torch.zeros_like(q_w))
    q_dmz = torch.where(q_has, peak_edge["peak_dmz_ppm"][q_idx], torch.zeros_like(q_w))
    q_dmz_da = torch.where(q_has, peak_edge["peak_dmz_da"][q_idx], torch.zeros_like(q_w))
    q_car = torch.where(q_has, peak_edge["peak_carrier"][q_idx], torch.zeros_like(q_w))
    q_ek = peak_edge["peak_ek"][q_idx]
    q_ek_rel = torch.where(q_has[..., None], (q_ek - q_lp[..., None]).clamp(-15.0, 15.0) / 5.0, torch.zeros((*q_idx.shape, n_energies), device=dev, dtype=torch.float32))
    if n_energies < 4:
        q_ek_rel = F.pad(q_ek_rel, (0, 4 - n_energies))

    obs_parts = [
        (q_log_w / 5.0)[..., None],
        q_w[..., None],
        (q_mz / q_pmz).clamp(0.0, 1.2)[..., None],
        (q_nl / q_pmz).clamp(-0.1, 1.0)[..., None],
        q_is_prec[..., None],
        (q_ce / 100.0)[..., None],
        (q_lp / 10.0)[..., None],
        (q_res / 5.0)[..., None],
        q_expl[..., None],
        q_has_f[..., None],
        (q_dmz / 10.0)[..., None],
        q_car[..., None],
        q_ek_rel[..., :4],
    ]
    q_cuts_save: torch.Tensor | None = None
    if use_cut_feats:
        q_cuts = torch.where(q_has[..., None], peak_edge["peak_cuts"][q_idx], torch.zeros((*q_idx.shape, 4), device=dev, dtype=torch.float32))
        q_cuts_save = q_cuts
        obs_parts.append(q_cuts)
    obs_cut_cp = torch.where(q_has, peak_edge["peak_cuts"][q_idx, 0].detach().float(), torch.ones_like(q_w))
    obs_ppm_cp = torch.where(q_has, q_dmz.detach().float().abs().clamp(0.0, 30.0), torch.full_like(q_w, 10.0))
    rel_ppm_save: torch.Tensor | None = None
    hr_f_save: torch.Tensor | None = None
    if use_rel_ppm:
        with torch.no_grad():
            mh_all = (peak_edge["peak_has"] & pv).float()
            mw_all = w_safe * mh_all
            s_agg = segment_pool(
                torch.stack(
                    (
                        mh_all,
                        mw_all,
                        mw_all * peak_edge["peak_dmz_ppm"].detach(),
                        mw_all * peak_edge["peak_dmz_da"].detach(),
                    ),
                    dim=-1,
                ),
                ps,
                S,
                presorted=True,
            )
            qw_m = torch.where(q_has, q_w, torch.zeros_like(q_w))
            w_other = (s_agg[q_s, 1] - qw_m).clamp(min=1e-6)
            has_rel = q_has & (s_agg[q_s, 0] >= 3.0) & (w_other > 0.05)
            loo_ppm = (s_agg[q_s, 2] - qw_m * q_dmz.detach()) / w_other
            loo_da = (s_agg[q_s, 3] - qw_m * q_dmz_da.detach()) / w_other
            rel_ppm = torch.where(has_rel, (q_dmz.detach() - loo_ppm).clamp(-30.0, 30.0), torch.zeros_like(q_dmz))
            rel_da = torch.where(has_rel, (q_dmz_da.detach() - loo_da).clamp(-0.02, 0.02), torch.zeros_like(q_dmz))
            obs_ppm_cp = torch.where(has_rel, rel_ppm.abs(), obs_ppm_cp)
            hr_f = has_rel.float()
            rel_ppm_save = rel_ppm
            hr_f_save = hr_f
            rel_feat = torch.stack(
                (
                    (rel_ppm / 10.0) * hr_f,
                    torch.exp(-0.5 * (rel_ppm / 1.5).square()) * hr_f,
                    torch.exp(-0.5 * (rel_ppm / 4.0).square()) * hr_f,
                    torch.exp(-0.5 * (rel_ppm / 10.0).square()) * hr_f,
                    (rel_da / 0.005) * hr_f,
                    torch.exp(-0.5 * (rel_da / 0.0005).square()) * hr_f,
                    torch.exp(-0.5 * (rel_da / 0.002).square()) * hr_f,
                    hr_f,
                ),
                dim=-1,
            )
        obs_parts.append(rel_feat)

    o_lo1_save: torch.Tensor | None = None
    o_hi1_save: torch.Tensor | None = None
    if (need_frag_masks or use_analog) and "peak_lo_1" in peak_edge:
        with torch.no_grad():
            o_lo1_save = torch.where(q_has, peak_edge["peak_lo_1"][q_idx], torch.zeros_like(q_idx))
            o_hi1_save = torch.where(q_has, peak_edge["peak_hi_1"][q_idx], torch.zeros_like(q_idx))

    tmpl_feat: torch.Tensor | None = None
    tmpl_valid: torch.Tensor | None = None
    peak_an_save: torch.Tensor | None = None
    obs_an_scalar = torch.zeros((n_pairs, p_obs), device=dev, dtype=torch.float32)
    if use_analog:
        from casmi.models.isophys.analog import compute_analog_alignment_gpu

        if analog_inputs is not None and analog_gpu_tables is not None:
            with torch.no_grad():
                f_lo_use = o_lo1_save if o_lo1_save is not None else torch.zeros_like(q_idx)
                f_hi_use = o_hi1_save if o_hi1_save is not None else torch.zeros_like(q_idx)
                peak_an_f, tmpl_feat, tmpl_valid, obs_an_scalar = compute_analog_alignment_gpu(
                    q_mz.double(),
                    torch.where(obs_valid, q_w, torch.zeros_like(q_w)),
                    obs_valid,
                    q_is_prec,
                    q_charge,
                    q_pmz.double(),
                    q_add,
                    f_lo_use,
                    f_hi_use,
                    q_has & ((f_lo_use != 0) | (f_hi_use != 0)),
                    analog_inputs["cand_mass"],
                    analog_inputs["tmpl_ref_idx"],
                    analog_inputs["tmpl_tan"],
                    analog_inputs["tmpl_unmap_lo"],
                    analog_inputs["tmpl_unmap_hi"],
                    analog_inputs["tmpl_n_unmap"],
                    analog_gpu_tables,
                )
        else:
            peak_an_f = torch.zeros((n_pairs, p_obs, N_PEAK_ANALOG_FEAT), device=dev, dtype=torch.float32)
            tmpl_feat = torch.zeros((n_pairs, m_tmpl, N_TMPL_FEAT), device=dev, dtype=torch.float32)
            tmpl_valid = torch.zeros((n_pairs, m_tmpl), device=dev, dtype=torch.bool)
        peak_an_save = peak_an_f
        obs_parts.append(peak_an_f)

    obs_feat = torch.cat(obs_parts, dim=-1)
    obs_feat = torch.where(obs_valid[..., None], obs_feat, torch.zeros_like(obs_feat))

    unm_lp = scale_grad(trunk_out["row_unmatched_lp"].float(), grad_scale)
    m_rs = trunk_out["m_rs"].long()
    R_use = unm_lp.shape[0]
    m_pair = ip[m_rs]
    m_ok = torch.isfinite(unm_lp) & sv[m_rs]

    miss_summary: torch.Tensor | None = None
    if need_slate_v5:
        with torch.no_grad():
            exc_r = (trunk_out["row_unmatched_lp"].detach().float() - trunk_out["log_f_eff"].detach().float()[m_rs]).clamp(-15.0, 15.0)
            exc_v = torch.where(m_ok, exc_r, torch.full_like(exc_r, -1e9))
            pair_max_exc = torch.full((n_pairs,), -1e9, device=dev, dtype=torch.float32)
            pair_max_exc.scatter_reduce_(0, m_pair, exc_v, reduce="amax", include_self=True)
            pair_max_exc = torch.where(pair_max_exc > -1e8, pair_max_exc, torch.zeros_like(pair_max_exc))
            is_bright = (m_ok & (exc_r > 0.0)).float()
            pair_bright_cnt = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, m_pair, is_bright)
            miss_summary = torch.stack((pair_max_exc, torch.log1p(pair_bright_cnt)), dim=-1)

    if skip_miss_sort:
        miss_r = torch.zeros((n_pairs, m_miss), device=dev, dtype=torch.int64)
        miss_valid = torch.zeros((n_pairs, m_miss), device=dev, dtype=torch.bool)
        mr_s = torch.zeros((n_pairs, m_miss), device=dev, dtype=torch.int64)
        mr_ce = torch.zeros((n_pairs, m_miss), device=dev, dtype=torch.float32)
        miss_feat = torch.zeros((n_pairs, m_miss, 4), device=dev, dtype=torch.float32)
    else:
        m_lp_q = torch.round((-unm_lp.detach().float().clamp(-50.0, 0.0)) * 1024.0).long().clamp(0, 65535)
        if bilat_v4_norm and "row_formula" in matching:
            with torch.no_grad():
                iso_perm = trunk_out.get("iso_perm")
                R_base_m = matching["row_formula"].shape[0]
                r_base_m = (iso_perm % R_base_m) if iso_perm is not None else torch.arange(R_use, device=dev, dtype=torch.int64)
                m_form = matching["row_formula"].long()[r_base_m]
                f_max = int(batch["formula_vec"].shape[0]) + 1
                pf_key = m_pair * f_max + m_form
                pf_sort_key = torch.where(m_ok, (pf_key << 16) | m_lp_q, torch.full_like(pf_key, ((n_pairs + 1) * f_max) << 16))
                pf_ord = torch.argsort(pf_sort_key, stable=True)
                pf_sorted = pf_key[pf_ord]
                is_first_pf = torch.ones_like(m_ok)
                if R_use > 1:
                    is_first_pf[1:] = pf_sorted[1:] != pf_sorted[:-1]
                dedup_ok = torch.zeros_like(m_ok)
                dedup_ok.scatter_(0, pf_ord, is_first_pf & m_ok[pf_ord])
                m_ok = dedup_ok
        m_key = torch.where(m_ok, (m_pair << 16) | m_lp_q, torch.full_like(m_pair, (n_pairs + 1) << 16))
        m_ord = torch.argsort(m_key, stable=True)
        mp_ord = m_pair[m_ord]
        mok_ord = m_ok[m_ord]
        m_cnt = torch.zeros((n_pairs,), device=dev, dtype=torch.int64).index_add_(0, m_pair, m_ok.long())
        m_off = torch.cumsum(m_cnt, 0) - m_cnt
        r_pos = torch.arange(R_use, device=dev, dtype=torch.int64)
        m_rk = r_pos - m_off[mp_ord]
        m_slot_ok = mok_ord & (m_rk < m_miss)

        miss_sent = n_pairs * m_miss
        miss_r_buf = torch.zeros((miss_sent + 1,), device=dev, dtype=torch.int64)
        miss_v_buf = torch.zeros((miss_sent + 1,), device=dev, dtype=torch.bool)
        m_flat = torch.where(m_slot_ok, mp_ord * m_miss + m_rk.clamp(0, m_miss - 1), torch.full_like(mp_ord, miss_sent))
        miss_r_buf.scatter_(0, m_flat, m_ord)
        miss_v_buf.scatter_(0, m_flat, m_slot_ok)
        miss_r = miss_r_buf[:miss_sent].view(n_pairs, m_miss)
        miss_valid = miss_v_buf[:miss_sent].view(n_pairs, m_miss)

        mr_s = m_rs[miss_r]
        mr_lp = torch.where(miss_valid, unm_lp[miss_r].clamp(-20.0, 0.0), torch.zeros((n_pairs, m_miss), device=dev, dtype=torch.float32))
        mr_lf = scale_grad(trunk_out["log_f_eff"].float(), grad_scale)[mr_s]
        mr_exc = (mr_lp - mr_lf).clamp(-15.0, 15.0)
        mr_det = torch.sigmoid(mr_exc / 0.5)
        mr_ce = ce_hat_s[mr_s]
        miss_feat = torch.stack((mr_lp / 10.0, mr_exc / 5.0, mr_det, mr_ce / 100.0), dim=-1)
        miss_feat = torch.where(miss_valid[..., None], miss_feat, torch.zeros_like(miss_feat))

    q_w_valid = torch.where(obs_valid, q_w, torch.zeros_like(q_w))
    w_tot_pair = q_w_valid.sum(dim=1).clamp(min=1e-6)
    non_prec_w = q_w_valid * (1.0 - q_is_prec)
    w_non_prec_tot = non_prec_w.sum(dim=1).clamp(min=1e-6)
    w_matched_all = (q_w_valid * q_has_f).sum(dim=1) / w_tot_pair
    w_matched_frag = (non_prec_w * q_has_f).sum(dim=1) / w_non_prec_tot
    w_expl_frag = (non_prec_w * q_expl).sum(dim=1) / w_non_prec_tot

    if bilat_v4_norm:
        w_m_s = torch.where(m_all_b, w_safe, torch.zeros_like(w_safe))
        w_n_s = w_m_s / obs_ws_all[ps]
        p_n_s = p_all_g / p_sum_g[ps]
        m_all_f = m_all_b.float()
        s_metrics = segment_pool(
            torch.stack(
                (
                    m_all_f,
                    torch.sqrt(w_n_s.clamp(min=1e-12)) * torch.sqrt(p_n_s.clamp(min=1e-12)) * m_all_f,
                    (w_n_s - p_n_s).abs() * m_all_f,
                ),
                dim=-1,
            ),
            ps,
            S,
            presorted=True,
        )
        has_m_s = s_metrics[:, 0] > 0.5
        cos_s = s_metrics[:, 1].clamp(0.0, 1.0)
        l1_raw_s = s_metrics[:, 2].clamp(0.0, 2.0)
        l1_s = torch.where(has_m_s, l1_raw_s, torch.full_like(l1_raw_s, 2.0))
        sw_v_b = sw_s * sv.float()
        sw_den_b = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, ip, sw_v_b).clamp(min=1e-6)
        cos_matched = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, ip, cos_s * sw_v_b) / sw_den_b
        l1_matched = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(0, ip, l1_s * sw_v_b) / sw_den_b
    else:
        p_pred = torch.where(q_has, torch.exp(q_lp.clamp(-20.0, 0.0)), torch.zeros_like(q_w))
        p_sqrt = torch.where(q_has, torch.exp(0.5 * q_lp.clamp(-20.0, 0.0)), torch.zeros_like(q_w))
        p_sum_m = p_pred.sum(dim=1, keepdim=True).clamp(min=1e-6)
        w_norm = q_w_valid / w_tot_pair[:, None]
        p_norm_m = p_pred / p_sum_m
        cos_matched = (torch.sqrt(w_norm.clamp(min=1e-12)) * (p_sqrt / torch.sqrt(p_sum_m)) * q_has_f).sum(dim=1).clamp(0.0, 1.0)
        l1_matched = ((w_norm - p_norm_m).abs() * q_has_f).sum(dim=1).clamp(0.0, 2.0)
    mean_abs_dmz = (q_dmz.abs() * q_w_valid * q_has_f).sum(dim=1) / (q_w_valid * q_has_f).sum(dim=1).clamp(min=1e-6)
    mean_abs_res = (q_res.abs() * q_w_valid * q_has_f).sum(dim=1) / (q_w_valid * q_has_f).sum(dim=1).clamp(min=1e-6)
    log_scans = torch.log1p(scans_per_pair.float()) / 3.0

    summary = torch.stack(
        (
            w_matched_all,
            w_matched_frag,
            w_expl_frag,
            cos_matched,
            l1_matched,
            mean_abs_dmz / 10.0,
            mean_abs_res / 5.0,
            log_scans,
        ),
        dim=-1,
    )
    if "peak_log_odds" in trunk_out:
        peak_lo_raw = trunk_out["peak_log_odds"].detach().float()[q_idx]
        obs_u_logit = torch.where(
            q_has,
            peak_lo_raw.clamp(-15.0, 30.0),
            torch.full_like(q_w, -15.0),
        )
    else:
        peak_expl_raw = trunk_out["peak_explained"].detach().float()[q_idx]
        obs_u_logit = torch.where(
            q_has,
            torch.logit(peak_expl_raw.clamp(1e-6, 1.0 - 1e-6)).clamp(-15.0, 15.0),
            torch.full_like(q_w, -15.0),
        )
    out_pack: dict[str, torch.Tensor] = {
        "obs_feat": obs_feat,
        "obs_valid": obs_valid,
        "obs_mz": q_mz,
        "obs_pmz": q_pmz,
        "obs_charge": q_charge,
        "obs_car_mass": matching["spec_carrier_mass"].float()[q_s],
        "obs_nl": q_nl,
        "obs_scan": q_s,
        "obs_ce": q_ce,
        "obs_add": q_add,
        "obs_q_lp_raw": q_lp_raw,
        "obs_q_has": q_has,
        "obs_q_w": q_w_valid,
        "obs_q_is_prec": q_is_prec,
        "obs_u_cp": obs_u_logit,
        "obs_an_cp": obs_an_scalar,
        "obs_cal_cp": obs_cal_cp,
        "obs_ek_cp": q_ek_rel[..., :4].detach().float(),
        "obs_cut_cp": obs_cut_cp,
        "obs_ppm_cp": obs_ppm_cp,
        "obs_pw_eff": obs_pw_eff,
        "bag_regime": bag_regime,
        "miss_feat": miss_feat,
        "miss_valid": miss_valid,
        "miss_scan": mr_s,
        "miss_ce": mr_ce,
        "miss_add": batch["adduct_id"].long()[mr_s],
        "summary": summary,
        "w_matched_frag": w_matched_frag,
    }
    if tmpl_feat is not None and tmpl_valid is not None:
        out_pack["tmpl_feat"] = tmpl_feat
        out_pack["tmpl_valid"] = tmpl_valid
    if return_rich:
        with torch.no_grad():
            z_p = torch.zeros_like(q_w)
            r_ppm = (rel_ppm_save / 10.0) if rel_ppm_save is not None else z_p
            r_hr = hr_f_save if hr_f_save is not None else z_p
            c_min = q_cuts_save[..., 0] if q_cuts_save is not None else z_p
            an_u = peak_an_save[..., 0] if peak_an_save is not None else z_p
            an_s = peak_an_save[..., 5] if peak_an_save is not None else z_p
            rich_t = torch.cat(
                (
                    (q_lp_raw.detach() / 10.0)[..., None],
                    q_has_f[..., None],
                    q_ek_rel[..., :4].detach(),
                    q_car.detach()[..., None],
                    (q_dmz.detach() / 10.0)[..., None],
                    r_ppm[..., None],
                    r_hr[..., None],
                    c_min.detach()[..., None],
                    (q_res.detach() / 5.0)[..., None],
                    q_expl.detach()[..., None],
                    (obs_u_logit.detach() / 15.0)[..., None],
                    (obs_cal_cp.detach() / 5.0)[..., None],
                    (obs_an_scalar.detach() / 5.0)[..., None],
                    an_u.detach()[..., None],
                    an_s.detach()[..., None],
                ),
                dim=-1,
            )
            rich_t = torch.where(obs_valid[..., None], rich_t, torch.zeros_like(rich_t))
            out_pack["obs_rich"] = rich_t.clamp(-10.0, 10.0).to(torch.float16)
    if inst_bag is not None and n_bags is not None and n_bags > 0 and n_bags < n_pairs:
        with torch.no_grad():
            ib = inst_bag.long().clamp(0, n_bags - 1)
            pb_buf = torch.zeros((n_pairs + 1,), device=dev, dtype=torch.int64)
            dst_p_b = torch.where(sv, ip, torch.full_like(ip, n_pairs))
            pb_buf.scatter_(0, dst_p_b, ib)
            br_buf = torch.zeros((n_bags + 1,), device=dev, dtype=torch.int64)
            dst_b_p = torch.where(sv, ib, torch.full_like(ib, n_bags))
            br_buf.scatter_(0, dst_b_p, ip)
            out_pack["pair_bag"] = pb_buf[:n_pairs]
            out_pack["bag_rep"] = br_buf[:n_bags]

    if need_frag_masks and "peak_lo_1" in peak_edge:
        with torch.no_grad():
            o_lo1 = o_lo1_save if o_lo1_save is not None else torch.where(q_has, peak_edge["peak_lo_1"][q_idx], torch.zeros_like(q_idx))
            o_hi1 = o_hi1_save if o_hi1_save is not None else torch.where(q_has, peak_edge["peak_hi_1"][q_idx], torch.zeros_like(q_idx))
            o_lo2 = torch.where(q_has, peak_edge["peak_lo_2"][q_idx], torch.zeros_like(q_idx))
            o_hi2 = torch.where(q_has, peak_edge["peak_hi_2"][q_idx], torch.zeros_like(q_idx))

            iso_perm = trunk_out["iso_perm"]
            R_base = trunk_out["row_logits_k"].shape[1]
            miss_base_row = (iso_perm[miss_r] % R_base) if iso_perm is not None else miss_r
            if "row_lo_1" in trunk_out:
                m_lo1 = torch.where(miss_valid, trunk_out["row_lo_1"][miss_base_row], torch.zeros_like(miss_r))
                m_hi1 = torch.where(miss_valid, trunk_out["row_hi_1"][miss_base_row], torch.zeros_like(miss_r))
                m_lo2 = torch.where(miss_valid, trunk_out["row_lo_2"][miss_base_row], torch.zeros_like(miss_r))
                m_hi2 = torch.where(miss_valid, trunk_out["row_hi_2"][miss_base_row], torch.zeros_like(miss_r))
            else:
                miss_form = matching["row_formula"].long()[miss_base_row]
                m_lo1 = torch.where(miss_valid, trunk_out["form_lo_1"][miss_form], torch.zeros_like(miss_r))
                m_hi1 = torch.where(miss_valid, trunk_out["form_hi_1"][miss_form], torch.zeros_like(miss_r))
                m_lo2 = torch.where(miss_valid, trunk_out["form_lo_2"][miss_form], torch.zeros_like(miss_r))
                m_hi2 = torch.where(miss_valid, trunk_out["form_hi_2"][miss_form], torch.zeros_like(miss_r))

            all_lo1 = torch.cat((o_lo1, m_lo1), dim=1)
            all_hi1 = torch.cat((o_hi1, m_hi1), dim=1)
            all_lo2 = torch.cat((o_lo2, m_lo2), dim=1)
            all_hi2 = torch.cat((o_hi2, m_hi2), dim=1)
            p_in_frag = 0.5 * (_unpack_frag_mask(all_lo1, all_hi1, atom_max) + _unpack_frag_mask(all_lo2, all_hi2, atom_max))
            tok_base_has = torch.cat((q_has, miss_valid), dim=1)
            tok_has_frag = tok_base_has & (p_in_frag.sum(dim=-1) > 0.5)
            out_pack["p_in_frag"] = p_in_frag
            out_pack["tok_has_frag"] = tok_has_frag

        if atom_h is not None:
            pair_mol_buf = torch.zeros((n_pairs + 1,), device=dev, dtype=torch.int64)
            dst_p = torch.where(sv, ip, torch.full_like(ip, n_pairs))
            pair_mol_buf.scatter_(0, dst_p, batch["spec_mol"].long())
            pair_mol = pair_mol_buf[:n_pairs]
            pair_has_scan = torch.zeros((n_pairs + 1,), device=dev, dtype=torch.bool)
            pair_has_scan.scatter_(0, dst_p, sv)
            mol_tok_p = batch["mol_tok"].long()[pair_mol]
            mol_na_p = torch.where(pair_has_scan[:n_pairs], batch["mol_atoms"].long()[pair_mol], torch.zeros((n_pairs,), device=dev, dtype=torch.int64))
            a_range = torch.arange(atom_max, device=dev, dtype=torch.int64)[None, :]
            atom_valid = a_range < mol_na_p[:, None]
            atom_tok = (mol_tok_p[:, None] + 1 + a_range).clamp(0, max(atom_h.shape[0] - 1, 0))
            atom_h_sc = scale_grad(atom_h, grad_scale)
            atom_h_pair = torch.where(
                atom_valid[..., None],
                atom_h_sc[atom_tok],
                torch.zeros((n_pairs, atom_max, atom_h.shape[-1]), device=dev, dtype=atom_h_sc.dtype),
            )
            out_pack["atom_h_pair"] = atom_h_pair
            out_pack["atom_valid"] = atom_valid

    if need_scan_veto or need_slate_v5:
        with torch.no_grad():
            s_pair_key = torch.where(sv, ip, torch.full_like(ip, n_pairs))
            s_ord_v = torch.argsort(s_pair_key, stable=True)
            sp_ord_v = s_pair_key[s_ord_v]
            sp_cnt = torch.zeros((n_pairs + 1,), device=dev, dtype=torch.int64).index_add_(0, s_pair_key, torch.ones_like(s_pair_key))
            sp_off = torch.cumsum(sp_cnt, 0) - sp_cnt
            s_rank_ord = torch.arange(S, device=dev, dtype=torch.int64) - sp_off[sp_ord_v]
            scan_local = torch.zeros((S,), device=dev, dtype=torch.int64)
            scan_local.scatter_(0, s_ord_v, s_rank_ord)
            if need_scan_veto:
                obs_local = scan_local[q_s].clamp(0, MAX_SCANS_VETO - 1)
                miss_local = scan_local[mr_s].clamp(0, MAX_SCANS_VETO - 1)
                out_pack["tok_local_scan"] = torch.cat((obs_local, miss_local), dim=1)
            if need_slate_v5:
                sc_ok = sv & (scan_local < MAX_SCANS_VETO)
                sl_sent = n_pairs * MAX_SCANS_VETO
                sl_flat = torch.where(sc_ok, ip * MAX_SCANS_VETO + scan_local.clamp(0, MAX_SCANS_VETO - 1), torch.full_like(ip, sl_sent))
                sl_ll_buf = torch.zeros((sl_sent + 1,), device=dev, dtype=torch.float32)
                sl_w_buf = torch.zeros((sl_sent + 1,), device=dev, dtype=torch.float32)
                sl_ll_buf.scatter_(0, sl_flat, trunk_out["spec_ll"].detach().float())
                sl_w_buf.scatter_(0, sl_flat, torch.where(sc_ok, sw_s, torch.zeros_like(sw_s)))
                out_pack["scan_ll_cp"] = sl_ll_buf[:sl_sent].view(n_pairs, MAX_SCANS_VETO)
                out_pack["scan_w_cp"] = sl_w_buf[:sl_sent].view(n_pairs, MAX_SCANS_VETO)
                if miss_summary is not None:
                    out_pack["miss_summary"] = miss_summary

    return out_pack


class BilateralBagHead(nn.Module):
    def __init__(self, cfg: IsoPhysConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.bilat_d
        h = cfg.bilat_heads
        obs_in_dim = (
            N_OBS_FEAT
            + (N_OBS_CUT_FEAT if cfg.bilat_cut_feats else 0)
            + (N_REL_PPM_FEAT if cfg.bilat_rel_ppm else 0)
            + (N_PEAK_ANALOG_FEAT if cfg.bilat_analog else 0)
        )
        self.obs_in = nn.Sequential(nn.Linear(obs_in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.miss_in = nn.Sequential(nn.Linear(N_MISS_FEAT, d), nn.GELU(), nn.Linear(d, d))
        if cfg.bilat_analog:
            self.tmpl_in: nn.Module | None = nn.Sequential(nn.Linear(N_TMPL_FEAT, d), nn.GELU(), nn.Linear(d, d))
        else:
            self.tmpl_in = None
        self.add_emb = nn.Embedding(cfg.n_adducts + 1, d)
        self.type_emb = nn.Embedding(3 if cfg.bilat_analog else 2, d)
        self.rope = MassRoPEPhase(h, d // h)
        if cfg.bilat_v3_pair_bias:
            self.pair_bias = nn.Sequential(nn.Linear(N_V3_PAIR_BIAS_FEAT, 48), nn.SiLU(), nn.Linear(48, h))
            self.register_buffer("nl_masses", torch.tensor(CANONICAL_NL_MASSES, dtype=torch.float32), persistent=False)
        else:
            self.pair_bias = nn.Sequential(nn.Linear(N_PAIR_BIAS_FEAT, 32), nn.SiLU(), nn.Linear(32, h))
        nn.init.zeros_(self.pair_bias[-1].weight)
        nn.init.zeros_(self.pair_bias[-1].bias)
        self.layers = nn.ModuleList(
            _BilateralBlock(
                d,
                h,
                cfg.bilat_ffn_mult,
                cfg.bilat_dropout,
                attn_gate=cfg.bilat_attn_gate,
                x0_resid=cfg.bilat_x0_resid,
            )
            for _ in range(cfg.bilat_layers)
        )
        if cfg.bilat_peak_atom:
            self.atom_proj: nn.Module | None = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, d))
            n_cross = max(1, cfg.bilat_layers - 1)
            self.cross_layers: nn.ModuleList | None = nn.ModuleList(
                _PeakAtomCrossBlock(d, h, cfg.bilat_ffn_mult, cfg.bilat_dropout) for _ in range(n_cross)
            )
        else:
            self.atom_proj = None
            self.cross_layers = None
        self.ln = nn.LayerNorm(d)
        self.pool_q = nn.Linear(d, 4)
        if cfg.bilat_scan_veto:
            self.scan_veto_proj: nn.Linear | None = nn.Linear(d, 4)
        else:
            self.scan_veto_proj = None
        head_in = 4 * d + N_BAG_SUMMARY + (N_SCAN_VETO_FEAT if cfg.bilat_scan_veto else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.bilat_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bilat_scale.scalar = True

    def forward(
        self,
        packed: dict[str, torch.Tensor],
        *,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        obs_f = packed["obs_feat"]
        obs_v = packed["obs_valid"]
        miss_f = packed["miss_feat"]
        miss_v = packed["miss_valid"]
        B, P_orig = obs_v.shape
        M = miss_v.shape[1]
        dev = obs_f.device

        p_eff = P_orig
        if (not self.training) and (not torch.is_grad_enabled()) and P_orig > 1:
            nz_p = torch.nonzero(obs_v.any(dim=0), as_tuple=False)
            p_eff = int(nz_p[-1].item()) + 1 if nz_p.numel() > 0 else 1
        if p_eff < P_orig:
            obs_f = obs_f[:, :p_eff]
            obs_v = obs_v[:, :p_eff]
            obs_add_in = packed["obs_add"][:, :p_eff]
            obs_mz_in = packed["obs_mz"][:, :p_eff]
            obs_pmz_in = packed["obs_pmz"][:, :p_eff]
            obs_charge_in = packed["obs_charge"][:, :p_eff]
            obs_nl_in = packed["obs_nl"][:, :p_eff]
            obs_scan_in = packed["obs_scan"][:, :p_eff]
            obs_ce_in = packed["obs_ce"][:, :p_eff]
            obs_car_in = packed["obs_car_mass"][:, :p_eff] if "obs_car_mass" in packed else None
            obs_prec_in = packed["obs_q_is_prec"][:, :p_eff] if "obs_q_is_prec" in packed else None
        else:
            obs_add_in = packed["obs_add"]
            obs_mz_in = packed["obs_mz"]
            obs_pmz_in = packed["obs_pmz"]
            obs_charge_in = packed["obs_charge"]
            obs_nl_in = packed["obs_nl"]
            obs_scan_in = packed["obs_scan"]
            obs_ce_in = packed["obs_ce"]
            obs_car_in = packed["obs_car_mass"] if "obs_car_mass" in packed else None
            obs_prec_in = packed["obs_q_is_prec"] if "obs_q_is_prec" in packed else None
        P = p_eff

        unk = self.add_emb.num_embeddings - 1
        obs_add = torch.where((obs_add_in >= 0) & (obs_add_in < self.add_emb.num_embeddings), obs_add_in, unk)
        miss_add = torch.where((packed["miss_add"] >= 0) & (packed["miss_add"] < self.add_emb.num_embeddings), packed["miss_add"], unk)

        act = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else obs_f.dtype
        x_obs = self.obs_in(obs_f) + self.add_emb(obs_add).to(act) + self.type_emb.weight[0].to(act)
        x_miss = self.miss_in(miss_f) + self.add_emb(miss_add).to(act) + self.type_emb.weight[1].to(act)

        has_tmpl = self.tmpl_in is not None
        if has_tmpl:
            assert self.tmpl_in is not None
            T = int(self.cfg.bilat_m_tmpl)
            if "tmpl_feat" in packed and "tmpl_valid" in packed:
                tmpl_f = packed["tmpl_feat"]
                tmpl_v = packed["tmpl_valid"]
            else:
                tmpl_f = torch.zeros((B, T, N_TMPL_FEAT), device=dev, dtype=obs_f.dtype)
                tmpl_v = torch.zeros((B, T), device=dev, dtype=torch.bool)
            x_tmpl = (self.tmpl_in(tmpl_f) + self.type_emb.weight[2].to(act)) * tmpl_v[..., None].to(x_obs.dtype)
            x = torch.cat((x_obs, x_miss, x_tmpl), dim=1)
            valid = torch.cat((obs_v, miss_v, tmpl_v), dim=1)
        else:
            T = 0
            x = torch.cat((x_obs, x_miss), dim=1)
            valid = torch.cat((obs_v, miss_v), dim=1)
        L = P + M + T
        x0 = x

        mz_all = torch.cat((obs_mz_in, torch.zeros((B, M + T), device=dev, dtype=torch.float32)), dim=1)
        is_obs_tok = torch.cat((obs_v, torch.zeros((B, M + T), device=dev, dtype=torch.bool)), dim=1)
        is_miss_tok = torch.cat(
            (
                torch.zeros((B, P), device=dev, dtype=torch.bool),
                miss_v,
                torch.zeros((B, T), device=dev, dtype=torch.bool),
            ),
            dim=1,
        )
        is_sm_tok = torch.cat((obs_v, miss_v, torch.zeros((B, T), device=dev, dtype=torch.bool)), dim=1)
        cos, sin = self.rope(mz_all, is_obs_tok)

        with torch.no_grad():
            if T > 0:
                z_ti = torch.full((B, T), -1, device=dev, dtype=obs_scan_in.dtype)
                z_tf = torch.zeros((B, T), device=dev, dtype=torch.float32)
                scan_all = torch.cat((obs_scan_in, packed["miss_scan"], z_ti), dim=1)
                ce_all = torch.cat((obs_ce_in, packed["miss_ce"], z_tf), dim=1)
                add_all = torch.cat((obs_add, miss_add, torch.full((B, T), unk, device=dev, dtype=obs_add.dtype)), dim=1)
            else:
                scan_all = torch.cat((obs_scan_in, packed["miss_scan"]), dim=1)
                ce_all = torch.cat((obs_ce_in, packed["miss_ce"]), dim=1)
                add_all = torch.cat((obs_add, miss_add), dim=1)
            nl_all = torch.cat((obs_nl_in, torch.zeros((B, M + T), device=dev, dtype=torch.float32)), dim=1)
            both_obs = is_obs_tok[:, :, None] & is_obs_tok[:, None, :]
            both_sm = is_sm_tok[:, :, None] & is_sm_tok[:, None, :]
            same_scan = both_sm & (scan_all[:, :, None] == scan_all[:, None, :])
            diff_scan = both_sm & (~same_scan)
            tol = torch.maximum(30e-6 * torch.maximum(mz_all[:, :, None], mz_all[:, None, :]), torch.tensor(0.005, device=dev))
            same_ion = both_obs & diff_scan & ((mz_all[:, :, None] - mz_all[:, None, :]).abs() <= tol)
            same_nl = both_obs & diff_scan & ((nl_all[:, :, None] - nl_all[:, None, :]).abs() <= tol)
            same_add = both_sm & (add_all[:, :, None] == add_all[:, None, :])
            dce = torch.where(both_sm, (ce_all[:, :, None] - ce_all[:, None, :]).clamp(-100.0, 100.0) / 50.0, torch.zeros((B, L, L), device=dev, dtype=torch.float32))
            pair_f = torch.stack(
                (
                    same_scan.float(),
                    same_ion.float(),
                    same_nl.float(),
                    same_add.float(),
                    dce,
                    dce.abs(),
                    is_miss_tok[:, :, None].expand(B, L, L).float(),
                    is_miss_tok[:, None, :].expand(B, L, L).float(),
                ),
                dim=-1,
            )
            use_bag_dedup = False
            nl_rbf_src: torch.Tensor | None = None
            both_obs_p = obs_v[:, :, None] & obs_v[:, None, :]
            if self.cfg.bilat_v3_pair_bias:
                if "pair_bag" in packed and "bag_rep" in packed and packed["bag_rep"].shape[0] < B:
                    use_bag_dedup = True
                    bag_rep = packed["bag_rep"]
                    pair_bag = packed["pair_bag"]
                    rep_mz = obs_mz_in[bag_rep]
                    rep_v = obs_v[bag_rep]
                    dmz_rep = (rep_mz[:, :, None] - rep_mz[:, None, :]).abs()
                    nl_rbf_src = (
                        torch.exp(-0.5 * ((dmz_rep[..., None] - self.nl_masses[None, None, None, :]) / 0.012).square())
                        * (rep_v[:, :, None] & rep_v[:, None, :])[..., None].float()
                    ).to(x.dtype)
                else:
                    obs_mz_p = obs_mz_in
                    dmz_p = (obs_mz_p[:, :, None] - obs_mz_p[:, None, :]).abs()
                    nl_rbf_src = (
                        torch.exp(-0.5 * ((dmz_p[..., None] - self.nl_masses[None, None, None, :]) / 0.012).square())
                        * both_obs_p[..., None].float()
                    ).to(x.dtype)

                obs_mz_p = obs_mz_in
                comp_target_p = obs_pmz_in + obs_charge_in * float(M_H)
                comp_err_p = (obs_mz_p[:, :, None] + obs_mz_p[:, None, :] - comp_target_p[:, :, None]) / 0.015
                comp_g1 = torch.exp(-0.5 * comp_err_p.square())
                if obs_car_in is not None:
                    car_p = obs_car_in
                    has_car_p = torch.isfinite(car_p) & (car_p.abs() > 0.5)
                    safe_car_p = torch.where(has_car_p, car_p, torch.zeros_like(car_p))
                    comp_target2 = obs_pmz_in - safe_car_p + 2.0 * obs_charge_in * float(M_H)
                    comp_err2 = (obs_mz_p[:, :, None] + obs_mz_p[:, None, :] - comp_target2[:, :, None]) / 0.015
                    comp_g2 = torch.exp(-0.5 * comp_err2.square()) * has_car_p[:, :, None].float()
                    comp_g = torch.maximum(comp_g1, comp_g2)
                else:
                    comp_g = comp_g1
                off_diag_p = ~torch.eye(P, device=dev, dtype=torch.bool)[None, :, :]
                same_scan_p = same_scan[:, :P, :P]
                is_comp_p = (comp_g * (both_obs_p & same_scan_p & off_diag_p).float()).to(x.dtype)
                is_comp = F.pad(is_comp_p, (0, M + T, 0, M + T)) if (M + T) > 0 else is_comp_p

                if "p_in_frag" in packed and "tok_has_frag" in packed:
                    p_f = packed["p_in_frag"].float()
                    h_f = packed["tok_has_frag"]
                    if p_eff < P_orig:
                        p_f = torch.cat((p_f[:, :p_eff], p_f[:, P_orig:]), dim=1)
                        h_f = torch.cat((h_f[:, :p_eff], h_f[:, P_orig:]), dim=1)
                    if T > 0:
                        p_f = F.pad(p_f, (0, 0, 0, T))
                        h_f = F.pad(h_f, (0, T), value=False)
                    ov = torch.bmm(p_f, p_f.transpose(1, 2))
                    sz = p_f.sum(dim=-1).clamp(min=1.0)
                    both_hf = (h_f[:, :, None] & h_f[:, None, :]).float()
                    j_in_i = ((ov / sz[:, None, :]).clamp(0.0, 1.0) * both_hf).to(x.dtype)
                    i_in_j = ((ov / sz[:, :, None]).clamp(0.0, 1.0) * both_hf).to(x.dtype)
                    disjoint = ((ov < 0.5).float() * both_hf).to(x.dtype)
                else:
                    z_ll = torch.zeros((B, L, L), device=dev, dtype=x.dtype)
                    j_in_i, i_in_j, disjoint = z_ll, z_ll, z_ll

                pair_f = torch.cat(
                    (
                        pair_f.to(x.dtype),
                        is_comp[..., None],
                        j_in_i[..., None],
                        i_in_j[..., None],
                        disjoint[..., None],
                    ),
                    dim=-1,
                )

        use_ckpt = bool(self.cfg.bilat_checkpoint and self.training and torch.is_grad_enabled())
        if self.cfg.bilat_v3_pair_bias:
            assert nl_rbf_src is not None
            def _run_v3_pair_bias(pf_rest: torch.Tensor, nl_src: torch.Tensor) -> torch.Tensor:
                w0 = self.pair_bias[0].weight
                b0 = self.pair_bias[0].bias
                w_rest = torch.cat((w0[:, :8], w0[:, 40:]), dim=1)
                w_nl = w0[:, 8:40]
                h_rest = F.linear(pf_rest, w_rest, b0)
                h_nl_src = F.linear(nl_src, w_nl)
                if use_bag_dedup:
                    h_nl = h_nl_src[pair_bag] * both_obs_p[..., None].to(h_nl_src.dtype)
                else:
                    h_nl = h_nl_src
                h_pair = h_rest + (F.pad(h_nl, (0, 0, 0, M + T, 0, M + T)) if (M + T) > 0 else h_nl)
                return self.pair_bias[2](self.pair_bias[1](h_pair)).permute(0, 3, 1, 2)
            if use_ckpt:
                bias = rematerialize(
                    _run_v3_pair_bias,
                    pair_f.to(x.dtype),
                    nl_rbf_src,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            elif (not self.training) and (not torch.is_grad_enabled()) and B > 8:
                w0 = self.pair_bias[0].weight
                b0 = self.pair_bias[0].bias
                w_rest = torch.cat((w0[:, :8], w0[:, 40:]), dim=1)
                w_nl = w0[:, 8:40]
                h_nl_src = F.linear(nl_rbf_src, w_nl)
                pf_cast = pair_f.to(x.dtype)
                bias = torch.empty((B, self.cfg.bilat_heads, L, L), device=dev, dtype=x.dtype)
                for b0_i in range(0, B, 8):
                    b1_i = min(b0_i + 8, B)
                    h_b = F.linear(pf_cast[b0_i:b1_i], w_rest, b0)
                    if use_bag_dedup:
                        h_nl_b = h_nl_src[pair_bag[b0_i:b1_i]] * both_obs_p[b0_i:b1_i, ..., None].to(h_nl_src.dtype)
                    else:
                        h_nl_b = h_nl_src[b0_i:b1_i]
                    h_b[:, :P, :P].add_(h_nl_b)
                    h_b = self.pair_bias[1](h_b)
                    bias[b0_i:b1_i] = self.pair_bias[2](h_b).permute(0, 3, 1, 2)
                    del h_b, h_nl_b
                del h_nl_src, pf_cast
            else:
                bias = _run_v3_pair_bias(pair_f.to(x.dtype), nl_rbf_src)
        else:
            if use_ckpt:
                bias = rematerialize(
                    lambda pf: self.pair_bias(pf).permute(0, 3, 1, 2),
                    pair_f.to(x.dtype),
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                bias = self.pair_bias(pair_f.to(x.dtype)).permute(0, 3, 1, 2)
        key_ok = valid[:, None, None, :]
        diag_eye = torch.eye(L, device=dev, dtype=torch.bool)[None, None, :, :]
        attn_bias = torch.where(key_ok | diag_eye, bias, torch.full_like(bias, -1e4)).contiguous()

        atom_kv = None
        if self.atom_proj is not None and self.cross_layers is not None and "atom_h_pair" in packed:
            atom_kv = self.atom_proj(packed["atom_h_pair"].to(x.dtype))
            atom_valid = packed["atom_valid"]
            p_in_frag = packed["p_in_frag"]
            tok_has_frag = packed["tok_has_frag"]
            if p_eff < P_orig:
                p_in_frag = torch.cat((p_in_frag[:, :p_eff], p_in_frag[:, P_orig:]), dim=1)
                tok_has_frag = torch.cat((tok_has_frag[:, :p_eff], tok_has_frag[:, P_orig:]), dim=1)
            if T > 0:
                p_in_frag = F.pad(p_in_frag, (0, 0, 0, T))
                tok_has_frag = F.pad(tok_has_frag, (0, T), value=False)
            assert obs_prec_in is not None
            obs_non_prec = obs_v & (obs_prec_in < 0.5)
            tok_free_ok = torch.cat((obs_non_prec, torch.zeros((B, M + T), device=dev, dtype=torch.bool)), dim=1)

        for idx_l, layer in enumerate(self.layers):
            if use_ckpt:
                x = rematerialize(
                    lambda t, ab, c, s, x_0, _l=layer: _l(t, ab, c, s, x_0),
                    x,
                    attn_bias,
                    cos,
                    sin,
                    x0,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                x = layer(x, attn_bias, cos, sin, x0)
            if atom_kv is not None and self.cross_layers is not None and idx_l < len(self.cross_layers):
                cl = self.cross_layers[idx_l]
                if use_ckpt:
                    x = rematerialize(
                        lambda t, akv, av, pif, thf, tfo, _c=cl: _c(t, akv, av, pif, thf, tfo),
                        x,
                        atom_kv,
                        atom_valid,
                        p_in_frag,
                        tok_has_frag,
                        tok_free_ok,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    x = cl(x, atom_kv, atom_valid, p_in_frag, tok_has_frag, tok_free_ok)
        x = self.ln(x)

        with torch.autocast(dev.type, enabled=False):
            xf = x.float()
            att = self.pool_q(xf).masked_fill(~valid[:, :, None], -1e9)
            w_att = F.softmax(att, dim=1)
            w_att = torch.where(valid.any(dim=1)[:, None, None], w_att, torch.zeros_like(w_att))
            pooled = torch.einsum("blh,bld->bhd", w_att, xf).reshape(B, -1)
            head_parts = [pooled, packed["summary"].float()]
            if self.scan_veto_proj is not None and "tok_local_scan" in packed:
                sc_tok = self.scan_veto_proj(xf[:, : P + M])
                ls = packed["tok_local_scan"].long()
                if p_eff < P_orig:
                    ls = torch.cat((ls[:, :p_eff], ls[:, P_orig:]), dim=1)
                sm_valid = is_sm_tok[:, : P + M]
                oh = F.one_hot(ls, num_classes=MAX_SCANS_VETO).float() * sm_valid[..., None].float()
                sc_cnt = oh.sum(dim=1)
                sc_active = sc_cnt > 0.5
                sc_mean = torch.einsum("bls,blc->bsc", oh, sc_tok) / sc_cnt.clamp(min=1.0)[..., None]
                act_cnt = sc_active.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                s_mean = (sc_mean * sc_active[..., None].float()).sum(dim=1) / act_cnt
                s_max = sc_mean.masked_fill(~sc_active[..., None], -1e9).amax(dim=1)
                s_max = torch.where(sc_active.any(dim=1)[:, None], s_max, torch.zeros_like(s_max))
                neg_s = (-sc_mean / 0.5).masked_fill(~sc_active[..., None], -1e9)
                lse_neg = torch.logsumexp(neg_s, dim=1) - torch.log(act_cnt)
                s_softmin = -0.5 * lse_neg
                s_softmin = torch.where(sc_active.any(dim=1)[:, None], s_softmin, torch.zeros_like(s_softmin))
                head_parts.append(torch.cat((s_mean, s_softmin, s_max), dim=-1))
            raw = self.head(torch.cat(head_parts, dim=-1)).squeeze(-1)
            w_frag = packed["w_matched_frag"].float()
            gate = torch.sigmoid((w_frag - self.cfg.bilat_gate_center) / self.cfg.bilat_gate_width) * (w_frag > 1e-4).float()
            if self.cfg.bilat_nonneg_gate and self.cfg.bilat_bound > 0.0:
                b_val = float(self.cfg.bilat_bound)
                s_val = self.bilat_scale.float().abs()
                raw_sc = s_val * (b_val * torch.tanh(raw / b_val))
                out_sc = (0.5 * (raw_sc + s_val * b_val)) * gate
            else:
                if self.cfg.bilat_bound > 0.0:
                    b_val = float(self.cfg.bilat_bound)
                    raw = b_val * torch.tanh(raw / b_val)
                raw_sc = self.bilat_scale.float() * raw
                out_sc = raw_sc * gate
            if return_raw:
                return out_sc, raw_sc
            return out_sc
