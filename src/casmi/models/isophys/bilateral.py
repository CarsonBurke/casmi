from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.kernels.gather import gather, segment_amax, segment_pool
from casmi.nn.transformer import ReLU2

N_OBS_FEAT = 16
N_OBS_CUT_FEAT = 4
N_MISS_FEAT = 4
N_PAIR_BIAS_FEAT = 8
N_BAG_SUMMARY = 8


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
    def __init__(self, d: int, n_heads: int, ffn_mult: int, dropout: float):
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
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (hd,)).to(v.dtype)
        k = F.rms_norm(k, (hd,)).to(v.dtype)
        q = _apply_mass_rope(q, cos, sin)
        k = _apply_mass_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(v.dtype))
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


def extract_peak_edge_features(
    trunk_out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    n_items: int,
    lane_carrier: torch.Tensor,
    grad_scale: float = 0.1,
) -> dict[str, torch.Tensor]:
    dev = batch["peak_w"].device
    Q = batch["peak_w"].shape[0]
    ep = trunk_out["ep"].long()
    ei = trunk_out["ei"].long()
    dm = trunk_out["dm"].float()
    emz = trunk_out["emz"].float()
    n_edges = trunk_out["edges"]
    E = ep.shape[0]

    log_p_use = scale_grad(trunk_out["log_p_use"].float(), grad_scale)
    row_logits_k = scale_grad(trunk_out["row_logits_k"].float(), grad_scale)
    norm_k_bias = scale_grad(trunk_out["norm_k_bias"].float(), grad_scale)
    iso_perm = trunk_out["iso_perm"]
    K_e, R_base, _ = row_logits_k.shape
    R_use = log_p_use.shape[0]

    valid_e = torch.arange(E, device=dev, dtype=torch.int64) < n_edges.long()
    ep_safe = torch.where(valid_e, ep.clamp(0, max(Q - 1, 0)), torch.zeros_like(ep))
    ei_safe = torch.where(valid_e, ei.clamp(0, max(R_use * n_items - 1, 0)), torch.zeros_like(ei))

    edge_lp = log_p_use.reshape(-1)[ei_safe]
    edge_lp_m = torch.where(valid_e & torch.isfinite(edge_lp), edge_lp, torch.full_like(edge_lp, -torch.inf))

    peak_max_lp = segment_amax(edge_lp_m, ep_safe, Q)
    peak_has = torch.isfinite(peak_max_lp) & trunk_out["peak_matched"].bool()
    safe_max = torch.where(peak_has, peak_max_lp, torch.zeros_like(peak_max_lp))
    shifted = torch.where(valid_e & torch.isfinite(edge_lp_m), edge_lp_m - safe_max[ep_safe], torch.full_like(edge_lp_m, -100.0))
    ew = torch.where(valid_e & torch.isfinite(edge_lp_m), torch.exp(shifted.clamp(max=0.0)), torch.zeros_like(edge_lp_m))
    ew_sum = segment_pool(ew[:, None], ep_safe, Q, presorted=False)[:, 0].clamp(min=1e-12)
    peak_log_p = torch.where(peak_has, torch.log(ew_sum) + safe_max, torch.full_like(safe_max, -20.0))

    q_e = ew / ew_sum[ep_safe]
    dmz_ppm_e = (dm / emz.clamp(min=50.0) * 1e6).clamp(-30.0, 30.0)
    edge_row = ei_safe // n_items
    edge_col = ei_safe % n_items
    base_row = (iso_perm[edge_row] % R_base) if iso_perm is not None else edge_row
    car_e = lane_carrier[edge_col]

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
            (q_e * car_e)[:, None],
            (q_e * c_exp)[:, None],
            (q_e * c1)[:, None],
            (q_e * c2)[:, None],
            (q_e * c3)[:, None],
            q_e[:, None] * ek_fin,
        ),
        dim=-1,
    )
    agg = segment_pool(weighted, ep_safe, Q, presorted=False)
    peak_dmz_ppm = torch.where(peak_has, agg[:, 0], torch.zeros_like(agg[:, 0]))
    peak_carrier = torch.where(peak_has, agg[:, 1], torch.zeros_like(agg[:, 1]))
    peak_cuts = torch.where(peak_has[:, None], agg[:, 2:6], torch.zeros((Q, 4), device=dev, dtype=torch.float32))
    peak_ek = torch.where(peak_has[:, None], agg[:, 6 : 6 + K_e], torch.full((Q, K_e), -20.0, device=dev, dtype=torch.float32))
    return {
        "peak_log_p": peak_log_p,
        "peak_dmz_ppm": peak_dmz_ppm,
        "peak_carrier": peak_carrier,
        "peak_cuts": peak_cuts,
        "peak_ek": peak_ek,
        "peak_has": peak_has,
    }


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
    pmz_p = pmz_s[ps]
    pv = sv[ps] & (w_safe > 0.0)
    p_pair = ip[ps]

    scans_per_pair = torch.zeros((n_pairs,), device=dev, dtype=torch.int64).index_add_(0, ip, sv.long()).clamp(min=1)
    scan_quota = torch.div(p_obs + scans_per_pair[ip] - 1, scans_per_pair[ip], rounding_mode="floor").clamp(min=1, max=p_obs)

    s_key = torch.where(pv, ps.double() * 10.0 + (1.0 - w_safe.double().clamp(0.0, 1.0)), float(S + 1) * 10.0)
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

    p_stride = float(p_obs + 2)
    p_key = torch.where(
        keep_q,
        p_pair.double() * p_stride + rk_q.double() + (1.0 - w_safe.double().clamp(0.0, 1.0)),
        float(n_pairs + 1) * p_stride,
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

    q_has = peak_edge["peak_has"][q_idx] & obs_valid
    q_has_f = q_has.float()
    q_lp = torch.where(q_has, peak_edge["peak_log_p"][q_idx].clamp(-20.0, 0.0), torch.zeros_like(q_w))
    q_res = torch.where(q_has, (q_log_w - q_lp).clamp(-15.0, 15.0), torch.zeros_like(q_w))
    peak_expl_s = scale_grad(trunk_out["peak_explained"].float(), grad_scale)
    q_expl = torch.where(q_has, peak_expl_s[q_idx], torch.zeros_like(q_w))
    q_dmz = torch.where(q_has, peak_edge["peak_dmz_ppm"][q_idx], torch.zeros_like(q_w))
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
    if use_cut_feats:
        q_cuts = torch.where(q_has[..., None], peak_edge["peak_cuts"][q_idx], torch.zeros((*q_idx.shape, 4), device=dev, dtype=torch.float32))
        obs_parts.append(q_cuts)
    obs_feat = torch.cat(obs_parts, dim=-1)
    obs_feat = torch.where(obs_valid[..., None], obs_feat, torch.zeros_like(obs_feat))

    unm_lp = scale_grad(trunk_out["row_unmatched_lp"].float(), grad_scale)
    m_rs = trunk_out["m_rs"].long()
    R_use = unm_lp.shape[0]
    m_pair = ip[m_rs]
    m_ok = torch.isfinite(unm_lp) & sv[m_rs]
    m_key = torch.where(m_ok, m_pair.double() * 100.0 - unm_lp.double().clamp(-50.0, 0.0), float(n_pairs + 1) * 100.0)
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

    p_pred = torch.where(q_has, torch.exp(q_lp.clamp(-20.0, 0.0)), torch.zeros_like(q_w))
    w_norm = q_w_valid / w_tot_pair[:, None]
    p_norm_m = p_pred / p_pred.sum(dim=1, keepdim=True).clamp(min=1e-6)
    cos_matched = (torch.sqrt((w_norm * p_norm_m).clamp(min=1e-12)) * q_has_f).sum(dim=1).clamp(0.0, 1.0)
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
    return {
        "obs_feat": obs_feat,
        "obs_valid": obs_valid,
        "obs_mz": q_mz,
        "obs_nl": q_nl,
        "obs_scan": q_s,
        "obs_ce": q_ce,
        "obs_add": q_add,
        "miss_feat": miss_feat,
        "miss_valid": miss_valid,
        "miss_scan": mr_s,
        "miss_ce": mr_ce,
        "miss_add": batch["adduct_id"].long()[mr_s],
        "summary": summary,
        "w_matched_frag": w_matched_frag,
    }


class BilateralBagHead(nn.Module):
    def __init__(self, cfg: IsoPhysConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.bilat_d
        h = cfg.bilat_heads
        obs_in_dim = N_OBS_FEAT + (N_OBS_CUT_FEAT if cfg.bilat_cut_feats else 0)
        self.obs_in = nn.Sequential(nn.Linear(obs_in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.miss_in = nn.Sequential(nn.Linear(N_MISS_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.add_emb = nn.Embedding(cfg.n_adducts + 1, d)
        self.type_emb = nn.Embedding(2, d)
        self.rope = MassRoPEPhase(h, d // h)
        self.pair_bias = nn.Sequential(nn.Linear(N_PAIR_BIAS_FEAT, 32), nn.SiLU(), nn.Linear(32, h))
        nn.init.zeros_(self.pair_bias[-1].weight)
        nn.init.zeros_(self.pair_bias[-1].bias)
        self.layers = nn.ModuleList(
            _BilateralBlock(d, h, cfg.bilat_ffn_mult, cfg.bilat_dropout) for _ in range(cfg.bilat_layers)
        )
        self.ln = nn.LayerNorm(d)
        self.pool_q = nn.Linear(d, 4)
        self.head = nn.Sequential(
            nn.Linear(4 * d + N_BAG_SUMMARY, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.bilat_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bilat_scale.scalar = True

    def forward(self, packed: dict[str, torch.Tensor]) -> torch.Tensor:
        obs_f = packed["obs_feat"]
        obs_v = packed["obs_valid"]
        miss_f = packed["miss_feat"]
        miss_v = packed["miss_valid"]
        B, P = obs_v.shape
        M = miss_v.shape[1]
        L = P + M
        dev = obs_f.device

        unk = self.add_emb.num_embeddings - 1
        obs_add = torch.where((packed["obs_add"] >= 0) & (packed["obs_add"] < self.add_emb.num_embeddings), packed["obs_add"], unk)
        miss_add = torch.where((packed["miss_add"] >= 0) & (packed["miss_add"] < self.add_emb.num_embeddings), packed["miss_add"], unk)

        x_obs = self.obs_in(obs_f) + self.add_emb(obs_add) + self.type_emb.weight[0]
        x_miss = self.miss_in(miss_f) + self.add_emb(miss_add) + self.type_emb.weight[1]
        x = torch.cat((x_obs, x_miss), dim=1)
        valid = torch.cat((obs_v, miss_v), dim=1)

        mz_all = torch.cat((packed["obs_mz"], torch.zeros((B, M), device=dev, dtype=torch.float32)), dim=1)
        is_obs_tok = torch.cat((obs_v, torch.zeros((B, M), device=dev, dtype=torch.bool)), dim=1)
        cos, sin = self.rope(mz_all, is_obs_tok)

        with torch.no_grad():
            scan_all = torch.cat((packed["obs_scan"], packed["miss_scan"]), dim=1)
            ce_all = torch.cat((packed["obs_ce"], packed["miss_ce"]), dim=1)
            add_all = torch.cat((obs_add, miss_add), dim=1)
            nl_all = torch.cat((packed["obs_nl"], torch.zeros((B, M), device=dev, dtype=torch.float32)), dim=1)
            both_obs = is_obs_tok[:, :, None] & is_obs_tok[:, None, :]
            same_scan = (scan_all[:, :, None] == scan_all[:, None, :])
            diff_scan = ~same_scan
            tol = torch.maximum(30e-6 * torch.maximum(mz_all[:, :, None], mz_all[:, None, :]), torch.tensor(0.005, device=dev))
            same_ion = both_obs & diff_scan & ((mz_all[:, :, None] - mz_all[:, None, :]).abs() <= tol)
            same_nl = both_obs & diff_scan & ((nl_all[:, :, None] - nl_all[:, None, :]).abs() <= tol)
            same_add = (add_all[:, :, None] == add_all[:, None, :])
            dce = (ce_all[:, :, None] - ce_all[:, None, :]).clamp(-100.0, 100.0) / 50.0
            is_miss_t = (~is_obs_tok) & valid
            pair_f = torch.stack(
                (
                    same_scan.float(),
                    same_ion.float(),
                    same_nl.float(),
                    same_add.float(),
                    dce,
                    dce.abs(),
                    is_miss_t[:, :, None].expand(B, L, L).float(),
                    is_miss_t[:, None, :].expand(B, L, L).float(),
                ),
                dim=-1,
            )

        bias = self.pair_bias(pair_f.to(x.dtype)).permute(0, 3, 1, 2)
        key_ok = valid[:, None, None, :]
        diag_eye = torch.eye(L, device=dev, dtype=torch.bool)[None, None, :, :]
        attn_bias = torch.where(key_ok | diag_eye, bias, torch.full_like(bias, -1e4))

        for layer in self.layers:
            x = layer(x, attn_bias, cos, sin)
        x = self.ln(x)

        with torch.autocast(dev.type, enabled=False):
            xf = x.float()
            att = self.pool_q(xf).masked_fill(~valid[:, :, None], -1e9)
            w_att = F.softmax(att, dim=1)
            w_att = torch.where(valid.any(dim=1)[:, None, None], w_att, torch.zeros_like(w_att))
            pooled = torch.einsum("blh,bld->bhd", w_att, xf).reshape(B, -1)
            raw = self.head(torch.cat((pooled, packed["summary"].float()), dim=-1)).squeeze(-1)
            if self.cfg.bilat_bound > 0.0:
                b_val = float(self.cfg.bilat_bound)
                raw = b_val * torch.tanh(raw / b_val)
            w_frag = packed["w_matched_frag"].float()
            gate = torch.sigmoid((w_frag - self.cfg.bilat_gate_center) / self.cfg.bilat_gate_width) * (w_frag > 1e-4).float()
            return self.bilat_scale.float() * raw * gate
