from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

S2V6_SCHEMA = "casmi.s2v6.v3"
S2V6_SHARD_SCHEMA = "casmi.s2v6.shard.v3"

D_BAG_SCALAR = 14
D_BAG_BANKS = 7
D_BAG_PHYS = 50
D_ISO_SCALAR = 20
D_ANALOG_SCALAR = 5
D_MOL_INTRINSIC = 10
D_CAND_IN = D_BAG_SCALAR + D_BAG_BANKS + D_BAG_PHYS + D_ISO_SCALAR + D_ANALOG_SCALAR + D_MOL_INTRINSIC

D_BAG_REGIME = 8
D_SCAN = 8
D_PEAK_BAG = 7
D_PEAK_CAND = 18
D_MISS = 4
D_TMPL = 12
D_AN_REF = 10
D_AN_EDGE = 5
D_EDGE_PAIR = 13
D_BIO_PRIOR = 12


@dataclass
class S2V6Config:
    d_model: int = 192
    n_heads: int = 6
    set_layers: int = 3
    d_scan: int = 64
    scan_heads: int = 4
    d_peak: int = 64
    peak_heads: int = 4
    peak_layers: int = 2
    d_sub: int = 64
    d_an: int = 64
    an_heads: int = 4
    ffn_mult: int = 3
    dropout: float = 0.1
    logit_cap: float = 20.0
    bio_cap: float = 4.0
    use_scan: bool = True
    use_peak_axial: bool = True
    use_miss: bool = True
    use_tmpl: bool = True
    use_analog_cross: bool = True

    def record(self) -> dict:
        return asdict(self)


def _neg_for(dtype: torch.dtype) -> float:
    return -1e4 if dtype == torch.float16 else -1e9


def _masked_bag_center(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    vf = valid.to(x.dtype)[..., None]
    mu = (x * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x - mu) * vf


def _key_only_bias(kv_valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    has_any = kv_valid.any(dim=-1, keepdim=True)
    safe = kv_valid.clone()
    safe[..., 0] = safe[..., 0] | (~has_any.squeeze(-1))
    return torch.zeros(safe.shape, device=kv_valid.device, dtype=dtype).masked_fill(~safe, _neg_for(dtype))


class _SetPoolEncoder(nn.Module):
    def __init__(self, d_in: int, d_h: int, d_out: int):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        self.score = nn.Linear(d_h, 2)
        self.out = nn.Linear(2 * d_h, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        has_any = valid.any(dim=-1, keepdim=True)
        lg = self.score(h).float()
        w = torch.where(valid[..., None], lg, float("-inf"))
        w = torch.where(has_any[..., None], w, torch.zeros_like(w))
        a = F.softmax(w, dim=-2) * (valid & has_any).float()[..., None]
        pooled = torch.matmul(a.to(h.dtype).transpose(-1, -2), h).flatten(-2)
        return self.out(pooled) * has_any.to(h.dtype)


class _ScanCompetitionBlock(nn.Module):
    def __init__(self, d_s: int, n_heads: int, d_out: int, dropout: float):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_s = int(d_s)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(3 * D_SCAN),
            nn.Linear(3 * D_SCAN, d_s),
            nn.GELU(),
            nn.Linear(d_s, d_s),
        )
        self.ln = nn.LayerNorm(d_s)
        self.qkvg = nn.Linear(d_s, 4 * d_s, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(d_s))
        self.o_proj = nn.Linear(d_s, d_s)
        self.drop = nn.Dropout(dropout)
        self.pool_q = nn.Linear(d_s, 2)
        self.out = nn.Linear(2 * d_s, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, scan: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        b_n, k_n, s_n, _ = scan.shape
        dt = scan.dtype
        sc_val = (scan[..., 7] > 0.5) & cand_valid[:, :, None]
        vf = sc_val.to(dt)[..., None]
        mu = (scan * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mx = scan.masked_fill(~sc_val[..., None], -1e4).amax(dim=1, keepdim=True)
        mx = torch.where(sc_val.any(dim=1, keepdim=True)[..., None], mx, torch.zeros_like(mx))
        feat = torch.cat((scan, (scan - mu) * vf, (scan - mx) * vf), dim=-1)
        h = self.in_proj(feat)

        ht = h.transpose(1, 2).contiguous()
        hn = self.ln(ht)
        d = self.d_s
        nh = self.n_heads
        dh = d // nh
        qkv, g = self.qkvg(hn).split((3 * d, d), dim=-1)
        q, kk, vv = qkv.view(b_n * s_n, k_n, 3, nh, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (dh,))
        kk = F.rms_norm(kk, (dh,))

        kv_v = sc_val.transpose(1, 2).reshape(b_n * s_n, k_n)
        attn_b = _key_only_bias(kv_v, vv.dtype)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, kk, vv, attn_mask=attn_b)
        a = a.transpose(1, 2).reshape(b_n, s_n, k_n, d)
        h = (ht + self.drop(self.o_proj(a * torch.sigmoid(g + self.gate_bias))) * sc_val.transpose(1, 2)[..., None].to(h.dtype)).transpose(1, 2)

        has_s = sc_val.any(dim=-1, keepdim=True)
        lg = self.pool_q(h).float()
        w = torch.where(sc_val[..., None], lg, float("-inf"))
        w = torch.where(has_s[..., None], w, torch.zeros_like(w))
        aw = F.softmax(w, dim=-2) * (sc_val & has_s).float()[..., None]
        pooled = torch.matmul(aw.to(h.dtype).transpose(-1, -2), h).flatten(-2)
        return self.out(pooled) * (cand_valid & has_s.squeeze(-1))[..., None].to(h.dtype)


class _AxialPeakLayer(nn.Module):
    def __init__(self, d_p: int, n_heads: int, dropout: float):
        super().__init__()
        self.d_p = int(d_p)
        self.n_heads = int(n_heads)
        self.ln_c = nn.LayerNorm(d_p)
        self.qkvg_c = nn.Linear(d_p, 4 * d_p, bias=False)
        self.gate_c_bias = nn.Parameter(torch.zeros(d_p))
        self.out_c = nn.Linear(d_p, d_p)
        self.ln_p = nn.LayerNorm(d_p)
        self.qkvg_p = nn.Linear(d_p, 4 * d_p, bias=False)
        self.gate_p_bias = nn.Parameter(torch.zeros(d_p))
        self.out_p = nn.Linear(d_p, d_p)
        self.ln_f = nn.LayerNorm(d_p)
        self.fc1 = nn.Linear(d_p, d_p * 2)
        self.fc2 = nn.Linear(d_p * 2, d_p)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        cell_v: torch.Tensor,
        cell_v_t: torch.Tensor,
        bias_c: torch.Tensor,
        bias_p: torch.Tensor,
    ) -> torch.Tensor:
        b_n, k_n, p_n, d = h.shape
        nh = self.n_heads
        dh = d // nh

        ht = h.transpose(1, 2).contiguous()
        hn = self.ln_c(ht)
        qkv, g = self.qkvg_c(hn).split((3 * d, d), dim=-1)
        q, kk, vv = qkv.view(b_n * p_n, k_n, 3, nh, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (dh,))
        kk = F.rms_norm(kk, (dh,))
        ac = F.scaled_dot_product_attention(q, kk, vv, attn_mask=bias_c)
        ac = ac.transpose(1, 2).reshape(b_n, p_n, k_n, d)
        h = (ht + self.drop(self.out_c(ac * torch.sigmoid(g + self.gate_c_bias))) * cell_v_t).transpose(1, 2).contiguous()

        hn2 = self.ln_p(h)
        qkv2, g2 = self.qkvg_p(hn2).split((3 * d, d), dim=-1)
        q2, k2, v2 = qkv2.view(b_n * k_n, p_n, 3, nh, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q2 = F.rms_norm(q2, (dh,))
        k2 = F.rms_norm(k2, (dh,))
        ap = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=bias_p)
        ap = ap.transpose(1, 2).reshape(b_n, k_n, p_n, d)
        h = h + self.drop(self.out_p(ap * torch.sigmoid(g2 + self.gate_p_bias))) * cell_v

        ff = self.fc2(self.drop(F.relu(self.fc1(self.ln_f(h))).clamp_max(250.0).square()))
        return h + ff * cell_v


class _AxialPeakEncoder(nn.Module):
    def __init__(self, d_p: int, n_heads: int, n_layers: int, d_out: int, dropout: float):
        super().__init__()
        self.bag_in = nn.Sequential(nn.LayerNorm(D_PEAK_BAG), nn.Linear(D_PEAK_BAG, d_p))
        self.cand_in = nn.Sequential(nn.LayerNorm(2 * D_PEAK_CAND), nn.Linear(2 * D_PEAK_CAND, d_p))
        self.layers = nn.ModuleList(_AxialPeakLayer(d_p, n_heads, dropout) for _ in range(n_layers))
        self.pool_q = nn.Linear(d_p, 3)
        self.out = nn.Linear(3 * d_p, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        peak_bag: torch.Tensor,
        peak_cand: torch.Tensor,
        peak_valid: torch.Tensor,
        sf_w: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        b_n, k_n, p_n, c_n = peak_cand.shape
        if p_n == 0:
            return torch.zeros((b_n, k_n, self.out.out_features), device=peak_cand.device, dtype=peak_cand.dtype)
        sf_mu = torch.bmm(sf_w.to(peak_cand.dtype), peak_cand.reshape(b_n, k_n, p_n * c_n)).view(b_n, k_n, p_n, c_n)
        pc_cat = torch.cat((peak_cand, peak_cand - sf_mu), dim=-1)
        h = self.bag_in(peak_bag)[:, None, :, :] + self.cand_in(pc_cat)
        cell_v = (cand_valid[:, :, None] & peak_valid[:, None, :])[..., None].to(h.dtype)
        cell_v_t = cell_v.transpose(1, 2).contiguous()
        h = h * cell_v

        bc_1d = _key_only_bias(cand_valid, h.dtype)
        bias_c = bc_1d[:, None, None, None, :].expand(b_n, p_n, 1, 1, k_n).reshape(b_n * p_n, 1, 1, k_n)
        bp_1d = _key_only_bias(peak_valid, h.dtype)
        bias_p = bp_1d[:, None, None, None, :].expand(b_n, k_n, 1, 1, p_n).reshape(b_n * k_n, 1, 1, p_n)
        for layer in self.layers:
            h = layer(h, cell_v, cell_v_t, bias_c, bias_p)

        has_p = peak_valid.any(dim=-1, keepdim=True)
        lg = self.pool_q(h).float() + peak_bag[:, None, :, 0:1].float()
        pv_k = peak_valid[:, None, :, None]
        hp_k = has_p[:, None, :, None]
        w = torch.where(pv_k, lg, float("-inf"))
        w = torch.where(hp_k, w, torch.zeros_like(w))
        aw = F.softmax(w, dim=-2) * (pv_k & hp_k).float()
        pooled = torch.matmul(aw.to(h.dtype).transpose(-1, -2), h).flatten(-2)
        return self.out(pooled) * (cand_valid & has_p)[..., None].to(h.dtype)


class _AnalogCrossAttn(nn.Module):
    def __init__(self, d_cand: int, d_a: int, n_heads: int, d_out: int, dropout: float):
        super().__init__()
        self.d_a = int(d_a)
        self.n_heads = int(n_heads)
        self.q_proj = nn.Sequential(nn.LayerNorm(d_cand), nn.Linear(d_cand, d_a, bias=False))
        self.kv_in = nn.Sequential(nn.LayerNorm(D_AN_REF), nn.Linear(D_AN_REF, d_a), nn.GELU())
        self.kv_proj = nn.Linear(d_a, 2 * d_a, bias=False)
        self.edge_proj = nn.Sequential(nn.Linear(D_AN_EDGE, 16), nn.GELU(), nn.Linear(16, n_heads))
        self.gate = nn.Linear(d_cand, d_a)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_a, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        z_in: torch.Tensor,
        an_ref: torch.Tensor,
        an_edge: torch.Tensor,
        an_mask: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        b_n, k_n, _ = z_in.shape
        r_n = an_ref.shape[1]
        if r_n == 0:
            return torch.zeros((b_n, k_n, self.out.out_features), device=z_in.device, dtype=z_in.dtype)
        nh = self.n_heads
        dh = self.d_a // nh
        q = F.rms_norm(self.q_proj(z_in).view(b_n, k_n, nh, dh).transpose(1, 2), (dh,))
        rh = self.kv_in(an_ref)
        kk, vv = self.kv_proj(rh).view(b_n, r_n, 2, nh, dh).permute(2, 0, 3, 1, 4).unbind(0)
        kk = F.rms_norm(kk, (dh,))

        has_an = an_mask.any(dim=-1) & cand_valid
        bias = self.edge_proj(an_edge.to(vv.dtype)).permute(0, 3, 1, 2)
        neg_val = _neg_for(bias.dtype)
        m_safe = an_mask.clone()
        m_safe[:, :, 0] |= ~has_an
        bias = bias.masked_fill(~m_safe[:, None, :, :], neg_val)
        a = F.scaled_dot_product_attention(q, kk, vv, attn_mask=bias)
        a = a.transpose(1, 2).reshape(b_n, k_n, self.d_a) * torch.sigmoid(self.gate(z_in))
        return self.drop(self.out(a)) * has_an[..., None].to(z_in.dtype)


class _CandSetBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkvg = nn.Linear(d_model, 4 * d_model, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(d_model))
        self.o_proj = nn.Linear(d_model, d_model)
        self.k_scale = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * ffn_mult)
        self.fc2 = nn.Linear(d_model * ffn_mult, d_model)

    def forward(
        self,
        z: torch.Tensor,
        edge_bias: torch.Tensor,
        cand_valid: torch.Tensor,
        log_nc: torch.Tensor,
    ) -> torch.Tensor:
        b_n, k_n, d = z.shape
        nh = self.n_heads
        dh = d // nh
        zn = self.ln1(z)
        qkv, g = self.qkvg(zn).split((3 * d, d), dim=-1)
        q, kk, vv = qkv.view(b_n, k_n, 3, nh, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (dh,))
        kk = F.rms_norm(kk, (dh,))
        scale_k = torch.exp(
            self.k_scale.to(q.dtype).clamp(-0.5, 0.5)
            * (log_nc[:, None, None, None].to(q.dtype) * 0.25).clamp(0.0, 2.0)
        )
        q = q * scale_k
        a = F.scaled_dot_product_attention(q, kk, vv, attn_mask=edge_bias)
        a = a.transpose(1, 2).reshape(b_n, k_n, d) * torch.sigmoid(g + self.gate_bias)
        z = z + self.drop(self.o_proj(a)) * cand_valid[..., None].to(z.dtype)
        ff = self.fc2(self.drop(F.relu(self.fc1(self.ln2(z))).clamp_max(250.0).square()))
        return z + ff * cand_valid[..., None].to(z.dtype)


class _BioPriorHead(nn.Module):
    def __init__(self, bio_cap: float = 4.0):
        super().__init__()
        self.bio_cap = float(bio_cap)
        d_in = 4 * D_BIO_PRIOR + 6 + D_BAG_REGIME
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        bio_prior: torch.Tensor,
        s_spec_det: torch.Tensor,
        top_expl: torch.Tensor,
        top_llgen: torch.Tensor,
        bag_regime: torch.Tensor,
        same_f: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(bio_prior.device.type, enabled=False):
            bp = bio_prior.float()
            ss = s_spec_det.float()
            val = cand_valid.bool()
            val_f = val.float()
            b_n, k_n = ss.shape
            neg = float("-inf")
            has_any = val.any(dim=-1, keepdim=True)
            s_m = torch.where(val, ss, neg)
            if k_n >= 2:
                top2 = torch.topk(torch.where(has_any, s_m, torch.zeros_like(s_m)), k=2, dim=-1).values
                s_top1 = top2[:, 0:1]
                margin12 = (top2[:, 0:1] - top2[:, 1:2]).clamp(0.0, 20.0)
            else:
                s_top1 = torch.where(has_any, s_m, torch.zeros_like(s_m))
                margin12 = torch.full_like(s_top1, 20.0)
            p_s = (
                torch.where(
                    has_any,
                    F.softmax(torch.where(has_any, s_m, torch.zeros_like(s_m)), dim=-1),
                    torch.zeros_like(s_m),
                )
                * val_f
            )
            ent = -(p_s * torch.log(p_s.clamp(min=1e-7))).sum(dim=-1, keepdim=True)
            gap = (s_top1 - ss).clamp(0.0, 20.0)
            n_val = val_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            bp_bag_mu = (bp * val_f[..., None]).sum(dim=1, keepdim=True) / n_val[..., None]
            bp_bag_c = (bp - bp_bag_mu) * val_f[..., None]

            eye = torch.eye(k_n, device=bp.device, dtype=torch.bool)[None]
            sf_m = (same_f.bool() & val[:, :, None] & val[:, None, :]) | eye
            sf_f = sf_m.float()
            sf_w = sf_f / sf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            bp_sf_mu = torch.bmm(sf_w, bp)
            bp_sf_c = (bp - bp_sf_mu) * val_f[..., None]
            bp_sf_max = bp[:, None, :, :].masked_fill(~sf_m[..., None], -1e4).amax(dim=2)
            bp_sf_gap = (bp - bp_sf_max) * val_f[..., None]

            u_ctx = torch.stack(
                (
                    margin12.expand_as(ss) / 5.0,
                    ent.expand_as(ss) / 4.0,
                    gap / 5.0,
                    top_expl[:, None].float().expand_as(ss),
                    top_llgen[:, None].float().expand_as(ss),
                    torch.log(n_val).expand_as(ss) / 4.0,
                ),
                dim=-1,
            )
            reg_e = bag_regime.float()[:, None, :].expand(b_n, k_n, D_BAG_REGIME)
            feat = torch.cat((bp, bp_bag_c, bp_sf_c, bp_sf_gap, u_ctx, reg_e), dim=-1)
            raw = self.mlp(feat).squeeze(-1)
            raw_c = raw - (raw * val_f).sum(dim=-1, keepdim=True) / n_val
            delta = self.bio_cap * torch.tanh(raw_c / self.bio_cap)
            return torch.where(val, delta, torch.zeros_like(delta))


class SpecMolFormerS2V6(nn.Module):
    def __init__(self, cfg: S2V6Config):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.cand_in = nn.Sequential(
            nn.LayerNorm(3 * D_CAND_IN + D_BAG_REGIME),
            nn.Linear(3 * D_CAND_IN + D_BAG_REGIME, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.scan_enc = _ScanCompetitionBlock(cfg.d_scan, cfg.scan_heads, d, cfg.dropout) if cfg.use_scan else None
        self.peak_enc = (
            _AxialPeakEncoder(cfg.d_peak, cfg.peak_heads, cfg.peak_layers, d, cfg.dropout)
            if cfg.use_peak_axial
            else None
        )
        self.miss_enc = _SetPoolEncoder(D_MISS, cfg.d_sub, d) if cfg.use_miss else None
        self.tmpl_enc = _SetPoolEncoder(D_TMPL, cfg.d_sub, d) if cfg.use_tmpl else None
        self.an_enc = _AnalogCrossAttn(d, cfg.d_an, cfg.an_heads, d, cfg.dropout) if cfg.use_analog_cross else None
        self.edge_proj = nn.Sequential(
            nn.Linear(D_EDGE_PAIR, 32),
            nn.GELU(),
            nn.Linear(32, cfg.n_heads),
        )
        self.set_blocks = nn.ModuleList(
            _CandSetBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.set_layers)
        )
        self.spec_ln = nn.LayerNorm(d)
        self.spec_head = nn.Linear(d, 1)
        self.abs_pool_q = nn.Linear(d, 1)
        self.abs_head = nn.Sequential(
            nn.LayerNorm(2 * d + 8),
            nn.Linear(2 * d + 8, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.bio_head = _BioPriorHead(bio_cap=cfg.bio_cap)
        self.register_buffer("cand_active_mask", torch.ones(D_CAND_IN, dtype=torch.float32))

    def freeze_stage_a(self) -> None:
        for name, p in self.named_parameters():
            p.requires_grad_(name.startswith("bio_head."))

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def _resolve_pair_features(
        self,
        batch: dict[str, torch.Tensor],
        cand_x: torch.Tensor,
        eye_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_n, k_n, _ = cand_x.shape
        dt = cand_x.dtype
        if "same_f" in batch:
            same_f = batch["same_f"].bool()
        else:
            fid = batch["formula_id"]
            same_f = fid[:, :, None] == fid[:, None, :]
        if "edge_pair" in batch:
            edge_pair = batch["edge_pair"].to(dt)
        else:
            tan7 = batch["tan7_u8"].to(dt) * (1.0 / 255.0)
            s1 = cand_x[:, :, 0] * 10.0
            cr = cand_x[:, :, 1] * 10.0
            iso_r = batch["iso_score_ref"].to(dt)
            an_r = cand_x[:, :, 94]
            edge_pair = torch.cat(
                (
                    tan7,
                    same_f.to(dt)[..., None],
                    torch.tanh((s1[:, :, None] - s1[:, None, :]) * 0.2)[..., None],
                    torch.tanh((cr[:, :, None] - cr[:, None, :]) * 0.2)[..., None],
                    torch.tanh((iso_r[:, :, None] - iso_r[:, None, :]) * (1.0 / 3.0))[..., None],
                    torch.tanh((an_r[:, :, None] - an_r[:, None, :]) * 2.0)[..., None],
                    eye_k.to(dt).expand(b_n, k_n, k_n)[..., None],
                ),
                dim=-1,
            )
        return same_f, edge_pair

    def forward_stage_a(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        cand_x = batch["cand_x"] * self.cand_active_mask.to(batch["cand_x"].dtype)
        cand_valid = batch["cand_valid"].bool()
        bag_regime = batch["bag_regime"]
        b_n, k_n, _ = cand_x.shape
        dev = cand_x.device

        eye = torch.eye(k_n, device=dev, dtype=torch.bool)[None]
        same_f, edge_pair = self._resolve_pair_features(batch, cand_x, eye)
        sf_m = (same_f & cand_valid[:, :, None] & cand_valid[:, None, :]) | eye
        sf_f = sf_m.to(cand_x.dtype)
        sf_w = sf_f / sf_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        cx_bag_c = _masked_bag_center(cand_x, cand_valid)
        cx_sf_c = (cand_x - torch.bmm(sf_w, cand_x)) * cand_valid[..., None].to(cand_x.dtype)
        reg_exp = bag_regime[:, None, :].expand(b_n, k_n, D_BAG_REGIME).to(cand_x.dtype)
        z = self.cand_in(torch.cat((cand_x, cx_bag_c, cx_sf_c, reg_exp), dim=-1))
        z = z * cand_valid[..., None].to(z.dtype)

        if self.scan_enc is not None and "scan_x" in batch:
            z = z + self.scan_enc(batch["scan_x"].to(z.dtype), cand_valid)
        if self.peak_enc is not None and "peak_bag" in batch and batch["peak_bag"].shape[1] > 0:
            z = z + self.peak_enc(
                batch["peak_bag"].to(z.dtype),
                batch["peak_cand"].to(z.dtype),
                batch["peak_valid"].bool(),
                sf_w,
                cand_valid,
            )
        if self.miss_enc is not None and "miss_x" in batch:
            mv = batch["miss_valid"].bool() & cand_valid[:, :, None]
            z = z + self.miss_enc(batch["miss_x"].to(z.dtype), mv)
        if self.tmpl_enc is not None and "tmpl_x" in batch:
            tv = batch["tmpl_valid"].bool() & cand_valid[:, :, None]
            z = z + self.tmpl_enc(batch["tmpl_x"].to(z.dtype), tv)
        if self.an_enc is not None and "an_ref" in batch and batch["an_ref"].shape[1] > 0:
            an_m = batch["an_mask"].bool() & cand_valid[:, :, None]
            an_ref = batch["an_ref"].to(z.dtype)
            if "an_edge" in batch:
                an_edge = batch["an_edge"].to(z.dtype)
            else:
                e3 = batch["an_edge_u8"].to(z.dtype) * (1.0 / 255.0)
                tmu = e3[..., 1]
                mf = an_m.to(z.dtype)
                an_edge = torch.cat(
                    (
                        e3 * mf[..., None],
                        (tmu * an_ref[:, None, :, 0] * mf)[..., None],
                        (tmu * an_ref[:, None, :, 2] * mf)[..., None],
                    ),
                    dim=-1,
                )
            z = z + self.an_enc(z, an_ref, an_edge, an_m, cand_valid)

        edge_bias = self.edge_proj(edge_pair.to(z.dtype)).permute(0, 3, 1, 2)
        m_set = (cand_valid[:, :, None] & cand_valid[:, None, :]) | eye
        edge_bias = edge_bias.masked_fill(~m_set[:, None, :, :], _neg_for(edge_bias.dtype))
        log_nc = torch.log(cand_valid.float().sum(dim=-1).clamp(min=1.0))
        for blk in self.set_blocks:
            z = blk(z, edge_bias, cand_valid, log_nc)

        with torch.amp.autocast(dev.type, enabled=False):
            zf = self.spec_ln(z.float())
            s_raw = self.spec_head(zf).squeeze(-1)
            if self.cfg.logit_cap > 0.0:
                s_spec = self.cfg.logit_cap * torch.tanh(s_raw / self.cfg.logit_cap)
            else:
                s_spec = s_raw

            has_any = cand_valid.any(dim=-1)
            neg = float("-inf")
            zf_det = zf.detach()
            s_det = s_spec.detach()
            s_m = torch.where(cand_valid, s_det, neg)
            s_safe = torch.where(has_any[:, None], s_m, torch.zeros_like(s_m))
            top1_idx = s_safe.argmax(dim=-1)
            ar_b = torch.arange(b_n, device=dev)
            z_top1 = zf_det[ar_b, top1_idx]
            s_top1 = s_safe[ar_b, top1_idx]
            if k_n >= 2:
                top2 = torch.topk(s_safe, k=2, dim=-1).values
                margin12 = (top2[:, 0] - top2[:, 1]).clamp(0.0, 20.0)
            else:
                margin12 = torch.full((b_n,), 20.0, device=dev)
            p_s = torch.where(has_any[:, None], F.softmax(s_safe, dim=-1), torch.zeros_like(s_safe)) * cand_valid.float()
            ent = -(p_s * torch.log(p_s.clamp(min=1e-7))).sum(dim=-1)

            aq = self.abs_pool_q(zf_det).squeeze(-1)
            aq_m = torch.where(cand_valid, aq, neg)
            aq_w = torch.where(has_any[:, None], F.softmax(torch.where(has_any[:, None], aq_m, torch.zeros_like(aq_m)), dim=-1), torch.zeros_like(aq_m)) * cand_valid.float()
            z_pool = (zf_det * aq_w[..., None]).sum(dim=1)

            cx_f = cand_x.float()
            top_s1 = cx_f[ar_b, top1_idx, 0]
            top_llgen = cx_f[ar_b, top1_idx, D_BAG_SCALAR + D_BAG_BANKS + D_BAG_PHYS + 1]
            top_expl = cx_f[ar_b, top1_idx, D_BAG_SCALAR + D_BAG_BANKS + D_BAG_PHYS + 8]
            top_an = cx_f[ar_b, top1_idx, D_BAG_SCALAR + D_BAG_BANKS + D_BAG_PHYS + D_ISO_SCALAR + 3]
            abs_ctx = torch.stack(
                (
                    s_top1 / 10.0,
                    margin12 / 5.0,
                    ent / 4.0,
                    top_llgen,
                    top_expl,
                    top_s1,
                    top_an,
                    log_nc / 4.0,
                ),
                dim=-1,
            )
            absent_logit = self.abs_head(torch.cat((z_top1, z_pool, abs_ctx), dim=-1)).squeeze(-1)

        return {
            "s_spec": s_spec,
            "absent_logit": absent_logit,
            "top_expl": top_expl,
            "top_llgen": top_llgen,
            "same_f": same_f,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        alpha_bio: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        st = self.forward_stage_a(batch)
        s_spec = st["s_spec"]
        cand_valid = batch["cand_valid"].bool()
        delta_bio = self.bio_head(
            batch["bio_prior"],
            s_spec.detach(),
            st["top_expl"].detach(),
            st["top_llgen"].detach(),
            batch["bag_regime"],
            st["same_f"],
            cand_valid,
        )
        s_joint = s_spec.detach() + float(alpha_bio) * delta_bio
        return {
            "s_spec": s_spec,
            "delta_bio": delta_bio,
            "s_joint": s_joint,
            "absent_logit": st["absent_logit"],
        }
