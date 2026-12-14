from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.molgraph import MAX_ATOMS
from casmi.models.inverse.annotate import A_MATCHED
from casmi.models.inverse.bag.model import (
    BANKS7,
    BagConfig,
    BagEncoder,
    FormulaHead,
    unpack_bits,
)
from casmi.models.inverse.fragments import N_DH
from casmi.models.inverse.model import CrossHead, GraphTower, fragment_atoms


def _safe_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * (x.square().sum(dim=-1, keepdim=True) + eps).rsqrt()


def within_group_mask(
    base: torch.Tensor,
    delta: torch.Tensor,
    same_f: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    b_f = base.float()
    d_f = delta.float()
    zero = torch.zeros_like(b_f)
    b_s = torch.where(valid, b_f, zero)
    d_s = torch.where(valid, d_f, zero)
    k = b_f.shape[1]
    eye = torch.eye(k, device=b_f.device, dtype=torch.bool).unsqueeze(0)
    m = (same_f & valid[:, :, None] & valid[:, None, :]) | eye
    neg = float("-inf")
    z0 = b_s[:, None, :].masked_fill(~m, neg).logsumexp(dim=-1)
    z1 = (b_s + d_s)[:, None, :].masked_fill(~m, neg).logsumexp(dim=-1)
    return torch.where(valid, b_f + d_f - (z1 - z0), b_f)


@torch.no_grad()
def seven_bank_tanimoto(words: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast(words.device.type, enabled=False):
        u, k, _ = words.shape
        bits = unpack_bits(words.reshape(u * k, -1)).reshape(u, k, -1)
        out = []
        for a, e in BANKS7:
            bk = bits[..., a:e].float()
            inter = torch.bmm(bk, bk.transpose(1, 2))
            cnt = bk.sum(dim=-1)
            union = (cnt[:, :, None] + cnt[:, None, :] - inter).clamp(min=1.0)
            out.append(inter / union)
        return torch.stack(out, dim=-1)


@dataclass
class ListwiseConfig:
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_mult: int = 4
    d_embed: int = 512
    dropout: float = 0.1
    attn_dropout: float = 0.0
    bit_dropout: float = 0.28
    graph_d: int = 256
    graph_layers: int = 6
    graph_heads: int = 8
    graph_attn_dropout: float = 0.0
    graph_fp_dropout: float = 0.25
    cross_layers: int = 4
    cross_heads: int = 8
    cross_peaks: int = 96
    fragment_cuts: int = 3
    n_adducts: int = 22
    n_pool_queries: int = 6
    bit_mlp_hidden: int = 1024
    peak_rival_d: int = 128
    peak_rival_heads: int = 4
    peak_rival_layers: tuple[int, ...] = (1, 2, 3)
    set_layers: int = 3
    set_heads: int = 8
    mcs_d: int = 64
    mcs_rivals: int = 8
    mcs_sinkhorn_iters: int = 2
    logit_cap: float = 15.0
    use_bits_aux: bool = True
    use_formula_aux: bool = True

    def __post_init__(self) -> None:
        self.peak_rival_layers = tuple(int(x) for x in self.peak_rival_layers)

    def bag_config(self) -> BagConfig:
        return BagConfig(
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            ffn_mult=self.ffn_mult,
            d_embed=self.d_embed,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
            bit_dropout=self.bit_dropout,
            use_ret=False,
            formula_laplace=True,
            formula_all_elements=True,
            n_adducts=self.n_adducts,
            graph_d=self.graph_d,
            graph_layers=self.graph_layers,
            graph_heads=self.graph_heads,
            graph_attn_dropout=self.graph_attn_dropout,
            graph_fp_dropout=self.graph_fp_dropout,
            cross_layers=self.cross_layers,
            cross_heads=self.cross_heads,
            cross_tokens=MAX_ATOMS + 1,
            cross_peaks=self.cross_peaks,
            fragment_cuts=self.fragment_cuts,
            cross_physics=True,
            cross_attn_gate=True,
            cross_curve=True,
            cross_logit_cap=self.logit_cap,
            balanced_cross_pool=True,
            n_pool_queries=self.n_pool_queries,
            bit_mlp_hidden=self.bit_mlp_hidden,
            bit_bank_norm=self.use_bits_aux,
            count_bits=self.use_bits_aux,
            mass_student_t=True,
            mz_rope=True,
            attn_gate=True,
            v0_res=True,
            raw_iso=True,
            raw_iso_m2=True,
            peak_iso=False,
            peak_physics=True,
            iso_physics=self.use_formula_aux,
            rich_bonds=True,
            bits=self.use_bits_aux,
            formula=self.use_formula_aux,
        )

    def record(self) -> dict:
        return asdict(self)


class _SoftMCSDiff(nn.Module):
    def __init__(self, d_atom: int, d_mcs: int = 64, m_rivals: int = 8, sinkhorn_iters: int = 2):
        super().__init__()
        self.ln = nn.LayerNorm(d_atom)
        self.proj = nn.Linear(d_atom, d_mcs, bias=False)
        self.m_rivals = int(m_rivals)
        self.sinkhorn_iters = int(sinkhorn_iters)

    def forward(
        self,
        atom_h: torch.Tensor,
        atom_valid: torch.Tensor,
        atom_elem: torch.Tensor,
        tan_mean: torch.Tensor,
        same_f: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, k, a_len, _ = atom_h.shape
        dev = atom_h.device
        eye = torch.eye(k, device=dev, dtype=torch.bool).unsqueeze(0)
        off_f = same_f & ~eye & cand_valid[:, :, None] & cand_valid[:, None, :]
        has_rival = off_f.any(dim=-1)
        m_riv = min(self.m_rivals, max(k - 1, 1))
        tan_sel = tan_mean.masked_fill(~off_f, -2.0)
        top_val, top_idx = torch.topk(tan_sel, k=m_riv, dim=-1)
        riv_ok = top_val > -1.5

        with torch.amp.autocast(dev.type, enabled=False):
            h_n = _safe_l2_norm(self.proj(self.ln(atom_h)).float())
            u_base = (torch.arange(u, device=dev) * k)[:, None, None]
            flat_idx = (u_base + top_idx).reshape(-1)
            h_r = h_n.reshape(u * k, a_len, -1)[flat_idx].reshape(u, k, m_riv, a_len, -1)
            av_r = atom_valid.reshape(u * k, a_len)[flat_idx].reshape(u, k, m_riv, a_len)
            el_r = atom_elem.reshape(u * k, a_len)[flat_idx].reshape(u, k, m_riv, a_len)

            sim = torch.einsum("ukad,ukmbd->ukmab", h_n, h_r)
            same_el = (
                (atom_elem[:, :, None, :, None] == el_r[:, :, :, None, :])
                & atom_valid[:, :, None, :, None]
                & av_r[:, :, :, None, :]
            )
            row_has = same_el.any(dim=-1, keepdim=True)
            col_has = same_el.any(dim=-2, keepdim=True)
            sim_max = sim.masked_fill(~same_el, -1.0).amax(dim=-1)
            d_max_r = (1.0 - sim_max).clamp(0.0, 2.0) * 0.5

            neg_inf = float("-inf")
            zero = torch.zeros_like(sim)
            log_p = torch.where(same_el, sim * 8.0, zero)
            for _ in range(self.sinkhorn_iters):
                r_in = torch.where(same_el, log_p, neg_inf)
                lse_r = torch.where(row_has, r_in, zero).logsumexp(dim=-1, keepdim=True)
                log_p = torch.where(same_el, log_p - lse_r, zero)
                c_in = torch.where(same_el, log_p, neg_inf)
                lse_c = torch.where(col_has, c_in, zero).logsumexp(dim=-2, keepdim=True)
                log_p = torch.where(same_el, log_p - lse_c, zero)
            p_mat = torch.where(same_el, log_p.exp(), zero)
            matched_sim = (p_mat * sim.clamp(-1.0, 1.0)).sum(dim=-1)
            d_sink_raw = (1.0 - matched_sim).clamp(0.0, 2.0) * 0.5
            d_sink_r = torch.where(row_has.squeeze(-1), d_sink_raw, torch.ones_like(d_sink_raw))

            w_raw = F.softmax(top_val.float().masked_fill(~riv_ok, -1e9) / 0.15, dim=-1) * riv_ok.float()
            w_riv = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            gate = atom_valid.float() * has_rival[:, :, None].float()
            diff_max = (w_riv[..., None] * d_max_r).sum(dim=2) * gate
            diff_sink = (w_riv[..., None] * d_sink_r).sum(dim=2) * gate
        return diff_max, diff_sink, has_rival


class _PeakRivalAttn(nn.Module):
    def __init__(self, d_model: int, d_ax: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_ax = int(d_ax)
        self.n_heads = int(n_heads)
        self.ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_ax, bias=False)
        self.gate = nn.Linear(d_model, d_ax)
        self.out = nn.Linear(d_ax, d_model)
        self.k_scale = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        x_valid: torch.Tensor,
        same_f: torch.Tensor,
        cand_valid: torch.Tensor,
        has_rival: torch.Tensor,
        log_nsame: torch.Tensor,
    ) -> torch.Tensor:
        u, k, lq, d = x.shape
        h = self.n_heads
        dh = self.d_ax // h
        xn = self.ln(x)
        qkv = self.qkv(xn).view(u, k, lq, 3, h, dh)
        q = qkv[:, :, :, 0].permute(0, 2, 3, 1, 4).reshape(u * lq, h, k, dh)
        kk = qkv[:, :, :, 1].permute(0, 2, 3, 1, 4).reshape(u * lq, h, k, dh)
        vv = qkv[:, :, :, 2].permute(0, 2, 3, 1, 4).reshape(u * lq, h, k, dh)
        q = F.rms_norm(q, (dh,))
        kk = F.rms_norm(kk, (dh,))
        ks = log_nsame[:, None, None, :, None].expand(u, lq, 1, k, 1).reshape(u * lq, 1, k, 1).to(q.dtype)
        q = q * (1.0 + self.k_scale.to(q.dtype) * ks)

        eye = torch.eye(k, device=x.device, dtype=torch.bool).unsqueeze(0)
        m = (same_f & cand_valid[:, :, None] & cand_valid[:, None, :]) | eye
        attn_m = m[:, None, None, :, :].expand(u, lq, 1, k, k).reshape(u * lq, 1, k, k)
        a = F.scaled_dot_product_attention(q, kk, vv, attn_mask=attn_m)
        a = a.reshape(u, lq, h, k, dh).permute(0, 3, 1, 2, 4).reshape(u, k, lq, self.d_ax)
        a = a * torch.sigmoid(self.gate(xn))
        upd = self.out(a)
        active = (cand_valid & has_rival)[:, :, None] & x_valid
        return x + upd * active[..., None].to(x.dtype)


class _CandSetBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.k_scale = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * ffn_mult)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_model * ffn_mult, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        z: torch.Tensor,
        edge_bias: torch.Tensor,
        same_f: torch.Tensor,
        cand_valid: torch.Tensor,
        has_rival: torch.Tensor,
        log_nsame: torch.Tensor,
    ) -> torch.Tensor:
        u, k, d = z.shape
        h = self.n_heads
        dh = d // h
        zn = self.ln1(z)
        q, kk, vv = self.qkv(zn).view(u, k, 3, h, dh).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (dh,))
        kk = F.rms_norm(kk, (dh,))
        ks = log_nsame[:, None, :, None].to(q.dtype)
        q = q * (1.0 + self.k_scale.to(q.dtype) * ks)

        eye = torch.eye(k, device=z.device, dtype=torch.bool).unsqueeze(0)
        m = (same_f & cand_valid[:, :, None] & cand_valid[:, None, :]) | eye
        neg_val = -1e4 if q.dtype == torch.float16 else -1e9
        bias = edge_bias.to(q.dtype).masked_fill(~m[:, None, :, :], neg_val)
        a = F.scaled_dot_product_attention(q, kk, vv, attn_mask=bias)
        a = a.transpose(1, 2).reshape(u, k, d) * torch.sigmoid(self.gate(zn))
        active = (cand_valid & has_rival)[..., None].to(z.dtype)
        z = z + self.o_proj(a) * active
        ff = self.fc2(self.drop(F.relu(self.fc1(self.ln2(z))).square()))
        return z + ff * cand_valid[..., None].to(z.dtype)


class ListwiseMolSpecReranker(nn.Module):
    def __init__(self, cfg: ListwiseConfig):
        super().__init__()
        self.cfg = cfg
        bcfg = cfg.bag_config()
        self.bag_cfg = bcfg
        self.spec = BagEncoder(bcfg)
        self.mol = GraphTower(bcfg.inverse())
        self.bit_head = (
            nn.Sequential(
                nn.Linear(cfg.d_model, cfg.bit_mlp_hidden),
                nn.GELU(),
                nn.Linear(cfg.bit_mlp_hidden, 16384),
            )
            if cfg.use_bits_aux
            else None
        )
        self.register_buffer("bit_prior", torch.zeros(16384))
        self.formula = FormulaHead(cfg.d_model, all_elements=True, laplace=True) if cfg.use_formula_aux else None
        self.cross = CrossHead(bcfg.inverse())
        d = cfg.graph_d
        self.mcs = _SoftMCSDiff(d, cfg.mcs_d, cfg.mcs_rivals, cfg.mcs_sinkhorn_iters)
        self.peak_diff_in = nn.Linear(4, d)
        nn.init.zeros_(self.peak_diff_in.weight)
        nn.init.zeros_(self.peak_diff_in.bias)
        self.peak_rival = nn.ModuleDict(
            {str(i): _PeakRivalAttn(d, cfg.peak_rival_d, cfg.peak_rival_heads) for i in cfg.peak_rival_layers}
        )
        self.mid_ln = nn.LayerNorm(d)
        self.mid_score = nn.Linear(d, 1)
        self.atom_pool_ln = nn.LayerNorm(d)
        self.atom_f_proj = nn.Linear(12, d)
        self.cand_fuse = nn.Sequential(
            nn.LayerNorm(3 * d + 15),
            nn.Linear(3 * d + 15, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Linear(32, cfg.set_heads),
        )
        self.set_blocks = nn.ModuleList(
            _CandSetBlock(d, cfg.set_heads, ffn_mult=4, dropout=cfg.dropout) for _ in range(cfg.set_layers)
        )
        self.final_ln = nn.LayerNorm(d)
        self.final_score = nn.Linear(d, 1)
        for dead in (self.mol.out, self.cross.ln, self.cross.score):
            if dead is not None:
                for p in dead.parameters():
                    p.requires_grad_(False)

    def init_from_ssl(
        self,
        gems_sd: dict[str, torch.Tensor] | None = None,
        mol_sd: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, int]:
        own = self.state_dict()
        loaded_g = 0
        loaded_m = 0
        if gems_sd is not None:
            for k, v in gems_sd.items():
                if k in own:
                    assert own[k].shape == v.shape, f"gems shape mismatch on {k}: {own[k].shape} vs {v.shape}"
                    own[k].copy_(v)
                    loaded_g += 1
            assert loaded_g > 0, "gems_sd loaded 0 keys"
        if mol_sd is not None:
            for k, v in mol_sd.items():
                if k in own:
                    assert own[k].shape == v.shape, f"mol shape mismatch on {k}: {own[k].shape} vs {v.shape}"
                    own[k].copy_(v)
                    loaded_m += 1
            assert loaded_m > 0, "mol_sd loaded 0 keys"
        self.load_state_dict(own, strict=True)
        return {"gems": loaded_g, "mol": loaded_m}

    def forward(self, v: dict[str, torch.Tensor], a_eff: int | None = None) -> dict[str, torch.Tensor]:
        x_spec = self.spec(v)
        h_bag = x_spec[v["u_tok"].long()]
        u_dict: dict[str, torch.Tensor] = {}
        if self.bit_head is not None:
            hb = F.dropout(h_bag, p=self.cfg.bit_dropout, training=self.training) if self.cfg.bit_dropout > 0.0 else h_bag
            ev = self.bit_head(hb).float()
            u_dict["bit_query"] = ev
            u_dict["bits"] = ev + self.bit_prior
        if self.formula is not None:
            u_dict["formula"] = self.formula(h_bag)
        cand_valid = v["cand_valid"].bool()
        u_n, k_n = cand_valid.shape
        dev = cand_valid.device
        p_tot = u_n * k_n

        _, states, kv_valid = self.mol(v, v["mol_valid"].shape[0])
        states_uk = states[:p_tot]
        kv_valid_uk = kv_valid[:p_tot]

        a_use = MAX_ATOMS if a_eff is None else min(MAX_ATOMS, max(16, int(a_eff)))
        kv_full = states_uk[:, : 1 + a_use]
        kv_val = kv_valid_uk[:, : 1 + a_use]
        a_eff = a_use

        cand_f = v["cand_formula"]
        same_f = (cand_f[:, :, None, :] == cand_f[:, None, :, :]).all(dim=-1) & cand_valid[:, :, None] & cand_valid[:, None, :]
        n_same = same_f.float().sum(dim=-1).clamp(min=1.0)
        log_nsame = torch.log(n_same)

        tan_7 = seven_bank_tanimoto(v["words"][:p_tot].view(u_n, k_n, -1))
        tan_mean = tan_7.mean(dim=-1)

        g_tok_a = v["g_tok"][:p_tot, 1 : 1 + a_eff].long()
        atom_elem = v["g_feat"][g_tok_a, 0].view(u_n, k_n, a_eff)
        atom_valid = kv_val[:, 1:].view(u_n, k_n, a_eff)
        atom_h0 = kv_full[:, 1:].view(u_n, k_n, a_eff, -1)
        diff_max, diff_sink, has_rival = self.mcs(atom_h0, atom_valid, atom_elem, tan_mean, same_f, cand_valid)

        pair_unit = torch.arange(u_n, device=dev).repeat_interleave(k_n)
        q_tok = x_spec[v["x_tok"].long()][pair_unit]
        frag = v["x_frag"]
        fstat = v["x_fstat"].float()
        curve = v["x_curve"][pair_unit]
        x = self.cross.queries(q_tok, v["x_ann"], frag, fstat, curve=curve)
        lq = x.shape[1]
        x_valid = torch.arange(lq, device=dev)[None, :] < v["x_len"].long()[pair_unit][:, None]

        atoms = fragment_atoms(v["x_fmask"])[..., :a_eff]
        core = fragment_atoms(v["x_fcore"])[..., :a_eff]
        ann_matched = v["x_ann"][..., A_MATCHED] > 0
        inten = v["tok_int"][v["x_tok"].long()][pair_unit]

        kv = kv_full
        atom_valid_2d = kv_val.clone()
        atom_valid_2d[:, 0] = False
        a_valid = atom_valid_2d[:, 1:]
        inside_u = F.pad(atoms, (1, 0)) & kv_val[:, None]
        inside_c = F.pad(core, (1, 0)) & inside_u
        ambig = inside_u & ~inside_c
        matched = inside_u.any(-1, keepdim=True)
        rest = atom_valid_2d[:, None] & ~inside_u & matched
        members = torch.stack([inside_c, ambig, rest], 1).to(kv.dtype)
        pooled = (members @ kv[:, None]) / members.sum(-1, keepdim=True).clamp(min=1)
        x = x + self.cross.frag_states(self.cross.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))

        p_valid = x_valid.clone()
        p_valid[:, 0] = False
        w_raw = inten.float().clamp(min=0.0) * p_valid.float()
        w_norm = w_raw / w_raw.sum(-1, keepdim=True).clamp(min=1e-6)
        n_peaks = p_valid.float().sum(-1, keepdim=True).clamp(min=1.0)
        n_atoms = a_valid.float().sum(-1, keepdim=True).clamp(min=1.0)

        f_code = frag.long()
        f_hit = (f_code > 0) & p_valid
        f_cut = torch.where(f_hit, (f_code - 1) // (2 * N_DH), torch.full_like(f_code, 4))
        m_c01 = f_hit & (f_cut <= 1)
        m_c2 = f_hit & (f_cut == 2)
        m_c3 = f_hit & (f_cut >= 3)

        a_mask = a_valid[:, None] & p_valid[:, :, None]
        u_a = (atoms & a_mask).float()
        c_a = (core & atoms & a_mask).float()
        r_a = ((~atoms) & a_valid[:, None] & f_hit[:, :, None]).float()
        u_spec = u_a / u_a.sum(-1, keepdim=True).clamp(min=1.0)

        wq = torch.stack(
            [
                w_norm,
                w_norm * m_c01.float(),
                w_norm * m_c2.float(),
                w_norm * m_c3.float(),
                f_hit.float(),
                m_c01.float(),
                m_c2.float(),
            ],
            dim=1,
        )
        m1 = torch.bmm(wq, u_a)
        w_in_core = torch.bmm(w_norm[:, None], c_a).squeeze(1)
        w_in_spec = torch.bmm(w_norm[:, None], u_spec).squeeze(1)
        w_loss = torch.bmm(w_norm[:, None], r_a).squeeze(1)
        cnt_in = m1[:, 4]
        cnt_c01 = m1[:, 5]
        cnt_c2 = m1[:, 6]
        unexplained = (cnt_in < 0.5).float()
        only_3cut = ((cnt_in >= 0.5) & (cnt_c01 < 0.5) & (cnt_c2 < 0.5)).float()
        best_cut = torch.where(
            cnt_c01 >= 0.5,
            0.25,
            torch.where(cnt_c2 >= 0.5, 0.5, torch.where(cnt_in >= 0.5, 0.75, 1.0)),
        )
        atom_f = torch.stack(
            [
                m1[:, 0],
                w_in_core,
                w_in_spec,
                m1[:, 1],
                m1[:, 2],
                m1[:, 3],
                w_loss,
                torch.log1p(cnt_in) / 4.0,
                torch.log1p(cnt_c01) / 4.0,
                unexplained,
                only_3cut,
                best_cut,
            ],
            dim=-1,
        )
        ann_only = ann_matched & p_valid & ~f_hit
        unmatched = p_valid & ~f_hit & ~ann_matched
        w_hit = (w_norm * f_hit.float()).sum(-1, keepdim=True)
        err_mean = (w_norm * f_hit.float() * fstat[..., 2].float().abs()).sum(-1, keepdim=True) / w_hit.clamp(min=1e-6)
        c_cnt = c_a.sum(1)
        pair_f = torch.cat(
            [
                (w_norm * m_c01.float()).sum(-1, keepdim=True),
                (w_norm * m_c2.float()).sum(-1, keepdim=True),
                (w_norm * m_c3.float()).sum(-1, keepdim=True),
                w_hit,
                (w_norm * ann_only.float()).sum(-1, keepdim=True),
                (w_norm * unmatched.float()).sum(-1, keepdim=True),
                m_c01.float().sum(-1, keepdim=True) / n_peaks,
                m_c2.float().sum(-1, keepdim=True) / n_peaks,
                m_c3.float().sum(-1, keepdim=True) / n_peaks,
                f_hit.float().sum(-1, keepdim=True) / n_peaks,
                (cnt_in >= 0.5).float().sum(-1, keepdim=True) / n_atoms,
                (c_cnt >= 0.5).float().sum(-1, keepdim=True) / n_atoms,
                (cnt_c01 >= 0.5).float().sum(-1, keepdim=True) / n_atoms,
                err_mean,
            ],
            dim=-1,
        )

        dm_flat = diff_max.reshape(p_tot, a_eff, 1)
        diff_hit_u = torch.bmm(u_a, dm_flat).squeeze(-1) / u_a.sum(-1).clamp(min=1.0)
        diff_hit_c = torch.bmm(c_a, dm_flat).squeeze(-1) / c_a.sum(-1).clamp(min=1.0)
        diff_loss = torch.bmm(r_a, dm_flat).squeeze(-1) / r_a.sum(-1).clamp(min=1.0)

        eye_k = torch.eye(k_n, device=dev, dtype=torch.bool).unsqueeze(0)
        off_f = same_f & ~eye_k
        w_t = F.softmax(tan_mean.masked_fill(~off_f, -1e9) / 0.15, dim=-1) * off_f.float()
        w_t = w_t / w_t.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        fh_uk = f_hit.float().view(u_n, k_n, lq)
        rival_hit_gap = (fh_uk - torch.bmm(w_t, fh_uk)) * has_rival[:, :, None].float() * p_valid.float().view(u_n, k_n, lq)
        pk_diff_feat = torch.stack(
            [diff_hit_u, diff_hit_c, diff_loss, rival_hit_gap.reshape(p_tot, lq)], dim=-1
        )
        x = x + self.peak_diff_in(pk_diff_feat.to(x.dtype)) * p_valid[..., None].to(x.dtype)

        kv_atom_upd = self.cross.atom_cov(atom_f.to(kv.dtype)) * a_valid[..., None].to(kv.dtype)
        g_upd = self.cross.pair_summary(pair_f.to(kv.dtype))
        kv = kv + torch.cat([g_upd[:, None], kv_atom_upd], dim=1)
        x = x + F.pad(g_upd[:, None], (0, 0, 0, x.shape[1] - 1))

        x_m = x_valid.clone()
        x_m[:, 0] = True
        kv_m = kv_val.clone()
        kv_m[:, 0] = True
        self_mask = x_m[:, None, None, :]
        cross_mask = kv_m[:, None, None, :]
        x_m_uk = x_m.view(u_n, k_n, lq)

        s_mid = None
        last = len(self.cross.blocks) - 1
        for i, (cross_l, block_l) in enumerate(zip(self.cross.cross, self.cross.blocks, strict=True)):
            x = x + cross_l(x, kv, cross_mask)
            if i < last:
                kv = kv + self.cross.atom_cross[i](kv, x, self_mask)
            x = block_l(x, self_mask, queries=None)
            sk = str(i)
            if sk in self.peak_rival:
                x = self.peak_rival[sk](
                    x.view(u_n, k_n, lq, -1), x_m_uk, same_f, cand_valid, has_rival, log_nsame
                ).reshape(p_tot, lq, -1)
            if i == 1:
                with torch.autocast(dev.type, enabled=False):
                    s_mid = self.mid_score(self.mid_ln(x[:, 0].float())).squeeze(-1).view(u_n, k_n)
                    if self.cfg.logit_cap > 0.0:
                        s_mid = self.cfg.logit_cap * torch.tanh(s_mid / self.cfg.logit_cap)

        cls_peak = x[:, 0].view(u_n, k_n, -1)
        if s_mid is None:
            with torch.autocast(dev.type, enabled=False):
                s_mid = self.mid_score(self.mid_ln(cls_peak.float())).squeeze(-1)
                if self.cfg.logit_cap > 0.0:
                    s_mid = self.cfg.logit_cap * torch.tanh(s_mid / self.cfg.logit_cap)

        kv_atoms = self.atom_pool_ln(kv[:, 1:]) + self.atom_f_proj(atom_f.to(kv.dtype))
        kv_atoms_uk = kv_atoms.view(u_n, k_n, a_eff, -1)
        dw_comb = (0.5 * (diff_max + diff_sink)).to(kv.dtype) * atom_valid.to(kv.dtype)
        sw_comb = (1.0 - diff_max).clamp(min=0.0).to(kv.dtype) * atom_valid.to(kv.dtype)
        diff_pool = (kv_atoms_uk * dw_comb[..., None]).sum(dim=2) / dw_comb.sum(dim=2, keepdim=True).clamp(min=1e-4)
        shared_pool = (kv_atoms_uk * sw_comb[..., None]).sum(dim=2) / sw_comb.sum(dim=2, keepdim=True).clamp(min=1e-4)

        s_mid_det = s_mid.detach()
        m_sf = (same_f & cand_valid[:, :, None] & cand_valid[:, None, :]) | eye_k
        sm_mean = (s_mid_det[:, None, :] * m_sf.float()).sum(dim=-1) / m_sf.float().sum(dim=-1).clamp(min=1.0)
        s_mid_c = ((s_mid_det - sm_mean) / 3.0).clamp(-4.0, 4.0)

        pair_f_uk = pair_f.view(u_n, k_n, 14).to(cls_peak.dtype)
        cand_in = torch.cat([cls_peak, diff_pool, shared_pool, pair_f_uk, s_mid_c[..., None].to(cls_peak.dtype)], dim=-1)
        z = cls_peak + self.cand_fuse(cand_in)

        dp_n = _safe_l2_norm(diff_pool.float())
        sp_n = _safe_l2_norm(shared_pool.float())
        cp_n = _safe_l2_norm(cls_peak.float())
        cos_dp = torch.bmm(dp_n, dp_n.transpose(1, 2))
        cos_sp = torch.bmm(sp_n, sp_n.transpose(1, 2))
        cos_cp = torch.bmm(cp_n, cp_n.transpose(1, 2))
        s_mid_diff = torch.tanh((s_mid_det[:, :, None] - s_mid_det[:, None, :]) / 3.0)
        is_self = eye_k.expand(u_n, k_n, k_n).float()
        edge_f = torch.cat(
            [tan_7, cos_dp[..., None], cos_sp[..., None], cos_cp[..., None], s_mid_diff[..., None], is_self[..., None]],
            dim=-1,
        )
        edge_bias = self.edge_proj(edge_f.to(z.dtype)).permute(0, 3, 1, 2)

        for sb in self.set_blocks:
            z = sb(z, edge_bias, same_f, cand_valid, has_rival, log_nsame)

        with torch.autocast(dev.type, enabled=False):
            s_list = self.final_score(self.final_ln(z.float())).squeeze(-1)
            if self.cfg.logit_cap > 0.0:
                s_list = self.cfg.logit_cap * torch.tanh(s_list / self.cfg.logit_cap)
        return {
            "s_list": s_list,
            "s_mid": s_mid,
            "same_f": same_f,
            "has_rival": has_rival,
            "u": u_dict,
            "cand_state": z.detach(),
        }
