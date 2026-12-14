from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.core.molgraph import MAX_ATOMS, graph_bond_extra, graph_pairs
from casmi.core.spectra import LIB_INDEX, LIBS
from casmi.models.forward.model import ForwardConfig
from casmi.models.forward.model import MoleculeEncoder as GraphEncoder
from casmi.models.inverse.annotate import A_ERR, A_KIND, A_MATCHED, A_MATCHES, N_ELEMENTS
from casmi.models.inverse.atom_masks import unpack_atom_masks
from casmi.models.inverse.fingerprint import FP_DIM
from casmi.models.inverse.fragments import MAX_CUTS, N_DH, N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.nn.transformer import ReLU2, TransformerBlock


@dataclass
class InverseConfig:
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    d_embed: int = 512
    mol_hidden: int = 2048
    dropout: float = 0.1
    attn_dropout: float | None = None
    condition: str = "domain"
    lib_dropout: float = 0.1
    domain_dropout: float = 0.0
    serve_domain: str = ""
    n_adducts: int = 64
    n_fourier: int = 64
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True
    mol_tower: str = "fp"
    graph_d: int = 256
    graph_layers: int = 6
    graph_heads: int = 8
    cross_layers: int = 0
    cross_peaks: int = 64
    cross_heads: int = 8
    fragment_cuts: int = 0
    fragment_alternatives: int = 0
    cross_physics: bool = False
    cross_attn_gate: bool = False
    cross_curve: bool = False
    cross_logit_cap: float = 0.0
    cross_bit_dim: int = 0
    cross_kv_ffn: bool = False
    graph_fp_dropout: float = 0.0
    rich_bonds: bool = False
    source_prior: int = 0
    prior_hidden: int = 512

    def __post_init__(self):
        assert self.mol_tower in ("fp", "graph"), f"unknown mol_tower {self.mol_tower}"
        assert self.condition in ("domain", "physics"), f"unknown condition {self.condition}"
        assert self.condition == "domain" or (self.lib_dropout == 0 and self.domain_dropout == 0
                                              and self.serve_domain == ""), \
            "physics conditioning has no library or domain: lib_dropout, domain_dropout and serve_domain stay off"
        assert self.serve_domain == "" or self.serve_domain in DOMAIN_INDEX, f"unknown domain {self.serve_domain}"
        assert self.cross_layers == 0 or self.mol_tower == "graph", "the cross head reads the graph tower's atom states"
        assert self.fragment_cuts == 0 or (self.cross_layers and self.fragment_cuts <= MAX_CUTS)
        assert self.fragment_alternatives == 0 or (
            self.fragment_cuts and self.cross_peaks + 1 <= self.fragment_alternatives <= 32767)
        assert not self.cross_physics or (self.cross_layers and self.fragment_cuts and not self.fragment_alternatives)
        assert not self.cross_bit_dim or self.cross_physics
        assert not self.cross_kv_ffn or self.cross_physics
        assert self.source_prior == 0 or (self.lib_dropout == 0 and self.domain_dropout == 0
                                          and self.serve_domain == ""), \
            "a source prior reads every spectrum's own library and domain: no dropout or served domain"


TOWER_TOKENS = MAX_ATOMS + 1

class Fourier(nn.Module):
    def __init__(self, n: int, lo: float = 1e-3, hi: float = 2000.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), n))
        self.register_buffer("freq", 2 * math.pi / periods, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frac = x.double()[..., None] * (self.freq.double() * (0.5 / math.pi))
        ang = ((frac - frac.floor()) * (2.0 * math.pi)).float()
        return torch.cat([ang.sin(), ang.cos()], -1)


class SpectrumEncoder(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        d = cfg.d_model
        self.fourier = Fourier(cfg.n_fourier)
        self.peak_in = nn.Sequential(nn.Linear(4 * cfg.n_fourier + 2, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.physics = cfg.condition == "physics"
        self.redirectable = not self.physics
        if not self.physics:
            self.domain = nn.Embedding(len(DOMAINS), d)
            self.lib = nn.Embedding(len(LIBS), d)
            self.lib_dropout = cfg.lib_dropout
            self.domain_dropout = cfg.domain_dropout
            self.register_buffer("domain_as", torch.tensor(-1), persistent=False)
            self.register_buffer("lib_seen", torch.ones(len(LIBS), dtype=torch.bool))
            self.register_buffer("unseen_lib", torch.tensor(LIB_INDEX["unknown"]))
        self.cond = nn.Sequential(nn.Linear(2 * cfg.n_fourier + 4, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout, cfg.qk_norm, cfg.zero_init, cfg.relu2)
            for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.d_embed)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode(batch)[0]

    def encode(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        mz, inten, seg = batch["tok_mz"], batch["tok_int"], batch["tok_spec"].long()
        prec = batch["precursor_mz"]
        own = seg.clamp(min=0)
        loss = prec[own] - mz
        feats = torch.cat(
            [self.fourier(mz), self.fourier(loss), inten[..., None], torch.log(inten.clamp(min=1e-4))[..., None] / 10],
            -1,
        )
        tok = self.peak_in(feats)
        ce = batch["ce"]
        known = torch.isfinite(ce)
        has = known.any(1, keepdim=True).float()
        mean = torch.where(known, ce, torch.zeros_like(ce)).sum(1, keepdim=True) / known.sum(1, keepdim=True).clamp(min=1)
        spread = (torch.where(known, ce, -torch.inf).amax(1, keepdim=True) - torch.where(known, ce, torch.inf).amin(1, keepdim=True))
        spread = torch.where(has > 0, spread, torch.zeros_like(spread))
        cond_feats = [self.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()]
        adduct = torch.where(batch["adduct_id"] >= 0, batch["adduct_id"], self.adduct.num_embeddings - 1)
        c = self.cond(torch.cat(cond_feats, -1)) + self.adduct(adduct)
        if not self.physics:
            domain, lib = self._source(batch)
            c = c + self.domain(domain) + self.lib(lib)
        x = torch.where(batch["tok_cond"][..., None], c[own], tok)
        allowed = (seg[:, :, None] == seg[:, None, :])[:, None]
        for layer in self.layers:
            x = layer(x, allowed)
        x = self.ln(x).flatten(0, 1)
        if return_raw:
            raw = self.out(x[batch["spec_tok"].long()])
            return F.normalize(raw, dim=-1), x, raw
        return F.normalize(self.out(x[batch["spec_tok"].long()]), dim=-1), x

    def _source(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        lib = torch.where(self.lib_seen[batch["lib_id"]], batch["lib_id"], self.unseen_lib)
        domain = torch.where(self.domain_as >= 0, self.domain_as, batch["domain_id"].long())
        if self.training and self.lib_dropout > 0:
            lib = torch.where(torch.rand(lib.shape, device=lib.device) < self.lib_dropout, LIB_INDEX["unknown"], lib)
        if self.training and self.domain_dropout > 0:
            both = torch.rand(lib.shape, device=lib.device) < self.domain_dropout
            lib = torch.where(both, LIB_INDEX["unknown"], lib)
            domain = torch.where(both, DOMAIN_INDEX["unknown"], domain)
        return domain, lib

    def _sourced(self, what: str) -> None:
        if self.physics:
            raise ValueError(f"{what}: a physics-conditioned encoder has no library or domain conditioning")

    @torch.no_grad()
    def set_seen_libs(self, lib_ids: np.ndarray) -> None:
        self._sourced("set_seen_libs")
        seen = torch.zeros_like(self.lib_seen)
        seen[torch.as_tensor(np.unique(lib_ids), dtype=torch.long)] = True
        self.lib_seen.copy_(seen)

    @torch.no_grad()
    def condition_unseen_as(self, lib: str) -> None:
        self._sourced("condition_unseen_as")
        assert self.lib_seen[LIB_INDEX[lib]] or lib == "unknown", f"{lib} had no training spectra"
        self.unseen_lib.fill_(LIB_INDEX[lib])

    @torch.no_grad()
    def condition_domain_as(self, domain: str | None) -> None:
        self._sourced("condition_domain_as")
        self.domain_as.fill_(DOMAIN_INDEX[domain] if domain else -1)

    @torch.no_grad()
    def condition_all_as_unseen(self) -> None:
        if not self.physics:
            self.lib_seen.zero_()


def fingerprint_matrix(fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, n: int,
                       dtype: torch.dtype, bit_dropout: float = 0.0) -> torch.Tensor:
    x = torch.zeros(n, FP_DIM, dtype=dtype, device=fp_idx.device)
    if bit_dropout:
        values = F.dropout(torch.log1p(fp_val.float()), p=bit_dropout, training=True).to(dtype)
        return x.index_put_((fp_row.long(), fp_idx.long()), values)
    return x.index_put_((fp_row.long(), fp_idx.long()), torch.log1p(fp_val.float()).to(dtype))


class MoleculeEncoder(nn.Module):
    def __init__(self, cfg: InverseConfig, d_out: int | None = None):
        super().__init__()
        h = cfg.mol_hidden
        self.fp_bit_dropout = 0.0
        self.fp_weight = nn.Parameter(torch.randn(FP_DIM, h) / math.sqrt(150))
        self.bias = nn.Parameter(torch.zeros(h))
        self.net = nn.Sequential(
            nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.LayerNorm(h), nn.Linear(h, d_out or cfg.d_embed),
        )

    def features(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        dev = fp_idx.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.fp_weight.dtype
        if self.training and self.fp_bit_dropout:
            x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype, self.fp_bit_dropout) @ self.fp_weight + self.bias
        else:
            x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype) @ self.fp_weight + self.bias
        return self.net(x)

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        return F.normalize(self.features(fp_idx, fp_val, fp_row, fp_n), dim=-1)


class GraphTower(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.fp = MoleculeEncoder(cfg, cfg.graph_d)
        self.fp.fp_bit_dropout = cfg.graph_fp_dropout
        self.graph = GraphEncoder(ForwardConfig(d_model=cfg.graph_d, n_layers=cfg.graph_layers, n_heads=cfg.graph_heads,
                                                ffn_mult=cfg.ffn_mult, dropout=cfg.dropout, attn_dropout=cfg.attn_dropout,
                                                qk_norm=cfg.qk_norm, zero_init=cfg.zero_init, relu2=cfg.relu2),
                                  global_input=True)
        self.bond_extra = nn.Embedding(5, cfg.graph_heads, padding_idx=0) if cfg.rich_bonds else None
        if self.bond_extra is not None:
            nn.init.zeros_(self.bond_extra.weight)
        self.out = nn.Linear(cfg.graph_d, cfg.d_embed)

    def tokens(self, batch: dict[str, torch.Tensor], fp_n: int, fingerprint: bool = True,
               hide: torch.Tensor | None = None, unknown: torch.Tensor | None = None,
               pair: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if fingerprint:
            glob = self.fp.features(batch["fp_idx"], batch["fp_val"], batch["fp_row"], fp_n)
        else:
            glob = self.fp.net(self.fp.bias[None]).expand(fp_n, -1)
        pair = graph_pairs(batch) if pair is None else pair
        be_w = self.bond_extra.weight if self.bond_extra is not None else None
        be_c = graph_bond_extra(batch) if self.bond_extra is not None else None
        return self.graph(batch["g_feat"].long(), batch["g_kind"].long(), pair, batch["g_mol_tok"].long(), glob,
                          batch["g_mol"].long(), hide, unknown, bond_extra_weight=be_w, bond_extra_code=be_c)

    def forward(self, batch: dict[str, torch.Tensor], fp_n: int, *, return_raw: bool = False):
        x, g = self.tokens(batch, fp_n)
        states = x[batch["g_tok"].long()]
        valid = torch.arange(states.shape[1], device=states.device) < batch["g_len"][:, None]
        if return_raw:
            raw = self.out(g)
            return F.normalize(raw, dim=-1), states, valid, raw
        return F.normalize(self.out(g), dim=-1), states, valid


def annotation_features(ann: torch.Tensor) -> torch.Tensor:
    f, loss = ann[..., :N_ELEMENTS].float(), ann[..., N_ELEMENTS : 2 * N_ELEMENTS].float()
    kind = F.one_hot(ann[..., A_KIND].long(), 3).float()
    return torch.cat([torch.log1p(f), (f > 0).float(), torch.log1p(loss), (loss > 0).float(),
                      ann[..., A_MATCHED, None].float(), torch.log1p(ann[..., A_MATCHES, None].float()), kind,
                      ann[..., A_ERR, None].float() / 100], -1)


N_ANN_FEATURES = 4 * N_ELEMENTS + 6


class CrossAttention(nn.Module):
    def __init__(self, d: int, heads: int, qk_norm: bool, zero_init: bool):
        super().__init__()
        self.heads, self.qk_norm = heads, qk_norm
        self.ln_q, self.ln_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        P, Lq, d = x.shape
        h = self.heads
        q = self.q(self.ln_q(x)).view(P, Lq, h, d // h).transpose(1, 2)
        k, v = self.kv(self.ln_kv(kv)).view(P, -1, 2, h, d // h).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(a.transpose(1, 2).reshape(P, Lq, d))


def fragment_atoms(mask: torch.Tensor) -> torch.Tensor:
    atom = torch.arange(MAX_ATOMS, device=mask.device)
    return (torch.bitwise_right_shift(mask[..., atom // 64], atom % 64) & 1).bool()


class CrossHead(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        d = cfg.graph_d
        self.q_in = nn.Linear(cfg.d_model, d)
        self.ann_in = nn.Linear(N_ANN_FEATURES, d)
        self.curve_in = nn.Linear(5, d) if cfg.cross_curve else None
        if self.curve_in is not None:
            nn.init.zeros_(self.curve_in.weight)
            nn.init.zeros_(self.curve_in.bias)
        self.cfg_fragments = cfg.fragment_cuts
        self.cfg_alternatives = cfg.fragment_alternatives
        self.cfg_physics = cfg.cross_physics
        if cfg.fragment_cuts:
            self.frag_in = nn.Embedding(N_FRAGMENT_CODES, d)
            self.frag_stat = nn.Linear(N_FRAGMENT_STATS, d)
            self.frag_ln = nn.LayerNorm(d)
            self.frag_states = nn.Linear((3 if cfg.cross_physics else 2) * d, d)
            if cfg.zero_init:
                for w in (self.frag_in.weight, self.frag_stat.weight, self.frag_stat.bias, self.frag_states.weight,
                          self.frag_states.bias):
                    nn.init.zeros_(w)
            if cfg.fragment_alternatives:
                self.alt_error = nn.Linear(1, d)
                self.alt_attention = CrossAttention(d, cfg.cross_heads, cfg.qk_norm, cfg.zero_init)
        if cfg.cross_physics:
            self.atom_cov = nn.Linear(12, d)
            self.pair_summary = nn.Linear(14, d)
            if cfg.zero_init:
                for w in (self.atom_cov.weight, self.atom_cov.bias, self.pair_summary.weight, self.pair_summary.bias):
                    nn.init.zeros_(w)
            self.bit_summary = nn.Linear(cfg.cross_bit_dim, d) if cfg.cross_bit_dim > 0 else None
            if self.bit_summary is not None:
                nn.init.zeros_(self.bit_summary.weight)
                nn.init.zeros_(self.bit_summary.bias)
            self.atom_cross = nn.ModuleList(
                CrossAttention(d, cfg.cross_heads, cfg.qk_norm, cfg.zero_init)
                for _ in range(max(cfg.cross_layers - 1, 0))
            )
            if cfg.cross_kv_ffn:
                self.kv_ffn = nn.ModuleList(
                    nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 2 * d),
                        ReLU2() if cfg.relu2 else nn.GELU(),
                        nn.Linear(2 * d, d),
                    )
                    for _ in range(max(cfg.cross_layers - 1, 0))
                )
                if cfg.zero_init:
                    for ffn in self.kv_ffn:
                        nn.init.zeros_(ffn[-1].weight)
                        nn.init.zeros_(ffn[-1].bias)
                self.kv_ln = nn.LayerNorm(d)
                self.kv_out_proj = nn.Linear(d, d)
                nn.init.zeros_(self.kv_out_proj.weight)
                nn.init.zeros_(self.kv_out_proj.bias)
            else:
                self.kv_ffn = None
                self.kv_ln = None
                self.kv_out_proj = None
        else:
            self.bit_summary = None
            self.kv_ffn = None
            self.kv_ln = None
            self.kv_out_proj = None
        self.cross = nn.ModuleList(CrossAttention(d, cfg.cross_heads, cfg.qk_norm, cfg.zero_init)
                                   for _ in range(cfg.cross_layers))
        self.blocks = nn.ModuleList(TransformerBlock(d, cfg.cross_heads, cfg.ffn_mult, cfg.dropout, cfg.qk_norm,
                                                     cfg.zero_init, cfg.relu2, attn_dropout=cfg.attn_dropout,
                                                     attn_gate=cfg.cross_attn_gate)
                                    for _ in range(cfg.cross_layers))
        self.ln = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)
        self.logit_cap = float(cfg.cross_logit_cap)

    def queries(self, q: torch.Tensor, ann: torch.Tensor, frag: torch.Tensor | None = None,
                fstat: torch.Tensor | None = None, curve: torch.Tensor | None = None) -> torch.Tensor:
        x = self.q_in(q) + self.ann_in(annotation_features(ann))
        if self.curve_in is not None and curve is not None:
            x = x + self.curve_in(curve.to(x.dtype))
        assert (frag is None) == (self.cfg_fragments == 0), "fragment evidence is the model's input iff configured"
        return x if frag is None else x + self.frag_in(frag.long()) + self.frag_stat(fstat)

    def forward(self, x: torch.Tensor, x_valid: torch.Tensor, kv: torch.Tensor, kv_valid: torch.Tensor,
                atoms: torch.Tensor | None = None, alternatives: dict[str, torch.Tensor] | None = None,
                return_state: bool = False,
                physics: dict[str, torch.Tensor] | None = None,
                return_physics: bool = False) -> torch.Tensor | tuple[torch.Tensor, ...]:
        assert (atoms is None) == (self.cfg_fragments == 0), "fragment evidence is the model's input iff configured"
        assert (alternatives is None) == (self.cfg_alternatives == 0)
        assert (physics is None) == (not self.cfg_physics)
        phys_out: dict[str, torch.Tensor] | None = None
        if alternatives is not None:
            atoms = unpack_atom_masks(alternatives["mask"])[..., :kv.shape[1] - 1]
            inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]
            atom_valid = kv_valid.clone()
            atom_valid[:, 0] = False
            rest = atom_valid[:, None] & ~inside & inside.any(-1, keepdim=True)
            members = torch.stack([inside, rest], 1).to(kv.dtype)
            pooled = (members @ kv[:, None]) / members.sum(-1, keepdim=True).clamp(min=1)
            evidence = self.frag_states(self.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
            evidence = evidence + self.frag_in(alternatives["code"].long())
            evidence = evidence + self.alt_error(alternatives["error"][..., None])
            owner = alternatives["query"].long()
            allowed = owner[:, None, :] == torch.arange(x.shape[1], device=x.device)[None, :, None]
            allowed = allowed & inside.any(-1)[:, None, :]
            update = self.alt_attention(x, evidence, allowed[:, None])
            x = x + update * allowed.any(-1)[..., None]
        elif atoms is not None and physics is not None:
            atom_valid = kv_valid.clone()
            atom_valid[:, 0] = False
            a_valid = atom_valid[:, 1:]
            inside_u = F.pad(atoms, (1, 0)) & kv_valid[:, None]
            inside_c = F.pad(physics["core"], (1, 0)) & inside_u
            ambig = inside_u & ~inside_c
            matched = inside_u.any(-1, keepdim=True)
            rest = atom_valid[:, None] & ~inside_u & matched
            members = torch.stack([inside_c, ambig, rest], 1).to(kv.dtype)
            pooled = (members @ kv[:, None]) / members.sum(-1, keepdim=True).clamp(min=1)
            x = x + self.frag_states(self.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))

            p_valid = x_valid.clone()
            p_valid[:, 0] = False
            w_raw = physics["inten"].float().clamp(min=0.0) * p_valid.float()
            w_norm = w_raw / w_raw.sum(-1, keepdim=True).clamp(min=1e-6)
            n_peaks = p_valid.float().sum(-1, keepdim=True).clamp(min=1.0)
            n_atoms = a_valid.float().sum(-1, keepdim=True).clamp(min=1.0)

            f_code = physics["frag"].long()
            f_hit = (f_code > 0) & p_valid
            f_cut = torch.where(f_hit, (f_code - 1) // (2 * N_DH), torch.full_like(f_code, 4))
            m_c01 = f_hit & (f_cut <= 1)
            m_c2 = f_hit & (f_cut == 2)
            m_c3 = f_hit & (f_cut >= 3)

            a_mask = a_valid[:, None] & p_valid[:, :, None]
            u_a = (atoms & a_mask).float()
            c_a = (physics["core"] & atoms & a_mask).float()
            r_a = ((~atoms) & a_valid[:, None] & f_hit[:, :, None]).float()
            u_spec = u_a / u_a.sum(-1, keepdim=True).clamp(min=1.0)

            wq = torch.stack([
                w_norm,
                w_norm * m_c01.float(),
                w_norm * m_c2.float(),
                w_norm * m_c3.float(),
                f_hit.float(),
                m_c01.float(),
                m_c2.float(),
            ], dim=1)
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
                cnt_c01 >= 0.5, 0.25,
                torch.where(cnt_c2 >= 0.5, 0.5, torch.where(cnt_in >= 0.5, 0.75, 1.0)),
            )
            atom_f = torch.stack([
                m1[:, 0], w_in_core, w_in_spec, m1[:, 1], m1[:, 2], m1[:, 3], w_loss,
                torch.log1p(cnt_in) / 4.0, torch.log1p(cnt_c01) / 4.0, unexplained, only_3cut, best_cut,
            ], dim=-1)

            ann_only = physics["ann_matched"] & p_valid & ~f_hit
            unmatched = p_valid & ~f_hit & ~physics["ann_matched"]
            w_hit = (w_norm * f_hit.float()).sum(-1, keepdim=True)
            err_mean = (w_norm * f_hit.float() * physics["fstat"][..., 2].float().abs()).sum(-1, keepdim=True) / w_hit.clamp(min=1e-6)
            c_cnt = c_a.sum(1)
            pair_f = torch.cat([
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
            ], dim=-1)

            kv_atom_upd = self.atom_cov(atom_f.to(kv.dtype)) * a_valid[..., None].to(kv.dtype)
            g_upd = self.pair_summary(pair_f.to(kv.dtype))
            if self.bit_summary is not None:
                assert "bit_summary" in physics
                g_upd = g_upd + self.bit_summary(physics["bit_summary"].to(kv.dtype))
            kv = kv + torch.cat([g_upd[:, None], kv_atom_upd], dim=1)
            x = x + F.pad(g_upd[:, None], (0, 0, 0, x.shape[1] - 1))
            if return_physics:
                with torch.no_grad():
                    av_f = a_valid.float()[..., None]
                    den = av_f.sum(dim=1).clamp(min=1.0)
                    af_f = atom_f.float()
                    af_mean = (af_f * av_f).sum(dim=1) / den
                    af_var = ((af_f - af_mean[:, None, :]).square() * av_f).sum(dim=1) / den
                    af_q75 = af_mean + 0.6745 * af_var.clamp(min=0.0).sqrt()
                    af_max = af_f.masked_fill(~a_valid[..., None], -1e9).amax(dim=1)
                    af_max = torch.where(a_valid.any(dim=1, keepdim=True), af_max, torch.zeros_like(af_max))
                    phys_out = {
                        "pair_f": pair_f.detach().float(),
                        "atom_f_stats": torch.cat((af_mean, af_max, af_q75), dim=-1).detach().float(),
                    }
            del (
                atom_valid, a_valid, inside_u, inside_c, ambig, matched, rest, members, pooled,
                p_valid, w_raw, w_norm, n_peaks, n_atoms, f_code, f_hit, f_cut, m_c01, m_c2, m_c3,
                a_mask, u_a, c_a, r_a, u_spec, wq, m1, w_in_core, w_in_spec, w_loss,
                cnt_in, cnt_c01, cnt_c2, unexplained, only_3cut, best_cut, atom_f,
                ann_only, unmatched, w_hit, err_mean, c_cnt, pair_f, kv_atom_upd, g_upd,
            )
        elif atoms is not None:
            inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]
            matched = inside.any(-1, keepdim=True)
            atoms = kv_valid.clone()
            atoms[:, 0] = False
            rest = atoms[:, None] & ~inside & matched
            members = torch.stack([inside, rest], 1).to(kv.dtype)
            pooled = members @ kv[:, None] / members.sum(-1, keepdim=True).clamp(min=1)
            x = x + self.frag_states(self.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
        x_m = x_valid.clone()
        x_m[:, 0] = True
        kv_m = kv_valid.clone()
        kv_m[:, 0] = True
        self_mask = x_m[:, None, None, :]
        cross_mask = kv_m[:, None, None, :]
        last = len(self.blocks) - 1
        for i, (cross, block) in enumerate(zip(self.cross, self.blocks, strict=True)):
            x = x + cross(x, kv, cross_mask)
            if self.cfg_physics and i < last:
                kv = kv + self.atom_cross[i](kv, x, self_mask)
                if self.kv_ffn is not None:
                    kv = kv + self.kv_ffn[i](kv)
            x = block(x, self_mask, queries=1 if i == last else None)
        with torch.autocast(x.device.type, enabled=False):
            state = self.ln(x[:, 0].float())
            if self.kv_out_proj is not None:
                state = state + self.kv_out_proj(self.kv_ln(kv[:, 0].float()))
            logit = self.score(state).squeeze(-1)
            if self.logit_cap > 0.0:
                logit = self.logit_cap * torch.tanh(logit / self.logit_cap)
            if return_physics:
                if phys_out is None:
                    p_n = logit.shape[0]
                    phys_out = {
                        "pair_f": torch.zeros((p_n, 14), device=logit.device, dtype=torch.float32),
                        "atom_f_stats": torch.zeros((p_n, 36), device=logit.device, dtype=torch.float32),
                    }
                return (logit, state, phys_out) if return_state else (logit, phys_out)
            return (logit, state) if return_state else logit


class SourceEmbedding(nn.Module):
    redirectable = False

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.table = nn.Embedding(len(LIBS) * len(DOMAINS), cfg.source_prior)

    def encode(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        e = self.table(batch["lib_id"].long() * len(DOMAINS) + batch["domain_id"].long())
        return (e, None, e) if return_raw else (e, None)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode(batch)[0]


class FingerprintPrior(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        h = cfg.prior_hidden
        self.fp_bit_dropout = 0.0
        self.fp_weight = nn.Parameter(torch.randn(FP_DIM, h) / math.sqrt(150))
        self.bias = nn.Parameter(torch.zeros(h))
        self.net = nn.Sequential(nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, cfg.source_prior))

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        dev = fp_idx.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.fp_weight.dtype
        dropout = self.fp_bit_dropout if self.training else 0.0
        x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype, dropout)
        return self.net(x @ self.fp_weight + self.bias)


class InverseModel(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.source_prior:
            self.spec, self.mol, self.cross = SourceEmbedding(cfg), FingerprintPrior(cfg), None
            self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=False)
            return
        self.spec = SpectrumEncoder(cfg)
        self.mol = MoleculeEncoder(cfg) if cfg.mol_tower == "fp" else GraphTower(cfg)
        self.cross = CrossHead(cfg) if cfg.cross_layers else None
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)

    def molecules(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        n = batch["mol_valid"].shape[0]
        if isinstance(self.mol, FingerprintPrior):
            h = self.mol(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n)
            return (h, None, None, h) if return_raw else (h, None, None)
        if isinstance(self.mol, GraphTower):
            if return_raw:
                return self.mol(batch, n, return_raw=True)
            return self.mol(batch, n)
        if return_raw:
            raw = self.mol.features(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n)
            return F.normalize(raw, dim=-1), None, None, raw
        return self.mol(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n), None, None

    def forward(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False) -> dict[str, torch.Tensor]:
        if return_raw:
            spec, tokens, spec_raw = self.spec.encode(batch, return_raw=True)
            mol, states, valid, mol_raw = self.molecules(batch, return_raw=True)
            out = {"spec": spec, "mol": mol, "spec_raw": spec_raw, "mol_raw": mol_raw}
        else:
            spec, tokens = self.spec.encode(batch)
            mol, states, valid = self.molecules(batch)
            out = {"spec": spec, "mol": mol}
        if self.cfg.source_prior and self.cfg.cross_layers:
            own = batch["pair_mol"].long() if "pair_mol" in batch else \
                torch.arange(mol.shape[0] - 1, device=mol.device).view(spec.shape[0], -1)
            with torch.autocast(spec.device.type, enabled=False):
                out["cross"] = (spec.float()[:, None] * mol.float()[own]).sum(-1)
        if self.cross is not None:
            S, Lq = batch["x_tok"].shape
            if "pair_mol" in batch:
                C = batch["pair_mol"].shape[1]
                pair_mol = batch["pair_mol"].long().flatten()
                states, valid = states[pair_mol], valid[pair_mol]
            else:
                C = (mol.shape[0] - 1) // S
            frag, fstat, atoms = batch.get("x_frag"), batch.get("x_fstat"), batch.get("x_fatoms")
            x = self.cross.queries(tokens[batch["x_tok"].long()][:, None], batch["x_ann"], frag, fstat).flatten(0, 1)
            x_valid = (torch.arange(Lq, device=x.device) < batch["x_len"][:, None])[:, None].expand(S, C, Lq).flatten(0, 1)
            alternatives = None
            if self.cfg.fragment_alternatives:
                alternatives = {k: batch[f"x_alt_{k}"].flatten(0, 1)
                                for k in ("query", "code", "error", "mask")}
            logits = self.cross(x, x_valid, states[: S * C], valid[: S * C],
                                None if atoms is None else atoms.flatten(0, 1), alternatives)
            out["cross"] = logits.view(S, C)
        return out


def hidden_matrices(model: InverseModel, adam_io: bool = False) -> list[nn.Parameter]:
    io = {id(p) for p in io_matrices(model)} if adam_io else set()
    return [m.weight for m in model.modules()
            if isinstance(m, nn.Linear) and min(m.weight.shape) >= 16 and id(m.weight) not in io]


def io_matrices(model: InverseModel) -> list[nn.Parameter]:
    out = []
    spec, mol, cross = model.spec, model.mol, model.cross
    if isinstance(spec, SpectrumEncoder):
        out += [spec.peak_in[0].weight, spec.cond[0].weight, spec.out.weight]
    if isinstance(mol, GraphTower):
        if isinstance(mol.out, nn.Linear):
            out.append(mol.out.weight)
    elif isinstance(mol, MoleculeEncoder):
        out.append(mol.net[-1].weight)
    if cross is not None:
        out.append(cross.ann_in.weight)
    return out
