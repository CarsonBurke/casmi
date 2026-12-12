from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.aligned.annotate import ALTS, ISO_KINDS
from casmi.core.chem import ELEMENT_MASSES, ELEMENTS
from casmi.models.denovo.model import DecodeCache, DecoderBlock, cached_cross_attention, count_features
from casmi.models.denovo.tokens import HEAVY, Vocab
from casmi.models.inverse.annotate import MAX_MATCHES
from casmi.core.spectra import MAX_CE_VALUES
from casmi.nn.transformer import ReLU2, TransformerBlock

N_ELEMENTS = len(ELEMENTS)
HEAVY_COLUMNS = tuple(ELEMENTS.index(e) for e in HEAVY)
ABSENT = 255
ENERGY_BANDS = 8
EVIDENCE = ("source", "s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind")
CONTEXT_FIELDS = ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")
LOSSLESS_PEAKS = 182
ROTARY_PERIODS = (5e-3, 2000.0)
PHASE_MASSES = 8192


def context_len(bucket_length: int) -> int:
    if bucket_length <= 56:
        return 64
    if bucket_length <= 88:
        return 96
    return 128


def evidence_fields(config: WriterConfig) -> tuple[str, ...]:
    return (*EVIDENCE, "p_sw") if config.lossless else EVIDENCE


def context_fields(config: WriterConfig) -> tuple[str, ...]:
    return CONTEXT_FIELDS if config.context > 0 else ()


def c_feat_dim(config: WriterConfig) -> int:
    return 6 if config.context_v2 else 4


def _rotary_freqs(heads: int, pairs: int) -> torch.Tensor:
    lo, hi = ROTARY_PERIODS
    periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), heads * pairs, dtype=torch.float64))
    return (2 * math.pi / periods).view(pairs, heads).T.contiguous()


def _phase_table(freqs: torch.Tensor) -> torch.Tensor:
    cycles = freqs.reshape(-1).double() / (2 * math.pi)
    k = torch.arange(PHASE_MASSES, dtype=torch.float64)[:, None]
    return torch.remainder(k * cycles, 1.0).float()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_heads: int) -> torch.Tensor:
    p = cos.shape[-1]
    if p == 0 or rot_heads == 0:
        return x
    r = x[:, :rot_heads].float()
    x1, x2, x_rest = r[..., :p], r[..., p : 2 * p], r[..., 2 * p :]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x_rest], -1).to(x.dtype)
    if rot_heads == x.shape[1]:
        return rot
    return torch.cat([rot, x[:, rot_heads:]], 1)


class RotaryEncoderBlock(TransformerBlock):
    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float = 0.0, rot_heads: int = 0):
        super().__init__(d, heads, ffn_mult, dropout)
        self.rot_heads = rot_heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor | None = None,
                sin: torch.Tensor | None = None) -> torch.Tensor:
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        if cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin, self.rot_heads)
            k = _apply_rope(k, cos, sin, self.rot_heads)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self._drop(self.out(a.transpose(1, 2).reshape(B, N, d)), p)
        return x + self.mlp_branch(x)


class ContextAttention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def project_context(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = context.shape
        k, v = self.kv(context).view(b, n, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return F.rms_norm(k, (k.shape[-1],)).to(v.dtype), v

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor,
                owner: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        k, v = self.project_context(context)
        some = mask.any(1)
        safe_mask = mask | ~some[:, None]
        if owner is not None:
            k, v, safe_mask, some = k[owner], v[owner], safe_mask[owner], some[owner]
        q = F.rms_norm(self.q(self.ln(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2), (d // self.heads,)).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask[:, None, None, :])
        return self.out(a.transpose(1, 2).reshape(b, n, d)) * some[:, None, None]

    def step(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor], safe_mask: torch.Tensor,
             some: torch.Tensor, *, draws: int = 1, grouped: bool = False) -> torch.Tensor:
        b, n, d = x.shape
        k, v = kv
        q = F.rms_norm(self.q(self.ln(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2), (d // self.heads,)).to(v.dtype)
        a = cached_cross_attention(q, (k, v), safe_mask, draws=draws, grouped=grouped)
        out = self.out(a.transpose(1, 2).reshape(b, n, d))
        if draws > 1:
            return (out.reshape(some.shape[0], draws, n, d) * some[:, None, None, None]).reshape(b, n, d)
        return out * some[:, None, None]


@dataclass
class WriterConfig:
    vocab: int = 52
    pad: int = 0
    adducts: int = 32
    d: int = 512
    heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    max_len: int = 162
    spectra: int = 9
    peaks: int = 118
    alts: int = ALTS
    d_alt: int = 128
    mass_bands: int = 32
    sources: int = 1
    annotated: bool = True
    board: int = 0
    energies: int = 1
    lossless: bool = False
    context: int = 0
    context_layers: int = 2
    context_v2: bool = False
    parent_context: bool = False
    formula_head: bool = False

    @property
    def memory(self) -> int:
        return 1 + self.spectra + self.peaks


class MassFeatures(nn.Module):
    def __init__(self, bands: int, shortest: float = 0.02, longest: float = 2000.0):
        super().__init__()
        periods = torch.logspace(math.log10(shortest), math.log10(longest), bands)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)

    def forward(self, mass: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            phase = mass.double()[..., None] * self.omega.double()
            return torch.cat([phase.sin(), phase.cos()], -1).float()


FORMULA_COUNT_CAP = 192


class FormulaBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4, ffn_mult: int = 2):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln_cross = nn.LayerNorm(d)
        self.cross_q = nn.Linear(d, d)
        self.cross_kv = nn.Linear(d, 2 * d)
        self.cross_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * ffn_mult), ReLU2(), nn.Linear(d * ffn_mult, d))

    def forward(self, x: torch.Tensor, mem: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (self.hd,)).to(v.dtype), F.rms_norm(k, (self.hd,)).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        qc = F.rms_norm(self.cross_q(self.ln_cross(x)).view(b, n, self.heads, self.hd).transpose(1, 2), (self.hd,))
        mk, mv = self.cross_kv(mem).view(b, mem.shape[1], 2, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        mk = F.rms_norm(mk, (self.hd,)).to(mv.dtype)
        ac = F.scaled_dot_product_attention(qc.to(mv.dtype), mk, mv, attn_mask=mask[:, None, None, :])
        x = x + self.cross_out(ac.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.ln2(x))


class FormulaHead(nn.Module):
    def __init__(self, d_mem: int, d_f: int = 256, heads: int = 4, layers: int = 2):
        super().__init__()
        self.mem_proj = nn.Linear(d_mem, d_f)
        self.count_emb = nn.Embedding(FORMULA_COUNT_CAP + 1, d_f)
        self.elem_pos = nn.Embedding(N_ELEMENTS, d_f)
        self.blocks = nn.ModuleList(FormulaBlock(d_f, heads=heads, ffn_mult=2) for _ in range(layers))
        self.norm = nn.LayerNorm(d_f)
        self.output = nn.Linear(d_f, FORMULA_COUNT_CAP)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, counts: torch.Tensor, mem: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B = counts.shape[0]
        bos = torch.full((B, 1), FORMULA_COUNT_CAP, dtype=torch.long, device=counts.device)
        inp = torch.cat([bos, counts[:, :-1].long().clamp(0, FORMULA_COUNT_CAP - 1)], dim=1)
        pos = torch.arange(N_ELEMENTS, device=counts.device)
        x = self.count_emb(inp) + self.elem_pos(pos)
        m = self.mem_proj(mem)
        for blk in self.blocks:
            x = blk(x, m, mask)
        return self.output(self.norm(x))


class Writer(nn.Module):
    def __init__(self, config: WriterConfig, vocab: Vocab):
        super().__init__()
        c = self.config = config
        if c.d % c.heads:
            raise ValueError("model width must be divisible by attention heads")
        if c.parent_context and c.context != 4:
            raise ValueError("the paired parent writer requires four context slots")
        if (c.vocab, c.pad) != (len(vocab.tokens), vocab.pad):
            raise ValueError("config and vocabulary disagree")
        self.register_buffer("token_atoms", torch.as_tensor(vocab.atoms(), dtype=torch.float32), persistent=False)
        self.register_buffer("element_mass", torch.as_tensor(np.asarray(ELEMENT_MASSES), dtype=torch.float64), persistent=False)
        self.register_buffer("heavy_columns", torch.as_tensor(HEAVY_COLUMNS), persistent=False)
        self.mass = MassFeatures(c.mass_bands, shortest=1e-3 if c.lossless else 0.02)
        m = 2 * c.mass_bands
        self.formula = nn.Linear(2 * N_ELEMENTS + m, c.d)
        self.adduct = nn.Embedding(c.adducts, c.d)
        self.slot = nn.Embedding(c.spectra, c.d)
        if not 1 <= c.energies <= MAX_CE_VALUES:
            raise ValueError(f"a spectrum holds 1 to {MAX_CE_VALUES} collision energies")
        if c.energies > 1:
            self.energy = MassFeatures(ENERGY_BANDS, 8.0, 1000.0)
            self.acquisition = nn.Linear(1 + 2 * ENERGY_BANDS + 2 + m, c.d)
        else:
            self.acquisition = nn.Linear(2 + m, c.d)
        self.source = nn.Embedding(c.sources, c.d) if c.sources > 1 else None
        if self.source is not None:
            nn.init.zeros_(self.source.weight)
        kind_dim = ISO_KINDS if c.lossless else 2
        self.alt = nn.Sequential(nn.Linear(4 * N_ELEMENTS + 1 + kind_dim, c.d_alt), ReLU2())
        self.alt_rank = nn.Parameter(torch.zeros(c.alts, c.d_alt))
        peak_scalars = 4 if c.lossless else 2
        self.peak = nn.Linear(c.alts * c.d_alt + 2 * m + peak_scalars, c.d)
        self.fits = nn.Embedding(MAX_MATCHES + 1, c.d)
        for table in (self.adduct, self.slot, self.fits):
            nn.init.normal_(table.weight, std=c.d ** -0.5)
        if c.lossless:
            self.breakdown = nn.Linear(c.d, c.d)
            nn.init.zeros_(self.breakdown.weight)
            nn.init.zeros_(self.breakdown.bias)
            self.rot_heads = c.heads - 2 if c.heads >= 4 else c.heads
            self.rot_pairs = (c.d // c.heads) // 4
            if self.rot_heads > 0 and self.rot_pairs > 0:
                freqs = _rotary_freqs(self.rot_heads, self.rot_pairs)
                self.register_buffer("rot_phase", _phase_table(freqs), persistent=False)
                self.register_buffer("rot_cycles", (freqs.reshape(-1) / (2 * math.pi)).float(), persistent=False)
            self.encoder = nn.ModuleList(
                RotaryEncoderBlock(c.d, c.heads, c.ffn_mult, c.dropout, rot_heads=self.rot_heads)
                for _ in range(c.enc_layers)
            )
        else:
            self.breakdown = None
            self.rot_heads = 0
            self.rot_pairs = 0
            self.encoder = nn.ModuleList(TransformerBlock(c.d, c.heads, c.ffn_mult, c.dropout) for _ in range(c.enc_layers))
        self.encoder_norm = nn.LayerNorm(c.d)
        self.token = nn.Embedding(c.vocab, c.d, padding_idx=c.pad)
        self.position = nn.Embedding(c.max_len, c.d)
        self.remaining = nn.Linear(2 * len(HEAVY), c.d)
        self.decoder = nn.ModuleList(DecoderBlock(c) for _ in range(c.dec_layers))
        self.decoder_norm = nn.LayerNorm(c.d)
        self.output = nn.Linear(c.d, c.vocab, bias=False)
        self.output.weight = self.token.weight
        if c.board:
            self.board_norm = nn.LayerNorm(c.d)
            nn.init.constant_(self.board_norm.weight, c.d ** -0.5)
            self.board_slot = nn.Embedding(c.board, c.d)
            self.board_ruled = nn.Embedding(2, c.d)
            for table in (self.board_slot, self.board_ruled):
                nn.init.normal_(table.weight, std=c.d ** -0.5)
        self.ctx_layer_idx: tuple[int, ...] = tuple(range(1, c.dec_layers, 2)) if c.context else ()
        self.ctx_layer_map: dict[int, int] = {layer: idx for idx, layer in enumerate(self.ctx_layer_idx)}
        if c.context:
            self.d_ctx = c.d // 2
            ctx_heads = max(2, c.heads // 2)
            self.peak_analog_in = nn.Sequential(nn.Linear(4, 64), ReLU2())
            self.peak_analog_slot = nn.Embedding(c.context, 64)
            nn.init.normal_(self.peak_analog_slot.weight, std=64 ** -0.5)
            self.peak_analog_out = nn.Linear(64, c.d)
            nn.init.zeros_(self.peak_analog_out.weight)
            nn.init.zeros_(self.peak_analog_out.bias)
            self.ctx_tok = nn.Embedding(c.vocab, self.d_ctx, padding_idx=c.pad)
            self.ctx_next = nn.Embedding(c.vocab, self.d_ctx, padding_idx=c.pad)
            self.ctx_pos = nn.Embedding(c.max_len, self.d_ctx)
            self.ctx_slot = nn.Embedding(c.context, self.d_ctx)
            for table in (self.ctx_tok, self.ctx_next, self.ctx_pos, self.ctx_slot):
                nn.init.normal_(table.weight, std=self.d_ctx ** -0.5)
            with torch.no_grad():
                self.ctx_tok.weight[c.pad].zero_()
                self.ctx_next.weight[c.pad].zero_()
            cf_dim = c_feat_dim(c)
            self.ctx_meta = nn.Linear(4 * N_ELEMENTS + m + 1 + cf_dim, self.d_ctx)
            self.ctx_conserved = nn.Linear(c.d, self.d_ctx)
            self.ctx_shifted = nn.Linear(c.d, self.d_ctx)
            if c.context_v2:
                self.ctx_unexplained = nn.Linear(c.d, self.d_ctx)
                self.ctx_kind = nn.Embedding(2, self.d_ctx)
                nn.init.normal_(self.ctx_kind.weight, std=self.d_ctx ** -0.5)
            self.ctx_encoder = nn.ModuleList(
                TransformerBlock(self.d_ctx, ctx_heads, ffn_mult=2, dropout=c.dropout)
                for _ in range(c.context_layers)
            )
            self.ctx_norm = nn.LayerNorm(self.d_ctx)
            self.ctx_out = nn.Linear(self.d_ctx, c.d)
            self.ctx_gate = nn.Sequential(nn.Linear(cf_dim + 2, 32), ReLU2(), nn.Linear(32, 1))
            nn.init.constant_(self.ctx_gate[-1].bias, -1.0)
            self.ctx_attn = nn.ModuleList(ContextAttention(c.d, c.heads) for _ in self.ctx_layer_idx)
        else:
            self.d_ctx = 0
        if c.formula_head:
            self.formula_unknown = nn.Parameter(torch.randn(c.d) * (c.d ** -0.5))
            self.formula_head = FormulaHead(c.d, d_f=min(256, c.d), heads=min(4, c.heads), layers=2)
            default_lines = torch.zeros((c.adducts, 2), dtype=torch.float64)
            default_lines[:, 1] = 1.0
            self.register_buffer("adduct_line", default_lines, persistent=True)
        else:
            self.formula_unknown = None
            self.formula_head = None

    def set_adduct_lines(self, lines: np.ndarray) -> None:
        if not self.config.formula_head:
            return
        t = torch.as_tensor(lines, dtype=torch.float64, device=self.adduct_line.device)
        n = min(t.shape[0], self.adduct_line.shape[0])
        self.adduct_line[:n].copy_(t[:n])

    def neutral_mass_from_pmz(self, s_adduct: torch.Tensor, s_pmz: torch.Tensor) -> torch.Tensor:
        with torch.autocast(s_pmz.device.type, enabled=False):
            valid = s_adduct >= 0
            ad = s_adduct.clamp(min=0, max=self.adduct_line.shape[0] - 1).long()
            off = self.adduct_line[ad, 0]
            scl = self.adduct_line[ad, 1].clamp(min=0.1)
            m_slot = ((s_pmz.double() - off) / scl).clamp(min=0.0) * valid.double()
            return m_slot.sum(-1) / valid.double().sum(-1).clamp(min=1.0)

    def hidden_matrices(self) -> list[nn.Parameter]:
        stacks = [self.encoder, self.decoder]
        if self.config.context:
            stacks.extend([self.ctx_encoder, self.ctx_attn])
        if self.config.formula_head:
            stacks.append(self.formula_head.blocks)
        return [m.weight for stack in stacks for m in stack.modules() if isinstance(m, nn.Linear)]

    def heavy(self, formula: torch.Tensor) -> torch.Tensor:
        return formula.float().index_select(-1, self.heavy_columns)

    def _formula_token(self, formula: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            mass = (formula.double() * self.element_mass).sum(-1)
        return self.formula(torch.cat([count_features(formula.float()), self.mass(mass)], -1))

    def _rotary(self, mz: torch.Tensor, apply_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        if not self.config.lossless or self.rot_heads == 0 or self.rot_pairs == 0:
            return None, None
        with torch.autocast(mz.device.type, enabled=False):
            m = mz.clamp(min=0.0, max=PHASE_MASSES - 1e-3)
            k = torch.floor(m)
            frac = (m - k).float()
            ph = self.rot_phase[k.long()] + frac[..., None] * self.rot_cycles
            ang = (2 * math.pi) * (ph - torch.floor(ph))
            ang = ang.view(*mz.shape, self.rot_heads, self.rot_pairs).permute(0, 2, 1, 3)
            active = apply_rot[:, None, :, None]
            cos = torch.where(active, ang.cos(), 1.0)
            sin = torch.where(active, ang.sin(), 0.0)
            return cos, sin

    def _run(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor | None = None,
             sin: torch.Tensor | None = None) -> torch.Tensor:
        attn_mask = mask[:, None, None, :]
        for block in self.encoder:
            if cos is not None:
                x = block(x, attn_mask, cos, sin)
            else:
                x = block(x, attn_mask)
        return self.encoder_norm(x)

    def encode_formula(self, formula: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._formula_token(formula)[:, None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return self._run(x, mask), mask

    def _energies(self, s_ce: torch.Tensor) -> torch.Tensor:
        known = s_ce.isfinite()
        ce = torch.where(known, s_ce, 0.0).float().clamp(min=0)
        if self.config.energies == 1:
            return torch.cat([torch.log1p(ce) / 5, known.float()], -1)
        each = torch.cat([torch.log1p(ce)[..., None] / 5, self.energy(ce)], -1) * known[..., None]
        n = known.sum(-1, keepdim=True).float()
        return torch.cat([each.sum(-2) / n.clamp(min=1), (n > 0).float(), n / self.config.energies], -1)

    def encode(self, formula: torch.Tensor, source: torch.Tensor, s_adduct: torch.Tensor, s_ce: torch.Tensor, s_pmz: torch.Tensor,
               p_slot: torch.Tensor, p_mz: torch.Tensor, p_w: torch.Tensor, p_n: torch.Tensor, p_alt: torch.Tensor,
               p_err: torch.Tensor, p_kind: torch.Tensor, board: torch.Tensor | None = None,
               ruled: torch.Tensor | None = None, p_sw: torch.Tensor | None = None,
               p_analog: torch.Tensor | None = None, c_idx: torch.Tensor | None = None,
               c_present: torch.Tensor | None = None, blind_mass: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        total = torch.zeros_like(formula, dtype=torch.float32) if blind_mass is not None else formula.float()
        spectrum = s_adduct >= 0
        spec = self.acquisition(torch.cat([self._energies(s_ce), self.mass(s_pmz)], -1))
        spec = spec + self.adduct(s_adduct.clamp(min=0).long()) + self.slot.weight
        if self.source is not None:
            spec = spec + self.source(source.long())[:, None]

        peak = p_slot != ABSENT
        slot = torch.where(peak, p_slot, 0).long()
        fits = p_n.long() if (c.annotated and blind_mass is None) else torch.zeros_like(p_n, dtype=torch.long)
        present = torch.arange(c.alts, device=p_n.device) < fits[..., None]
        ion = p_alt.float()
        loss = total[:, None, None, :] - ion
        kind_dim = ISO_KINDS if c.lossless else 2
        kind_oh = F.one_hot(p_kind.long().clamp(0, kind_dim - 1), kind_dim).float()
        alt = self.alt(torch.cat([count_features(ion), count_features(loss), p_err.float()[..., None] / 100,
                                  kind_oh], -1))
        alt = (alt + self.alt_rank) * present[..., None]
        pmz = s_pmz.gather(1, slot)
        weight = p_w.float()
        if c.lossless:
            if p_sw is None:
                sw = F.one_hot(slot, c.spectra).float() * (weight * peak.float())[..., None]
            else:
                sw = p_sw.float() * peak[..., None].float()
            sw_pos = (sw > 0).float()
            w_norm = sw / sw.sum(-1, keepdim=True).clamp(min=1e-6)
            p_norm = sw_pos / sw_pos.sum(-1, keepdim=True).clamp(min=1.0)
            spec_w = torch.bmm(w_norm.to(spec.dtype), spec)
            spec_p = torch.bmm(p_norm.to(spec.dtype), spec)
            peak_adduct = s_adduct.gather(1, slot)
            same_adduct = ((s_adduct[:, None, :] == peak_adduct[:, :, None]) & spectrum[:, None, :]).float()
            n_group = same_adduct.sum(-1).clamp(min=1.0)
            frac_present = (sw_pos.sum(-1) / n_group).clamp(0.0, 1.0)
            sw_mean = (sw * same_adduct).sum(-1) / n_group
            sw_var = ((sw - sw_mean[..., None]).square() * same_adduct).sum(-1) / n_group
            sw_std = torch.sqrt(sw_var + 1e-12) - 1e-6
            log_w = torch.log(weight.clamp(min=1e-4)) / 4
            x = self.peak(torch.cat([alt.flatten(2), self.mass(p_mz), self.mass(pmz - p_mz), weight[..., None],
                                     log_w[..., None], frac_present[..., None], sw_std[..., None]], -1))
            x = x + self.fits(fits) + spec_w + self.breakdown(spec_w - spec_p)
        else:
            x = self.peak(torch.cat([alt.flatten(2), self.mass(p_mz), self.mass(pmz - p_mz), weight[..., None],
                                     torch.log(weight.clamp(min=1e-3))[..., None] / 4], -1))
            x = x + self.fits(fits) + spec.gather(1, slot[..., None].expand(-1, -1, c.d))

        if c.context and p_analog is not None:
            pa = self.peak_analog_in(p_analog.float()) + self.peak_analog_slot.weight[None, None, :, :]
            if c.parent_context:
                physical = (p_analog[..., 0] > 0) | (p_analog[..., 2] > 0)
                if c_present is not None:
                    physical = physical & c_present[:, None]
                pa = pa * physical[..., None].to(pa.dtype)
                pa_out = self.peak_analog_out(pa.sum(dim=2)).to(x.dtype)
                pa_out = pa_out * physical.any(dim=2, keepdim=True).to(x.dtype)
            else:
                if c_present is not None:
                    pa = pa * c_present[:, None, :, None].to(pa.dtype)
                pa_out = self.peak_analog_out(pa.sum(dim=2)).to(x.dtype)
                if c_present is not None:
                    pa_out = pa_out * c_present.any(dim=1)[:, None, None].to(x.dtype)
            if c_idx is not None:
                pa_out = pa_out * peak[c_idx][..., None].to(x.dtype)
                x = x.index_add(0, c_idx.long(), pa_out)
            else:
                x = x + pa_out * peak[..., None].to(x.dtype)

        if blind_mass is not None:
            f_tok = self.formula(torch.cat([count_features(total), self.mass(blind_mass)], -1))
            if self.formula_unknown is not None:
                f_tok = f_tok + self.formula_unknown.to(f_tok.dtype)
        else:
            f_tok = self._formula_token(formula)
        memory = torch.cat([f_tok[:, None], spec, x], 1)
        mask = torch.cat([torch.ones_like(spectrum[:, :1]), spectrum, peak], 1)
        if board is not None:
            guesses, length = board.shape[1:]
            board = board.long()
            y = self.board_norm(self.token(board) + self.position.weight[:length])
            y = y + self.board_slot.weight[:guesses, None] + self.board_ruled(ruled.long())[:, :, None]
            memory = torch.cat([memory, y.flatten(1, 2)], 1)
            mask = torch.cat([mask, (board != c.pad).flatten(1)], 1)
        if c.lossless:
            B = formula.shape[0]
            zero_f = s_pmz.new_zeros((B, 1))
            mz_parts = [zero_f, torch.where(spectrum, s_pmz, 0.0), torch.where(peak, p_mz, 0.0)]
            rot_parts = [torch.zeros((B, 1), dtype=torch.bool, device=formula.device), spectrum, peak]
            if board is not None:
                b_len = board.shape[1] * board.shape[2]
                mz_parts.append(s_pmz.new_zeros((B, b_len)))
                rot_parts.append(torch.zeros((B, b_len), dtype=torch.bool, device=formula.device))
            cos, sin = self._rotary(torch.cat(mz_parts, 1), torch.cat(rot_parts, 1))
            return self._run(memory, mask, cos, sin), mask
        return self._run(memory, mask), mask

    def encode_context(self, formula_q: torch.Tensor, memory_peaks: torch.Tensor, c_tok: torch.Tensor,
                       c_formula: torch.Tensor, c_feat: torch.Tensor,
                       p_analog: torch.Tensor, p_w: torch.Tensor | None = None,
                       blind_mass: torch.Tensor | None = None,
                       ctx_hdr_delta: torch.Tensor | None = None,
                       ctx_tok_delta: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        B_ctx, K, L_a = c_tok.shape
        c_tok_l = c_tok.long()
        present = (c_tok_l != c.pad).any(-1)
        if blind_mass is not None:
            delta_f = torch.zeros_like(c_formula, dtype=torch.float32)
            with torch.autocast(c_formula.device.type, enabled=False):
                c_mass = (c_formula.double() * self.element_mass).sum(-1)
                delta_m = blind_mass[:, None] - c_mass
        else:
            delta_f = (formula_q[:, None, :] - c_formula).float()
            with torch.autocast(formula_q.device.type, enabled=False):
                delta_m = (delta_f.double() * self.element_mass).sum(-1)
        dm_abs = delta_m.abs()
        dm_sign = delta_m.sign().float()[..., None]
        dm_feat = self.mass(dm_abs)

        dw = p_analog[..., 0].float()
        sw = p_analog[..., 2].float()
        dw_norm = dw.transpose(1, 2) / dw.sum(1).clamp(min=1e-6)[..., None]
        sw_norm = sw.transpose(1, 2) / sw.sum(1).clamp(min=1e-6)[..., None]
        cons_pool = self.ctx_conserved(torch.bmm(dw_norm.to(memory_peaks.dtype), memory_peaks))
        shift_pool = self.ctx_shifted(torch.bmm(sw_norm.to(memory_peaks.dtype), memory_peaks))
        if c.parent_context:
            align = torch.stack([(dw > 0).any(dim=1), (sw > 0).any(dim=1)], dim=-1)
            cons_pool = cons_pool * align[..., :1].to(cons_pool.dtype)
            shift_pool = shift_pool * align[..., 1:].to(shift_pool.dtype)
            c_feat = F.pad(torch.where(align, c_feat[..., 2:], 0), (2, 0))

        meta_in = torch.cat([count_features(delta_f), count_features(c_formula.float()), dm_feat, dm_sign, c_feat.float()], -1)
        hdr = self.ctx_meta(meta_in) + cons_pool + shift_pool + self.ctx_slot.weight[None, :, :]
        if ctx_hdr_delta is not None:
            hdr = hdr + ctx_hdr_delta.to(hdr.dtype)
        c_next = F.pad(c_tok_l[:, :, 1:], (0, 1), value=c.pad)
        pos = torch.arange(L_a, device=c_tok.device)
        tok_e = self.ctx_tok(c_tok_l) + self.ctx_next(c_next) + self.ctx_pos(pos)[None, None, :, :] + self.ctx_slot.weight[None, :, None, :]
        if ctx_tok_delta is not None:
            tok_e = tok_e + ctx_tok_delta.to(tok_e.dtype)
        if c.context_v2:
            if p_w is None:
                raise ValueError("context_v2 requires query peak weights `p_w` in encode_context")
            uw = p_w.float()[:, :, None] * ((dw <= 0.0) & (sw <= 0.0)).float()
            uw_sum = uw.sum(1)
            uw_norm = uw.transpose(1, 2) / uw_sum.clamp(min=1e-6)[..., None]
            unexp_mask = ((uw_sum > 1e-6) & present)[..., None].to(hdr.dtype)
            unexp_pool = self.ctx_unexplained(torch.bmm(uw_norm.to(memory_peaks.dtype), memory_peaks)) * unexp_mask
            kind_id = c_feat[..., 5].round().long().clamp(0, 1)
            kind_e = self.ctx_kind(kind_id) * present[..., None].to(hdr.dtype)
            hdr = hdr + unexp_pool + kind_e
            tok_e = tok_e + kind_e[:, :, None, :]
        seq = torch.cat([hdr[:, :, None, :], tok_e], dim=2)
        seq_mask = torch.cat([present[:, :, None], c_tok_l != c.pad], dim=2)
        flat = seq.reshape(B_ctx * K, 1 + L_a, self.d_ctx)
        fmask = seq_mask.reshape(B_ctx * K, 1 + L_a)
        safe_fmask = fmask | ~fmask.any(1, keepdim=True)
        attn_mask = safe_fmask[:, None, None, :]
        for block in self.ctx_encoder:
            flat = block(flat, attn_mask)
        flat = self.ctx_out(self.ctx_norm(flat)).view(B_ctx, K, 1 + L_a, c.d)
        gate_in = torch.cat([
            c_feat.float(),
            torch.log1p(dm_abs.float())[..., None] / 6.0,
            torch.log1p(delta_f.abs().sum(-1, keepdim=True)) / 4.0,
        ], -1)
        gate = torch.sigmoid(self.ctx_gate(gate_in)) * present.float()[..., None]
        flat = flat * gate[:, :, None, :].to(flat.dtype)
        return flat.reshape(B_ctx, K * (1 + L_a), c.d), seq_mask.reshape(B_ctx, K * (1 + L_a))

    def states(self, tokens: torch.Tensor, remaining: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor,
               ctx_mem: torch.Tensor | None = None, ctx_mask: torch.Tensor | None = None,
               ctx_idx: torch.Tensor | None = None, ctx_owner: torch.Tensor | None = None) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions) + self.remaining(count_features(remaining))
        for i, block in enumerate(self.decoder):
            x = block(x, block.project_memory(memory), mask)
            if ctx_mem is not None and i in self.ctx_layer_map:
                attn = self.ctx_attn[self.ctx_layer_map[i]]
                if ctx_idx is not None:
                    delta = attn(x[ctx_idx], ctx_mem, ctx_mask, None).to(x.dtype)
                    x = x.index_add(0, ctx_idx, delta)
                else:
                    x = x + attn(x, ctx_mem, ctx_mask, ctx_owner).to(x.dtype)
        return self.decoder_norm(x)

    def decode(self, tokens: torch.Tensor, remaining: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor,
               ctx_mem: torch.Tensor | None = None, ctx_mask: torch.Tensor | None = None,
               ctx_idx: torch.Tensor | None = None, ctx_owner: torch.Tensor | None = None) -> torch.Tensor:
        return self.output(self.states(tokens, remaining, memory, mask, ctx_mem, ctx_mask, ctx_idx, ctx_owner))

    def read(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor, memory: torch.Tensor,
             mask: torch.Tensor, ctx_mem: torch.Tensor | None = None,
             ctx_mask: torch.Tensor | None = None) -> torch.Tensor:
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        remaining = self.heavy(formula)[owner][:, None] - self.token_atoms[inputs].cumsum(1)
        return teacher_sums(
            self.decode(inputs, remaining, memory[owner], mask[owner], ctx_mem, ctx_mask, None, owner),
            targets, self.config.pad,
        )

    def forward(self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor],
                *, extra_memory: torch.Tensor | None = None,
                extra_mask: torch.Tensor | None = None) -> torch.Tensor:
        c = self.config
        queries = evidence["p_slot"].shape[0]
        tokens = tokens.long()
        has_ctx = c.context > 0 and "c_tok" in evidence
        ev = {k: evidence[k] for k in evidence_fields(c)}
        ctx_mem = ctx_mask = ctx_idx = None
        if has_ctx:
            c_idx = evidence.get("c_idx")
            c_tok = evidence["c_tok"]
            p_analog = evidence["p_analog"]
            c_present = (c_tok != c.pad).any(-1)
            memory, mask = self.encode(formula[:queries], **ev, p_analog=p_analog, c_idx=c_idx, c_present=c_present)
            peaks_start = 1 + c.spectra
            if c_idx is not None:
                ctx_idx = c_idx.long()
                fq = formula[ctx_idx]
                mp = memory[ctx_idx, peaks_start:]
                pw = evidence["p_w"][ctx_idx]
            else:
                fq = formula[:queries]
                mp = memory[:, peaks_start:]
                pw = evidence["p_w"][:queries]
                if queries < tokens.shape[0]:
                    ctx_idx = torch.arange(queries, device=tokens.device, dtype=torch.long)
            ctx_mem, ctx_mask = self.encode_context(fq, mp, c_tok, evidence["c_formula"], evidence["c_feat"], p_analog, p_w=pw)
        else:
            memory, mask = self.encode(formula[:queries], **ev)
        if extra_memory is not None:
            memory = torch.cat((memory, extra_memory.to(memory.dtype)), dim=1)
            if extra_mask is not None:
                mask = torch.cat((mask, extra_mask.to(device=mask.device, dtype=torch.bool)), dim=1)
            else:
                mask = F.pad(mask, (0, extra_memory.shape[1]), value=True)
        if queries < tokens.shape[0]:
            alone, _ = self.encode_formula(formula[queries:])
            pad = memory.shape[1] - 1
            memory = torch.cat([memory, F.pad(alone, (0, 0, 0, pad))], 0)
            mask = torch.cat([mask, F.pad(mask.new_ones(alone.shape[0], 1), (0, pad))], 0)
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask, ctx_mem, ctx_mask, ctx_idx)

    def encode_blind_for_formula(
        self,
        formula_dummy: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        *,
        blind_mass: torch.Tensor | None = None,
        drop_sim_slots: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        ev = {k: evidence[k] for k in evidence_fields(c)}
        m0 = self.neutral_mass_from_pmz(ev["s_adduct"], ev["s_pmz"]) if blind_mass is None else blind_mass.double()
        has_ctx = c.context > 0 and "c_tok" in evidence
        if has_ctx:
            c_tok = evidence["c_tok"].clone()
            c_feat = evidence["c_feat"]
            p_analog = evidence["p_analog"].clone()
            if drop_sim_slots and c.context_v2:
                is_sim = c_feat[..., 5] > 0.5
                c_tok = torch.where(is_sim[..., None], c.pad, c_tok)
                p_analog = torch.where(is_sim[:, None, :, None], 0.0, p_analog)
            c_present = (c_tok != c.pad).any(-1)
            mem, mask = self.encode(formula_dummy, **ev, p_analog=p_analog, c_present=c_present, blind_mass=m0)
            ctx_m, ctx_mk = self.encode_context(
                formula_dummy, mem[:, 1 + c.spectra :], c_tok, evidence["c_formula"], c_feat, p_analog,
                p_w=ev["p_w"], blind_mass=m0,
            )
            return torch.cat([mem, ctx_m], dim=1), torch.cat([mask, ctx_mk], dim=1)
        return self.encode(formula_dummy, **ev, blind_mass=m0)

    def formula_nll(self, formula: torch.Tensor, evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.formula_head is not None
        c = self.config
        B_ev = evidence["p_slot"].shape[0]
        if c.context > 0 and "c_idx" in evidence:
            c_idx = evidence["c_idx"].long()
            B_ctx = c_idx.shape[0]
            n_sub = min(32, B_ctx)
            half = n_sub // 2
            ctx_pick = torch.cat([
                torch.arange(half, device=formula.device),
                torch.arange(B_ctx - (n_sub - half), B_ctx, device=formula.device),
            ])
            ev_pick = c_idx[ctx_pick]
            sub_ev = {k: evidence[k][ev_pick] for k in evidence_fields(c)}
            sub_c_tok = evidence["c_tok"][ctx_pick].clone()
            sub_pa = evidence["p_analog"][ctx_pick].clone()
            spec_only = (torch.arange(n_sub, device=formula.device) & 1) == 1
            sub_c_tok = torch.where(spec_only[:, None, None], c.pad, sub_c_tok)
            sub_pa = torch.where(spec_only[:, None, None, None], 0.0, sub_pa)
            sub_ev |= {
                "c_tok": sub_c_tok,
                "c_formula": evidence["c_formula"][ctx_pick],
                "c_feat": evidence["c_feat"][ctx_pick],
                "p_analog": sub_pa,
            }
            sub_f = formula[ev_pick]
        else:
            n_sub = min(32, B_ev)
            ev_pick = torch.arange(n_sub, device=formula.device)
            sub_ev = {k: evidence[k][ev_pick] for k in evidence_fields(c)}
            sub_f = formula[ev_pick]
        mem, mask = self.encode_blind_for_formula(sub_f, sub_ev, drop_sim_slots=True)
        logits = self.formula_head(sub_f, mem, mask)
        targets = sub_f.long().clamp(0, FORMULA_COUNT_CAP - 1)
        return F.cross_entropy(logits.float().reshape(-1, FORMULA_COUNT_CAP), targets.reshape(-1))

    @torch.inference_mode()
    def score_formulas(
        self,
        cand_formulas: torch.Tensor,
        evidence_one: dict[str, torch.Tensor],
        *,
        blind_mass: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.formula_head is not None
        K = cand_formulas.shape[0]
        dummy_f = torch.zeros((1, N_ELEMENTS), dtype=torch.long, device=cand_formulas.device)
        mem, mask = self.encode_blind_for_formula(dummy_f, evidence_one, blind_mass=blind_mass, drop_sim_slots=True)
        logits = self.formula_head(cand_formulas, mem.expand(K, -1, -1), mask.expand(K, -1))
        targets = cand_formulas.long().clamp(0, FORMULA_COUNT_CAP - 1)
        lp = -F.cross_entropy(
            logits.float().reshape(-1, FORMULA_COUNT_CAP), targets.reshape(-1), reduction="none",
        ).view(K, N_ELEMENTS).sum(-1)
        return lp

    def step(self, token: torch.Tensor, remaining: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        x = self.token(token[:, None]) + self.position(cache.position)
        x = x + self.remaining(count_features(remaining))[:, None]
        for i, block in enumerate(self.decoder):
            x = block(x, cache.cross[i], cache.mask, cache, i)
            if cache.ctx is not None and i in self.ctx_layer_map:
                j = self.ctx_layer_map[i]
                x = x + self.ctx_attn[j].step(x, cache.ctx[j], cache.ctx_mask, cache.ctx_some,
                                             draws=cache.cross_draws, grouped=cache.grouped_cross).to(x.dtype)
        cache.position.add_(1)
        return self.output(self.decoder_norm(x))[:, 0]


class Guess(nn.Module):
    def __init__(self, model: Writer):
        super().__init__()
        self.model = model
        self.register_buffer("turn_cdf", (1.0 / torch.arange(1, model.config.board + 2)).cumsum(0), persistent=False)

    def forward(self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor], turn: torch.Tensor,
                order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        lists, cands, length = tokens.shape
        tokens = tokens.long()
        own = torch.arange(lists, device=tokens.device)
        real = tokens[:, :, 0] != m.config.pad
        with torch.no_grad():
            memory, mask = m.encode(formula, **evidence)
            base = m.read(tokens.flatten(0, 1), own.repeat_interleave(cands), formula, memory, mask)[:, 0].view(lists, cands)
        score = (-base).masked_fill(~real, -torch.inf)
        above = (score[:, 1:] > score[:, :1]).sum(1)
        top = score.argsort(dim=1, descending=True, stable=True)[:, :m.config.board]
        held = real.gather(1, top)
        rival = held & (top != 0)
        reached = torch.minimum(above, rival.sum(1))
        ruled = torch.searchsorted(self.turn_cdf, (turn.float() * self.turn_cdf[reached])[:, None], right=True)
        ruled = torch.minimum(ruled, reached[:, None])
        out = rival & (rival.long().cumsum(1) <= ruled)
        top, held, out = (x.gather(1, order.long()) for x in (top, held, out))
        board = tokens.gather(1, top[..., None].expand(-1, -1, length)).masked_fill(~held[..., None], m.config.pad)
        memory, mask = m.encode(formula, **evidence, board=board, ruled=out)
        return m.read(tokens[:, 0], own, formula, memory, mask), base[:, 0], above, ruled[:, 0]


def config_of(saved: dict) -> WriterConfig:
    if saved.get("judge"):
        raise ValueError("a checkpoint with the retired judge head")
    return WriterConfig(**{k: v for k, v in saved.items() if k != "judge"})


def token_nll(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    nll = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=pad, reduction="none")
    return nll.view(targets.shape)


def teacher_sums(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    return torch.stack([token_nll(logits, targets, pad).sum(1), (targets != pad).sum(1).float()], 1)
