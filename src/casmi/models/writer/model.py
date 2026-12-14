from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.chem import ELEMENT_MASSES, ELEMENTS
from casmi.core.spectra import MAX_CE_VALUES
from casmi.models.inverse.annotate import MAX_MATCHES
from casmi.models.writer.annotate import ABSENT, ALTS, ISO_KINDS
from casmi.models.writer.vocab import HEAVY, Vocab
from casmi.nn.transformer import ReLU2, TransformerBlock

N_ELEMENTS = len(ELEMENTS)
HEAVY_COLUMNS = tuple(ELEMENTS.index(e) for e in HEAVY)
ENERGY_BANDS = 8
EVIDENCE = ("source", "s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind")
CONTEXT_FIELDS = ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")
ALONE_CONTEXT_FIELDS = ("alone_c_tok", "alone_c_formula", "alone_c_feat")
FP_BITS = 16384
FP_BYTES = FP_BITS // 8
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


def alone_context_fields(config: WriterConfig) -> tuple[str, ...]:
    return ALONE_CONTEXT_FIELDS if config.context > 0 else ()


def fp_fields(config: WriterConfig) -> tuple[str, ...]:
    return ("fp_bits",) if config.fp_cond else ()


def c_feat_dim(config: WriterConfig) -> int:
    return 6 if config.context_v2 else 4


def count_features(counts: torch.Tensor) -> torch.Tensor:
    c = counts.float()
    return torch.cat([c.sign() * torch.log1p(c.abs()), c / 32.0], dim=-1)


def _qk_rms_norm(x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(target_dtype)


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


@dataclass
class DecodeCache:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    cross: list[tuple[torch.Tensor, torch.Tensor]]
    mask: torch.Tensor
    position: torch.Tensor
    ctx: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    ctx_mask: torch.Tensor | None = None
    ctx_some: torch.Tensor | None = None
    cross_draws: int = 1
    grouped_cross: bool = False


def cached_cross_attention(
    q: torch.Tensor,
    cross: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    dropout: float = 0.0,
    *,
    draws: int = 1,
    grouped: bool = False,
) -> torch.Tensor:
    if draws == 1:
        return F.scaled_dot_product_attention(q, *cross, attn_mask=mask[:, None, None, :], dropout_p=dropout)
    if grouped:
        owners, heads, length, head_dim = mask.shape[0], *q.shape[1:]
        queries = q.reshape(owners, draws, heads, length, head_dim).transpose(1, 2)
        queries = queries.reshape(owners, heads, draws * length, head_dim)
        attended = F.scaled_dot_product_attention(
            queries, *cross, attn_mask=mask[:, None, None, :], dropout_p=dropout
        )
        return attended.reshape(owners, heads, draws, length, head_dim).transpose(1, 2).reshape_as(q)
    k, v = cross
    return torch.cat(
        [
            F.scaled_dot_product_attention(
                q[i * draws : (i + 1) * draws],
                k[i : i + 1].expand(draws, -1, -1, -1),
                v[i : i + 1].expand(draws, -1, -1, -1),
                attn_mask=mask[i : i + 1, None, None, :],
                dropout_p=dropout,
            )
            for i in range(mask.shape[0])
        ],
        dim=0,
    )


class RotaryEncoderBlock(TransformerBlock):
    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float = 0.0, rot_heads: int = 0):
        super().__init__(d, heads, ffn_mult, dropout)
        self.rot_heads = rot_heads

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        p = self.dropout if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = _qk_rms_norm(q, v.dtype), _qk_rms_norm(k, v.dtype)
        if cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin, self.rot_heads)
            k = _apply_rope(k, cos, sin, self.rot_heads)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self._drop(self.out(a.transpose(1, 2).reshape(b, n, d)), p)
        return x + self.mlp_branch(x)


class DecoderBlock(nn.Module):
    def __init__(self, c: WriterConfig):
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.ln1, self.ln_cross, self.ln2 = (nn.LayerNorm(c.d) for _ in range(3))
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.out = nn.Linear(c.d, c.d)
        self.cross_q = nn.Linear(c.d, c.d)
        self.cross_kv = nn.Linear(c.d, 2 * c.d)
        self.cross_out = nn.Linear(c.d, c.d)
        self.ffn = nn.Sequential(nn.Linear(c.d, c.ffn_mult * c.d), ReLU2(), nn.Linear(c.ffn_mult * c.d, c.d))
        for layer in (self.out, self.cross_out, self.ffn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def project_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = memory.shape
        k, v = self.cross_kv(memory).view(b, n, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return _qk_rms_norm(k, v.dtype), v

    def project_cached_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.project_memory(memory)

    def forward(
        self,
        x: torch.Tensor,
        cross: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor,
        cache: DecodeCache | None = None,
        layer: int = 0,
        *,
        draws: int = 1,
    ) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = _qk_rms_norm(q, v.dtype), _qk_rms_norm(k, v.dtype)
        p = self.dropout if self.training else 0.0
        if cache is not None:
            pos = cache.position
            cache.keys[layer].index_copy_(2, pos.reshape(1), k.to(cache.keys[layer].dtype))
            cache.values[layer].index_copy_(2, pos.reshape(1), v.to(cache.values[layer].dtype))
            k, v = cache.keys[layer], cache.values[layer]
            attention_mask = (torch.arange(k.shape[2], device=k.device) <= pos)[None, None, None, :]
        else:
            attention_mask = None
        a = F.scaled_dot_product_attention(
            q.to(v.dtype), k, v, attn_mask=attention_mask, is_causal=cache is None, dropout_p=p
        )
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, n, d)), p=p, training=self.training)
        q = self.cross_q(self.ln_cross(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2)
        q = _qk_rms_norm(q, cross[1].dtype)
        a = cached_cross_attention(
            q,
            cross,
            mask,
            p,
            draws=cache.cross_draws if cache is not None else draws,
            grouped=cache.grouped_cross if cache is not None else draws > 1,
        )
        x = x + F.dropout(self.cross_out(a.transpose(1, 2).reshape(b, n, d)), p=p, training=self.training)
        return x + F.dropout(self.ffn(self.ln2(x)), p=p, training=self.training)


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
        return _qk_rms_norm(k, v.dtype), v

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
        owner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        k, v = self.project_context(context)
        some = mask.any(1)
        safe_mask = mask | ~some[:, None]
        if owner is not None:
            k, v, safe_mask, some = k[owner], v[owner], safe_mask[owner], some[owner]
        q = _qk_rms_norm(self.q(self.ln(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2), v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask[:, None, None, :])
        return self.out(a.transpose(1, 2).reshape(b, n, d)) * some[:, None, None].to(x.dtype)

    def step(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        safe_mask: torch.Tensor,
        some: torch.Tensor,
        *,
        draws: int = 1,
        grouped: bool = False,
    ) -> torch.Tensor:
        b, n, d = x.shape
        k, v = kv
        q = _qk_rms_norm(self.q(self.ln(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2), v.dtype)
        a = cached_cross_attention(q, (k, v), safe_mask, draws=draws, grouped=grouped)
        out = self.out(a.transpose(1, 2).reshape(b, n, d))
        if draws > 1:
            return (out.reshape(some.shape[0], draws, n, d) * some[:, None, None, None].to(out.dtype)).reshape(b, n, d)
        return out * some[:, None, None].to(out.dtype)


class MassFeatures(nn.Module):
    def __init__(self, bands: int, shortest: float = 0.02, longest: float = 2000.0):
        super().__init__()
        periods = torch.logspace(math.log10(shortest), math.log10(longest), bands, dtype=torch.float64)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        omega_f64 = self.omega
        super()._apply(fn, recurse=recurse)
        if self.omega.dtype != torch.float64:
            self.omega = omega_f64.to(device=self.omega.device, dtype=torch.float64)
        return self

    def forward(self, mass: torch.Tensor) -> torch.Tensor:
        with torch.autocast(mass.device.type, enabled=False):
            phase = mass.double()[..., None] * self.omega.double()
            return torch.cat([phase.sin(), phase.cos()], -1).float()


class FpPrefixEncoder(nn.Module):
    def __init__(
        self,
        fp_bits: int,
        fp_tokens: int,
        d: int,
        hidden: int = 1024,
        dropout: float = 0.0,
        fp_bit_dropout: float = 0.0,
        fp_gate_init: float | None = None,
    ):
        super().__init__()
        self.fp_bits = int(fp_bits)
        self.fp_tokens = int(fp_tokens)
        self.d = int(d)
        self.fp_bit_dropout = float(fp_bit_dropout)
        if not 0.0 <= self.fp_bit_dropout < 1.0:
            raise ValueError(f"fp_bit_dropout must be in [0, 1), got {fp_bit_dropout!r}")
        self.fc1 = nn.Linear(self.fp_bits, int(hidden))
        self.ln1 = nn.LayerNorm(int(hidden))
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden), self.fp_tokens * self.d)
        self.pos = nn.Parameter(torch.empty(1, self.fp_tokens, self.d))
        nn.init.normal_(self.pos, std=self.d ** -0.5)
        self.ln2 = nn.LayerNorm(self.d)
        self.missing = nn.Parameter(torch.empty(1, self.fp_tokens, self.d))
        nn.init.normal_(self.missing, std=self.d ** -0.5)
        if fp_gate_init is not None:
            self.fp_gate: nn.Parameter | None = nn.Parameter(
                torch.full((1, self.fp_tokens, self.d), float(fp_gate_init))
            )
        else:
            self.fp_gate = None

    def forward(
        self,
        fp_probs: torch.Tensor | None,
        fp_valid: torch.Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        miss = self.missing.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
        gate = torch.tanh(self.fp_gate.to(device=device, dtype=dtype)) if self.fp_gate is not None else None
        if gate is not None:
            miss = miss * gate
        if fp_probs is None:
            return miss
        x = fp_probs.to(device=device, dtype=self.fc1.weight.dtype)
        if self.fp_bit_dropout > 0.0 and self.training:
            x = F.dropout(x, p=self.fp_bit_dropout, training=True)
        h = self.drop(F.silu(self.ln1(self.fc1(x))))
        toks = self.ln2(self.fc2(h).view(batch_size, self.fp_tokens, self.d) + self.pos.to(h.dtype)).to(dtype)
        if gate is not None:
            toks = toks * gate
        if fp_valid is None:
            return toks
        valid = fp_valid.to(device=device, dtype=torch.bool).view(batch_size, 1, 1)
        return torch.where(valid, toks, miss)


@dataclass
class WriterConfig:
    vocab: int = 52
    pad: int = 0
    adducts: int = 22
    d: int = 512
    heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    max_len: int = 162
    spectra: int = 9
    peaks: int = LOSSLESS_PEAKS
    alts: int = ALTS
    d_alt: int = 128
    mass_bands: int = 32
    sources: int = 2
    annotated: bool = True
    energies: int = MAX_CE_VALUES
    lossless: bool = True
    context: int = 4
    context_layers: int = 2
    context_v2: bool = True
    fp_cond: bool = False
    fp_bits: int = FP_BITS
    fp_tokens: int = 16
    fp_bit_dropout: float = 0.0
    fp_gate_init: float | None = None
    fp_mask_invalid: bool = False

    @property
    def memory(self) -> int:
        return 1 + self.spectra + self.peaks + (self.fp_tokens if self.fp_cond else 0)


class AnalogWriter(nn.Module):
    def __init__(self, config: WriterConfig, vocab: Vocab):
        super().__init__()
        c = self.config = config
        if c.d % c.heads:
            raise ValueError("model width must be divisible by attention heads")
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
            self.energy = None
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
            self.encoder = nn.ModuleList(
                TransformerBlock(c.d, c.heads, c.ffn_mult, c.dropout) for _ in range(c.enc_layers)
            )
        self.encoder_norm = nn.LayerNorm(c.d)
        self.token = nn.Embedding(c.vocab, c.d, padding_idx=c.pad)
        self.position = nn.Embedding(c.max_len, c.d)
        self.remaining = nn.Linear(2 * len(HEAVY), c.d)
        self.decoder = nn.ModuleList(DecoderBlock(c) for _ in range(c.dec_layers))
        self.decoder_norm = nn.LayerNorm(c.d)
        self.output = nn.Linear(c.d, c.vocab, bias=False)
        self.output.weight = self.token.weight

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
            else:
                self.ctx_unexplained = None
                self.ctx_kind = None
            self.ctx_encoder = nn.ModuleList(
                RotaryEncoderBlock(self.d_ctx, ctx_heads, ffn_mult=2, dropout=c.dropout, rot_heads=0)
                for _ in range(c.context_layers)
            )
            self.ctx_norm = nn.LayerNorm(self.d_ctx)
            self.ctx_out = nn.Linear(self.d_ctx, c.d)
            self.ctx_gate = nn.Sequential(nn.Linear(cf_dim + 2, 32), ReLU2(), nn.Linear(32, 1))
            nn.init.constant_(self.ctx_gate[-1].bias, -1.0)
            self.ctx_attn = nn.ModuleList(ContextAttention(c.d, c.heads) for _ in self.ctx_layer_idx)
        else:
            self.d_ctx = 0
            self.ctx_attn = None

        if c.fp_cond:
            if c.fp_bits <= 0 or c.fp_bits % 8 != 0:
                raise ValueError("fp_bits must be a positive multiple of 8")
            if c.fp_tokens <= 0:
                raise ValueError("fp_tokens must be positive")
            self.fp_encoder: FpPrefixEncoder | None = FpPrefixEncoder(
                c.fp_bits,
                c.fp_tokens,
                c.d,
                hidden=1024,
                dropout=c.dropout,
                fp_bit_dropout=c.fp_bit_dropout,
                fp_gate_init=c.fp_gate_init,
            )
        else:
            self.fp_encoder = None

    def _apply(self, fn, recurse: bool = True):
        em_f64 = self.element_mass
        has_rot = hasattr(self, "rot_phase") and hasattr(self, "rot_cycles")
        rp_f32 = self.rot_phase if has_rot else None
        rc_f32 = self.rot_cycles if has_rot else None
        super()._apply(fn, recurse=recurse)
        if self.element_mass.dtype != torch.float64:
            self.element_mass = em_f64.to(device=self.element_mass.device, dtype=torch.float64)
        if has_rot and rp_f32 is not None and rc_f32 is not None:
            if self.rot_phase.dtype != torch.float32:
                self.rot_phase = rp_f32.to(device=self.rot_phase.device, dtype=torch.float32)
            if self.rot_cycles.dtype != torch.float32:
                self.rot_cycles = rc_f32.to(device=self.rot_cycles.device, dtype=torch.float32)
        return self

    def hidden_matrices(self) -> list[nn.Parameter]:
        stacks: list[nn.Module] = [self.encoder, self.decoder]
        if self.config.context:
            stacks.extend([self.ctx_encoder, self.ctx_attn])
        return [m.weight for stack in stacks for m in stack.modules() if isinstance(m, nn.Linear)]

    def heavy(self, formula: torch.Tensor) -> torch.Tensor:
        return formula.float().index_select(-1, self.heavy_columns)

    def _formula_token(self, formula: torch.Tensor) -> torch.Tensor:
        with torch.autocast(formula.device.type, enabled=False):
            mass = (formula.double() * self.element_mass).sum(-1)
            feat = torch.cat([count_features(formula.float()), self.mass(mass)], -1)
        return self.formula(feat.to(self.formula.weight.dtype))

    def _rotary(self, mz: torch.Tensor, apply_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        if not self.config.lossless or self.rot_heads == 0 or self.rot_pairs == 0:
            return None, None
        with torch.autocast(mz.device.type, enabled=False):
            m = mz.float().clamp(min=0.0, max=PHASE_MASSES - 1e-3)
            k = torch.floor(m)
            frac = (m - k).float()
            ph = self.rot_phase[k.long()] + frac[..., None] * self.rot_cycles
            ang = (2 * math.pi) * (ph - torch.floor(ph))
            ang = ang.view(*mz.shape, self.rot_heads, self.rot_pairs).permute(0, 2, 1, 3)
            active = apply_rot[:, None, :, None]
            cos = torch.where(active, ang.cos(), 1.0)
            sin = torch.where(active, ang.sin(), 0.0)
            return cos, sin

    def _run(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_mask = mask[:, None, None, :]
        for block in self.encoder:
            x = block(x, attn_mask, cos, sin) if cos is not None else block(x, attn_mask)
        return self.encoder_norm(x)

    def _encode_formula_only(self, formula: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._formula_token(formula)[:, None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return self._run(x, mask), mask

    def append_fp_memory(
        self,
        memory: torch.Tensor,
        mask: torch.Tensor,
        fp_probs: torch.Tensor | None = None,
        fp_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.fp_cond or self.fp_encoder is None:
            return memory, mask
        b = memory.shape[0]
        fp_mem = self.fp_encoder(fp_probs, fp_valid, batch_size=b, device=memory.device, dtype=memory.dtype)
        if self.config.fp_mask_invalid:
            if fp_probs is None:
                fp_mask = torch.zeros((b, self.config.fp_tokens), dtype=torch.bool, device=memory.device)
            elif fp_valid is None:
                fp_mask = torch.ones((b, self.config.fp_tokens), dtype=torch.bool, device=memory.device)
            else:
                fp_mask = fp_valid.to(device=memory.device, dtype=torch.bool).view(b, 1).expand(b, self.config.fp_tokens)
        else:
            fp_mask = torch.ones((b, self.config.fp_tokens), dtype=torch.bool, device=memory.device)
        return torch.cat([memory, fp_mem], 1), torch.cat([mask, fp_mask], 1)

    def encode_formula(
        self,
        formula: torch.Tensor,
        *,
        fp_probs: torch.Tensor | None = None,
        fp_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mem, mask = self._encode_formula_only(formula)
        return self.append_fp_memory(mem, mask, fp_probs, fp_valid)

    def _energies(self, s_ce: torch.Tensor) -> torch.Tensor:
        with torch.autocast(s_ce.device.type, enabled=False):
            known = s_ce.isfinite()
            ce = torch.where(known, s_ce.float(), 0.0).clamp(min=0.0)
            if self.config.energies == 1:
                return torch.cat([torch.log1p(ce) / 5.0, known.float()], -1)
            each = torch.cat([torch.log1p(ce)[..., None] / 5.0, self.energy(ce)], -1) * known[..., None]
            n = known.sum(-1, keepdim=True).float()
            return torch.cat([each.sum(-2) / n.clamp(min=1.0), (n > 0).float(), n / self.config.energies], -1)

    def _encode_spectrum(
        self,
        formula: torch.Tensor,
        source: torch.Tensor,
        s_adduct: torch.Tensor,
        s_ce: torch.Tensor,
        s_pmz: torch.Tensor,
        p_slot: torch.Tensor,
        p_mz: torch.Tensor,
        p_w: torch.Tensor,
        p_n: torch.Tensor,
        p_alt: torch.Tensor,
        p_err: torch.Tensor,
        p_kind: torch.Tensor,
        p_sw: torch.Tensor | None = None,
        p_analog: torch.Tensor | None = None,
        c_idx: torch.Tensor | None = None,
        c_present: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        w_dtype = self.peak.weight.dtype
        spectrum = s_adduct >= 0
        with torch.autocast(formula.device.type, enabled=False):
            acq_in = torch.cat([self._energies(s_ce), self.mass(s_pmz)], -1)
        spec = self.acquisition(acq_in.to(w_dtype))
        spec = spec + self.adduct(s_adduct.clamp(min=0, max=c.adducts - 1).long()) + self.slot.weight
        if self.source is not None:
            spec = spec + self.source(source.long().clamp(0, c.sources - 1))[:, None]

        peak = p_slot != ABSENT
        slot = torch.where(peak, p_slot, 0).long().clamp(0, c.spectra - 1)
        fits = p_n.long().clamp(0, MAX_MATCHES) if c.annotated else torch.zeros_like(p_n, dtype=torch.long)
        present = torch.arange(c.alts, device=p_n.device) < fits[..., None]
        with torch.autocast(formula.device.type, enabled=False):
            total = formula.float()
            ion = p_alt.float()
            loss = total[:, None, None, :] - ion
            kind_dim = ISO_KINDS if c.lossless else 2
            kind_oh = F.one_hot(p_kind.long().clamp(0, kind_dim - 1), kind_dim).float()
            alt_in = torch.cat(
                [count_features(ion), count_features(loss), p_err.float()[..., None] / 100.0, kind_oh], -1
            )
        alt = self.alt(alt_in.to(w_dtype))
        alt = (alt + self.alt_rank.to(alt.dtype)) * present[..., None].to(alt.dtype)

        with torch.autocast(formula.device.type, enabled=False):
            pmz = s_pmz.float().gather(1, slot)
            weight = p_w.float()
            mz_feat = self.mass(p_mz)
            nl_feat = self.mass(pmz - p_mz.float())
            if c.lossless:
                if p_sw is None:
                    sw = F.one_hot(slot, c.spectra).float() * (weight * peak.float())[..., None]
                else:
                    sw = p_sw.float() * peak[..., None].float()
                sw_pos = (sw > 0).float()
                w_norm = sw / sw.sum(-1, keepdim=True).clamp(min=1e-6)
                p_norm = sw_pos / sw_pos.sum(-1, keepdim=True).clamp(min=1.0)
                peak_adduct = s_adduct.gather(1, slot)
                same_adduct = ((s_adduct[:, None, :] == peak_adduct[:, :, None]) & spectrum[:, None, :]).float()
                n_group = same_adduct.sum(-1).clamp(min=1.0)
                frac_present = (sw_pos.sum(-1) / n_group).clamp(0.0, 1.0)
                sw_mean = (sw * same_adduct).sum(-1) / n_group
                sw_var = ((sw - sw_mean[..., None]).square() * same_adduct).sum(-1) / n_group
                sw_std = torch.sqrt(sw_var + 1e-12) - 1e-6
                log_w = torch.log(weight.clamp(min=1e-4)) / 4.0
                scalar_feats = torch.cat(
                    [mz_feat, nl_feat, weight[..., None], log_w[..., None], frac_present[..., None], sw_std[..., None]],
                    -1,
                )
            else:
                scalar_feats = torch.cat(
                    [mz_feat, nl_feat, weight[..., None], torch.log(weight.clamp(min=1e-3))[..., None] / 4.0], -1
                )

        x = self.peak(torch.cat([alt.flatten(2), scalar_feats.to(alt.dtype)], -1))
        if c.lossless:
            spec_w = torch.bmm(w_norm.to(spec.dtype), spec)
            spec_p = torch.bmm(p_norm.to(spec.dtype), spec)
            x = x + self.fits(fits) + spec_w + self.breakdown(spec_w - spec_p)
        else:
            x = x + self.fits(fits) + spec.gather(1, slot[..., None].expand(-1, -1, c.d))

        if c.context and p_analog is not None:
            pa = self.peak_analog_in(p_analog.to(w_dtype)) + self.peak_analog_slot.weight[None, None, :, :]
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

        f_tok = self._formula_token(formula)
        memory = torch.cat([f_tok[:, None].to(spec.dtype), spec, x.to(spec.dtype)], 1)
        mask = torch.cat([torch.ones_like(spectrum[:, :1]), spectrum, peak], 1)
        if c.lossless:
            b = formula.shape[0]
            zero_f = s_pmz.new_zeros((b, 1), dtype=torch.float32)
            mz_all = torch.cat(
                [zero_f, torch.where(spectrum, s_pmz.float(), 0.0), torch.where(peak, p_mz.float(), 0.0)], 1
            )
            rot_all = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=formula.device), spectrum, peak], 1)
            cos, sin = self._rotary(mz_all, rot_all)
            return self._run(memory, mask, cos, sin), mask
        return self._run(memory, mask), mask

    def encode(
        self,
        formula: torch.Tensor,
        source: torch.Tensor,
        s_adduct: torch.Tensor,
        s_ce: torch.Tensor,
        s_pmz: torch.Tensor,
        p_slot: torch.Tensor,
        p_mz: torch.Tensor,
        p_w: torch.Tensor,
        p_n: torch.Tensor,
        p_alt: torch.Tensor,
        p_err: torch.Tensor,
        p_kind: torch.Tensor,
        p_sw: torch.Tensor | None = None,
        p_analog: torch.Tensor | None = None,
        c_idx: torch.Tensor | None = None,
        c_present: torch.Tensor | None = None,
        fp_probs: torch.Tensor | None = None,
        fp_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mem, mask = self._encode_spectrum(
            formula,
            source,
            s_adduct,
            s_ce,
            s_pmz,
            p_slot,
            p_mz,
            p_w,
            p_n,
            p_alt,
            p_err,
            p_kind,
            p_sw=p_sw,
            p_analog=p_analog,
            c_idx=c_idx,
            c_present=c_present,
        )
        return self.append_fp_memory(mem, mask, fp_probs, fp_valid)

    def encode_context(
        self,
        formula_q: torch.Tensor,
        memory_peaks: torch.Tensor | None,
        c_tok: torch.Tensor,
        c_formula: torch.Tensor,
        c_feat: torch.Tensor,
        p_analog: torch.Tensor | None,
        p_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        b_ctx, k_slots, l_a = c_tok.shape
        c_tok_l = c_tok.long()
        present = (c_tok_l != c.pad).any(-1)
        has_peaks = memory_peaks is not None and p_analog is not None
        with torch.autocast(formula_q.device.type, enabled=False):
            delta_f = (formula_q[:, None, :] - c_formula).float()
            delta_m = (delta_f.double() * self.element_mass).sum(-1)
            dm_abs = delta_m.abs()
            dm_sign = delta_m.sign().float()[..., None]
            dm_feat = self.mass(dm_abs)
            if has_peaks:
                dw = p_analog[..., 0].float()
                sw = p_analog[..., 2].float()
                dw_norm = dw.transpose(1, 2) / dw.sum(1).clamp(min=1e-6)[..., None]
                sw_norm = sw.transpose(1, 2) / sw.sum(1).clamp(min=1e-6)[..., None]
            meta_in = torch.cat(
                [count_features(delta_f), count_features(c_formula.float()), dm_feat, dm_sign, c_feat.float()], -1
            )
            gate_in = torch.cat(
                [
                    c_feat.float(),
                    torch.log1p(dm_abs.float())[..., None] / 6.0,
                    torch.log1p(delta_f.abs().sum(-1, keepdim=True)) / 4.0,
                ],
                -1,
            )

        if has_peaks:
            cons_pool = self.ctx_conserved(torch.bmm(dw_norm.to(memory_peaks.dtype), memory_peaks))
            shift_pool = self.ctx_shifted(torch.bmm(sw_norm.to(memory_peaks.dtype), memory_peaks))
        else:
            z_zero = formula_q.new_zeros((b_ctx, k_slots, c.d), dtype=self.ctx_conserved.weight.dtype)
            cons_pool = self.ctx_conserved(z_zero)
            shift_pool = self.ctx_shifted(z_zero)
        hdr = self.ctx_meta(meta_in.to(cons_pool.dtype)) + cons_pool + shift_pool + self.ctx_slot.weight[None, :, :]
        c_next = F.pad(c_tok_l[:, :, 1:], (0, 1), value=c.pad)
        pos = torch.arange(l_a, device=c_tok.device)
        tok_e = (
            self.ctx_tok(c_tok_l)
            + self.ctx_next(c_next)
            + self.ctx_pos(pos)[None, None, :, :]
            + self.ctx_slot.weight[None, :, None, :]
        )
        if c.context_v2:
            kind_id = c_feat[..., 5].round().long().clamp(0, 1)
            kind_e = self.ctx_kind(kind_id) * present[..., None].to(hdr.dtype)
            if has_peaks:
                if p_w is None:
                    raise ValueError("context_v2 requires query peak weights p_w in encode_context")
                with torch.autocast(formula_q.device.type, enabled=False):
                    uw = p_w.float()[:, :, None] * ((dw <= 0.0) & (sw <= 0.0)).float()
                    uw_sum = uw.sum(1)
                    uw_norm = uw.transpose(1, 2) / uw_sum.clamp(min=1e-6)[..., None]
                unexp_mask = ((uw_sum > 1e-6) & present)[..., None].to(hdr.dtype)
                unexp_pool = self.ctx_unexplained(torch.bmm(uw_norm.to(memory_peaks.dtype), memory_peaks)) * unexp_mask
                hdr = hdr + unexp_pool + kind_e
            else:
                hdr = hdr + kind_e
            tok_e = tok_e + kind_e[:, :, None, :]

        seq = torch.cat([hdr[:, :, None, :], tok_e], dim=2)
        seq_mask = torch.cat([present[:, :, None], c_tok_l != c.pad], dim=2)
        flat = seq.reshape(b_ctx * k_slots, 1 + l_a, self.d_ctx)
        fmask = seq_mask.reshape(b_ctx * k_slots, 1 + l_a)
        safe_fmask = fmask | ~fmask.any(1, keepdim=True)
        attn_mask = safe_fmask[:, None, None, :]
        for block in self.ctx_encoder:
            flat = block(flat, attn_mask)
        flat = self.ctx_out(self.ctx_norm(flat)).view(b_ctx, k_slots, 1 + l_a, c.d)
        gate = torch.sigmoid(self.ctx_gate(gate_in.to(self.ctx_gate[0].weight.dtype)).float()) * present.float()[..., None]
        flat = flat * gate[:, :, None, :].to(flat.dtype)
        return flat.reshape(b_ctx, k_slots * (1 + l_a), c.d), seq_mask.reshape(b_ctx, k_slots * (1 + l_a))

    def states(
        self,
        tokens: torch.Tensor,
        remaining: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
        ctx_idx: torch.Tensor | None = None,
        ctx_owner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        rem_feat = count_features(remaining).to(self.remaining.weight.dtype)
        x = self.token(tokens) + self.position(positions) + self.remaining(rem_feat)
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

    def decode(
        self,
        tokens: torch.Tensor,
        remaining: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
        ctx_idx: torch.Tensor | None = None,
        ctx_owner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.output(self.states(tokens, remaining, memory, mask, ctx_mem, ctx_mask, ctx_idx, ctx_owner))

    def read(
        self,
        tokens: torch.Tensor,
        owner: torch.Tensor,
        formula: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        remaining = self.heavy(formula)[owner][:, None] - self.token_atoms[inputs].cumsum(1)
        return teacher_sums(
            self.decode(inputs, remaining, memory[owner], mask[owner], ctx_mem, ctx_mask, None, owner),
            targets,
            self.config.pad,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        formula: torch.Tensor,
        evidence: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        c = self.config
        queries = evidence["p_slot"].shape[0] if "p_slot" in evidence else 0
        tokens = tokens.long()
        fp_probs = evidence.get("fp_probs")
        fp_valid = evidence.get("fp_valid")
        has_ctx = c.context > 0 and queries > 0 and "c_tok" in evidence
        has_alone_ctx = c.context > 0 and queries < tokens.shape[0] and "alone_c_tok" in evidence
        ctx_mem = ctx_mask = ctx_idx = None
        if queries > 0:
            ev = {k: evidence[k] for k in evidence_fields(c)}
            if has_ctx:
                c_idx = evidence.get("c_idx")
                c_tok = evidence["c_tok"]
                p_analog = evidence["p_analog"]
                c_present = (c_tok != c.pad).any(-1)
                memory, mask = self._encode_spectrum(
                    formula[:queries], **ev, p_analog=p_analog, c_idx=c_idx, c_present=c_present
                )
                peaks_start = 1 + c.spectra
                peaks_end = peaks_start + c.peaks
                if c_idx is not None:
                    ctx_idx = c_idx.long()
                    fq = formula[ctx_idx]
                    mp = memory[ctx_idx, peaks_start:peaks_end]
                    pw = evidence["p_w"][ctx_idx]
                else:
                    fq = formula[:queries]
                    mp = memory[:, peaks_start:peaks_end]
                    pw = evidence["p_w"][:queries]
                    if queries < tokens.shape[0]:
                        ctx_idx = torch.arange(queries, device=tokens.device, dtype=torch.long)
                ctx_mem, ctx_mask = self.encode_context(
                    fq, mp, c_tok, evidence["c_formula"], evidence["c_feat"], p_analog, p_w=pw
                )
            else:
                memory, mask = self._encode_spectrum(formula[:queries], **ev)
            if queries < tokens.shape[0]:
                alone, _ = self._encode_formula_only(formula[queries:])
                pad = memory.shape[1] - 1
                memory = torch.cat([memory, F.pad(alone.to(memory.dtype), (0, 0, 0, pad))], 0)
                mask = torch.cat([mask, F.pad(mask.new_ones(alone.shape[0], 1), (0, pad))], 0)
        else:
            memory, mask = self._encode_formula_only(formula)
        if has_alone_ctx:
            a_mem, a_mask = self.encode_context(
                formula[queries:],
                None,
                evidence["alone_c_tok"],
                evidence["alone_c_formula"],
                evidence["alone_c_feat"],
                None,
                p_w=None,
            )
            a_idx = torch.arange(queries, tokens.shape[0], device=tokens.device, dtype=torch.long)
            if ctx_mem is None:
                ctx_mem = a_mem
                ctx_mask = a_mask
                ctx_idx = None if queries == 0 else a_idx
            else:
                ctx_mem = torch.cat([ctx_mem, a_mem.to(ctx_mem.dtype)], dim=0)
                ctx_mask = torch.cat([ctx_mask, a_mask], dim=0)
                if ctx_idx is not None:
                    ctx_idx = torch.cat([ctx_idx, a_idx], dim=0)
                elif queries + a_mem.shape[0] != tokens.shape[0]:
                    ctx_idx = torch.cat([torch.arange(queries, device=tokens.device, dtype=torch.long), a_idx], dim=0)
        if c.fp_cond:
            memory, mask = self.append_fp_memory(memory, mask, fp_probs, fp_valid)
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask, ctx_mem, ctx_mask, ctx_idx)

    def init_cache(
        self,
        memory: torch.Tensor,
        mask: torch.Tensor,
        *,
        max_len: int | None = None,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
    ) -> DecodeCache:
        length = self.config.max_len if max_len is None else max_len
        if length > self.config.max_len:
            raise ValueError("decode length exceeds position embedding")
        cross = [block.project_cached_memory(memory) for block in self.decoder]
        batch = memory.shape[0]
        shape = (batch, self.config.heads, length, self.config.d // self.config.heads)
        ctx_kv = None
        ctx_safe = None
        ctx_some = None
        if ctx_mem is not None and ctx_mask is not None and self.ctx_attn is not None:
            ctx_kv = [attn.project_context(ctx_mem) for attn in self.ctx_attn]
            ctx_some = ctx_mask.any(1)
            ctx_safe = ctx_mask | ~ctx_some[:, None]
        return DecodeCache(
            [k.new_zeros(shape) for k, _ in cross],
            [v.new_zeros(shape) for _, v in cross],
            cross,
            mask,
            torch.zeros((), device=memory.device, dtype=torch.long),
            ctx=ctx_kv,
            ctx_mask=ctx_safe,
            ctx_some=ctx_some,
        )

    def step(self, token: torch.Tensor, remaining: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        rem_feat = count_features(remaining).to(self.remaining.weight.dtype)
        x = self.token(token[:, None]) + self.position(cache.position) + self.remaining(rem_feat)[:, None]
        for i, block in enumerate(self.decoder):
            x = block(x, cache.cross[i], cache.mask, cache, i)
            if cache.ctx is not None and i in self.ctx_layer_map:
                j = self.ctx_layer_map[i]
                x = x + self.ctx_attn[j].step(
                    x,
                    cache.ctx[j],
                    cache.ctx_mask,
                    cache.ctx_some,
                    draws=cache.cross_draws,
                    grouped=cache.grouped_cross,
                ).to(x.dtype)
        cache.position.add_(1)
        return self.output(self.decoder_norm(x))[:, 0]


def config_of(saved: dict) -> WriterConfig:
    valid = set(WriterConfig.__dataclass_fields__)
    return WriterConfig(**{k: v for k, v in saved.items() if k in valid})


def token_nll(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    nll = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=pad, reduction="none")
    return nll.view(targets.shape)


def teacher_sums(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    return torch.stack([token_nll(logits, targets, pad).sum(1), (targets != pad).sum(1).float()], 1)
