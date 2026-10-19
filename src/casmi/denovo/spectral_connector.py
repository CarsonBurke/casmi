"""Matched residual connectors for a frozen inverse and SMILES generator.

The pooled control retains the raw condition state, normalized U, and every slot
covariate. Only the values occupying valid peak slots differ between arms.
Execution belongs in the reviewed CUDA/BF16 compiled MLQ consumer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from casmi.denovo.model import Generator, count_features


@dataclass(frozen=True)
class ConnectorConfig:
    arm: Literal['direct', 'pooled']
    state_width: int = 384
    embedding_width: int = 512
    max_peaks: int = 128
    latent_tokens: int = 4
    width: int = 256
    heads: int = 4
    ffn_mult: int = 4

    def __post_init__(self):
        if self.arm not in ('direct', 'pooled'):
            raise ValueError('arm must be direct or pooled')
        if min(self.state_width, self.embedding_width, self.max_peaks,
               self.latent_tokens, self.width, self.heads, self.ffn_mult) <= 0:
            raise ValueError('connector dimensions must be positive')
        if self.width % self.heads:
            raise ValueError('connector width must be divisible by heads')


def require_compiled_cuda_bf16(value: torch.Tensor) -> None:
    """Fail closed before any neural operation; compilation is owned by the caller."""
    if value.device.type != 'cuda':
        raise RuntimeError('spectral connector requires CUDA; CPU model execution is forbidden')
    if not torch.compiler.is_compiling():
        raise RuntimeError('spectral connector requires torch.compile execution')
    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') != torch.bfloat16:
        raise RuntimeError('spectral connector requires CUDA BF16 autocast')


def connector_slot_states(raw_condition: torch.Tensor, peak_states: torch.Tensor,
                          peak_mask: torch.Tensor, arm: Literal['direct', 'pooled']
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure tensor assembly: no learned operation and no device transfer.

    Pooled uses peak-state shape only. Invalid slots are cleared before projection
    so nonfinite padded peak values cannot leak into either arm.
    """
    if arm not in ('direct', 'pooled'):
        raise ValueError('arm must be direct or pooled')
    peaks = peak_states if arm == 'direct' else raw_condition[:, None].expand_as(peak_states)
    peaks = torch.where(peak_mask[..., None], peaks, 0)
    states = torch.cat([raw_condition[:, None], peaks], dim=1)
    mask = torch.cat([torch.ones(raw_condition.shape[0], 1, device=raw_condition.device,
                                 dtype=torch.bool), peak_mask], dim=1)
    return states, mask


class SpectralConnector(nn.Module):
    """Four learned queries cross-attend to identically shaped 129-slot memories."""

    def __init__(self, config: ConnectorConfig):
        super().__init__()
        c = self.config = config
        self.state_projection = nn.Linear(c.state_width, c.width)
        self.u_projection = nn.Linear(c.embedding_width, c.width)
        self.slot = nn.Embedding(c.max_peaks + 1, c.width)
        self.kind = nn.Embedding(2, c.width)
        self.count = nn.Linear(1, c.width)
        self.queries = nn.Parameter(torch.empty(c.latent_tokens, c.width))
        nn.init.normal_(self.queries, std=c.width ** -0.5)
        self.query_norm = nn.LayerNorm(c.width)
        self.memory_norm = nn.LayerNorm(c.width)
        self.q = nn.Linear(c.width, c.width)
        self.kv = nn.Linear(c.width, 2 * c.width)
        self.attention_out = nn.Linear(c.width, c.width)
        self.ffn_norm = nn.LayerNorm(c.width)
        self.ffn = nn.Sequential(nn.Linear(c.width, c.ffn_mult * c.width), nn.GELU(),
                                 nn.Linear(c.ffn_mult * c.width, c.width))
        self.output = nn.Linear(c.width, c.embedding_width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, u: torch.Tensor, raw_condition: torch.Tensor,
                peak_states: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
        require_compiled_cuda_bf16(u)
        c = self.config
        b = u.shape[0]
        if u.shape != (b, c.embedding_width) or raw_condition.shape != (b, c.state_width):
            raise ValueError('U/raw condition shape mismatch')
        if peak_states.shape != (b, c.max_peaks, c.state_width):
            raise ValueError('peak states shape mismatch')
        if peak_mask.shape != (b, c.max_peaks) or peak_mask.dtype != torch.bool:
            raise ValueError('peak mask must be B,max_peaks boolean (True means valid)')
        states, mask = connector_slot_states(raw_condition, peak_states, peak_mask, c.arm)
        indices = torch.arange(c.max_peaks + 1, device=u.device)
        kinds = (indices != 0).long()
        count = self.count(peak_mask.sum(-1, keepdim=True).to(u.dtype) / c.max_peaks)
        memory = self.state_projection(states) + self.slot(indices) + self.kind(kinds)
        memory = self.memory_norm(memory + self.u_projection(u)[:, None] + count[:, None])
        x = self.queries[None].expand(b, -1, -1)
        q = self.q(self.query_norm(x)).view(b, c.latent_tokens, c.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(b, c.max_peaks + 1, 2, c.heads, -1).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None], dropout_p=0.0)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(b, c.latent_tokens, c.width))
        x = x + self.ffn(self.ffn_norm(x))
        return self.output(x)


def encode_with_condition_tokens(generator: Generator, u: torch.Tensor,
                                 condition_tokens: torch.Tensor, heavy: torch.Tensor,
                                 hydrogen: torch.Tensor, mass: torch.Tensor
                                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generator.encode's exact no-relative, zero-noise route with replaced conditions.

    Frozen weights still participate in autograd: no detach or no_grad is permitted
    here because connector gradients must traverse the frozen encoder and decoder.
    """
    require_compiled_cuda_bf16(u)
    b = u.shape[0]
    h = torch.cat([heavy, hydrogen.reshape(b, 1)], dim=-1)
    formula = generator.formula(torch.cat([count_features(h), mass.reshape(b, 1).float() / 1000], -1))
    noise = u.new_zeros(b)
    cond = condition_tokens + generator.noise(noise.reshape(b, 1).float())[:, None]
    memory = torch.cat([cond, formula[:, None]], 1)
    mask = torch.ones(b, cond.shape[1] + 1, dtype=torch.bool, device=u.device)
    for block in generator.encoder:
        memory = block(memory, mask[:, None, None, :])
    return generator.encoder_norm(memory), mask


class FrozenGeneratorConnector(nn.Module):
    """Teacher-forced frozen generator with a trainable residual condition interface."""

    def __init__(self, generator: Generator, config: ConnectorConfig):
        super().__init__()
        if (generator.config.d_embed, generator.config.d, generator.config.cond_tokens) != (
                config.embedding_width, config.embedding_width, config.latent_tokens):
            raise ValueError('generator and connector condition dimensions differ')
        self.generator = generator.requires_grad_(False).eval()
        self.connector = SpectralConnector(config)

    def train(self, mode: bool = True):
        super().train(mode)
        self.generator.eval()
        return self

    def encode(self, u: torch.Tensor, raw_condition: torch.Tensor,
               peak_states: torch.Tensor, peak_mask: torch.Tensor, heavy: torch.Tensor,
               hydrogen: torch.Tensor, mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one query once for shared-memory candidate scoring."""
        require_compiled_cuda_bf16(u)
        offsets = self.connector(u, raw_condition, peak_states, peak_mask)
        c = self.generator.config
        condition = self.generator.condition(u).view(u.shape[0], c.cond_tokens, c.d) + offsets
        return encode_with_condition_tokens(self.generator, u, condition, heavy, hydrogen, mass)

    def forward(self, tokens: torch.Tensor, u: torch.Tensor, raw_condition: torch.Tensor,
                peak_states: torch.Tensor, peak_mask: torch.Tensor, heavy: torch.Tensor,
                hydrogen: torch.Tensor, mass: torch.Tensor, token_atoms: torch.Tensor) -> torch.Tensor:
        require_compiled_cuda_bf16(u)
        memory, mask = self.encode(u, raw_condition, peak_states, peak_mask, heavy, hydrogen, mass)
        remaining = heavy[:, None] - token_atoms[tokens].cumsum(1)
        return self.generator.decode(tokens, remaining, memory, mask)
