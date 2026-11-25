"""Formula and inverse-embedding conditioned SMILES encoder-decoder.

Training and incremental inference use identical remaining-atom features. Incremental
inference caches self-attention states and projected encoder keys/values per layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.denovo.tokens import HEAVY
from casmi.transformer import ReLU2, TransformerBlock

N_HEAVY = len(HEAVY)


@dataclass
class GeneratorConfig:
    vocab: int = 64
    d: int = 512
    heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    d_embed: int = 512
    cond_tokens: int = 4
    relatives: int = 4
    max_len: int = 162
    rel_len: int = 162
    pad: int = 0


def count_features(counts: torch.Tensor) -> torch.Tensor:
    """Unsigned count features; signed differences use sign-preserving log features."""
    c = counts.float()
    return torch.cat([c.sign() * torch.log1p(c.abs()), c / 32], dim=-1)


@dataclass
class PrefixCache:
    query_starts: torch.Tensor
    key_starts: torch.Tensor
    used: torch.Tensor
    finished: torch.Tensor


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
    prefix: PrefixCache | None = None

    def index_select(self, indices: torch.Tensor) -> DecodeCache:
        """Reorder/duplicate beam ancestry, retaining the populated self-attention prefix."""
        if self.cross_draws > 1 or self.prefix is not None:
            raise ValueError("fixed query-group caches do not support beam reordering")
        def cross_select(t):
            # All beams for one query share encoder projections. Preserve the
            # broadcast view instead of materialising B copies after every top-k.
            if t.shape[0] == 1 or t.stride(0) == 0:
                return t[:1].expand(indices.shape[0], *t.shape[1:])
            return t.index_select(0, indices)

        ctx = [(cross_select(k), cross_select(v)) for k, v in self.ctx] if self.ctx is not None else None
        ctx_mask = cross_select(self.ctx_mask) if self.ctx_mask is not None else None
        ctx_some = cross_select(self.ctx_some) if self.ctx_some is not None else None
        return DecodeCache([k.index_select(0, indices) for k in self.keys],
                           [v.index_select(0, indices) for v in self.values],
                           [(cross_select(k), cross_select(v)) for k, v in self.cross],
                           cross_select(self.mask), self.position, ctx, ctx_mask, ctx_some)


def cached_cross_attention(q: torch.Tensor, cross: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor,
                           dropout: float = 0.0, *, draws: int = 1, grouped: bool = False) -> torch.Tensor:
    if draws == 1:
        return F.scaled_dot_product_attention(q, *cross, attn_mask=mask[:, None, None, :], dropout_p=dropout)

    if grouped:
        # Draws are independent query positions attending to the same memory.
        owners, heads, head_dim = mask.shape[0], q.shape[1], q.shape[-1]
        queries = q.reshape(owners, draws, heads, head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(queries, *cross, attn_mask=mask[:, None, None, :],
                                                   dropout_p=dropout)
        return attended.transpose(1, 2).reshape(owners * draws, heads, 1, head_dim)

    # The compact cache owns one K/V per physical query. Keep the single-token
    # attention geometry by broadcasting it over that query's contiguous draws.
    k, v = cross
    return torch.cat([
        F.scaled_dot_product_attention(
            q[i * draws:(i + 1) * draws],
            k[i:i + 1].expand(draws, -1, -1, -1),
            v[i:i + 1].expand(draws, -1, -1, -1),
            attn_mask=mask[i:i + 1, None, None, :], dropout_p=dropout,
        )
        for i in range(mask.shape[0])
    ], dim=0)


def prefix_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, prefix: PrefixCache) -> torch.Tensor:
    from torch.nn.attention.varlen import varlen_attn

    length = k.shape[0] // q.shape[0]
    query = q[:, :, 0].to(k.dtype)
    result = varlen_attn(query, k, v, prefix.query_starts, prefix.key_starts, 1, length,
                         seqused_k=prefix.used, num_splits=1)
    return result[:, :, None]


class DecoderBlock(nn.Module):
    def __init__(self, c: GeneratorConfig):
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.ln1, self.ln_cross, self.ln2 = (nn.LayerNorm(c.d) for _ in range(3))
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.out = nn.Linear(c.d, c.d)
        self.cross_q = nn.Linear(c.d, c.d)
        self.cross_kv = nn.Linear(c.d, 2 * c.d)
        self.cross_out = nn.Linear(c.d, c.d)
        self.ffn = nn.Sequential(nn.Linear(c.d, c.ffn_mult * c.d), ReLU2(),
                                 nn.Linear(c.ffn_mult * c.d, c.d))
        for layer in (self.out, self.cross_out, self.ffn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def project_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = memory.shape
        k, v = self.cross_kv(memory).view(b, n, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return F.rms_norm(k, (k.shape[-1],)), v

    def project_cached_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store normalized keys in the attention value dtype before broadcasting.

        CUDA autocast computes RMS normalization in FP32 and SDPA consumes BF16.
        Quantizing once here avoids recasting the expanded memory at every token.
        The teacher-forced path continues to use `project_memory` directly.
        """
        k, v = self.project_memory(memory)
        return k.to(v.dtype), v

    def forward(self, x: torch.Tensor, cross: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor,
                cache: DecodeCache | None = None, layer: int = 0) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        p = self.dropout if self.training else 0.0
        if cache is not None:
            pos = cache.position
            keys, values = cache.keys[layer], cache.values[layer]
            if cache.prefix is not None:
                # Flat token-major storage is also the Flash input. Functionalization
                # can make a mutated input contiguous, so do not rely on a transpose view.
                rows = cache.prefix.key_starts[:-1].long() + pos
                keys.index_copy_(0, rows, k[:, :, 0].to(keys.dtype))
                values.index_copy_(0, rows, v[:, :, 0])
                if layer == 0:
                    used = torch.where(cache.prefix.finished, 1, pos.to(torch.int32) + 1)
                    cache.prefix.used.copy_(used)
            else:
                keys.index_copy_(2, pos.reshape(1), k.to(keys.dtype))
                values.index_copy_(2, pos.reshape(1), v)
            k, v = keys, values
        if cache is not None and cache.prefix is not None:
            a = prefix_attention(q, k, v, cache.prefix)
        else:
            attention_mask = ((torch.arange(k.shape[2], device=k.device) <= cache.position)[None, None, None, :]
                              if cache is not None else None)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask,
                                                is_causal=cache is None, dropout_p=p)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, n, d)), p=p, training=self.training)
        q = self.cross_q(self.ln_cross(x)).view(b, n, self.heads, d // self.heads).transpose(1, 2)
        q = F.rms_norm(q, (q.shape[-1],))
        a = cached_cross_attention(q, cross, mask, p, draws=cache.cross_draws if cache is not None else 1,
                                   grouped=cache.grouped_cross if cache is not None else False)
        x = x + F.dropout(self.cross_out(a.transpose(1, 2).reshape(b, n, d)), p=p, training=self.training)
        return x + F.dropout(self.ffn(self.ln2(x)), p=p, training=self.training)


class Generator(nn.Module):
    def __init__(self, config: GeneratorConfig):
        super().__init__()
        c = self.config = config
        if c.d % c.heads:
            raise ValueError('model width must be divisible by attention heads')
        self.token = nn.Embedding(c.vocab, c.d, padding_idx=c.pad)
        self.position = nn.Embedding(max(c.max_len, c.rel_len), c.d)
        self.condition = nn.Linear(c.d_embed, c.cond_tokens * c.d)
        self.formula = nn.Linear(2 * (N_HEAVY + 1) + 1, c.d)
        self.noise = nn.Linear(1, c.d)
        self.relative = nn.Linear(c.d_embed + 1 + 2 * N_HEAVY, c.d)
        self.relative_id = nn.Embedding(max(1, c.relatives), c.d)
        self.remaining = nn.Linear(2 * N_HEAVY, c.d)
        self.encoder = nn.ModuleList(TransformerBlock(c.d, c.heads, c.ffn_mult, c.dropout)
                                     for _ in range(c.enc_layers))
        self.encoder_norm = nn.LayerNorm(c.d)
        self.decoder = nn.ModuleList(DecoderBlock(c) for _ in range(c.dec_layers))
        self.decoder_norm = nn.LayerNorm(c.d)
        self.output = nn.Linear(c.d, c.vocab, bias=False)
        self.output.weight = self.token.weight

    def encode(self, embedding: torch.Tensor, heavy: torch.Tensor, hydrogen: torch.Tensor,
               mass: torch.Tensor, relative_tokens: torch.Tensor | None = None,
               relative_embeddings: torch.Tensor | None = None, relative_scores: torch.Tensor | None = None,
               relative_heavy: torch.Tensor | None = None, noise: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create memory; relative tensors are B,K,L / B,K,E / B,K / B,K,H.

        Relative PAD-only rows are absent. `noise` is the calibrated corruption magnitude
        (B,), not additional random perturbation; the caller supplies the noisy embedding.
        """
        b = embedding.shape[0]
        h = torch.cat([heavy, hydrogen.reshape(b, 1)], dim=-1)
        formula = self.formula(torch.cat([count_features(h), mass.reshape(b, 1).float() / 1000], -1))
        cond = self.condition(embedding).view(b, self.config.cond_tokens, self.config.d)
        noise = embedding.new_zeros(b) if noise is None else noise
        cond = cond + self.noise(noise.reshape(b, 1).float())[:, None]
        parts = [cond, formula[:, None]]
        masks = [torch.ones(b, cond.shape[1] + 1, dtype=torch.bool, device=embedding.device)]
        if relative_tokens is not None:
            if relative_embeddings is None or relative_scores is None or relative_heavy is None:
                raise ValueError('relative tokens require embeddings, scores and heavy counts')
            _, k, length = relative_tokens.shape
            if k > self.config.relatives or length > self.config.rel_len:
                raise ValueError('relative tensor exceeds configured shape')
            present = (relative_tokens != self.config.pad).any(-1)
            meta = self.relative(torch.cat([relative_embeddings, relative_scores[..., None],
                                           count_features(relative_heavy - heavy[:, None])], -1))
            identity = self.relative_id(torch.arange(k, device=embedding.device))[None, :, None]
            rows = self.token(relative_tokens) + self.position(torch.arange(length, device=embedding.device))
            rows = torch.cat([meta[:, :, None], rows], 2) + identity
            parts.append(rows.flatten(1, 2))
            masks.append(torch.cat([present[..., None], relative_tokens != self.config.pad], -1).flatten(1))
        memory, mask = torch.cat(parts, 1), torch.cat(masks, 1)
        for block in self.encoder:
            memory = block(memory, mask[:, None, None, :])
        return self.encoder_norm(memory), mask

    def decode(self, tokens: torch.Tensor, remaining: torch.Tensor, memory: torch.Tensor,
               memory_mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions) + self.remaining(count_features(remaining))
        for block in self.decoder:
            x = block(x, block.project_memory(memory), memory_mask)
        return self.output(self.decoder_norm(x))

    def forward(self, tokens: torch.Tensor, embedding: torch.Tensor, heavy: torch.Tensor,
                hydrogen: torch.Tensor, mass: torch.Tensor, token_atoms: torch.Tensor,
                **relatives: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits after each input token (BOS adds zero heavy atoms)."""
        remaining = heavy[:, None] - token_atoms[tokens].cumsum(1)
        memory, mask = self.encode(embedding, heavy, hydrogen, mass, **relatives)
        return self.decode(tokens, remaining, memory, mask)

    def init_cache(self, memory: torch.Tensor, memory_mask: torch.Tensor,
                   max_len: int | None = None, batch_size: int | None = None) -> DecodeCache:
        length = self.config.max_len if max_len is None else max_len
        if length > self.config.max_len:
            raise ValueError('decode length exceeds position embedding')
        cross = [block.project_cached_memory(memory) for block in self.decoder]
        batch_size = memory.shape[0] if batch_size is None else batch_size
        if batch_size != memory.shape[0]:
            if memory.shape[0] != 1:
                raise ValueError('only a single query memory can broadcast across sequences')
            cross = [(k.expand(batch_size, *k.shape[1:]), v.expand(batch_size, *v.shape[1:])) for k, v in cross]
            memory_mask = memory_mask.expand(batch_size, -1)
        shape = (batch_size, self.config.heads, length, self.config.d // self.config.heads)
        return DecodeCache([k.new_zeros(shape) for k, _ in cross],
                           [v.new_zeros(shape) for _, v in cross], cross, memory_mask,
                           torch.zeros((), device=memory.device, dtype=torch.long))

    def step(self, token: torch.Tensor, remaining: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Consume one token per active sequence and return B,V next-token logits."""
        x = self.token(token[:, None]) + self.position(cache.position)
        x = x + self.remaining(count_features(remaining))[:, None]
        for i, block in enumerate(self.decoder):
            x = block(x, cache.cross[i], cache.mask, cache, i)
        cache.position.add_(1)
        return self.output(self.decoder_norm(x))[:, 0]
