"""The pre-norm transformer block shared by the forward and inverse models (modded-nanogpt recipe)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ReLU2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and MLP over token rows (batch, tokens, d), attention restricted by
    `mask` (bool, True = attend; or an additive float bias), broadcastable to (batch, heads, L, L).

    Recipe options: `qk_norm` RMS-normalises queries and keys per head, `zero_init` starts both
    residual output projections at zero (the block starts as the identity), `relu2` uses ReLU^2 in
    the MLP (else GELU). `dropout` applies to the attention weights and to both residual branches."""

    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float = 0.0, qk_norm: bool = True,
                 zero_init: bool = True, relu2: bool = True):
        super().__init__()
        self.heads, self.qk_norm, self.dropout = heads, qk_norm, dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2() if relu2 else nn.GELU(), nn.Linear(ffn_mult * d, d))
        if zero_init:
            for lin in (self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, queries: int | None = None) -> torch.Tensor:
        """The block's output; with `queries`, only that of the first `queries` tokens (B, queries, d),
        which still attend to every token: the rest skip the query projection, attention output and MLP. A mask
        with a query axis (B or 1, heads or 1, N, N) must then be given as its first `queries` rows, [:, :, :queries]."""
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        h = self.ln1(x)
        if queries is None:
            q, k, v = self.qkv(h).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        else:
            w, b = self.qkv.weight, self.qkv.bias
            q = F.linear(h[:, :queries], w[:d], b[:d]).view(B, queries, self.heads, d // self.heads).transpose(1, 2)
            k, v = F.linear(h, w[d:], b[d:]).view(B, N, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            x = x[:, :queries]
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self._drop(self.out(a.transpose(1, 2).reshape(B, x.shape[1], d)), p)
        return x + self._drop(self.ffn(self.ln2(x)), p)

    @staticmethod
    def _drop(x: torch.Tensor, p: float) -> torch.Tensor:
        return F.dropout(x, p) if p > 0 else x  # no mask kernel when dropout is off
