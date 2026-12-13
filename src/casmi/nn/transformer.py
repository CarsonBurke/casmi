from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention


class ReLU2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class TransformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float = 0.0, qk_norm: bool = True,
                 zero_init: bool = True, relu2: bool = True, attn_dropout: float | None = None):
        super().__init__()
        self.heads, self.qk_norm, self.dropout = heads, qk_norm, dropout
        self.attn_dropout = dropout if attn_dropout is None else attn_dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2() if relu2 else nn.GELU(), nn.Linear(ffn_mult * d, d))
        if zero_init:
            for lin in (self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | BlockMask, queries: int | None = None) -> torch.Tensor:
        if queries is None:
            x = x + self.attn_branch(x, mask)
            return x + self.mlp_branch(x)
        assert not isinstance(mask, BlockMask)
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        ap = self.attn_dropout if self.training else 0.0
        h = self.ln1(x)
        w, b = self.qkv.weight, self.qkv.bias
        q = F.linear(h[:, :queries], w[:d], b[:d]).view(B, queries, self.heads, d // self.heads).transpose(1, 2)
        k, v = F.linear(h, w[d:], b[d:]).view(B, N, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x[:, :queries]
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=ap)
        x = x + self._drop(self.out(a.transpose(1, 2).reshape(B, queries, d)), p)
        return x + self.mlp_branch(x)

    def attn_branch(self, x: torch.Tensor, mask: torch.Tensor | BlockMask) -> torch.Tensor:
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        ap = self.attn_dropout if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        if isinstance(mask, BlockMask):
            assert ap == 0.0
            a = flex_attention(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=ap)
        return self._drop(self.out(a.transpose(1, 2).reshape(B, N, d)), p)

    def mlp_branch(self, x: torch.Tensor) -> torch.Tensor:
        return self._drop(self.ffn(self.ln2(x)), self.dropout if self.training else 0.0)

    @staticmethod
    def _drop(x: torch.Tensor, p: float) -> torch.Tensor:
        return F.dropout(x, p) if p > 0 else x


class AttnRes(nn.Module):
    def __init__(self, d: int, blocks: int, eps: float = 1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(2 * blocks + 1, d))
        self.eps = eps
        self.trace: list | None = None

    def forward(self, blocks, x: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        assert len(self.query) == 2 * len(blocks) + 1, "one pseudo-query per sublayer and the final reader"
        values, logits = [x], [self.logits(x)]
        for i, block in enumerate(blocks):
            for j, branch in enumerate((block.attn_branch, block.mlp_branch)):
                h = self.mix(2 * i + j, values, logits, valid)
                v = branch(h, mask) if j == 0 else branch(h)
                values.append(v)
                logits.append(self.logits(v))
        return self.mix(len(self.query) - 1, values, logits, valid)

    def logits(self, v: torch.Tensor) -> torch.Tensor:
        acc = torch.promote_types(v.dtype, torch.float32)
        with torch.autocast(v.device.type, enabled=False):
            v = v.to(acc)
            inv = torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps)
            return (v @ self.query.to(acc).T) * inv

    def mix(self, reader: int, values: list[torch.Tensor], logits: list[torch.Tensor],
            valid: torch.Tensor | None = None) -> torch.Tensor:
        a = torch.softmax(torch.stack([g[..., reader] for g in logits]), 0)
        if isinstance(self.trace, list):
            n = len(values)
            ent = -(a * torch.log(a.clamp_min(1e-30))).sum(0) / math.log(n) if n > 1 else torch.ones_like(a[0])
            self.trace.append((ent[valid] if valid is not None else ent).mean().item())
        h = values[0] * a[0, ..., None]
        for v, ai in zip(values[1:], a[1:], strict=True):
            h = h + v * ai[..., None]
        return h * len(values)


class _Traced(Exception):
    ...


def depth_entropy(module: nn.Module, run) -> dict[str, list[float]]:
    found = {n: m for n, m in module.named_modules() if isinstance(m, AttnRes)}
    pending = set(found)

    def done(name):
        def hook(m, args, out):
            if m.trace is not None:
                m.trace = tuple(m.trace)
            pending.discard(name)
            if not pending:
                raise _Traced
        return hook

    for m in found.values():
        m.trace = []
    hooks = [m.register_forward_hook(done(n)) for n, m in found.items()]
    try:
        with torch.no_grad(), contextlib.suppress(_Traced):
            run()
        return {n: list(m.trace) for n, m in found.items()}
    finally:
        for h in hooks:
            h.remove()
        for m in found.values():
            m.trace = None
