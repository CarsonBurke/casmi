from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention


class ReLU2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(x)
        if y.dtype == torch.float16:
            y = y.clamp(max=250.0)
        return y.square()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1] * 2
    xr, xu = x[..., :r], x[..., r:]
    x0, x1 = xr[..., 0::2], xr[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat([torch.stack((y0, y1), dim=-1).flatten(-2), xu], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_mult: int, dropout: float = 0.0, qk_norm: bool = True,
                 zero_init: bool = True, relu2: bool = True, attn_dropout: float | None = None, *,
                 attn_gate: bool = False, xsa: bool = False, resid_lambdas: bool = False,
                 rms_norm: bool = False, bias: bool = True, v_res: bool = False):
        super().__init__()
        self.heads, self.qk_norm, self.dropout = heads, qk_norm, dropout
        self.attn_dropout = dropout if attn_dropout is None else attn_dropout
        self.ln1 = None if rms_norm else nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=bias)
        self.out = nn.Linear(d, d, bias=bias)
        self.ln2 = None if rms_norm else nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d, bias=bias),
            ReLU2() if relu2 else nn.GELU(),
            nn.Linear(ffn_mult * d, d, bias=bias),
        )
        if zero_init:
            for lin in (self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
        self.attn_gate = nn.Linear(d, heads, bias=True) if attn_gate else None
        if self.attn_gate is not None:
            nn.init.zeros_(self.attn_gate.weight)
            nn.init.zeros_(self.attn_gate.bias)
        if xsa:
            self.xsa_alpha = nn.Parameter(torch.zeros(1, heads, 1, 1))
            self.xsa_alpha.scalar = True
        else:
            self.xsa_alpha = None
        if resid_lambdas:
            self.resid_lambda = nn.Parameter(torch.ones(2))
            self.post_lambda = nn.Parameter(torch.ones(2))
            self.resid_lambda.scalar = True
            self.post_lambda.scalar = True
        else:
            self.resid_lambda = None
            self.post_lambda = None
        if v_res:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))
            self.v_lambda.scalar = True
        else:
            self.v_lambda = None

    def value_embed(self, x: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        h = self._norm(x, self.ln1)
        w, b = self.qkv.weight, self.qkv.bias
        return F.linear(h, w[2 * d:], None if b is None else b[2 * d:]).view(B, N, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | BlockMask, queries: int | None = None,
                v0: torch.Tensor | None = None,
                rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                return_v: bool = False):
        if return_v:
            attn, v_out = self.attn_branch(x, mask, queries=queries, v0=v0, rope=rope, return_v=True)
        else:
            attn = self.attn_branch(x, mask, queries=queries, v0=v0, rope=rope)
        if queries is not None:
            x = x[:, :queries]
        x = self._resid(x, attn, 0)
        out = self._resid(x, self.mlp_branch(x), 1)
        return (out, v_out) if return_v else out

    def attn_branch(self, x: torch.Tensor, mask: torch.Tensor | BlockMask, queries: int | None = None,
                    v0: torch.Tensor | None = None,
                    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                    return_v: bool = False):
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        ap = self.attn_dropout if self.training else 0.0
        h = self._norm(x, self.ln1)
        if queries is None:
            h_q = h
            q, k, v = self.qkv(h).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            q_len = N
        else:
            assert not isinstance(mask, BlockMask)
            assert rope is None
            h_q = h[:, :queries]
            w, b = self.qkv.weight, self.qkv.bias
            q = F.linear(h_q, w[:d], None if b is None else b[:d]).view(B, queries, self.heads, d // self.heads).transpose(1, 2)
            k, v = F.linear(h, w[d:], None if b is None else b[d:]).view(B, N, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            q_len = queries
        v_raw = v if return_v else None
        if self.v_lambda is not None and v0 is not None:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        if rope is not None:
            cos, sin = rope
            cos = cos.to(q.dtype)[:, None]
            sin = sin.to(q.dtype)[:, None]
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        if isinstance(mask, BlockMask):
            assert ap == 0.0
            a = flex_attention(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=ap)
        if self.xsa_alpha is not None:
            v_q = v if queries is None else v[:, :, :queries]
            acc = torch.promote_types(a.dtype, torch.float32)
            a_acc = a.to(acc)
            v_unit = F.normalize(v_q.to(acc), dim=-1, eps=1e-6)
            proj = (a_acc * v_unit).sum(dim=-1, keepdim=True) * v_unit
            a = (a_acc - torch.tanh(self.xsa_alpha.to(acc)) * proj).to(a.dtype)
        if self.attn_gate is not None:
            a = a * (2.0 * torch.sigmoid(self.attn_gate(h_q))).to(a.dtype).transpose(1, 2).unsqueeze(-1)
        out = self._drop(self.out(a.transpose(1, 2).reshape(B, q_len, d)), p)
        return (out, v_raw) if return_v else out

    def mlp_branch(self, x: torch.Tensor) -> torch.Tensor:
        return self._drop(self.ffn(self._norm(x, self.ln2)), self.dropout if self.training else 0.0)

    def _resid(self, x: torch.Tensor, delta: torch.Tensor, idx: int) -> torch.Tensor:
        if self.resid_lambda is None:
            return x + delta
        return self.resid_lambda[idx].to(x.dtype) * x + self.post_lambda[idx].to(delta.dtype) * delta

    @staticmethod
    def _norm(x: torch.Tensor, ln: nn.Module | None) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],)) if ln is None else ln(x)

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
