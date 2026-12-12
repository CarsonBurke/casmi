"""The pre-norm transformer block shared by the forward and inverse models (modded-nanogpt recipe)."""

from __future__ import annotations

import contextlib
import math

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
        if queries is None:
            x = x + self.attn_branch(x, mask)
            return x + self.mlp_branch(x)
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        h = self.ln1(x)
        w, b = self.qkv.weight, self.qkv.bias
        q = F.linear(h[:, :queries], w[:d], b[:d]).view(B, queries, self.heads, d // self.heads).transpose(1, 2)
        k, v = F.linear(h, w[d:], b[d:]).view(B, N, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x[:, :queries]
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self._drop(self.out(a.transpose(1, 2).reshape(B, queries, d)), p)
        return x + self.mlp_branch(x)

    def attn_branch(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The attention sublayer's residual branch on its input stream `x` (B, N, d): what `forward` adds to `x`
        (`AttnRes` mixes the stream each branch reads)."""
        B, N, d = x.shape
        p = self.dropout if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        return self._drop(self.out(a.transpose(1, 2).reshape(B, N, d)), p)

    def mlp_branch(self, x: torch.Tensor) -> torch.Tensor:
        """The MLP sublayer's residual branch on its input stream `x`."""
        return self._drop(self.ffn(self.ln2(x)), self.dropout if self.training else 0.0)

    @staticmethod
    def _drop(x: torch.Tensor, p: float) -> torch.Tensor:
        return F.dropout(x, p) if p > 0 else x  # no mask kernel when dropout is off


class AttnRes(nn.Module):
    """Full attention residuals over a stack of pre-norm blocks (`TransformerBlock`s): each sublayer (a block's
    attention, then its MLP) reads, in place of the summed residual stream, a per-token softmax mixture of the
    stream's sources (the embedding and every earlier sublayer's branch output), and so does the stack's final
    reader. Source i's weight for reader l is softmax_i(w_l . RMSNorm(v_i)), w_l a learned pseudo-query per reader
    (`query`, 2 * blocks + 1 rows of d), and the mixture is scaled by its source count n_l:

        h_l = n_l * sum_i a_li v_i,   a_l = softmax_i(w_l . v_i / rms(v_i))

    At w = 0 the weights are uniform, so h_l is the sum residual: exactly in real arithmetic, to float32 rounding
    here (the weights and the mixture are float32 under any autocast, as the summed stream is; the summation order
    differs from the running sum's). So a network of sum-residual blocks loads unchanged with `query` at zero, and
    its every reader (each block's LayerNorms, the final one) reads the same input.

    Cost: a source's logits for every reader are one float32 GEMM against all the queries, when the source is made
    (O(depth) reads of the sources); each reader's mixture reads its n_l sources (O(depth^2) in all, the method's
    own). The mixture is a loop of multiply-adds, not a stacked tensor: autograd keeps the sources themselves (every
    branch output, which a running sum frees) and a float32 weight per token and source, no copy per reader.

    `trace`: a list to append each reader's mean normalised weight entropy H(a_l) / log(n_l) to, over the tokens
    `forward`'s `valid` marks (all without it; detached: eager diagnostics, `depth_entropy`), None in training."""

    def __init__(self, d: int, blocks: int, eps: float = 1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(2 * blocks + 1, d))
        self.eps = eps
        self.trace: list | None = None

    def forward(self, blocks, x: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """The stack's output stream under attention residuals: what the final reader reads (B, N, d), from the
        embedding `x` through `blocks` (each `attn_branch` then `mlp_branch`). `valid` (B, N bool): the tokens the
        trace averages over (padding left out), read only while tracing."""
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
        """Source `v`'s logit for every reader, (..., readers) float32 (float64 for a float64 `v`): w . v / rms(v)."""
        acc = torch.promote_types(v.dtype, torch.float32)
        with torch.autocast(v.device.type, enabled=False):
            v = v.to(acc)
            inv = torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps)
            return (v @ self.query.to(acc).T) * inv

    def mix(self, reader: int, values: list[torch.Tensor], logits: list[torch.Tensor],
            valid: torch.Tensor | None = None) -> torch.Tensor:
        """Reader `reader`'s input: the weighted sum of its sources `values` (logits by source, `logits`); `valid`:
        `forward`'s."""
        a = torch.softmax(torch.stack([g[..., reader] for g in logits]), 0)  # (n, ...)
        if isinstance(self.trace, list):
            n = len(values)
            ent = -(a * torch.log(a.clamp_min(1e-30))).sum(0) / math.log(n) if n > 1 else torch.ones_like(a[0])
            self.trace.append((ent[valid] if valid is not None else ent).mean().item())
        h = values[0] * a[0, ..., None]
        for v, ai in zip(values[1:], a[1:], strict=True):
            h = h + v * ai[..., None]
        return h * len(values)


class _Traced(Exception):
    """Raised once every traced `AttnRes` has run: the rest of the call is not needed."""


def depth_entropy(module: nn.Module, run) -> dict[str, list[float]]:
    """Each `AttnRes` in `module`'s mean normalised depth-weight entropy per reader (1: uniform, the sum
    residual; 0: one source) over its first forward in one eager call `run()`, by module name. The call stops (no
    grad) as soon as every one has run once: what follows (the rest of a loss, its other networks) would only add
    eager activation memory beside the step graphs' pools (job 23037: a whole loss's eager forward ran out of VRAM)."""
    found = {n: m for n, m in module.named_modules() if isinstance(m, AttnRes)}
    pending = set(found)

    def done(name):
        def hook(m, args, out):
            if m.trace is not None:
                m.trace = tuple(m.trace)  # frozen: a later forward in the same call traces nothing more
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
