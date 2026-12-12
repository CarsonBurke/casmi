"""Learn a correction to a physical posterior on a set of distinct chemical drawings.

The ion and molecule sets have different tokenizers and share the same attention
stack. A measured ion's marked foreground likelihood is a bipartite edge, in
both directions. Candidate order, raw indices and scan numbers never enter a
learned projection. The prior selects the relevant disagreement between rivals.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import rel_pool, relational


def competition(marks: Tensor, valid: Tensor, prices: Tensor, available: Tensor):
    """Two posterior moments, plus signed contrast against equally plausible drawings."""
    signal = marks.float().masked_fill(~(available[:, :, None] & valid[:, None, :]), 0)
    logp = prices.masked_fill(~available, -torch.inf).log_softmax(-1)
    weight = logp.exp()[:, None]
    mean = weight @ signal
    diff = (signal - mean).masked_fill(~available[:, :, None], 0)
    rms = (weight @ diff.square()).sqrt()
    background = signal.sum(1, keepdim=True) / available.sum(1)[:, None, None]
    summary = torch.cat((mean, rms, background, signal.amax(1, keepdim=True)), 1).transpose(1, 2)
    return diff, summary, logp


def attention_bias(ions: Tensor, available: Tensor, diff: Tensor) -> Tensor:
    """Conserve all valid edges. Missing marks are informative against positive rivals."""
    active = ions[..., 0] > 0
    same_scan = ions[:, None, :, 5] == ions[:, :, None, 5]
    n = available.shape[1]
    self_graph = diff.new_zeros(len(ions), n, n)
    graph = torch.cat((self_graph, diff), 2)
    peak = torch.cat((diff.transpose(1, 2), same_scan.to(diff.dtype)), 2)
    key = torch.cat((available, active), 1)
    return torch.cat((graph, peak), 1).masked_fill(~key[:, None, :], -torch.inf)[:, None]


class Block(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.heads = width // 64
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width, bias=False),
        )
        with torch.no_grad():
            self.output.weight.mul_((2 * depth) ** -0.5)
            self.ff[-1].weight.mul_((2 * depth) ** -0.5)

    def forward(self, x, bias):
        qkv = self.qkv(self.pre(x)).view(*x.shape[:2], 3, self.heads, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.output(y.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Reader(nn.Module):
    """Joint listwise reader anchored at the exact frozen scalar score before training."""

    def __init__(self, width=384, depth=8):
        super().__init__()
        if width % 64 or not depth:
            raise ValueError("attention needs complete heads and at least one round")
        self.register_buffer("freq", torch.exp2(torch.arange(-8, 8).float()))
        self.chemical = nn.Embedding(4096, 32)
        self.adduct = nn.Embedding(22, 16)
        self.peaks = nn.Sequential(nn.Linear(196, width), nn.LayerNorm(width))
        self.slot = nn.Parameter(torch.randn(16, width))
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, 128, bias=False)
        self.word = nn.Parameter(torch.randn(relational.VOCAB, 128) / math.sqrt(128))
        self.drawings = nn.Sequential(nn.Linear(100, width), nn.LayerNorm(width))
        self.fusion = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList(Block(width, depth) for _ in range(depth))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1, bias=False))
        nn.init.zeros_(self.read[-1].weight)
        # Unvisited acquisition codes remain exactly neutral.
        nn.init.zeros_(self.chemical.weight)
        nn.init.zeros_(self.adduct.weight)

    def graph(self, peaks, valid, codes, available, logp):
        slot = self.slot.to(peaks.dtype).expand(len(peaks), -1, -1)
        attn = slot @ self.key(peaks).transpose(1, 2) / math.sqrt(peaks.size(-1))
        summary = attn.masked_fill(~valid[:, None], -torch.inf).softmax(-1) @ self.value(peaks)
        table = F.linear(summary, self.word).transpose(1, 2).contiguous()
        energy = rel_pool.pool(table, codes)
        centered = energy - (logp.exp()[:, :, None] * energy).sum(1, keepdim=True)
        size = (codes[..., 0] > 0).sum(-1).float()
        feature = torch.stack(
            (logp.masked_fill(~available, 0).asinh(), logp.exp(), size / 32, size.log1p() / 4), -1
        )
        return self.drawings(torch.cat((energy, centered, feature), -1))

    def forward(self, ions, codes, marks, prices, available):
        valid = ions[..., 0] > 0
        with torch.autocast(ions.device.type, enabled=False):
            diff, summary, logp = competition(marks, valid, prices, available)
            bias = attention_bias(ions, available, diff)
            fields = relational.IonEncoder.describe(self, ions)
        peak = self.peaks(torch.cat((fields, summary), dim=2))
        drawing = self.graph(peak, valid, codes, available, logp)
        contrast = (diff @ peak) / valid.sum(-1).float().sqrt()[:, None, None]
        drawing = drawing + self.fusion(contrast)
        state = torch.cat((drawing, peak), dim=1)
        bias = bias.to(state.dtype)
        for layer in self.layers:
            state = layer(state, bias)
        return self.read(state[:, : prices.shape[1]]).squeeze(-1).float().masked_fill(~available, 0)
