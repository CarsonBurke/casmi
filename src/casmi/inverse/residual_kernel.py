"""Deterministic inference reductions over a label-blind molecular shortlist.

Each candidate contains distinct nonzero codes across the 48 × 4 slots.
Zero padding can occur anywhere, including within a site's four radii.
The caller masks repeated IDs before any reduction.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

VOCAB = 16384


def _check(codes: Tensor) -> tuple[int, int]:
    if codes.ndim != 4 or codes.shape[2:] != (48, 4) or codes.dtype != torch.int16:
        raise ValueError("expected int16 [B,K,48,4] site IDs")
    b, k = codes.shape[:2]
    if not codes.is_contiguous() or not 1 <= k <= 128 or codes.device.type not in ("cpu", "cuda"):
        raise ValueError("expected contiguous CPU or CUDA codes with 1 to 128 offers")
    if codes.device.type == "cpu" and ((codes < 0) | (codes >= VOCAB)).any():
        raise ValueError("site ID outside vocabulary")
    return b, k


def _probability_inputs(codes: Tensor, prob: Tensor, choice: Tensor) -> tuple[int, int]:
    b, k = _check(codes)
    if prob.shape != (b, k) or prob.dtype != torch.float32 or prob.device != codes.device:
        raise ValueError("expected FP32 offer mass [B,K] on the code device")
    if choice.shape != (b,) or choice.dtype != torch.int64 or choice.device != codes.device:
        raise ValueError("expected int64 choice [B] on the code device")
    if codes.device.type == "cpu" and ((choice < 0) | (choice > k)).any():
        raise ValueError("expected a candidate index or K for a miss")
    return b, k


def _table_inputs(codes: Tensor, table: Tensor) -> tuple[int, int]:
    b, k = _check(codes)
    if table.shape != (b, VOCAB, 8) or table.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected BF16 or FP32 [B,16384,8] table")
    if not table.is_contiguous() or table.device != codes.device:
        raise ValueError("expected contiguous table on the code device")
    return b, k


@torch.no_grad()
def moments_reference(codes: Tensor, prob: Tensor, choice: Tensor) -> Tensor:
    """Torch oracle. Count integer memberships before dividing by the number of live offers."""
    b, k = _probability_inputs(codes, prob, choice)
    alive = codes.ne(0).any((-2, -1))
    chosen = choice[:, None] == torch.arange(k, device=codes.device)
    index = codes.flatten(1).long()
    value = torch.stack((prob, alive.float(), chosen.float()), -1)
    output = prob.new_zeros(b, VOCAB, 3)
    output.scatter_add_(1, index[..., None].expand(-1, -1, 3), value.repeat_interleave(192, 1))
    output[:, 0] = 0
    output[..., 1] /= alive.sum(1, keepdim=True).clamp_min(1)
    return output


@torch.no_grad()
def sum_sites_reference(codes: Tensor, table: Tensor) -> Tensor:
    """Torch oracle for the sum of each radius's eight values across positive site IDs."""
    b, _ = _table_inputs(codes, table)
    rows = torch.arange(b, device=codes.device)
    selected = table[rows[:, None, None, None], codes.long()]
    return selected.masked_fill(codes[..., None] == 0, 0).sum(2, dtype=torch.float32)


@triton.jit
def _mark(CODES, MASKS, COUNT, K: tl.constexpr, WORDS: tl.constexpr, V: tl.constexpr):
    # One program per candidate. Integer OR and integer count are order-independent.
    row = tl.program_id(0)
    b, candidate = row // K, row % K
    slot = tl.arange(0, 256)
    index = tl.load(CODES + row * 192 + slot, slot < 192, 0).to(tl.int32)
    valid = (index > 0) & (index < V)
    target = MASKS + (b * WORDS + candidate // 32) * V
    tl.atomic_or(target + index, 1 << (candidate % 32), mask=valid, sem="relaxed")
    live = tl.max(valid.to(tl.int32), 0)
    invalid = tl.max(((index < 0) | (index >= V)).to(tl.int32), 0)
    # Signal a malformed producer without issuing an invalid memory read or synchronizing.
    tl.atomic_add(COUNT + b, live - invalid * 256, sem="relaxed")


@triton.jit
def _subsets(PROB, LUT, K: tl.constexpr, GROUPS: tl.constexpr):
    # Eight offers fit in a byte. Every pattern points to a fixed FP32 sum.
    row = tl.program_id(0)
    b, group = row // GROUPS, row % GROUPS
    pattern = tl.arange(0, 256)
    total = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(8):
        idx = group * 8 + j
        p = tl.load(PROB + b * K + idx, idx < K, 0.0)
        total += tl.where((pattern & (1 << j)) != 0, p, 0.0)
    tl.store(LUT + row * 256 + pattern, total)


@triton.jit
def _reduce(
    MASKS, COUNT, LUT, CHOICE, OUT, K: tl.constexpr, WORDS: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(1)
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(COUNT + b)
    choice = tl.load(CHOICE + b)
    p = tl.full((BLOCK,), 0.0, tl.float32)
    hits = tl.full((BLOCK,), 0, tl.int32)
    selected = tl.full((BLOCK,), 0, tl.int32)
    for word in tl.static_range(WORDS):
        row = b * WORDS + word
        mask = tl.load(MASKS + row * V + indices)
        hits += libdevice.popc(mask)
        match = (mask >> (choice.to(tl.int32) & 31)) & 1
        selected += tl.where(choice // 32 == word, match, 0)
        for byte in tl.static_range(4):
            address = (mask >> (byte * 8)) & 255
            p += tl.load(LUT + (row * 4 + byte) * 256 + address, address != 0, 0.0)
    out = OUT + (b * V + indices) * 3
    invalid = (live < 0) | (choice < 0) | (choice > K)
    tl.store(out, tl.where(invalid, float("nan"), p))
    tl.store(out + 1, hits.to(tl.float32) / tl.maximum(live, 1))
    tl.store(out + 2, selected.to(tl.float32))


@triton.jit
def _sum_sites(CODES, TABLE, OUT, K: tl.constexpr, V: tl.constexpr):
    row = tl.program_id(0)
    s, r, d = tl.arange(0, 64), tl.arange(0, 4), tl.arange(0, 8)
    address = row * 192 + s[:, None] * 4 + r[None, :]
    ids = tl.load(CODES + address, s[:, None] < 48, 0).to(tl.int32)
    active = (ids > 0) & (ids < V)
    source = TABLE + ((row // K) * V + ids[:, :, None]) * 8 + d[None, None, :]
    values = tl.load(source, active[:, :, None], 0.0).to(tl.float32)
    bad = tl.max(((ids < 0) | (ids >= V)).to(tl.int32), axis=0)
    total = tl.sum(values, axis=0)
    tl.store(OUT + row * 32 + r[:, None] * 8 + d[None, :], tl.where(bad[:, None] != 0, float("nan"), total))


@torch.no_grad()
def moments(codes: Tensor, prob: Tensor, choice: Tensor) -> Tensor:
    """Return FP32 [B,16384,3] search mass, uniform live fraction and selected membership."""
    if codes.device.type == "cpu":
        return moments_reference(codes, prob, choice)
    b, k = _probability_inputs(codes, prob, choice)
    out = prob.new_empty(b, VOCAB, 3)
    if b:
        words = triton.cdiv(k, 32)
        with torch.cuda.device(codes.device):
            masks = codes.new_zeros((b, words, VOCAB), dtype=torch.int32)
            count = codes.new_zeros(b, dtype=torch.int32)
            lut = prob.new_empty(b, words, 4, 256)
            _mark[(b * k,)](codes, masks, count, k, words, VOCAB)
            _subsets[(b * words * 4,)](prob.contiguous(), lut, k, words * 4)
            _reduce[(VOCAB // 256, b)](masks, count, lut, choice.contiguous(), out, k, words, VOCAB, 256)
    return out


@torch.no_grad()
def sum_sites(codes: Tensor, table: Tensor) -> Tensor:
    """Return FP32 [B,K,4,8] sums over positive site IDs, excluding the zero slot entirely."""
    if codes.device.type == "cpu":
        return sum_sites_reference(codes, table)
    b, k = _table_inputs(codes, table)
    out = table.new_empty((b, k, 4, 8), dtype=torch.float32)
    if b:
        with torch.cuda.device(codes.device):
            _sum_sites[(b * k,)](codes, table, out, k, VOCAB)
    return out
