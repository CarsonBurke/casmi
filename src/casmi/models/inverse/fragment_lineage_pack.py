"""Transport a sparse charged ancestry graph to packed assignment addresses."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor


class Links(NamedTuple):
    parent: Tensor
    child: Tensor
    active: Tensor
    overflow: Tensor


@triton.jit
def _prefix(
    IDS,
    PRIMARY,
    SECOND,
    PREFIX,
    SHIFT,
    COUNT,
    ERROR,
    Q: tl.constexpr,
    OWNERS: tl.constexpr,
    W: tl.constexpr,
    G: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.arange(0, BLOCK)
    row = tl.load(IDS + q, q < Q, 0)
    valid = (q < Q) & (row >= 0) & (row < OWNERS)
    end = tl.load(PREFIX + (row + 1) * G, valid, 0)
    end1 = tl.load(PRIMARY + (row + 1) * W, valid, 0)
    end2 = tl.load(SECOND + (row + 1) * W, valid, 0)
    pairs = end - tl.load(PREFIX + row * G, valid, 0)
    first = end1 - tl.load(PRIMARY + row * W, valid, 0)
    second = end2 - tl.load(SECOND + row * W, valid, 0)
    n = tl.sum(pairs, 0)
    bad = (
        (tl.sum(valid.to(tl.int32), 0) != Q) | (n > CAP) | (tl.sum(first, 0) > N1) | (tl.sum(second, 0) > N2)
    )
    tl.store(ERROR, bad)
    tl.store(COUNT, tl.where(bad, 0, n))
    tl.store(SHIFT + q, tl.cumsum(pairs, 0) - end, q < Q)
    tl.store(SHIFT + Q + q, tl.cumsum(first, 0) - end1, q < Q)
    tl.store(SHIFT + 2 * Q + q, N1 + tl.cumsum(second, 0) - end2, q < Q)


@triton.jit
def _expand(
    IDS,
    PRIMARY,
    SECOND,
    PREFIX,
    PAIRS,
    SHIFT,
    COUNT,
    OUT,
    Q: tl.constexpr,
    G: tl.constexpr,
    STEP: tl.constexpr,
    CAP: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if tl.load(COUNT) > 0:
        group = program // LANES
        q = group // G
        src = tl.load(IDS + q) * G + group % G
        begin = tl.load(PREFIX + src)
        end = tl.load(PREFIX + src + 1)
        if begin < end:
            start = tl.load(PRIMARY + src * STEP)
            length = tl.load(PRIMARY + (src + 1) * STEP) - start
            x = start + tl.load(SHIFT + Q + q)
            y = tl.load(SECOND + src * STEP) + tl.load(SHIFT + 2 * Q + q) - length
            out = tl.load(SHIFT + q)
            for j in tl.range(begin + (program % LANES) * TILE, end, TILE * LANES):
                i = j + tl.arange(0, TILE)
                v = tl.load(PAIRS + i, i < end, 0)
                a = v & 65535
                b = (v >> 16) & 65535
                tl.store(OUT + i + out, a + tl.where(a < length, x, y), i < end)
                tl.store(OUT + CAP + i + out, b + tl.where(b < length, x, y), i < end)


class Store:
    """The device uses the same virtual IDs and hit budgets as the two readers."""

    def __init__(self, first, second, width, prefix, pairs, step, cap):
        self.n = (len(first) - 1) // width
        if (
            step < 1
            or width % step
            or cap < 1
            or 2 * cap >= 2**31
            or len(first) != len(second)
            or len(first) != self.n * width + 1
            or len(prefix) != self.n * (width // step) + 1
            or any(
                x.ndim != 1 or x.device != first.device or x.dtype != torch.int32 or not x.is_contiguous()
                for x in (first, second, prefix, pairs)
            )
        ):
            raise ValueError("inconsistent lineage layout")
        self.primary, self.secondary = first, second
        self.prefix, self.pairs = prefix, pairs
        self.groups, self.width, self.step = width // step, width, step
        self.capacity = cap
        self.order = torch.arange(cap, device=first.device, dtype=torch.int32)

    def reference(self, ids, n1, n2):
        """Simple CPU reconstruction from the group-local concatenation."""
        device = ids.device
        primary, secondary = self.primary.cpu(), self.secondary.cpu()
        prefix, pairs = self.prefix.cpu(), self.pairs.cpu()
        out = torch.zeros(2, self.capacity, dtype=torch.int32)
        count, x, y = 0, 0, n1
        bad = False
        for i in ids.tolist():
            if not 0 <= i < self.n:
                bad = True
                break
            for j in range(self.groups * i, self.groups * (i + 1)):
                slot, stop = j * self.step, (j + 1) * self.step
                a = int(primary[stop] - primary[slot])
                b = int(secondary[stop] - secondary[slot])
                src = pairs[prefix[j] : prefix[j + 1]]
                dst = torch.stack([src & 65535, (src >> 16) & 65535])
                if count + len(src) > self.capacity or x + a > n1 or y + b > n1 + n2:
                    bad = True
                    break
                if (dst >= a + b).any():
                    raise ValueError("corrupted lineage code")
                out[:, count : count + len(src)] = dst + torch.where(dst < a, x, y - a)
                count += len(src)
                x, y = x + a, y + b
            if bad:
                break
        if bad:
            count = 0
            out.zero_()
        return Links(*out.to(device), self.order < count, torch.tensor(bad, device=device))

    def __call__(self, ids: Tensor, n1: int, n2: int) -> Links:
        if (
            ids.dtype != torch.int32
            or ids.device != self.primary.device
            or ids.ndim != 1
            or not ids.is_contiguous()
            or not len(ids)
            or n1 < 0
            or n2 < 0
            or n1 + n2 >= 2**31
        ):
            raise ValueError("invalid lineage query or assignment capacity")
        if not ids.is_cuda:
            return self.reference(ids, n1, n2)
        with torch.cuda.device(ids.device):
            q = len(ids)
            shift = ids.new_empty(3 * q)
            count = ids.new_empty(())
            bad = ids.new_empty((), dtype=torch.bool)
            output = ids.new_zeros(2, self.capacity)
            _prefix[(1,)](
                ids,
                self.primary,
                self.secondary,
                self.prefix,
                shift,
                count,
                bad,
                q,
                self.n,
                self.width,
                self.groups,
                n1,
                n2,
                self.capacity,
                triton.next_power_of_2(q),
            )
            lanes = max(1, triton.cdiv(4096, self.groups * q))
            _expand[(q * self.groups * lanes,)](
                ids,
                self.primary,
                self.secondary,
                self.prefix,
                self.pairs,
                shift,
                count,
                output,
                q,
                self.groups,
                self.step,
                self.capacity,
                lanes,
                256,
                num_warps=2,
            )
            return Links(output[0], output[1], self.order < count, bad)
