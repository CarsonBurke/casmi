"""Physical support partitions for conditional chemical odds.

Class labels are local to one restored owner, even if its candidates route
through different virtual rows. The first matching slot is a canonical
representative. Only equality is used by the model.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

ARMS = ("exact", "direct")


@triton.jit
def _union(a, b):
    return a | b


@triton.jit
def _occupancy(START, BACK, OFF, HITS, WORDS, BAD, N, W: tl.constexpr):
    pos = tl.program_id(0)
    displacement = tl.load(BACK + pos)
    index = tl.load(START + pos // W) * W + displacement
    if displacement >= 0:
        start = tl.load(OFF + index)
        end = tl.load(OFF + index + 1)
        lane = tl.arange(0, 32)
        first = tl.full((32,), 0, tl.int32)
        middle = tl.full((32,), 0, tl.int32)
        last = tl.full((32,), 0, tl.int32)
        for base in tl.range(start, end, 32):
            row = base + lane
            ion = (tl.load(HITS + row, row < end, 0) & 255).to(tl.int32)
            bit = tl.where(row < end, 1 << (ion & 31), 0)
            first = first | tl.where(ion < 32, bit, 0)
            middle = middle | tl.where((ion >= 32) & (ion < 64), bit, 0)
            last = last | tl.where(ion >= 64, bit, 0)
            if tl.max(ion, 0) >= 96:
                tl.atomic_or(BAD, 1, sem="relaxed")
        tl.store(WORDS + pos, tl.reduce(first, 0, _union))
        tl.store(WORDS + pos + N, tl.reduce(middle, 0, _union))
        tl.store(WORDS + pos + 2 * N, tl.reduce(last, 0, _union))


@triton.jit
def _labels(X, GROUP, LABEL, N, W: tl.constexpr, B: tl.constexpr):
    start = tl.program_id(0) * W
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.arange(0, W)
    group = tl.load(GROUP + start + j)
    ref = tl.load(GROUP + start + i)
    same = ref[:, None] == group[None, :]
    for p in tl.static_range(2):
        for k in tl.static_range(3):
            offset = (3 * p + k) * N + start
            given = tl.load(X + offset + i)
            rival = tl.load(X + offset + j)
            same = same & (given[:, None] == rival[None, :])
        label = tl.min(tl.where(same, j[None, :], W), axis=1)
        tl.store(LABEL + (1 - p) * N + start + i, tl.where(ref >= 0, label, -1))


@torch.no_grad()
def label(table):
    groups = table.groups
    n, w = groups.shape
    router = table.router
    if not (
        w == 128
        and n > 0
        and 6 * groups.numel() < 2**31
        and groups.is_cuda
        and groups.dtype in (torch.int32, torch.int64)
        and groups.is_contiguous()
        and router.start.shape == (n,)
        and router.back.shape == groups.shape
        and all(
            t.device == groups.device and t.dtype == torch.int32 and t.is_contiguous()
            for t in (router.start, router.back)
        )
    ):
        raise ValueError("misaligned owner-class axis")
    size = groups.numel()
    words = torch.zeros((2, 3, size), dtype=torch.int32, device=groups.device)
    bad = words.new_zeros(())
    classes = words.new_empty((2, n, w), dtype=torch.int8)
    with torch.cuda.device(groups.device):
        for t, src in enumerate((table.store, table.extra)):
            hits = src.hits.view(torch.int64).flatten()
            off = src.h_off
            if not (
                hits.device == off.device == groups.device
                and hits.is_contiguous()
                and off.dtype == torch.int32
                and off.is_contiguous()
                and off.numel() >= router.pad * w + 1
            ):
                raise ValueError("invalid incidence payload")
            _occupancy[(size,)](router.start, router.back, off, hits, words[t], bad, size, w, num_warps=1)
        _labels[(n, w // 16)](words, groups, classes, size, w, 16, num_warps=4)
    if bad.item() or not torch.equal((classes >= 0).all(0), groups >= 0):
        raise ValueError("missing physical class")
    return classes


def classify(groups: np.ndarray, first: np.ndarray, second: np.ndarray):
    """Portable exact equivalence on two [3,owner,offer] occupancy words."""
    if not (
        groups.ndim == 2
        and 0 < groups.shape[1] <= 128
        and groups.dtype.kind == "i"
        and (groups >= -1).all()
        and first.shape == second.shape == (3, *groups.shape)
        and first.dtype == second.dtype == np.uint32
        and not first[:, groups < 0].any()
        and not second[:, groups < 0].any()
    ):
        raise ValueError("invalid physical occupancy")
    n, w = groups.shape
    known = groups >= 0
    classes = np.full((2, n, w), -1, dtype=np.int8)
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        same = groups[sl, :, None] == groups[sl, None, :]
        for dst, field in ((1, first), (0, second)):
            for word in field[:, sl]:
                same &= word[:, :, None] == word[:, None, :]
            classes[dst, sl] = np.where(known[sl], np.argmax(same, axis=2), -1)
    return dict(zip(ARMS, classes, strict=True))


def adjust(base, delta, labels):
    """Preserve every class mass and both values and gradients on singleton classes."""
    if (
        base.ndim != 2
        or labels.shape != base.shape
        or delta.shape != base.shape
        or labels.dtype not in (torch.int8, torch.int32, torch.int64)
    ):
        raise ValueError("invalid grouped mass")
    valid = labels >= 0
    same = labels[:, None, :] == labels[:, :, None]
    z = torch.where(valid, base, 0)
    u = z + torch.where(valid, delta, 0)

    def normalize(x):
        return x[:, None, :].masked_fill(~same, -torch.inf).logsumexp(2)

    shift = normalize(z) - normalize(u)
    return torch.where(valid & (same.sum(2) > 1), u + shift, base)


def restore(base, delta, labels):
    """FP64 deployment. Background-zero padding and no dependence on class numbering."""
    if not (
        base.shape == delta.shape == labels.shape
        and base.ndim == 2
        and labels.dtype.kind == "i"
        and np.all(labels >= -1)
        and base.dtype == np.float64
        and delta.dtype.kind == "f"
        and np.isfinite(base).all()
        and np.isfinite(delta).all()
        and not base[labels < 0].any()
        and not delta[labels < 0].any()
    ):
        raise ValueError("misaligned local correction")
    out = base.copy()
    i, j = np.nonzero(labels >= 0)
    if not len(i):
        return out
    order = np.lexsort((labels[i, j], i))
    i, j = i[order], j[order]
    split = np.r_[0, np.flatnonzero((i[1:] != i[:-1]) | (np.diff(labels[i, j]) != 0)) + 1]
    width = np.diff(np.r_[split, len(i)])
    x = base[i, j]
    y = x + delta[i, j]
    change = np.logaddexp.reduceat(x, split) - np.logaddexp.reduceat(y, split)
    shared = np.repeat(width > 1, width)
    out[i, j] = np.where(shared, y + np.repeat(change, width), x)
    return out
