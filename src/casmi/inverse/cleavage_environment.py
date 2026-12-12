"""Directional one- and two-bond neighborhoods on the immutable 48-site graph.

Root coordinates are zero-based. Edge targets in the four packed adjacency
bytes are one-based. A traversal never crosses the severed bond and never
immediately backtracks. Opposite roots in a triangle can still be reached by
the other two edges. Counts refer to paths, preserving multiplicity in rings.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_SHARED = (
    "other_element",
    "hydrogens",
    "polar_H",
    "cation",
    "anion",
    "aromatic",
    "aliphatic_pi",
    "rings",
    "branch",
    "multiple",
    "aromatic_bond",
)
FIELDS = tuple(
    [f"near_{name}" for name in ("paths", "N", "O", "P", "S", *_SHARED)]
    + [f"next_{name}" for name in ("paths", "N", "O", "P_or_S", "polar_via_pi", *_SHARED)]
)


def _check(sites, index, cut, candidate, live):
    n = len(cut)
    for array, shape, dtype in (
        (sites, (len(sites), 48, 8), torch.uint8),
        (index, (len(index), index.size(-1)), torch.int32),
        (cut, (n, 24), torch.uint8),
        (candidate, (n,), torch.int32),
        (live, (n,), torch.bool),
    ):
        if (
            array.shape != shape
            or array.dtype != dtype
            or array.device != sites.device
            or not array.is_contiguous()
        ):
            raise ValueError(f"expected contiguous {dtype} {shape} on {sites.device}")
    if n and (not index.numel() or not len(sites)):
        raise ValueError("nonempty cuts require candidate and drawing axes")


def _counts(atom, order, valid, via=None):
    element, hc, shape, state = atom[..., :4].int().unbind(-1)
    h = hc & 7
    q = (hc >> 3) - 8
    aromatic = (shape & 8) != 0
    hybrid = state >> 4
    polar = (element >= 3) & (element <= 6)
    p, s = element == 5, element == 6
    if via is not None:
        # A second-shell heteroatom off a planar/aromatic center is distinct
        # from a heteroatom reached through a saturated carbon.
        pi_center = ((via[..., 2] & 8) != 0) | ((via[..., 3] >> 4) == 2) | ((via[..., 3] >> 4) == 1)
        p, s = p | s, polar & pi_center.repeat_interleave(4, dim=-1)
    vals = (
        valid,
        element == 3,
        element == 4,
        p,
        s,
        (element == 2) | (element > 6),
        h,
        ((element == 3) | (element == 4) | (element == 6)) & (h > 0),
        q > 0,
        q < 0,
        aromatic,
        (~aromatic) * ((hybrid == 2).int() + 2 * (hybrid == 1)),
        (shape >> 4) & 3,
        ((shape & 7) - 2).clamp_min(0),
        (order == 2).int() + 2 * (order == 3),
        order == 4,
    )
    return torch.stack([(x * valid).sum(-1) for x in vals], -1)


@torch.no_grad()
def reference(sites: Tensor, index: Tensor, cut: Tensor, candidate: Tensor, live: Tensor) -> Tensor:
    """FP32 tensor oracle for fixtures and comparison against the fused CUDA path."""
    _check(sites, index, cut, candidate, live)
    if not len(cut):
        return sites.new_empty((0, 2, 32), dtype=torch.float32)
    draw = index.flatten()[torch.where(live, candidate, 0)].long()
    root = torch.where(live[:, None], cut[:, :2].long(), 0)
    active = live[:, None] & (root != root.flip(1))
    adjacent = sites[draw[:, None], root, 4:].long()
    first = (adjacent & 63) - 1
    one = active[..., None] & (first >= 0) & (first != root.flip(1)[..., None])
    near = sites[draw[:, None, None], first.clamp_min(0)]
    continuation = near[..., 4:].flatten(-2).long()
    second = (continuation & 63) - 1
    two = one.repeat_interleave(4, dim=-1) & (second >= 0) & (second != root[..., None])
    far = sites[draw[:, None, None], second.clamp_min(0)]
    r1 = _counts(near, 1 + (adjacent >> 6), one)
    r2 = _counts(far, 1 + (continuation >> 6), two, near)
    counts = torch.cat((r1, r2), -1).float()
    return counts / (1 + counts)


@triton.jit
def _pi(word):
    state = (word >> 28) & 15
    return ((word & (8 << 16)) != 0) | (state == 1) | (state == 2)


@triton.jit
def _pack(a, b, c, d):
    # At most 16 paths contribute to any sum. H <= 7, rings <= 3,
    # branch <= 5 and all other counts <= 2 per path. No byte can carry.
    return a.to(tl.int32) | (b.to(tl.int32) << 8) | (c.to(tl.int32) << 16) | (d.to(tl.int32) << 24)


@triton.jit
def _shell(word, order, valid, via_pi, OUT, row, n, SECOND: tl.constexpr):
    elem = word & 255
    hc = (word >> 8) & 255
    shape = (word >> 16) & 255
    h = hc & 7
    charge = (hc >> 3) - 8
    aromatic = (shape & 8) != 0
    hyb = (word >> 28) & 15
    unsat = tl.where(aromatic, 0, (hyb == 2).to(tl.int32) + (hyb == 1).to(tl.int32) * 2)
    donor = ((elem == 3) | (elem == 4) | (elem == 6)) & (h > 0)
    if SECOND:
        p = (elem == 5) | (elem == 6)
        s = (elem >= 3) & (elem <= 6) & via_pi
    else:
        p = elem == 5
        s = elem == 6
    a = _pack(valid, elem == 3, elem == 4, p)
    b = _pack(s, (elem > 6) | (elem == 2), h, donor)
    c = _pack(charge > 0, charge < 0, aromatic, unsat)
    d = _pack((shape >> 4) & 3, tl.maximum((shape & 7) - 2, 0), tl.where(order == 3, 0, order), order == 3)
    aa = tl.sum(tl.where(valid, a, 0), 1)
    bb = tl.sum(tl.where(valid, b, 0), 1)
    cc = tl.sum(tl.where(valid, c, 0), 1)
    dd = tl.sum(tl.where(valid, d, 0), 1)
    j = tl.arange(0, 16)
    lane = tl.where(
        j[None, :] < 8,
        tl.where(j[None, :] < 4, aa[:, None], bb[:, None]),
        tl.where(j[None, :] < 12, cc[:, None], dd[:, None]),
    )
    count = ((lane >> (8 * (j[None, :] & 3))) & 255).to(tl.float32)
    tl.store(OUT + row[:, None] * 32 + j[None, :], count / (1 + count), row[:, None] < n)


@triton.jit
def _kernel(SITES, INDEX, CUT, CANDIDATE, LIVE, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bond = row >> 1
    ok = tl.load(LIVE + bond, row < N, 0).to(tl.int1)
    pos = tl.load(CANDIDATE + bond, ok, 0)
    base = tl.load(INDEX + pos, ok, 0) * 48
    uv = tl.load(CUT + bond * 3, ok, 0).to(tl.int32)
    root = (uv >> ((row & 1) * 8)) & 255
    other = (uv >> (((row & 1) ^ 1) * 8)) & 255
    addr = tl.load(SITES + base + root, ok & (root != other), 0)
    links = (addr >> 32).to(tl.int32)
    shift = 8 * tl.arange(0, 4)
    e1 = (links[:, None] >> shift[None, :]) & 255
    x = (e1 & 63) - 1
    first = (x >= 0) & (x != other[:, None])
    neighbor = tl.load(SITES + base[:, None] + x, first, 0)
    atom = neighbor.to(tl.int32)
    _shell(atom, e1 >> 6, first, first, OUT, row, N, False)
    links2 = (neighbor >> 32).to(tl.int32)
    e2 = tl.reshape((links2[:, :, None] >> shift[None, None, :]) & 255, (BLOCK, 16))
    y = (e2 & 63) - 1
    second = (y >= 0) & (y != root[:, None])
    target = tl.load(SITES + base[:, None] + y, second, 0).to(tl.int32)
    via = tl.reshape(tl.broadcast_to(_pi(atom)[:, :, None], (BLOCK, 4, 4)), (BLOCK, 16))
    _shell(target, e2 >> 6, second, via, OUT + 16, row, N, True)


@torch.no_grad()
def environment(sites: Tensor, index: Tensor, cut: Tensor, candidate: Tensor, live: Tensor) -> Tensor:
    """[C,2,32] per-side bounded features. CUDA BF16 or FP32 on CPU fixtures."""
    if sites.device.type == "cpu":
        return reference(sites, index, cut, candidate, live)
    _check(sites, index, cut, candidate, live)
    out = sites.new_empty((len(cut), 2, 32), dtype=torch.bfloat16)
    if len(cut):
        with torch.cuda.device(sites.device):
            _kernel[(triton.cdiv(2 * len(cut), 16),)](
                sites.view(torch.int64),
                index,
                cut.view(torch.int64),
                candidate,
                live,
                out,
                2 * len(cut),
                16,
                num_warps=2,
            )
    return out
