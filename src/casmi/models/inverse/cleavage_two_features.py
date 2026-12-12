"""Fused physical features on two-boundary measurements.

roots(b) gives local root fields for *every* ring bond. For an observed
event, b.link identifies the two retained endpoints. sides(k1,b) gives
actual retained inventory, then aggregate lost inventory. Two disconnected
losses are never proposed as a product. marks(b,peaks,width) preserves K1
units and uses the full two-boundary transfer range.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from casmi.inverse import cleavage_features as single
from casmi.inverse.cleavage_two_pack import Batch

ROOT_FIELDS = single.SIDE_FIELDS[:16]
SIDE_FIELDS = single.SIDE_FIELDS[16:]
MARK_FIELDS = single.MARK_FIELDS


@torch.no_grad()
def roots_reference(b):
    source = SimpleNamespace(
        whole=b.whole[b.ring_candidate.long()], cut=b.ring, roots=b.ring_roots, cut_live=b.ring_live
    )
    return single.sides_reference(source)[..., :16].contiguous()


@torch.no_grad()
def sides_reference(k1, b):
    n = len(b.hit)
    if not n or not b.hit_live.any():
        return b.hit.new_zeros((n, 2, 16), dtype=torch.float32)
    all_cuts = torch.cat((k1.cut, b.ring))
    indices = b.link.long() >> 1
    if ((indices[b.hit_live] < 0) | (indices[b.hit_live] >= len(all_cuts))).any():
        raise ValueError("invalid physical boundary link")
    parent = b.whole[b.candidate.long()]
    full = parent[:, 5:].int()
    first, last = all_cuts[indices, 5:].int().unbind(1)
    for x in (full, first, last):
        x[:, 1] -= 128
    mode = b.hit[:, 1:2] >> 5
    core = torch.where(
        mode == 1, full - first - last, torch.where(mode == 3, full - first + last, first - last)
    )
    # Check the reconstructed set before unsigned conversion.
    active = core[b.hit_live]
    loss = full[b.hit_live] - active
    for inv in (active, loss):
        if (inv[:, 0] <= 0).any() or (inv[:, 2:] < 0).any():
            raise ValueError("invalid retained or lost inventory")
    temp = torch.zeros_like(parent)
    core[:, 1] += 128
    temp[:, 5:] = core
    fake = SimpleNamespace(
        whole=parent, cut=temp, roots=b.hit.new_zeros((n, 2, 4), dtype=torch.uint8), cut_live=b.hit_live
    )
    return single.sides_reference(fake)[..., 16:].contiguous()


@torch.no_grad()
def marks_reference(b, peaks, width):
    # K1 oracle interprets byte three as its transfer field. Override only
    # those four features after recovering the full signed two-cut shift.
    if not len(b.hit):
        return peaks.new_zeros((0, 32))
    hit = b.hit.clone()
    hit[:, 3] = 4
    fake = SimpleNamespace(
        hit=hit,
        hit_live=b.hit_live,
        edge=torch.arange(len(hit), device=hit.device),
        candidate=b.candidate,
        cut=b.whole,
    )
    out = single.marks_reference(fake, peaks, width)
    code = b.hit[:, 1].int()
    h = (code & 15) - 6
    out[:, 0] = h / 2
    out[:, 1] = h.abs() / 2
    out[:, 2] = h == 0
    out[:, 3] = (code >> 4) & 1
    return out.masked_fill(~b.hit_live[:, None], 0)


@triton.jit
def _local(atom, order):
    elem = atom & 255
    hc = (atom >> 8) & 255
    shape = (atom >> 16) & 255
    ring = (atom >> 24) & 255
    return (
        elem == 1,
        elem == 3,
        elem == 4,
        elem == 5,
        elem == 6,
        (elem >= 7) & (elem <= 10),
        (elem == 2) | (elem > 10),
        (hc & 7) / 3.0,
        (hc >> 3) - 8,
        (shape & 7) / 4.0,
        (shape >> 3) & 1,
        ((shape >> 4) & 3) / 2.0,
        (ring & 15) / 6.0,
        (ring >> 4) / 4.0,
        shape >= 64,
        order - 1,
    )


@triton.jit
def _roots(CUT, ROOT, MASK, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(MASK + row, row < N, 0).to(tl.int1)
    data = tl.load(ROOT + row, live, 0)
    order = tl.load(CUT + row * 24 + 4, live, 0).to(tl.int32)
    a = _local(data.to(tl.int32), order)
    b = _local((data >> 32).to(tl.int32), order)
    single._write(OUT, row, N, live, a + b, BLOCK)


@triton.jit
def _composition(side, total):
    n, q, aromatic, c, h, nitrogen, o, p, s, f, cl, br, i, si, boron, se, na, k, arsenic = side
    mono = h + f + cl + br + i + na + k
    het = nitrogen + p + boron + arsenic
    return (
        q,
        (mono + het - q) & 1,
        (2 + 2 * (c + si) + het - mono + q) / 24.0,
        n / 24.0,
        n.to(tl.float32) / total,
        aromatic / 12.0,
        c / 16.0,
        h / 32.0,
        nitrogen / 4.0,
        o / 8.0,
        p,
        s,
        f,
        cl + 2 * br + 3 * i,
        na + 2 * k,
        si + boron + se + arsenic,
    )


@triton.jit
def _word(K1, RING, index, ring, live, C, d: tl.constexpr):
    a = tl.load(K1 + index * 3 + d, live & (~ring), 0)
    b = tl.load(RING + (index - C) * 3 + d, live & ring, 0)
    return tl.where(ring, b, a)


@triton.jit
def _sides(K1, RING, WHOLE, LINK, CAND, HIT, MASK, OUT, C, R, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(MASK + row, row < N, 0).to(tl.int1)
    a = tl.load(LINK + 2 * row, live, 0) // 2
    b = tl.load(LINK + 2 * row + 1, live, 0) // 2
    pos = tl.load(CAND + row, live, 0)
    mode = (tl.load(HIT + row, live, 0).to(tl.int32) >> 13) & 7
    ring = mode >= 2
    # A malformed pair sets batch.overflow. Don't let it index a tensor
    # even if a caller defers its guard until after a CUDA graph replay.
    lo = tl.where(ring, C, 0)
    hi = tl.where(ring, C + R, C)
    live = live & (a >= lo) & (b >= lo) & (a < hi) & (b < hi)
    core = ()
    lost = ()
    for w in tl.static_range(3):
        first = _word(K1, RING, a, ring, live, C, w)
        last = _word(K1, RING, b, ring, live, C, w)
        full = tl.load(WHOLE + pos * 3 + w, live, 0)
        for d in tl.static_range(8):
            if 8 * w + d >= 5:
                f = ((first >> (8 * d)) & 255).to(tl.int32)
                g = ((last >> (8 * d)) & 255).to(tl.int32)
                t = ((full >> (8 * d)) & 255).to(tl.int32)
                if 8 * w + d == 5:
                    total = tl.maximum(t, 1)
                if 8 * w + d == 6:
                    f -= 128
                    g -= 128
                    t -= 128
                inside = tl.where(mode == 1, t - f - g, tl.where(mode == 3, t - f + g, f - g))
                core += (inside,)
                lost += (t - inside,)
    x = _composition(core, total) + _composition(lost, total)
    single._write(OUT, row, N, live, x, BLOCK)


@triton.jit
def _marks(HIT, MASK, CAND, PEAKS, OUT, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(MASK + row, row < N, 0).to(tl.int1)
    query = tl.load(CAND + row, live, 0) // WIDTH
    data = tl.load(HIT + row, live, 0)
    peak = (data & 255).to(tl.int32)
    live = live & (peak < 96)
    code = ((data >> 8) & 255).to(tl.int32)
    h = (code & 15) - 6
    direct = (data >> 32).to(tl.int16).to(tl.float32)
    comp = (data >> 48).to(tl.int16).to(tl.float32)
    ptr = PEAKS + (query * 96 + peak) * 16
    mz = tl.load(ptr, live, 0.0)
    loss = tl.load(ptr + 1, live, 0.0)
    pmz = tl.load(ptr + 2, live, 0.0)
    frac = tl.load(ptr + 3, live, 0.0)
    intensity = tl.load(ptr + 4, live, 0.0)
    adduct = tl.load(ptr + 6, live, 0.0)
    nce = tl.load(ptr + 8, live, 0.0)
    nscan = tl.load(ptr + 9, live, 0.0)
    polarity = tl.load(ptr + 7, live, 0.0)
    ratio = mz / tl.maximum(1.0, pmz)
    lo = tl.full((BLOCK,), float("inf"), tl.float32)
    hi = -lo
    energy = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(6):
        value = tl.load(ptr + 10 + j, live, 0.0)
        energy += tl.where(j < nce, value, 0.0)
        lo = tl.where(j < nce, tl.minimum(lo, value), lo)
        hi = tl.where(j < nce, tl.maximum(hi, value), hi)
    mean = energy / tl.maximum(nce, 1.0)
    spread = tl.where(nce > 0, hi - lo, 0.0)
    parent = direct + comp
    vp = 10000.0 + 0.25 * mz * mz
    va = 10000.0 + 0.25 * pmz * pmz
    d, dr = single._error(direct, vp)
    lerr, lr = single._error(comp, vp + va)
    a, ar = single._error(parent, va)
    z, zr = single._error(direct - ratio * parent, vp + ratio * ratio * va)
    features = (
        h / 2.0,
        tl.abs(h) / 2.0,
        h == 0,
        (code >> 4) & 1,
        mz / 500.0,
        loss / 500.0,
        pmz / 500.0,
        ratio,
        mz - tl.floor(mz + 0.5),
        loss - tl.floor(loss + 0.5),
        tl.sqrt(frac),
        libdevice.log1p(10000.0 * frac) / 8.0,
        libdevice.log1p(intensity) / 12.0,
        polarity,
        nce / 3.0,
        mean / 50.0,
        spread / 50.0,
        libdevice.log1p(nscan) / 2.0,
        (adduct == 6) | (adduct == 19),
        (adduct == 9) | (adduct == 0),
        adduct == 7,
        adduct == 8,
        (adduct == 2) | (adduct == 3),
        (adduct == 10) | ((adduct >= 15) & (adduct <= 18)),
        d,
        dr,
        lerr,
        lr,
        a,
        ar,
        z,
        zr,
    )
    single._write(OUT, row, N, live, features, BLOCK)


@torch.no_grad()
def roots(b: Batch) -> Tensor:
    """Local ring endpoint descriptors in the first sixteen K1 side units."""
    if b.ring.device.type == "cpu":
        return roots_reference(b)
    n = len(b.ring)
    out = b.ring.new_empty((n, 2, 16), dtype=torch.bfloat16)
    if n:
        with torch.cuda.device(b.ring.device):
            _roots[(triton.cdiv(n, 128),)](
                b.ring, b.ring_roots.view(n, 8).view(torch.int64), b.ring_live, out, n, 128
            )
    return out


@torch.no_grad()
def sides(k1, b: Batch) -> Tensor:
    """[E,2,16] retained product and aggregate neutral loss in K1 inventory units."""
    if b.hit.device.type == "cpu":
        return sides_reference(k1, b)
    n = len(b.hit)
    out = b.hit.new_empty((n, 2, 16), dtype=torch.bfloat16)
    if n:
        with torch.cuda.device(b.hit.device):
            _sides[(triton.cdiv(n, 128),)](
                k1.cut.view(torch.int64),
                b.ring.view(torch.int64),
                b.whole.view(torch.int64),
                b.link,
                b.candidate,
                b.hit.view(torch.int64),
                b.hit_live,
                out,
                len(k1.cut),
                len(b.ring),
                n,
                128,
            )
    return out


@torch.no_grad()
def marks(b: Batch, peaks: Tensor, width: int) -> Tensor:
    """[E,32] signed event units from the K2 carrier and H-transfer code."""
    single._marks_check(peaks, width, b)
    if len(peaks) * width != len(b.whole):
        raise ValueError("different K2 observation order")
    if b.hit.device.type == "cpu":
        return marks_reference(b, peaks, width)
    n = len(b.hit)
    out = b.hit.new_empty((n, 32), dtype=torch.bfloat16)
    if n:
        with torch.cuda.device(b.hit.device):
            _marks[(triton.cdiv(n, 128),)](
                b.hit.view(torch.int64), b.hit_live, b.candidate, peaks, out, n, width, 128
            )
    return out
