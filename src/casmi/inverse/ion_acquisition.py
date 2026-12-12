"""Visible acquisitions on the atom reader's exact cyclic quadrature.

Only equality of scan and peak identifiers has meaning. They are dense,
owner-local run numbers in this view, never source addresses. All quantities
are conditional on selected points, including the base peak and scan count.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from casmi.inverse import atom_quadrature as q

FEATURES = 16


class Peaks(NamedTuple):
    mz: torch.Tensor
    loss: torch.Tensor
    adduct: torch.Tensor
    context: torch.Tensor
    scan: torch.Tensor
    features: torch.Tensor
    peak: torch.Tensor


def _runs(address):
    # Strict cyclic selection traverses each included scan once. Identical
    # physical addresses form runs even when the interval wraps at the end.
    return torch.nn.functional.pad((address[:, 1:] != address[:, :-1]).long().cumsum(1), (1, 0))


def _addresses(sizes, start, span, view, strata):
    # Invert atom_quadrature's phase then clamp to the finite survey's
    # midpoint interval before wrapping. Matches atom_strict.addresses.
    size = q.VIEWS * q.POINTS
    r = strata * q.VIEWS + (view[:, None] - 3 * strata) % q.VIEWS
    first = 2 * size * start
    source = ((2 * r + 1) * span[:, None] + first[:, None]) // (2 * sizes[:, None])
    lo = (first + sizes - 1) // (2 * sizes)
    hi = (first + 2 * size * span + sizes - 1) // (2 * sizes) - 1
    source = source.clamp(lo[:, None], hi[:, None]) % size
    point = source // q.VIEWS
    return (source + 3 * point) % q.VIEWS, point


class Crop:
    def __init__(self, original):
        self.original = original
        self.counts = original.x.owner_offsets.diff().long()
        if not bool((self.counts <= q.VIEWS * q.POINTS).all()):
            raise ValueError("unrepresented scan")
        self.grid = torch.arange(q.POINTS, device=self.counts.device)

    def get(self, ids, view):
        if isinstance(view, int):
            positions = self.original.table[ids, view]
        else:
            sizes = self.counts[ids]
            choose, begin, hide = torch.rand(3, len(ids), device=ids.device)
            span = torch.where(choose < 0.5, sizes, torch.minimum(sizes, 1 + (choose >= 0.75).long()))
            start = torch.where(span == sizes, 0, (begin * sizes).long())
            a, b = _addresses(sizes, start, span, view, self.grid)
            positions = self.original.table[ids[:, None], a, b]
        base = q.select(self.original.x, positions)
        if not isinstance(view, int):
            hidden = hide < 0.35
            base.context[..., 7:9].masked_fill_(hidden[:, None, None], 0)
            base.context[..., 9].masked_fill_(hidden[:, None], 1)
            base.context[..., 15].masked_fill_(hidden[:, None], 0)
        peak, scan = _runs(positions[..., 0]), _runs(positions[..., 1])
        features = _features(base, scan, peak, None)
        return Peaks(*base, scan, features, peak)


def features_for(p, keep):
    """Recompute on active points only. The returned inactive features are zero.

    Fields 0:8 are inverse draw multiplicity, distinct scan-local ion count,
    scan count, sqrt relative-to-base intensity, below 1% of base, sqrt
    fraction of selected current, CE relative to midpoint and CE span / 50.
    Fields 8:12 (product, like sign) and 12:16 (loss > .55, either sign)
    are other-scan matching ion count, maximum sqrt intensity, and occurrence
    at lower and higher known energy. Counts use log1p / log(129).
    """
    if keep.shape != p.mz.shape or keep.dtype != torch.bool or keep.device != p.mz.device:
        raise ValueError("expected a Boolean mask aligned with measured points")
    return _features(p, p.scan, p.peak, keep.contiguous())


def _features(p, scan, peak, keep):
    if p.mz.is_cuda:
        return _launch(p, scan, peak, keep)
    return _reference(p, scan, peak, keep)


def _reference(p, scan, peak, keep):
    if keep is None:
        keep = torch.ones_like(scan, dtype=torch.bool)
    # Independent oracle: select first active occurrence per physical address.
    n = scan.size(1)
    index = torch.arange(n, device=scan.device).expand_as(scan)

    def first(ids):
        active = index.masked_fill(~keep, n)
        earliest = torch.full_like(ids, n).scatter_reduce_(1, ids, active, "amin")
        return index == earliest.gather(1, ids)

    unique = first(peak)
    same = scan[:, :, None] == scan[:, None, :]
    own = same & unique[:, None, :]
    other = (~same) & unique[:, None, :]
    mult = ((peak[:, :, None] == peak[:, None, :]) & keep[:, None, :]).sum(-1)
    strength = p.context[..., 0].float()
    ce = p.context[..., 7].float()
    sign = p.context[..., 5] > 0
    known = keep & (ce > 0)
    hi = ce.masked_fill(~known, 0).amax(1, keepdim=True)
    lo = torch.where(known, ce, hi).amin(1, keepdim=True)
    base = torch.where(own, strength[:, None, :], 0).amax(-1)
    current = torch.where(own, strength[:, None, :].square(), 0).sum(-1)

    def count(mask):
        return mask.sum(-1).float().log1p() / math.log1p(n)

    def match(mass, tol, valid):
        hit = other & valid & ((mass[:, :, None] - mass[:, None, :]).abs() <= tol[:, :, None])
        energy = hit & known[:, :, None] & known[:, None, :]
        return (
            count(hit),
            torch.where(hit, strength[:, None, :], 0).amax(-1),
            (energy & (ce[:, None, :] < ce[:, :, None])).any(-1).float(),
            (energy & (ce[:, None, :] > ce[:, :, None])).any(-1).float(),
        )

    mz = p.mz.float()
    loss = p.loss.float()
    prod = match(mz, (mz * 1e-5).clamp_min(0.002), sign[:, :, None] == sign[:, None, :])
    neutral = match(
        loss, (loss * 1.5e-5).clamp_min(0.004), (loss[:, :, None] > 0.55) & (loss[:, None, :] > 0.55)
    )
    out = torch.stack(
        (
            mult.clamp_min(1).float().reciprocal(),
            count(own),
            count(first(scan))[:, None].expand_as(scan),
            strength / base.clamp_min(1e-20),
            (strength < 0.1 * base).float(),
            strength / current.clamp_min(1e-30).sqrt(),
            torch.where(known, ce - (lo + hi) * 0.5, 0),
            (hi - lo).expand_as(scan),
            *prod,
            *neutral,
        ),
        -1,
    )
    return out.masked_fill(~keep[..., None], 0)


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _count(active, NORM: tl.constexpr):
    return tl.log(1.0 + tl.sum(active.to(tl.int32), 1).to(tl.float32)) * NORM


@triton.jit
def _match(out, hit, energy, ce, abundance, live, NORM: tl.constexpr):
    valid = hit & (energy[:, None] > 0) & (ce[None, :] > 0)
    low = tl.max((valid & (energy[:, None] > ce[None, :])).to(tl.int32), 1)
    high = tl.max((valid & (energy[:, None] < ce[None, :])).to(tl.int32), 1)
    strongest = tl.max(tl.where(hit, abundance[None, :], 0.0), 1)
    tl.store(out, tl.where(live, _count(hit, NORM), 0.0))
    tl.store(out + 1, tl.where(live, strongest, 0.0))
    tl.store(out + 2, tl.where(live, low, 0))
    tl.store(out + 3, tl.where(live, high, 0))


@triton.jit
def _kernel(
    MZ,
    LOSS,
    CONTEXT,
    SCAN,
    PEAK,
    KEEP,
    OUT,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
    NORM: tl.constexpr,
    MASK: tl.constexpr,
):
    # One program handles a small tile of focal ions against a full row.
    # Pairwise relations remain in registers, including in the masked arm.
    row = tl.program_id(0) * P
    i = row + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, P)
    r = row + j
    source = tl.load(SCAN + r).to(tl.int32)
    peak = tl.load(PEAK + r).to(tl.int32)
    anchor = tl.load(SCAN + i).to(tl.int32)
    address = tl.load(PEAK + i).to(tl.int32)
    prev = tl.maximum(r - 1, row)
    packed = (1 + tl.load(SCAN + prev).to(tl.int32)) * P + tl.load(PEAK + prev).to(tl.int32)
    if MASK:
        active = tl.load(KEEP + r).to(tl.int1)
        live = tl.load(KEEP + i).to(tl.int1)
        was = tl.load(KEEP + prev).to(tl.int1) & (j > 0)
        # Last active predecessor. Both identifiers increase monotonically.
        last = tl.associative_scan(tl.where(was, packed, 0), 0, _max)
    else:
        active = tl.full((P,), 1, tl.int1)
        live = tl.full((BLOCK,), 1, tl.int1)
        last = tl.where(j > 0, packed, 0)
    distinct = active & (last != ((source + 1) * P + peak))
    scans = tl.sum((active & (last // P != source + 1)).to(tl.int32), 0)
    same = anchor[:, None] == source[None, :]
    own = same & distinct[None, :]
    other = (~same) & distinct[None, :]
    mult = tl.sum(((address[:, None] == peak[None, :]) & active[None, :]).to(tl.int32), 1)
    a = tl.load(CONTEXT + 16 * i).to(tl.float32)
    abundance = tl.load(CONTEXT + 16 * r).to(tl.float32)
    energy = tl.load(CONTEXT + 16 * i + 7).to(tl.float32)
    ce = tl.load(CONTEXT + 16 * r + 7).to(tl.float32)
    known = active & (ce > 0.0)
    hi = tl.max(tl.where(known, ce, 0.0), 0)
    lo = tl.min(tl.where(known, ce, hi), 0)
    base = tl.max(tl.where(own, abundance[None, :], 0.0), 1)
    current = tl.sum(tl.where(own, abundance[None, :] * abundance[None, :], 0.0), 1)
    out = OUT + i * 16
    tl.store(out, tl.where(live, 1.0 / tl.maximum(mult, 1), 0.0))
    tl.store(out + 1, tl.where(live, _count(own, NORM), 0.0))
    tl.store(out + 2, tl.where(live, tl.log(scans.to(tl.float32) + 1.0) * NORM, 0.0))
    tl.store(out + 3, tl.where(live, a / tl.maximum(base, 1.0e-20), 0.0))
    tl.store(out + 4, tl.where(live & (a < 0.1 * base), 1.0, 0.0))
    tl.store(out + 5, tl.where(live, a / tl.sqrt(tl.maximum(current, 1.0e-30)), 0.0))
    tl.store(out + 6, tl.where(live & (energy > 0.0), energy - (lo + hi) * 0.5, 0.0))
    tl.store(out + 7, tl.where(live, hi - lo, 0.0))
    positive = tl.load(CONTEXT + 16 * i + 5) > 0
    polarity = tl.load(CONTEXT + 16 * r + 5) > 0
    m = tl.load(MZ + i).to(tl.float32)
    mass = tl.load(MZ + r).to(tl.float32)
    product = other & (positive[:, None] == polarity[None, :])
    product = product & (tl.abs(m[:, None] - mass[None, :]) <= tl.maximum(0.002, m * 1.0e-5)[:, None])
    _match(out + 8, product, energy, ce, abundance, live, NORM)
    loss = tl.load(LOSS + i).to(tl.float32)
    missing = tl.load(LOSS + r).to(tl.float32)
    neutral = other & (loss[:, None] > 0.55) & (missing[None, :] > 0.55)
    neutral = neutral & (
        tl.abs(loss[:, None] - missing[None, :]) <= tl.maximum(0.004, loss * 1.5e-5)[:, None]
    )
    _match(out + 12, neutral, energy, ce, abundance, live, NORM)


def _launch(p, scan, peak, keep):
    batch, n = scan.shape
    block = 8
    if n != q.POINTS or not all(t.is_contiguous() for t in (p.mz, p.loss, p.context, scan, peak)):
        raise ValueError("expected a contiguous physical quadrature")
    out = p.mz.new_empty((batch, n, FEATURES), dtype=torch.float32)
    if batch:
        _kernel[(batch, n // block)](
            p.mz,
            p.loss,
            p.context,
            scan,
            peak,
            keep if keep is not None else peak,
            out,
            n,
            block,
            1 / math.log1p(n),
            keep is not None,
            num_warps=4,
        )
    return out
