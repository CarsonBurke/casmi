"""TRAIN-only robust targets for the detached acquisition location head.

One observation per peak if every admissible true-placement route yields
the same uncensored signed tick pair. Dynamic reads touch only the chosen
slot of each reached owner, directly in the authenticated CSR arrays.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(SLOT, OFF, HITS, OUT, B: tl.constexpr):
    owner = tl.program_id(0)
    slot = tl.load(SLOT + owner)
    start = tl.load(OFF + slot, slot >= 0, 0)
    limit = tl.load(OFF + slot + 1, slot >= 0, 0)
    while start < limit:
        h = start + tl.arange(0, B)
        live = h < limit
        hit = tl.load(HITS + h, live, 0)
        peak = (hit & 255).to(tl.int32)
        direct = (hit >> 32).to(tl.int16).to(tl.int32)
        loss = (hit >> 48).to(tl.int16).to(tl.int32)
        base = (owner * 96 + peak) * 4
        tl.atomic_min(OUT + base, direct, mask=live, sem="relaxed")
        tl.atomic_min(OUT + base + 1, -direct, mask=live, sem="relaxed")
        tl.atomic_min(OUT + base + 2, loss, mask=live, sem="relaxed")
        tl.atomic_min(OUT + base + 3, -loss, mask=live, sem="relaxed")
        start += B


def _arrays(table):
    if hasattr(table.store, "h_off"):
        return tuple((x.h_off, x.hits.view(torch.int64).reshape(-1)) for x in (table.store, table.extra))
    # The small CPU packer deliberately exposes only the original arrays.
    one, two = table.store._fixture[0], table.extra._fixture[1]
    return tuple(
        (torch.tensor(a), torch.tensor(x).view(torch.int64).reshape(-1))
        for a, x in ((one.hit_off, one.hits), (two.off, two.hits))
    )


@torch.no_grad()
def select(rows, target, active):
    """Map physical answer to this batch's virtual row and the store slot."""
    width = rows.valid.shape[1]
    reached = active & (target >= 0) & (target < width)
    chosen = torch.where(reached, target, 0)[:, None]
    valid = rows.valid.gather(1, chosen).flatten()
    packed = rows.address.gather(1, chosen).flatten()
    row = packed // width
    slot = rows.ids.index_select(0, row) * width + packed % width
    return row, torch.where(valid & reached, slot, -1), (reached & ~valid).any()


@torch.no_grad()
def bounds(table, slot, *, reference=False):
    """Columns are min(d), -max(d), min(loss), -max(loss)."""
    if slot.dtype != torch.int32 or slot.ndim != 1 or not slot.is_contiguous():
        raise ValueError("expected one signed int32 position per owner")
    result = torch.full((len(slot), 96, 4), 65536, dtype=torch.int32, device=slot.device)
    for off, hits in _arrays(table):
        if slot.is_cuda and not reference:
            with torch.cuda.device(slot.device):
                _reduce[(len(slot),)](slot, off, hits, result, 128)
            continue
        ids = slot.clamp_min(0)
        first = off[ids]
        sizes = torch.where(slot >= 0, off[ids + 1] - first, 0)
        owner = torch.repeat_interleave(sizes.long())
        origin = torch.cumsum(sizes, 0) - sizes
        address = first[owner] + torch.arange(len(owner), device=owner.device) - origin[owner]
        event = hits[address]
        d, z = (event >> 32).short().int(), (event >> 48).short().int()
        values = torch.stack((d, -d, z, -z), 1)
        key = owner * 96 + (event & 255)
        result.view(-1, 4).scatter_reduce_(0, key[:, None].expand_as(values), values, reduce="amin")
    return result


def robust(peaks, intervals, product, metadata):
    """Owner-balanced Cauchy location loss, bounded influence for contaminants."""
    direct, minus_d, loss, minus_l = intervals.unbind(-1)
    unique = (direct == -minus_d) & (loss == -minus_l)
    valid = (direct > -32768) & (direct < 32767) & (loss > -32768) & (loss < 32767)
    mz, pmz, power = peaks[..., 0], peaks[..., 2], peaks[..., 3]
    parent = direct + loss
    core = (pmz > 0) & (mz >= 0.10 * pmz) & (mz <= 0.80 * pmz)
    # Declared channel convention: 20 ppm or 4 mDa plus two tick rounding.
    carrier = parent.abs() <= (pmz * 2).clamp_min(400) + 2
    use = unique & valid & core & carrier
    weight = (100 * power).clamp(0, 1).sqrt() * use

    def cauchy(error, m):
        return torch.log1p(error.square() / (2500 + 0.04 * m.square()))

    penalty = cauchy(direct - product, mz) + cauchy(parent - metadata, pmz)
    mass = weight.sum(1)
    owner = (penalty * weight).sum(1) / mass.clamp_min(1e-8)
    return owner.sum(), (mass > 0).sum(), (weight > 0).sum()


def objective(table, rows, target, active, peaks, observation):
    row, slot, bad = select(rows, target, active)
    interval = bounds(table, slot)
    loss = robust(
        peaks.index_select(0, row),
        interval,
        observation.product.index_select(0, row),
        observation.metadata.index_select(0, row),
    )
    return loss, bad
