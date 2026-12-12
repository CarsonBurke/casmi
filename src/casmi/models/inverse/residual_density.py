from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class Support(NamedTuple):
    site: Tensor
    signature: Tensor
    features: Tensor
    rows: int
    width: int


def _component(d: Tensor, e: Tensor, r: Tensor, center: Tensor, variance: Tensor):
    low, high = e.clamp_max(0), e.clamp_min(0)
    a = low - r - center
    b = high + r - center
    c = low + r - center
    f = high - r - center

    scale2 = 2.0 * variance

    def primitive(x):
        return x * (x.square() + scale2).rsqrt()

    z = primitive(b) - primitive(a) - (primitive(f) - primitive(c)).clamp_min(0)
    length = 2 * r + torch.minimum(e.abs(), 2 * r)
    density = scale2 * ((d - center).square() + scale2).rsqrt().pow(3)
    return density * length / z


def basis(direct: Tensor, loss: Tensor, mz: Tensor, parent: Tensor):
    d, e = direct.double(), direct.double() + loss.double()
    mz, parent = mz.double(), parent.double()
    r = (5 * parent).clamp_min(2000.0)
    broad = 10000 + 0.25 * mz.square()
    narrow = 400 + 0.04 * mz.square()
    drift = e * (mz / parent.clamp_min(1))
    components = (
        _component(d, e, r, 0, broad),
        _component(d, e, r, 0, narrow),
        _component(d, e, r, drift, narrow + 825),
        _component(d, e, r, e, broad),
    )
    return torch.stack(components, -1) - 1


def _dimensions(one, two, peaks, width):
    if (
        peaks.ndim != 3
        or peaks.shape[1:] != (96, 16)
        or peaks.dtype != torch.float32
        or not peaks.is_contiguous()
        or width <= 0
        or len(peaks) * width * 96 >= 2**31
        or one.hit.device != peaks.device
        or two.hit.device != peaks.device
    ):
        raise ValueError("expected valid packed candidate and peak axes")
    return len(peaks) * width * 96


@torch.no_grad()
def reference(one, two, peaks, width):
    rows = _dimensions(one, two, peaks, width)
    candidate = torch.cat((one.candidate.index_select(0, one.edge), two.candidate))
    hits = torch.cat((one.hit, two.hit))
    active = torch.cat((one.hit_live, two.hit_live))
    peak = hits[:, 0].int()
    point = peaks[candidate // width, peak]
    ticks = hits[:, 4:].contiguous().view(torch.int16).int()
    direct, loss = ticks.unbind(1)
    rail = ((ticks == -32768) | (ticks == 32767)).any(1)
    use = active & ~rail
    x = basis(direct, loss, point[:, 0], point[:, 2]).float()
    location = candidate * 96 + peak
    code = (location.long() << 32) | ((loss.long() & 65535) << 16) | (direct.long() & 65535)
    return Support(
        location.masked_fill(~use, -1),
        code.masked_fill(~use, -1),
        x.masked_fill(~use[:, None], 0),
        rows,
        width,
    )


@torch.no_grad()
def leaders(signature: Tensor):
    keys, order = signature.sort()
    head = keys >= 0
    head[1:] &= keys[1:] != keys[:-1]
    return torch.empty_like(head).scatter_(0, order, head)


@torch.no_grad()
def null_reference(s: Support):
    lead = leaders(s.signature)
    key = s.site.clamp_min(0)
    count = s.features.new_zeros(s.rows).index_add_(0, key, lead.float())
    values = s.features.new_zeros((s.rows, 4))
    values.index_add_(0, key, s.features * lead[:, None])
    return values / count.clamp_min(1)[:, None]


def relative_reference(s: Support, coefficients: Tensor, chemistry: bool):
    key = s.site.clamp_min(0)
    query = key // (s.width * 96) * 96 + key % 96
    p, q = coefficients.index_select(0, query).chunk(2, 1)
    likelihood = 1 + (s.features * p).sum(1)
    if chemistry:
        null = null_reference(s).index_select(0, key)
        likelihood = likelihood / (1 + (null * q).sum(1))
    return torch.where(s.site >= 0, likelihood, 1.0)
