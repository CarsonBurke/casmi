"""Interpret the *new* loss between two measured assignments.

For a given path the charged carrier cancels. Inventory of the released
neutral equals the difference of retained inventories, corrected for both
H transfers. The signed error on that loss cancels common precursor error.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from casmi.inverse import cleavage_features
from casmi.inverse.fragment_lineage_pack import Links


class Transitions(NamedTuple):
    links: Links
    bond: Tensor
    marks: Tensor


FIELDS = cleavage_features.SIDE_FIELDS[16:] + (
    "first_parent",
    "first_child",
    "delta_h",
    "abs_delta_h",
    "no_transfer",
    "parent_fraction",
    "child_fraction",
    "log_ratio",
    "gap_error",
    "gap_reliability",
    "loss_mass",
    "loss_defect",
    "retains_adduct",
    "collision_energy",
    "polarity",
    "mass_ratio",
)


@torch.no_grad()
def reference(primary, peaks, second, links):
    """Torch oracle. Keep physical unaltered marks before graph propagation."""
    b, sides, marks, _, width, _ = primary
    k = second.batch
    n = len(b.hit)
    site = b.edge * 2 + b.hit[:, 2].int()
    arms = torch.cat((torch.stack((site, torch.full_like(site, -1)), 1), k.link))
    feature = torch.cat((marks, second.marks)).float()
    signs = torch.cat((b.hit, k.hit))[:, 4:6].contiguous().view(torch.int16).flatten().float()
    inventory = torch.cat((sides.flatten(0, 1)[site, 16:], second.inventory[:, 0])).float()
    rows = torch.cat((b.candidate[b.edge], k.candidate)) // width
    mz = peaks[rows, torch.cat((b.hit[:, 0], k.hit[:, 0])).long(), 0]
    a, d = links.parent, links.child
    u, v = arms[a].unbind(1)
    x, y = arms[d].unbind(1)
    bond = torch.where((d >= n) & ((x == u) | (x == v)), y, x)
    p, c = feature[a], feature[d]
    lost = inventory[a] - inventory[d]
    dh = 2 * (p[:, 0] - c[:, 0])
    lost[:, 1] = (lost[:, 1] + dh).int() & 1
    lost[:, 2] += (2 - dh) / 24
    lost[:, 7] += dh / 32
    error = signs[a] - signs[d]
    variance = 20000 + 0.25 * (mz[a].square() + mz[d].square())
    denom = variance + error.square()
    gap = mz[a] - mz[d]
    other = torch.stack(
        (
            a < n,
            d < n,
            dh / 2,
            dh.abs() / 2,
            dh == 0,
            p[:, 10],
            c[:, 10],
            2 * (p[:, 11] - c[:, 11]),
            error * denom.rsqrt(),
            variance / denom,
            gap / 128,
            gap - (gap + 0.5).floor(),
            p[:, 3],
            p[:, 15],
            p[:, 13],
            mz[d] / mz[a].clamp_min(1),
        ),
        dim=1,
    )
    features = torch.cat((lost, other), dim=1)
    return Transitions(
        links, bond.masked_fill(~links.active, 0), features.masked_fill(~links.active[:, None], 0)
    )


@triton.jit
def _unpack(
    X, HIT1, EDGE, PRIMARY, DIRECT, M1, HIT2, BOUNDARY, SECOND, INTERNAL, M2, PEAKS, LIVE, N1, W: tl.constexpr
):
    first = X < N1
    one = first & LIVE
    two = (~first) & LIVE
    i = X - N1
    e = tl.load(EDGE + X, one, 0)
    outer = tl.load(HIT1 + X, one, 0)
    inner = tl.load(HIT2 + i, two, 0)
    rec = tl.where(first, outer, inner)
    # Both hit formats use identical signed direct mass ticks.
    ticks = (rec >> 32).to(tl.int16).to(tl.float32)
    a = tl.where(first, 2 * e + ((outer >> 16).to(tl.int32) & 1), tl.load(BOUNDARY + 2 * i, two, 0))
    b = tl.load(BOUNDARY + 2 * i + 1, two, -1)
    candidate = tl.where(first, tl.load(PRIMARY + e, one, 0), tl.load(SECOND + i, two, 0))
    mz = tl.load(PEAKS + ((candidate // W) * 96 + (rec.to(tl.int32) & 255)) * 16, LIVE, 0.0)
    # Atom arrays have one row for each directed primary cut and a single
    # retained/lost pair for each secondary assignment.
    area = ()
    for j in tl.static_range(16):
        main = tl.load(DIRECT + a * 32 + 16 + j, one, 0.0)
        core = tl.load(INTERNAL + i * 32 + j, two, 0.0)
        area += (tl.where(first, main, core).to(tl.float32),)
    marks = ()
    channels: tl.constexpr = (0, 10, 11, 3, 15, 13)
    for j in tl.static_range(6):
        main = tl.load(M1 + X * 32 + channels[j], one, 0.0)
        core = tl.load(M2 + i * 32 + channels[j], two, 0.0)
        marks += (tl.where(first, main, core).to(tl.float32),)
    return a, b, ticks, mz, area, marks


@triton.jit
def _describe(
    PARENT,
    CHILD,
    LIVE,
    HIT1,
    EDGE,
    PRIMARY,
    DIRECT,
    M1,
    HIT2,
    BOUNDARY,
    SECOND,
    INTERNAL,
    M2,
    PEAKS,
    BOND,
    OUT,
    N1,
    N,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(LIVE + row, row < N, False)
    i = tl.load(PARENT + row, live, 0)
    j = tl.load(CHILD + row, live, 0)
    u, v, dp, mp, ap, p = _unpack(
        i,
        HIT1,
        EDGE,
        PRIMARY,
        DIRECT,
        M1,
        HIT2,
        BOUNDARY,
        SECOND,
        INTERNAL,
        M2,
        PEAKS,
        live,
        N1,
        W,
    )
    x, y, dc, mc, ac, c = _unpack(
        j,
        HIT1,
        EDGE,
        PRIMARY,
        DIRECT,
        M1,
        HIT2,
        BOUNDARY,
        SECOND,
        INTERNAL,
        M2,
        PEAKS,
        live,
        N1,
        W,
    )
    bond = tl.where((j >= N1) & ((x == u) | (x == v)), y, x)
    tl.store(BOND + row, tl.where(live, bond, 0), row < N)
    dh = (p[0] - c[0]) * 2.0
    lost = ()
    for h in tl.static_range(16):
        z = ap[h] - ac[h]
        if h == 1:
            z = (z + dh).to(tl.int32) & 1
        if h == 2:
            z += (2.0 - dh) / 24.0
        if h == 7:
            z += dh / 32.0
        lost += (z,)
    error = dp - dc
    variance = 20000.0 + 0.25 * (mp * mp + mc * mc)
    denom = variance + error * error
    gap = mp - mc
    other = (
        i < N1,
        j < N1,
        dh / 2.0,
        tl.abs(dh) / 2.0,
        dh == 0,
        p[1],
        c[1],
        2.0 * (p[2] - c[2]),
        error * libdevice.rsqrt(denom),
        variance / denom,
        gap / 128.0,
        gap - tl.floor(gap + 0.5),
        p[3],
        p[4],
        p[5],
        mc / tl.maximum(mp, 1.0),
    )
    cleavage_features._write(OUT, row, N, live, lost + other, BLOCK)


@torch.no_grad()
def describe(primary, peaks, second, links):
    if not peaks.is_cuda:
        return reference(primary, peaks, second, links)
    b, sides, marks, _, width, _ = primary
    k = second.batch
    if peaks.dtype != torch.float32 or peaks.shape[1:] != (96, 16):
        raise ValueError("expected canonical measured peak layout")
    n = len(links.parent)
    bond = torch.empty_like(links.parent)
    output = peaks.new_empty((n, 32), dtype=torch.bfloat16)
    if n:
        with torch.cuda.device(peaks.device):
            _describe[(triton.cdiv(n, 128),)](
                links.parent,
                links.child,
                links.active,
                b.hit.view(torch.int64),
                b.edge,
                b.candidate,
                sides,
                marks,
                k.hit.view(torch.int64),
                k.link,
                k.candidate,
                second.inventory,
                second.marks,
                peaks,
                bond,
                output,
                len(b.hit),
                n,
                width,
                128,
                num_warps=4,
            )
    return Transitions(links, bond, output)
