"""Recover signed measurement deviations and heavy-isotope allocations.

Mass deviations are measured minus calculated, in Da. Direct and loss
values use the two int16 ticks of the signed K1/K2 evidence after
distributing the parent isotope shift. A one-sided clipped residual is
flagged. Precursor error is derived independently from the original
measured m/z and complete parent inventory, with the chosen carrier,
electron and isotope mass. It is never clipped.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from casmi import chem
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery.observed_sites import require


class Marks(NamedTuple):
    candidate: Tensor
    peak: Tensor
    retained: Tensor
    parent: Tensor
    element: Tensor
    shift: Tensor
    direct: Tensor
    loss: Tensor
    precursor: Tensor
    clipped: Tensor
    valid: Tensor


class Calibration(NamedTuple):
    one: Marks
    two: Marks


def profiles(virtual):
    """One bounded channel lookup per measured virtual tuple, plus an empty pad."""
    offsets, table, ids = channel.channels()
    require(len(table) <= 256, "channel code exceeds uint8")
    code = np.zeros((len(virtual.owner) + 1, 96), np.uint8)
    for i in range(0, len(virtual.owner), 2048):
        sel = slice(i, i + 2048)
        declared = virtual.source.values[virtual.owner[sel], :, 6].astype(np.int32)
        selected = np.maximum((virtual.channel[sel].astype(np.int32) & 15) - 1, 0)
        require((declared >= 0).all() and (declared < len(offsets) - 1).all(), "bad declared adduct")
        pos = offsets[declared] + selected
        require(
            np.all(pos < offsets[declared + 1])
            and np.array_equal(ids[pos], virtual.values[sel, :, 6])
            and np.array_equal(table[pos, 5], virtual.heavy[sel]),
            "wrong assigned carrier or isotope",
        )
        code[i : i + len(pos)] = pos
    params = np.column_stack(
        (
            table[:, 2],
            table[:, 3] - table[:, 1] * chem.ELECTRON,
            np.where(table[:, 5] > 0, table[:, 4], -1),
            table[:, 5],
        )
    )
    return code, params


def _base(off, ids, width):
    """Global label row = this offset for the virtual query + packed event ordinal."""
    first = off.index_select(0, ids * width)
    end = off.index_select(0, (ids + 1) * width)
    return end - (end - first).cumsum(0, dtype=torch.int32)


def _reference(b, isotope, base, ids, code, params, peaks, mass, width, first):
    cand = b.candidate.index_select(0, b.edge) if first else b.candidate
    valid = b.hit_live
    owner = cand // width
    peak = b.hit[:, 0].int()
    target = base[owner] + torch.arange(len(owner), dtype=torch.int32, device=owner.device)
    label = (
        isotope[torch.where(valid, target, 0)] if len(isotope) else torch.zeros_like(peak, dtype=torch.uint8)
    )
    idx = code[ids[owner], peak].long()
    shift, carrier, element, parent = params[idx].unbind(1)
    precursor = peaks[owner, peak, 2].double() - mass[cand] - carrier - shift
    a, z = b.hit[:, 4:].contiguous().view(torch.int16).int().unbind(1)
    clipped = (a == 32767) | (a == -32768) | (z == 32767) | (z == -32768)
    ordinary = (
        cand,
        peak,
        label,
        parent.byte(),
        element.short(),
        shift,
        a.float() * 1.0e-5,
        z.float() * 1.0e-5,
        precursor,
        clipped,
    )
    return Marks(*(x.masked_fill(~valid, 0) for x in ordinary), valid)


@triton.jit
def _decode(
    HIT,
    LIVE,
    CAND,
    EDGE,
    ISO,
    BASE,
    IDS,
    CODE,
    PARAM,
    PEAKS,
    MASS,
    COUT,
    POUT,
    RETAINED,
    PARENT,
    ELEMENT,
    SHIFT,
    DIRECT,
    LOSS,
    PRECURSOR,
    CLIPPED,
    N,
    FIRST: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = x < N
    live = tl.load(LIVE + x, active, 0).to(tl.int1)
    row = tl.load(EDGE + x, live, 0) if FIRST else x
    candidate = tl.load(CAND + row, live, 0)
    event = tl.load(HIT + x, live, 0)
    peak = (event & 255).to(tl.int32)
    owner = candidate // WIDTH
    position = tl.load(BASE + owner, live, 0) + x
    label = tl.load(ISO + position, live, 0)
    idx = tl.load(IDS + owner, live, 0)
    code = tl.load(CODE + idx * 96 + peak, live, 0).to(tl.int32)
    delta = tl.load(PARAM + 4 * code, live, 0.0)
    carrier = tl.load(PARAM + 4 * code + 1, live, 0.0)
    element = tl.load(PARAM + 4 * code + 2, live, 0.0).to(tl.int16)
    parent = tl.load(PARAM + 4 * code + 3, live, 0.0).to(tl.uint8)
    measured = tl.load(PEAKS + (owner * 96 + peak) * 16 + 2, live, 0.0).to(tl.float64)
    neutral = tl.load(MASS + candidate, live, 0.0)
    pmz = measured - neutral - carrier - delta
    a = (event >> 32).to(tl.int16).to(tl.int32)
    z = (event >> 48).to(tl.int16).to(tl.int32)
    tl.store(COUT + x, candidate, active)
    tl.store(POUT + x, peak, active)
    tl.store(RETAINED + x, label, active)
    tl.store(PARENT + x, parent, active)
    tl.store(ELEMENT + x, element, active)
    tl.store(SHIFT + x, delta, active)
    tl.store(DIRECT + x, a.to(tl.float32) * 1.0e-5, active)
    tl.store(LOSS + x, z.to(tl.float32) * 1.0e-5, active)
    tl.store(PRECURSOR + x, pmz, active)
    tl.store(CLIPPED + x, (a == 32767) | (a == -32768) | (z == 32767) | (z == -32768), active)


class Store:
    """Optional resident calibration data. The physical reader ABI stays unchanged."""

    def __init__(self, virtual, iso_one, iso_two, h_off, e_off):
        code, params = profiles(virtual)
        self.device = h_off.device
        self.iso = iso_one, iso_two
        self.off = h_off, e_off
        self.code = torch.as_tensor(code, device=self.device)
        self.params = torch.as_tensor(params, device=self.device)
        self.masses = torch.as_tensor(np.array(chem.ELEMENT_MASSES), dtype=torch.float64, device=self.device)

    @classmethod
    def staged(cls, data, one, two):
        from scripts.discovery import path_device

        a = path_device._opened(data, "bridge", "isotope")
        b = path_device._opened(data, "paths", "isotope")
        return cls(data.bridge, a, b, one.h_off, two.h_off)

    @classmethod
    def from_inputs(cls, virtual, paths, one, two):
        """Direct serving or fixture path, without an archive dependency."""
        require(
            len(virtual.isotope) == len(virtual.hits) and len(paths.isotope) == len(paths.hits),
            "unaligned assignment labels",
        )
        if one.device.type == "cpu":
            return cls(
                virtual,
                torch.tensor(virtual.isotope),
                torch.tensor(paths.isotope),
                torch.tensor(virtual.hit_off),
                torch.tensor(paths.off),
            )
        return cls(
            virtual,
            torch.tensor(virtual.isotope, device=one.device),
            torch.tensor(paths.isotope, device=two.device),
            one.h_off,
            two.h_off,
        )

    @torch.no_grad()
    def __call__(self, args, rows, *, reference=False):
        primary, peaks, _, second = args
        width = primary[4]
        k1, k2 = primary[0], second.batch
        mass = (k2.whole[:, 8:].double() * self.masses).sum(1)

        def events(b, i):
            first = i == 0
            isotope = self.iso[i]
            base = _base(self.off[i], rows.ids, width)
            if self.device.type == "cpu" or reference:
                return _reference(
                    b, isotope, base, rows.ids, self.code, self.params, peaks, mass, width, first
                )
            n = len(b.hit)
            dtypes = (
                torch.int32,
                torch.int32,
                torch.uint8,
                torch.uint8,
                torch.int16,
                torch.float64,
                torch.float32,
                torch.float32,
                torch.float64,
                torch.bool,
            )
            fields = [torch.empty(n, dtype=t, device=self.device) for t in dtypes]
            if n:
                with torch.cuda.device(self.device):
                    _decode[(triton.cdiv(n, 256),)](
                        b.hit.view(torch.int64),
                        b.hit_live,
                        b.candidate,
                        b.edge if first else b.candidate,
                        isotope,
                        base,
                        rows.ids,
                        self.code,
                        self.params,
                        peaks,
                        mass,
                        *fields,
                        n,
                        first,
                        width,
                        256,
                    )
            return Marks(*fields, b.hit_live)

        return Calibration(events(k1, 0), events(k2, 1))
