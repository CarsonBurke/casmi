"""Physical inputs to a directed cleavage reader.

Sides use only the endpoint chemistry and inventory. Marks describe an
observation and its mass agreement with a hypothesis. The caller binds
direction and fragment identity. Neither decoder reads search position or
scan ordinal as a feature. All intermediate arithmetic uses FP32 or int32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from casmi.inverse.cleavage_pack import Batch

SIDE_FIELDS = (
    "root_C",
    "root_N",
    "root_O",
    "root_P",
    "root_S",
    "root_halogen",
    "root_other",
    "root_H",
    "root_charge",
    "degree",
    "root_aromatic",
    "rings",
    "min_ring",
    "hybridization",
    "merged_or_truncated",
    "order_minus_one",
    "charge",
    "odd_electrons",
    "unsaturation_proxy",
    "atoms",
    "atom_fraction",
    "aromatic_atoms",
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "heavy_halogen",
    "alkali",
    "other_atoms",
)
MARK_FIELDS = (
    "h",
    "abs_h",
    "no_transfer",
    "retains_adduct",
    "mz",
    "loss",
    "pmz",
    "fractional_mz",
    "mz_defect",
    "loss_defect",
    "sqrt_fraction",
    "log_fraction",
    "log_intensity",
    "polarity",
    "nce",
    "mean_ce",
    "ce_range",
    "log_nscan",
    "proton",
    "sodium",
    "potassium",
    "ammonium",
    "carboxylate",
    "water_loss",
    "direct_error",
    "direct_reliability",
    "loss_error",
    "loss_reliability",
    "parent_error",
    "parent_reliability",
    "calibrated_error",
    "calibrated_reliability",
)


@torch.no_grad()
def sides_reference(b: Batch) -> Tensor:
    """FP32 torch oracle. Recover complement and signed charge before taking parity."""
    parent, part = b.whole[:, 5:].int(), b.cut[:, 5:].int()
    parent[:, 1] -= 128
    part[:, 1] -= 128
    side = torch.stack((part, parent - part), 1)
    n, q, aromatic, c, h, nitrogen, o, p, s, f, cl, br, i, si, boron, se, na, k, arsenic = side.unbind(-1)
    het = nitrogen + p + boron + arsenic
    mono = h + f + cl + br + i + na + k
    # Formal valence budget, a proxy when uncommon or multivalent atoms occur.
    delta = 2 + 2 * (c + si) + het - mono + q
    elem, hc, shape, ring = b.roots.int().unbind(-1)
    halogen = (elem >= 7) & (elem <= 10)
    other = (elem == 2) | (elem > 10)
    order = b.cut[:, 4:5].int().expand(-1, 2)
    columns = (
        elem == 1,
        elem == 3,
        elem == 4,
        elem == 5,
        elem == 6,
        halogen,
        other,
        (hc & 7) / 3,
        (hc >> 3) - 8,
        (shape & 7) / 4,
        (shape >> 3) & 1,
        ((shape >> 4) & 3) / 2,
        (ring & 15) / 6,
        (ring >> 4) / 4,
        shape >= 64,
        order - 1,
        q,
        (mono + het - q) & 1,
        delta / 24,
        n / 24,
        n / parent[:, :1].clamp_min(1),
        aromatic / 12,
        c / 16,
        h / 32,
        nitrogen / 4,
        o / 8,
        p,
        s,
        f,
        cl + 2 * br + 3 * i,
        na + 2 * k,
        si + boron + se + arsenic,
    )
    return torch.stack(columns, -1).masked_fill(~b.cut_live[:, None, None], 0)


def _marks_check(peaks: Tensor, width: int, b: Batch) -> None:
    if width <= 0 or peaks.ndim != 3 or peaks.shape[1:] != (96, 16) or peaks.dtype != torch.float32:
        raise ValueError("expected FP32 [B,96,16] peak tuples and positive candidate width")
    if peaks.device != b.hit.device or not peaks.is_contiguous():
        raise ValueError("expected contiguous peaks on the batch device")


@torch.no_grad()
def marks_reference(b: Batch, peaks: Tensor, width: int) -> Tensor:
    """FP32 torch oracle. Residual scale is in the signed release's 1e−5 Da ticks."""
    _marks_check(peaks, width, b)
    if not len(b.cut):
        return peaks.new_zeros((len(b.hit), 32))
    row = b.candidate[b.edge] // width
    point = peaks[row, b.hit[:, 0].long()]
    mz, loss, pmz, fraction, power, _, adduct, polarity, nce, nscan = point[:, :10].unbind(1)
    ratio = mz / pmz.clamp_min(1)
    energies = point[:, 10:16]
    avail = torch.arange(6, device=point.device) < nce[:, None]
    mean = energies.masked_fill(~avail, 0).sum(1) / nce.clamp_min(1)
    low = energies.masked_fill(~avail, torch.inf).amin(1)
    high = energies.masked_fill(~avail, -torch.inf).amax(1)
    spread = torch.where(nce > 0, high - low, 0.0)
    code = b.hit[:, 3].int()
    h = (code & 7) - 4
    # Adduct ordinals refer to the authenticated rel_ions vocab.
    values = [
        h / 2,
        h.abs() / 2,
        h == 0,
        code >> 3,
        mz / 500,
        loss / 500,
        pmz / 500,
        ratio,
        mz - (mz + 0.5).floor(),
        loss - (loss + 0.5).floor(),
        fraction.sqrt(),
        (10000 * fraction).log1p() / 8,
        power.log1p() / 12,
        polarity,
        nce / 3,
        mean / 50,
        spread / 50,
        nscan.log1p() / 2,
        (adduct == 6) | (adduct == 19),
        (adduct == 9) | (adduct == 0),
        adduct == 7,
        adduct == 8,
        (adduct == 2) | (adduct == 3),
        (adduct == 10) | ((adduct >= 15) & (adduct <= 18)),
    ]
    direct, complement = b.hit[:, 4:].contiguous().view(torch.int16).float().unbind(1)
    parent = direct + complement
    product_var = 10000 + 0.25 * mz.square()
    parent_var = 10000 + 0.25 * pmz.square()
    # If precursor and product have a common fractional drift, subtract its
    # estimate before evaluating the remaining deviation of the product.
    for error, var in (
        (direct, product_var),
        (complement, product_var + parent_var),
        (parent, parent_var),
        (direct - ratio * parent, product_var + ratio.square() * parent_var),
    ):
        denom = var + error.square()
        values.extend((error * denom.rsqrt(), var / denom))
    return torch.stack(values, -1).masked_fill(~b.hit_live[:, None], 0)


@triton.jit
def _four(a, b, c, d):
    return tl.join(
        tl.join(a.to(tl.bfloat16), c.to(tl.bfloat16)), tl.join(b.to(tl.bfloat16), d.to(tl.bfloat16))
    )


@triton.jit
def _write(OUT, row, n, live, x, BLOCK: tl.constexpr):
    # Interleave the fixed channel axis in registers before writing whole rows.
    a = _four(x[0], x[8], x[16], x[24])
    b = _four(x[1], x[9], x[17], x[25])
    c = _four(x[2], x[10], x[18], x[26])
    d = _four(x[3], x[11], x[19], x[27])
    e = _four(x[4], x[12], x[20], x[28])
    f = _four(x[5], x[13], x[21], x[29])
    g = _four(x[6], x[14], x[22], x[30])
    h = _four(x[7], x[15], x[23], x[31])
    values = tl.reshape(tl.join(_four(a, c, e, g), _four(b, d, f, h)), (BLOCK, 32))
    target = OUT + row[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(target, tl.where(live[:, None], values, 0.0), row[:, None] < n)


@triton.jit
def _sides(CUT, MOL, ROOTS, MASK, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = row // 2
    live = tl.load(MASK + idx, row < N, 0).to(tl.int1)
    order = tl.load(CUT + idx * 24 + 4, live, 0).to(tl.int32)
    atom = tl.load(ROOTS + row, live, 0)
    elem = atom & 255
    hc, shape, ring = (atom >> 8) & 255, (atom >> 16) & 255, (atom >> 24) & 255
    side = ()
    for j in tl.static_range(5, 24):
        full = tl.load(MOL + idx * 24 + j, live, 0).to(tl.int32)
        inside = tl.load(CUT + idx * 24 + j, live, 0).to(tl.int32)
        if j == 5:
            total = tl.maximum(1, full)
        if j == 6:
            full -= 128
            inside -= 128
        side += (tl.where((row & 1) == 0, inside, full - inside),)
    n, q, aromatic, c, h, nitrogen, o, p, s, f, cl, br, i, si, boron, se, na, k, arsenic = side
    het = nitrogen + p + boron + arsenic
    mono = h + f + cl + br + i + na + k
    delta = 2 + 2 * (c + si) + het - mono + q
    x = (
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
        q,
        (mono + het - q) & 1,
        delta / 24.0,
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
    _write(OUT, row, N, live, x, BLOCK)


@triton.jit
def _error(error, variance):
    denominator = variance + error * error
    return error * tl.rsqrt(denominator), variance / denominator


@triton.jit
def _marks(HIT, MASK, EDGE, CAND, PEAKS, OUT, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(MASK + row, row < N, 0).to(tl.int1)
    edge = tl.load(EDGE + row, live, 0)
    query = tl.load(CAND + edge, live, 0) // WIDTH
    data = tl.load(HIT + row, live, 0)
    peak = (data & 255).to(tl.int32)
    code = ((data >> 24) & 255).to(tl.int32)
    h = (code & 7) - 4
    direct = (data >> 32).to(tl.int16).to(tl.float32)
    comp = (data >> 48).to(tl.int16).to(tl.float32)
    ptr = PEAKS + (query * 96 + peak) * 16
    mz = tl.load(ptr, live, 0.0)
    loss = tl.load(ptr + 1, live, 0.0)
    pmz = tl.load(ptr + 2, live, 0.0)
    frac = tl.load(ptr + 3, live, 0.0)
    intensity = tl.load(ptr + 4, live, 0.0)
    adduct = tl.load(ptr + 6, live, 0.0)
    polarity = tl.load(ptr + 7, live, 0.0)
    nce = tl.load(ptr + 8, live, 0.0)
    nscan = tl.load(ptr + 9, live, 0.0)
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
    vp, va = 10000.0 + 0.25 * mz * mz, 10000.0 + 0.25 * pmz * pmz
    d, dr = _error(direct, vp)
    loss_value, lr = _error(comp, vp + va)
    a, ar = _error(parent, va)
    z, zr = _error(direct - ratio * parent, vp + ratio * ratio * va)
    x = (
        h / 2.0,
        tl.abs(h) / 2.0,
        h == 0,
        code >> 3,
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
        loss_value,
        lr,
        a,
        ar,
        z,
        zr,
    )
    _write(OUT, row, N, live, x, BLOCK)


@torch.no_grad()
def sides(b: Batch) -> Tensor:
    """Return [C,2,32], side zero at u and side one at v."""
    if b.cut.device.type == "cpu":
        return sides_reference(b)
    out = b.cut.new_empty((len(b.cut), 2, 32), dtype=torch.bfloat16)
    if len(b.cut):
        with torch.cuda.device(b.cut.device):
            _sides[(triton.cdiv(2 * len(b.cut), 128),)](
                b.cut, b.whole, b.roots.view(torch.int32), b.cut_live, out, 2 * len(b.cut), 128
            )
    return out


@torch.no_grad()
def marks(b: Batch, peaks: Tensor, width: int) -> Tensor:
    """Return [E,32] observed marks without exposing root or direction."""
    if b.hit.device.type == "cpu":
        return marks_reference(b, peaks, width)
    _marks_check(peaks, width, b)
    out = peaks.new_empty((len(b.hit), 32), dtype=torch.bfloat16)
    if len(b.hit):
        with torch.cuda.device(b.hit.device):
            _marks[(triton.cdiv(len(b.hit), 128),)](
                b.hit.view(torch.int64), b.hit_live, b.edge, b.candidate, peaks, out, len(b.hit), width, 128
            )
    return out
