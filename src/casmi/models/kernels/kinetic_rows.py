"""The kinetics emission's item-row path fused (`casmi.forward.kinetics.Emission._row_logits` without normaliser rows):
per monoisotopic item row, its soft-capped Arrhenius logits per energy, the energy softmax's normaliser, the mixture's
item share, the isotope sub-items' shares and their detection, written straight into the sorted sub-row order the
matching reads. Nothing of size (rows, items, energies) or (rows, items, orders) is materialised, forward or
backward: each kernel recomputes a row's logits from its inputs (a table row, its spectrum's acquisition terms, its
geometry), so the path's memory is its output and per-row partials.

Forward: `_totals` (per row its valid items' log-sum-exp per energy) -> a max-shifted segment sum per instance, the
normaliser z -> `_logits`. Backward: `_grad_rows` (per row the upstream gradient through detection, isotopes and the mixture:
the item-share gradient g_p, and the row's partials of z, log pi, the floor, the detection scale and the
transmissions) -> segment sum of z's partials per instance -> `_grad_terms` (per row through the normaliser and
the soft cap into the logit's terms: the table row's alpha, kappa, E, eta, w and the acquisition terms' u1, u2, r,
the spline knots and the precursor bin) -> segment sums into the table and the distinct spectra. Price gradients
sum over whichever axes share the price, items, energies, or both. Every cross-row sum is a
`segment_sum` (sorted, deterministic, atomic-free) and every exp() is shifted by a maximum or by z; fp32 throughout,
as the reference runs under any autocast.

Layouts are the reference's: row terms `ROW_TERMS` per table row (per adduct class alpha (ITEMS), kappa (ITEMS), E;
then eta, w (R_DIM)), acquisition terms `INST_LAYOUT` per distinct spectrum."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from casmi.chem import ELECTRON
from casmi.forward.data import H_SHIFTS, ITEMS, M_H, M_H2O, N_CARRIER, N_LOSS
from casmi.kernels.gather import segment_amax, segment_sum

K_E = 4  # N_ENERGIES
R_DIM = 8
KNOTS = 8  # RHO_KNOTS
CLASSES = 5  # len(ADDUCT_CLASSES)
CLASS_OUT = 2 * ITEMS + 1
CLASS_GRAD = 2 * ITEMS  # `_grad_terms`' by-class columns: alpha, kappa (E's gradient is -sum kappa's, after the sums)
ROW_TERMS = CLASSES * CLASS_OUT + 1 + R_DIM
INST_W = 3 * K_E + R_DIM + 2 * KNOTS + 6  # INST_LAYOUT's width
O_U1, O_U2, O_LPI, O_R, O_TAU, O_TAUS = 0, K_E, 2 * K_E, 3 * K_E, 3 * K_E + R_DIM, 3 * K_E + R_DIM + KNOTS
O_PB = O_TAUS + KNOTS
O_PBS, O_LF, O_LD, O_LT1, O_LT2 = O_PB + 1, O_PB + 2, O_PB + 3, O_PB + 4, O_PB + 5
ISO_W = 9  # per instance: the precursor's three sums, the carrier's three, the charge sign, carrier H, has carrier
P1_W = 2 * K_E + 4  # `_grad_rows`' per-row partials: z (K), log pi (K), log floor, log detect, log t1, log t2
CAP = 30.0  # LOGIT_CAP
NEAR = 0.8  # CAP_NEAR
# Per program of `_totals_kernel`: its largest |logit|, then `cap_stats`' partials (n, near, over, near_abs,
# over_abs, max, min).
STATS_W = 8
INVALID = -1e4
FLOOR = 1e-30
BI = 64  # items padded to a power of two
# The kernels decode item column i as H shift i // 6 - 3, water losses i // 2 % 3, carrier i % 2 (`gpumatch.columns`)
# and hold a row's items in an int64 bit mask.
assert tuple(H_SHIFTS) == tuple(range(-3, 4)) and (N_LOSS, N_CARRIER) == (3, 2) and ITEMS <= 63
# Per kernel: rows per program, warps (tuned on an omni-full batch: `tests/benchmark_kinetics_rows.py tune`).
TILES = {"totals": (4, 1), "logits": (4, 1), "grad_rows": (4, 4), "grad_terms": (4, 2)}


@triton.jit
def _logsigmoid(x):
    return tl.minimum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _setup(TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, r, rm, i, im,
           PRICE_WIDTH: tl.constexpr, ROW_TERMS: tl.constexpr, CLASS_OUT: tl.constexpr, CLASSES: tl.constexpr,
           ITEMS: tl.constexpr,
           INST_W: tl.constexpr, O_R: tl.constexpr, O_TAU: tl.constexpr, O_TAUS: tl.constexpr,
           O_PB: tl.constexpr, O_PBS: tl.constexpr, R_DIM: tl.constexpr, M_H: tl.constexpr,
           M_H2O: tl.constexpr, ELECTRON: tl.constexpr):
    """A row tile's (BR, BI) logit terms: base and slope per item, eta per row, validity, the precursor bin, the
    spline's knot and tent weights, the item columns, each row's instance, distinct spectrum offset, table row and
    its shared terms' offset, and the prices added to the soft-capped logits. `PRICE_WIDTH` is 0 without prices,
    1 for a shared row price, ITEMS for individual item prices, or the size of the energy axis for node prices.
    Node prices are loaded separately at each energy."""
    s = tl.load(RS + r, mask=rm, other=0)
    ru = tl.load(INST + s, mask=rm, other=0).to(tl.int64)
    fidx = tl.load(FIDX + r, mask=rm, other=0).to(tl.int64)
    cls = tl.load(CLS + r, mask=rm, other=0).to(tl.int64)
    tb = fidx * ROW_TERMS + cls * CLASS_OUT
    sh = fidx * ROW_TERMS + CLASSES * CLASS_OUT
    m2 = rm[:, None] & im[None, :]
    alpha = tl.load(TERMS + tb[:, None] + i[None, :], mask=m2, other=0.0)
    kappa = tl.load(TERMS + tb[:, None] + ITEMS + i[None, :], mask=m2, other=0.0)
    barrier = tl.load(TERMS + tb + 2 * ITEMS, mask=rm, other=0.0)
    eta = tl.load(TERMS + sh, mask=rm, other=0.0)
    pu = ru * INST_W
    wr = tl.zeros_like(eta)
    for j in tl.static_range(R_DIM):
        wr += tl.load(TERMS + sh + 1 + j, mask=rm, other=0.0) * tl.load(PER_U + pu + O_R + j, mask=rm, other=0.0)
    pb = tl.load(PER_U + pu + O_PB, mask=rm, other=0.0)
    pbs = tl.load(PER_U + pu + O_PBS, mask=rm, other=0.0)
    vb = tl.load(VBITS + r, mask=rm, other=0)
    pbit = tl.load(PBITS + r, mask=rm, other=0)
    ii = i.to(tl.int64)
    valid = (((vb[:, None] >> ii[None, :]) & 1) == 1) & m2
    atp = ((((pbit[:, None] >> ii[None, :]) & 1) == 1) & m2).to(tl.float32)
    # The spline coordinate: the item's m/z over the precursor's, float32 (`item_mz` in the reference's order).
    shift = (i // 6 - 3).to(tl.float32)[None, :]
    loss = ((i // 2) % 3).to(tl.float32)[None, :]
    kk = (i % 2)[None, :]
    mass = tl.load(MASS + r, mask=rm, other=0.0)[:, None]
    chg = tl.load(CHG + s, mask=rm, other=0.0)[:, None]
    car = tl.load(CAR + s, mask=rm, other=0.0)[:, None]
    pmz = tl.load(PMZ + s, mask=rm, other=1.0)[:, None]
    sign = tl.where(chg > 0, 1.0, tl.where(chg < 0, -1.0, 0.0))
    delta = tl.where(kk == 0, sign * M_H, car)
    mz = mass + shift * M_H - loss * M_H2O + delta - chg * ELECTRON
    pos = tl.minimum(tl.maximum(mz / pmz, 0.0), 1.0) * 7.0
    lo = tl.floor(pos)
    lo = tl.minimum(tl.where(lo != lo, 0.0, lo), 6.0)
    w_lo = 1.0 - tl.abs(pos - lo)
    w_hi = 1.0 - tl.abs(pos - (lo + 1.0))
    lo_i = lo.to(tl.int64)
    t0 = tl.load(PER_U + pu[:, None] + O_TAU + lo_i, mask=m2, other=0.0)
    t1 = tl.load(PER_U + pu[:, None] + O_TAU + lo_i + 1, mask=m2, other=0.0)
    s0 = tl.load(PER_U + pu[:, None] + O_TAUS + lo_i, mask=m2, other=0.0)
    s1 = tl.load(PER_U + pu[:, None] + O_TAUS + lo_i + 1, mask=m2, other=0.0)
    base = alpha + (t0 * w_lo + t1 * w_hi) + wr[:, None] + pb[:, None] * atp
    slope = kappa - barrier[:, None] + (s0 * w_lo + s1 * w_hi) + pbs[:, None] * atp
    if PRICE_WIDTH == 1:
        pr = tl.load(PRICE + r, mask=rm, other=0.0)[:, None]
    elif PRICE_WIDTH == ITEMS:
        pr = tl.load(PRICE + r[:, None] * ITEMS + i[None, :], mask=m2, other=0.0)
    else:
        pr = 0.0
    return s, pu, fidx, sh, base, slope, eta, valid, atp, lo_i, w_lo, w_hi, shift, loss, kk, pr


@triton.jit
def _ion(SFORM, SH, SO, ISO, f, s, rm, n_h, loss, on, j: tl.constexpr, ISO_W: tl.constexpr):
    """The item ion's isotope sum j (`isotope_shares`' `ion`): its formula's, its H shift's, less its water losses',
    plus its carrier's."""
    form = tl.load(SFORM + f * 3 + j, mask=rm, other=0.0)[:, None]
    car = tl.load(ISO + s * ISO_W + 3 + j, mask=rm, other=0.0)[:, None]
    return form + libdevice.mul_rn(n_h, tl.load(SH + j)) - libdevice.mul_rn(loss, tl.load(SO + j)) \
        + libdevice.mul_rn(on, car)


@triton.jit
def _pairs(r1, r1sq):
    """`pair_weights`' pair term: 0 within rounding of its cancellation."""
    sq = libdevice.mul_rn(r1, r1)
    pairs = 0.5 * (sq - r1sq)
    return tl.where(tl.abs(pairs) <= 1e-12 * (sq + r1sq), 0.0, pairs)


@triton.jit
def _iso(ISO, SFORM, SH, SO, s, f, rm, shift, loss, kk, lt1, lt2, ISO_W: tl.constexpr):
    """Per item its isotope orders' log shares (`isotope_shares`; `f` each row's table row, whose isotope sums
    `SFORM` holds) and the factors their gradient in the transmissions reads: I0, I1, I2, their total, and f1, f2,
    l1, l2."""
    sgn = tl.load(ISO + s * ISO_W + 6, mask=rm, other=0.0)[:, None]
    ch = tl.load(ISO + s * ISO_W + 7, mask=rm, other=0.0)[:, None]
    has = tl.load(ISO + s * ISO_W + 8, mask=rm, other=0.0)[:, None]
    dh = tl.where(kk == 0, sgn, ch)
    n_h = shift + dh - 2.0 * loss
    on = kk.to(tl.float32) * has
    # Every product rounded on its own (`mul_rn`, never contracted into a fused multiply-add), as the dense path's
    # arithmetic: `pair_weights`' cancellation (r1^2 against the tabulated r1sq, exactly 0 where at most one atom can
    # go +1) holds only when r1 and its square are rounded alike; a contracted product leaves a residue near 1e-8 of
    # r1^2, far over its guard, and a +2 sub-item of share ~1e-12 where the dense path has none.
    ion0 = _ion(SFORM, SH, SO, ISO, f, s, rm, n_h, loss, on, 0, ISO_W)
    ion1 = _ion(SFORM, SH, SO, ISO, f, s, rm, n_h, loss, on, 1, ISO_W)
    ion2 = _ion(SFORM, SH, SO, ISO, f, s, rm, n_h, loss, on, 2, ISO_W)
    p0 = tl.load(ISO + s * ISO_W, mask=rm, other=0.0)[:, None] - ion0
    p1 = tl.load(ISO + s * ISO_W + 1, mask=rm, other=0.0)[:, None] - ion1
    p2 = tl.load(ISO + s * ISO_W + 2, mask=rm, other=0.0)[:, None] - ion2
    pi = _pairs(ion0, ion1)
    pl = _pairs(p0, p1)
    f1 = tl.maximum(ion0, 0.0)
    f2 = tl.maximum(ion2 + pi, 0.0)
    l1 = tl.maximum(p0, 0.0)
    l2 = tl.maximum(p2 + pl, 0.0)
    t1 = tl.exp(lt1)[:, None]
    t2 = tl.exp(lt2)[:, None]
    i0 = 1.0 + t1 * l1 + t2 * l2
    i1 = f1 * (t1 + t2 * l1)
    i2 = t2 * f2
    tot = i0 + i1 + i2
    ltot = tl.log(tot)
    q0 = tl.log(tl.maximum(i0, 1e-30)) - ltot
    q1 = tl.log(tl.maximum(i1, 1e-30)) - ltot
    q2 = tl.log(tl.maximum(i2, 1e-30)) - ltot
    return q0, q1, q2, i0, i1, i2, tot, f1, f2, l1, l2, t1, t2


@triton.jit
def _raw(PER_U, pu, rm, base, slope, eta, k: tl.constexpr, K_E: tl.constexpr):
    """Energy k's logit before the cap (BR, BI), and the row's u1, u2 at k (BR, 1)."""
    u1 = tl.load(PER_U + pu + k, mask=rm, other=0.0)[:, None]
    u2 = tl.load(PER_U + pu + K_E + k, mask=rm, other=0.0)[:, None]
    return base + slope * u1 - eta[:, None] * u2, u1, u2


@triton.jit
def _mixture_arg(cap, PER_U, Z, pu, s, rm, k: tl.constexpr, K_E: tl.constexpr, O_LPI: tl.constexpr,
                 PRICE_WIDTH: tl.constexpr):
    """An energy's normalized logit plus its log mixture weight."""
    lpi = tl.load(PER_U + pu + O_LPI + k, mask=rm, other=0.0)[:, None]
    z = tl.load(Z + s * K_E + k, mask=rm, other=0.0)[:, None]
    if PRICE_WIDTH == K_E:
        # Subtract the common log mass before adding the mixture weight, as the dense path does. This
        # preserves the small weight when cap and z are large and close.
        return cap - z + lpi
    return cap + (lpi - z)


@triton.jit
def _node_cap(cap, PRICE, r, rm, k: tl.constexpr, K_E: tl.constexpr, PRICE_WIDTH: tl.constexpr):
    """Add the row's node-specific price to each item at this energy."""
    if PRICE_WIDTH == K_E:
        cap += tl.load(PRICE + r * K_E + k, mask=rm, other=0.0)[:, None]
    return cap


@triton.jit
def _lse4(x0, x1, x2, x3):
    m = tl.maximum(tl.maximum(x0, x1), tl.maximum(x2, x3))
    return m + tl.log(tl.exp(x0 - m) + tl.exp(x1 - m) + tl.exp(x2 - m) + tl.exp(x3 - m))


@triton.jit
def _pick(k: tl.constexpr, a0, a1, a2, a3):
    return a0 if k == 0 else (a1 if k == 1 else (a2 if k == 2 else a3))


@triton.jit
def _totals_kernel(TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, TOT, STATS, R,
                   PRICE_WIDTH: tl.constexpr, BR: tl.constexpr, BI: tl.constexpr, K_E: tl.constexpr, CAP: tl.constexpr,
                   NEAR: tl.constexpr,
                   ROW_TERMS: tl.constexpr, CLASS_OUT: tl.constexpr, CLASSES: tl.constexpr, ITEMS: tl.constexpr,
                   INST_W: tl.constexpr, O_R: tl.constexpr, O_TAU: tl.constexpr, O_TAUS: tl.constexpr,
                   O_PB: tl.constexpr, O_PBS: tl.constexpr, R_DIM: tl.constexpr, M_H: tl.constexpr,
                   M_H2O: tl.constexpr, ELECTRON: tl.constexpr, STATS_W: tl.constexpr):
    pid = tl.program_id(0)
    r = pid.to(tl.int64) * BR + tl.arange(0, BR)
    rm = r < R
    i = tl.arange(0, BI)
    im = i < ITEMS
    s, pu, _, _, base, slope, eta, valid, _, _, _, _, _, _, _, pr = _setup(
        TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, r, rm, i, im, PRICE_WIDTH,
        ROW_TERMS, CLASS_OUT,
        CLASSES, ITEMS, INST_W, O_R, O_TAU, O_TAUS, O_PB, O_PBS, R_DIM, M_H, M_H2O, ELECTRON)
    m2 = rm[:, None] & im[None, :]
    amax = tl.zeros((BR,), tl.float32)
    nan = tl.zeros((BR,), tl.int32)
    # `cap_stats` over the valid logits: counts and |x| sums near (|x| > NEAR CAP) and over the cap, signed extremes.
    n = tl.zeros((BR,), tl.float32)
    near = tl.zeros((BR,), tl.float32)
    over = tl.zeros((BR,), tl.float32)
    near_abs = tl.zeros((BR,), tl.float32)
    over_abs = tl.zeros((BR,), tl.float32)
    hi = tl.full((BR,), float("-inf"), tl.float32)
    lo = tl.full((BR,), float("inf"), tl.float32)
    vnan = tl.zeros((BR,), tl.int32)
    for k in tl.static_range(K_E):
        raw, _, _ = _raw(PER_U, pu, rm, base, slope, eta, k, K_E)
        a = tl.abs(raw)
        amax = tl.maximum(amax, tl.max(tl.where(m2, a, 0.0), 1))
        nan += tl.sum((m2 & (raw != raw)).to(tl.int32), 1)
        vnan += tl.sum((valid & (raw != raw)).to(tl.int32), 1)
        is_near = valid & (a > NEAR * CAP)
        is_over = valid & (a > CAP)
        n += tl.sum(valid.to(tl.float32), 1)
        near += tl.sum(is_near.to(tl.float32), 1)
        over += tl.sum(is_over.to(tl.float32), 1)
        near_abs += tl.sum(tl.where(is_near, a, 0.0), 1)
        over_abs += tl.sum(tl.where(is_over, a, 0.0), 1)
        hi = tl.maximum(hi, tl.max(tl.where(valid, raw, float("-inf")), 1))
        lo = tl.minimum(lo, tl.min(tl.where(valid, raw, float("inf")), 1))
        cap = CAP * libdevice.tanh(raw / CAP)
        if PRICE_WIDTH == K_E:
            cap = _node_cap(cap, PRICE, r, rm, k, K_E, PRICE_WIDTH)
        elif PRICE_WIDTH:
            cap += pr
        # The row's log-sum-exp over its valid items, max-shifted (a price is not bounded by the cap); -inf for none.
        x = tl.where(valid, cap, float("-inf"))
        top = tl.max(x, 1)
        safe = tl.where(top > float("-inf"), top, 0.0)
        total = tl.sum(tl.exp(x - safe[:, None]), 1)
        if PRICE_WIDTH == K_E:
            # Carry the row's shifted mass into the instance reduction without an exp(log(total)) round trip.
            tl.store(TOT + r * (2 * K_E) + k, top, mask=rm)
            tl.store(TOT + r * (2 * K_E) + K_E + k, total, mask=rm)
        else:
            tl.store(TOT + r * K_E + k, safe + tl.log(total), mask=rm)
    # NaN where any logit is (Triton's max drops NaN; the dense path's amax, a training tripwire, keeps it), and the
    # extremes NaN where a valid one is (as `cap_stats`' amax and amin).
    out = STATS + pid * STATS_W
    tl.store(out, tl.where(tl.sum(nan, 0) > 0, float("nan"), tl.max(amax, 0)))
    tl.store(out + 1, tl.sum(n, 0))
    tl.store(out + 2, tl.sum(near, 0))
    tl.store(out + 3, tl.sum(over, 0))
    tl.store(out + 4, tl.sum(near_abs, 0))
    tl.store(out + 5, tl.sum(over_abs, 0))
    bad = tl.sum(vnan, 0) > 0
    tl.store(out + 6, tl.where(bad, float("nan"), tl.max(hi, 0)))
    tl.store(out + 7, tl.where(bad, float("nan"), tl.min(lo, 0)))


@triton.jit
def _caps(PER_U, pu, rm, base, slope, eta, K_E: tl.constexpr, CAP: tl.constexpr):
    """The four energies' tanh(logit / CAP) (each (BR, BI)): the soft-capped logit over CAP, each computed once."""
    tl.static_assert(K_E == 4)
    r0, _, _ = _raw(PER_U, pu, rm, base, slope, eta, 0, K_E)
    r1, _, _ = _raw(PER_U, pu, rm, base, slope, eta, 1, K_E)
    r2, _, _ = _raw(PER_U, pu, rm, base, slope, eta, 2, K_E)
    r3, _, _ = _raw(PER_U, pu, rm, base, slope, eta, 3, K_E)
    return (libdevice.tanh(r0 / CAP), libdevice.tanh(r1 / CAP), libdevice.tanh(r2 / CAP),
            libdevice.tanh(r3 / CAP))


@triton.jit
def _mixture_lse(PER_U, Z, PRICE, pu, s, r, rm, th0, th1, th2, th3, K_E: tl.constexpr, CAP: tl.constexpr,
                 O_LPI: tl.constexpr, PRICE_WIDTH: tl.constexpr):
    """Log share with node-specific prices inside the energy mixture. Shared and item prices factor out."""
    cap0 = _node_cap(CAP * th0, PRICE, r, rm, 0, K_E, PRICE_WIDTH)
    x0 = _mixture_arg(cap0, PER_U, Z, pu, s, rm, 0, K_E, O_LPI, PRICE_WIDTH)
    cap1 = _node_cap(CAP * th1, PRICE, r, rm, 1, K_E, PRICE_WIDTH)
    x1 = _mixture_arg(cap1, PER_U, Z, pu, s, rm, 1, K_E, O_LPI, PRICE_WIDTH)
    cap2 = _node_cap(CAP * th2, PRICE, r, rm, 2, K_E, PRICE_WIDTH)
    x2 = _mixture_arg(cap2, PER_U, Z, pu, s, rm, 2, K_E, O_LPI, PRICE_WIDTH)
    cap3 = _node_cap(CAP * th3, PRICE, r, rm, 3, K_E, PRICE_WIDTH)
    x3 = _mixture_arg(cap3, PER_U, Z, pu, s, rm, 3, K_E, O_LPI, PRICE_WIDTH)
    return _lse4(x0, x1, x2, x3)


@triton.jit
def _logits_kernel(TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, Z, ISO, SFORM,
                   SH, SO, INV, OUT, R, PRICE_WIDTH: tl.constexpr, BR: tl.constexpr, BI: tl.constexpr, K_E: tl.constexpr,
                   CAP: tl.constexpr,
                   ROW_TERMS: tl.constexpr, CLASS_OUT: tl.constexpr, CLASSES: tl.constexpr, ITEMS: tl.constexpr,
                   INST_W: tl.constexpr, O_R: tl.constexpr, O_TAU: tl.constexpr, O_TAUS: tl.constexpr,
                   O_PB: tl.constexpr, O_PBS: tl.constexpr, O_LPI: tl.constexpr, O_LF: tl.constexpr,
                   O_LD: tl.constexpr, O_LT1: tl.constexpr, R_DIM: tl.constexpr, ISO_W: tl.constexpr,
                   INVALID: tl.constexpr, M_H: tl.constexpr, M_H2O: tl.constexpr, ELECTRON: tl.constexpr):
    pid = tl.program_id(0)
    r = pid.to(tl.int64) * BR + tl.arange(0, BR)
    rm = r < R
    i = tl.arange(0, BI)
    im = i < ITEMS
    s, pu, f, _, base, slope, eta, valid, _, _, _, _, shift, loss, kk, pr = _setup(
        TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, r, rm, i, im, PRICE_WIDTH,
        ROW_TERMS, CLASS_OUT,
        CLASSES, ITEMS, INST_W, O_R, O_TAU, O_TAUS, O_PB, O_PBS, R_DIM, M_H, M_H2O, ELECTRON)
    th0, th1, th2, th3 = _caps(PER_U, pu, rm, base, slope, eta, K_E, CAP)
    lse = _mixture_lse(PER_U, Z, PRICE, pu, s, r, rm, th0, th1, th2, th3, K_E, CAP, O_LPI, PRICE_WIDTH)
    lp = tl.where(valid, lse + pr, INVALID)
    lf = tl.load(PER_U + pu + O_LF, mask=rm, other=0.0)[:, None]
    inv_s = tl.exp(-tl.load(PER_U + pu + O_LD, mask=rm, other=0.0))[:, None]
    lt1 = tl.load(PER_U + pu + O_LT1, mask=rm, other=0.0)
    lt2 = tl.load(PER_U + pu + O_LT1 + 1, mask=rm, other=0.0)
    q0, q1, q2, _, _, _, _, _, _, _, _, _, _ = _iso(
        ISO, SFORM, SH, SO, s, f, rm, shift, loss, kk, lt1, lt2, ISO_W)
    m2 = rm[:, None] & im[None, :]
    for o in tl.static_range(3):
        lq = lp + (q0 if o == 0 else (q1 if o == 1 else q2))
        det = lq + _logsigmoid((lq - lf) * inv_s)
        at = tl.load(INV + o * R + r, mask=rm, other=0)
        tl.store(OUT + at[:, None] * ITEMS + i[None, :], det, mask=m2)


@triton.jit
def _grad_rows_kernel(TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, Z, ISO, SFORM,
                      SH, SO, INV, DOUT, GP, P1, R, PRICE_WIDTH: tl.constexpr, BR: tl.constexpr, BI: tl.constexpr,
                      K_E: tl.constexpr,
                      CAP: tl.constexpr, ROW_TERMS: tl.constexpr, CLASS_OUT: tl.constexpr, CLASSES: tl.constexpr,
                      ITEMS: tl.constexpr, INST_W: tl.constexpr, O_R: tl.constexpr, O_TAU: tl.constexpr,
                      O_TAUS: tl.constexpr, O_PB: tl.constexpr, O_PBS: tl.constexpr, O_LPI: tl.constexpr,
                      O_LF: tl.constexpr, O_LD: tl.constexpr, O_LT1: tl.constexpr, R_DIM: tl.constexpr,
                      ISO_W: tl.constexpr, P1_W: tl.constexpr, INVALID: tl.constexpr, FLOOR: tl.constexpr,
                      M_H: tl.constexpr, M_H2O: tl.constexpr, ELECTRON: tl.constexpr):
    """Per row: g_p (the item-share gradient, 0 where invalid) and the partials of z, log pi, the floor, the
    detection scale and the transmissions."""
    pid = tl.program_id(0)
    r = pid.to(tl.int64) * BR + tl.arange(0, BR)
    rm = r < R
    i = tl.arange(0, BI)
    im = i < ITEMS
    m2 = rm[:, None] & im[None, :]
    s, pu, f, _, base, slope, eta, valid, _, _, _, _, shift, loss, kk, pr = _setup(
        TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, r, rm, i, im, PRICE_WIDTH,
        ROW_TERMS, CLASS_OUT,
        CLASSES, ITEMS, INST_W, O_R, O_TAU, O_TAUS, O_PB, O_PBS, R_DIM, M_H, M_H2O, ELECTRON)
    th0, th1, th2, th3 = _caps(PER_U, pu, rm, base, slope, eta, K_E, CAP)
    lse = _mixture_lse(PER_U, Z, PRICE, pu, s, r, rm, th0, th1, th2, th3, K_E, CAP, O_LPI, PRICE_WIDTH)
    lp = tl.where(valid, lse + pr, INVALID)
    lf = tl.load(PER_U + pu + O_LF, mask=rm, other=0.0)[:, None]
    inv_s = tl.exp(-tl.load(PER_U + pu + O_LD, mask=rm, other=0.0))[:, None]
    lt1 = tl.load(PER_U + pu + O_LT1, mask=rm, other=0.0)
    lt2 = tl.load(PER_U + pu + O_LT1 + 1, mask=rm, other=0.0)
    q0, q1, q2, i0, i1, i2, tot, f1, f2, l1, l2, t1, t2 = _iso(
        ISO, SFORM, SH, SO, s, f, rm, shift, loss, kk, lt1, lt2, ISO_W)
    g_p = tl.zeros_like(lp)
    d_lf = tl.zeros_like(lp)
    d_ld = tl.zeros_like(lp)
    d_i0 = tl.zeros_like(lp)
    d_i1 = tl.zeros_like(lp)
    d_i2 = tl.zeros_like(lp)
    d_tot = tl.zeros_like(lp)
    for o in tl.static_range(3):
        io = i0 if o == 0 else (i1 if o == 1 else i2)
        at = tl.load(INV + o * R + r, mask=rm, other=0)
        g = tl.load(DOUT + at[:, None] * ITEMS + i[None, :], mask=m2, other=0.0)
        a = (lp + (q0 if o == 0 else (q1 if o == 1 else q2)) - lf) * inv_s
        sg = tl.sigmoid(-a)
        d_lq = g * (1.0 + sg * inv_s)
        g_p += d_lq
        d_lf += -g * sg * inv_s
        d_ld += -g * sg * a
        # log(clamp(I_o, FLOOR)) - log(total): through I_o where the clamp passes it, through the total always.
        d_io = tl.where(io >= FLOOR, d_lq / io, 0.0)
        if o == 0:
            d_i0 += d_io
        elif o == 1:
            d_i1 += d_io
        else:
            d_i2 += d_io
        d_tot += d_lq
    d_tot = -d_tot / tot
    d_i0 += d_tot
    d_i1 += d_tot
    d_i2 += d_tot
    d_t1 = d_i0 * l1 + d_i1 * f1
    d_t2 = d_i0 * l2 + d_i1 * f1 * l1 + d_i2 * f2
    g_p = tl.where(valid, g_p, 0.0)
    tl.store(GP + r[:, None] * ITEMS + i[None, :], g_p, mask=m2)
    p1 = P1 + r * P1_W
    for k in tl.static_range(K_E):
        cap = _node_cap(CAP * _pick(k, th0, th1, th2, th3), PRICE, r, rm, k, K_E, PRICE_WIDTH)
        x = _mixture_arg(cap, PER_U, Z, pu, s, rm, k, K_E, O_LPI, PRICE_WIDTH)
        w = tl.sum(g_p * tl.exp(x - lse), 1)  # g_p is 0 where invalid (and on padding)
        tl.store(p1 + k, -w, mask=rm)
        tl.store(p1 + K_E + k, w, mask=rm)
    tl.store(p1 + 2 * K_E, tl.sum(tl.where(m2, d_lf, 0.0), 1), mask=rm)
    tl.store(p1 + 2 * K_E + 1, tl.sum(tl.where(m2, d_ld, 0.0), 1), mask=rm)
    tl.store(p1 + 2 * K_E + 2, tl.sum(tl.where(m2, d_t1 * t1, 0.0), 1), mask=rm)
    tl.store(p1 + 2 * K_E + 3, tl.sum(tl.where(m2, d_t2 * t2, 0.0), 1), mask=rm)


@triton.jit
def _grad_terms_kernel(TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, Z, ZG, TOP,
                       GP, P1, POS, DCLS, DSH, DROW, DPRICE, R, PRICE_WIDTH: tl.constexpr, BR: tl.constexpr,
                       BI: tl.constexpr, K_E: tl.constexpr,
                       CAP: tl.constexpr, ROW_TERMS: tl.constexpr, CLASS_OUT: tl.constexpr, CLASSES: tl.constexpr,
                       ITEMS: tl.constexpr, INST_W: tl.constexpr, O_R: tl.constexpr, O_TAU: tl.constexpr,
                       O_TAUS: tl.constexpr, O_PB: tl.constexpr, O_PBS: tl.constexpr, O_LPI: tl.constexpr,
                       O_LF: tl.constexpr, R_DIM: tl.constexpr, KNOTS: tl.constexpr, P1_W: tl.constexpr,
                       CLASS_GRAD: tl.constexpr, M_H: tl.constexpr, M_H2O: tl.constexpr, ELECTRON: tl.constexpr):
    """Per row through the normaliser (ZG: per instance and energy, z's gradient, 0 for an instance without valid
    items) and the soft cap into the logit's terms: the table row's by-class (alpha, kappa) and shared
    (eta, w) gradients, at the row's table-key position POS, its spectrum's acquisition terms' (`INST_LAYOUT`), at
    the row, and the price gradients (DPRICE). With node prices, TOP is the instance's maximum capped logit
    and ZG already divides by its total shifted mass. Multiply by exp(cap - TOP) as in the dense backward.
    Node prices sum over items, item prices over energies, and a common price over both axes."""
    pid = tl.program_id(0)
    r = pid.to(tl.int64) * BR + tl.arange(0, BR)
    rm = r < R
    i = tl.arange(0, BI)
    im = i < ITEMS
    m2 = rm[:, None] & im[None, :]
    s, pu, _, sh, base, slope, eta, valid, atp, lo, w_lo, w_hi, _, _, _, pr = _setup(
        TERMS, PER_U, RS, INST, FIDX, CLS, VBITS, PBITS, MASS, CHG, CAR, PMZ, PRICE, r, rm, i, im, PRICE_WIDTH,
        ROW_TERMS, CLASS_OUT,
        CLASSES, ITEMS, INST_W, O_R, O_TAU, O_TAUS, O_PB, O_PBS, R_DIM, M_H, M_H2O, ELECTRON)
    th0, th1, th2, th3 = _caps(PER_U, pu, rm, base, slope, eta, K_E, CAP)
    lse = _mixture_lse(PER_U, Z, PRICE, pu, s, r, rm, th0, th1, th2, th3, K_E, CAP, O_LPI, PRICE_WIDTH)
    g_p = tl.load(GP + r[:, None] * ITEMS + i[None, :], mask=m2, other=0.0)
    d_base = tl.zeros_like(base)
    d_slope = tl.zeros_like(base)
    d_eta = tl.zeros_like(eta)
    d_price = tl.zeros_like(base)
    drow = DROW + r * INST_W
    for k in tl.static_range(K_E):
        th = _pick(k, th0, th1, th2, th3)
        u1 = tl.load(PER_U + pu + k, mask=rm, other=0.0)[:, None]
        u2 = tl.load(PER_U + pu + K_E + k, mask=rm, other=0.0)[:, None]
        zk = tl.load(Z + s * K_E + k, mask=rm, other=0.0)[:, None]
        lpi = tl.load(PER_U + pu + O_LPI + k, mask=rm, other=0.0)[:, None]
        cap = CAP * th
        if PRICE_WIDTH == K_E:
            cap = _node_cap(cap, PRICE, r, rm, k, K_E, PRICE_WIDTH)
            x = cap - zk + lpi
            top = tl.load(TOP + s * K_E + k, mask=rm, other=0.0)[:, None]
            normal = tl.exp(tl.where(valid, cap - top, float("-inf")))
        else:
            x = cap - zk + lpi
            if PRICE_WIDTH:
                cap += pr
            normal = tl.exp(cap - zk)
        d_cap = g_p * tl.exp(x - lse) + normal * tl.load(ZG + s * K_E + k, mask=rm, other=0.0)[:, None]
        d_cap = tl.where(valid, d_cap, 0.0)
        if PRICE_WIDTH == K_E:
            tl.store(DPRICE + r * K_E + k, tl.sum(d_cap, 1), mask=rm)
        elif PRICE_WIDTH:
            d_price += d_cap
        d_raw = d_cap * (1.0 - th * th)
        d_base += d_raw
        d_slope += d_raw * u1
        tl.store(drow + k, tl.sum(d_raw * slope, 1), mask=rm)  # u1
        row_sum = tl.sum(d_raw, 1)
        # Round each per-item product as in the dense backward before summing a cancelling gradient.
        d_u2 = tl.sum(-eta[:, None] * d_raw, 1) if PRICE_WIDTH == K_E else -eta * row_sum
        tl.store(drow + K_E + k, d_u2, mask=rm)
        d_eta += -row_sum * tl.sum(u2, 1)
    # The table gradients at the row's table-key position (POS), the acquisition terms' at the row.
    pos = tl.load(POS + r, mask=rm, other=0)
    tl.store(DCLS + pos[:, None] * CLASS_GRAD + i[None, :], d_base, mask=m2)
    tl.store(DCLS + pos[:, None] * CLASS_GRAD + ITEMS + i[None, :], d_slope, mask=m2)
    if PRICE_WIDTH == 1:
        tl.store(DPRICE + r, tl.sum(d_price, 1), mask=rm)
    elif PRICE_WIDTH == ITEMS:
        tl.store(DPRICE + r[:, None] * ITEMS + i[None, :], d_price, mask=m2)
    sb = tl.sum(d_base, 1)
    dsh = DSH + pos * (1 + R_DIM)
    tl.store(dsh, d_eta, mask=rm)
    for j in tl.static_range(R_DIM):
        tl.store(dsh + 1 + j, sb * tl.load(PER_U + pu + O_R + j, mask=rm, other=0.0), mask=rm)
        tl.store(drow + O_R + j, sb * tl.load(TERMS + sh + 1 + j, mask=rm, other=0.0), mask=rm)
    for kn in tl.static_range(KNOTS):
        on = tl.where(lo == kn, w_lo, 0.0) + tl.where(lo + 1 == kn, w_hi, 0.0)
        tl.store(drow + O_TAU + kn, tl.sum(d_base * on, 1), mask=rm)
        tl.store(drow + O_TAUS + kn, tl.sum(d_slope * on, 1), mask=rm)
    tl.store(drow + O_PB, tl.sum(d_base * atp, 1), mask=rm)
    tl.store(drow + O_PBS, tl.sum(d_slope * atp, 1), mask=rm)
    p1 = P1 + r * P1_W
    for k in tl.static_range(K_E):
        tl.store(drow + O_LPI + k, tl.load(p1 + K_E + k, mask=rm, other=0.0), mask=rm)
    for j in tl.static_range(4):
        tl.store(drow + O_LF + j, tl.load(p1 + 2 * K_E + j, mask=rm, other=0.0), mask=rm)


def _ptr(t: torch.Tensor | None, dummy: torch.Tensor) -> torch.Tensor:
    """Use a dummy pointer when the kernel is compiled without prices."""
    return dummy if t is None else t


def check_price_shape(price: torch.Tensor, rows: int) -> None:
    """Validate the shared, item-specific or energy-specific row-price layout."""
    if price.ndim != 2 or price.shape[0] != rows or price.shape[1] not in (1, ITEMS, K_E):
        raise ValueError(f"row prices must have shape ({rows}, 1), ({rows}, {ITEMS}) or ({rows}, {K_E}), "
                         f"got {tuple(price.shape)}")


def _consts() -> dict:
    return {"ROW_TERMS": ROW_TERMS, "CLASS_OUT": CLASS_OUT, "CLASSES": CLASSES, "ITEMS": ITEMS, "INST_W": INST_W,
            "O_R": O_R, "O_TAU": O_TAU, "O_TAUS": O_TAUS, "O_PB": O_PB, "O_PBS": O_PBS, "R_DIM": R_DIM,
            "M_H": M_H, "M_H2O": M_H2O, "ELECTRON": ELECTRON}


@triton_op("casmi::kinetic_row_totals", mutates_args={})
def row_totals(terms: torch.Tensor, per_u: torch.Tensor, rs: torch.Tensor, inst: torch.Tensor, fidx: torch.Tensor,
               cls: torch.Tensor, vbits: torch.Tensor, pbits: torch.Tensor, mass: torch.Tensor, chg: torch.Tensor,
               car: torch.Tensor, pmz: torch.Tensor, price: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row and energy, the log-sum-exp of valid capped logits (-inf for none). With node prices return
    (R, 2K) instead, the maxima followed by the shifted masses. Stats remain (P, STATS_W) per program."""
    R = rs.shape[0]
    br, warps = TILES["totals"]
    grid = (triton.cdiv(R, br),)
    width = price.shape[1] if price is not None else 0
    tot = torch.empty(R, 2 * K_E if width == K_E else K_E, device=terms.device, dtype=torch.float32)
    stats = torch.empty(grid[0], STATS_W, device=terms.device, dtype=torch.float32)
    if R:
        wrap_triton(_totals_kernel)[grid](terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz,
                                          _ptr(price, terms), tot, stats, R, PRICE_WIDTH=width,
                                          BR=br, BI=BI, K_E=K_E, CAP=CAP, NEAR=NEAR, STATS_W=STATS_W,
                                          num_warps=warps, **_consts())
    return tot, stats


@triton_op("casmi::kinetic_row_logits", mutates_args={})
def row_logits(terms: torch.Tensor, per_u: torch.Tensor, rs: torch.Tensor, inst: torch.Tensor, fidx: torch.Tensor,
               cls: torch.Tensor, vbits: torch.Tensor, pbits: torch.Tensor, mass: torch.Tensor, chg: torch.Tensor,
               car: torch.Tensor, pmz: torch.Tensor, z: torch.Tensor, iso: torch.Tensor, sform: torch.Tensor,
               s_h: torch.Tensor, s_o: torch.Tensor, inv: torch.Tensor, price: torch.Tensor | None) -> torch.Tensor:
    """(3R, ITEMS) the detected sub-items' log shares, at their sorted sub-row positions `inv`."""
    R = rs.shape[0]
    out = torch.empty(3 * R, ITEMS, device=terms.device, dtype=torch.float32)
    if R:
        br, warps = TILES["logits"]
        wrap_triton(_logits_kernel)[(triton.cdiv(R, br),)](
            terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, _ptr(price, terms), z, iso, sform,
            s_h, s_o, inv, out, R, PRICE_WIDTH=price.shape[1] if price is not None else 0,
            BR=br, BI=BI, K_E=K_E, CAP=CAP, O_LPI=O_LPI,
            O_LF=O_LF, O_LD=O_LD, O_LT1=O_LT1, ISO_W=ISO_W, INVALID=INVALID, num_warps=warps, **_consts())
    return out


@triton_op("casmi::kinetic_row_grads", mutates_args={})
def row_grads(dout: torch.Tensor, terms: torch.Tensor, per_u: torch.Tensor, rs: torch.Tensor, inst: torch.Tensor,
              fidx: torch.Tensor, cls: torch.Tensor, vbits: torch.Tensor, pbits: torch.Tensor, mass: torch.Tensor,
              chg: torch.Tensor, car: torch.Tensor, pmz: torch.Tensor, z: torch.Tensor, iso: torch.Tensor,
              sform: torch.Tensor, s_h: torch.Tensor, s_o: torch.Tensor, inv: torch.Tensor, price: torch.Tensor | None
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """`_grad_rows`: g_p (R, ITEMS) and the per-row partials (R, P1_W)."""
    R = rs.shape[0]
    gp = torch.empty(R, ITEMS, device=terms.device, dtype=torch.float32)
    p1 = torch.empty(R, P1_W, device=terms.device, dtype=torch.float32)
    if R:
        br, warps = TILES["grad_rows"]
        wrap_triton(_grad_rows_kernel)[(triton.cdiv(R, br),)](
            terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, _ptr(price, terms), z, iso, sform,
            s_h, s_o, inv, dout.contiguous(), gp, p1, R, PRICE_WIDTH=price.shape[1] if price is not None else 0,
            BR=br, BI=BI, K_E=K_E, CAP=CAP, O_LPI=O_LPI, O_LF=O_LF, O_LD=O_LD,
            O_LT1=O_LT1, ISO_W=ISO_W, P1_W=P1_W, INVALID=INVALID, FLOOR=FLOOR, num_warps=warps, **_consts())
    return gp, p1


@triton_op("casmi::kinetic_term_grads", mutates_args={})
def term_grads(terms: torch.Tensor, per_u: torch.Tensor, rs: torch.Tensor, inst: torch.Tensor, fidx: torch.Tensor,
               cls: torch.Tensor, vbits: torch.Tensor, pbits: torch.Tensor, mass: torch.Tensor, chg: torch.Tensor,
               car: torch.Tensor, pmz: torch.Tensor, z: torch.Tensor, zg: torch.Tensor, gp: torch.Tensor,
               p1: torch.Tensor, pos: torch.Tensor, price: torch.Tensor | None, top: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_grad_terms`: per row the by-class (R, CLASS_GRAD) and shared (R, 1 + R_DIM) gradients in table-key order
    (row r at `pos[r]`), the acquisition terms' (R, INST_W) in row order, and the price gradients in the input price
    shape or (0, ITEMS) without prices."""
    R = rs.shape[0]
    dev = terms.device
    dcls = torch.empty(R, CLASS_GRAD, device=dev, dtype=torch.float32)
    dsh = torch.empty(R, 1 + R_DIM, device=dev, dtype=torch.float32)
    drow = torch.empty(R, INST_W, device=dev, dtype=torch.float32)
    dprice = torch.empty(price.shape if price is not None else (0, ITEMS), device=dev, dtype=torch.float32)
    width = price.shape[1] if price is not None else 0
    if width == K_E and top is None:
        raise ValueError("node-price gradients require the shifted normaliser maximum")
    if R:
        br, warps = TILES["grad_terms"]
        wrap_triton(_grad_terms_kernel)[(triton.cdiv(R, br),)](
            terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, _ptr(price, terms), z, zg,
            _ptr(top, terms), gp, p1, pos, dcls, dsh, drow, dprice, R, PRICE_WIDTH=width,
            BR=br, BI=BI, K_E=K_E, CAP=CAP, O_LPI=O_LPI,
            O_LF=O_LF, KNOTS=KNOTS, P1_W=P1_W, CLASS_GRAD=CLASS_GRAD,
            num_warps=warps, **_consts())
    return dcls, dsh, drow, dprice


def _partition(tot: torch.Tensor, rs: torch.Tensor, S: int
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Instance log mass, validity, item maximum and shifted total for the two row-total layouts."""
    if tot.shape[1] == 2 * K_E:
        row_max, row_sum = tot.split(K_E, dim=1)
        top = segment_amax(row_max, rs, S)
        mass = row_sum * torch.exp(row_max - top[rs])
    else:
        top = segment_amax(tot, rs, S)
        mass = torch.exp(tot - top[rs])
    total = segment_sum(mass, rs, S, presorted=True)
    has = total != 0  # each nonempty instance has an exp(0); NaNs propagate into z
    safe = total.clamp(min=1.0)
    z = torch.where(has, torch.log(safe) + top, math.log(FLOOR))
    return z, has, top, safe


def normaliser(tot: torch.Tensor, rs: torch.Tensor, S: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The (S, K) log normalizer and validity from `row_totals`; empty instances receive log FLOOR."""
    z, has, _, _ = _partition(tot, rs, S)
    return z, has

class _KineticRows(torch.autograd.Function):
    """`kinetic_row_logits`' forward and its backward (the module docstring)."""

    @staticmethod
    def forward(ctx, terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, iso, sform, s_h, s_o, inv,
                key, pos, price):
        geo = (rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz)
        tot, stats = row_totals(terms, per_u, *geo, price)
        z, has, top, total = _partition(tot, rs, inst.shape[0])
        out = row_logits(terms, per_u, *geo, z, iso, sform, s_h, s_o, inv, price)
        ctx.priced = price is not None
        ctx.node_priced = ctx.priced and price.shape[1] == K_E
        ctx.save_for_backward(terms, per_u, *geo, iso, sform, s_h, s_o, inv, key, pos, z, has,
                              *((price,) if ctx.priced else ()), *((top, total) if ctx.node_priced else ()))
        # No rows: |logit| 0 and `cap_stats` of nothing (0 counts, extremes -inf, inf).
        if not stats.shape[0]:
            stats = stats.new_tensor([[0.0, 0, 0, 0, 0, 0, float("-inf"), float("inf")]])
        stats = stats.double()
        absmax = stats[:, 0].amax().float()
        cap = torch.cat([stats[:, 1:6].sum(0), stats[:, 6].amax()[None], stats[:, 7].amin()[None]])
        ctx.mark_non_differentiable(absmax, cap)
        return out, absmax, cap

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, _damax, _dcap):
        (terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, iso, sform, s_h, s_o, inv, key, pos,
         z, has, *priced) = ctx.saved_tensors
        price = priced[0] if ctx.priced else None
        geo = (rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz)
        S, U = inst.shape[0], terms.shape[0]
        gp, p1 = row_grads(dout, terms, per_u, *geo, z, iso, sform, s_h, s_o, inv, price)
        dz = segment_sum(p1[:, :K_E].contiguous(), rs, S, presorted=True)
        top = None
        if ctx.node_priced:
            top, total = priced[1:]
            dz = dz / total  # derivative of log(total), before the derivative of exp(cap - top)
        zg = torch.where(has, dz, 0.0)  # an instance without valid items has a constant z
        dcls, dsh, drow, dprice = term_grads(terms, per_u, *geo, z, zg, gp, p1, pos, price, top)
        d_ak = segment_sum(dcls, key, U * CLASSES, presorted=True).view(U, CLASSES, 2, ITEMS)
        d_e = -d_ak[:, :, 1].sum(-1, keepdim=True)  # E enters every item's slope with sign -1
        d_terms = torch.cat([torch.cat([d_ak.flatten(2), d_e], -1).flatten(1),
                             segment_sum(dsh, torch.div(key, CLASSES, rounding_mode="floor"), U, presorted=True)], 1)
        # Per instance (its rows are contiguous: `rs` is sorted), then per distinct spectrum.
        d_per_u = segment_sum(segment_sum(drow, rs, S, presorted=True), inst, per_u.shape[0])
        return (d_terms, d_per_u) + (None,) * 17 + (dprice if ctx.priced else None,)


def kinetic_row_logits(terms: torch.Tensor, per_u: torch.Tensor, rs: torch.Tensor, inst: torch.Tensor,
                       fidx: torch.Tensor, cls: torch.Tensor, vbits: torch.Tensor, pbits: torch.Tensor,
                       mass: torch.Tensor, chg: torch.Tensor, car: torch.Tensor, pmz: torch.Tensor, iso: torch.Tensor,
                       sform: torch.Tensor, s_h: torch.Tensor, s_o: torch.Tensor, inv: torch.Tensor,
                       key: torch.Tensor, pos: torch.Tensor, price: torch.Tensor | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The item rows' sorted sub-row logits (3R, ITEMS) float32, their largest |logit| before the cap (a 0-dim
    tensor; NaN where any logit is) and their valid logits' depth in it (`casmi.forward.model.cap_stats`, float64;
    neither has a gradient). Differentiable in the row terms `terms` (U, ROW_TERMS) and the
    distinct spectra's acquisition terms `per_u` (Su, INST_W, `INST_LAYOUT` with the log floor), both float32 and
    contiguous. Per row (R,), sorted by instance: its instance `rs`, table row `fidx`, adduct class `cls`, valid items
    `vbits` and items at the precursor `pbits` (int64 bit masks over the items), float32 neutral mass `mass`; per
    instance (S,): its distinct spectrum `inst`, float32 charge `chg`, carrier mass `car` (0: none), precursor m/z
    clamped at 1 `pmz`, and `iso` (S, ISO_W) its isotope constants; per table row `sform` (U, 3) its composition's
    isotope sums (`WEIGHT_SUMS`); `s_h`, `s_o` (3,) an H's and an O's; `inv` (3R,) each (order x R + row)'s sorted
    sub-row position; `key` (R,) the rows' table keys (table row x CLASSES + class) sorted, and `pos` (R,) each row's
    position among them (the backward's table sums then read contiguous rows). Optional differentiable `price`
    adds to soft-capped logits before the validity mask and normalisers. (R, ITEMS) is shared over the energies,
    (R, K_E) is shared over the items, and (R, 1) is shared over both axes."""
    if price is not None:
        check_price_shape(price, rs.shape[0])
        price = price.float().contiguous()
    return _KineticRows.apply(terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, iso, sform, s_h,
                              s_o, inv, key, pos, price)
