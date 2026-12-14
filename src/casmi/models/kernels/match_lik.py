from __future__ import annotations

import math

import torch
import triton as tr
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi.core.chem import ELECTRON
from casmi.models.e2s.gpumatch import match
from casmi.models.forward.data import (
    ITEMS,
    ITEMS_V8,
    ITEMS_V10,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_H,
    M_H2O,
    MATCH_ABS,
    MATCH_PPM,
)
from casmi.models.forward.likelihood import mixture_likelihood

N_ITEMS = tl.constexpr(ITEMS)
ITEM_TILE = tl.constexpr(64)
HYDROGEN = tl.constexpr(M_H)
WATER = tl.constexpr(M_H2O)
ELECTRON_MASS = tl.constexpr(ELECTRON)
TOL_PPM = tl.constexpr(MATCH_PPM)
TOL_ABS = tl.constexpr(MATCH_ABS)
TWO_PI = tl.constexpr(2.0 * math.pi)

_NL_M_42 = tl.constexpr(float(LANE64_NL_MASS_DELTA[42]))
_NL_M_43 = tl.constexpr(float(LANE64_NL_MASS_DELTA[43]))
_NL_M_44 = tl.constexpr(float(LANE64_NL_MASS_DELTA[44]))
_NL_M_45 = tl.constexpr(float(LANE64_NL_MASS_DELTA[45]))
_NL_M_46 = tl.constexpr(float(LANE64_NL_MASS_DELTA[46]))
_NL_M_47 = tl.constexpr(float(LANE64_NL_MASS_DELTA[47]))
_NL_M_48 = tl.constexpr(float(LANE64_NL_MASS_DELTA[48]))
_NL_M_49 = tl.constexpr(float(LANE64_NL_MASS_DELTA[49]))
_NL_M_50 = tl.constexpr(float(LANE64_NL_MASS_DELTA[50]))
_NL_M_51 = tl.constexpr(float(LANE64_NL_MASS_DELTA[51]))
_NL_M_52 = tl.constexpr(float(LANE64_NL_MASS_DELTA[52]))
_NL_M_53 = tl.constexpr(float(LANE64_NL_MASS_DELTA[53]))
_NL_M_54 = tl.constexpr(float(LANE64_NL_MASS_DELTA[54]))
_NL_M_55 = tl.constexpr(float(LANE64_NL_MASS_DELTA[55]))
_NL_M_56 = tl.constexpr(float(LANE64_NL_MASS_DELTA[56]))
_NL_M_57 = tl.constexpr(float(LANE64_NL_MASS_DELTA[57]))
_NL_M_58 = tl.constexpr(float(LANE64_NL_MASS_DELTA[58]))
_NL_M_59 = tl.constexpr(float(LANE64_NL_MASS_DELTA[59]))
_NL_M_60 = tl.constexpr(float(LANE64_NL_MASS_DELTA[60]))
_NL_M_61 = tl.constexpr(float(LANE64_NL_MASS_DELTA[61]))
_NL_M_62 = tl.constexpr(float(LANE64_NL_MASS_DELTA[62]))
_NL_M_63 = tl.constexpr(float(LANE64_NL_MASS_DELTA[63]))

_NL_DC_42 = tl.constexpr(int(LANE64_DC[42]))
_NL_DC_43 = tl.constexpr(int(LANE64_DC[43]))
_NL_DC_44 = tl.constexpr(int(LANE64_DC[44]))
_NL_DC_45 = tl.constexpr(int(LANE64_DC[45]))
_NL_DC_46 = tl.constexpr(int(LANE64_DC[46]))
_NL_DC_47 = tl.constexpr(int(LANE64_DC[47]))
_NL_DC_48 = tl.constexpr(int(LANE64_DC[48]))
_NL_DC_49 = tl.constexpr(int(LANE64_DC[49]))
_NL_DC_50 = tl.constexpr(int(LANE64_DC[50]))
_NL_DC_51 = tl.constexpr(int(LANE64_DC[51]))
_NL_DC_52 = tl.constexpr(int(LANE64_DC[52]))
_NL_DC_53 = tl.constexpr(int(LANE64_DC[53]))
_NL_DC_54 = tl.constexpr(int(LANE64_DC[54]))
_NL_DC_55 = tl.constexpr(int(LANE64_DC[55]))
_NL_DC_56 = tl.constexpr(int(LANE64_DC[56]))
_NL_DC_57 = tl.constexpr(int(LANE64_DC[57]))
_NL_DC_58 = tl.constexpr(int(LANE64_DC[58]))
_NL_DC_59 = tl.constexpr(int(LANE64_DC[59]))
_NL_DC_60 = tl.constexpr(int(LANE64_DC[60]))
_NL_DC_61 = tl.constexpr(int(LANE64_DC[61]))
_NL_DC_62 = tl.constexpr(int(LANE64_DC[62]))
_NL_DC_63 = tl.constexpr(int(LANE64_DC[63]))

_NL_DHL_42 = tl.constexpr(int(LANE64_DH_LOSS[42]))
_NL_DHL_43 = tl.constexpr(int(LANE64_DH_LOSS[43]))
_NL_DHL_44 = tl.constexpr(int(LANE64_DH_LOSS[44]))
_NL_DHL_45 = tl.constexpr(int(LANE64_DH_LOSS[45]))
_NL_DHL_46 = tl.constexpr(int(LANE64_DH_LOSS[46]))
_NL_DHL_47 = tl.constexpr(int(LANE64_DH_LOSS[47]))
_NL_DHL_48 = tl.constexpr(int(LANE64_DH_LOSS[48]))
_NL_DHL_49 = tl.constexpr(int(LANE64_DH_LOSS[49]))
_NL_DHL_50 = tl.constexpr(int(LANE64_DH_LOSS[50]))
_NL_DHL_51 = tl.constexpr(int(LANE64_DH_LOSS[51]))
_NL_DHL_52 = tl.constexpr(int(LANE64_DH_LOSS[52]))
_NL_DHL_53 = tl.constexpr(int(LANE64_DH_LOSS[53]))
_NL_DHL_54 = tl.constexpr(int(LANE64_DH_LOSS[54]))
_NL_DHL_55 = tl.constexpr(int(LANE64_DH_LOSS[55]))
_NL_DHL_56 = tl.constexpr(int(LANE64_DH_LOSS[56]))
_NL_DHL_57 = tl.constexpr(int(LANE64_DH_LOSS[57]))
_NL_DHL_58 = tl.constexpr(int(LANE64_DH_LOSS[58]))
_NL_DHL_59 = tl.constexpr(int(LANE64_DH_LOSS[59]))
_NL_DHL_60 = tl.constexpr(int(LANE64_DH_LOSS[60]))
_NL_DHL_61 = tl.constexpr(int(LANE64_DH_LOSS[61]))
_NL_DHL_62 = tl.constexpr(int(LANE64_DH_LOSS[62]))
_NL_DHL_63 = tl.constexpr(int(LANE64_DH_LOSS[63]))

_NL_DN_42 = tl.constexpr(int(LANE64_DN[42]))
_NL_DN_43 = tl.constexpr(int(LANE64_DN[43]))
_NL_DN_44 = tl.constexpr(int(LANE64_DN[44]))
_NL_DN_45 = tl.constexpr(int(LANE64_DN[45]))
_NL_DN_46 = tl.constexpr(int(LANE64_DN[46]))
_NL_DN_47 = tl.constexpr(int(LANE64_DN[47]))
_NL_DN_48 = tl.constexpr(int(LANE64_DN[48]))
_NL_DN_49 = tl.constexpr(int(LANE64_DN[49]))
_NL_DN_50 = tl.constexpr(int(LANE64_DN[50]))
_NL_DN_51 = tl.constexpr(int(LANE64_DN[51]))
_NL_DN_52 = tl.constexpr(int(LANE64_DN[52]))
_NL_DN_53 = tl.constexpr(int(LANE64_DN[53]))
_NL_DN_54 = tl.constexpr(int(LANE64_DN[54]))
_NL_DN_55 = tl.constexpr(int(LANE64_DN[55]))
_NL_DN_56 = tl.constexpr(int(LANE64_DN[56]))
_NL_DN_57 = tl.constexpr(int(LANE64_DN[57]))
_NL_DN_58 = tl.constexpr(int(LANE64_DN[58]))
_NL_DN_59 = tl.constexpr(int(LANE64_DN[59]))
_NL_DN_60 = tl.constexpr(int(LANE64_DN[60]))
_NL_DN_61 = tl.constexpr(int(LANE64_DN[61]))
_NL_DN_62 = tl.constexpr(int(LANE64_DN[62]))
_NL_DN_63 = tl.constexpr(int(LANE64_DN[63]))

_NL_DO_42 = tl.constexpr(int(LANE64_DO[42]))
_NL_DO_43 = tl.constexpr(int(LANE64_DO[43]))
_NL_DO_44 = tl.constexpr(int(LANE64_DO[44]))
_NL_DO_45 = tl.constexpr(int(LANE64_DO[45]))
_NL_DO_46 = tl.constexpr(int(LANE64_DO[46]))
_NL_DO_47 = tl.constexpr(int(LANE64_DO[47]))
_NL_DO_48 = tl.constexpr(int(LANE64_DO[48]))
_NL_DO_49 = tl.constexpr(int(LANE64_DO[49]))
_NL_DO_50 = tl.constexpr(int(LANE64_DO[50]))
_NL_DO_51 = tl.constexpr(int(LANE64_DO[51]))
_NL_DO_52 = tl.constexpr(int(LANE64_DO[52]))
_NL_DO_53 = tl.constexpr(int(LANE64_DO[53]))
_NL_DO_54 = tl.constexpr(int(LANE64_DO[54]))
_NL_DO_55 = tl.constexpr(int(LANE64_DO[55]))
_NL_DO_56 = tl.constexpr(int(LANE64_DO[56]))
_NL_DO_57 = tl.constexpr(int(LANE64_DO[57]))
_NL_DO_58 = tl.constexpr(int(LANE64_DO[58]))
_NL_DO_59 = tl.constexpr(int(LANE64_DO[59]))
_NL_DO_60 = tl.constexpr(int(LANE64_DO[60]))
_NL_DO_61 = tl.constexpr(int(LANE64_DO[61]))
_NL_DO_62 = tl.constexpr(int(LANE64_DO[62]))
_NL_DO_63 = tl.constexpr(int(LANE64_DO[63]))


@tr.jit
def _bounds(X, value, start, end, RIGHT: tl.constexpr):
    lo, hi = start, end
    remaining = tl.max(end - start, 0)
    while remaining > 0:
        mid = (lo + hi) // 2
        x = tl.load(X + mid, lo < hi, other=float("inf"))
        go = (x <= value) if RIGHT else (x < value)
        lo = tl.where((lo < hi) & go, mid + 1, lo)
        hi = tl.where((lo < hi) & ~go, mid, hi)
        remaining //= 2
    return lo


@tr.jit(do_not_specialize=("R", "Q", "S"))
def _ranges(RS, PS, RP, PP, R, Q, S, B: tl.constexpr):
    s = tl.program_id(0) * B + tl.arange(0, B)
    r = _bounds(RS, s, tl.full((B,), 0, tl.int32), tl.zeros((B,), tl.int32) + R, False)
    p = _bounds(PS, s, tl.full((B,), 0, tl.int32), tl.zeros((B,), tl.int32) + Q, False)
    tl.store(RP + s, r, s <= S)
    tl.store(PP + s, p, s <= S)


@tr.jit
def _mass(mass, j, charge, carrier, carrier_h):
    shift = (j // 6 - 3).to(tl.float64)
    loss = (j // 2 % 3).to(tl.float64)
    charge = charge.to(tl.float64)
    sign = tl.where(charge > 0, 1.0, tl.where(charge < 0, -1.0, 0.0)).to(tl.float64)
    delta = tl.where(j % 2 == 0, sign * HYDROGEN, tl.where(carrier == carrier, carrier, 0.0))
    m = mass + shift * HYDROGEN - loss * WATER + delta - charge * ELECTRON_MASS
    dh = tl.where(j % 2 == 0, sign, carrier_h.to(tl.float64))
    return m, shift + dh - 2 * loss


@tr.jit
def _valid(m, dh, h, o, j, carrier, pmz, N_ITEMS_C: tl.constexpr = 42):
    return (
        (j < N_ITEMS_C)
        & (o >= j // 2 % 3)
        & ((j % 2 == 0) | (carrier == carrier))
        & (h + dh >= 0)
        & (m > 1.0)
        & (m <= pmz + tl.maximum(TOL_PPM * 1.0e-6 * pmz, tl.full((), TOL_ABS, tl.float64)))
    )


@tr.jit
def _nl64_params(j: tl.constexpr):
    if j == 42:
        return _NL_M_42, _NL_DC_42, _NL_DHL_42, _NL_DN_42, _NL_DO_42
    elif j == 43:
        return _NL_M_43, _NL_DC_43, _NL_DHL_43, _NL_DN_43, _NL_DO_43
    elif j == 44:
        return _NL_M_44, _NL_DC_44, _NL_DHL_44, _NL_DN_44, _NL_DO_44
    elif j == 45:
        return _NL_M_45, _NL_DC_45, _NL_DHL_45, _NL_DN_45, _NL_DO_45
    elif j == 46:
        return _NL_M_46, _NL_DC_46, _NL_DHL_46, _NL_DN_46, _NL_DO_46
    elif j == 47:
        return _NL_M_47, _NL_DC_47, _NL_DHL_47, _NL_DN_47, _NL_DO_47
    elif j == 48:
        return _NL_M_48, _NL_DC_48, _NL_DHL_48, _NL_DN_48, _NL_DO_48
    elif j == 49:
        return _NL_M_49, _NL_DC_49, _NL_DHL_49, _NL_DN_49, _NL_DO_49
    elif j == 50:
        return _NL_M_50, _NL_DC_50, _NL_DHL_50, _NL_DN_50, _NL_DO_50
    elif j == 51:
        return _NL_M_51, _NL_DC_51, _NL_DHL_51, _NL_DN_51, _NL_DO_51
    elif j == 52:
        return _NL_M_52, _NL_DC_52, _NL_DHL_52, _NL_DN_52, _NL_DO_52
    elif j == 53:
        return _NL_M_53, _NL_DC_53, _NL_DHL_53, _NL_DN_53, _NL_DO_53
    elif j == 54:
        return _NL_M_54, _NL_DC_54, _NL_DHL_54, _NL_DN_54, _NL_DO_54
    elif j == 55:
        return _NL_M_55, _NL_DC_55, _NL_DHL_55, _NL_DN_55, _NL_DO_55
    elif j == 56:
        return _NL_M_56, _NL_DC_56, _NL_DHL_56, _NL_DN_56, _NL_DO_56
    elif j == 57:
        return _NL_M_57, _NL_DC_57, _NL_DHL_57, _NL_DN_57, _NL_DO_57
    elif j == 58:
        return _NL_M_58, _NL_DC_58, _NL_DHL_58, _NL_DN_58, _NL_DO_58
    elif j == 59:
        return _NL_M_59, _NL_DC_59, _NL_DHL_59, _NL_DN_59, _NL_DO_59
    elif j == 60:
        return _NL_M_60, _NL_DC_60, _NL_DHL_60, _NL_DN_60, _NL_DO_60
    elif j == 61:
        return _NL_M_61, _NL_DC_61, _NL_DHL_61, _NL_DN_61, _NL_DO_61
    elif j == 62:
        return _NL_M_62, _NL_DC_62, _NL_DHL_62, _NL_DN_62, _NL_DO_62
    else:
        return _NL_M_63, _NL_DC_63, _NL_DHL_63, _NL_DN_63, _NL_DO_63


@tr.jit
def _mass_nl64(mass, charge, carrier, carrier_h, nl_m: tl.constexpr, APROTIC_CARRIER_NL: tl.constexpr = False):
    charge_f = charge.to(tl.float64)
    sign_f = tl.where(charge_f > 0, 1.0, tl.where(charge_f < 0, -1.0, 0.0)).to(tl.float64)
    sign_i = tl.where(charge > 0, 1, tl.where(charge < 0, -1, 0))
    if APROTIC_CARRIER_NL:
        is_aprotic = (charge > 0) & (carrier == carrier) & (carrier > 5.0) & (carrier_h == 0)
        delta = tl.where(is_aprotic, tl.where(carrier == carrier, carrier, 0.0), sign_f * HYDROGEN)
        dh_ad = tl.where(is_aprotic, 0, sign_i)
    else:
        delta = sign_f * HYDROGEN
        dh_ad = sign_i
    m = mass + nl_m + delta - charge_f * ELECTRON_MASS
    return m, dh_ad


@tr.jit
def _valid_nl64(m, sign_i, carbon, h, nitrogen, o, pmz, dc: tl.constexpr, dhl: tl.constexpr, dn: tl.constexpr, do: tl.constexpr):
    return (
        (carbon >= dc)
        & (nitrogen >= dn)
        & (o >= do)
        & (h + sign_i - dhl >= 0)
        & (m > 1.0)
        & (m <= pmz + tl.maximum(TOL_PPM * 1.0e-6 * pmz, tl.full((), TOL_ABS, tl.float64)))
    )


@tr.jit
def _logsigmoid(x):
    return tl.minimum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))


@tr.jit
def _sum_segments(X, PTR, OUT, C: tl.constexpr, BC: tl.constexpr, B: tl.constexpr):
    s = tl.program_id(0)
    start, end = tl.load(PTR + s), tl.load(PTR + s + 1)
    i, c = tl.arange(0, B)[:, None], tl.arange(0, BC)[None, :]
    acc = tl.full((B, BC), 0.0, tl.float32)
    for off in range(start, end, B):
        acc += tl.load(X + (off + i) * C + c, (off + i < end) & (c < C), other=0.0)
    tl.store(OUT + s * C + tl.arange(0, BC), tl.sum(acc, 0), tl.arange(0, BC) < C)


@tr.jit(do_not_specialize=("S", "D"))
def _parameter_backward(
    SUM, DOM, MODE, DO, DP, DA, S, D, B: tl.constexpr, ABS_DOMAIN: tl.constexpr
):
    k = tl.program_id(0)
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), tl.float32)
    if k < D * 2:
        for off in range(0, S, B):
            s = off + lane
            dom = tl.load(DOM + s, s < S, other=-1)
            mode = tl.load(MODE + s, s < S, other=-1)
            x = tl.load(SUM + s * 4 + 1, s < S, other=0.0)
            acc += tl.where(dom * 2 + mode == k, x, 0.0)
        tl.store(DO + k, tl.sum(acc, 0))
    elif k < D * 3:
        for off in range(0, S, B):
            s = off + lane
            dom = tl.load(DOM + s, s < S, other=-1)
            x = tl.load(SUM + s * 4 + 2, s < S, other=0.0)
            acc += tl.where(dom == k - D * 2, x, 0.0)
        tl.store(DP + k - D * 2, tl.sum(acc, 0))
    elif ABS_DOMAIN:
        for off in range(0, S, B):
            s = off + lane
            dom = tl.load(DOM + s, s < S, other=-1)
            x = tl.load(SUM + s * 4 + 3, s < S, other=0.0)
            acc += tl.where(dom == k - D * 3, x, 0.0)
        tl.store(DA + k - D * 3, tl.sum(acc, 0))
    else:
        for off in range(0, S, B):
            s = off + lane
            x = tl.load(SUM + s * 4 + 3, s < S, other=0.0)
            acc += x
        tl.store(DA, tl.sum(acc, 0))


def compact_match(
    batch: dict[str, torch.Tensor],
    *,
    edges: int,
    hits: int = 4,
    n_items: int = ITEMS,
):
    if edges < 0:
        raise ValueError("edge capacity must be nonnegative")
    if not 1 <= hits <= 32:
        raise ValueError("hits must be between 1 and 32")
    if n_items not in (ITEMS_V8, ITEMS_V10):
        raise ValueError(f"Unsupported n_items={n_items}; expected {ITEMS_V8} or {ITEMS_V10}")
    rm = batch["row_mass"]
    if rm.device.type == "cpu":
        fields, info = match(batch, edges, hits, n_items=n_items)
        fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
        return (fields, info)
    geom = (
        batch["row_mass"],
        batch["row_h"],
        batch["row_o"],
        batch["row_spec"],
        batch["spec_charge"],
        batch["spec_carrier_mass"],
        batch["spec_carrier_h"],
        batch["spec_pmz"],
        batch["spec_valid"],
        batch["peak_spec"],
        batch["peak_mz"],
    )
    if any(x.device.type != "cuda" or x.device != rm.device or not x.is_contiguous() for x in geom):
        raise ValueError("compact_match requires contiguous CUDA tensors on the same device")
    if any(geom[i].dtype != torch.float64 for i in (0, 5, 7, 10)):
        raise ValueError("matching geometry requires float64")
    if any(geom[i].dtype not in (torch.int32, torch.int64) for i in (1, 2, 3, 4, 6, 9)):
        raise ValueError("integer metadata requires int32 or int64")
    if geom[8].dtype != torch.bool:
        raise ValueError("spec_valid must be bool")
    if any(x.requires_grad for x in geom):
        raise ValueError("matching geometry must be constant")
    R, Q, S = rm.numel(), batch["peak_mz"].numel(), batch["spec_valid"].numel()
    if R * n_items >= 2**31:
        raise ValueError("item capacity exceeds int32 indexing")
    if min(R, Q, S) < 1:
        raise ValueError("static capacities must include dummy padding")
    if any(x.shape != (n,) for x, n in zip(geom, (R, R, R, R, S, S, S, S, S, Q, Q), strict=True)):
        raise ValueError("geometry/metadata shapes disagree with row, peak or spectrum capacities")
    row_c, row_n = (batch.get("row_c"), batch.get("row_n")) if n_items == ITEMS_V10 else (None, None)
    if n_items == ITEMS_V10:
        if row_c is None or row_n is None:
            raise ValueError("compact_match with n_items=64 requires batch['row_c'] and batch['row_n']")
        if any(
            x.dtype not in (torch.int32, torch.int64) or x.shape != (R,) or not x.is_contiguous()
            or x.requires_grad or x.device != rm.device
            for x in (row_c, row_n)
        ):
            raise ValueError("row_c and row_n must be constant contiguous (item_rows,) int32/int64 CUDA tensors")
    shift, cols = batch.get("row_shift"), batch.get("row_cols")
    if (shift is None) != (cols is None):
        raise ValueError("isotope sub-rows need both row_shift and row_cols")
    if shift is not None and any(
        x.dtype != dt or x.shape != (R,) or not x.is_contiguous() or x.requires_grad or x.device != rm.device
        for x, dt in ((shift, torch.float64), (cols, torch.int8))
    ):
        raise ValueError("row_shift and row_cols must be constant contiguous (item_rows,) float64 and int8 tensors")
    return _compact_op(
        batch["row_mass"],
        batch["row_h"],
        batch["row_o"],
        batch["row_spec"],
        batch["spec_charge"],
        batch["spec_carrier_mass"],
        batch["spec_carrier_h"],
        batch["spec_pmz"],
        batch["spec_valid"],
        batch["peak_spec"],
        batch["peak_mz"],
        edges,
        hits,
        shift,
        cols,
        n_items,
        row_c,
        row_n,
    )


def precomputed_match_edges(precomputed_match) -> int:
    if isinstance(precomputed_match, tuple) and len(precomputed_match) == 2:
        return int(precomputed_match[0]["e_peak"].shape[0])
    if isinstance(precomputed_match, tuple) and len(precomputed_match) == 6:
        return int(precomputed_match[1].shape[0])
    raise ValueError("precomputed_match must be a 2-tuple (CPU) or 6-tuple (CUDA) returned by compact_match")


def _next_p2(x: int, lo: int) -> int:
    v = max(int(x), int(lo))
    return 1 << (v - 1).bit_length()


def _packed_match_fallback(
    batch: dict[str, torch.Tensor],
    edges: int,
    min_edges_bucket: int,
    *,
    n_items: int = ITEMS,
) -> tuple[tuple, int, int, int, int]:
    from casmi.models.e2s.gpumatch import _search

    _, _, lo, hi, _, _, peak_real = _search(batch, MATCH_PPM, MATCH_ABS, n_items=n_items)
    total_win = int(torch.where(peak_real[:, None], (hi - lo).T, 0).sum().item())
    cap = max(1, total_win)
    cur_edges = max(1, int(edges))
    extra_edge_retries = 0
    e_ov = 0
    h_ov = 0
    for _ in range(3):
        fields, info = match(batch, cur_edges, window_capacity=cap, n_items=n_items)
        n_e = int(info["edges"].item())
        e_ov = int(info["edge_overflow"].item())
        h_ov = int(info["hit_overflow"].item())
        if e_ov == 0:
            break
        cur_edges = _next_p2(n_e, min_edges_bucket)
        extra_edge_retries += 1
    if batch["row_mass"].device.type == "cpu":
        fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
        return (fields, info), cur_edges, e_ov, h_ov, extra_edge_retries
    iv = fields["item_valid"].to(torch.int64).contiguous()
    ep = fields["e_peak"].to(torch.int32).contiguous()
    ei = fields["e_item"].to(torch.int32).contiguous()
    dm = fields["e_dmz"].to(torch.float32).contiguous()
    emz = fields["e_mz"].to(torch.float32).contiguous()
    info_t = torch.stack(
        (
            info["edges"].to(torch.int64),
            info["edge_overflow"].to(torch.int64),
            info["hit_overflow"].to(torch.int64),
        )
    )
    return (iv, ep, ei, dm, emz, info_t), cur_edges, e_ov, h_ov, extra_edge_retries


def compact_match_exact(
    batch: dict[str, torch.Tensor],
    *,
    edges: int,
    hits: int = 8,
    max_hits: int = 32,
    min_edges_bucket: int = 16384,
    n_items: int = ITEMS,
) -> tuple[tuple, int, int, dict[str, int]]:
    cur_edges = max(1, int(edges))
    cur_hits = max(1, min(32, int(hits)))
    cap_hits = max(cur_hits, min(32, int(max_hits)))
    edge_retries = 0
    hit_retries = 0

    for _ in range(6):
        match_tup = compact_match(batch, edges=cur_edges, hits=cur_hits, n_items=n_items)
        if len(match_tup) == 2:
            info = match_tup[1]
            n_e = int(info["edges"].item())
            e_ov = int(info["edge_overflow"].item())
            h_ov = int(info["hit_overflow"].item())
        else:
            vals = match_tup[5].tolist()
            n_e, e_ov, h_ov = int(vals[0]), int(vals[1]), int(vals[2])

        need_h = h_ov > 0 and cur_hits < cap_hits
        need_e = e_ov > 0
        if not need_e and not need_h:
            if h_ov > 0:
                match_tup, cur_edges, e_ov, h_ov, extra_e = _packed_match_fallback(
                    batch, cur_edges, min_edges_bucket, n_items=n_items
                )
                n_e = int(match_tup[1]["edges"].item()) if len(match_tup) == 2 else int(match_tup[5][0].item())
                hit_retries += 1
                edge_retries += extra_e
            return (
                match_tup,
                cur_edges,
                cur_hits,
                {
                    "edges": int(n_e),
                    "edge_overflow_retries": edge_retries,
                    "hit_overflow_retries": hit_retries,
                    "edge_overflow_remaining": e_ov,
                    "hit_overflow_remaining": h_ov,
                },
            )
        if need_h:
            cur_hits = min(cap_hits, 1 << cur_hits.bit_length())
            hit_retries += 1
        if need_e:
            needed = n_e + e_ov if need_h else n_e
            cur_edges = _next_p2(max(needed, cur_edges * 2 if need_h else needed), min_edges_bucket)
            edge_retries += 1

    if h_ov > 0:
        match_tup, cur_edges, e_ov, h_ov, extra_e = _packed_match_fallback(
            batch, cur_edges, min_edges_bucket, n_items=n_items
        )
        n_e = int(match_tup[1]["edges"].item()) if len(match_tup) == 2 else int(match_tup[5][0].item())
        hit_retries += 1
        edge_retries += extra_e

    return (
        match_tup,
        cur_edges,
        cur_hits,
        {
            "edges": int(n_e),
            "edge_overflow_retries": edge_retries,
            "hit_overflow_retries": hit_retries,
            "edge_overflow_remaining": e_ov,
            "hit_overflow_remaining": h_ov,
        },
    )


def match_likelihood(
    batch: dict[str, torch.Tensor],
    row_logits: torch.Tensor,
    t: torch.Tensor,
    offset_ppm: torch.Tensor,
    log_sigma_ppm: torch.Tensor,
    log_sigma_abs: torch.Tensor,
    *,
    edges: int,
    hits: int = 4,
    per_peak: bool = False,
    edge_table: bool = False,
    peak_signal: bool = False,
    log_extra: torch.Tensor | None = None,
    precomputed_match=None,
) -> dict[str, torch.Tensor]:
    n_items = int(row_logits.shape[1]) if row_logits.ndim == 2 else ITEMS
    if n_items not in (ITEMS_V8, ITEMS_V10):
        raise ValueError(f"row_logits second dimension must be {ITEMS_V8} or {ITEMS_V10}, got {row_logits.shape}")
    if row_logits.device.type == "cpu":
        if precomputed_match is not None:
            if not (isinstance(precomputed_match, tuple) and len(precomputed_match) == 2):
                raise ValueError("CPU precomputed_match must be a (fields, info) tuple from compact_match")
            fields, info = precomputed_match
            if fields["item_valid"].shape != (batch["row_mass"].numel(),) or fields["e_peak"].shape != (edges,):
                raise ValueError("precomputed_match shapes disagree with batch row_mass / edges")
        else:
            fields, info = match(batch, edges, hits, n_items=n_items)
            fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
        out = mixture_likelihood(
            batch | fields, row_logits, t, offset_ppm, log_sigma_ppm, log_sigma_abs, per_peak=per_peak,
            log_extra=log_extra, peak_signal=peak_signal,
        )
        return ({k: out[k] for k in ("spec_ll", "explained", "noise_gate")} | info
                | (fields if edge_table else {}) | ({"peak_signal": out["peak_signal"]} if peak_signal else {}))
    if edges < 0:
        raise ValueError("edge capacity must be nonnegative")
    if not 1 <= hits <= 32:
        raise ValueError("hits must be between 1 and 32")
    args = (
        row_logits,
        t,
        batch["row_mass"],
        batch["row_h"],
        batch["row_o"],
        batch["spec_charge"],
        batch["spec_carrier_mass"],
        batch["spec_carrier_h"],
        batch["spec_pmz"],
        batch["spec_valid"],
        batch["row_spec"],
        batch["peak_spec"],
        batch["peak_mz"],
        batch["peak_w"],
        batch["domain_id"],
        batch["mode"],
        batch["log_range"],
        offset_ppm,
        log_sigma_ppm,
        log_sigma_abs,
    )
    if any(x.device.type != "cuda" or not x.is_contiguous() for x in args):
        raise ValueError("match_likelihood requires contiguous CUDA tensors")
    if any(args[i].dtype != torch.float64 for i in (2, 6, 8, 12)):
        raise ValueError("matching geometry requires float64")
    if any(args[i].dtype != torch.float32 for i in (0, 1, 13, 16, 17, 18, 19)):
        raise ValueError("likelihood inputs require float32 (including under autocast)")
    if any(x.device != row_logits.device for x in args):
        raise ValueError("all inputs must use the same CUDA device")
    if any(x.requires_grad for x in args[2:17]):
        raise ValueError("matching geometry and weights must be constant")
    D = log_sigma_ppm.numel()
    if log_sigma_ppm.ndim != 1 or log_sigma_abs.shape not in ((), (D,)) or offset_ppm.shape != (D, 2):
        raise ValueError("measurement parameters require (domains, 2), (domains,), and scalar or (domains,) shapes")
    R, Q, S = batch["row_mass"].numel(), batch["peak_mz"].numel(), batch["spec_valid"].numel()
    shift, cols = batch.get("row_shift"), batch.get("row_cols")
    if (shift is None) != (cols is None):
        raise ValueError("isotope sub-rows need both row_shift and row_cols")
    if shift is not None and any(x.dtype != dt or x.shape != (R,) or not x.is_contiguous() or x.requires_grad
                                 or x.device != row_logits.device for x, dt in ((shift, torch.float64), (cols, torch.int8))):
        raise ValueError("row_shift and row_cols must be constant contiguous (item_rows,) float64 and int8 tensors")
    if R * n_items >= 2**31:
        raise ValueError("item capacity exceeds int32 indexing")
    if min(R, Q, S) < 1:
        raise ValueError("static capacities must include dummy padding")
    lengths = (R, R, R, S, S, S, S, S, R, Q, Q, Q, S, S, S)
    if any(x.shape != (n,) for x, n in zip(args[2:17], lengths, strict=True)):
        raise ValueError("geometry/metadata shapes disagree with row, peak or spectrum capacities")
    if any(args[i].dtype not in (torch.int32, torch.int64) for i in (3, 4, 5, 7, 10, 11, 14, 15)):
        raise ValueError("integer metadata requires int32 or int64")
    if args[9].dtype != torch.bool:
        raise ValueError("spec_valid must be bool")
    if row_logits.shape != (batch["row_mass"].numel(), n_items):
        raise ValueError("row_logits must have shape (item_rows, n_items)")
    row_c, row_n = (batch.get("row_c"), batch.get("row_n")) if n_items == ITEMS_V10 else (None, None)
    if n_items == ITEMS_V10 and precomputed_match is None:
        if row_c is None or row_n is None:
            raise ValueError("match_likelihood with n_items=64 requires batch['row_c'] and batch['row_n']")
        if any(
            x.dtype not in (torch.int32, torch.int64) or x.shape != (R,) or not x.is_contiguous()
            or x.requires_grad or x.device != row_logits.device
            for x in (row_c, row_n)
        ):
            raise ValueError("row_c and row_n must be constant contiguous (item_rows,) int32/int64 CUDA tensors")
    if t.shape != (batch["peak_mz"].numel() if per_peak else batch["spec_valid"].numel(),):
        raise ValueError("noise gate shape disagrees with per_peak")
    if log_extra is not None:
        if log_extra.shape != (S,) or log_extra.dtype != torch.float32 or log_extra.device != row_logits.device:
            raise ValueError("log_extra must be a (spectra,) float32 tensor on the logits' device")
        log_extra = log_extra.contiguous()
    transpose = torch.is_grad_enabled() and (
        any(args[i].requires_grad for i in (0, 1, 17, 18, 19)) or (log_extra is not None and log_extra.requires_grad)
    )
    if precomputed_match is not None:
        if not (isinstance(precomputed_match, tuple) and len(precomputed_match) == 6):
            raise ValueError("CUDA precomputed_match must be the 6-tuple returned by compact_match")
        iv, ep, ei, dm, mz, info = precomputed_match
        if (
            iv.shape != (R,)
            or iv.dtype != torch.int64
            or ep.shape != (edges,)
            or ei.shape != (edges,)
            or dm.shape != (edges,)
            or mz.shape != (edges,)
            or any(
                x.device != row_logits.device or not x.is_contiguous()
                for x in (iv, ep, ei, dm, mz)
            )
        ):
            raise ValueError("precomputed_match tensors disagree with batch (R, edges, device, contiguity)")
    else:
        iv, ep, ei, dm, mz, info = _compact_op(
            batch["row_mass"],
            batch["row_h"],
            batch["row_o"],
            batch["row_spec"],
            batch["spec_charge"],
            batch["spec_carrier_mass"],
            batch["spec_carrier_h"],
            batch["spec_pmz"],
            batch["spec_valid"],
            batch["peak_spec"],
            batch["peak_mz"],
            edges,
            hits,
            shift,
            cols,
            n_items,
            row_c,
            row_n,
        )
    out, _, signal, *_ = _edge_op(
        row_logits,
        t,
        iv,
        batch["row_spec"],
        batch["peak_spec"],
        batch["peak_w"],
        batch["domain_id"],
        batch["mode"],
        batch["log_range"],
        ep,
        ei,
        dm,
        mz,
        offset_ppm,
        log_sigma_ppm,
        log_sigma_abs,
        batch["spec_valid"],
        log_extra,
        per_peak,
        transpose,
        peak_signal,
    )
    res = {
        "spec_ll": out[:, 0],
        "explained": out[:, 1],
        "noise_gate": t.detach(),
        "edges": info[0],
        "edge_overflow": info[1],
        "hit_overflow": info[2],
    }
    if peak_signal:
        res["peak_signal"] = signal
    if edge_table:
        res |= {"item_valid": iv, "e_peak": ep, "e_item": ei, "e_dmz": dm, "e_mz": mz}
    return res


@tr.jit(do_not_specialize=("R", "S"))
def _edge_normalizer(
    L, IV, RP, EXTRA, Z, R, S, B: tl.constexpr, HAS_EXTRA: tl.constexpr,
    N_ITEMS_C: tl.constexpr,
):
    s = tl.program_id(0)
    if s == S - 1:
        z = tl.load(L + (R - 1) * N_ITEMS_C)
        tl.store(Z + s, tl.where(z == -float("inf"), 0.0, z))
    else:
        start, end = tl.load(RP + s), tl.load(RP + s + 1)
        r = tl.arange(0, B)[:, None]
        j = tl.arange(0, 64)[None, :]
        top, total = tl.full((), -float("inf"), tl.float32), tl.full((), 0.0, tl.float32)
        for off in range(start, end, B):
            rr = off + r
            bits = tl.load(IV + rr, rr < end, other=0).to(tl.uint64, bitcast=True)
            ok = (((bits >> j.to(tl.uint64)) & 1) != 0) & (j < N_ITEMS_C)
            x = tl.load(L + rr * N_ITEMS_C + j, (rr < end) & (j < N_ITEMS_C), other=-float("inf"))
            x = tl.where(ok, x, -float("inf"))
            mx = tl.maximum(top, tl.max(tl.max(x, 1), 0))
            safe = tl.where(mx == -float("inf"), 0.0, mx)
            total = total * tl.exp(top - safe) + tl.sum(tl.sum(tl.exp(x - safe), 1), 0)
            top = mx
        z = top + tl.log(total)
        if HAS_EXTRA:
            e = tl.load(EXTRA + s)
            mx = tl.maximum(z, e)
            safe = tl.where(mx == -float("inf"), 0.0, mx)
            z = safe + tl.log(tl.exp(z - safe) + tl.exp(e - safe))
        tl.store(Z + s, tl.where(z == -float("inf"), 0.0, z))


@tr.jit(do_not_specialize=("E", "Q"))
def _edge_ranges(EP, PTR, E, Q, B: tl.constexpr):
    q = tl.program_id(0) * B + tl.arange(0, B)
    pos = _bounds(EP, q, tl.full((B,), 0, tl.int32), tl.zeros((B,), tl.int32) + E, False)
    tl.store(PTR + q, pos, q <= Q)


@tr.jit
def gaussian_log_density(error, variance):
    return -0.5 * error * error / variance - 0.5 * tl.log(TWO_PI * variance)


@tr.jit
def _edge_density(L, EI, DM, MZ, OFFSET, LP, LA, idx, mask, s, dom, mode, z, ABS_DOMAIN: tl.constexpr):
    item = tl.load(EI + idx, mask, other=0)
    dm, mz = tl.load(DM + idx, mask, other=0.0), tl.load(MZ + idx, mask, other=100.0)
    offset = tl.load(OFFSET + dom * 2 + mode)
    sp, sa = tl.exp(tl.load(LP + dom)), tl.exp(tl.load(LA + dom) if ABS_DOMAIN else tl.load(LA))
    d = dm - offset * mz * 1.0e-6
    pp = sp * mz * 1.0e-6
    vp, va = pp * pp, sa * sa
    var = vp + va
    gauss = gaussian_log_density(d, var)
    x = tl.load(L + item, mask, other=-float("inf")) - z + gauss
    return x, d / var * mz * 1.0e-6, (d * d / var - 1.0) * vp / var, (d * d / var - 1.0) * va / var


@tr.jit(do_not_specialize=("S",))
def _edge_peaks(
    L,
    T,
    PS,
    W,
    DOM,
    MODE,
    LR,
    EI,
    DM,
    MZ,
    OFFSET,
    LP,
    LA,
    SV,
    PTR,
    Z,
    U,
    OUT,
    S,
    PER_PEAK: tl.constexpr,
    ABS_DOMAIN: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int32)
    real = tl.load(SV + s).to(tl.int1) & (s < S - 1)
    if real:
        start, end = tl.load(PTR + p), tl.load(PTR + p + 1)
        dom, mode = tl.load(DOM + s), tl.load(MODE + s)
        z = tl.load(Z + s)
        lane = tl.arange(0, B)
        top, total = tl.full((), -float("inf"), tl.float32), tl.full((), 0.0, tl.float32)
        for off in range(start, end, B):
            idx = off + lane
            x, _, _, _ = _edge_density(L, EI, DM, MZ, OFFSET, LP, LA, idx, idx < end, s, dom, mode, z, ABS_DOMAIN)
            mx = tl.maximum(top, tl.max(x, 0))
            safe = tl.where(mx == -float("inf"), 0.0, mx)
            total = total * tl.exp(top - safe) + tl.sum(tl.exp(x - safe), 0)
            top = mx
        u = top + tl.log(total)
        t, w = tl.load(T + (p if PER_PEAK else s)), tl.load(W + p)
        signal, noise = u + _logsigmoid(-t), _logsigmoid(t) - tl.load(LR + s)
        mx = tl.maximum(signal, noise)
        ll = mx + tl.log(tl.exp(signal - mx) + tl.exp(noise - mx))
        resp = 1.0 / (1.0 + tl.exp(noise - signal))
        tl.store(U + p, u)
        tl.store(OUT + p * 2, w * ll)
        tl.store(OUT + p * 2 + 1, w * resp)
    else:
        tl.store(U + p, -float("inf"))
        tl.store(OUT + p * 2, 0.0)
        tl.store(OUT + p * 2 + 1, 0.0)


@tr.jit(do_not_specialize=("S",))
def _edge_peak_backward(
    L,
    T,
    PS,
    W,
    DOM,
    MODE,
    LR,
    EI,
    DM,
    MZ,
    OFFSET,
    LP,
    LA,
    SV,
    PTR,
    Z,
    U,
    GRAD,
    DU,
    DE,
    PART,
    DT,
    S,
    PER_PEAK: tl.constexpr,
    ABS_DOMAIN: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    READ_SIGNAL: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int32)
    real = tl.load(SV + s).to(tl.int1) & (s < S - 1)
    if real:
        start, end = tl.load(PTR + p), tl.load(PTR + p + 1)
        dom, mode = tl.load(DOM + s), tl.load(MODE + s)
        z, u = tl.load(Z + s), tl.load(U + p)
        t, w = tl.load(T + (p if PER_PEAK else s)), tl.load(W + p)
        gll, gex = tl.load(GRAD + s * G0), tl.load(GRAD + s * G0 + G1)
        signal, noise = u + _logsigmoid(-t), _logsigmoid(t) - tl.load(LR + s)
        resp = 1.0 / (1.0 + tl.exp(noise - signal))
        a = w * (gll * resp + gex * resp * (1.0 - resp))
        if READ_SIGNAL:
            a += tl.load(DU + p, u != -float("inf"), 0.0)
        dt = w * (gll * (1.0 - resp - 1.0 / (1.0 + tl.exp(-t))) - gex * resp * (1.0 - resp))
        lane = tl.arange(0, B)
        so, sp, sa = tl.zeros((B,), tl.float32), tl.zeros((B,), tl.float32), tl.zeros((B,), tl.float32)
        for off in range(start, end, B):
            idx, mask = off + lane, off + lane < end
            x, go, gp, ga = _edge_density(L, EI, DM, MZ, OFFSET, LP, LA, idx, mask, s, dom, mode, z, ABS_DOMAIN)
            de = tl.where(mask & (u != -float("inf")), a * tl.exp(x - u), 0.0)
            tl.store(DE + idx, de, mask)
            so += de * tl.where(mask, go, 0.0)
            sp += de * tl.where(mask, gp, 0.0)
            sa += de * tl.where(mask, ga, 0.0)
        tl.store(PART + p * 4, a)
        tl.store(PART + p * 4 + 1, tl.sum(so, 0))
        tl.store(PART + p * 4 + 2, tl.sum(sp, 0))
        tl.store(PART + p * 4 + 3, tl.sum(sa, 0))
        tl.store(DT + p, dt)
    else:
        tl.store(DT + p, 0.0)
        tl.store(PART + p * 4 + tl.arange(0, 4), tl.full((4,), 0.0, tl.float32))


@tr.jit(do_not_specialize=("R", "S"))
def _edge_row_backward(
    L, IV, RS, Z, SUM, KEYS, ORDER, PTR, DE, DL, R, S, B: tl.constexpr,
    N_ITEMS_C: tl.constexpr,
):
    r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
    j = tl.arange(0, 64)[None, :]
    s = tl.load(RS + r, r < R, other=S - 1).to(tl.int32)
    real = (r < R) & (s < S - 1)
    bits = tl.load(IV + r, r < R, other=0).to(tl.uint64, bitcast=True)
    valid = real & (((bits >> j.to(tl.uint64)) & 1) != 0) & (j < N_ITEMS_C)
    start = tl.load(PTR + r, r < R, other=0)
    end = tl.load(PTR + r + 1, r < R, other=0)
    end = tl.where(real, end, start)
    degree = tl.max(tl.max(end - start, 1), 0)
    acc = tl.zeros((B, 64), tl.float32)
    for k in range(degree):
        pos = start + k
        mask = pos < end
        key = tl.load(KEYS + pos, mask, other=0)
        edge = tl.load(ORDER + pos, mask, other=0)
        de = tl.load(DE + edge, mask, other=0.0)
        acc += tl.where(mask & (j == key % N_ITEMS_C), de, 0.0)
    x = tl.load(L + r * N_ITEMS_C + j, (r < R) & (j < N_ITEMS_C), other=-float("inf"))
    z, a = tl.load(Z + s), tl.load(SUM + s * 4)
    dl = acc - tl.exp(x - z) * a
    tl.store(DL + r * N_ITEMS_C + j, tl.where(valid, dl, 0.0), (r < R) & (j < N_ITEMS_C))


@triton_op("casmi::edge_likelihood", mutates_args={})
def _edge_op(
    logits: torch.Tensor,
    t: torch.Tensor,
    iv: torch.Tensor,
    rs: torch.Tensor,
    ps: torch.Tensor,
    w: torch.Tensor,
    dom: torch.Tensor,
    mode: torch.Tensor,
    lr: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    mz: torch.Tensor,
    offset: torch.Tensor,
    lp: torch.Tensor,
    la: torch.Tensor,
    sv: torch.Tensor,
    extra: torch.Tensor | None,
    per_peak: bool,
    transpose: bool,
    peak_signal: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    R, n_items = logits.shape[0], logits.shape[1]
    Q, S, E = ps.numel(), sv.numel(), ep.numel()
    rp = torch.empty(S + 1, device=logits.device, dtype=torch.int32)
    pp = torch.empty_like(rp)
    ptr = torch.empty(Q + 1, device=logits.device, dtype=torch.int32)
    z, u = logits.new_empty(S), logits.new_empty(Q)
    peaks, summed = logits.new_empty((Q, 2)), logits.new_empty((S, 2))
    wrap_triton(_ranges)[(tr.cdiv(S + 1, 128),)](rs, ps, rp, pp, R, Q, S, 128)
    wrap_triton(_edge_ranges)[(tr.cdiv(Q + 1, 128),)](ep, ptr, E, Q, 128)
    wrap_triton(_edge_normalizer)[(S,)](
        logits, iv, rp, logits if extra is None else extra, z, R, S, 16, extra is not None, n_items
    )
    wrap_triton(_edge_peaks)[(Q,)](
        logits,
        t,
        ps,
        w,
        dom,
        mode,
        lr,
        ei,
        dm,
        mz,
        offset,
        lp,
        la,
        sv,
        ptr,
        z,
        u,
        peaks,
        S,
        per_peak,
        la.ndim == 1,
        32,
        num_warps=1,
        enable_fp_fusion=False,
    )
    wrap_triton(_sum_segments)[(S,)](peaks, pp, summed, 2, 2, 128)
    if transpose:
        keys, order = torch.sort(ei, stable=True)
        boundaries = torch.arange(R + 1, device=logits.device, dtype=torch.int32) * n_items
        rowptr = torch.searchsorted(keys, boundaries, out_int32=True)
    else:
        keys = torch.empty(0, device=logits.device, dtype=torch.int32)
        order = torch.empty(0, device=logits.device, dtype=torch.int64)
        rowptr = torch.empty(0, device=logits.device, dtype=torch.int32)
    return summed, z, u, rp, pp, ptr, keys, order, rowptr


def _edge_setup(ctx, inputs, output):
    *geometry_and_parameters, extra, ctx.per_peak, transpose, peak_signal = inputs
    if not transpose:
        raise RuntimeError("edge likelihood autograd requires a transpose")
    ctx.save_for_backward(*geometry_and_parameters, *output[1:], extra)
    nondiff = (output[1], *output[3:]) if peak_signal else output[1:]
    ctx.mark_non_differentiable(*nondiff)
    ctx.set_materialize_grads(False)


@triton_op("casmi::edge_likelihood_backward", mutates_args={})
def _edge_backward_op(
    logits: torch.Tensor,
    t: torch.Tensor,
    iv: torch.Tensor,
    rs: torch.Tensor,
    ps: torch.Tensor,
    w: torch.Tensor,
    dom: torch.Tensor,
    mode: torch.Tensor,
    lr: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    mz: torch.Tensor,
    offset: torch.Tensor,
    lp: torch.Tensor,
    la: torch.Tensor,
    sv: torch.Tensor,
    z: torch.Tensor,
    u: torch.Tensor,
    rp: torch.Tensor,
    pp: torch.Tensor,
    ptr: torch.Tensor,
    keys: torch.Tensor,
    order: torch.Tensor,
    rowptr: torch.Tensor,
    grad: torch.Tensor,
    grad_signal: torch.Tensor | None,
    per_peak: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, Q, S, D = logits.shape[0], ps.numel(), sv.numel(), lp.numel()
    de = torch.empty_like(dm)
    part, sums = logits.new_empty((Q, 4)), logits.new_empty((S, 4))
    dtp = torch.empty_like(w)
    dl, do, dp, da = (
        torch.empty_like(logits),
        torch.empty_like(offset),
        torch.empty_like(lp),
        torch.empty_like(la),
    )
    wrap_triton(_edge_peak_backward)[(Q,)](
        logits,
        t,
        ps,
        w,
        dom,
        mode,
        lr,
        ei,
        dm,
        mz,
        offset,
        lp,
        la,
        sv,
        ptr,
        z,
        u,
        grad,
        grad if grad_signal is None else grad_signal,
        de,
        part,
        dtp,
        S,
        per_peak,
        la.ndim == 1,
        grad.stride(0),
        grad.stride(1),
        grad_signal is not None,
        32,
        num_warps=1,
        enable_fp_fusion=False,
    )
    wrap_triton(_sum_segments)[(S,)](part, pp, sums, 4, 4, 128)
    wrap_triton(_edge_row_backward)[(tr.cdiv(R, 16),)](
        logits, iv, rs, z, sums, keys, order, rowptr, de, dl, R, S, 16, logits.shape[1]
    )
    abs_domain = la.ndim == 1
    wrap_triton(_parameter_backward)[(D * 4 if abs_domain else D * 3 + 1,)](
        sums, dom, mode, do, dp, da, S, D, 256, abs_domain
    )
    if per_peak:
        dt = dtp
    else:
        dt = torch.empty_like(t)
        wrap_triton(_sum_segments)[(S,)](dtp, pp, dt, 1, 1, 128)
    return dl, dt, do, dp, da, sums


def _edge_backward(ctx, grad, _dz, grad_signal, *_):
    if grad is None and grad_signal is None:
        return (None,) * 21
    *state, extra = ctx.saved_tensors
    if grad is None:
        grad = state[0].new_zeros((state[16].numel(), 2))
    else:
        grad = grad.contiguous()
    if grad_signal is not None:
        grad_signal = grad_signal.contiguous()
    dl, dt, do, dp, da, sums = _edge_backward_op(*state, grad, grad_signal, ctx.per_peak)
    dx = None
    if extra is not None and ctx.needs_input_grad[17]:
        z = state[17]
        real = torch.arange(z.numel(), device=z.device) < z.numel() - 1
        dx = torch.where(real, -torch.exp(extra - z) * sums[:, 0], 0.0)
    return dl, dt, *([None] * 11), do, dp, da, None, dx, None, None, None


_edge_op.register_autograd(_edge_backward, setup_context=_edge_setup)


@tr.jit(do_not_specialize=("R", "S"))
def _match_ranges(RS, RP, R, S, B: tl.constexpr):
    s = tl.program_id(0) * B + tl.arange(0, B)
    r = _bounds(RS, s, tl.full((B,), 0, tl.int32), tl.zeros((B,), tl.int32) + R, False)
    tl.store(RP + s, r, s <= S)


@tr.jit(do_not_specialize=("R", "S"))
def _match_keys_bits(
    M,
    H,
    OXYGEN,
    CARBON,
    NITROGEN,
    RS,
    CHARGE,
    CARRIER,
    CH,
    PMZ,
    SV,
    SHIFT,
    COLS,
    KEY,
    IV,
    R,
    S,
    B: tl.constexpr,
    HAS_SHIFT: tl.constexpr,
    N_ITEMS_C: tl.constexpr,
    APROTIC_CARRIER_NL: tl.constexpr = False,
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    s = tl.load(RS + r, r < R, other=S - 1).to(tl.int32)
    real = (r < R) & (s < S - 1) & tl.load(SV + s).to(tl.int1)
    bits = tl.full((B,), 0, tl.uint64)
    if tl.sum(real.to(tl.int32), 0) > 0:
        mass = tl.load(M + r, real, other=0.0)
        h, o = tl.load(H + r, real, other=0), tl.load(OXYGEN + r, real, other=0)
        if N_ITEMS_C > 42:
            carbon = tl.load(CARBON + r, real, other=0)
            nitrogen = tl.load(NITROGEN + r, real, other=0)
        c, ca, ch, pmz = tl.load(CHARGE + s), tl.load(CARRIER + s), tl.load(CH + s), tl.load(PMZ + s)
        if HAS_SHIFT:
            shift = tl.load(SHIFT + r, real, other=0.0)
            cols = tl.load(COLS + r, real, other=-1).to(tl.int32)
        for j in tl.static_range(N_ITEMS_C):
            item = tl.full((), j, tl.int32)
            if j < 42:
                ion, dh = _mass(mass, item, c, ca, ch)
                if HAS_SHIFT:
                    field = cols & 3
                    plain = ((cols & 4) == 0) | ((item // 6 == 3) & (item // 2 % 3 == 0))
                    valid = (_valid(ion - shift, dh, h, o, item, ca, pmz, N_ITEMS_C) & real
                             & ((cols < 0) | (((field == 2) | (item % 2 == field)) & plain)))
                else:
                    valid = _valid(ion, dh, h, o, item, ca, pmz, N_ITEMS_C) & real
            else:
                nl_m, dc_j, dhl_j, dn_j, do_j = _nl64_params(j)
                ion, sign_i = _mass_nl64(mass, c, ca, ch, nl_m, APROTIC_CARRIER_NL)
                if HAS_SHIFT:
                    field = cols & 3
                    plain = (cols & 4) == 0
                    if APROTIC_CARRIER_NL:
                        k_nl = tl.where((c > 0) & (ca == ca) & (ca > 5.0) & (ch == 0), 1, 0)
                    else:
                        k_nl = 0
                    valid = (_valid_nl64(ion - shift, sign_i, carbon, h, nitrogen, o, pmz, dc_j, dhl_j, dn_j, do_j)
                             & real & ((cols < 0) | (((field == 2) | (field == k_nl)) & plain)))
                else:
                    valid = _valid_nl64(ion, sign_i, carbon, h, nitrogen, o, pmz, dc_j, dhl_j, dn_j, do_j) & real
            bits |= tl.where(valid, tl.full((), 1, tl.uint64) << j, 0)
            tl.store(KEY + j * R + r, ion, real)
    bits = tl.where(r == R - 1, 1, bits)
    tl.store(IV + r, bits.to(tl.int64, bitcast=True), r < R)


@tr.jit
def _window_cutoff(value, stride, UPPER: tl.constexpr):
    raw = value.to(tl.uint64, bitcast=True)
    neighbor = raw if UPPER else raw - 1
    half_bits = (neighbor & 0x7FF0000000000000) - (53 << 52)
    half = half_bits.to(tl.float64, bitcast=True)
    gap = value - stride
    cut = gap + half if UPPER else gap - half
    even = (raw & 1) == 0
    inclusive = even if UPPER else ~even
    safe = (stride == 0) | ((value > 0) & (value < float("inf")) & (tl.abs(gap) <= stride * 0.125))
    cut = tl.where(stride == 0, value, cut)
    inclusive = tl.where(stride == 0, UPPER, inclusive)
    return cut, inclusive, safe


@tr.jit(do_not_specialize=("Q", "S"))
def _match_peak_windows(PS, MZ, SV, WINDOWS, FLAGS, Q, S, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    s = tl.load(PS + p, p < Q, other=S - 1).to(tl.int32)
    real = (p < Q) & (s < S - 1) & tl.load(SV + s).to(tl.int1)
    mz = tl.load(MZ + p, real, other=0.0)
    w = tl.maximum(TOL_PPM * 1.0e-6 * mz, tl.full((), TOL_ABS, tl.float64))
    stride = s.to(tl.float64) * 16384.0
    target = stride + mz
    lower, upper = target - w - 1.0e-6, target + w + 1.0e-6
    lc, li, ls = _window_cutoff(lower, stride, False)
    uc, ui, us = _window_cutoff(upper, stride, True)
    tl.store(WINDOWS + p, mz - w, real)
    tl.store(WINDOWS + Q + p, mz + w, real)
    tl.store(WINDOWS + 2 * Q + p, lower, real)
    tl.store(WINDOWS + 3 * Q + p, upper, real)
    tl.store(WINDOWS + 4 * Q + p, lc, real)
    tl.store(WINDOWS + 5 * Q + p, uc, real)
    flags = (
        real.to(tl.uint8) | ((ls & us).to(tl.uint8) << 1) | (li.to(tl.uint8) << 2) | (ui.to(tl.uint8) << 3)
    )
    tl.store(FLAGS + p, flags, p < Q)


@tr.jit
def _window_compare(key, bound, stride, cut, inclusive, FAST: tl.constexpr, UPPER: tl.constexpr):
    if FAST:
        return (key < cut) | ((key == cut) & inclusive)
    elif UPPER:
        return stride + key <= bound
    else:
        return stride + key < bound


@tr.jit
def _match_column_window(
    KEY,
    IV,
    start,
    end,
    raw_lower,
    raw_upper,
    lower,
    upper,
    stride,
    lc,
    uc,
    li,
    ui,
    real,
    j,
    R,
    HIT: tl.constexpr,
    BH: tl.constexpr,
    B: tl.constexpr,
    FAST: tl.constexpr,
):
    lo, hi = start, end
    remaining = tl.max(tl.where(real, end - start, 0), 0)
    while remaining > 0:
        active = real & (lo < hi)
        mid = (lo + hi) // 2
        key = tl.load(KEY + j * R + mid, active, other=float("inf"))
        go = _window_compare(key, lower, stride, lc, li, FAST, False)
        lo = tl.where(active & go, mid + 1, lo)
        hi = tl.where(active & ~go, mid, hi)
        remaining //= 2
    first = tl.load(KEY + j * R + lo, real & (lo < end), other=float("inf"))
    nonempty = real & (lo < end) & _window_compare(first, upper, stride, uc, ui, FAST, True)
    h = tl.arange(0, BH)
    r = lo[:, None] + h[None, :]
    candidate = nonempty[:, None] & (r < end[:, None]) & (h[None, :] < HIT)
    key = tl.load(KEY + j * R + r, candidate, other=float("inf"))
    inside = candidate & _window_compare(
        key, upper[:, None], stride[:, None], uc[:, None], ui[:, None], FAST, True
    )
    valid = tl.load(IV + r, inside, other=0).to(tl.uint64, bitcast=True)
    ok = inside & (((valid >> j.to(tl.uint64)) & 1) != 0) & (key >= raw_lower[:, None]) & (key <= raw_upper[:, None])
    bits = tl.sum(tl.where(ok, tl.full((), 1, tl.uint32) << h[None, :], 0), 1)
    extra = tl.load(KEY + j * R + lo + HIT, nonempty & (lo + HIT < end), other=float("inf"))
    over = nonempty & (lo + HIT < end) & _window_compare(extra, upper, stride, uc, ui, FAST, True)
    return lo, bits, over


@tr.jit(do_not_specialize=("R", "Q", "S"))
def _match_column_counts(
    KEY,
    IV,
    RP,
    PS,
    WINDOWS,
    FLAGS,
    LO,
    BITS,
    R,
    Q,
    S,
    HIT: tl.constexpr,
    BH: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1)
    flags = tl.load(FLAGS + p, p < Q, other=0)
    real = (flags & 1) != 0
    lo = tl.full((B,), 0, tl.int32)
    bits = tl.full((B,), 0, tl.uint32)
    over = tl.full((B,), False, tl.int1)
    if tl.sum(real.to(tl.int32), 0) > 0:
        s = tl.load(PS + p, p < Q, other=S - 1).to(tl.int32)
        start, end = tl.load(RP + s), tl.load(RP + s + 1)
        raw_lower = tl.load(WINDOWS + p, real, other=0.0)
        raw_upper = tl.load(WINDOWS + Q + p, real, other=0.0)
        lc = tl.load(WINDOWS + 4 * Q + p, real, other=0.0)
        uc = tl.load(WINDOWS + 5 * Q + p, real, other=0.0)
        li, ui = (flags & 4) != 0, (flags & 8) != 0
        if tl.sum((real & ((flags & 2) == 0)).to(tl.int32), 0) == 0:
            lo, bits, over = _match_column_window(
                KEY,
                IV,
                start,
                end,
                raw_lower,
                raw_upper,
                lc,
                uc,
                tl.full((B,), 0.0, tl.float64),
                lc,
                uc,
                li,
                ui,
                real,
                j,
                R,
                HIT,
                BH,
                B,
                True,
            )
        else:
            lower = tl.load(WINDOWS + 2 * Q + p, real, other=0.0)
            upper = tl.load(WINDOWS + 3 * Q + p, real, other=0.0)
            stride = s.to(tl.float64) * 16384.0
            lo, bits, over = _match_column_window(
                KEY,
                IV,
                start,
                end,
                raw_lower,
                raw_upper,
                lower,
                upper,
                stride,
                lc,
                uc,
                li,
                ui,
                real,
                j,
                R,
                HIT,
                BH,
                B,
                False,
            )
    if HIT < 32:
        tl.store(LO + j * Q + p, lo, (p < Q) & (bits != 0))
        bits |= over.to(tl.uint32) << HIT
    else:
        lo = lo | tl.where(over, 0x80000000, 0).to(tl.int32)
        tl.store(LO + j * Q + p, lo, p < Q)
    tl.store(BITS + j * Q + p, bits, p < Q)


@tr.jit(do_not_specialize=("Q",))
def _match_column_reduce(LO, BITS, COUNT, Q, HIT: tl.constexpr, B: tl.constexpr, N_ITEMS_C: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)[None, :]
    j = tl.arange(0, ITEM_TILE)[:, None]
    mask = (p < Q) & (j < N_ITEMS_C)
    bits = tl.load(BITS + j * Q + p, mask, other=0).to(tl.uint32)
    if HIT < 32:
        over = bits >> HIT
        bits &= tl.full((), (1 << HIT) - 1, tl.uint32)
    else:
        lo = tl.load(LO + j * Q + p, mask, other=0)
        over = (lo < 0).to(tl.uint32)
    x = bits - ((bits >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    n = ((((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24).to(tl.int32)
    count = tl.sum(n, 0)
    over = tl.sum(over.to(tl.int32), 0)
    pp = tl.reshape(p, (B,))
    tl.store(COUNT + pp * 2, count, pp < Q)
    tl.store(COUNT + pp * 2 + 1, over, pp < Q)


@tr.jit(do_not_specialize=("R", "Q", "E"))
def _match_column_emit(
    KEY,
    MZ,
    LO,
    BITS,
    COUNT,
    ENDS,
    EP,
    EI,
    DM,
    EMZ,
    R,
    Q,
    E,
    HIT: tl.constexpr,
    BH: tl.constexpr,
    BP: tl.constexpr,
    N_ITEMS_C: tl.constexpr,
):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    n = tl.load(COUNT + p * 2, p < Q, other=0)
    if tl.sum(n, 0) > 0:
        j, h = tl.arange(0, ITEM_TILE), tl.arange(0, BH)
        mask = (p[:, None] < Q) & (n[:, None] > 0) & (j[None, :] < N_ITEMS_C)
        bits = tl.load(BITS + j[None, :] * Q + p[:, None], mask, other=0).to(tl.uint32)
        payload = bits & tl.full((), (1 << HIT) - 1, tl.uint32)
        lo = tl.load(LO + j[None, :] * Q + p[:, None], mask & (payload != 0), other=0) & 0x7FFFFFFF
        ok = (
            (j[None, :, None] < N_ITEMS_C)
            & (h[None, None, :] < HIT)
            & (((bits[:, :, None] >> h[None, None, :]) & 1) != 0)
        )
        rank = tl.reshape(
            tl.cumsum(tl.reshape(ok.to(tl.int32), (BP, ITEM_TILE * BH)), 1) - 1, (BP, ITEM_TILE, BH)
        )
        pos = tl.load(ENDS + p, p < Q, other=0)[:, None, None] - n[:, None, None] + rank
        keep = ok & (pos < E)
        r = lo[:, :, None] + h[None, None, :]
        ion = tl.load(KEY + j[None, :, None] * R + r, keep, other=0.0)
        mz = tl.load(MZ + p, p < Q, other=0.0)[:, None, None]
        tl.store(EP + pos, p[:, None, None], keep)
        tl.store(EI + pos, r * N_ITEMS_C + j[None, :, None], keep)
        tl.store(DM + pos, (mz - ion).to(tl.float32), keep)
        tl.store(EMZ + pos, mz.to(tl.float32), keep)


@triton_op("casmi::compact_match", mutates_args={})
def _compact_op(
    mass: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    rs: torch.Tensor,
    charge: torch.Tensor,
    carrier: torch.Tensor,
    ch: torch.Tensor,
    pmz: torch.Tensor,
    sv: torch.Tensor,
    ps: torch.Tensor,
    mz: torch.Tensor,
    edges: int,
    hits: int,
    shift: torch.Tensor | None = None,
    cols: torch.Tensor | None = None,
    n_items: int = ITEMS,
    c: torch.Tensor | None = None,
    n: torch.Tensor | None = None,
    aprotic_carrier_nl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if n_items not in (ITEMS_V8, ITEMS_V10):
        raise ValueError(f"Unsupported n_items={n_items}; expected {ITEMS_V8} or {ITEMS_V10}")
    if n_items > ITEMS_V8 and (c is None or n is None):
        raise ValueError("_compact_op with n_items=64 requires row_c (c) and row_n (n)")
    R, Q, S = mass.numel(), mz.numel(), sv.numel()
    dev = mass.device
    key = torch.empty((n_items, R), device=dev, dtype=torch.float64)
    iv = torch.empty(R, device=dev, dtype=torch.int64)
    rp = torch.empty(S + 1, device=dev, dtype=torch.int32)
    lo = torch.empty((n_items, Q), device=dev, dtype=torch.int32)
    bits = torch.empty_like(lo)
    windows = torch.empty((6, Q), device=dev, dtype=torch.float64)
    flags = torch.empty(Q, device=dev, dtype=torch.uint8)
    count = torch.empty((Q, 2), device=dev, dtype=torch.int32)
    ep = torch.full((edges,), Q - 1, device=dev, dtype=torch.int32)
    ei = torch.full((edges,), (R - 1) * n_items, device=dev, dtype=torch.int32)
    dm = torch.zeros(edges, device=dev, dtype=torch.float32)
    emz = torch.full((edges,), 100.0, device=dev, dtype=torch.float32)
    wrap_triton(_match_ranges)[(tr.cdiv(S + 1, 128),)](rs, rp, R, S, 128)
    wrap_triton(_match_keys_bits)[(tr.cdiv(R, 128),)](
        mass,
        h,
        o,
        h if c is None else c,
        h if n is None else n,
        rs,
        charge,
        carrier,
        ch,
        pmz,
        sv,
        mass if shift is None else shift,
        mass if cols is None else cols,
        key,
        iv,
        R,
        S,
        128,
        shift is not None,
        n_items,
        aprotic_carrier_nl,
        num_warps=4,
        enable_fp_fusion=False,
    )
    wrap_triton(_match_peak_windows)[(tr.cdiv(Q, 256),)](
        ps, mz, sv, windows, flags, Q, S, 256, enable_fp_fusion=False
    )
    wrap_triton(_match_column_counts)[(tr.cdiv(Q, 128), n_items)](
        key,
        iv,
        rp,
        ps,
        windows,
        flags,
        lo,
        bits,
        R,
        Q,
        S,
        hits,
        tr.next_power_of_2(hits),
        128,
        num_warps=4,
        enable_fp_fusion=False,
    )
    wrap_triton(_match_column_reduce)[(tr.cdiv(Q, 32),)](lo, bits, count, Q, hits, 32, n_items, num_warps=4)
    ends = torch.cumsum(count[:, 0], 0, dtype=torch.int64)
    wrap_triton(_match_column_emit)[(tr.cdiv(Q, 2),)](
        key,
        mz,
        lo,
        bits,
        count,
        ends,
        ep,
        ei,
        dm,
        emz,
        R,
        Q,
        edges,
        hits,
        tr.next_power_of_2(hits),
        2,
        n_items,
        num_warps=2,
        enable_fp_fusion=False,
    )
    total = ends[-1].to(torch.int64)
    info = torch.stack((total, (total - edges).clamp(min=0), count[:, 1].sum(dtype=torch.int64)))
    return iv, ep, ei, dm, emz, info


@tr.jit(do_not_specialize=("S",))
def _edge_peaks_multi(
    L,
    T,
    PS,
    W,
    MODE,
    LR,
    EI,
    DM,
    MZ,
    OFFSET_G,
    LP_G,
    LA,
    SV,
    PTR,
    Z,
    U_M,
    OUT_M,
    S,
    M: tl.constexpr,
    PER_PEAK: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int32)
    real = tl.load(SV + s).to(tl.int1) & (s < S - 1)
    if real:
        start, end = tl.load(PTR + p), tl.load(PTR + p + 1)
        mode = tl.load(MODE + s)
        z = tl.load(Z + s)
        t = tl.load(T + (p if PER_PEAK else s))
        w = tl.load(W + p)
        lsig_nt = _logsigmoid(-t)
        noise = _logsigmoid(t) - tl.load(LR + s)
        sa = tl.exp(tl.load(LA))
        va = sa * sa
        lane = tl.arange(0, B)
        for m in range(M):
            off_m = tl.load(OFFSET_G + m * 2 + mode)
            sp = tl.exp(tl.load(LP_G + m))
            top = tl.full((), -float("inf"), tl.float32)
            total = tl.full((), 0.0, tl.float32)
            for off in range(start, end, B):
                idx = off + lane
                mask = idx < end
                item = tl.load(EI + idx, mask, other=0)
                dm = tl.load(DM + idx, mask, other=0.0)
                mz = tl.load(MZ + idx, mask, other=100.0)
                d = dm - off_m * mz * 1.0e-6
                pp = sp * mz * 1.0e-6
                var = pp * pp + va
                gauss = gaussian_log_density(d, var)
                x = tl.load(L + item, mask, other=-float("inf")) - z + gauss
                mx = tl.maximum(top, tl.max(x, 0))
                safe = tl.where(mx == -float("inf"), 0.0, mx)
                total = total * tl.exp(top - safe) + tl.sum(tl.exp(x - safe), 0)
                top = mx
            u = top + tl.log(total)
            signal = u + lsig_nt
            mx = tl.maximum(signal, noise)
            ll = mx + tl.log(tl.exp(signal - mx) + tl.exp(noise - mx))
            resp = 1.0 / (1.0 + tl.exp(noise - signal))
            tl.store(U_M + p * M + m, u)
            tl.store(OUT_M + p * (2 * M) + 2 * m, w * ll)
            tl.store(OUT_M + p * (2 * M) + 2 * m + 1, w * resp)
    else:
        for m in range(M):
            tl.store(U_M + p * M + m, -float("inf"))
            tl.store(OUT_M + p * (2 * M) + 2 * m, 0.0)
            tl.store(OUT_M + p * (2 * M) + 2 * m + 1, 0.0)


@tr.jit(do_not_specialize=("S",))
def _edge_peak_multi_backward(
    L,
    T,
    PS,
    W,
    MODE,
    LR,
    EI,
    DM,
    MZ,
    OFFSET_G,
    LP_G,
    LA,
    SV,
    PTR,
    Z,
    U_M,
    GRAD_M,
    DU_M,
    DE,
    PART_BASE,
    PART_M,
    DT,
    S,
    M: tl.constexpr,
    PER_PEAK: tl.constexpr,
    READ_SIGNAL: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int32)
    real = tl.load(SV + s).to(tl.int1) & (s < S - 1)
    if real:
        start, end = tl.load(PTR + p), tl.load(PTR + p + 1)
        mode = tl.load(MODE + s)
        z = tl.load(Z + s)
        t = tl.load(T + (p if PER_PEAK else s))
        w = tl.load(W + p)
        lsig_nt = _logsigmoid(-t)
        noise = _logsigmoid(t) - tl.load(LR + s)
        sig_t = 1.0 / (1.0 + tl.exp(-t))
        sa = tl.exp(tl.load(LA))
        va = sa * sa
        lane = tl.arange(0, B)
        a_tot = tl.full((), 0.0, tl.float32)
        dt_tot = tl.full((), 0.0, tl.float32)
        sa_tot = tl.full((), 0.0, tl.float32)
        for m in range(M):
            off_m = tl.load(OFFSET_G + m * 2 + mode)
            sp = tl.exp(tl.load(LP_G + m))
            u = tl.load(U_M + p * M + m)
            gll = tl.load(GRAD_M + s * (2 * M) + 2 * m)
            gex = tl.load(GRAD_M + s * (2 * M) + 2 * m + 1)
            signal = u + lsig_nt
            resp = 1.0 / (1.0 + tl.exp(noise - signal))
            a = w * (gll * resp + gex * resp * (1.0 - resp))
            if READ_SIGNAL:
                a += tl.load(DU_M + p * M + m, u != -float("inf"), 0.0)
            dt = w * (gll * (1.0 - resp - sig_t) - gex * resp * (1.0 - resp))
            a_tot += a
            dt_tot += dt
            so = tl.zeros((B,), tl.float32)
            sp_acc = tl.zeros((B,), tl.float32)
            sa_acc = tl.zeros((B,), tl.float32)
            for off in range(start, end, B):
                idx = off + lane
                mask = idx < end
                item = tl.load(EI + idx, mask, other=0)
                dm = tl.load(DM + idx, mask, other=0.0)
                mz = tl.load(MZ + idx, mask, other=100.0)
                d = dm - off_m * mz * 1.0e-6
                pp = sp * mz * 1.0e-6
                vp = pp * pp
                var = vp + va
                gauss = gaussian_log_density(d, var)
                x = tl.load(L + item, mask, other=-float("inf")) - z + gauss
                de_m = tl.where(mask & (u != -float("inf")), a * tl.exp(x - u), 0.0)
                if m == 0:
                    tl.store(DE + idx, de_m, mask)
                else:
                    prev = tl.load(DE + idx, mask, other=0.0)
                    tl.store(DE + idx, prev + de_m, mask)
                go = d / var * mz * 1.0e-6
                gp = (d * d / var - 1.0) * vp / var
                ga = (d * d / var - 1.0) * va / var
                so += de_m * tl.where(mask, go, 0.0)
                sp_acc += de_m * tl.where(mask, gp, 0.0)
                sa_acc += de_m * tl.where(mask, ga, 0.0)
            sa_tot += tl.sum(sa_acc, 0)
            tl.store(PART_M + p * (2 * M) + 2 * m, tl.sum(so, 0))
            tl.store(PART_M + p * (2 * M) + 2 * m + 1, tl.sum(sp_acc, 0))
        tl.store(PART_BASE + p * 4, a_tot)
        tl.store(PART_BASE + p * 4 + 1, 0.0)
        tl.store(PART_BASE + p * 4 + 2, 0.0)
        tl.store(PART_BASE + p * 4 + 3, sa_tot)
        tl.store(DT + p, dt_tot)
    else:
        tl.store(DT + p, 0.0)
        tl.store(PART_BASE + p * 4 + tl.arange(0, 4), tl.full((4,), 0.0, tl.float32))
        for m in range(M):
            tl.store(PART_M + p * (2 * M) + 2 * m, 0.0)
            tl.store(PART_M + p * (2 * M) + 2 * m + 1, 0.0)


@triton_op("casmi::edge_likelihood_multi", mutates_args={})
def _edge_multi_op(
    logits: torch.Tensor,
    t: torch.Tensor,
    iv: torch.Tensor,
    rs: torch.Tensor,
    ps: torch.Tensor,
    w: torch.Tensor,
    mode: torch.Tensor,
    lr: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    mz: torch.Tensor,
    offset_grid: torch.Tensor,
    lp_grid: torch.Tensor,
    la: torch.Tensor,
    sv: torch.Tensor,
    per_peak: bool,
    transpose: bool,
    peak_signal: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    R, n_items = logits.shape[0], logits.shape[1]
    Q, S, E = ps.numel(), sv.numel(), ep.numel()
    M = int(lp_grid.shape[0])
    rp = torch.empty(S + 1, device=logits.device, dtype=torch.int32)
    pp = torch.empty_like(rp)
    ptr = torch.empty(Q + 1, device=logits.device, dtype=torch.int32)
    z = logits.new_empty(S)
    u_m = logits.new_empty((Q, M))
    peaks_m = logits.new_empty((Q, 2 * M))
    summed_m = logits.new_empty((S, 2 * M))
    wrap_triton(_ranges)[(tr.cdiv(S + 1, 128),)](rs, ps, rp, pp, R, Q, S, 128)
    wrap_triton(_edge_ranges)[(tr.cdiv(Q + 1, 128),)](ep, ptr, E, Q, 128)
    wrap_triton(_edge_normalizer)[(S,)](logits, iv, rp, logits, z, R, S, 16, False, n_items)
    wrap_triton(_edge_peaks_multi)[(Q,)](
        logits,
        t,
        ps,
        w,
        mode,
        lr,
        ei,
        dm,
        mz,
        offset_grid,
        lp_grid,
        la,
        sv,
        ptr,
        z,
        u_m,
        peaks_m,
        S,
        M,
        per_peak,
        32,
        num_warps=1,
        enable_fp_fusion=False,
    )
    bc = tr.next_power_of_2(2 * M)
    wrap_triton(_sum_segments)[(S,)](peaks_m, pp, summed_m, 2 * M, bc, 64)
    if transpose:
        keys, order = torch.sort(ei, stable=True)
        boundaries = torch.arange(R + 1, device=logits.device, dtype=torch.int32) * n_items
        rowptr = torch.searchsorted(keys, boundaries, out_int32=True)
    else:
        keys = torch.empty(0, device=logits.device, dtype=torch.int32)
        order = torch.empty(0, device=logits.device, dtype=torch.int64)
        rowptr = torch.empty(0, device=logits.device, dtype=torch.int32)
    return summed_m.view(S, M, 2), z, u_m, rp, pp, ptr, keys, order, rowptr


def _edge_multi_setup(ctx, inputs, output):
    *geometry_and_parameters, ctx.per_peak, transpose, peak_signal = inputs
    if not transpose:
        raise RuntimeError("edge multi likelihood autograd requires a transpose")
    ctx.save_for_backward(*geometry_and_parameters, *output[1:])
    nondiff = (output[1], *output[3:]) if peak_signal else output[1:]
    ctx.mark_non_differentiable(*nondiff)
    ctx.set_materialize_grads(False)


@triton_op("casmi::edge_likelihood_multi_backward", mutates_args={})
def _edge_multi_backward_op(
    logits: torch.Tensor,
    t: torch.Tensor,
    iv: torch.Tensor,
    rs: torch.Tensor,
    ps: torch.Tensor,
    w: torch.Tensor,
    mode: torch.Tensor,
    lr: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    mz: torch.Tensor,
    offset_grid: torch.Tensor,
    lp_grid: torch.Tensor,
    la: torch.Tensor,
    sv: torch.Tensor,
    z: torch.Tensor,
    u_m: torch.Tensor,
    rp: torch.Tensor,
    pp: torch.Tensor,
    ptr: torch.Tensor,
    keys: torch.Tensor,
    order: torch.Tensor,
    rowptr: torch.Tensor,
    grad_m: torch.Tensor,
    grad_signal_m: torch.Tensor | None,
    per_peak: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, Q, S = logits.shape[0], ps.numel(), sv.numel()
    M = int(lp_grid.shape[0])
    de = torch.zeros_like(dm)
    part_base = logits.new_empty((Q, 4))
    sums_base = logits.new_empty((S, 4))
    part_m = logits.new_empty((Q, 2 * M))
    sums_m = logits.new_empty((S, 2 * M))
    dtp = torch.empty_like(w)
    dl = torch.empty_like(logits)
    grad_flat = grad_m.reshape(S, 2 * M).contiguous()
    du_flat = grad_flat if grad_signal_m is None else grad_signal_m.reshape(Q, M).contiguous()
    wrap_triton(_edge_peak_multi_backward)[(Q,)](
        logits,
        t,
        ps,
        w,
        mode,
        lr,
        ei,
        dm,
        mz,
        offset_grid,
        lp_grid,
        la,
        sv,
        ptr,
        z,
        u_m,
        grad_flat,
        du_flat,
        de,
        part_base,
        part_m,
        dtp,
        S,
        M,
        per_peak,
        grad_signal_m is not None,
        32,
        num_warps=1,
        enable_fp_fusion=False,
    )
    wrap_triton(_sum_segments)[(S,)](part_base, pp, sums_base, 4, 4, 128)
    bc = tr.next_power_of_2(2 * M)
    wrap_triton(_sum_segments)[(S,)](part_m, pp, sums_m, 2 * M, bc, 64)
    wrap_triton(_edge_row_backward)[(tr.cdiv(R, 16),)](
        logits, iv, rs, z, sums_base, keys, order, rowptr, de, dl, R, S, 16, logits.shape[1]
    )
    valid_s = sv.bool() & (torch.arange(S, device=logits.device) < S - 1)
    sm_v = sums_m.view(S, M, 2) * valid_s[:, None, None].float()
    m0 = (mode == 0).float()[:, None]
    m1 = (mode == 1).float()[:, None]
    do_grid = torch.stack(((sm_v[:, :, 0] * m0).sum(dim=0), (sm_v[:, :, 0] * m1).sum(dim=0)), dim=-1)
    dp_grid = sm_v[:, :, 1].sum(dim=0)
    da = (sums_base[:, 3] * valid_s.float()).sum().view_as(la)
    if per_peak:
        dt = dtp
    else:
        dt = torch.empty_like(t)
        wrap_triton(_sum_segments)[(S,)](dtp, pp, dt, 1, 1, 128)
    return dl, dt, do_grid, dp_grid, da


def _edge_multi_backward(ctx, grad_m, _dz, grad_signal_m, *_):
    if grad_m is None and grad_signal_m is None:
        return (None,) * 19
    state = ctx.saved_tensors
    S = state[15].numel()
    M = int(state[13].shape[0])
    if grad_m is None:
        grad_m = state[0].new_zeros((S, M, 2))
    else:
        grad_m = grad_m.contiguous()
    if grad_signal_m is not None:
        grad_signal_m = grad_signal_m.contiguous()
    dl, dt, do_g, dp_g, da = _edge_multi_backward_op(*state, grad_m, grad_signal_m, ctx.per_peak)
    return dl, dt, *([None] * 10), do_g, dp_g, da, None, None, None, None


_edge_multi_op.register_autograd(_edge_multi_backward, setup_context=_edge_multi_setup)
