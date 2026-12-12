from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from casmi.core.chem import ELECTRON, ELEMENT_MASSES, ELEMENTS
from casmi.models.e2s.gpumatch import segments
from casmi.models.forward.data import H_SHIFTS, I_H, I_O, ITEMS, M_H, MATCH_ABS, MATCH_PPM, N_LOSS
from casmi.models.forward.isotopes import C13_DELTA, ISOTOPES
from casmi.models.forward.kinetics import (
    CENTROID_TOL,
    INST_LAYOUT,
    INST_WIDTH,
    N_ENERGIES,
    RHO_KNOTS,
    SATELLITE_MIN,
    NormaliserRows,
)
from casmi.models.forward.kinetics import merge_normaliser as merge
from casmi.models.kernels.gather import gather, segment_pool

E = len(ELEMENTS)
H_MASS = float(ELEMENT_MASSES[I_H])
N_FEAT = 4 * E + 1
PLAIN = tuple(j for j in range(ITEMS) if j // (N_LOSS * 2) - len(H_SHIFTS) // 2 == 0 and (j // 2) % N_LOSS == 0)
BLOCK_ROWS = (PLAIN[0], PLAIN[1], ITEMS + PLAIN[0], ITEMS + PLAIN[1], 2 * ITEMS)
N_TERMS = len(BLOCK_ROWS) + 9
_OFF = {}
_o = 0
for _name, _w in INST_LAYOUT:
    _OFF[_name] = _o
    _o += _w
assert INST_WIDTH == 42 and N_ENERGIES == 4 and RHO_KNOTS == 8, "the kernel's layout constants"
assert (_OFF["u1"], _OFF["log_pi"], _OFF["r"], _OFF["tau"], _OFF["tau_slope"], _OFF["precursor"]) == (0, 8, 12, 20, 28, 36)

HEAVY = tuple(e for e in range(E) if e != I_H)
NH = len(HEAVY)
FEAT_COLS = tuple(kind * E + e for e in HEAVY for kind in range(4)) + (4 * E,)
NF = len(FEAT_COLS)
NHP = 1 << (NH - 1).bit_length()
NFP = 4 * NHP
assert NHP > NH
HV_BLOCK = 128


class Tile(NamedTuple):
    bc: int
    bj: int
    warps: int
    dot: str
    dot_b: str = "ieee"


TILES = {0: Tile(32, 4, 4, "tf32x3"), 1: Tile(32, 4, 4, "tf32x3"), 2: Tile(8, 8, 4, "tf32x3"),
         3: Tile(8, 8, 4, "tf32x3")}
ROWS = 4096
GRID_PER_SM = 8


def _program_tile() -> tuple[int, int]:
    return max(t.bc for t in TILES.values()), max(t.bj for t in TILES.values())
ISO32 = np.zeros((E, 8), np.float32)
ISO32[:, :6] = ISOTOPES
_ISO_H = [float(x) for x in ISOTOPES[I_H].astype(np.float32)]
TH_R1, TH_S1, TH_R1SQ, TH_S1R1, TH_R2, TH_S2 = (tl.constexpr(x) for x in _ISO_H)
HMASS = tl.constexpr(H_MASS)
C13 = tl.constexpr(C13_DELTA)
SAT_MIN = tl.constexpr(SATELLITE_MIN)
CEN_TOL = tl.constexpr(CENTROID_TOL)
LOG_FLOOR = tl.constexpr(1e-30)
NEG = tl.constexpr(-1e30)


def full_precision(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return fn(*args, **kwargs)
    return run


CONSTANTS = ("masses", "iso", "shifts", "block_rows", "feat_cols")


def constants() -> dict[str, torch.Tensor]:
    return {"masses": torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64), "iso": torch.as_tensor(ISO32),
            "shifts": torch.as_tensor(H_SHIFTS, dtype=torch.int64),
            "block_rows": torch.as_tensor(BLOCK_ROWS, dtype=torch.int64),
            "feat_cols": torch.as_tensor(FEAT_COLS, dtype=torch.int64)}


def program_capacity(box: int, combos: int, spectra: int) -> int:
    _, bj = _program_tile()
    return 2 * (box + (bj - 1) * combos) // ROWS + spectra


class LatticeBox(NamedTuple):
    ii: torch.Tensor
    il: torch.Tensor
    ifl: torch.Tensor
    im: torch.Tensor
    imass: torch.Tensor
    mol: torch.Tensor
    hscale: torch.Tensor
    ok: torch.Tensor
    M: torch.Tensor
    stride: torch.Tensor
    ncombo: torch.Tensor
    prog: torch.Tensor
    prog_inst: torch.Tensor
    nprog: torch.Tensor
    gc: torch.Tensor
    ci: torch.Tensor
    cf: torch.Tensor
    reach: torch.Tensor
    sel: torch.Tensor
    overflow: torch.Tensor


def _radix(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heavy = torch.arange(E, device=M.device) != I_H
    fac = torch.where(heavy, M + 1, 1)
    rc = torch.flip(torch.cumprod(torch.flip(fac, [1]), 1), [1])
    stride = torch.cat([rc[:, 1:], torch.ones_like(rc[:, :1])], 1)
    return stride, rc[:, 0], M[:, I_H] + 1


def _cumoff(n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    end = torch.cumsum(n, 0)
    return end - n, end


@full_precision
def lattice_box(batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor], index: dict[str, torch.Tensor],
                tables: dict[str, torch.Tensor], mols: int, box_cap: int, combo_cap: int) -> LatticeBox:
    S = batch["spec_valid"].shape[0]
    dev = batch["spec_valid"].device
    real = batch["spec_valid"] & (torch.arange(S, device=dev) < S - 1)
    M = torch.where(real[:, None], batch["formula_vec"][batch["inst_mol_formula"]].long(), 0)
    mol = torch.where(real, v["i_mol"].long()[:S], 0)
    stride, ncombo, nh = _radix(M)
    ncombo = torch.where(real, ncombo, 0)
    box = ncombo * nh
    bc, bj = _program_tile()
    njb = (nh + bj - 1) // bj
    cpp = bc * torch.clamp(ROWS // (bc * bj * njb), min=1)
    nprog = (ncombo + cpp - 1) // cpp
    P = program_capacity(box_cap, combo_cap, S)
    fits = (_cumoff(ncombo)[1] <= combo_cap) & (_cumoff(box)[1] <= box_cap) & (_cumoff(nprog)[1] <= P)
    ok = real & (ncombo > 0) & (torch.cumprod(fits.long(), 0) > 0)
    overflow = (real & (ncombo > 0) & ~ok).sum()
    ncombo, box, nprog = (torch.where(ok, n, 0) for n in (ncombo, box, nprog))
    ioff, _ = _cumoff(ncombo)
    iboff, _ = _cumoff(box)
    pstart, pend = _cumoff(nprog)

    used = torch.zeros(mols + 1, dtype=torch.bool, device=dev).scatter_(0, torch.where(ok, mol, mols), True)[:mols]
    mM = torch.zeros(mols + 1, E, dtype=torch.long, device=dev).scatter_(
        0, torch.where(ok, mol, mols)[:, None].expand(S, E), M)[:mols]
    m_stride, m_ncombo, m_nh = _radix(mM)
    m_ncombo = torch.where(used, m_ncombo, 0)
    mboff, _ = _cumoff(m_ncombo * m_nh)

    ps, pl, pv, _ = segments(nprog, P)
    pinst = torch.where(pv, ps, S)
    c0 = pl * cpp[ps]
    c1 = torch.minimum(c0 + cpp[ps], ncombo[ps])
    prog = torch.stack([pinst, torch.where(pv, c0, 0), torch.where(pv, c1, 0)], 1).int()
    nprog_total = nprog.sum().reshape(1).int()

    pmz = batch["spec_pmz"].to(torch.float64)
    q = batch["spec_charge"].to(torch.float64)
    sign = torch.sign(q)
    ad = batch["adduct_id"].long()
    carrier = tables["carrier"][ad]
    has_t = tables["has_carrier"][ad] & real
    has_v = ~torch.isnan(batch["spec_carrier_mass"])
    tolp = torch.clamp(MATCH_PPM * 1e-6 * pmz, min=MATCH_ABS)
    pmzc = pmz.clamp(min=1.0)
    mass64 = tables["masses"]
    iso32 = tables["iso"][:, :6]
    mol_mass = (M.double() @ mass64).clamp(min=1.0)
    prec = (M.float() + tables["delta"][ad].float()).clamp(min=0) @ iso32
    noh = carrier * (torch.arange(E, device=dev) != I_H)
    scar = noh.float() @ iso32
    q3 = slice(0, 6, 2)
    ifl = torch.zeros(S, 16, device=dev)
    ifl[:, 0] = (H_MASS / pmzc).float()
    ifl[:, 1] = sign.float()
    ifl[:, 2] = carrier[:, I_H].float()
    ifl[:, 3] = has_t.float()
    ifl[:, 4:7] = prec[:, q3]
    ifl[:, 7:10] = scar[:, q3]
    ii = torch.stack([nh, ioff, pstart, pend], 1).int()
    im = torch.cat([M, stride], 1).int()
    il = torch.stack([iboff, mboff[mol]], 1)
    pf = torch.stack([pmz, pmz + tolp, q * ELECTRON, sign * M_H, torch.where(has_v, batch["spec_carrier_mass"], 0.0),
                      tolp, pmzc, torch.zeros_like(pmz)], 1)
    pi = torch.stack([nh, torch.clamp(-sign, min=0).long(),
                      torch.clamp(-batch["spec_carrier_h"].long(), min=0), has_v.long()], 1).int()

    gs, gl, gv, _ = segments(ncombo, combo_cap)
    gi = torch.where(gv, gs, S)
    gc = torch.stack([gi, gl], 1).int()
    ci, cf = lattice_combos(gi, gl, M.int(), stride.int(), carrier.float(), pf, pi, mass64, tables["iso"])

    U = batch["formula_vec"].shape[0]
    fm = index["formula_mol"].long()
    _, _, uvalid, _ = segments(v["m_formulas"].long()[:mols], U)
    f = batch["formula_vec"].long()
    fvalid = uvalid & used[fm]
    heavy = torch.arange(E, device=dev) != I_H
    fco = (f * m_stride[fm] * heavy).sum(1)
    shift = tables["shifts"]
    loss = torch.arange(N_LOSS, device=dev)
    co = fco[:, None, None] - loss[None, None, :] * m_stride[fm, I_O][:, None, None]
    uh = f[:, I_H, None, None] + shift[None, :, None] - 2 * loss[None, None, :]
    mnh = m_nh[fm][:, None, None]
    on = fvalid[:, None, None] & (loss[None, None, :] <= f[:, I_O, None, None]) & (uh >= 0) & (uh < mnh)
    ridx = torch.where(on, mboff[fm][:, None, None] + co * mnh + uh, box_cap)
    reach = torch.zeros(box_cap + 1, dtype=torch.uint8, device=dev).scatter_(0, ridx.reshape(-1), 1)
    li = index["lattice_inst"].long().clamp(max=S - 1)
    u = v["lattice"].long()
    lco = (u * stride[li] * heavy).sum(1)
    son = index["lattice_seen"] & ok[li]
    sidx = torch.where(son, iboff[li] + lco * nh[li] + u[:, I_H], box_cap)
    sel = torch.zeros(box_cap + 1, dtype=torch.uint8, device=dev).scatter_(0, sidx, 1)
    return LatticeBox(ii, il, ifl, im, mol_mass, mol, (H_MASS / mol_mass).float(), ok, M, stride, ncombo, prog,
                      pinst.long(), nprog_total, gc, ci, cf, reach, sel, overflow)


@triton.jit
def _ion(hm, j, delta, qe):
    return ((hm + j.to(tl.float64) * HMASS) + delta) - qe


@triton.jit
def _first(hm, est, lo_bound, hi_bound, delta, qe, ref, STRICT: tl.constexpr):
    j = tl.minimum(tl.maximum(est, lo_bound), hi_bound + 1)
    for _ in tl.static_range(2):
        prev = _ion(hm, j - 1, delta, qe)
        up = (prev > ref) if STRICT else (prev >= ref)
        j = tl.where((j - 1 >= lo_bound) & up, j - 1, j)
    for _ in tl.static_range(2):
        cur = _ion(hm, j, delta, qe)
        up = (cur > ref) if STRICT else (cur >= ref)
        j = tl.where((j <= hi_bound) & ~up, j + 1, j)
    return j


@triton.jit
def _last(hm, est, lo_bound, hi_bound, delta, qe, ref):
    j = tl.minimum(tl.maximum(est, lo_bound - 1), hi_bound)
    for _ in tl.static_range(2):
        j = tl.where((j >= lo_bound) & ~(_ion(hm, j, delta, qe) <= ref), j - 1, j)
    for _ in tl.static_range(2):
        j = tl.where((j + 1 <= hi_bound) & (_ion(hm, j + 1, delta, qe) <= ref), j + 1, j)
    return j


@triton.jit
def _estimate(x, hm, nh, ROUND_UP: tl.constexpr):
    e = (x - hm) / HMASS
    e = tl.ceil(e) if ROUND_UP else tl.floor(e)
    e = tl.where(e == e, tl.minimum(tl.maximum(e, -2.0), nh + 2.0), -2.0)
    return e.to(tl.int32)


@triton.jit
def _combo_kernel(GI, GC, IM, IST, ICAR, PF, PI, MASS, ISO, CI, CF, NG, S,
                  E_: tl.constexpr, IH: tl.constexpr, B: tl.constexpr):
    if tl.load(GI + tl.program_id(0) * B) >= S:
        return
    g = tl.program_id(0) * B + tl.arange(0, B)
    inb = g < NG
    i = tl.load(GI + g, mask=inb, other=S)
    m = inb & (i < S)
    i = tl.where(m, i, 0)
    c = tl.load(GC + g, mask=m, other=0).to(tl.int32)
    q8 = tl.arange(0, 8)
    hm = tl.zeros((B,), tl.float64)
    h6 = tl.zeros((B, 8), tl.float32)
    c6 = tl.zeros((B, 8), tl.float32)
    for e in tl.static_range(E_):
        if e != IH:
            me = tl.load(IM + i * E_ + e)
            st = tl.load(IST + i * E_ + e)
            d = (c // st) % (me + 1)
            hm += d.to(tl.float64) * tl.load(MASS + e)
            iso = tl.load(ISO + e * 8 + q8)
            df = d.to(tl.float32)
            h6 += df[:, None] * iso[None, :]
            ce = tl.load(ICAR + i * E_ + e)
            c6 += tl.maximum(df + ce, 0.0)[:, None] * iso[None, :]
    pmz = tl.load(PF + i * 8 + 0)
    cap = tl.load(PF + i * 8 + 1)
    qe = tl.load(PF + i * 8 + 2)
    d0 = tl.load(PF + i * 8 + 3)
    d1 = tl.load(PF + i * 8 + 4)
    tolp = tl.load(PF + i * 8 + 5)
    pmzc = tl.load(PF + i * 8 + 6)
    nh = tl.load(PI + i * 4 + 0)
    jmin0 = tl.load(PI + i * 4 + 1)
    jmin1 = tl.load(PI + i * 4 + 2)
    on1 = tl.load(PI + i * 4 + 3) != 0
    real = m & (cap == cap)
    out = tl.zeros((B, 8), tl.int32)
    q = q8[None, :]
    for k in tl.static_range(2):
        delta = d0 if k == 0 else d1
        jmin = jmin0 if k == 0 else jmin1
        on = real if k == 0 else real & on1
        hi = _last(hm, _estimate(cap + qe - delta, hm, nh, False), jmin, nh - 1, delta, qe, cap)
        lo = _first(hm, _estimate(1.0 + qe - delta, hm, nh, True), jmin, hi, delta, qe, 1.0, True)
        lo = tl.where(on, lo, 1)
        hi = tl.where(on, hi, 0)
        ahi = _last(hm, _estimate(pmz + tolp + qe - delta, hm, nh, False), -1, nh, delta, qe, pmz + tolp)
        alo = _first(hm, _estimate(pmz - tolp + qe - delta, hm, nh, True), -1, nh, delta, qe, pmz - tolp, False)
        out = tl.where(q == 2 * k, lo[:, None], out)
        out = tl.where(q == 2 * k + 1, hi[:, None], out)
        out = tl.where(q == 4 + 2 * k, alo[:, None], out)
        out = tl.where(q == 5 + 2 * k, ahi[:, None], out)
    tl.store(CI + g[:, None] * 8 + q, tl.where(m[:, None], out, tl.where((q % 2) == 0, 1, 0)), mask=inb[:, None])
    rho0 = (((hm + d0) - qe) / pmzc).to(tl.float32)
    rho1 = (((hm + d1) - qe) / pmzc).to(tl.float32)
    row = CF + g[:, None] * 16
    two = inb[:, None] & (q < 2)
    six = inb[:, None] & (q < 6)
    tl.store(row + q, tl.where(m[:, None], tl.where(q == 0, rho0[:, None], rho1[:, None]), 0.0), mask=two)
    tl.store(row + 2 + q, tl.where(m[:, None], h6, 0.0), mask=six)
    tl.store(row + 8 + q, tl.where(m[:, None], c6, 0.0), mask=six)
    tl.store(row + 14 + q, tl.zeros((B, 8), tl.float32), mask=two)


@triton_op("casmi::lattice_combos", mutates_args={})
def lattice_combos(gi: torch.Tensor, gc: torch.Tensor, im: torch.Tensor, ist: torch.Tensor, icar: torch.Tensor,
                   pf: torch.Tensor, pi: torch.Tensor, mass: torch.Tensor, iso: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    NG = gi.shape[0]
    ci = torch.empty(NG, 8, dtype=torch.int32, device=gi.device)
    cf = torch.empty(NG, 16, dtype=torch.float32, device=gi.device)
    if NG:
        wrap_triton(_combo_kernel)[(triton.cdiv(NG, 128),)](
            gi, gc, im, ist, icar, pf, pi, mass, iso, ci, cf, NG, im.shape[0], E, I_H, 128)
    return ci, cf


def _digits(c: torch.Tensor, M: torch.Tensor, stride: torch.Tensor) -> torch.Tensor:
    heavy = torch.arange(E, device=c.device) != I_H
    return torch.where(heavy, torch.div(c[:, None], stride, rounding_mode="floor") % (M + 1), 0)


def _heavy_mass(d: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    hm = torch.zeros(d.shape[0], dtype=torch.float64, device=d.device)
    for e in range(E):
        if e != I_H:
            hm = hm + d[:, e].double() * mass[e]
    return hm


@lattice_combos.register_kernel("cpu")
def _lattice_combos_cpu(gi, gc, im, ist, icar, pf, pi, mass, iso):
    S = im.shape[0]
    m = gi < S
    i = torch.where(m, gi, 0).long()
    d = _digits(torch.where(m, gc, 0).long(), im[i].long(), ist[i].long())
    hm = _heavy_mass(d, mass)
    heavy = (torch.arange(E) != I_H).float()
    h6 = (d.float() * heavy) @ iso
    c6 = (torch.clamp(d.float() + icar[i], min=0) * heavy) @ iso
    pmz, cap, qe, d0, d1, tolp, pmzc = (pf[i, k] for k in range(7))
    nh = pi[i, 0].long()
    j = torch.arange(int(nh.max()) + 2 if nh.numel() else 1)
    ci = torch.zeros(gi.shape[0], 8, dtype=torch.int32)
    for k, (delta, jmin, on) in enumerate(((d0, pi[i, 1].long(), m), (d1, pi[i, 2].long(), m & (pi[i, 3] != 0)))):
        ion = ((hm[:, None] + j[None, :].double() * H_MASS) + delta[:, None]) - qe[:, None]
        jj = j[None, :]
        valid = (jj >= jmin[:, None]) & (jj < nh[:, None]) & (ion > 1.0) & (ion <= cap[:, None])
        valid &= (on & (cap == cap))[:, None]
        big = torch.iinfo(torch.int64).max
        lo = torch.where(valid, jj, big).amin(1)
        hi = torch.where(valid, jj, -1).amax(1)
        lo = torch.where(valid.any(1), lo, 1)
        hi = torch.where(valid.any(1), hi, 0)
        jat = torch.arange(-1, int(nh.max()) + 2 if nh.numel() else 1)
        ion_at = ((hm[:, None] + jat[None, :].double() * H_MASS) + delta[:, None]) - qe[:, None]
        okh = (ion_at <= (pmz + tolp)[:, None]) & (jat[None, :] <= nh[:, None])
        okl = (ion_at >= (pmz - tolp)[:, None])
        ahi = torch.where(okh, jat[None, :], -1).amax(1)
        alo = torch.where(okl & (jat[None, :] <= nh[:, None]), jat[None, :], 2 ** 30).amin(1)
        alo = torch.minimum(alo, nh + 1)
        ci[:, 2 * k], ci[:, 2 * k + 1] = lo.int(), hi.int()
        ci[:, 4 + 2 * k], ci[:, 5 + 2 * k] = alo.int(), ahi.int()
    ci = torch.where(m[:, None], ci, torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.int32))
    cf = torch.zeros(gi.shape[0], 16)
    cf[:, 0] = (((hm + d0) - qe) / pmzc).float()
    cf[:, 1] = (((hm + d1) - qe) / pmzc).float()
    cf[:, 2:8] = h6[:, :6]
    cf[:, 8:14] = c6[:, :6]
    return ci, torch.where(m[:, None], cf, 0.0)


@triton.jit
def _features(GC, IM, IMASS, MASS, g, S, E_: tl.constexpr, IH: tl.constexpr, NH_: tl.constexpr,
              NHP_: tl.constexpr):
    i = tl.load(GC + g * 2)
    m = i < S
    i = tl.where(m, i, 0)
    c = tl.load(GC + g * 2 + 1, mask=m, other=0)
    k = tl.arange(0, NHP_)
    e = (k + (k >= IH).to(tl.int32))[None, :]
    on = m[:, None] & (k < NH_)[None, :]
    me = tl.load(IM + i[:, None] * (2 * E_) + e, mask=on, other=0)
    d = (c[:, None] // tl.load(IM + i[:, None] * (2 * E_) + E_ + e, mask=on, other=1)) % (me + 1)
    rest = me - d
    hm = tl.sum(d.to(tl.float64) * tl.load(MASS + e, mask=on, other=0.0), 1)
    share = (hm / tl.load(IMASS + i)).to(tl.float32)
    lu = tl.where(on, libdevice.log1p(d.to(tl.float32)), tl.where(m[:, None] & (k == NH_)[None, :], share[:, None], 0.0))
    pu = tl.where(on & (d > 0), 1.0, 0.0)
    lr = tl.where(on, libdevice.log1p(rest.to(tl.float32)), 0.0)
    pr = tl.where(on & (rest > 0), 1.0, 0.0)
    return tl.reshape(tl.join(tl.join(lu, lr), tl.join(pu, pr)), (g.shape[0], 4 * NHP_)), m


@triton.jit
def _hv_kernel(WX, GC, IM, IMASS, MASS, HV, DHV, DWX, NG, S, GRID, D: tl.constexpr, E_: tl.constexpr,
               IH: tl.constexpr, NH_: tl.constexpr, NHP_: tl.constexpr, NF_: tl.constexpr, B: tl.constexpr,
               BACKWARD: tl.constexpr):
    NFP_: tl.constexpr = 4 * NHP_
    pid = tl.program_id(0)
    dd = tl.arange(0, D)
    fr = tl.arange(0, NFP_)
    if BACKWARD:
        acc = tl.zeros((NFP_, D), tl.float32)
    else:
        wx = tl.load(WX + fr[:, None] * D + dd[None, :], mask=(fr < NF_)[:, None], other=0.0)
    for b in range(pid, tl.cdiv(NG, B), GRID):
        g = b * B + tl.arange(0, B)
        inb = g < NG
        g = tl.where(inb, g, NG - 1)
        if tl.load(GC + b * B * 2) < S:
            x, m = _features(GC, IM, IMASS, MASS, g, S, E_, IH, NH_, NHP_)
            m = m & inb
            if BACKWARD:
                dh = tl.load(DHV + g.to(tl.int64)[:, None] * D + dd[None, :], mask=m[:, None], other=0.0)
                acc += tl.dot(tl.trans(x), dh, input_precision="ieee")
            else:
                hv = tl.dot(x, wx, input_precision="ieee")
                tl.store(HV + g.to(tl.int64)[:, None] * D + dd[None, :], hv, mask=inb[:, None])
    if BACKWARD:
        tl.store(DWX + pid * NFP_ * D + fr[:, None] * D + dd[None, :], acc)


def _hv_launch(wx, gc, im, imass, mass, hv, dhv, dwx, grid: int, backward: bool):
    NG, D = gc.shape[0], wx.shape[1]
    wrap_triton(_hv_kernel)[(grid,)](wx, gc, im, imass, mass, hv, dhv, dwx, NG, im.shape[0], grid, D, E, I_H, NH, NHP,
                                     NF, HV_BLOCK, backward)


def _hv_grid(gc: torch.Tensor) -> int:
    blocks = triton.cdiv(gc.shape[0], HV_BLOCK)
    return max(1, min(blocks, 4 * torch.cuda.get_device_properties(gc.device).multi_processor_count))


@triton_op("casmi::lattice_hv", mutates_args={})
def lattice_hv(wx: torch.Tensor, gc: torch.Tensor, im: torch.Tensor, imass: torch.Tensor, mass: torch.Tensor
               ) -> torch.Tensor:
    hv = wx.new_empty((gc.shape[0], wx.shape[1]))
    if gc.shape[0]:
        _hv_launch(wx, gc, im, imass, mass, hv, hv, hv, _hv_grid(gc), False)
    return hv


@triton_op("casmi::lattice_hv_backward", mutates_args={})
def lattice_hv_backward(dhv: torch.Tensor, gc: torch.Tensor, im: torch.Tensor, imass: torch.Tensor,
                        mass: torch.Tensor) -> torch.Tensor:
    D = dhv.shape[1]
    if not gc.shape[0]:
        return dhv.new_zeros((NF, D))
    grid = _hv_grid(gc)
    part = dhv.new_empty((grid, NFP, D))
    _hv_launch(dhv, gc, im, imass, mass, dhv, dhv, part, grid, True)
    return part.sum(0)[:NF]


def _features_cpu(gc: torch.Tensor, im: torch.Tensor, imass: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    S = im.shape[0]
    m = gc[:, 0] < S
    i = torch.where(m, gc[:, 0], 0).long()
    M, stride = im[i, :E].long(), im[i, E:].long()
    d = _digits(gc[:, 1].long(), M, stride)
    rest = M - d
    h = list(HEAVY)
    x = torch.stack([torch.log1p(d[:, h].float()), (d[:, h] > 0).float(), torch.log1p(rest[:, h].float()),
                     (rest[:, h] > 0).float()], -1).flatten(1)
    x = torch.cat([x, (_heavy_mass(d, mass) / imass[i]).float()[:, None]], 1)
    return torch.where(m[:, None], x, 0.0)


@lattice_hv.register_kernel("cpu")
def _lattice_hv_cpu(wx, gc, im, imass, mass):
    return _features_cpu(gc, im, imass, mass) @ wx


@lattice_hv_backward.register_kernel("cpu")
def _lattice_hv_backward_cpu(dhv, gc, im, imass, mass):
    x = _features_cpu(gc, im, imass, mass)
    return x.t() @ torch.where((gc[:, 0] < im.shape[0])[:, None], dhv, 0.0)


def _hv_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[1:])


def _hv_backward(ctx, grad):
    return lattice_hv_backward(grad.contiguous(), *ctx.saved_tensors), None, None, None, None


lattice_hv.register_autograd(_hv_backward, setup_context=_hv_setup)


@triton.jit
def _weights(r1, r1sq, r2):
    pairs = 0.5 * (r1 * r1 - r1sq)
    pairs = tl.where(tl.abs(pairs) <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
    return r1, r2 + pairs


@triton.jit
def _centroids(r1, s1, r1sq, s1r1, r2, s2):
    w1, w2 = _weights(r1, r1sq, r2)
    c2 = s2 + s1 * r1 - s1r1
    one = tl.where(w1 > 0, s1 / tl.where(w1 > 0, w1, 1.0), C13)
    two = tl.where(w2 > 0, c2 / tl.where(w2 > 0, w2, 1.0), 2.0 * C13)
    return one, two, w1, w2


@triton.jit
def _apart(CF, gidx, cv, hp, hc):
    base = CF + gidx * 16
    p1, p2, w1, w2 = _centroids(tl.load(base + 2, mask=cv, other=0.0) + hp * TH_R1,
                                tl.load(base + 3, mask=cv, other=0.0) + hp * TH_S1,
                                tl.load(base + 4, mask=cv, other=0.0) + hp * TH_R1SQ,
                                tl.load(base + 5, mask=cv, other=0.0) + hp * TH_S1R1,
                                tl.load(base + 6, mask=cv, other=0.0) + hp * TH_R2,
                                tl.load(base + 7, mask=cv, other=0.0) + hp * TH_S2)
    q1, q2, _, _ = _centroids(tl.load(base + 8, mask=cv, other=0.0) + hc * TH_R1,
                              tl.load(base + 9, mask=cv, other=0.0) + hc * TH_S1,
                              tl.load(base + 10, mask=cv, other=0.0) + hc * TH_R1SQ,
                              tl.load(base + 11, mask=cv, other=0.0) + hc * TH_S1R1,
                              tl.load(base + 12, mask=cv, other=0.0) + hc * TH_R2,
                              tl.load(base + 13, mask=cv, other=0.0) + hc * TH_S2)
    return (w1 > SAT_MIN) & (tl.abs(q1 - p1) > CEN_TOL), (w2 > SAT_MIN) & (tl.abs(q2 - p2) > CEN_TOL)


@triton.jit
def _shares(r1, r1sq, r2, pr1, pr1sq, pr2, t1, t2):
    f1, f2 = _weights(r1, r1sq, r2)
    l1, l2 = _weights(pr1 - r1, pr1sq - r1sq, pr2 - r2)
    f1 = tl.maximum(f1, 0.0)
    f2 = tl.maximum(f2, 0.0)
    l1 = tl.maximum(l1, 0.0)
    l2 = tl.maximum(l2, 0.0)
    i0 = 1.0 + t1 * l1 + t2 * l2
    i1 = f1 * (t1 + t2 * l1)
    i2 = t2 * f2
    return i0, i1, i2, i0 + i1 + i2, f1, f2, l1, l2


@triton.jit
def _det(logp, share, lf, inv_sd):
    q = logp + share
    y = (q - lf) * inv_sd
    t = tl.exp(-tl.abs(y))
    return q + tl.minimum(y, 0.0) - libdevice.log1p(t), y, tl.where(y > 0, t, 1.0) / (1.0 + t)


@triton.jit
def _lse_item(x, mask):
    m = tl.max(tl.where(mask, x, NEG), 1)
    s = tl.sum(tl.where(mask, tl.exp(x - m[:, None]), 0.0), 1)
    return m + tl.log(s)


@triton.jit
def _share_grads(a0, a1, a2, i0, i1, i2, tot, f1, f2, l1, l2):
    asum = a0 + a1 + a2
    r0 = tl.where(i0 >= LOG_FLOOR, a0 / i0, 0.0)
    r1 = tl.where(i1 >= LOG_FLOOR, a1 / tl.where(i1 > 0, i1, 1.0), 0.0)
    r2 = tl.where(i2 >= LOG_FLOOR, a2 / tl.where(i2 > 0, i2, 1.0), 0.0)
    g1 = r0 * l1 + r1 * f1 - asum * (l1 + f1) / tot
    g2 = r0 * l2 + r1 * f1 * l1 + r2 * f2 - asum * (l2 + f1 * l1 + f2) / tot
    return g1, g2


@triton.jit
def _lattice_kernel(
    PROG, NPROG, II, IL, IFL, CI, CF, REACH, SEL, HV, V, AP, BP, INST, Z, G, LSE, OUT, AUX, DHV, GRID,
    W: tl.constexpr, PW: tl.constexpr, D: tl.constexpr, BC_: tl.constexpr, BJ_: tl.constexpr, MODE: tl.constexpr,
    DOT: tl.constexpr, DOTB: tl.constexpr,
):
    BR: tl.constexpr = BC_ * BJ_
    pid = tl.program_id(0)
    n = tl.load(NPROG)
    r = tl.arange(0, BR)
    cc = r // BJ_
    jj = r % BJ_
    dd = tl.arange(0, D)
    c8 = tl.arange(0, 8)
    c16 = tl.arange(0, 16)
    kn = c8.to(tl.float32)
    is0 = (c8 // 4 == 0)[None, :]
    e8 = c8 % 4
    k16 = tl.arange(0, 16)[:, None]
    k16r = tl.arange(0, 16)[None, :]
    zero8 = tl.zeros((BR, 8), tl.float32)
    for p in range(pid, n, GRID):
        i = tl.load(PROG + p * 3)
        c0 = tl.load(PROG + p * 3 + 1)
        c1 = tl.load(PROG + p * 3 + 2)
        nh = tl.load(II + i * 4)
        ioff = tl.load(II + i * 4 + 1)
        iboff = tl.load(IL + i * 2)
        mboff = tl.load(IL + i * 2 + 1)
        dr = tl.load(IFL + i * 16)
        sign = tl.load(IFL + i * 16 + 1)
        ch = tl.load(IFL + i * 16 + 2)
        has = tl.load(IFL + i * 16 + 3)
        pr1 = tl.load(IFL + i * 16 + 4)
        pr1sq = tl.load(IFL + i * 16 + 5)
        pr2 = tl.load(IFL + i * 16 + 6)
        sc1 = has * tl.load(IFL + i * 16 + 7)
        sc1sq = has * tl.load(IFL + i * 16 + 8)
        sc2 = has * tl.load(IFL + i * 16 + 9)
        ib = INST + i * W
        u1c = tl.load(ib + e8)
        tau = tl.load(ib + 20 + c8)
        taus = tl.load(ib + 28 + c8)
        pb = tl.load(ib + 36)
        pbs = tl.load(ib + 37)
        vb = V + i * 8 * D
        v0 = tl.load(vb + dd)
        v1 = tl.load(vb + D + dd)
        v2 = tl.load(vb + 2 * D + dd)
        v3 = tl.load(vb + 3 * D + dd)
        v4 = tl.load(vb + 4 * D + dd)
        v5 = tl.load(vb + 5 * D + dd)
        ap = tl.load(AP + i * D * 16 + dd[:, None] * 16 + c16[None, :])
        if MODE >= 2:
            apt = tl.load(AP + i * D * 16 + c16[:, None] + dd[None, :] * 16)
        bp = tl.load(BP + i * 8 + c8)
        if MODE == 1 or MODE == 3:
            lpic = tl.load(ib + 8 + e8)
            zc = tl.load(Z + i * 4 + e8)
            lf = tl.load(ib + 38)
            inv_sd = tl.exp(-tl.load(ib + 39))
            t1 = tl.exp(tl.load(ib + 40))
            t2 = tl.exp(tl.load(ib + 41))
        if MODE == 0:
            acc = tl.zeros((BR, 8), tl.float32)
            amax = tl.zeros((BR, 8), tl.float32)
            cmax = tl.full((BR, 8), NEG, tl.float32)
        if MODE == 1:
            ml = tl.full((BR,), NEG, tl.float32)
            sl = tl.zeros((BR,), tl.float32)
            ax = tl.zeros((BR, 8), tl.float32)
        if MODE >= 2:
            gcol = tl.load(G + i * 8 + c8)
        if MODE == 3:
            gp = tl.load(LSE + i * 2)
            lp = tl.load(LSE + i * 2 + 1)
        if MODE >= 2:
            tl.static_assert(BC_ <= 8, "a backward tile's combinations index rows 8.. of its row products")
            a_r1 = tl.zeros((32,), tl.float32)
            a_r2 = tl.zeros((32,), tl.float32)
            a_apt = tl.zeros((16, D), tl.float32)
            a_v = tl.zeros((16, D), tl.float32)
        njb = (nh + BJ_ - 1) // BJ_
        ngroups = (c1 - c0 + BC_ - 1) // BC_
        nhm1 = (nh - 1).to(tl.float32)
        for gi in range(ngroups):
            cb = c0 + gi * BC_ + cc
            cv = cb < c1
            gidx = (ioff + cb).to(tl.int64)
            cib = CI + gidx * 8
            lo0 = tl.load(cib, mask=cv, other=1)
            hi0 = tl.load(cib + 1, mask=cv, other=0)
            lo1 = tl.load(cib + 2, mask=cv, other=1)
            hi1 = tl.load(cib + 3, mask=cv, other=0)
            alo0 = tl.load(cib + 4, mask=cv, other=1)
            ahi0 = tl.load(cib + 5, mask=cv, other=0)
            alo1 = tl.load(cib + 6, mask=cv, other=1)
            ahi1 = tl.load(cib + 7, mask=cv, other=0)
            rho00 = tl.load(CF + gidx * 16, mask=cv, other=0.0)
            rho01 = tl.load(CF + gidx * 16 + 1, mask=cv, other=0.0)
            if MODE == 1 or MODE == 3:
                hr1 = tl.load(CF + gidx * 16 + 2, mask=cv, other=0.0)
                hr1sq = tl.load(CF + gidx * 16 + 4, mask=cv, other=0.0)
                hr2 = tl.load(CF + gidx * 16 + 6, mask=cv, other=0.0)
            hv = tl.load(HV + gidx[:, None] * D + dd[None, :], mask=cv[:, None], other=0.0)
            if MODE >= 2:
                a_grp = tl.zeros((16, D), tl.float32)
            for jb in range(njb):
                j = jb * BJ_ + jj
                inb = cv & (j < nh)
                bi = cb.to(tl.int64) * nh + j
                keep = inb & (tl.load(REACH + mboff + bi, mask=inb, other=1) == 0)
                keep = keep & (tl.load(SEL + iboff + bi, mask=inb, other=1) == 0)
                ok0 = keep & (j >= lo0) & (j <= hi0)
                ok1 = keep & (j >= lo1) & (j <= hi1)
                jf = j.to(tl.float32)
                rest = nhm1 - jf
                lj = libdevice.log1p(jf)
                pj = tl.where(j > 0, 1.0, 0.0)
                lr = libdevice.log1p(tl.maximum(rest, 0.0))
                pr = tl.where(rest > 0, 1.0, 0.0)
                pre = (hv + v0[None, :] + lj[:, None] * v1[None, :] + pj[:, None] * v2[None, :]
                       + lr[:, None] * v3[None, :] + pr[:, None] * v4[None, :] + jf[:, None] * v5[None, :])
                cdf = 0.5 * (1.0 + libdevice.erf(pre * 0.7071067811865476))
                g = pre * cdf
                raw16 = tl.dot(g, ap, input_precision=DOT)
                raw8, _ = tl.split(tl.reshape(raw16, (BR, 8, 2)))
                pos0 = tl.minimum(tl.maximum(rho00 + jf * dr, 0.0), 1.0) * 7.0
                pos1 = tl.minimum(tl.maximum(rho01 + jf * dr, 0.0), 1.0) * 7.0
                w0 = tl.maximum(1.0 - tl.abs(pos0[:, None] - kn[None, :]), 0.0)
                w1 = tl.maximum(1.0 - tl.abs(pos1[:, None] - kn[None, :]), 0.0)
                at0 = tl.where((j >= alo0) & (j <= ahi0), 1.0, 0.0)
                at1 = tl.where((j >= alo1) & (j <= ahi1), 1.0, 0.0)
                gb0 = tl.sum(w0 * tau[None, :], 1) + pb * at0
                gb1 = tl.sum(w1 * tau[None, :], 1) + pb * at1
                gs0 = tl.sum(w0 * taus[None, :], 1) + pbs * at0
                gs1 = tl.sum(w1 * taus[None, :], 1) + pbs * at1
                gs = tl.where(is0, gs0[:, None], gs1[:, None])
                raw = raw8 + bp[None, :] + tl.where(is0, gb0[:, None], gb1[:, None]) + gs * u1c[None, :]
                valid = tl.where(is0, ok0[:, None], ok1[:, None])
                th = libdevice.tanh(raw * (1.0 / 30.0))
                c = 30.0 * th
                if MODE == 0:
                    acc += tl.where(valid, tl.exp(c), 0.0)
                    amax = tl.maximum(amax, tl.where(valid, tl.abs(raw), 0.0))
                    cmax = tl.maximum(cmax, tl.where(valid, c, NEG))
                if MODE == 2:
                    dc = tl.where(valid, gcol[None, :] * tl.exp(c), 0.0)
                    dx = zero8
                    s8 = zero8
                if MODE == 1 or MODE == 3:
                    x = c - zc[None, :] + lpic[None, :]
                    logp0 = _lse_item(x, is0)
                    logp1 = _lse_item(x, ~is0)
                    hp = tl.maximum(jf + sign, 0.0)
                    hc = tl.maximum(jf + ch, 0.0)
                    ap1, ap2 = _apart(CF, gidx, cv, hp, hc)
                    sep1 = (has > 0) & ap1
                    sep2 = (has > 0) & ap2
                    n0 = jf + sign
                    n1 = jf + ch
                    i00, i01, i02, tt0, f10, f20, l10, l20 = _shares(
                        hr1 + n0 * TH_R1, hr1sq + n0 * TH_R1SQ, hr2 + n0 * TH_R2, pr1, pr1sq, pr2, t1, t2)
                    i10, i11, i12, tt1, f11, f21, l11, l21 = _shares(
                        hr1 + n1 * TH_R1 + sc1, hr1sq + n1 * TH_R1SQ + sc1sq, hr2 + n1 * TH_R2 + sc2,
                        pr1, pr1sq, pr2, t1, t2)
                    lt0 = tl.log(tt0)
                    lt1 = tl.log(tt1)
                    d00, y00, q00 = _det(logp0, tl.log(tl.maximum(i00, LOG_FLOOR)) - lt0, lf, inv_sd)
                    d01, y01, q01 = _det(logp0, tl.log(tl.maximum(i01, LOG_FLOOR)) - lt0, lf, inv_sd)
                    d02, y02, q02 = _det(logp0, tl.log(tl.maximum(i02, LOG_FLOOR)) - lt0, lf, inv_sd)
                    d10, y10, q10 = _det(logp1, tl.log(tl.maximum(i10, LOG_FLOOR)) - lt1, lf, inv_sd)
                    d11, y11, q11 = _det(logp1, tl.log(tl.maximum(i11, LOG_FLOOR)) - lt1, lf, inv_sd)
                    d12, y12, q12 = _det(logp1, tl.log(tl.maximum(i12, LOG_FLOOR)) - lt1, lf, inv_sd)
                    o01 = ok0 & ~sep1
                    o02 = ok0 & ~sep2
                    if MODE == 1:
                        m6 = tl.maximum(tl.maximum(tl.where(ok0, d00, NEG), tl.where(o01, d01, NEG)),
                                        tl.maximum(tl.where(o02, d02, NEG), tl.where(ok1, tl.maximum(
                                            tl.maximum(d10, d11), d12), NEG)))
                        mn = tl.maximum(ml, m6)
                        sc = tl.exp(ml - mn)
                        e00 = tl.where(ok0, tl.exp(d00 - mn), 0.0)
                        e01 = tl.where(o01, tl.exp(d01 - mn), 0.0)
                        e02 = tl.where(o02, tl.exp(d02 - mn), 0.0)
                        e10 = tl.where(ok1, tl.exp(d10 - mn), 0.0)
                        e11 = tl.where(ok1, tl.exp(d11 - mn), 0.0)
                        e12 = tl.where(ok1, tl.exp(d12 - mn), 0.0)
                        sl = sl * sc + (e00 + e01 + e02 + e10 + e11 + e12)
                        h0 = e00 + e01 + e02 + tl.where(ok0, e00 * q00 + tl.where(o01, e01 * q01, 0.0)
                                                        + tl.where(o02, e02 * q02, 0.0), 0.0) * inv_sd
                        h1 = e10 + e11 + e12 + tl.where(ok1, e10 * q10 + e11 * q11 + e12 * q12, 0.0) * inv_sd
                        ax = ax * sc[:, None] + tl.where(is0, h0[:, None] * tl.exp(x - logp0[:, None]),
                                                         h1[:, None] * tl.exp(x - logp1[:, None]))
                        ml = mn
                    if MODE == 3:
                        w00 = tl.where(ok0, gp * tl.exp(d00 - lp), 0.0)
                        w01 = tl.where(o01, gp * tl.exp(d01 - lp), 0.0)
                        w02 = tl.where(o02, gp * tl.exp(d02 - lp), 0.0)
                        w10 = tl.where(ok1, gp * tl.exp(d10 - lp), 0.0)
                        w11 = tl.where(ok1, gp * tl.exp(d11 - lp), 0.0)
                        w12 = tl.where(ok1, gp * tl.exp(d12 - lp), 0.0)
                        s00 = w00 * q00
                        s01 = w01 * q01
                        s02 = w02 * q02
                        s10 = w10 * q10
                        s11 = w11 * q11
                        s12 = w12 * q12
                        r_lf = -(s00 + s01 + s02 + s10 + s11 + s12) * inv_sd
                        r_ld = -(s00 * y00 + s01 * y01 + s02 * y02 + s10 * y10 + s11 * y11 + s12 * y12)
                        b00 = w00 + s00 * inv_sd
                        b01 = w01 + s01 * inv_sd
                        b02 = w02 + s02 * inv_sd
                        b10 = w10 + s10 * inv_sd
                        b11 = w11 + s11 * inv_sd
                        b12 = w12 + s12 * inv_sd
                        g10, g20 = _share_grads(b00, b01, b02, i00, i01, i02, tt0, f10, f20, l10, l20)
                        g11, g21 = _share_grads(b10, b11, b12, i10, i11, i12, tt1, f11, f21, l11, l21)
                        dlp0 = b00 + b01 + b02
                        dlp1 = b10 + b11 + b12
                        dx = tl.where(is0, dlp0[:, None] * tl.exp(x - logp0[:, None]),
                                      dlp1[:, None] * tl.exp(x - logp1[:, None]))
                        dc = dx + tl.where(valid, gcol[None, :] * tl.exp(c), 0.0)
                        s8 = tl.where(c8 == 2, r_lf[:, None], zero8)
                        s8 = tl.where(c8 == 3, r_ld[:, None], s8)
                        s8 = tl.where(c8 == 4, ((g10 + g11) * t1)[:, None], s8)
                        s8 = tl.where(c8 == 5, ((g20 + g21) * t2)[:, None], s8)
                if MODE >= 2:
                    draw = dc * (1.0 - th * th)
                    dgb0 = tl.sum(tl.where(is0, draw, 0.0), 1)
                    dgb1 = tl.sum(tl.where(is0, 0.0, draw), 1)
                    dsu = draw * u1c[None, :]
                    dgs0 = tl.sum(tl.where(is0, dsu, 0.0), 1)
                    dgs1 = tl.sum(tl.where(is0, 0.0, dsu), 1)
                    s8 = tl.where(c8 == 0, (dgb0 * at0 + dgb1 * at1)[:, None], s8)
                    s8 = tl.where(c8 == 1, (dgs0 * at0 + dgs1 * at1)[:, None], s8)
                    r1 = tl.join(tl.join(draw, dx), tl.join(draw * gs, s8))
                    r2 = tl.join(tl.join(w0 * dgb0[:, None], w0 * dgs0[:, None]),
                                 tl.join(w1 * dgb1[:, None], w1 * dgs1[:, None]))
                    a_r1 += tl.sum(tl.reshape(r1, (BR, 32)), 0)
                    a_r2 += tl.sum(tl.reshape(r2, (BR, 32)), 0)
                    draw16 = tl.reshape(tl.join(draw, zero8), (BR, 16))
                    a_apt += tl.dot(tl.trans(draw16), g, input_precision=DOTB)
                    dg = tl.dot(draw16, apt, input_precision=DOTB)
                    dpre = dg * (cdf + pre * 0.3989422804014327 * tl.exp(-0.5 * pre * pre))
                    rows = tl.where(k16r == 0, 1.0, 0.0)
                    rows = tl.where(k16r == 1, lj[:, None], rows)
                    rows = tl.where(k16r == 2, pj[:, None], rows)
                    rows = tl.where(k16r == 3, lr[:, None], rows)
                    rows = tl.where(k16r == 4, pr[:, None], rows)
                    rows = tl.where(k16r == 5, jf[:, None], rows)
                    rows = tl.where(k16r == 8 + cc[:, None], 1.0, rows)
                    a_grp += tl.dot(tl.trans(tl.where(inb[:, None], rows, 0.0)), dpre, input_precision=DOTB)
            if MODE >= 2:
                cg = c0 + gi * BC_ + k16 - 8
                tl.store(DHV + (ioff + cg).to(tl.int64) * D + dd[None, :], a_grp,
                         mask=(k16 >= 8) & (k16 < 8 + BC_) & (cg < c1))
                a_v += a_grp
        if MODE == 0:
            tl.store(OUT + p * 8 + c8, tl.sum(acc, 0))
            tl.store(AUX + p * 2, tl.max(tl.max(amax, 1), 0))
            tl.store(AUX + p * 2 + 1, tl.max(tl.max(cmax, 1), 0))
        if MODE == 1:
            mp = tl.max(ml, 0)
            wl = tl.exp(ml - mp)
            sp = tl.sum(sl * wl, 0)
            tl.store(OUT + p * 9, tl.where(sp > 0, mp + tl.log(sp), -float("inf")))
            tl.store(OUT + p * 9 + 1 + c8, tl.sum(ax * wl[:, None], 0) / tl.where(sp > 0, sp, 1.0))
        if MODE >= 2:
            ob = OUT + p.to(tl.int64) * PW
            tl.store(ob + dd[None, :] * 8 + k16 // 2, a_apt, mask=k16 % 2 == 0)
            tl.store(ob + 8 * D + k16 * D + dd[None, :], a_v, mask=k16 < 8)
            q = tl.arange(0, 32)
            tl.store(ob + 16 * D + q, a_r1)
            tl.store(ob + 16 * D + 32 + q, a_r2)


@triton.jit
def _span_kernel(X, II, OUT, S, F, OP: tl.constexpr, BF: tl.constexpr):
    i = tl.program_id(0)
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    on = f < F
    p0 = tl.load(II + i * 4 + 2)
    p1 = tl.load(II + i * 4 + 3)
    if OP == 3:
        m = tl.full((), NEG, tl.float32)
        for p in range(p0, p1):
            m = tl.maximum(m, tl.load(X + p.to(tl.int64) * F))
        s = tl.zeros((), tl.float32)
        for p in range(p0, p1):
            s += tl.exp(tl.load(X + p.to(tl.int64) * F) - m)
        lse = tl.where(s > 0, m + tl.log(s), -float("inf"))
        acc = tl.zeros((BF,), tl.float32)
        for p in range(p0, p1):
            lp = tl.load(X + p.to(tl.int64) * F)
            w = tl.where(s > 0, tl.exp(lp - tl.where(s > 0, lse, 0.0)), 0.0)
            acc += w * tl.load(X + p.to(tl.int64) * F + f, mask=on & (f > 0), other=0.0)
        acc = tl.where(f == 0, lse, acc)
    elif OP == 0:
        acc = tl.zeros((BF,), tl.float32)
        for p in range(p0, p1):
            acc += tl.load(X + p.to(tl.int64) * F + f, mask=on, other=0.0)
    else:
        acc = tl.full((BF,), NEG, tl.float32)
        for p in range(p0, p1):
            acc = tl.maximum(acc, tl.load(X + p.to(tl.int64) * F + f, mask=on, other=NEG))
        if OP == 2:
            s = tl.zeros((BF,), tl.float32)
            for p in range(p0, p1):
                xv = tl.load(X + p.to(tl.int64) * F + f, mask=on, other=NEG)
                s += tl.where(xv > NEG, tl.exp(xv - acc), 0.0)
            acc = tl.where(s > 0, acc + tl.log(s), -float("inf"))
    tl.store(OUT + i * F + f, acc, mask=on)


def _span(x: torch.Tensor, ii: torch.Tensor, op: int) -> torch.Tensor:
    S = ii.shape[0]
    F = x.shape[1] if x.dim() == 2 else 1
    out = x.new_empty((S, F) if x.dim() == 2 else (S,))
    BF = min(256, triton.next_power_of_2(F))
    assert op != 3 or BF >= F
    if S:
        wrap_triton(_span_kernel)[(S, triton.cdiv(F, BF))](x, ii, out, S, F, op, BF)
    return out


def _width(D: int) -> int:
    return 16 * D + 64


def _launch(mode: int, hv, v, ap, bp, inst, z, g, lse, out, aux, dhv, geo):
    prog, nprog, ii, il, ifl, ci, cf, reach, sel = geo
    D = hv.shape[1]
    t = TILES[mode]
    grid = max(1, min(prog.shape[0], GRID_PER_SM * torch.cuda.get_device_properties(hv.device).multi_processor_count))
    wrap_triton(_lattice_kernel)[(grid,)](
        prog, nprog, ii, il, ifl, ci, cf, reach, sel, hv, v, ap, bp, inst, z, g, lse, out, aux, dhv, grid,
        INST_WIDTH, _width(D), D, t.bc, t.bj, mode, t.dot, t.dot_b, num_warps=t.warps)


GEOMETRY = ("prog", "nprog", "ii", "il", "ifl", "ci", "cf", "reach", "sel")


@triton_op("casmi::lattice_kinetic", mutates_args={})
def lattice_kinetic(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                    prog: torch.Tensor, nprog: torch.Tensor, ii: torch.Tensor, il: torch.Tensor, ifl: torch.Tensor,
                    ci: torch.Tensor, cf: torch.Tensor, reach: torch.Tensor, sel: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    P = prog.shape[0]
    part = hv.new_empty((P, 8))
    aux = hv.new_empty((P, 2))
    _launch(0, hv, v, ap, bp, inst, inst, inst, inst, part, aux, part, (prog, nprog, ii, il, ifl, ci, cf, reach, sel))
    return _span(part, ii, 0), _span(aux, ii, 1)


@triton_op("casmi::lattice_detected", mutates_args={})
def lattice_detected(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                     z: torch.Tensor, prog: torch.Tensor, nprog: torch.Tensor, ii: torch.Tensor, il: torch.Tensor,
                     ifl: torch.Tensor, ci: torch.Tensor, cf: torch.Tensor, reach: torch.Tensor, sel: torch.Tensor
                     ) -> torch.Tensor:
    return _detected(hv, v, ap, bp, inst, z, (prog, nprog, ii, il, ifl, ci, cf, reach, sel))[:, 0].contiguous()


def _detected(hv, v, ap, bp, inst, z, geo) -> torch.Tensor:
    part = hv.new_empty((geo[0].shape[0], 9))
    _launch(1, hv, v, ap, bp, inst, z, inst, inst, part, part, part, geo)
    return _span(part, geo[2], 3)


def _log_mass(s8: torch.Tensor) -> torch.Tensor:
    s4 = s8[:, :4] + s8[:, 4:]
    return torch.where(s4 > 0, torch.log(s4.clamp(min=1e-38)), -torch.inf)


@triton_op("casmi::lattice_normalise", mutates_args={})
def lattice_normalise(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                      z: torch.Tensor, prog: torch.Tensor, nprog: torch.Tensor, ii: torch.Tensor, il: torch.Tensor,
                      ifl: torch.Tensor, ci: torch.Tensor, cf: torch.Tensor, reach: torch.Tensor, sel: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    geo = (prog, nprog, ii, il, ifl, ci, cf, reach, sel)
    P = prog.shape[0]
    part = hv.new_empty((P, 8))
    aux = hv.new_empty((P, 2))
    _launch(0, hv, v, ap, bp, inst, inst, inst, inst, part, aux, part, geo)
    s8 = _span(part, ii, 0)
    zm = merge(z, _log_mass(s8))
    tot = _detected(hv, v, ap, bp, inst, zm.contiguous(), geo)
    return zm, tot[:, 0].contiguous(), s8, _span(aux, ii, 1), -(tot[:, 1:5] + tot[:, 5:9])


@triton_op("casmi::lattice_backward", mutates_args={})
def lattice_backward(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                     z: torch.Tensor, grad: torch.Tensor, lse: torch.Tensor, prog: torch.Tensor, nprog: torch.Tensor,
                     ii: torch.Tensor, il: torch.Tensor, ifl: torch.Tensor, ci: torch.Tensor, cf: torch.Tensor,
                     reach: torch.Tensor, sel: torch.Tensor, detected: bool) -> tuple[torch.Tensor, torch.Tensor]:
    P, D = prog.shape[0], hv.shape[1]
    part = hv.new_empty((P, _width(D)))
    dhv = torch.empty_like(hv)
    _launch(3 if detected else 2, hv, v, ap, bp, inst, z, grad.contiguous(), lse, part, part, dhv,
            (prog, nprog, ii, il, ifl, ci, cf, reach, sel))
    return _span(part, ii, 0), dhv


SCALARS = ("pb", "pbs", "lf", "ld", "t1", "t2")


def _unpack(tot: torch.Tensor, D: int):
    S = tot.shape[0]
    dapc = tot[:, : 8 * D].view(S, D, 8)
    dv = tot[:, 8 * D : 16 * D].view(S, 8, D)
    r1, r2 = tot[:, 16 * D : 16 * D + 32], tot[:, 16 * D + 32 :]

    def fold(x: torch.Tensor) -> torch.Tensor:
        return x[:, :4] + x[:, 4:]

    dbp, du1, dxs = r1[:, 0::4], r1[:, 1::4], r1[:, 2::4]
    dtau = r2[:, 0::4] + r2[:, 1::4]
    dtaus = r2[:, 2::4] + r2[:, 3::4]
    zero = torch.zeros_like(dbp)
    dinst = torch.cat([fold(du1), zero[:, :4], fold(dxs), zero, dtau, dtaus, r1[:, 3::4][:, : len(SCALARS)]], 1)
    assert dinst.shape[1] == INST_WIDTH
    dap = torch.stack([dapc, torch.zeros_like(dapc)], -1).view(S, D, 16)
    return dv, dap, dbp.contiguous(), dinst, -fold(dxs)


def _kinetic_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)
    ctx.mark_non_differentiable(output[1])


def _kinetic_backward(ctx, grad, _aux):
    hv, v, ap, bp, inst, *geo = ctx.saved_tensors
    tot, dhv = lattice_backward(hv, v, ap, bp, inst, inst, grad, inst, *geo, False)
    dv, dap, dbp, dinst, _ = _unpack(tot, hv.shape[1])
    return dhv, dv, dap, dbp, dinst, *([None] * len(GEOMETRY))


def _detected_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output)


def _finite(grad: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    fin = torch.isfinite(lse)
    return torch.stack([torch.where(fin, grad, 0.0), torch.where(fin, lse, 0.0)], 1)


def _detected_backward(ctx, grad):
    hv, v, ap, bp, inst, z, *geo, lse = ctx.saved_tensors
    tot, dhv = lattice_backward(hv, v, ap, bp, inst, z, grad.new_zeros((grad.shape[0], 8)), _finite(grad, lse),
                                *geo, True)
    dv, dap, dbp, dinst, dz = _unpack(tot, hv.shape[1])
    return dhv, dv, dap, dbp, dinst, dz, *([None] * len(GEOMETRY))


def _normalise_setup(ctx, inputs, output):
    zm, det, s8, aux, ddet = output
    ctx.save_for_backward(*inputs, zm, det, s8, ddet)
    ctx.mark_non_differentiable(s8, aux, ddet)


def _normalise_backward(ctx, gzm, gdet, _s8, _aux, _ddet):
    hv, v, ap, bp, inst, z, *geo, zm, det, s8, ddet = ctx.saved_tensors
    gzm = torch.zeros_like(zm) if gzm is None else gzm
    gdet = torch.zeros_like(det) if gdet is None else gdet
    fin_d = torch.isfinite(det)
    G = gzm + torch.where(fin_d, gdet, 0.0)[:, None] * torch.where(fin_d[:, None], ddet, 0.0)
    s4 = s8[:, :4] + s8[:, 4:]
    kin = _log_mass(s8)
    on = s4 > 0
    gk = torch.where(s4 >= 1e-38, G * torch.exp(kin - zm) / s4.clamp(min=1e-38), 0.0)
    dz = torch.where(on, G * torch.exp(z - zm), G)
    tot, dhv = lattice_backward(hv, v, ap, bp, inst, zm, torch.cat([gk, gk], 1), _finite(gdet, det), *geo, True)
    dv, dap, dbp, dinst, _ = _unpack(tot, hv.shape[1])
    return dhv, dv, dap, dbp, dinst, dz, *([None] * len(GEOMETRY))


lattice_kinetic.register_autograd(_kinetic_backward, setup_context=_kinetic_setup)
lattice_detected.register_autograd(_detected_backward, setup_context=_detected_setup)
lattice_normalise.register_autograd(_normalise_backward, setup_context=_normalise_setup)


def _rows(box: LatticeBox, on: torch.Tensor | None = None):
    nh = box.ii[:, 0].long()
    n = torch.where(box.ok if on is None else box.ok & on, box.ncombo * nh, 0)
    total = int(n.sum())
    rs, rl, _, _ = segments(n, total)
    nhr = nh[rs]
    cb = torch.div(rl, nhr, rounding_mode="floor")
    j = rl - cb * nhr
    bi = cb * nhr + j
    keep = (box.reach[box.il[rs, 1] + bi] == 0) & (box.sel[box.il[rs, 0] + bi] == 0)
    return rs, cb, j, box.ii[rs, 1].long() + cb, keep


def _reference(box: LatticeBox, hv, V, ap, bp, inst, z=None):
    S = inst.shape[0]
    rs, cb, j, g, keep = _rows(box)
    ci, cf, ifl = box.ci[g].long(), box.cf[g], box.ifl[rs]
    ok0 = keep & (j >= ci[:, 0]) & (j <= ci[:, 1])
    ok1 = keep & (j >= ci[:, 2]) & (j <= ci[:, 3])
    at = torch.stack([(j >= ci[:, 4]) & (j <= ci[:, 5]), (j >= ci[:, 6]) & (j <= ci[:, 7])], 1).float()
    jf = j.float()
    nhm1 = (box.ii[rs, 0] - 1).float()
    rest = nhm1 - jf
    phi = torch.stack([torch.ones_like(jf), torch.log1p(jf), (j > 0).float(), torch.log1p(rest.clamp(min=0)),
                       (rest > 0).float(), jf], 1)
    pre = gather(hv, g) + torch.einsum("rk,rkd->rd", phi, V[rs, :6])
    gl = F.gelu(pre)
    raw = torch.einsum("rd,rdc->rc", gl, ap[rs][:, :, 0::2]) + bp[rs]
    pos = (torch.stack([cf[:, 0], cf[:, 1]], 1) + jf[:, None] * ifl[:, :1]).clamp(0, 1) * (RHO_KNOTS - 1)
    tent = torch.relu(1 - (pos[..., None] - torch.arange(RHO_KNOTS, dtype=pos.dtype, device=pos.device)).abs())
    row = inst[rs]
    gb = (tent * row[:, None, 20:28]).sum(-1) + row[:, 36:37] * at
    gs = (tent * row[:, None, 28:36]).sum(-1) + row[:, 37:38] * at
    u1 = row[:, 0:4]
    raw = raw + (gb[:, :, None] + gs[:, :, None] * u1[:, None, :]).reshape(-1, 8)
    valid = torch.stack([ok0, ok1], 1)[:, :, None].expand(-1, 2, 4).reshape(-1, 8)
    c = 30 * torch.tanh(raw / 30)
    if z is None:
        tot = segment_pool(torch.where(valid, torch.exp(c), 0.0), rs, S)
        s4 = tot[:, :4] + tot[:, 4:]
        absmax = torch.where(valid, raw.detach().abs(), 0.0).amax() if raw.numel() else raw.new_zeros(())
        top = torch.full((S,), -torch.inf, device=c.device).scatter_reduce(
            0, rs, torch.where(valid, c.detach(), -torch.inf).amax(1), "amax")
        return torch.where(s4 > 0, torch.log(s4.clamp(min=1e-38)), -torch.inf), absmax, top
    x = (c.view(-1, 2, 4) - z[rs][:, None, :] + row[:, None, 8:12])
    logp = torch.logsumexp(x, -1)
    sign, ch, has = ifl[:, 1], ifl[:, 2], ifl[:, 3]
    th = torch.as_tensor(np.float32(ISOTOPES[I_H]), dtype=torch.float32, device=jf.device)
    hp, hc = (jf + sign).clamp(min=0), (jf + ch).clamp(min=0)
    prot = cf[:, 2:8] + hp[:, None] * th
    carr = cf[:, 8:14] + hc[:, None] * th

    def cen(s):
        r1, s1, r1sq, s1r1, r2, s2 = s.unbind(1)
        pairs = 0.5 * (r1 * r1 - r1sq)
        pairs = torch.where(pairs.abs() <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
        w2 = r2 + pairs
        one = torch.where(r1 > 0, s1 / torch.where(r1 > 0, r1, 1.0), C13_DELTA)
        two = torch.where(w2 > 0, (s2 + s1 * r1 - s1r1) / torch.where(w2 > 0, w2, 1.0), 2 * C13_DELTA)
        return torch.stack([one, two], 1), torch.stack([r1, w2], 1)

    (pc, pw), (cc, _) = cen(prot), cen(carr)
    apart = (has[:, None] > 0) & (pw > SATELLITE_MIN) & ((cc - pc).abs() > CENTROID_TOL)
    sc = has[:, None] * ifl[:, 7:10]
    q3 = slice(0, 6, 2)
    ion = torch.stack([cf[:, 2:8][:, q3] + (jf + sign)[:, None] * th[q3],
                       cf[:, 2:8][:, q3] + (jf + ch)[:, None] * th[q3] + sc], 1)

    def w12(s):
        r1, r1sq, r2 = s.unbind(-1)
        pairs = 0.5 * (r1 * r1 - r1sq)
        pairs = torch.where(pairs.abs() <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
        return r1.clamp(min=0), (r2 + pairs).clamp(min=0)

    f1, f2 = w12(ion)
    l1, l2 = w12(ifl[:, None, 4:7] - ion)
    t1, t2 = torch.exp(row[:, 40:41]), torch.exp(row[:, 41:42])
    i0 = 1 + t1 * l1 + t2 * l2
    i1 = f1 * (t1 + t2 * l1)
    i2 = t2 * f2
    share = torch.log(torch.stack([i0, i1, i2], -1).clamp(min=1e-30)) - torch.log(i0 + i1 + i2)[..., None]
    logq = logp[..., None] + share
    det = logq + F.logsigmoid((logq - row[:, 38, None, None]) / torch.exp(row[:, 39, None, None]))
    ov = torch.stack([ok0, ok1], 1)[..., None].expand(-1, 2, 3).clone()
    ov[:, 0, 1:] &= ~apart
    xr = torch.where(ov, det, -1e30).flatten(1)
    rowl = torch.logsumexp(xr, 1)
    top = torch.full((S,), -1e30, device=rowl.device).scatter_reduce(0, rs, rowl.detach(), "amax")
    tot = segment_pool(torch.where(ov.any(1).any(1), torch.exp(rowl - top[rs]), 0.0)[:, None], rs, S)[:, 0]
    return torch.where(tot > 0, torch.log(tot.clamp(min=1e-38)) + top, -torch.inf)


def unseen_rows(box: LatticeBox, on: torch.Tensor | None = None, items: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor]:
    rs, cb, j, g, keep = _rows(box, on)
    ci = box.ci[g].long()
    on = keep & (((j >= ci[:, 0]) & (j <= ci[:, 1])) | ((j >= ci[:, 2]) & (j <= ci[:, 3]))) if items else keep
    rs, cb, j = rs[on], cb[on], j[on]
    u = _digits(cb, box.M[rs], box.stride[rs])
    u[:, I_H] = j
    return rs, u


class ExactLatticeNorm:
    def __init__(self, head, psi: torch.Tensor, box: LatticeBox):
        self.head, self.psi, self.box = head, psi, box
        self.absmax = psi.new_zeros(())
        self.unseen_max = torch.full(box.ok.shape, -torch.inf, device=psi.device)
        self.overflow = box.overflow
        self._tables = None

    @full_precision
    def tables(self, inst: torch.Tensor, cls: torch.Tensor):
        if self._tables is not None and self._tables[0] is inst and self._tables[1] is cls:
            return self._tables[2]
        head, box = self.head, self.box
        w1, b1 = head.e[0].weight.float(), head.e[0].bias.float()
        w2, b2 = head.e[2].weight.float(), head.e[2].bias.float()
        hv = lattice_hv(w1[:, head.norm_feat_cols].t().contiguous(), box.gc, box.im, box.imass, head.norm_masses)
        C = w1.shape[1] - N_FEAT
        hcols = [I_H, E + I_H, 2 * E + I_H, 3 * E + I_H]
        v0 = b1 + F.one_hot(cls, C).float() @ w1[:, N_FEAT:].t()
        rows = [v0] + [w1[:, k].expand_as(v0) for k in hcols] + [box.hscale[:, None] * w1[:, 4 * E]]
        V = torch.stack(rows + [torch.zeros_like(v0)] * 2, 1)
        pick = head.norm_block_rows
        wsel = torch.cat([head.block.weight.float()[pick], head.shared.weight.float()])
        bsel = torch.cat([head.block.bias.float()[pick], head.shared.bias.float()])
        psi = self.psi[box.mol]
        A = torch.einsum("td,sd,de->ste", wsel, psi, w2)
        beta = (psi * b2) @ wsel.t() + bsel
        u1, u2, r = inst[:, 0:4], inst[:, 4:8], inst[:, 12:20]
        S = inst.shape[0]
        one, zero = torch.ones_like(u1), torch.zeros_like(u1)

        def cols(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.cat([a, b], 1)[:, None]

        B = torch.cat([cols(one, zero), cols(zero, one), cols(u1, zero), cols(zero, u1), cols(-u1, -u1),
                       cols(-u2, -u2), r[:, :, None].expand(S, r.shape[1], 8)], 1)
        apc = torch.einsum("std,stc->sdc", A, B)
        ap = torch.stack([apc, torch.zeros_like(apc)], -1).reshape(S, -1, 16)
        bp = torch.einsum("st,stc->sc", beta, B)
        out = (hv, V, ap.contiguous(), bp)
        self._tables = (inst, cls, out)
        return out

    @full_precision
    def kinetic(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hv, V, ap, bp = self.tables(inst, cls)
        box = self.box
        if inst.device.type != "cuda":
            kin, self.absmax, self.unseen_max = _reference(box, hv, V, ap, bp, inst)
            return kin, self.absmax
        s8, aux = lattice_kinetic(hv, V, ap, bp, inst, *(getattr(box, k) for k in GEOMETRY))
        self._monitors(aux)
        return _log_mass(s8), self.absmax

    def _monitors(self, aux: torch.Tensor):
        self.absmax = aux[:, 0].clamp(min=0).amax()
        self.unseen_max = torch.where(aux[:, 1] > -1e29, aux[:, 1], -torch.inf)

    @full_precision
    def detected(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        hv, V, ap, bp = self.tables(inst, cls)
        box = self.box
        if inst.device.type != "cuda":
            return _reference(box, hv, V, ap, bp, inst, z)
        return lattice_detected(hv, V, ap, bp, inst, z.float().contiguous(), *(getattr(box, k) for k in GEOMETRY))

    @full_precision
    def normalise(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        hv, V, ap, bp = self.tables(inst, cls)
        box = self.box
        z = z.float()
        if inst.device.type != "cuda":
            kin, self.absmax, self.unseen_max = _reference(box, hv, V, ap, bp, inst)
            zm = merge(z, kin)
            return zm, _reference(box, hv, V, ap, bp, inst, zm)
        zm, det, _, aux, _ = lattice_normalise(hv, V, ap, bp, inst, z.contiguous(), *(getattr(box, k) for k in GEOMETRY))
        self._monitors(aux)
        return zm, det


FLAG_NATS = 0.05


class ExactCheck(NamedTuple):
    kinetic: torch.Tensor
    detected: torch.Tensor
    gap: torch.Tensor
    kinetic_share: torch.Tensor
    detected_share: torch.Tensor | None
    flagged: torch.Tensor


def _canonical_mass(u: torch.Tensor) -> torch.Tensor:
    masses = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64, device=u.device)
    m = torch.zeros(u.shape[0], dtype=torch.float64, device=u.device)
    for e in range(E):
        m = m + u[:, e].double() * masses[e]
    return m


def _none(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > -1e29, x, -torch.inf)


def _gap(exact: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
    both = torch.isfinite(exact) & torch.isfinite(used)
    d = torch.where(both, (exact - used).abs(), torch.where(torch.isfinite(exact) == torch.isfinite(used), 0.0, torch.inf))
    return d if d.dim() == 1 else d.amax(1)


@torch.no_grad()
def exact_check(norm: ExactLatticeNorm, em, batch: dict[str, torch.Tensor], inst: torch.Tensor, cls: torch.Tensor,
                z: torch.Tensor, kinetic: torch.Tensor, detected: torch.Tensor, on: torch.Tensor,
                log_items: torch.Tensor | None = None, chunk_rows: int = 1 << 21) -> ExactCheck:
    box, head = norm.box, norm.head
    S = inst.shape[0]
    dev = inst.device
    n = torch.where(box.ok & on, box.ncombo * box.ii[:, 0].long(), 0).cpu()
    kin = torch.full((S, N_ENERGIES), -torch.inf, device=dev)
    det = torch.full((S,), -torch.inf, device=dev)
    chunk, rows = [], 0
    todo = torch.nonzero(n).flatten().tolist()
    for k, i in enumerate(todo):
        chunk.append(i)
        rows += int(n[i])
        if k + 1 < len(todo) and rows + int(n[todo[k + 1]]) <= chunk_rows:
            continue
        mask = torch.zeros(S, dtype=torch.bool, device=dev)
        mask[chunk] = True
        rs, u = unseen_rows(box, mask, items=False)
        if len(u):
            ones = torch.ones(len(u), dtype=torch.bool, device=dev)
            mass = _canonical_mass(u)
            terms, _ = head.rows(norm.psi, u, mass, box.M[rs], box.mol[rs], cls[rs], ones)
            nb = {"row_spec": rs, "row_mass": mass, "row_h": u[:, I_H], "row_o": u[:, I_O],
                  "row_formula": torch.arange(len(u), device=dev), "row_lattice": ones}
            nr = NormaliserRows(em, batch | {"table_vec": u}, nb, torch.zeros(len(u), device=dev))
            ck, _ = nr.kinetic(terms, inst, cls)
            kin = torch.where(mask[:, None], _none(ck), kin)
            det = torch.where(mask, _none(nr.detected(terms, inst, cls, z)), det)
        chunk, rows = [], 0
    on = on & box.ok
    gap = torch.where(on, torch.maximum(_gap(kin, kinetic), _gap(det, detected)), 0.0)
    kshare = torch.where(on[:, None], torch.exp(kin - z), torch.nan)
    dshare = None
    if log_items is not None:
        dshare = torch.where(on, torch.exp(det - torch.logaddexp(log_items, det)), torch.nan)
    return ExactCheck(kin, det, gap, kshare, dshare, (gap > FLAG_NATS).sum())
