"""S's exact unseen-lattice normaliser (`contracts.LatticeNorm`): per instance, every unseen lattice row's plain
items summed into the energy softmax's normaliser and the likelihood's item normaliser, enumerated on the device and
never materialised. Owner: the S builder.

The rows. An instance (molecule c with formula M, spectrum x) holds the box u <= M (`casmi.omni.lattice`'s lattice:
heavy combination, the mixed-radix index over M's non-H elements with the first element slowest, times the H count
j, the fastest digit). Its unseen rows are the box less the rows a fragment row of c reaches (`lattice`'s (a): every
formula row f of c, H shift s of `H_SHIFTS` and water loss l < N_LOSS with l <= f_O) and less its selected rows (the
lattice rows it ships, `contracts.lattice_index`'s lattice_seen), each with weight 1. A row's plain item in column k
(0 the proton, 1 the carrier) is valid as `gpumatch.item_table` has it (n_H + dh_k >= 0, 1 < m <= the precursor cap);
a row with none emits nothing. `kinetics.NormaliserRows` over the same rows, materialised, is the oracle.

What values a row: `structure.LatticeHead`, psi(c) * e(u, a), read through its five class-block terms (alpha and
kappa of the two plain items, E) and its shared ones (eta, w). The head's first layer is additive in per-element
features, so its pre-activation is a per-(instance, heavy combination) table `hv` (`lattice_hv`: the combination's
features times the layer's heavy columns) plus a per-instance function of j alone (`V`, six rows against
phi(j) = 1, log1p(j), j > 0, log1p(M_H - j), M_H - j > 0, j); and everything after the GELU is linear up to the
kinetic logit's soft cap, so the structure part of a row's (item, energy) logits is GELU(pre) times one per-instance
(d_psi, 8) matrix `ap` plus `bp`, which carries psi, the head's last layers and the acquisition's u1, u2 and r. The
rest of the raw logit is the precursor-ratio terms (`kinetics.hat` of tau and tau', and the precursor bin), added
per item. The tables are torch (autograd carries their gradients to the head, psi and the acquisition); the kernel
sees only them.

The kernel (`_lattice_kernel`). Programs are (instance, run of heavy combinations) pairs, about `ROWS` padded rows
each, in tiles of BC combinations x BJ H counts, on a persistent grid; the instance's per-combination geometry
(`_combo_kernel`: its valid and at-precursor H intervals per column, its isotope sums, its precursor ratio at j = 0)
is tabulated once a step. MODE 0 (the kinetic pass) sums exp(c) per (item, energy) column, which needs no running
maximum (|c| <= 30); MODE 1 (the detected pass) takes the full z and accumulates lane-wise, online, the
log-sum-exp of the detected log shares (`kinetics.Emission._detected` with `isotope_shares` and `sub_rows`' column
rule) and its gradient in z; MODES 2 and 3 are the backward, recomputing the forward per row, MODE 3 of both
passes at once. A program's results are per-program partials, reduced per instance over its program span by
`_span_kernel` (deterministic, atomic-free), and a heavy combination's pre-activation gradient is owned by one
program. `lattice_normalise` is the hook's whole use: both passes, the merge between them (`merge`) and one
backward pass (MODE 3, the kinetic sums' gradient arriving through the merged z); `lattice_kinetic` and
`lattice_detected` are the passes alone.

Precision. Validity and the at-precursor test are float64 and exact but for the order of the heavy mass's terms (the
host's canonical `lattice.mass` adds H between C and N; here the heavy terms are summed first): the two can disagree
only for an item within a float64 ulp of the precursor cap or window, which no real row is. Everything else is
float32 as in the oracle; `sub_rows`' column decision (whose float64 centroids select a satellite's columns) is
float32 here, so it can differ only for a row within float32 rounding of a 1e-3 threshold.
"""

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

from casmi.chem import ELECTRON, ELEMENT_MASSES, ELEMENTS
from casmi.e2s.gpumatch import segments
from casmi.forward.data import H_SHIFTS, I_H, I_O, ITEMS, M_H, MATCH_ABS, MATCH_PPM, N_LOSS
from casmi.forward.isotopes import C13_DELTA, ISOTOPES
from casmi.forward.kinetics import (
    CENTROID_TOL,
    INST_LAYOUT,
    INST_WIDTH,
    N_ENERGIES,
    RHO_KNOTS,
    SATELLITE_MIN,
    NormaliserRows,
)
from casmi.forward.kinetics import merge_normaliser as merge
from casmi.kernels.gather import gather, segment_pool

E = len(ELEMENTS)
H_MASS = float(ELEMENT_MASSES[I_H])  # the H atom of `lattice.mass` (the proton column's delta is M_H: the same mass)
N_FEAT = 4 * E + 1  # the head's per-element features and the mass share (`LatticeHead`'s, before the class one-hot)
# The two plain items (H shift 0, no water loss; proton, carrier), as `gpumatch.columns` lays items out.
PLAIN = tuple(j for j in range(ITEMS) if j // (N_LOSS * 2) - len(H_SHIFTS) // 2 == 0 and (j // 2) % N_LOSS == 0)
# Rows of the head's block and shared projections the plain items read: alpha_0, alpha_1, kappa_0, kappa_1, E; eta, w.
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
# The head's heavy features (`LatticeHead.rows`' columns but H's, which `V` carries), compact: per heavy element
# log1p(u), u > 0, log1p(M - u), M - u > 0, then the heavy mass share.
FEAT_COLS = tuple(kind * E + e for e in HEAVY for kind in range(4)) + (4 * E,)
NF = len(FEAT_COLS)
NHP = 1 << (NH - 1).bit_length()  # heavy elements padded to a power of two, the share in the first pad's place
NFP = 4 * NHP
assert NHP > NH
HV_BLOCK = 128  # instance combinations a block of the pre-activation table


class Tile(NamedTuple):
    """A pass's tiling: bc heavy combinations x bj H counts a tile, its warps, and the float32 arithmetic of its
    logits' dot and of the backward's."""

    bc: int
    bj: int
    warps: int
    dot: str
    dot_b: str = "ieee"


# Per MODE (`_lattice_kernel`); programs hold about ROWS padded rows, whole tiles of every pass.
TILES = {0: Tile(32, 4, 4, "tf32x3"), 1: Tile(32, 4, 4, "tf32x3"), 2: Tile(8, 8, 4, "tf32x3"),
         3: Tile(8, 8, 4, "tf32x3")}
ROWS = 4096
GRID_PER_SM = 8


def _program_tile() -> tuple[int, int]:
    """The programs' combination multiple and H-count padding: every pass's tile fits whole."""
    return max(t.bc for t in TILES.values()), max(t.bj for t in TILES.values())
ISO32 = np.zeros((E, 8), np.float32)
ISO32[:, :6] = ISOTOPES
_ISO_H = [float(x) for x in ISOTOPES[I_H].astype(np.float32)]  # H's R1, S1, R1SQ, S1R1, R2, S2 (float32)
TH_R1, TH_S1, TH_R1SQ, TH_S1R1, TH_R2, TH_S2 = (tl.constexpr(x) for x in _ISO_H)
HMASS = tl.constexpr(H_MASS)
C13 = tl.constexpr(C13_DELTA)
SAT_MIN = tl.constexpr(SATELLITE_MIN)
CEN_TOL = tl.constexpr(CENTROID_TOL)
LOG_FLOOR = tl.constexpr(1e-30)  # `order_log_shares`' floor
NEG = tl.constexpr(-1e30)


def full_precision(fn):
    """`fn` with autocast off (the op's float32 and float64 arithmetic is its own, whatever region calls it)."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return fn(*args, **kwargs)
    return run


CONSTANTS = ("masses", "iso", "shifts", "block_rows", "feat_cols")


def constants() -> dict[str, torch.Tensor]:
    """The op's constant tables, for a module to hold as buffers (a host constant copied in a step breaks CUDA
    graph capture): the element masses (float64), the isotope sums' table (E, 8) float32 (`ISO32`), the H shifts,
    the head's block rows the plain items read (`BLOCK_ROWS`) and its first layer's heavy feature columns
    (`FEAT_COLS`)."""
    return {"masses": torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64), "iso": torch.as_tensor(ISO32),
            "shifts": torch.as_tensor(H_SHIFTS, dtype=torch.int64),
            "block_rows": torch.as_tensor(BLOCK_ROWS, dtype=torch.int64),
            "feat_cols": torch.as_tensor(FEAT_COLS, dtype=torch.int64)}


def program_capacity(box: int, combos: int, spectra: int) -> int:
    """Programs a batch of `box` rows and `combos` heavy combinations over `spectra` instances can need: each but an
    instance's last covers at least ROWS / 2 padded rows, and padding adds under a tile's H counts a combination."""
    _, bj = _program_tile()
    return 2 * (box + (bj - 1) * combos) // ROWS + spectra


# ---------------------------------------------------------------------------------------------------- geometry


class LatticeBox(NamedTuple):
    """One batch's unseen-lattice geometry (no gradient), built by `lattice_box`. Per instance (S): `ii` int32 (H
    counts nh, instance-combination offset, its programs' span [start, end)), `il` int64 (box offsets in the
    selected and the reach masks), `ifl` float32 (h mass / pmz, charge sign, carrier H, has a carrier, the
    precursor's R1, R1SQ, R2, the carrier's (H-less) R1, R1SQ, R2), `im` int32 (its formula, then its mixed-radix
    strides), `imass` float64 (the molecule's mass), `mol`, `hscale` (H mass over the molecule's), `ok`
    (enumerated: real and within the capacities), `M` and `stride` (int64), `ncombo`. Per program (P): `prog` int32
    (instance or S, first and end combination), `prog_inst` int64, `nprog` (1,) int32 the real ones. Per instance
    combination (NC): `gc` int32 (instance or S, local combination), `ci` int32 (valid and at-precursor H intervals
    per column), `cf` float32 (precursor ratio at j = 0 per column, the heavy part's isotope sums, its sums with the
    carrier). `reach`, `sel` uint8 masks. `overflow` () int64 real instances dropped."""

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
    """Per formula (n, E) int64: mixed-radix strides over its non-H elements (the first the slowest; any value for
    H and absent elements, whose digit is 0), its heavy combinations and H counts."""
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
    """The batch's `LatticeBox`. `batch` the expanded batch (`gpumatch.expand`'s two dicts merged: formula_vec,
    inst_mol_formula, spec_*, adduct_id), `v` the host fields (i_mol, m_formulas, lattice), `index` with
    `lattice_index`'s (lattice_inst, lattice_seen) and `structure_index`'s (formula_mol), `tables` on the device:
    rung 2's `adduct_tables` (carrier float64, has_carrier, delta float64) and `constants()`, `mols` the molecule
    capacity, `box_cap` and `combo_cap` `OmniShape.lattice_box` and `lattice_combos`. Autocast off: the isotope
    sums are float32 as the oracle's."""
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
    cpp = bc * torch.clamp(ROWS // (bc * bj * njb), min=1)  # combinations a program
    nprog = (ncombo + cpp - 1) // cpp
    P = program_capacity(box_cap, combo_cap, S)
    fits = (_cumoff(ncombo)[1] <= combo_cap) & (_cumoff(box)[1] <= box_cap) & (_cumoff(nprog)[1] <= P)
    ok = real & (ncombo > 0) & (torch.cumprod(fits.long(), 0) > 0)  # a prefix-closed cut
    overflow = (real & (ncombo > 0) & ~ok).sum()
    ncombo, box, nprog = (torch.where(ok, n, 0) for n in (ncombo, box, nprog))
    ioff, _ = _cumoff(ncombo)
    iboff, _ = _cumoff(box)
    pstart, pend = _cumoff(nprog)

    # Molecules: their formula, box and combinations, those of an enumerated instance alone.
    used = torch.zeros(mols + 1, dtype=torch.bool, device=dev).scatter_(0, torch.where(ok, mol, mols), True)[:mols]
    mM = torch.zeros(mols + 1, E, dtype=torch.long, device=dev).scatter_(
        0, torch.where(ok, mol, mols)[:, None].expand(S, E), M)[:mols]
    m_stride, m_ncombo, m_nh = _radix(mM)
    m_ncombo = torch.where(used, m_ncombo, 0)
    mboff, _ = _cumoff(m_ncombo * m_nh)

    # Programs.
    ps, pl, pv, _ = segments(nprog, P)
    pinst = torch.where(pv, ps, S)
    c0 = pl * cpp[ps]
    c1 = torch.minimum(c0 + cpp[ps], ncombo[ps])
    prog = torch.stack([pinst, torch.where(pv, c0, 0), torch.where(pv, c1, 0)], 1).int()
    nprog_total = nprog.sum().reshape(1).int()

    # Per instance acquisition geometry.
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
    q3 = slice(0, 6, 2)  # R1, R1SQ, R2 (a slice: an index list is a host copy, which breaks graph capture)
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

    # Per instance combination: its geometry.
    gs, gl, gv, _ = segments(ncombo, combo_cap)
    gi = torch.where(gv, gs, S)
    gc = torch.stack([gi, gl], 1).int()
    ci, cf = lattice_combos(gi, gl, M.int(), stride.int(), carrier.float(), pf, pi, mass64, tables["iso"])

    # The reach mask (per molecule) and the selected mask (per instance).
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
    """A row's plain ion m/z: (heavy mass + j H + the column's delta) less the charge's electrons, float64."""
    return ((hm + j.to(tl.float64) * HMASS) + delta) - qe


@triton.jit
def _first(hm, est, lo_bound, hi_bound, delta, qe, ref, STRICT: tl.constexpr):
    """The least j in [lo_bound, hi_bound + 1] with ion(j) > ref (STRICT) or >= ref, from an estimate off by at
    most one either way (the ion rises with j)."""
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
    """The greatest j in [lo_bound - 1, hi_bound] with ion(j) <= ref."""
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
    """Per instance combination g (instance GI[g], or S; local combination GC[g]): its heavy digits' mass and isotope
    sums (with and without the carrier), its plain items' valid H intervals and at-precursor intervals per column
    (exact float64 tests), and its precursor ratio at j = 0. Real combinations come first: a block whose first is
    padding is left unwritten."""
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
        # `at` reads the subtraction as the oracle writes it: |m - pmz| <= tol; the bounds above test m against
        # pmz +- tol, which rounds alike but for ulps at the window's edge (the module docstring's one inexactness)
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
    tl.store(row + 2 + q, tl.where(m[:, None], h6, 0.0), mask=six)  # R1, S1, R1SQ, S1R1, R2, S2
    tl.store(row + 8 + q, tl.where(m[:, None], c6, 0.0), mask=six)
    tl.store(row + 14 + q, tl.zeros((B, 8), tl.float32), mask=two)


@triton_op("casmi::lattice_combos", mutates_args={})
def lattice_combos(gi: torch.Tensor, gc: torch.Tensor, im: torch.Tensor, ist: torch.Tensor, icar: torch.Tensor,
                   pf: torch.Tensor, pi: torch.Tensor, mass: torch.Tensor, iso: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per instance combination (`_combo_kernel`): ci (NC, 8) int32 (lo_0, hi_0, lo_1, hi_1 the valid H counts
    per column; alo_0, ahi_0, alo_1, ahi_1 the at-precursor ones) and cf (NC, 16) float32 (precursor ratios at
    j = 0 per column; heavy isotope sums; heavy isotope sums with the carrier, clamped). Padding rows: empty ones
    (on the GPU, those past the last real block unwritten)."""
    NG = gi.shape[0]
    ci = torch.empty(NG, 8, dtype=torch.int32, device=gi.device)
    cf = torch.empty(NG, 16, dtype=torch.float32, device=gi.device)
    if NG:
        wrap_triton(_combo_kernel)[(triton.cdiv(NG, 128),)](
            gi, gc, im, ist, icar, pf, pi, mass, iso, ci, cf, NG, im.shape[0], E, I_H, 128)
    return ci, cf


def _digits(c: torch.Tensor, M: torch.Tensor, stride: torch.Tensor) -> torch.Tensor:
    """(n, E) int64 heavy digits of local combinations `c` under per-row formulas and strides (H column 0)."""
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
    """Instance combinations g's heavy features ((len(g), 4 NHP_) in `FEAT_COLS`' order, 0 past them and for
    padding rows) and whether each is real."""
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
    # join's new axis is the last: join(join(a, c), join(b, d)) lays a, b, c, d at 4k + 0..3
    return tl.reshape(tl.join(tl.join(lu, lr), tl.join(pu, pr)), (g.shape[0], 4 * NHP_)), m


@triton.jit
def _hv_kernel(WX, GC, IM, IMASS, MASS, HV, DHV, DWX, NG, S, GRID, D: tl.constexpr, E_: tl.constexpr,
               IH: tl.constexpr, NH_: tl.constexpr, NHP_: tl.constexpr, NF_: tl.constexpr, B: tl.constexpr,
               BACKWARD: tl.constexpr):
    """The pre-activation table's heavy part, per instance combination its features times the head's heavy
    columns (HV (NG, D)); or BACKWARD, per program the features' transposed product with DHV (DWX (GRID, NFP_,
    D)). Persistent over blocks of B instance combinations; real ones come first, so a block whose first is
    padding ends the walk."""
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
    """(NG, D) per instance combination (`LatticeBox.gc`) its heavy features (`FEAT_COLS`, of its instance's
    formula `im` and molecule mass `imass`) times `wx` (NF, D), the head's first layer's heavy columns: the
    pre-activation's per-combination part. Padding rows: 0 (on the GPU, those past the last real block
    unwritten)."""
    hv = wx.new_empty((gc.shape[0], wx.shape[1]))
    if gc.shape[0]:
        _hv_launch(wx, gc, im, imass, mass, hv, hv, hv, _hv_grid(gc), False)
    return hv


@triton_op("casmi::lattice_hv_backward", mutates_args={})
def lattice_hv_backward(dhv: torch.Tensor, gc: torch.Tensor, im: torch.Tensor, imass: torch.Tensor,
                        mass: torch.Tensor) -> torch.Tensor:
    """`lattice_hv`'s gradient into wx (NF, D) from its output's `dhv` (rows of padding combinations unread):
    per program partials, summed in a fixed order."""
    D = dhv.shape[1]
    if not gc.shape[0]:
        return dhv.new_zeros((NF, D))
    grid = _hv_grid(gc)
    part = dhv.new_empty((grid, NFP, D))
    _hv_launch(dhv, gc, im, imass, mass, dhv, dhv, part, grid, True)
    return part.sum(0)[:NF]


def _features_cpu(gc: torch.Tensor, im: torch.Tensor, imass: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """`_features` in torch: (NG, NF)."""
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


# ------------------------------------------------------------------------------------------------------ kernel


@triton.jit
def _weights(r1, r1sq, r2):
    """`isotopes.weights`: W1, W2 from the R1, R1SQ, R2 sums (the pair term's cancellation rule included)."""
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
    """`sub_rows`' satellites +1, +2 whose proton-column centroid is apart from the carrier's (where both are
    material): then the carrier column's alone. hp, hc the H counts of the proton and carrier ions (clamped)."""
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
    """`isotopes.order_log_shares`' terms of an item ion with sums (r1, r1sq, r2) under a precursor with
    (pr1, pr1sq, pr2): i0, i1, i2, their total and the clamped weights f1, f2, l1, l2."""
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
    """An order's detected log mass (`kinetics.Emission._detected`: log q + log sigmoid(y), y = (log q - floor) /
    sd), y, and sigma(-y) (d det / d log q = 1 + sigma(-y) / sd)."""
    q = logp + share
    y = (q - lf) * inv_sd
    t = tl.exp(-tl.abs(y))
    return q + tl.minimum(y, 0.0) - libdevice.log1p(t), y, tl.where(y > 0, t, 1.0) / (1.0 + t)


@triton.jit
def _lse_item(x, mask):
    """Per row the log-sum-exp of x's columns under `mask` (four of them, all finite)."""
    m = tl.max(tl.where(mask, x, NEG), 1)
    s = tl.sum(tl.where(mask, tl.exp(x - m[:, None]), 0.0), 1)
    return m + tl.log(s)


@triton.jit
def _share_grads(a0, a1, a2, i0, i1, i2, tot, f1, f2, l1, l2):
    """d/dt1 and d/dt2 of sum_o a_o share_o (share_o = log(max(i_o, floor)) - log(total))."""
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
    """One kernel, four passes (module docstring). MODE 0: per program the (item, energy) columns' sum of exp(c)
    (OUT (P, 8)) and the largest |raw| and the largest capped logit c (AUX (P, 2)). MODE 1: per program the log of
    its detected mass under Z and that log mass's gradient in x = c - z + log pi per column (OUT (P, 9), -inf and
    0 for none). MODE 2: the gradient of the instances' MODE 0 sums from G (S, 8); MODE 3 that and of their
    detected log masses, from LSE (S, 2) per instance the log mass's gradient and the log mass (`lattice_backward`):
    per program partials (OUT (P, PW); `_unpack`) and per instance combination the pre-activation's (DHV)."""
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
            apt = tl.load(AP + i * D * 16 + c16[:, None] + dd[None, :] * 16)  # ap transposed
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
            # The row sums (`_unpack` reads them): r1 per column k at 4k, 4k+1, 4k+2 the raw logit's gradient,
            # it times the column's slope term and the gradient of x (MODE 3), at 4m+3 the per-row SCALARS; r2
            # per knot n at 4n + 0..3 the two items' knot weights times the precursor-ratio terms' gradients.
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
                g = pre * cdf  # GELU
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
                        # Lane-wise online log-sum-exp of the six orders' masses, and of their gradient in x
                        # (sum_o e_o (1 + sigma(-y_o) / sd) times the item's softmax over its energy columns).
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
                        # d det / d log q = 1 + sigma(-y) / sd; / d log_floor = -sigma(-y) / sd; / d log_detect = -sigma(-y) y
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
                    # join's new axis is the last: join(join(a, c), join(b, d)) lays a, b, c, d at 4k + 0..3
                    r1 = tl.join(tl.join(draw, dx), tl.join(draw * gs, s8))
                    r2 = tl.join(tl.join(w0 * dgb0[:, None], w0 * dgs0[:, None]),
                                 tl.join(w1 * dgb1[:, None], w1 * dgs1[:, None]))
                    a_r1 += tl.sum(tl.reshape(r1, (BR, 32)), 0)
                    a_r2 += tl.sum(tl.reshape(r2, (BR, 32)), 0)
                    # The products over rows take the row-indexed operand transposed and the wide one as it is
                    # (a transposed (BR, D) operand costs more than the dot).
                    draw16 = tl.reshape(tl.join(draw, zero8), (BR, 16))
                    a_apt += tl.dot(tl.trans(draw16), g, input_precision=DOTB)
                    dg = tl.dot(draw16, apt, input_precision=DOTB)
                    dpre = dg * (cdf + pre * 0.3989422804014327 * tl.exp(-0.5 * pre * pre))
                    # rows: phi(j) at 0..5 (V's), the tile's combination at 8 + its index (hv's)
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
    """Per instance (axis 0) and block of BF columns (axis 1), over its programs' rows of X (P, F) in order
    (`LatticeBox.ii`'s span): OP 0 their sum, 1 their largest (NEG for none), 2 their log-sum-exp (-inf for none);
    OP 3 (one block) column 0's log-sum-exp L (-inf for none) and the other columns' sum weighted by exp(x_0 - L)
    (per-program normalised gradients of log masses x_0: the total's; 0 for none)."""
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
    """`_span_kernel` over per-program rows x (P,) or (P, F): per instance (S,) or (S, F)."""
    S = ii.shape[0]
    F = x.shape[1] if x.dim() == 2 else 1
    out = x.new_empty((S, F) if x.dim() == 2 else (S,))
    BF = min(256, triton.next_power_of_2(F))
    assert op != 3 or BF >= F
    if S:
        wrap_triton(_span_kernel)[(S, triton.cdiv(F, BF))](x, ii, out, S, F, op, BF)
    return out


def _width(D: int) -> int:
    """A backward program's partials: ap's (D, 8), V's (8, D), and the row sums (`_unpack`)."""
    return 16 * D + 64


def _launch(mode: int, hv, v, ap, bp, inst, z, g, lse, out, aux, dhv, geo):
    prog, nprog, ii, il, ifl, ci, cf, reach, sel = geo
    D = hv.shape[1]
    t = TILES[mode]
    grid = max(1, min(prog.shape[0], GRID_PER_SM * torch.cuda.get_device_properties(hv.device).multi_processor_count))
    wrap_triton(_lattice_kernel)[(grid,)](
        prog, nprog, ii, il, ifl, ci, cf, reach, sel, hv, v, ap, bp, inst, z, g, lse, out, aux, dhv, grid,
        INST_WIDTH, _width(D), D, t.bc, t.bj, mode, t.dot, t.dot_b, num_warps=t.warps)


# The ops' geometry arguments (a `LatticeBox`'s, no gradient), after the differentiable ones.
GEOMETRY = ("prog", "nprog", "ii", "il", "ifl", "ci", "cf", "reach", "sel")


@triton_op("casmi::lattice_kinetic", mutates_args={})
def lattice_kinetic(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                    prog: torch.Tensor, nprog: torch.Tensor, ii: torch.Tensor, il: torch.Tensor, ifl: torch.Tensor,
                    ci: torch.Tensor, cf: torch.Tensor, reach: torch.Tensor, sel: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """MODE 0, per instance: (S, 8) the sum of exp(c) per (item, energy) column and (S, 2) the largest |raw
    logit| and capped logit (NEG for none)."""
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
    """MODE 1, per instance (S,): the log of its rows' detected mass under `z` (-inf for none)."""
    return _detected(hv, v, ap, bp, inst, z, (prog, nprog, ii, il, ifl, ci, cf, reach, sel))[:, 0].contiguous()


def _detected(hv, v, ap, bp, inst, z, geo) -> torch.Tensor:
    """MODE 1 per instance (S, 9): its detected log mass under z (-inf for none), then that log mass's gradient
    in x = c - z + log pi per (item, energy) column (0 for none)."""
    part = hv.new_empty((geo[0].shape[0], 9))
    _launch(1, hv, v, ap, bp, inst, z, inst, inst, part, part, part, geo)
    return _span(part, geo[2], 3)


def _log_mass(s8: torch.Tensor) -> torch.Tensor:
    """The log kinetic mass per energy (S, 4) of the (item, energy) columns' sums (S, 8), -inf for none."""
    s4 = s8[:, :4] + s8[:, 4:]
    return torch.where(s4 > 0, torch.log(s4.clamp(min=1e-38)), -torch.inf)


@triton_op("casmi::lattice_normalise", mutates_args={})
def lattice_normalise(hv: torch.Tensor, v: torch.Tensor, ap: torch.Tensor, bp: torch.Tensor, inst: torch.Tensor,
                      z: torch.Tensor, prog: torch.Tensor, nprog: torch.Tensor, ii: torch.Tensor, il: torch.Tensor,
                      ifl: torch.Tensor, ci: torch.Tensor, cf: torch.Tensor, reach: torch.Tensor, sel: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Both passes and the merge between them (`merge`): per instance z merged with its unseen rows' kinetic mass
    (S, 4) and their detected log mass under it (S,); then (no gradient) MODE 0's sums (S, 8) and aux (S, 2) and
    the detected log mass's gradient in the merged z (S, 4), which the one backward pass reads."""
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
    """MODES 2 and 3: per instance the partials (S, `_width(D)`; `_unpack`) and per instance combination the
    pre-activation gradient (NC, D; padding rows unwritten), of the kinetic sums from their gradient `grad` (S, 8),
    and if `detected` of the detected log masses under `z` too, from `lse` (S, 2) per instance the log mass's
    gradient and the log mass (finite: 0 and 0 for an instance without one)."""
    P, D = prog.shape[0], hv.shape[1]
    part = hv.new_empty((P, _width(D)))
    dhv = torch.empty_like(hv)
    _launch(3 if detected else 2, hv, v, ap, bp, inst, z, grad.contiguous(), lse, part, part, dhv,
            (prog, nprog, ii, il, ifl, ci, cf, reach, sel))
    return _span(part, ii, 0), dhv


SCALARS = ("pb", "pbs", "lf", "ld", "t1", "t2")  # r1's per-row sums at 4m + 3 (`_lattice_kernel`)


def _unpack(tot: torch.Tensor, D: int):
    """The tables' gradients from a backward's per-instance partials (`_lattice_kernel`'s layout): V's, ap's, bp's,
    inst's (its geometric columns: the rest reach it through the tables) and z's."""
    S = tot.shape[0]
    dapc = tot[:, : 8 * D].view(S, D, 8)
    dv = tot[:, 8 * D : 16 * D].view(S, 8, D)
    r1, r2 = tot[:, 16 * D : 16 * D + 32], tot[:, 16 * D + 32 :]

    def fold(x: torch.Tensor) -> torch.Tensor:  # the two items' columns of an energy-indexed partial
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
    """MODE 3's per-instance (S, 2): a detected log mass's gradient and the log mass, 0 and 0 where it is -inf."""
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
    """One pass for both outputs. With G = gzm + gdet ddet (the merged z's whole gradient, through the detected
    mass too) and zm = logaddexp(z, log s4) where s4 > 0: the sums' gradient G exp(kin - zm) / s4 (the clamp's
    region aside), z's G exp(z - zm) (G where there is no kinetic mass), and the detected mass's own under zm."""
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


# --------------------------------------------------------------------------------------------- the reference


def _rows(box: LatticeBox, on: torch.Tensor | None = None):
    """Every box row of the enumerated instances (of those `on` alone, (S,) bool, if given; CPU or small batches):
    instance, local combination, H count, its instance combination, and whether it is unseen (unreached,
    unselected)."""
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
    """The two passes in torch over materialised rows (`_rows`), the kernel's arithmetic (its CPU path and a
    cross-check): kinetic (S, 4), absmax and per instance the largest capped logit (S,) (-inf for none), or
    detected (S,) under `z`."""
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
    raw = torch.einsum("rd,rdc->rc", gl, ap[rs][:, :, 0::2]) + bp[rs]  # (n, 8): column k * 4 + e
    pos = (torch.stack([cf[:, 0], cf[:, 1]], 1) + jf[:, None] * ifl[:, :1]).clamp(0, 1) * (RHO_KNOTS - 1)
    tent = torch.relu(1 - (pos[..., None] - torch.arange(RHO_KNOTS, dtype=pos.dtype, device=pos.device)).abs())  # (n, 2, knots)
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
    logp = torch.logsumexp(x, -1)  # (n, 2)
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
    apart = (has[:, None] > 0) & (pw > SATELLITE_MIN) & ((cc - pc).abs() > CENTROID_TOL)  # (n, 2): orders 1, 2
    sc = has[:, None] * ifl[:, 7:10]
    q3 = slice(0, 6, 2)  # R1, R1SQ, R2
    ion = torch.stack([cf[:, 2:8][:, q3] + (jf + sign)[:, None] * th[q3],
                       cf[:, 2:8][:, q3] + (jf + ch)[:, None] * th[q3] + sc], 1)  # (n, 2, 3)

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
    logq = logp[..., None] + share  # (n, 2, 3)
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
    """Every unseen row (of the instances `on` alone, if given): its instance (n,) and composition (n, E) int64, in
    (instance, combination, H count) order. `items`: only those with a valid plain item by the op's intervals (the
    host lattice's unselected rows); else all of them, for an oracle that applies its own validity (one
    independent of the intervals it verifies)."""
    rs, cb, j, g, keep = _rows(box, on)
    ci = box.ci[g].long()
    on = keep & (((j >= ci[:, 0]) & (j <= ci[:, 1])) | ((j >= ci[:, 2]) & (j <= ci[:, 3]))) if items else keep
    rs, cb, j = rs[on], cb[on], j[on]
    u = _digits(cb, box.M[rs], box.stride[rs])
    u[:, I_H] = j
    return rs, u


# ------------------------------------------------------------------------------------------------------ the op


class ExactLatticeNorm:
    """`contracts.LatticeNorm` over one batch: holds the lattice head and its molecule factors (`psi`, per
    molecule), the batch's `LatticeBox`, and after `kinetic` the unseen rows' largest |raw logit| (`absmax`, ()) and
    per instance their largest capped logit (`unseen_max`, (S,), -inf for none: the monitor against the selected
    rows' log-sum-exp), and the instances the capacities dropped (`overflow`). CUDA tensors run the fused kernel; CPU
    ones `_reference`."""

    def __init__(self, head, psi: torch.Tensor, box: LatticeBox):
        self.head, self.psi, self.box = head, psi, box
        self.absmax = psi.new_zeros(())
        self.unseen_max = torch.full(box.ok.shape, -torch.inf, device=psi.device)
        self.overflow = box.overflow
        self._tables = None

    @full_precision
    def tables(self, inst: torch.Tensor, cls: torch.Tensor):
        """The kernel's differentiable tables (module docstring): hv (instance combinations, D; `lattice_hv`), V (S, 8, D),
        ap (S, D, 16: the (item, energy) columns at even positions), bp (S, 8)."""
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
        V = torch.stack(rows + [torch.zeros_like(v0)] * 2, 1)  # (S, 8, D)
        pick = head.norm_block_rows
        wsel = torch.cat([head.block.weight.float()[pick], head.shared.weight.float()])  # (14, D)
        bsel = torch.cat([head.block.bias.float()[pick], head.shared.bias.float()])
        psi = self.psi[box.mol]  # (S, D)
        A = torch.einsum("td,sd,de->ste", wsel, psi, w2)  # (S, 14, D)
        beta = (psi * b2) @ wsel.t() + bsel  # (S, 14)
        # B (S, N_TERMS, 8): each term's coefficient in column k * 4 + e of the raw logit (`kinetics._kinetics`):
        # alpha_k + w . r + (kappa_k - E) u1_e - eta u2_e
        u1, u2, r = inst[:, 0:4], inst[:, 4:8], inst[:, 12:20]
        S = inst.shape[0]
        one, zero = torch.ones_like(u1), torch.zeros_like(u1)

        def cols(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # (S, 4) per item -> (S, 1, 8)
            return torch.cat([a, b], 1)[:, None]

        B = torch.cat([cols(one, zero), cols(zero, one), cols(u1, zero), cols(zero, u1), cols(-u1, -u1),
                       cols(-u2, -u2), r[:, :, None].expand(S, r.shape[1], 8)], 1)
        apc = torch.einsum("std,stc->sdc", A, B)  # (S, D, 8)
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
        """`kinetic`, `merge` and `detected` in one op with one backward pass: the merged energy normaliser (S,
        N_ENERGIES) and the detected log mass under it (S,); sets the monitors as `kinetic` does."""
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


# ------------------------------------------------------------------------------------------- the exact check


FLAG_NATS = 0.05  # the read-time check's flag: an instance whose exact and used log masses differ by more


class ExactCheck(NamedTuple):
    """`exact_check`'s result, per instance (S): the oracle's log kinetic mass (S, N_ENERGIES) and log detected mass
    (S,) (-inf for none, and for instances not checked), `gap` the largest |exact - used| over the instance's
    outputs in nats (inf where one side is finite and the other not; 0 unchecked), the unseen lattice's shares of
    the energy normaliser (S, N_ENERGIES) and, given the items' log mass, of the item normaliser (S,) (NaN
    unchecked), and `flagged` () int64 the instances with a gap over FLAG_NATS."""

    kinetic: torch.Tensor
    detected: torch.Tensor
    gap: torch.Tensor
    kinetic_share: torch.Tensor
    detected_share: torch.Tensor | None
    flagged: torch.Tensor


def _canonical_mass(u: torch.Tensor) -> torch.Tensor:
    """`lattice.mass` of compositions (n, E): float64, the terms in element order."""
    masses = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64, device=u.device)
    m = torch.zeros(u.shape[0], dtype=torch.float64, device=u.device)
    for e in range(E):
        m = m + u[:, e].double() * masses[e]
    return m


def _none(x: torch.Tensor) -> torch.Tensor:
    """-inf for `NormaliserRows`' -1e30 (its value where an instance's rows hold no valid item)."""
    return torch.where(x > -1e29, x, -torch.inf)


def _gap(exact: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
    both = torch.isfinite(exact) & torch.isfinite(used)
    d = torch.where(both, (exact - used).abs(), torch.where(torch.isfinite(exact) == torch.isfinite(used), 0.0, torch.inf))
    return d if d.dim() == 1 else d.amax(1)


@torch.no_grad()
def exact_check(norm: ExactLatticeNorm, em, batch: dict[str, torch.Tensor], inst: torch.Tensor, cls: torch.Tensor,
                z: torch.Tensor, kinetic: torch.Tensor, detected: torch.Tensor, on: torch.Tensor,
                log_items: torch.Tensor | None = None, chunk_rows: int = 1 << 21) -> ExactCheck:
    """The read-time check (and the op's verifier on real batches): for the instances `on` (S,) bool, their
    unseen rows materialised in chunks of at most about `chunk_rows` box rows (an instance whose box is larger
    alone; every unreached unselected row, the oracle's own `item_table` deciding validity, so the op's intervals
    are checked too) and scored by the oracle, `kinetics.NormaliserRows` (each at log weight 0), against what the
    op gave:
    `kinetic` (S, N_ENERGIES) and `detected` (S,) the norm's outputs under the same acquisition terms `inst`,
    classes `cls` and energy normaliser `z` (the one `detected` read: the items' and the lattice's). `em` the
    kinetics emission (`kinetics.Emission`), `batch` the expanded batch; `log_items` (S,), if given, the item
    normaliser's log mass without the lattice, for the unseen share of the item normaliser."""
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
