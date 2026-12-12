"""Rung 2's emission model: fragment kinetics under an explicit observation model
(docs/history/e2s-target-design-2026-11-15.md, sections 2 and 4), self-contained: `Emission` maps a candidate's
per-formula-row kinetic numbers (`ROW_TERMS`, from any structure trunk; fwd-v2's adapter is
`casmi.forward.model.FormulaKinetics`) and a spectrum's query-side outputs (`SpectrumTerms`, rung 2's from
`Acquisition`; the per-peak noise gate, `casmi.forward.model.PeakNoise`) to each (candidate, spectrum)
log-likelihood. No trunk enters here.

Per item (fragment formula f of a spectrum's molecule, item column i: H shift, water losses, carrier) and acquisition x,
the trunk emits, per adduct class a of the spectrum (`ADDUCT_CLASSES`), an intercept alpha[f, i, a], a column
modulation kappa[f, i, a] and a barrier E[f, a], and per formula a second-axis slope eta_f and a response w_f to the
acquisition embedding r(x). At one collision energy

    logit = alpha - (E - kappa) u1(x) - eta u2(x) + <w, r(x)> + tau_d(rho) + tau'_d(rho) u1(x) + [precursor] (pb + pb' u1)

with u1 = 1 / T a monotone decreasing function of the energy (an effective temperature T of the energy scaled by
the precursor's m/z^gamma, per domain and adduct class; `Acquisition.u1`), u2 a second monotone (increasing) scalar
of the energy, r(x) in R^8 a sum of domain and adduct embeddings (each dropped to its own unknown vector in training; no
library: a library names a dataset, and a test library's row would be its random initialisation), tau_d, tau'_d 8-knot piecewise-linear functions per domain of rho = m_ion / m_precursor, and the
precursor bin a per (domain, class) term for the item at the precursor's m/z. Logits are soft-capped per energy. A
spectrum acquired at several energies (stepped) is the equal mixture of the item distributions at (up to
`N_ENERGIES` of) its energies, each normalised over the spectrum's valid items.

The observation model on top: every item carries its exact +1 and +2 isotopologue sub-items (`casmi.forward.isotopes`:
abundances from the ion's and its neutral loss's composition and the precursor isolation's transmission of the
precursor's isotopologues; centroid masses), a sub-item is detected with probability sigmoid((log q - log f_x) / s_d)
of its share q against the spectrum's detection floor f_x (its weakest kept peak's weight, shifted per domain and by
whether the spectrum was cut to its strongest peaks), and the detected shares are renormalised by the fused
likelihood (`casmi.kernels.match_lik`), whose per-peak noise gate (`casmi.forward.model.PeakNoise`) sees the measured
spectrum and its acquisition only, never the candidate.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENT_INDEX, ELEMENTS, adduct_carrier, parse_adduct
from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import (
    COL_ALL,
    COL_CARRIER,
    COL_EITHER,
    COL_PLAIN,
    SCALE,
    columns,
    item_mz,
    item_table,
)
from casmi.forward.data import C13_SHIFT, I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.forward.isotopes import ISOTOPES, WEIGHT_SUMS, centroids, order_log_shares, pair_weights, weights
from casmi.forward.model import CAP_NEAR, CAP_STATS, LOGIT_CAP, cap_stats, merge_cap
from casmi.forward.peak_mass import bright_absence, retained_peak_mass
from casmi.forward.physics_v5 import _inv_softplus, grass_safe_weights, safe_row_lse, segment_lse_1d
from casmi.kernels import kinetic_rows
from casmi.kernels.gather import gather, segment_amax, segment_pool
from casmi.kernels.item_presence import item_presence
from casmi.kernels.kinetic_rows import FLOOR, kinetic_row_logits
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES

ADDUCT_CLASSES = ("protonated", "metal", "solvent", "deprotonated", "anion")
METALS = frozenset({"Li", "Na", "K", "Rb", "Cs"})
N_ENERGIES = 4  # energies a stepped spectrum's mixture keeps (of up to MAX_CE_VALUES)
ENERGY_KNOTS = (0.0, 10.0, 20.0, 35.0, 50.0, 80.0)  # the temperature ramps' knots (effective energy)
RHO_KNOTS = 8  # tau_d, tau'_d: knots at 0, 1/7, .., 1 of m_ion / m_precursor
R_DIM = 8  # the acquisition embedding r(x)
CLASS_OUT = 2 * ITEMS + 1  # per adduct class: alpha (ITEMS), kappa (ITEMS), E
ROW_TERMS = len(ADDUCT_CLASSES) * CLASS_OUT + 1 + R_DIM  # + eta, w: `Emission`'s row terms
MAX_PEAKS = 128  # kgroups' and ksel's peak cut (`casmi.e2s.kpack.PackedSpectra.build`): this many peaks, cut
# A satellite's centroid is its carrier ion's; where the protonated ion's differs by more than this (Da: K, Cl, Br
# carriers' +2), the proton columns have no satellite of that order (`isotope_rows`).
CENTROID_TOL = 1e-3
SATELLITE_MIN = 1e-3  # ... and where the protonated ion's order weighs this much of its monoisotope (else negligible)
ISOTOPE_ORDERS = 3  # monoisotopic, +1, +2
# Domains whose energies are in eV (laboratory frame, so scaled by the precursor's mass): the rest report NCE.
EV_DOMAINS = frozenset({"timstof", "qtof", "qqq"})
INVALID = -1e4  # the logit of an invalid item (an exact zero under exp in float32)
# The fused row path's layout (`casmi.kernels.kinetic_rows`, which hard-codes it): the same as the dense path's.
assert (N_ENERGIES, R_DIM, RHO_KNOTS, len(ADDUCT_CLASSES), ROW_TERMS, INVALID) == (
    kinetic_rows.K_E, kinetic_rows.R_DIM, kinetic_rows.KNOTS, kinetic_rows.CLASSES, kinetic_rows.ROW_TERMS,
    kinetic_rows.INVALID)
assert (LOGIT_CAP, CAP_NEAR, len(CAP_STATS)) == (kinetic_rows.CAP, kinetic_rows.NEAR, kinetic_rows.STATS_W - 1)


def adduct_tables(names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Per adduct of the vocabulary `names`: its class (`ADDUCT_CLASSES`), charge sign, whether it has a carrier
    (`casmi.chem.adduct_carrier`: a slot-1 carrier other than plain (de)protonation), the carrier's composition
    (atoms per `ELEMENTS`, H included) and the precursor's composition over the molecule's (`parse_adduct`'s
    delta)."""
    A, E = len(names), len(ELEMENTS)
    out = {"cls": np.zeros(A, np.int64), "sign": np.zeros(A, np.float64), "has_carrier": np.zeros(A, bool),
           "carrier": np.zeros((A, E), np.float64), "delta": np.zeros((A, E), np.float64)}
    for i, name in enumerate(names):
        ad = parse_adduct(name)
        if ad is None or ad.n_mol != 1:
            raise ValueError(f"adduct {name!r}: the kinetics head reads single-molecule adducts")
        _, carrier = adduct_carrier(name)
        out["sign"][i] = math.copysign(1.0, ad.charge)
        for e, k in ad.delta:
            out["delta"][i, ELEMENT_INDEX[e]] += k
        if carrier is not None:
            out["has_carrier"][i] = True
            for e, k in carrier.items():
                out["carrier"][i, ELEMENT_INDEX[e]] = k
        # A carrier that adds no heavy atom (a loss, or none: [M]+, [M-H2O]+, [M-2H]-, [M-CH3]-) is its sign's plain
        # (de)protonated class; one that does is metal, solvent (positive) or anion (negative).
        adds = carrier is not None and any(k > 0 for e, k in carrier.items() if e != "H")
        if ad.charge > 0:
            out["cls"][i] = 1 if adds and METALS & set(carrier) else 2 if adds else 0
        else:
            out["cls"][i] = 4 if adds else 3
    return out


def lookup(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """`table[idx]` for a small table (rows, ...) as a one-hot product: the backward is one small GEMM, deterministic,
    not atomic adds of every index into a few rows."""
    n = table.shape[0]
    flat = table.reshape(n, -1)
    out = F.one_hot(idx, n).to(flat.dtype) @ flat
    return out.view(*idx.shape, *table.shape[1:])


def _sum_rows(table: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Isotope sums (`casmi.forward.isotopes`) of compositions `counts` (..., elements), negatives clamped to 0: per
    element in a fixed order, not a matmul (with six output columns a GEMM runs at a sliver of its tiles' rate, and
    float64 tiles are slow; ~3 ms a step at omni-full's rows). Each row's sums are then the same bits however the rows
    are batched, so the item rows' (`isotope_shares`) and their table rows' (the fused path's) agree."""
    c = counts.clamp(min=0).to(table.dtype)
    out = c[..., :1] * table[0]
    for e in range(1, table.shape[0]):
        out = out + c[..., e : e + 1] * table[e]
    return out


def composition(v: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per structure-table row (what "row_formula" indexes) its composition (rows, ELEMENTS): the batch's "table_vec"
    where its table holds more than its formulas (omni's lattice rows after them), else its formulas."""
    return v.get("table_vec", v["formula_vec"])


def sub_rows(v: dict[str, torch.Tensor], carrier: torch.Tensor, has_carrier: torch.Tensor,
             isotopes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of `v` (its "row_*" fields) and isotope order (ISOTOPE_ORDERS, rows): the sub-row's centroid offset
    above the monoisotope (float64) and the items it holds (int8 `item_table` cols), unsorted (`isotope_rows`)."""
    rs = v["row_spec"].long()
    ad = v["adduct_id"].long()[rs]
    sign = torch.sign(v["spec_charge"][rs].to(torch.float64))
    h = (torch.arange(len(ELEMENTS), device=rs.device) == I_H).to(torch.float64)
    form = composition(v)[v["row_formula"]].to(torch.float64)
    has = has_carrier[ad]
    sums = _sum_rows(isotopes, form + sign[:, None] * h)
    proton, material = torch.stack(centroids(sums)), torch.stack(weights(sums)) > SATELLITE_MIN  # (2, R): +1, +2
    with_carrier = torch.stack(centroids(_sum_rows(isotopes, form + carrier[ad])))
    sat = torch.where(has, with_carrier, proton)
    apart = has & material & ((with_carrier - proton).abs() > CENTROID_TOL)
    lattice = v.get("row_lattice", torch.zeros_like(has))
    own = torch.where(lattice, COL_EITHER | COL_PLAIN, COL_ALL)  # a lattice row holds its plain items alone
    cols = torch.cat([own[None], torch.where(apart, torch.where(lattice, COL_CARRIER | COL_PLAIN, COL_CARRIER), own)])
    return torch.cat([torch.zeros_like(sat[:1]), sat]), cols.to(torch.int8)


def isotope_rows(v: dict[str, torch.Tensor], carrier: torch.Tensor, has_carrier: torch.Tensor,
                 isotopes: torch.Tensor) -> dict[str, torch.Tensor]:
    """The item rows of an expanded batch (`casmi.e2s.gpumatch.expand`'s two dicts, merged) with each row's +1 and +2
    isotope sub-rows: (ISOTOPE_ORDERS x item rows) rows, sorted by (instance, mass) as the matching needs. A sub-row
    is its row's formula at the order's centroid mass above the monoisotope, of the ion with the spectrum's carrier
    (or its (de)protonation); its `row_shift` (the centroid offset) keeps the precursor cap of its monoisotopic row,
    and its `row_cols` (int8, `casmi.e2s.gpumatch.COL_ALL` ...) are the items it holds: all, unless the protonated
    ion's centroid is more than CENTROID_TOL from the carrier ion's and its order weighs over SATELLITE_MIN of its
    monoisotope (an isotopic carrier's +2: 41K, 37Cl, 81Br), then the carrier column's alone (that order's
    proton-column share is then not modelled). A lattice row (the batch's optional "row_lattice", bool per row) and
    its sub-rows hold their plain items alone (H shift 0, no water loss), in either column or, where apart, the
    carrier's. A row's composition is `composition(v)`'s. Also "iso_perm": the sorted position's (order x rows + row)
    index, and "iso_inv" its inverse. Parameter-free (shared by the edge count and the likelihood). `carrier`,
    `has_carrier`: `adduct_tables`' (float64, bool) per adduct, and `isotopes` the float64 `ISOTOPES`, on the
    batch's device (made there before any capture: a host constant copied in breaks it)."""
    shift, cols = (x.reshape(-1) for x in sub_rows(v, carrier, has_carrier, isotopes))  # (3R,): order-major
    mass = v["row_mass"].repeat(ISOTOPE_ORDERS) + shift
    spec = v["row_spec"].long().repeat(ISOTOPE_ORDERS)
    perm = torch.sort(spec.to(torch.float64) * SCALE + mass, stable=True).indices
    inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(perm.shape[0], device=perm.device))
    return {"row_mass": mass[perm], "row_shift": shift[perm], "row_spec": v["row_spec"].repeat(ISOTOPE_ORDERS)[perm],
            "row_h": v["row_h"].repeat(ISOTOPE_ORDERS)[perm], "row_o": v["row_o"].repeat(ISOTOPE_ORDERS)[perm],
            "row_cols": cols[perm], "iso_perm": perm, "iso_inv": inv}


def peak_features(mz: torch.Tensor, w: torch.Tensor, spec: torch.Tensor, pmz: torch.Tensor, npk: torch.Tensor,
                  candidates: int = 8, tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS) -> torch.Tensor:
    """`casmi.forward.data.peak_features` of every peak of a batch's distinct spectra, on the device: (peaks,
    N_PEAK_FEATURES) float32. Peaks (float64 m/z `mz`, weights `w` = intensity^.5 normalised, so relative intensity is
    (w / w_max)^2 and the rank order is w's) are laid out per spectrum in m/z order; `spec` (peaks,) each peak's
    spectrum (`pmz.shape[0]` for padding peaks), `pmz` and `npk` per spectrum. Both 13C partner checks are exact
    for arbitrary window widths (static Sparse Table interval-max RMQ for the lower window and closest-neighbor
    existence check for the upper window; `candidates` is retained only for API compatibility)."""
    S = pmz.shape[0]
    Pn = mz.shape[0]
    dev = mz.device
    if Pn == 0:
        return torch.empty((0, N_PEAK_FEATURES), dtype=torch.float32, device=dev)
    ends = torch.cumsum(npk, 0)
    start = ends - npk
    total_peaks = ends[-1] if S > 0 else torch.zeros((), dtype=ends.dtype, device=dev)
    valid = (spec < S) & (torch.arange(Pn, device=dev) < total_peaks)
    spec_eff = torch.where(valid, spec, S)
    sp = spec_eff.clamp(max=max(0, S - 1))
    mz_safe = torch.where(valid, mz, 100.0)
    w64 = torch.where(valid, w.to(torch.float64), 0.0)
    top = torch.zeros(S + 1, dtype=torch.float64, device=dev).scatter_reduce(0, spec_eff, w64, "amax")[:S]
    rel_w = w64 / top[sp].clamp(min=torch.finfo(torch.float64).tiny)
    rel = rel_w * rel_w
    key = torch.where(valid, sp.to(torch.float64) * 4 + (1 - rel_w), 4.0 * S + 4)
    order = torch.sort(key, stable=True).indices
    rank = torch.empty(Pn, dtype=torch.int64, device=dev).scatter_(0, order, torch.arange(Pn, device=dev)) - start[sp]
    n = npk[sp].clamp(min=1).to(torch.float64)
    # Exact 13C partners over sorted (spectrum, m/z) with zero fixed-window truncation.
    skey = torch.where(valid, sp.to(torch.float64) * SCALE + mz_safe, SCALE * (S + 1))
    tol = torch.clamp(tol_ppm * 1e-6 * mz_safe, min=tol_abs)
    sp_start = start[sp]
    sp_end = ends[sp]

    # Lower window (`isotope_of_stronger`): exact interval-max RMQ over [lo_b, hi_b) in the same spectrum.
    lo_b = torch.searchsorted(skey, skey - C13_SHIFT - tol, right=False).clamp(min=sp_start, max=sp_end)
    hi_b = torch.searchsorted(skey, skey - C13_SHIFT + tol, right=True).clamp(min=sp_start, max=sp_end)
    # 1-step exact float64 mz polish removes any 1-ULP rounding from skey = sp * SCALE + mz at window edges.
    lo_prev = (lo_b - 1).clamp(min=0, max=Pn - 1)
    lo_b = torch.where((lo_b > sp_start) & ((mz_safe - mz_safe[lo_prev] - C13_SHIFT).abs() <= tol), lo_b - 1, lo_b)
    lo_cur = lo_b.clamp(min=0, max=Pn - 1)
    lo_b = torch.where((lo_b < hi_b) & ((mz_safe - mz_safe[lo_cur] - C13_SHIFT).abs() > tol), lo_b + 1, lo_b)
    hi_cur = hi_b.clamp(min=0, max=Pn - 1)
    hi_b = torch.where((hi_b < sp_end) & ((mz_safe - mz_safe[hi_cur] - C13_SHIFT).abs() <= tol), hi_b + 1, hi_b)
    hi_prev = (hi_b - 1).clamp(min=0, max=Pn - 1)
    hi_b = torch.where((lo_b < hi_b) & ((mz_safe - mz_safe[hi_prev] - C13_SHIFT).abs() > tol), hi_b - 1, hi_b)

    max_level = Pn.bit_length() - 1
    st_levels = [w64]
    cur_lvl = w64
    for lev in range(1, max_level + 1):
        stride = 1 << (lev - 1)
        cur_lvl = torch.cat((torch.maximum(cur_lvl[:-stride], cur_lvl[stride:]), cur_lvl[-stride:]), dim=0)
        st_levels.append(cur_lvl)
    st = torch.stack(st_levels, dim=0)  # (max_level + 1, Pn)

    span = (hi_b - lo_b).clamp(min=0)
    span_pos = span.clamp(min=1)
    lvl = torch.floor(torch.log2(span_pos.to(torch.float64))).to(torch.int64).clamp(min=0, max=max_level)
    one_i64 = torch.ones_like(lvl)
    lvl = torch.where((one_i64 << lvl) > span_pos, lvl - 1, lvl).clamp(min=0)
    if max_level > 0:
        lvl_up = (lvl + 1).clamp(max=max_level)
        lvl = torch.where((lvl < max_level) & ((one_i64 << lvl_up) <= span_pos), lvl_up, lvl)
    step = one_i64 << lvl
    left_idx = lo_b.clamp(min=0, max=Pn - 1)
    right_idx = (hi_b - step).clamp(min=0, max=Pn - 1)
    w_max_below = torch.maximum(st[lvl, left_idx], st[lvl, right_idx])
    below = (span > 0) & (w_max_below > w64)

    # Upper window (`has_isotope`): by strict monotonicity of |m - target| - max(p*m, a) on each side of
    # target = mz + C13_SHIFT (since tol_ppm * 1e-6 < 1), a match exists iff the closest peak <= target or >= target matches.
    idx_up = torch.searchsorted(skey, skey + C13_SHIFT, right=False).clamp(min=sp_start, max=sp_end)
    k_lo = (idx_up - 1).clamp(min=0, max=Pn - 1)
    k_hi = idx_up.clamp(min=0, max=Pn - 1)
    tol_k_lo = torch.clamp(tol_ppm * 1e-6 * mz_safe[k_lo], min=tol_abs)
    tol_k_hi = torch.clamp(tol_ppm * 1e-6 * mz_safe[k_hi], min=tol_abs)
    ok_lo = (idx_up > sp_start) & ((mz_safe[k_lo] - mz_safe - C13_SHIFT).abs() <= tol_k_lo)
    ok_hi = (idx_up < sp_end) & ((mz_safe[k_hi] - mz_safe - C13_SHIFT).abs() <= tol_k_hi)
    above = ok_lo | ok_hi
    p = pmz[sp]
    loss = p - mz_safe
    two_pi = 2 * math.pi
    feats = torch.stack([
        mz_safe / p, loss / 100, torch.log(mz_safe.clamp(min=1.0) / 100), rel, torch.log(rel.clamp(min=1e-6)) / 5, rank / n,
        torch.log(n) / 5, below.to(torch.float64), above.to(torch.float64), torch.sin(two_pi * mz_safe), torch.cos(two_pi * mz_safe),
        torch.sin(two_pi * loss), torch.cos(two_pi * loss),
        (loss.abs() <= torch.clamp(tol_ppm * 1e-6 * p, min=tol_abs)).to(torch.float64)], -1)
    assert feats.shape[1] == N_PEAK_FEATURES
    return torch.where(valid[:, None], feats, 0.0).float()


def _tents(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (rows, cols) in [0, 1] against the knots: the knot below (int64, at most RHO_KNOTS - 2) and the tent weights
    of it and the next, the only nonzero ones (each 1 - |pos - knot|, relu'd to 0 at every other knot)."""
    pos = x.clamp(0, 1) * (RHO_KNOTS - 1)
    lo = pos.floor().nan_to_num(0.0).clamp(max=RHO_KNOTS - 2)  # a NaN x reads knot 0, at NaN weights
    return lo.long(), 1 - (pos - lo).abs(), 1 - (pos - (lo + 1)).abs()


class _Hat(torch.autograd.Function):
    """`hat`'s interpolation, differentiable in the knot values alone (x is geometry): a gather of the two knots
    around each x, and the backward recomputes their weights from x rather than saving them."""

    @staticmethod
    def forward(ctx, table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        lo, w_lo, w_hi = (t[:, None].expand(-1, table.shape[1], -1) for t in _tents(x))
        return torch.gather(table, 2, lo) * w_lo + torch.gather(table, 2, lo + 1) * w_hi

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        # Per knot, the sum over cols of grad times the knot's tent weight: a dense reduction (no atomic adds), cols
        # innermost so that every load is contiguous.
        (x,) = ctx.saved_tensors
        lo, w_lo, w_hi = (t[:, None] for t in _tents(x))  # (rows, 1, cols)
        knots = torch.arange(RHO_KNOTS, device=x.device)[:, None]  # (RHO_KNOTS, 1)
        w = torch.where(knots == lo, w_lo, torch.where(knots == lo + 1, w_hi, 0.0))  # (rows, RHO_KNOTS, cols)
        return (grad[:, :, None, :] * w[:, None]).sum(-1), None


def hat(table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation of per-row knot values `table` (rows, tables, RHO_KNOTS) at x (rows, cols) in
    [0, 1]: (rows, tables, cols), tent weights against every knot, a dense product (its backward a reduction, not
    atomic adds into the knots). `x` takes no gradient."""
    return _Hat.apply(table, x.detach())


class _Permute(torch.autograd.Function):
    """x[perm] for a permutation `perm` of x's rows with its inverse `inv`: the backward is the gather grad[inv]
    (autograd's would scatter-add into a zeroed buffer, an atomic per element)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv)
        return x[perm]

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (inv,) = ctx.saved_tensors
        return grad[inv], None, None


class SpectrumTerms(NamedTuple):
    """What the emission reads of the query side, per distinct spectrum of a batch (`casmi.e2s.gpumatch.expand`'s
    `u_*` order, Su rows), float32. Rung 2's are `Acquisition`'s; a query trunk's may add its per-spectrum offsets
    (a latent z's to u1, a floor shift) to them."""

    u1: torch.Tensor  # (Su, N_ENERGIES) 1 / T per energy component
    u2: torch.Tensor  # (Su, N_ENERGIES) the second (increasing) energy axis
    log_pi: torch.Tensor  # (Su, N_ENERGIES) log mixture weights; INVALID for absent components
    r: torch.Tensor  # (Su, R_DIM) the acquisition embedding r(x)
    tau: torch.Tensor  # (Su, RHO_KNOTS) tau(rho)'s knot values
    tau_slope: torch.Tensor  # (Su, RHO_KNOTS) tau'(rho)'s
    precursor: torch.Tensor  # (Su,) the precursor bin's intercept
    precursor_slope: torch.Tensor  # (Su,) and its u1 slope
    floor_shift: torch.Tensor  # (Su,) log detection floor over the spectrum's weakest kept peak weight
    log_detect: torch.Tensor  # (Su,) log scale of the detection sigmoid
    log_t: torch.Tensor  # (Su, 2) log transmissions of the precursor's +1, +2 isotopologues by the isolation


# The detection floor's forms (`Acquisition`'s `floor`) and the density form's knots: log2 peak counts 0..9, 1 to
# 512 peaks before the packing's cut (a count past 512 reads the last knot).
FLOORS = ("domain", "density")
DENSITY_KNOTS = 10


class Acquisition(nn.Module):
    """Rung 2's query side (`SpectrumTerms` from the acquisition fields alone): per energy u1 = 1 / T and u2 with
    their mixture weights; r(x); the rho splines' knot values and the precursor bin's terms; the detection floor and
    scale; the precursor isolation's isotope transmissions. Indexed per (domain, adduct class), per domain or per
    adduct, never per library (rung 2's r(x) and transmissions read one); small tables read through one-hot products (`lookup`). `max_peaks`: the packing's peak cut (a
    spectrum holding that many peaks was cut, and its floor is the cut's, not the instrument's).

    `floor`: the detection floor's and scale's form. "domain" (rung 2's): a table row per domain (`floor` [domain,
    cut], `log_detect`). "density": that row plus a function of the spectrum's peak count, piecewise linear in log2
    of it over `DENSITY_KNOTS` (`floor_density` [cut, knot], `detect_density`), flat past the last knot, and zero at
    its initialisation (a domain-table checkpoint loads as the same function). How deep a spectrum was read shows in
    how many peaks it kept, and a domain's row holds only its training spectra's average depth. With the row there,
    the curve is fitted from depth variation within domains, not from the depth differences between them (cut
    spectra are mostly one instrument's), so it does not relearn the domain."""

    def __init__(
        self,
        adducts: tuple[str, ...],
        max_peaks: int = MAX_PEAKS,
        floor: str = "domain",
        *,
        no_ce_quadrature: bool = False,
        learned_stepped_weights: bool = False,
        domain_blind_r: bool = False,
    ):
        super().__init__()
        D, C, K = len(DOMAINS), len(ADDUCT_CLASSES), len(ENERGY_KNOTS)
        if floor not in FLOORS:
            raise ValueError(f"floor in {FLOORS}")
        self.max_peaks, self.floor_by = max_peaks, floor
        self.no_ce_quadrature = bool(no_ce_quadrature)
        self.learned_stepped_weights = bool(learned_stepped_weights)
        self.domain_blind_r = bool(domain_blind_r)
        ev = torch.tensor([d in EV_DOMAINS for d in DOMAINS])
        self.register_buffer("knots", torch.tensor(ENERGY_KNOTS), persistent=False)
        self.register_buffer("adduct_cls", torch.as_tensor(adduct_tables(adducts)["cls"]), persistent=False)
        # u1 = 1 / T, T = exp(t0) + sum_k exp(beta_k) softplus((e - c_k) / 10) / 6 at the effective energy
        # e = CE exp(scale) (m/z / 500)^-gamma: about 1 at 30 eV with e = .75 CE (eV domains); NCE taken as is.
        self.t0 = nn.Parameter(torch.full((D, C), math.log(0.5)))
        self.beta = nn.Parameter(torch.tensor([0.0] + [-3.0] * (K - 1)).repeat(D, C, 1))
        self.scale = nn.Parameter(torch.where(ev, math.log(0.75), 0.0))
        self.gamma = nn.Parameter(torch.where(ev, 0.7, 0.0))
        # u2: increasing in the energy (no mass scaling).
        self.beta2 = nn.Parameter(torch.tensor([0.0] + [-3.0] * (K - 1)).repeat(D, 1))
        self.scale2 = nn.Parameter(torch.where(ev, math.log(0.75), 0.0))
        if self.no_ce_quadrature:
            targets = (15.0, 35.0, 65.0)
            gaps = [targets[0], targets[1] - targets[0], targets[2] - targets[1]]
            raw_init = torch.tensor([_inv_softplus(max((g - 5.0) / 4.0, 0.25)) for g in gaps], dtype=torch.float32)
            self.ce_quad_raw = nn.Parameter(raw_init[None, :].expand(D, 3).clone())
            self.quad_pi_logits = nn.Parameter(torch.zeros(D, 3))
            self.u1_unknown = None
            self.u2_unknown = None
        else:
            self.u1_unknown = nn.Parameter(torch.ones(D, C))
            self.u2_unknown = nn.Parameter(torch.full((D,), 0.5))
            self.ce_quad_raw = None
            self.quad_pi_logits = None
        if self.learned_stepped_weights:
            self.step_pi_w = nn.Parameter(torch.zeros(D, 2))
        else:
            self.step_pi_w = None
        # r(x): domain and adduct embeddings, each with its own unknown row (the last).
        # When domain_blind_r=True, r_domain has 1 shared row (zero domain_id leakage into <w_f, r(x)>).
        self.r_domain = nn.Parameter(
            torch.zeros(1, R_DIM) if self.domain_blind_r else torch.randn(D + 1, R_DIM) / math.sqrt(3 * R_DIM)
        )
        self.r_adduct = nn.Parameter(torch.randn(len(adducts) + 1, R_DIM) / math.sqrt(3 * R_DIM))
        self.tau = nn.Parameter(torch.zeros(D, RHO_KNOTS))
        self.tau_slope = nn.Parameter(torch.zeros(D, RHO_KNOTS))
        self.precursor = nn.Parameter(torch.zeros(D, C))
        self.precursor_slope = nn.Parameter(torch.zeros(D, C))
        self.floor = nn.Parameter(torch.zeros(D, 2))  # log floor over the weakest kept peak's weight; [domain, cut]
        self.log_detect = nn.Parameter(torch.full((D,), math.log(0.5)))
        if floor == "density":  # offsets of the domain row by peak count, zero at the start
            self.floor_density = nn.Parameter(torch.zeros(2, DENSITY_KNOTS))  # [cut, knot]
            self.detect_density = nn.Parameter(torch.zeros(DENSITY_KNOTS))
            self.register_buffer("density_knots", torch.arange(DENSITY_KNOTS, dtype=torch.float32), persistent=False)
        self.log_t_domain = nn.Parameter(torch.zeros(D, 2))  # log transmission of precursor orders 1, 2

    def temperature(self, e: torch.Tensor, t0: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        ramps = F.softplus((e[..., None] - self.knots) / 10) * (10 / 60)
        return torch.exp(t0)[:, None] + (torch.exp(beta)[:, None, :] * ramps).sum(-1)

    def quadrature_nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(ce_quad (D, 3), log_pi_quad (D, 3))` for `no_ce_quadrature=True`."""
        assert self.ce_quad_raw is not None and self.quad_pi_logits is not None
        inc = 5.0 + 4.0 * F.softplus(self.ce_quad_raw)
        ce_quad = torch.cumsum(inc, dim=-1).clamp(max=180.0)
        log_pi_quad = F.log_softmax(self.quad_pi_logits, dim=-1)
        return ce_quad, log_pi_quad

    def energies(self, ce: torch.Tensor, pmz: torch.Tensor, dom: torch.Tensor, cls: torch.Tensor):
        """Per spectrum (ce (S, MAX_CE_VALUES) NaN-padded, float64 pmz, domain, class): u1, u2 and log mixture weights
        (S, N_ENERGIES). Up to N_ENERGIES distinct energies are kept as they are; of more, the evenly spaced order
        statistics (the lowest and highest included). When `no_ce_quadrature=True`, a spectrum without a reported
        energy marginalizes across 3 learned ascending quadrature nodes (slots 0..2); otherwise it uses a single
        component at its (domain, class)'s learned unknown u1 and domain's unknown u2."""
        D, C = len(DOMAINS), len(ADDUCT_CLASSES)
        known = torch.isfinite(ce) & (ce > 0.0)
        n = known.sum(1)
        srt = torch.sort(torch.where(known, ce, torch.inf), 1).values
        k = torch.arange(N_ENERGIES, device=ce.device)
        spread = torch.round(k * (n[:, None] - 1) / (N_ENERGIES - 1)).long()
        pick = torch.where(n[:, None] > N_ENERGIES, spread, k).clamp(max=MAX_CE_VALUES - 1)
        real = k < n.clamp(max=N_ENERGIES)[:, None]
        e = torch.where(real, torch.take_along_dim(srt, pick, 1), 0.0)
        dc = dom * C + cls
        lmz = torch.log(pmz.clamp(min=1.0) / 500).float()
        has = n > 0
        if self.no_ce_quadrature:
            ce_quad_tbl, log_pi_quad_tbl = self.quadrature_nodes()
            e_quad_3 = lookup(ce_quad_tbl, dom)  # (S, 3)
            e_quad = F.pad(e_quad_3, (0, N_ENERGIES - 3), value=0.0)
            e_in = torch.where(has[:, None], e, e_quad)
        else:
            e_in = e
        e1 = e_in * torch.exp(lookup(self.scale, dom) - lookup(self.gamma, dom) * lmz)[:, None]
        u1 = 1 / self.temperature(e1, lookup(self.t0.view(-1), dc), lookup(self.beta.view(D * C, -1), dc))
        e2 = e_in * torch.exp(lookup(self.scale2, dom))[:, None]
        ramps = F.softplus((e2[..., None] - self.knots) / 10) * (10 / 60)
        u2 = (torch.exp(lookup(self.beta2, dom))[:, None, :] * ramps).sum(-1)

        if self.learned_stepped_weights:
            assert self.step_pi_w is not None
            u_e = (e1 - 40.0) / 40.0
            sw = lookup(self.step_pi_w, dom)  # (S, 2)
            raw_pi = 2.0 * torch.tanh((sw[:, 0:1] * u_e + sw[:, 1:2] * u_e.square()) / 2.0)
            z_pi = safe_row_lse(raw_pi, real)
            z_safe = torch.where(torch.isfinite(z_pi), z_pi, torch.zeros_like(z_pi))
            log_pi_known = torch.where(real, raw_pi - z_safe[:, None], INVALID)
        else:
            log_pi_known = torch.where(real, -torch.log(n.clamp(1, N_ENERGIES).float())[:, None], INVALID)

        if self.no_ce_quadrature:
            lp_q3 = lookup(log_pi_quad_tbl, dom)  # (S, 3)
            log_pi_missing = F.pad(lp_q3, (0, N_ENERGIES - 3), value=INVALID)
            log_pi = torch.where(has[:, None], log_pi_known, log_pi_missing)
        else:
            first = k == 0
            u1 = torch.where(has[:, None], u1, lookup(self.u1_unknown.view(-1), dc)[:, None])
            u2 = torch.where(has[:, None], u2, lookup(self.u2_unknown, dom)[:, None])
            log_pi_missing = torch.where(first[None, :], torch.zeros_like(u1), INVALID)
            log_pi = torch.where(has[:, None], log_pi_known, log_pi_missing)
        return u1, u2, log_pi

    def embedding(self, dom: torch.Tensor, adduct: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
        """r(x) (S, R_DIM); `drop` bits 2, 4: the domain, adduct replaced by its unknown vector (rung 2's bit 1, the
        library's, has no reader). When `domain_blind_r=True`, domain_id never enters r(x)."""
        unk = lambda t, i, bit: torch.where((drop & bit) > 0, t.shape[0] - 1, i)  # noqa: E731
        r_dom = (
            self.r_domain.expand(dom.shape[0], -1)
            if self.domain_blind_r
            else lookup(self.r_domain, unk(self.r_domain, dom, 2))
        )
        return r_dom + lookup(self.r_adduct, unk(self.r_adduct, adduct, 4))

    def density_weights(self, peaks: torch.Tensor) -> torch.Tensor:
        """(S, DENSITY_KNOTS) float32 piecewise-linear (hat) weights of each spectrum's log2 peak count over the
        knots, clamped into their span (a count below 1 reads the first knot): a row sums to 1."""
        d = torch.log2(peaks.float().clamp(min=1.0)).clamp(max=DENSITY_KNOTS - 1)
        return F.relu(1 - (d[:, None] - self.density_knots).abs())

    def detection(self, dom: torch.Tensor, cut: torch.Tensor, peaks: torch.Tensor):
        """(floor_shift, log_detect) per spectrum (S,): its domain's row, plus with `floor` "density" the offset its
        peak count reads."""
        floor_shift, log_detect = lookup(self.floor.view(-1), dom * 2 + cut), lookup(self.log_detect, dom)
        if self.floor_by == "domain":
            return floor_shift, log_detect
        w = self.density_weights(peaks)
        return floor_shift + (w * lookup(self.floor_density, cut)).sum(-1), log_detect + w @ self.detect_density

    def forward(self, b: dict[str, torch.Tensor], cut: torch.Tensor | None = None,
                peaks: torch.Tensor | None = None) -> SpectrumTerms:
        """The `SpectrumTerms` of a ragged batch's distinct spectra (its `u_*` fields), float32 under any autocast.
        `cut` (Su,) bool: whether each spectrum lost peaks to the packing's cut (its floor is then the cut's), where
        the batch knows it (omni's s_raw_peaks > s_peaks); None: a spectrum holding `max_peaks` peaks was cut.
        `peaks` (Su,): each spectrum's peak count before any cut, which the density offsets read (omni's
        s_raw_peaks); None: its kept peaks (u_peaks)."""
        with torch.autocast(b["u_pmz"].device.type, enabled=False):
            ua, dom = b["u_adduct"], b["u_domain"]
            cls = self.adduct_cls[ua]
            dc = dom * len(ADDUCT_CLASSES) + cls
            u1, u2, log_pi = self.energies(b["u_ce"], b["u_pmz"], dom, cls)
            cut = (b["u_peaks"] >= self.max_peaks if cut is None else cut).long()
            floor_shift, log_detect = self.detection(dom, cut, b["u_peaks"] if peaks is None else peaks)
            return SpectrumTerms(
                u1=u1, u2=u2, log_pi=log_pi, r=self.embedding(dom, ua, b["u_drop"]),
                tau=lookup(self.tau, dom), tau_slope=lookup(self.tau_slope, dom),
                precursor=lookup(self.precursor.view(-1), dc), precursor_slope=lookup(self.precursor_slope.view(-1), dc),
                floor_shift=floor_shift, log_detect=log_detect, log_t=lookup(self.log_t_domain, dom))


def energy_normaliser(capped: torch.Tensor, valid: torch.Tensor, rs: torch.Tensor, S: int) -> torch.Tensor:
    """(S, N_ENERGIES) float32: per instance the log of its item rows' summed exp(logit) over valid items, per energy
    (the energy softmax's normaliser z), from the rows' logits `capped` (n, ITEMS, K), validity `valid` (n, ITEMS)
    and instances `rs` (n,); log FLOOR where an instance has no valid item. Max-shifted per instance: an item price
    is not bounded by the soft cap, and an unshifted exp() overflows float32 past a logit of 88 whatever the sum."""
    x = torch.where(valid[..., None], capped, -torch.inf)
    top = segment_amax(x.amax(1), rs, S)
    total = segment_pool(torch.exp(x - gather(top, rs)[:, None, :]).sum(1), rs, S)
    # Each nonempty instance's largest term is exp(0), so the clamp moves only empty ones (whose log would be -inf
    # with an infinite gradient behind the where); a NaN logit's NaN carries into z.
    return torch.where(total != 0, torch.log(total.clamp(min=1.0)) + top, math.log(FLOOR))


class _RowKinetics(NamedTuple):
    """A row set's soft-capped logits and what its detection reads (`Emission._kinetics`)."""

    rs: torch.Tensor  # (n,) int64 each row's instance
    fidx: torch.Tensor  # (n,) its table row
    capped: torch.Tensor  # (n, ITEMS, N_ENERGIES)
    valid: torch.Tensor  # (n, ITEMS)
    lpi: torch.Tensor  # (n, N_ENERGIES) log mixture weights
    lf: torch.Tensor  # (n,) log detection floor
    ld: torch.Tensor  # (n,) log detection scale
    lt1: torch.Tensor  # (n,) log transmissions of the precursor's +1, +2
    lt2: torch.Tensor
    absmax: torch.Tensor  # () the largest |logit| before the cap
    cap: torch.Tensor  # (len(CAP_STATS),) float64 the valid logits' depth in the cap (`cap_stats`)


# `Emission`'s per-instance acquisition terms ("inst", (instances, INST_WIDTH) float32): its distinct spectrum's
# `SpectrumTerms`, plus its detection floor, in this column order (name, width).
INST_LAYOUT = (("u1", N_ENERGIES), ("u2", N_ENERGIES), ("log_pi", N_ENERGIES), ("r", R_DIM), ("tau", RHO_KNOTS),
               ("tau_slope", RHO_KNOTS), ("precursor", 1), ("precursor_slope", 1), ("log_floor", 1),
               ("log_detect", 1), ("log_t", 2))
INST_WIDTH = sum(w for _, w in INST_LAYOUT)
assert INST_WIDTH == kinetic_rows.INST_W and [n for n, _ in INST_LAYOUT] == [
    "u1", "u2", "log_pi", "r", "tau", "tau_slope", "precursor", "precursor_slope", "log_floor", "log_detect", "log_t"]


def merge_normaliser(z: torch.Tensor, kin: torch.Tensor) -> torch.Tensor:
    """The energy normaliser `z` (S, N_ENERGIES) with normaliser rows' log kinetic mass `kin` merged in (an instance
    without any, -inf, keeps its z; `kin` read as 0 there, so no NaN reaches either gradient)."""
    return torch.where(torch.isfinite(kin), torch.logaddexp(z, torch.where(torch.isfinite(kin), kin, 0.0)), z)


class NormaliserRows:
    """Rows of an instance's structure table that enter its normalisers alone (no matching, no edges), each with a log
    weight: the materialised normaliser (omni's sampled lattice rows; with every unseen row at weight 0, the exact
    one, and the oracle of a fused op of the same methods: `casmi.omni.contracts.LatticeNorm`). Per row r of instance s, item i valid for r (a
    lattice row's plain items: `_kinetics`), energy k and isotope order o valid for the sub-item (`sub_rows`):
        c[r, i, k]     the soft-capped logit (`_kinetics`: row terms of r's table row and s's adduct class, s's
                       acquisition terms `inst`)
        kinetic(s, k)  = log sum_{r of s} w_r sum_i exp(c[r, i, k])                 joins the energy softmax's z(s, k)
        log p[r, i]    = logsumexp_k (c[r, i, k] - z(s, k) + log_pi(s, k))        under the full z (item rows too)
        log q[r, i, o] = log p[r, i] + isotope share (o; r's composition, s's adduct and precursor, log_t)
        det[r, i, o]   = log q + log sigmoid((log q - log_floor(s)) / exp(log_detect(s)))
        detected(s)    = log sum_{r of s} w_r sum_{i, o} exp(det[r, i, o])           joins the likelihood's item
                       normaliser (`match_likelihood`'s log_extra)
    -inf where an instance has none. `b` the emission's batch, `nb` the rows (row_spec: instance, the dummy for none;
    row_mass, row_h, row_o, row_formula, row_lattice: as item rows'), `logw` (n,) their log weights (-inf none)."""

    def __init__(self, em: Emission, b: dict[str, torch.Tensor], nb: dict[str, torch.Tensor], logw: torch.Tensor):
        self.em, self.b, self.nb, self.logw = em, b, nb, logw
        self._k = None

    def _rows(self, terms, inst, cls) -> _RowKinetics:
        if self._k is None:
            self._k = self.em._kinetics(terms, inst, cls, self.b, self.nb)
        return self._k

    def kinetic(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(instances, N_ENERGIES) float32 log kinetic mass, and the rows' largest |logit| before the cap ()."""
        k = self._rows(terms, inst, cls)
        S = self.b["spec_valid"].shape[0]
        on = k.valid & torch.isfinite(self.logw)[:, None]  # weight-0 rows (-inf) as invalid: a finite x, no NaN grad
        x = torch.where(on[..., None], k.capped + self.logw[:, None, None], -1e30)
        row = torch.logsumexp(x, 1)  # (n, K)
        top = torch.full((S, N_ENERGIES), -1e30, device=x.device).scatter_reduce(
            0, k.rs[:, None].expand_as(row), row.detach(), "amax")
        total = segment_pool(torch.exp(row - gather(top, k.rs)), k.rs, S)
        return torch.where(total > 0, torch.log(total.clamp(min=1e-30)) + top, -torch.inf), k.absmax

    def detected(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """(instances,) float32 log detected mass under the energy normaliser `z` (instances, N_ENERGIES)."""
        return self.em._normaliser_mass(self.b, self.nb, self._rows(terms, inst, cls), z, self.logw)

    def normalise(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """The `norm` hook (`_row_logits`): the instances' own-row normaliser `z` with the rows' kinetic mass merged
        in, and the rows' detected mass under the merged one; `absmax` their largest |logit| before the cap, `cap`
        their valid logits' depth in it (`cap_stats`)."""
        kin, self.absmax = self.kinetic(terms, inst, cls)
        self.cap = self._k.cap
        z = merge_normaliser(z, kin)
        return z, self.detected(terms, inst, cls, z)


class Emission(nn.Module):
    """log p(x | c): each (candidate, spectrum) instance's weighted peak log-likelihood from the candidate's formula
    rows' kinetic numbers (`ROW_TERMS` per formula row, from any structure trunk) and the spectrum's `SpectrumTerms`
    and per-peak noise gate (from the query side alone), under the observation model (module docstring) and the
    fused matching likelihood. Parameter-free: everything learned arrives as an input.

    Row terms, per structure-table row (float32, (table rows, ROW_TERMS); rung 2's table is its formulas): per adduct
    class (`ADDUCT_CLASSES`, in order) its CLASS_OUT = alpha (ITEMS), kappa (ITEMS), E; then eta and w (R_DIM). The
    batch is a ragged batch (`casmi.e2s.gpumatch.expand`'s two dicts merged): its item rows (each a table row,
    "row_formula", of an instance), instances, spectra and peaks. A table larger than the formulas (omni's) ships
    its rows' compositions ("table_vec", `composition`), and may mark lattice item rows ("row_lattice":
    `isotope_rows`) and ship normaliser rows: lattice rows that enter an instance's normalisers alone, each with a
    log weight (norm_spec (n,) the instance, the dummy for none; norm_mass, norm_h, norm_o, norm_formula as the
    item rows' fields; norm_logw (n,) float32, -inf for none). A normaliser row's items are a lattice item row's (its
    plain items, isotopes and detection included): their kinetic mass joins the energy softmax's normaliser and
    their detected mass the likelihood's item normaliser (`match_likelihood`'s `log_extra`), times the row's weight,
    with no matching: a row shipped there weighs what it would as an item row that explains no peak."""

    def __init__(
        self,
        adducts: tuple[str, ...],
        fused: bool = True,
        *,
        grass_tau: float = 0.0,
        absence_weight: float = 0.0,
        absence_floor_nats: float = -6.0,
    ):
        super().__init__()
        self.fused = fused  # the item rows' fused kernels on CUDA (`casmi.kernels.kinetic_rows`); else the dense path
        self.grass_tau = float(grass_tau)
        self.absence_weight = float(absence_weight)
        self.absence_floor_nats = float(absence_floor_nats)
        for k, t in adduct_tables(adducts).items():
            self.register_buffer(f"adduct_{k}", torch.as_tensor(t), persistent=False)
        self.register_buffer("isotopes", torch.as_tensor(ISOTOPES, dtype=torch.float32), persistent=False)
        self.register_buffer("isotopes64", torch.as_tensor(ISOTOPES), persistent=False)
        self.register_buffer("isotope_weights", torch.tensor(WEIGHT_SUMS), persistent=False)

    def forward(self, terms: torch.Tensor, spec: SpectrumTerms, gate: torch.Tensor,
                measure: tuple[torch.Tensor, torch.Tensor, torch.Tensor], b: dict[str, torch.Tensor],
                edges: int, hits: int, table: bool = False, norm=None, *,
                bilateral: bool = False, veto: bool = False) -> dict[str, torch.Tensor]:
        """`match_likelihood`'s outputs ("spec_ll" (instances,) the log-likelihoods) for row terms `terms`, `spec`,
        the bounded per-peak noise logits `gate` (the batch's peaks,) and the measurement model's (offset_ppm,
        log_sigma_ppm, log_sigma_abs); plus "noise_gate" (instances,), each instance's weight-averaged gate logit,
        "logit_absmax", the largest |logit| before the soft cap, and "logit_cap", how deep the valid logits sit in it
        (`casmi.forward.model.cap_stats`). With `table`, "table": the matching's (row,
        peak) edges (`edge_table`). `norm`: the instances' normaliser-only rows (`NormaliserRows`, or a fused op of its
        `normalise`: `casmi.omni.contracts.LatticeNorm`); None: the batch's materialised ones (`normaliser_rows`), if any.
        Optional `b["physics_inst"]` selects valid candidate-scan instances for the bilateral and veto readouts,
        without changing the original likelihood, edge table or normalisers."""
        rows, logits, extra, absmax, cap = self.row_logits(terms, spec, b, norm)
        match_b = b | rows
        if self.grass_tau > 0.0:
            w_safe, _ = grass_safe_weights(b["peak_w"], b["peak_spec"], b["spec_valid"], self.grass_tau, presorted=True)
            match_b = match_b | {"peak_w": w_safe}
        need_edges = table or bilateral or self.absence_weight > 0.0
        out = match_likelihood(match_b, logits, gate, *measure, edges=edges, hits=hits, per_peak=True,
                               edge_table=need_edges, log_extra=extra)
        pw_for_noise = match_b["peak_w"]
        noise = segment_pool((pw_for_noise * gate.detach())[:, None], b["peak_spec"], b["spec_valid"].shape[0])[:, 0]
        res = {k: out[k] for k in ("spec_ll", "explained", "noise_gate", "edges", "edge_overflow", "hit_overflow")}
        res |= {"noise_gate": noise, "logit_absmax": absmax, "logit_cap": cap}
        if need_edges:
            t, z = self.edge_table(b, rows, logits, extra, gate, measure, out, terms.shape[0])
            if table:
                res["table"] = t
            if self.absence_weight > 0.0:
                S = b["spec_valid"].shape[0]
                rs_sub = rows["row_spec"].long()
                j = torch.arange(ITEMS, device=logits.device)
                item_valid = ((out["item_valid"][:, None] >> j[None, :]) & 1) != 0
                present_bits = item_presence(out["e_item"], out["edges"], logits.shape[0], ITEMS)
                matched = (((present_bits[:, None] >> j[None, :]) & 1) != 0) & item_valid
                log_p_det = logits - gather(z[:, None], rs_sub, presorted=True)
                row_match_lse = safe_row_lse(log_p_det, matched)
                raw_log_m = segment_lse_1d(row_match_lse, rs_sub, S, presorted=True)
                has_match = torch.isfinite(raw_log_m) & b["spec_valid"]
                floor_v = self.absence_floor_nats
                shift = math.log1p(math.exp(floor_v))
                raw_safe = torch.where(has_match, raw_log_m.clamp(max=0.0), torch.full_like(raw_log_m, -100.0))
                smooth_log_m = torch.where(
                    b["spec_valid"],
                    torch.logaddexp(raw_safe, torch.full_like(raw_log_m, floor_v)) - shift,
                    torch.zeros_like(raw_log_m),
                )
                res["smooth_log_m"] = smooth_log_m
                res["spec_ll"] = res["spec_ll"] + self.absence_weight * smooth_log_m
            if bilateral:
                physics_valid = b["spec_valid"]
                if "physics_inst" in b:
                    physics_valid = physics_valid & b["physics_inst"]
                res["bilateral"] = retained_peak_mass(out["e_item"], t["peak"], t["log_share"], t["dmz"], t["n"],
                                                       b["peak_mz"], b["peak_spec"], physics_valid, pw_for_noise)
                if veto:
                    res["bright_absence"] = bright_absence(logits, out["item_valid"], rows["row_spec"].long(), z,
                                                           out["e_item"], t["n"], res["bilateral"],
                                                           b["peak_spec"], physics_valid, b["veto_cut"])
        return res

    def edge_table(self, b: dict[str, torch.Tensor], rows: dict[str, torch.Tensor], logits: torch.Tensor,
                   extra: torch.Tensor | None, gate: torch.Tensor,
                   measure: tuple[torch.Tensor, torch.Tensor, torch.Tensor], out: dict[str, torch.Tensor],
                   table_rows: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Per edge of the matching (`match_likelihood`'s `edge_table` fields: `edges` entries grouped by peak,
        ascending; the first `n` real), what a readout reads of it:
          "peak"       (E,) int64 the instance peak (Q, the peak capacity, on padding edges)
          "row"        (E,) int64 the structure-table row (`row_formula`; `table_rows`, the table's size, on padding)
          "iso"        (E,) int64 the isotope order of the edge's sub-row (0 the monoisotope, 1, 2)
          "col"        (E,) int64 the item column (`casmi.e2s.gpumatch.columns`)
          "log_share"  (E,) float32 log of the item's predicted share of its spectrum: the log softmax of the logits
                       over the spectrum's valid sub-items (isotopes and detection included), the item density the
                       likelihood mixes with the gate. Carries the logits' gradient.
          "ppm"        (E,) float32 the calibrated mass error: peak minus item m/z minus the (domain, mode) offset,
                       in ppm of the peak's m/z
          "dmz"        (E,) float32 the same error in units of the measurement sigma at that m/z
          "gate"       (E,) float32 the bounded noise logit of the edge's peak (`gate`, with its gradient)
          "n"          () int64 real edges: min(edges counted, E)
        Zeros on padding edges. ppm and dmz are constants (the measurement model enters the likelihood itself).
        `extra`: the instances' normaliser-row mass (`row_logits`), or None."""
        Q, S = b["peak_mz"].shape[0], b["spec_valid"].shape[0]
        R1 = b["row_mass"].shape[0]  # monoisotopic rows; the sub-rows are ISOTOPE_ORDERS x as many
        E = out["e_peak"].shape[0]
        n = out["edges"].clamp(max=E)
        real = torch.arange(E, device=logits.device) < n
        peak, item = out["e_peak"].long(), out["e_item"].long()
        sub = item // ITEMS
        col = item % ITEMS
        orig = rows["iso_perm"][sub]  # (order x R1 + monoisotopic row)
        rs = rows["row_spec"].long()
        # The spectrum normaliser over valid sub-items and the normaliser rows, deterministically (the max is
        # order-free, the sum a segment sum); the kernel's own normaliser is the same number but not differentiable.
        valid = ((out["item_valid"][:, None] >> torch.arange(ITEMS, device=logits.device)) & 1) == 1
        row_lse = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), -1)  # (3R,)
        ex = torch.full((S,), -torch.inf, device=logits.device) if extra is None else extra
        top = torch.full((S,), -torch.inf, device=logits.device).scatter_reduce(0, rs, row_lse.detach(), "amax")
        top = torch.maximum(top, ex.detach())
        top = torch.where(torch.isfinite(top), top, 0.0)
        total = segment_pool(torch.exp(row_lse - top[rs])[:, None], rs, S, presorted=True)[:, 0] + torch.exp(ex - top)
        z = torch.log(total.clamp(min=1e-30)) + top
        # The edge's sub-row, then its column: a gather over the flat (sub-row, item) logits would make its backward
        # a segment sum over every item of every row, nearly all empty (~16 ms a step at real sizes).
        own = torch.gather(gather(logits, sub), 1, col[:, None])[:, 0]
        # Sorted (the gathers' backward sorts skipped): the sub-rows by instance (`isotope_rows`), the edges by peak
        # (`match_likelihood`), each real edge on a sub-row of its peak's instance, the padding edges last, on the
        # dummy peak and the last sub-row (whose instance is the largest).
        share = own - gather(z[:, None], rs[sub], presorted=True)[:, 0]
        with torch.no_grad():
            offset_ppm, log_sigma_ppm, log_sigma_abs = (m.float() for m in measure)
            ps = b["peak_spec"].long()[peak]
            dom, mode = b["domain_id"].long()[ps], b["mode"].long()[ps]
            mz, dm = out["e_mz"].float(), out["e_dmz"].float()
            d = dm - offset_ppm[dom, mode] * mz * 1e-6
            sa = torch.exp(log_sigma_abs[dom] if log_sigma_abs.ndim else log_sigma_abs)
            sigma = torch.sqrt((torch.exp(log_sigma_ppm[dom]) * mz * 1e-6) ** 2 + sa**2)
            ppm, dmz = d / mz * 1e6, d / sigma
        zero = torch.zeros((), device=logits.device)
        return {"peak": torch.where(real, peak, Q), "row": torch.where(real, b["row_formula"][orig % R1], table_rows),
                "iso": torch.where(real, orig // R1, 0), "col": torch.where(real, col, 0),
                "log_share": torch.where(real, share, zero), "ppm": torch.where(real, ppm, zero),
                "dmz": torch.where(real, dmz, zero), "gate": torch.where(real, gather(gate[:, None], peak, presorted=True)[:, 0], zero),
                "n": n}, z

    def rows(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The batch's isotope sub-rows (`isotope_rows`)."""
        return isotope_rows(b, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)

    def normaliser_rows(self, b: dict[str, torch.Tensor]) -> NormaliserRows | None:
        """The batch's materialised normaliser rows (its norm_* fields: the class docstring), or None."""
        if "norm_spec" not in b:
            return None
        nb = {"row_spec": b["norm_spec"], "row_mass": b["norm_mass"], "row_h": b["norm_h"], "row_o": b["norm_o"],
              "row_formula": b["norm_formula"], "row_lattice": torch.ones_like(b["norm_spec"], dtype=torch.bool)}
        if "norm_price" in b:  # the materialised normaliser rows use the same price layout as the item rows
            nb["row_price"] = b["norm_price"]
        return NormaliserRows(self, b, nb, b["norm_logw"])

    def row_logits(self, terms: torch.Tensor, spec: SpectrumTerms, b: dict[str, torch.Tensor], norm=None):
        """The likelihood's rows (`isotope_rows`) and their logits (ISOTOPE_ORDERS x item rows, ITEMS) float32 in the
        rows' sorted order; per instance the log of its normaliser rows' weighted detected mass (instances,) float32
        (-inf where none; None without normaliser rows: the class docstring); the largest |logit| before the cap; and
        the valid logits' depth in it (`cap_stats`).
        Float32 under any autocast (the small tables are read through one-hot products, which autocast would round to
        bf16)."""
        with torch.autocast(terms.device.type, enabled=False):
            return self._row_logits(terms.float(), SpectrumTerms(*(x.float() for x in spec)), b,
                                    self.normaliser_rows(b) if norm is None else norm)

    def _row_logits(self, terms: torch.Tensor, spec: SpectrumTerms, b: dict[str, torch.Tensor], norm):
        price = b.get("row_price")
        if price is not None and price.ndim == 2 and price.shape[1] == N_ENERGIES and (
            norm is not None or "row_lattice" in b
        ):
            raise ValueError("energy-node prices require native fragment formula rows")
        S = b["spec_valid"].shape[0]
        cls = self.adduct_cls[b["u_adduct"]][b["inst_spec"]]
        # The detection floor: the distinct spectrum's weakest kept peak weight, shifted.
        npk = b["u_peaks"]
        if self.grass_tau > 0.0:
            up_spec_safe = torch.where(b["up_valid"], b["up_spec"].long(), 0)
            up_w_safe = torch.where(b["up_valid"], b["up_w"], 0.0)
            _, f_obs = grass_safe_weights(up_w_safe, up_spec_safe, b["u_valid"], self.grass_tau, presorted=True)
            log_floor = torch.log(f_obs.clamp(min=1e-30)) + spec.floor_shift
        else:
            w_min = torch.full((npk.shape[0] + 1,), torch.inf, device=npk.device).scatter_reduce(
                0, b["up_spec"], torch.where(b["up_valid"], b["up_w"], torch.inf), "amin")[: npk.shape[0]]
            log_floor = torch.log(w_min.clamp(min=1e-30)) + spec.floor_shift
        per_u = torch.cat([spec.u1, spec.u2, spec.log_pi, spec.r, spec.tau, spec.tau_slope, spec.precursor[:, None],
                           spec.precursor_slope[:, None], log_floor[:, None], spec.log_detect[:, None], spec.log_t], -1)
        if "row_price" in b and norm is not None and not (isinstance(norm, NormaliserRows) and "row_price" in norm.nb):
            # Priced item rows over an unpriced partition would not be one distribution: materialised normaliser rows
            # need their own prices (norm_price), and an enumerated normaliser (`LatticeNorm`) never materialises its
            # rows, so row prices cannot reach them.
            raise ValueError("row prices need priced normaliser rows (norm_price), not unpriced or enumerated ones")
        if norm is None and self.fused and terms.is_cuda:
            return self._fused_row_logits(terms, per_u, cls, b)
        inst = gather(per_u, b["inst_spec"])  # (S, INST_WIDTH): per instance its spectrum's (INST_LAYOUT)
        item = self._kinetics(terms, inst, cls, b, b)
        z = energy_normaliser(item.capped, item.valid, item.rs, S)  # (S, K)
        absmax, cap = item.absmax, item.cap
        extra = None
        if norm is not None:  # one call: a fused op runs one backward pass over its rows for both outputs
            z, extra = norm.normalise(terms, inst, cls, z)
            absmax = torch.maximum(absmax, norm.absmax)
            if getattr(norm, "cap", None) is not None:  # a fused op may not report it (`LatticeNorm`): items' alone
                cap = merge_cap(cap, norm.cap)
        log_q = self._detected(b, item, z)
        rows = self.rows(b)
        R = item.rs.shape[0]
        logits = _Permute.apply(log_q.permute(2, 0, 1).reshape(ISOTOPE_ORDERS * R, ITEMS), rows["iso_perm"],
                                rows["iso_inv"])
        return rows, logits.contiguous(), extra, absmax, cap

    def _fused_row_logits(self, terms: torch.Tensor, per_u: torch.Tensor, cls: torch.Tensor,
                          b: dict[str, torch.Tensor]):
        """`_row_logits` without normaliser rows, fused (`casmi.kernels.kinetic_rows`): the same numbers, with no
        (rows, ITEMS, N_ENERGIES) or (rows, ITEMS, orders) tensor forward or backward. `per_u` the distinct spectra's
        acquisition terms (`INST_LAYOUT`), `cls` each instance's adduct class. Here only the geometry, constant per
        batch: each row's valid items and items at the precursor (bit masks, from the float64 item table as
        `_kinetics`), the spline coordinate's float32 inputs, and the isotope sums `isotope_shares` reads."""
        S = b["spec_valid"].shape[0]
        rs = b["row_spec"].long()
        fidx = b["row_formula"].long()
        with torch.no_grad():
            plain = None
            if "row_lattice" in b:
                plain = torch.where(b["row_lattice"], COL_EITHER | COL_PLAIN, COL_ALL).to(torch.int8)
            m, valid = item_table(b["row_mass"], b["row_h"], b["row_o"], b["spec_charge"][rs],
                                  b["spec_carrier_mass"][rs], b["spec_carrier_h"][rs], b["spec_pmz"][rs], cols=plain)
            valid &= (b["spec_valid"][rs] & (rs < S - 1))[:, None]
            pmz = b["spec_pmz"][rs][:, None]
            at_precursor = (m - pmz).abs() <= torch.clamp(MATCH_PPM * 1e-6 * pmz, min=MATCH_ABS)
            bit = torch.bitwise_left_shift(torch.ones((), dtype=torch.int64, device=rs.device),
                                           torch.arange(ITEMS, device=rs.device))
            vbits, pbits = ((x.long() * bit).sum(1) for x in (valid, at_precursor))
            charge = b["spec_charge"].float()
            carrier_mass = b["spec_carrier_mass"].float()
            carrier_mass = torch.where(torch.isnan(carrier_mass), 0.0, carrier_mass)
            # The isotope sums (`isotope_shares`): per table row its composition's, per instance its precursor's and
            # its carrier's (signed, H apart), an H's and an O's.
            tab, q = self.isotopes, self.isotope_weights
            ad = b["adduct_id"].long()
            carrier = self.adduct_carrier[ad].float()
            noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
            prec = _sum_rows(tab, b["formula_vec"][b["inst_mol_formula"]].float() + self.adduct_delta[ad].float())
            iso = torch.cat([prec.index_select(1, q), (noh.to(tab.dtype) @ tab).index_select(1, q), torch.sign(charge)[:, None],
                             carrier[:, I_H, None], self.adduct_has_carrier[ad].float()[:, None]], 1)
            sform = _sum_rows(tab, composition(b).float()).index_select(1, q).contiguous()
            # The rows in table-key order (table row, then adduct class): where the backward writes their table
            # gradients, so the sums over each key read contiguous rows.
            key = fidx * len(ADDUCT_CLASSES) + cls[rs]
            key_sorted, order = torch.sort(key, stable=True)
            key_pos = torch.empty_like(order).scatter_(0, order, torch.arange(order.shape[0], device=rs.device))
        rows = self.rows(b)
        logits, absmax, cap = kinetic_row_logits(
            terms.contiguous(), per_u.contiguous(), rs, b["inst_spec"].long(), fidx, cls[rs], vbits, pbits,
            b["row_mass"].float(), charge, carrier_mass, b["spec_pmz"].clamp(min=1.0).float(), iso, sform,
            tab[I_H].index_select(0, q), tab[I_O].index_select(0, q), rows["iso_inv"], key_sorted, key_pos,
            b.get("row_price"))
        return rows, logits, None, absmax, cap

    def _kinetics(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, b: dict[str, torch.Tensor],
                  r: dict[str, torch.Tensor]) -> _RowKinetics:
        """The soft-capped logits per energy (n, ITEMS, K) of rows `r` (row_spec, row_mass, row_h, row_o,
        row_formula, optional row_lattice, optional row_price) of the batch `b`, `inst` the per-instance acquisition
        terms and `cls` each instance's adduct class. `row_price` (n, ITEMS) is shared across energies, (n, K)
        across items, and (n, 1) across both. Prices enter after the soft cap and before the validity mask, so
        they reach every normaliser, the isotope sub-items, detection and the detected mass."""
        U, C, K = terms.shape[0], len(ADDUCT_CLASSES), N_ENERGIES
        S = b["spec_valid"].shape[0]
        rs = r["row_spec"].long()
        row = gather(inst, rs)  # (n, ...): per row its spectrum's
        u1r, u2r, lpi = row[:, :K], row[:, K : 2 * K], row[:, 2 * K : 3 * K]
        o = 3 * K
        rr = row[:, o : o + R_DIM]
        o += R_DIM
        tau_r, tau_s = row[:, o : o + RHO_KNOTS], row[:, o + RHO_KNOTS : o + 2 * RHO_KNOTS]
        o += 2 * RHO_KNOTS
        pb, pbs, lf, ld = (row[:, o + i] for i in range(4))
        lt1, lt2 = row[:, o + 4], row[:, o + 5]
        # Table terms per row: its table row's, of its spectrum's class.
        fidx = r["row_formula"]
        by_class = gather(terms[:, : C * CLASS_OUT].reshape(U * C, CLASS_OUT), fidx * C + cls[rs])
        shared = gather(terms[:, C * CLASS_OUT :], fidx)
        alpha, kappa, barrier = by_class[:, :ITEMS], by_class[:, ITEMS : 2 * ITEMS], by_class[:, -1:]
        eta, wf = shared[:, :1], shared[:, 1:]
        # Item geometry of the monoisotopic rows (a lattice row's plain items alone).
        plain = None
        if "row_lattice" in r:
            plain = torch.where(r["row_lattice"], COL_EITHER | COL_PLAIN, COL_ALL).to(torch.int8)
        m, valid = item_table(r["row_mass"], r["row_h"], r["row_o"], b["spec_charge"][rs], b["spec_carrier_mass"][rs],
                              b["spec_carrier_h"][rs], b["spec_pmz"][rs], cols=plain)
        valid &= (b["spec_valid"][rs] & (rs < S - 1))[:, None]
        pmz = b["spec_pmz"][rs][:, None]
        # The spline coordinate in float32 from the start (its rounding is far below a knot's width): the backward
        # recomputes it per knot, where the float64 masses would cost 1/64 rate arithmetic eight times over.
        f32 = (r["row_mass"], b["spec_charge"][rs], b["spec_carrier_mass"][rs])
        rho = (item_mz(*(t.float()[:, None] for t in f32), *columns(rs.device, torch.float32))
               / pmz.clamp(min=1.0).float())
        at_precursor = ((m - pmz).abs() <= torch.clamp(MATCH_PPM * 1e-6 * pmz, min=MATCH_ABS)).float()
        spline = hat(torch.stack([tau_r, tau_s], 1), rho)  # (n, 2, ITEMS)
        base = alpha + spline[:, 0] + (wf * rr).sum(-1, keepdim=True) + pb[:, None] * at_precursor
        slope = kappa - barrier + spline[:, 1] + pbs[:, None] * at_precursor
        raw = base[..., None] + slope[..., None] * u1r[:, None, :] - eta[..., None] * u2r[:, None, :]  # (n, ITEMS, K)
        absmax = raw.detach().abs().amax()
        capped = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        if "row_price" in r:
            price = r["row_price"]
            kinetic_rows.check_price_shape(price, rs.shape[0])
            capped = capped + (price.float()[:, None, :] if price.shape[1] == K else price.float()[..., None])
        return _RowKinetics(rs, fidx, capped, valid, lpi, lf, ld, lt1, lt2, absmax,
                            cap_stats(raw, LOGIT_CAP, valid[..., None]))

    def _detected(self, b: dict[str, torch.Tensor], k: _RowKinetics, z: torch.Tensor) -> torch.Tensor:
        """(n, ITEMS, ISOTOPE_ORDERS) log detected shares of rows `k` under the normaliser `z` (S, K): the energy
        mixture's item share, its isotope sub-items' and their detection."""
        log_p = torch.logsumexp(k.capped - gather(z, k.rs)[:, None, :] + k.lpi[:, None, :], -1)  # (n, ITEMS)
        log_p = torch.where(k.valid, log_p, INVALID)
        log_q = log_p[..., None] + self.isotope_shares(b, k.rs, k.fidx, k.lt1, k.lt2)  # (n, ITEMS, orders)
        return log_q + F.logsigmoid((log_q - k.lf[:, None, None]) / torch.exp(k.ld)[:, None, None])

    def _normaliser_mass(self, b: dict[str, torch.Tensor], nb: dict[str, torch.Tensor], k: _RowKinetics,
                         z: torch.Tensor, logw: torch.Tensor) -> torch.Tensor:
        """Per instance (S,) the log of its normaliser rows' detected mass, each row weighted by its `logw`: the
        sub-items a matched lattice row would hold (`sub_rows`' columns, the precursor cap of their monoisotope), so
        a row shipped here weighs in the likelihood's normaliser what it would as an item row. -inf where none."""
        S = b["spec_valid"].shape[0]
        rs = k.rs
        shift, cols = sub_rows(b | nb, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)
        geo = (nb["row_h"], nb["row_o"], b["spec_charge"][rs], b["spec_carrier_mass"][rs], b["spec_carrier_h"][rs],
               b["spec_pmz"][rs])
        valid = torch.stack([item_table(nb["row_mass"] + shift[o], *geo, cap_shift=shift[o], cols=cols[o])[1]
                             for o in range(ISOTOPE_ORDERS)], -1)  # each sub-row at its own mass, as `isotope_rows`
        valid &= (k.valid & torch.isfinite(logw)[:, None])[..., None]
        x = torch.where(valid, self._detected(b, k, z) + logw[:, None, None], -1e30)  # finite: no NaN grad
        row = torch.logsumexp(x.flatten(1), -1)  # (n,)
        top = torch.full((S,), -1e30, device=x.device).scatter_reduce(0, rs, row.detach(), "amax")
        total = segment_pool(torch.exp(row - top[rs])[:, None], rs, S)[:, 0]
        return torch.where(total > 0, torch.log(total.clamp(min=1e-30)) + top, -torch.inf)

    def isotope_shares(self, b, rs, fidx, lt1, lt2) -> torch.Tensor:
        """(R, ITEMS, ISOTOPE_ORDERS) log share of each item's monoisotopic, +1 and +2 sub-items: the item ion's
        composition per column (its formula, H shift, water losses and charge carrier) against its precursor's (the
        molecule's formula and the adduct's delta)."""
        tab = self.isotopes
        shift, loss, k = (c.float() for c in columns(rs.device))
        ad = b["adduct_id"].long()[rs]
        sign = torch.sign(b["spec_charge"][rs].float())
        carrier = self.adduct_carrier[ad].float()
        has = self.adduct_has_carrier[ad]
        carrier_h = carrier[:, I_H]
        noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
        # Only the sums the weights read, each its own (R, ITEMS) tensor: as one (R, ITEMS, QUANTITIES) tensor the
        # compiled graph writes all six and reads them back.
        q = list(WEIGHT_SUMS)
        s_form = _sum_rows(tab, composition(b)[fidx].float())[:, q]  # (R, 3)
        s_h, s_o = tab[I_H, q], tab[I_O, q]
        s_car = (noh.to(tab.dtype) @ tab)[:, q]  # (R, 3): signed (a carrier may remove atoms)
        prec = _sum_rows(tab, (b["formula_vec"][b["inst_mol_formula"]].float()
                               + self.adduct_delta[b["adduct_id"].long()].float()))[:, q][rs]
        dh = torch.where(k == 0, sign[:, None], carrier_h[:, None])  # (R, ITEMS)
        n_h = shift + dh - 2 * loss
        on = k * has[:, None].float()
        ion = [s_form[:, i, None] + n_h * s_h[i] - loss * s_o[i] + on * s_car[:, i, None] for i in range(len(q))]
        lossum = [prec[:, i, None] - x for i, x in enumerate(ion)]
        return order_log_shares(pair_weights(*ion), pair_weights(*lossum), lt1[:, None], lt2[:, None])
