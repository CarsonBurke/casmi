from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS, adduct_carrier, parse_adduct
from casmi.core.data.domains import DOMAINS
from casmi.models.e2s.gpumatch import (
    COL_ALL,
    COL_CARRIER,
    COL_EITHER,
    COL_PLAIN,
    SCALE,
    columns,
    item_mz,
    item_table,
)
from casmi.models.forward.data import C13_SHIFT, I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.models.forward.isotopes import ISOTOPES, WEIGHT_SUMS, centroids, order_log_shares, pair_weights, weights
from casmi.models.forward.model import CAP_NEAR, CAP_STATS, LOGIT_CAP, cap_stats, merge_cap
from casmi.models.forward.peak_mass import bright_absence, retained_peak_mass
from casmi.models.forward.physics_v5 import _inv_softplus, grass_safe_weights, safe_row_lse, segment_lse_1d
from casmi.models.kernels import kinetic_rows
from casmi.models.kernels.gather import gather, segment_amax, segment_pool
from casmi.models.kernels.item_presence import item_presence
from casmi.models.kernels.kinetic_rows import FLOOR, kinetic_row_logits
from casmi.models.kernels.match_lik import match_likelihood
from casmi.core.spectra import MAX_CE_VALUES

ADDUCT_CLASSES = ("protonated", "metal", "solvent", "deprotonated", "anion")
METALS = frozenset({"Li", "Na", "K", "Rb", "Cs"})
N_ENERGIES = 4
ENERGY_KNOTS = (0.0, 10.0, 20.0, 35.0, 50.0, 80.0)
RHO_KNOTS = 8
R_DIM = 8
CLASS_OUT = 2 * ITEMS + 1
ROW_TERMS = len(ADDUCT_CLASSES) * CLASS_OUT + 1 + R_DIM
MAX_PEAKS = 128
CENTROID_TOL = 1e-3
SATELLITE_MIN = 1e-3
ISOTOPE_ORDERS = 3
EV_DOMAINS = frozenset({"timstof", "qtof", "qqq"})
INVALID = -1e4
assert (N_ENERGIES, R_DIM, RHO_KNOTS, len(ADDUCT_CLASSES), ROW_TERMS, INVALID) == (
    kinetic_rows.K_E, kinetic_rows.R_DIM, kinetic_rows.KNOTS, kinetic_rows.CLASSES, kinetic_rows.ROW_TERMS,
    kinetic_rows.INVALID)
assert (LOGIT_CAP, CAP_NEAR, len(CAP_STATS)) == (kinetic_rows.CAP, kinetic_rows.NEAR, kinetic_rows.STATS_W - 1)


def adduct_tables(names: tuple[str, ...]) -> dict[str, np.ndarray]:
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
        adds = carrier is not None and any(k > 0 for e, k in carrier.items() if e != "H")
        if ad.charge > 0:
            out["cls"][i] = 1 if adds and METALS & set(carrier) else 2 if adds else 0
        else:
            out["cls"][i] = 4 if adds else 3
    return out


def lookup(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    n = table.shape[0]
    flat = table.reshape(n, -1)
    out = F.one_hot(idx, n).to(flat.dtype) @ flat
    return out.view(*idx.shape, *table.shape[1:])


def _sum_rows(table: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    c = counts.clamp(min=0).to(table.dtype)
    out = c[..., :1] * table[0]
    for e in range(1, table.shape[0]):
        out = out + c[..., e : e + 1] * table[e]
    return out


def composition(v: dict[str, torch.Tensor]) -> torch.Tensor:
    return v.get("table_vec", v["formula_vec"])


def sub_rows(v: dict[str, torch.Tensor], carrier: torch.Tensor, has_carrier: torch.Tensor,
             isotopes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rs = v["row_spec"].long()
    ad = v["adduct_id"].long()[rs]
    sign = torch.sign(v["spec_charge"][rs].to(torch.float64))
    h = (torch.arange(len(ELEMENTS), device=rs.device) == I_H).to(torch.float64)
    form = composition(v)[v["row_formula"]].to(torch.float64)
    has = has_carrier[ad]
    sums = _sum_rows(isotopes, form + sign[:, None] * h)
    proton, material = torch.stack(centroids(sums)), torch.stack(weights(sums)) > SATELLITE_MIN
    with_carrier = torch.stack(centroids(_sum_rows(isotopes, form + carrier[ad])))
    sat = torch.where(has, with_carrier, proton)
    apart = has & material & ((with_carrier - proton).abs() > CENTROID_TOL)
    lattice = v.get("row_lattice", torch.zeros_like(has))
    own = torch.where(lattice, COL_EITHER | COL_PLAIN, COL_ALL)
    cols = torch.cat([own[None], torch.where(apart, torch.where(lattice, COL_CARRIER | COL_PLAIN, COL_CARRIER), own)])
    return torch.cat([torch.zeros_like(sat[:1]), sat]), cols.to(torch.int8)


def isotope_rows(v: dict[str, torch.Tensor], carrier: torch.Tensor, has_carrier: torch.Tensor,
                 isotopes: torch.Tensor) -> dict[str, torch.Tensor]:
    shift, cols = (x.reshape(-1) for x in sub_rows(v, carrier, has_carrier, isotopes))
    mass = v["row_mass"].repeat(ISOTOPE_ORDERS) + shift
    spec = v["row_spec"].long().repeat(ISOTOPE_ORDERS)
    perm = torch.sort(spec.to(torch.float64) * SCALE + mass, stable=True).indices
    inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(perm.shape[0], device=perm.device))
    return {"row_mass": mass[perm], "row_shift": shift[perm], "row_spec": v["row_spec"].repeat(ISOTOPE_ORDERS)[perm],
            "row_h": v["row_h"].repeat(ISOTOPE_ORDERS)[perm], "row_o": v["row_o"].repeat(ISOTOPE_ORDERS)[perm],
            "row_cols": cols[perm], "iso_perm": perm, "iso_inv": inv}


def peak_features(mz: torch.Tensor, w: torch.Tensor, spec: torch.Tensor, pmz: torch.Tensor, npk: torch.Tensor,
                  candidates: int = 8, tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS) -> torch.Tensor:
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
    skey = torch.where(valid, sp.to(torch.float64) * SCALE + mz_safe, SCALE * (S + 1))
    tol = torch.clamp(tol_ppm * 1e-6 * mz_safe, min=tol_abs)
    sp_start = start[sp]
    sp_end = ends[sp]

    lo_b = torch.searchsorted(skey, skey - C13_SHIFT - tol, right=False).clamp(min=sp_start, max=sp_end)
    hi_b = torch.searchsorted(skey, skey - C13_SHIFT + tol, right=True).clamp(min=sp_start, max=sp_end)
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
    st = torch.stack(st_levels, dim=0)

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
    pos = x.clamp(0, 1) * (RHO_KNOTS - 1)
    lo = pos.floor().nan_to_num(0.0).clamp(max=RHO_KNOTS - 2)
    return lo.long(), 1 - (pos - lo).abs(), 1 - (pos - (lo + 1)).abs()


class _Hat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        lo, w_lo, w_hi = (t[:, None].expand(-1, table.shape[1], -1) for t in _tents(x))
        return torch.gather(table, 2, lo) * w_lo + torch.gather(table, 2, lo + 1) * w_hi

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (x,) = ctx.saved_tensors
        lo, w_lo, w_hi = (t[:, None] for t in _tents(x))
        knots = torch.arange(RHO_KNOTS, device=x.device)[:, None]
        w = torch.where(knots == lo, w_lo, torch.where(knots == lo + 1, w_hi, 0.0))
        return (grad[:, :, None, :] * w[:, None]).sum(-1), None


def hat(table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _Hat.apply(table, x.detach())


class _Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, perm: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv)
        return x[perm]

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (inv,) = ctx.saved_tensors
        return grad[inv], None, None


class SpectrumTerms(NamedTuple):
    u1: torch.Tensor
    u2: torch.Tensor
    log_pi: torch.Tensor
    r: torch.Tensor
    tau: torch.Tensor
    tau_slope: torch.Tensor
    precursor: torch.Tensor
    precursor_slope: torch.Tensor
    floor_shift: torch.Tensor
    log_detect: torch.Tensor
    log_t: torch.Tensor


FLOORS = ("domain", "density")
DENSITY_KNOTS = 10


class Acquisition(nn.Module):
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
        self.t0 = nn.Parameter(torch.full((D, C), math.log(0.5)))
        self.beta = nn.Parameter(torch.tensor([0.0] + [-3.0] * (K - 1)).repeat(D, C, 1))
        self.scale = nn.Parameter(torch.where(ev, math.log(0.75), 0.0))
        self.gamma = nn.Parameter(torch.where(ev, 0.7, 0.0))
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
        self.r_domain = nn.Parameter(
            torch.zeros(1, R_DIM) if self.domain_blind_r else torch.randn(D + 1, R_DIM) / math.sqrt(3 * R_DIM)
        )
        self.r_adduct = nn.Parameter(torch.randn(len(adducts) + 1, R_DIM) / math.sqrt(3 * R_DIM))
        self.tau = nn.Parameter(torch.zeros(D, RHO_KNOTS))
        self.tau_slope = nn.Parameter(torch.zeros(D, RHO_KNOTS))
        self.precursor = nn.Parameter(torch.zeros(D, C))
        self.precursor_slope = nn.Parameter(torch.zeros(D, C))
        self.floor = nn.Parameter(torch.zeros(D, 2))
        self.log_detect = nn.Parameter(torch.full((D,), math.log(0.5)))
        if floor == "density":
            self.floor_density = nn.Parameter(torch.zeros(2, DENSITY_KNOTS))
            self.detect_density = nn.Parameter(torch.zeros(DENSITY_KNOTS))
            self.register_buffer("density_knots", torch.arange(DENSITY_KNOTS, dtype=torch.float32), persistent=False)
        self.log_t_domain = nn.Parameter(torch.zeros(D, 2))

    def temperature(self, e: torch.Tensor, t0: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        ramps = F.softplus((e[..., None] - self.knots) / 10) * (10 / 60)
        return torch.exp(t0)[:, None] + (torch.exp(beta)[:, None, :] * ramps).sum(-1)

    def quadrature_nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.ce_quad_raw is not None and self.quad_pi_logits is not None
        inc = 5.0 + 4.0 * F.softplus(self.ce_quad_raw)
        ce_quad = torch.cumsum(inc, dim=-1).clamp(max=180.0)
        log_pi_quad = F.log_softmax(self.quad_pi_logits, dim=-1)
        return ce_quad, log_pi_quad

    def energies(self, ce: torch.Tensor, pmz: torch.Tensor, dom: torch.Tensor, cls: torch.Tensor):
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
            e_quad_3 = lookup(ce_quad_tbl, dom)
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
            sw = lookup(self.step_pi_w, dom)
            raw_pi = 2.0 * torch.tanh((sw[:, 0:1] * u_e + sw[:, 1:2] * u_e.square()) / 2.0)
            z_pi = safe_row_lse(raw_pi, real)
            z_safe = torch.where(torch.isfinite(z_pi), z_pi, torch.zeros_like(z_pi))
            log_pi_known = torch.where(real, raw_pi - z_safe[:, None], INVALID)
        else:
            log_pi_known = torch.where(real, -torch.log(n.clamp(1, N_ENERGIES).float())[:, None], INVALID)

        if self.no_ce_quadrature:
            lp_q3 = lookup(log_pi_quad_tbl, dom)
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
        unk = lambda t, i, bit: torch.where((drop & bit) > 0, t.shape[0] - 1, i)  # noqa: E731
        r_dom = (
            self.r_domain.expand(dom.shape[0], -1)
            if self.domain_blind_r
            else lookup(self.r_domain, unk(self.r_domain, dom, 2))
        )
        return r_dom + lookup(self.r_adduct, unk(self.r_adduct, adduct, 4))

    def density_weights(self, peaks: torch.Tensor) -> torch.Tensor:
        d = torch.log2(peaks.float().clamp(min=1.0)).clamp(max=DENSITY_KNOTS - 1)
        return F.relu(1 - (d[:, None] - self.density_knots).abs())

    def detection(self, dom: torch.Tensor, cut: torch.Tensor, peaks: torch.Tensor):
        floor_shift, log_detect = lookup(self.floor.view(-1), dom * 2 + cut), lookup(self.log_detect, dom)
        if self.floor_by == "domain":
            return floor_shift, log_detect
        w = self.density_weights(peaks)
        return floor_shift + (w * lookup(self.floor_density, cut)).sum(-1), log_detect + w @ self.detect_density

    def forward(self, b: dict[str, torch.Tensor], cut: torch.Tensor | None = None,
                peaks: torch.Tensor | None = None) -> SpectrumTerms:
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
    x = torch.where(valid[..., None], capped, -torch.inf)
    top = segment_amax(x.amax(1), rs, S)
    total = segment_pool(torch.exp(x - gather(top, rs)[:, None, :]).sum(1), rs, S)
    return torch.where(total != 0, torch.log(total.clamp(min=1.0)) + top, math.log(FLOOR))


class _RowKinetics(NamedTuple):
    rs: torch.Tensor
    fidx: torch.Tensor
    capped: torch.Tensor
    valid: torch.Tensor
    lpi: torch.Tensor
    lf: torch.Tensor
    ld: torch.Tensor
    lt1: torch.Tensor
    lt2: torch.Tensor
    absmax: torch.Tensor
    cap: torch.Tensor


INST_LAYOUT = (("u1", N_ENERGIES), ("u2", N_ENERGIES), ("log_pi", N_ENERGIES), ("r", R_DIM), ("tau", RHO_KNOTS),
               ("tau_slope", RHO_KNOTS), ("precursor", 1), ("precursor_slope", 1), ("log_floor", 1),
               ("log_detect", 1), ("log_t", 2))
INST_WIDTH = sum(w for _, w in INST_LAYOUT)
assert INST_WIDTH == kinetic_rows.INST_W and [n for n, _ in INST_LAYOUT] == [
    "u1", "u2", "log_pi", "r", "tau", "tau_slope", "precursor", "precursor_slope", "log_floor", "log_detect", "log_t"]


def merge_normaliser(z: torch.Tensor, kin: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(kin), torch.logaddexp(z, torch.where(torch.isfinite(kin), kin, 0.0)), z)


class NormaliserRows:
    def __init__(self, em: Emission, b: dict[str, torch.Tensor], nb: dict[str, torch.Tensor], logw: torch.Tensor):
        self.em, self.b, self.nb, self.logw = em, b, nb, logw
        self._k = None

    def _rows(self, terms, inst, cls) -> _RowKinetics:
        if self._k is None:
            self._k = self.em._kinetics(terms, inst, cls, self.b, self.nb)
        return self._k

    def kinetic(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = self._rows(terms, inst, cls)
        S = self.b["spec_valid"].shape[0]
        on = k.valid & torch.isfinite(self.logw)[:, None]
        x = torch.where(on[..., None], k.capped + self.logw[:, None, None], -1e30)
        row = torch.logsumexp(x, 1)
        top = torch.full((S, N_ENERGIES), -1e30, device=x.device).scatter_reduce(
            0, k.rs[:, None].expand_as(row), row.detach(), "amax")
        total = segment_pool(torch.exp(row - gather(top, k.rs)), k.rs, S)
        return torch.where(total > 0, torch.log(total.clamp(min=1e-30)) + top, -torch.inf), k.absmax

    def detected(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.em._normaliser_mass(self.b, self.nb, self._rows(terms, inst, cls), z, self.logw)

    def normalise(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        kin, self.absmax = self.kinetic(terms, inst, cls)
        self.cap = self._k.cap
        z = merge_normaliser(z, kin)
        return z, self.detected(terms, inst, cls, z)


class Emission(nn.Module):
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
        self.fused = fused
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
        Q, S = b["peak_mz"].shape[0], b["spec_valid"].shape[0]
        R1 = b["row_mass"].shape[0]
        E = out["e_peak"].shape[0]
        n = out["edges"].clamp(max=E)
        real = torch.arange(E, device=logits.device) < n
        peak, item = out["e_peak"].long(), out["e_item"].long()
        sub = item // ITEMS
        col = item % ITEMS
        orig = rows["iso_perm"][sub]
        rs = rows["row_spec"].long()
        valid = ((out["item_valid"][:, None] >> torch.arange(ITEMS, device=logits.device)) & 1) == 1
        row_lse = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), -1)
        ex = torch.full((S,), -torch.inf, device=logits.device) if extra is None else extra
        top = torch.full((S,), -torch.inf, device=logits.device).scatter_reduce(0, rs, row_lse.detach(), "amax")
        top = torch.maximum(top, ex.detach())
        top = torch.where(torch.isfinite(top), top, 0.0)
        total = segment_pool(torch.exp(row_lse - top[rs])[:, None], rs, S, presorted=True)[:, 0] + torch.exp(ex - top)
        z = torch.log(total.clamp(min=1e-30)) + top
        own = torch.gather(gather(logits, sub), 1, col[:, None])[:, 0]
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
        return isotope_rows(b, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)

    def normaliser_rows(self, b: dict[str, torch.Tensor]) -> NormaliserRows | None:
        if "norm_spec" not in b:
            return None
        nb = {"row_spec": b["norm_spec"], "row_mass": b["norm_mass"], "row_h": b["norm_h"], "row_o": b["norm_o"],
              "row_formula": b["norm_formula"], "row_lattice": torch.ones_like(b["norm_spec"], dtype=torch.bool)}
        if "norm_price" in b:
            nb["row_price"] = b["norm_price"]
        return NormaliserRows(self, b, nb, b["norm_logw"])

    def row_logits(self, terms: torch.Tensor, spec: SpectrumTerms, b: dict[str, torch.Tensor], norm=None):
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
            raise ValueError("row prices need priced normaliser rows (norm_price), not unpriced or enumerated ones")
        if norm is None and self.fused and terms.is_cuda:
            return self._fused_row_logits(terms, per_u, cls, b)
        inst = gather(per_u, b["inst_spec"])
        item = self._kinetics(terms, inst, cls, b, b)
        z = energy_normaliser(item.capped, item.valid, item.rs, S)
        absmax, cap = item.absmax, item.cap
        extra = None
        if norm is not None:
            z, extra = norm.normalise(terms, inst, cls, z)
            absmax = torch.maximum(absmax, norm.absmax)
            if getattr(norm, "cap", None) is not None:
                cap = merge_cap(cap, norm.cap)
        log_q = self._detected(b, item, z)
        rows = self.rows(b)
        R = item.rs.shape[0]
        logits = _Permute.apply(log_q.permute(2, 0, 1).reshape(ISOTOPE_ORDERS * R, ITEMS), rows["iso_perm"],
                                rows["iso_inv"])
        return rows, logits.contiguous(), extra, absmax, cap

    def _fused_row_logits(self, terms: torch.Tensor, per_u: torch.Tensor, cls: torch.Tensor,
                          b: dict[str, torch.Tensor]):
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
            tab, q = self.isotopes, self.isotope_weights
            ad = b["adduct_id"].long()
            carrier = self.adduct_carrier[ad].float()
            noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
            prec = _sum_rows(tab, b["formula_vec"][b["inst_mol_formula"]].float() + self.adduct_delta[ad].float())
            iso = torch.cat([prec.index_select(1, q), (noh.to(tab.dtype) @ tab).index_select(1, q), torch.sign(charge)[:, None],
                             carrier[:, I_H, None], self.adduct_has_carrier[ad].float()[:, None]], 1)
            sform = _sum_rows(tab, composition(b).float()).index_select(1, q).contiguous()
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
        U, C, K = terms.shape[0], len(ADDUCT_CLASSES), N_ENERGIES
        S = b["spec_valid"].shape[0]
        rs = r["row_spec"].long()
        row = gather(inst, rs)
        u1r, u2r, lpi = row[:, :K], row[:, K : 2 * K], row[:, 2 * K : 3 * K]
        o = 3 * K
        rr = row[:, o : o + R_DIM]
        o += R_DIM
        tau_r, tau_s = row[:, o : o + RHO_KNOTS], row[:, o + RHO_KNOTS : o + 2 * RHO_KNOTS]
        o += 2 * RHO_KNOTS
        pb, pbs, lf, ld = (row[:, o + i] for i in range(4))
        lt1, lt2 = row[:, o + 4], row[:, o + 5]
        fidx = r["row_formula"]
        by_class = gather(terms[:, : C * CLASS_OUT].reshape(U * C, CLASS_OUT), fidx * C + cls[rs])
        shared = gather(terms[:, C * CLASS_OUT :], fidx)
        alpha, kappa, barrier = by_class[:, :ITEMS], by_class[:, ITEMS : 2 * ITEMS], by_class[:, -1:]
        eta, wf = shared[:, :1], shared[:, 1:]
        plain = None
        if "row_lattice" in r:
            plain = torch.where(r["row_lattice"], COL_EITHER | COL_PLAIN, COL_ALL).to(torch.int8)
        m, valid = item_table(r["row_mass"], r["row_h"], r["row_o"], b["spec_charge"][rs], b["spec_carrier_mass"][rs],
                              b["spec_carrier_h"][rs], b["spec_pmz"][rs], cols=plain)
        valid &= (b["spec_valid"][rs] & (rs < S - 1))[:, None]
        pmz = b["spec_pmz"][rs][:, None]
        f32 = (r["row_mass"], b["spec_charge"][rs], b["spec_carrier_mass"][rs])
        rho = (item_mz(*(t.float()[:, None] for t in f32), *columns(rs.device, torch.float32))
               / pmz.clamp(min=1.0).float())
        at_precursor = ((m - pmz).abs() <= torch.clamp(MATCH_PPM * 1e-6 * pmz, min=MATCH_ABS)).float()
        spline = hat(torch.stack([tau_r, tau_s], 1), rho)
        base = alpha + spline[:, 0] + (wf * rr).sum(-1, keepdim=True) + pb[:, None] * at_precursor
        slope = kappa - barrier + spline[:, 1] + pbs[:, None] * at_precursor
        raw = base[..., None] + slope[..., None] * u1r[:, None, :] - eta[..., None] * u2r[:, None, :]
        absmax = raw.detach().abs().amax()
        capped = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        if "row_price" in r:
            price = r["row_price"]
            kinetic_rows.check_price_shape(price, rs.shape[0])
            capped = capped + (price.float()[:, None, :] if price.shape[1] == K else price.float()[..., None])
        return _RowKinetics(rs, fidx, capped, valid, lpi, lf, ld, lt1, lt2, absmax,
                            cap_stats(raw, LOGIT_CAP, valid[..., None]))

    def _detected(self, b: dict[str, torch.Tensor], k: _RowKinetics, z: torch.Tensor) -> torch.Tensor:
        log_p = torch.logsumexp(k.capped - gather(z, k.rs)[:, None, :] + k.lpi[:, None, :], -1)
        log_p = torch.where(k.valid, log_p, INVALID)
        log_q = log_p[..., None] + self.isotope_shares(b, k.rs, k.fidx, k.lt1, k.lt2)
        return log_q + F.logsigmoid((log_q - k.lf[:, None, None]) / torch.exp(k.ld)[:, None, None])

    def _normaliser_mass(self, b: dict[str, torch.Tensor], nb: dict[str, torch.Tensor], k: _RowKinetics,
                         z: torch.Tensor, logw: torch.Tensor) -> torch.Tensor:
        S = b["spec_valid"].shape[0]
        rs = k.rs
        shift, cols = sub_rows(b | nb, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)
        geo = (nb["row_h"], nb["row_o"], b["spec_charge"][rs], b["spec_carrier_mass"][rs], b["spec_carrier_h"][rs],
               b["spec_pmz"][rs])
        valid = torch.stack([item_table(nb["row_mass"] + shift[o], *geo, cap_shift=shift[o], cols=cols[o])[1]
                             for o in range(ISOTOPE_ORDERS)], -1)
        valid &= (k.valid & torch.isfinite(logw)[:, None])[..., None]
        x = torch.where(valid, self._detected(b, k, z) + logw[:, None, None], -1e30)
        row = torch.logsumexp(x.flatten(1), -1)
        top = torch.full((S,), -1e30, device=x.device).scatter_reduce(0, rs, row.detach(), "amax")
        total = segment_pool(torch.exp(row - top[rs])[:, None], rs, S)[:, 0]
        return torch.where(total > 0, torch.log(total.clamp(min=1e-30)) + top, -torch.inf)

    def isotope_shares(self, b, rs, fidx, lt1, lt2) -> torch.Tensor:
        tab = self.isotopes
        shift, loss, k = (c.float() for c in columns(rs.device))
        ad = b["adduct_id"].long()[rs]
        sign = torch.sign(b["spec_charge"][rs].float())
        carrier = self.adduct_carrier[ad].float()
        has = self.adduct_has_carrier[ad]
        carrier_h = carrier[:, I_H]
        noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
        q = list(WEIGHT_SUMS)
        s_form = _sum_rows(tab, composition(b)[fidx].float())[:, q]
        s_h, s_o = tab[I_H, q], tab[I_O, q]
        s_car = (noh.to(tab.dtype) @ tab)[:, q]
        prec = _sum_rows(tab, (b["formula_vec"][b["inst_mol_formula"]].float()
                               + self.adduct_delta[b["adduct_id"].long()].float()))[:, q][rs]
        dh = torch.where(k == 0, sign[:, None], carrier_h[:, None])
        n_h = shift + dh - 2 * loss
        on = k * has[:, None].float()
        ion = [s_form[:, i, None] + n_h * s_h[i] - loss * s_o[i] + on * s_car[:, i, None] for i in range(len(q))]
        lossum = [prec[:, i, None] - x for i, x in enumerate(ion)]
        return order_log_shares(pair_weights(*ion), pair_weights(*lossum), lt1[:, None], lt2[:, None])
