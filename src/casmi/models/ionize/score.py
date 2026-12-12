"""Leak-free within-molecule BagObservation extraction & exact Bayesian scoring.

Strict zero-leak contract:
- NEVER stores or reads raw `base_peak_intensity` as a feature; every BPI quantity is strictly a
  within-molecule log-ratio `log(BPI_a / BPI_b)` (algebraically invariant to `BPI -> c * BPI`).
- Naturally returns `0.0` on any channel absent from query `q` (zero degradation on single-scan queries).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.special import gammaln

from casmi.ionize.model import (
    ADDUCT_POLARITY,
    ADDUCT_TO_IDX,
    N_CONT,
    N_PRESENCE,
    SLICE_ALPHA,
    SLICE_CE_BPI,
    SLICE_DLOGSIG,
    SLICE_PREC_BPI,
    SLICE_PREC_LOGIT,
    SLICE_PRESENCE,
)

# GNPS normalized sentinel BPIs that must be discarded as fake intensities
GNPS_BPI_SENTINELS = frozenset((1.0, 100.0, 999.0, 1000.0, 10000.0))

# Preferred adduct pairs for same-polarity & cross-adduct BPI ratios
SAME_POL_ADDUCT_PAIRS = (
    (2, 0),  # [M+Na]+ / [M+H]+
    (3, 0),  # [M+NH4]+ / [M+H]+
    (4, 1),  # [M+CH2O2-H]- / [M-H]-
    (5, 1),  # [M+Cl]- / [M-H]-
)

PREC_LOGIT_EPS = 1e-4
PREC_BPI_EPS_FRAC = 1e-3  # relative floor for BPI-weighted precursor survival ratio


@dataclass(frozen=True)
class ScanInput:
    """Minimal per-scan metadata needed for within-molecule ionization & BPI-ratio extraction."""

    adduct: str
    mode: str  # "positive" or "negative"
    bpi: float  # NaN or <= 0 if absent/invalid
    ce: tuple[float, ...]  # empty if missing; len==1 single CE; len>=2 stepped CE
    prec_tic: float = float("nan")  # I_precursor / sum(I), in [0, 1] or NaN
    is_gnps: bool = False


@dataclass(frozen=True)
class PolRatioObs:
    add_pos: int
    ce_pos: float  # single CE in eV, or NaN if stepped
    step_pos: bool
    add_neg: int
    ce_neg: float
    step_neg: bool
    y_pol: float  # log(BPI_pos / BPI_neg)


@dataclass(frozen=True)
class AdductRatioObs:
    add_a: int
    ce_a: float
    step_a: bool
    add_b: int
    ce_b: float
    step_b: bool
    y_ratio: float  # log(BPI_a / BPI_b)


@dataclass(frozen=True)
class CeDecayObs:
    pol: int  # 0=pos, 1=neg
    ce_lo: float
    ce_hi: float
    y_ce: float  # log(BPI(ce_hi) / BPI(ce_lo))


@dataclass(frozen=True)
class StepDecayObs:
    pol: int  # 0=pos, 1=neg
    ce_sgl: float
    y_step: float  # log(BPI_step / BPI_sgl)


@dataclass(frozen=True)
class PrecLogitObs:
    pol: int  # 0=pos, 1=neg
    ce: float
    y_logit: float  # logit(clip(I_prec/TIC, 1e-4, 1-1e-4))


@dataclass(frozen=True)
class PrecBpiObs:
    pol: int  # 0=pos, 1=neg
    ce_lo: float
    ce_hi: float
    y_pbpi: float  # log((I_prec_hi*BPI_hi + eps) / (I_prec_lo*BPI_lo + eps))


@dataclass(frozen=True)
class BagObservation:
    """Strictly scale-invariant within-molecule observation extracted from a query's scans."""

    pol_obs: PolRatioObs | None = None
    adduct_obs: tuple[AdductRatioObs, ...] = ()
    ce_bpi_obs: tuple[CeDecayObs, ...] = ()
    step_bpi_obs: tuple[StepDecayObs, ...] = ()
    prec_obs: tuple[PrecLogitObs, ...] = ()
    prec_bpi_obs: tuple[PrecBpiObs, ...] = ()
    presence_bits: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    n_scans: int = 0

    @property
    def has_bpi_ratio(self) -> bool:
        return (
            self.pol_obs is not None
            or len(self.adduct_obs) > 0
            or len(self.ce_bpi_obs) > 0
            or len(self.step_bpi_obs) > 0
        )

    @property
    def is_dual_pol(self) -> bool:
        return self.presence_bits[0] == 1 and self.presence_bits[1] == 1

    @property
    def has_multi_ce_bpi(self) -> bool:
        return len(self.ce_bpi_obs) > 0


def is_valid_bpi(bpi: float, is_gnps: bool = False) -> bool:
    if bpi is None or not math.isfinite(bpi) or bpi <= 0.0:
        return False
    if is_gnps and (bpi <= 100.0 or bpi in GNPS_BPI_SENTINELS):
        return False
    return True


def _norm_mode(mode: str, adduct: str) -> int:
    """Return 0 for positive, 1 for negative, -1 for unknown."""
    m = (mode or "").strip().lower()
    if m.startswith("pos") or m == "+":
        return 0
    if m.startswith("neg") or m == "-":
        return 1
    idx = ADDUCT_TO_IDX.get(adduct, -1)
    if idx >= 0:
        return 0 if ADDUCT_POLARITY[idx] > 0 else 1
    if adduct.endswith("+"):
        return 0
    if adduct.endswith("-"):
        return 1
    return -1


def _clean_ce(ce_vals) -> tuple[float, ...]:
    if ce_vals is None:
        return ()
    out = []
    for v in ce_vals:
        if v is not None:
            fv = float(v)
            if math.isfinite(fv) and fv > 0.0:
                out.append(fv)
    return tuple(out)


def _pick_matched_pair(
    scans_a: list[tuple[float, float, bool]],
    scans_b: list[tuple[float, float, bool]],
) -> tuple[tuple[float, float, bool], tuple[float, float, bool]]:
    """Pick matched `(bpi, ce, is_step)` pair from two scan lists.

    Priority:
      1. Lowest common single CE (within 2 eV) -> minimal fragmentation confounding!
      2. Both stepped CE (max BPI each)
      3. Max-BPI scan from each list (CE difference handled explicitly by `g_pol(CE; M)`).
    """
    # Map rounded single CE -> max BPI scan
    sgl_a: dict[int, tuple[float, float, bool]] = {}
    for bpi, ce, st in scans_a:
        if not st and math.isfinite(ce):
            k = int(round(ce / 2.0))
            if k not in sgl_a or bpi > sgl_a[k][0]:
                sgl_a[k] = (bpi, ce, False)
    sgl_b: dict[int, tuple[float, float, bool]] = {}
    for bpi, ce, st in scans_b:
        if not st and math.isfinite(ce):
            k = int(round(ce / 2.0))
            if k not in sgl_b or bpi > sgl_b[k][0]:
                sgl_b[k] = (bpi, ce, False)
    common = sorted(set(sgl_a.keys()) & set(sgl_b.keys()))
    if common:
        k = common[0]
        return sgl_a[k], sgl_b[k]

    step_a = [x for x in scans_a if x[2]]
    step_b = [x for x in scans_b if x[2]]
    if step_a and step_b:
        return max(step_a, key=lambda x: x[0]), max(step_b, key=lambda x: x[0])

    return max(scans_a, key=lambda x: x[0]), max(scans_b, key=lambda x: x[0])


def extract_bag_observation(scans: list[ScanInput]) -> BagObservation:
    """Extract all strictly within-molecule ratios & presence indicators from a query's scans."""
    if not scans:
        return BagObservation()

    has_pos = 0
    has_neg = 0
    has_na = 0
    has_nh4 = 0
    has_form = 0
    has_cl = 0

    # Group valid-BPI scans by adduct_idx -> list of (bpi, ce_single_or_nan, is_step, prec_tic)
    bpi_by_adduct: dict[int, list[tuple[float, float, bool, float]]] = {}
    # Also track any valid-BPI scan per polarity (fallback if only non-canonical adduct exists)
    bpi_by_pol: dict[int, list[tuple[int, float, float, bool]]] = {0: [], 1: []}
    # Single-CE precursor-survival observations per (pol, rounded_ce)
    prec_by_pol_ce: dict[tuple[int, int], list[tuple[float, float]]] = {}

    for s in scans:
        pol = _norm_mode(s.mode, s.adduct)
        aidx = ADDUCT_TO_IDX.get(s.adduct, -1)
        if pol == 0:
            has_pos = 1
        elif pol == 1:
            has_neg = 1
        if aidx == 2:
            has_na = 1
        elif aidx == 3:
            has_nh4 = 1
        elif aidx == 4:
            has_form = 1
        elif aidx == 5:
            has_cl = 1

        ces = _clean_ce(s.ce)
        is_step = len(ces) >= 2
        ce_sgl = ces[0] if len(ces) == 1 else float("nan")

        pt = float(s.prec_tic) if (s.prec_tic is not None and math.isfinite(s.prec_tic)) else float("nan")
        if pol in (0, 1) and (not is_step) and math.isfinite(ce_sgl) and math.isfinite(pt):
            key = (pol, int(round(ce_sgl)))
            prec_by_pol_ce.setdefault(key, []).append((ce_sgl, pt))

        if is_valid_bpi(s.bpi, is_gnps=s.is_gnps):
            bval = float(s.bpi)
            if aidx >= 0:
                bpi_by_adduct.setdefault(aidx, []).append((bval, ce_sgl, is_step, pt))
            if pol in (0, 1):
                eff_a = aidx if aidx >= 0 else (0 if pol == 0 else 1)
                bpi_by_pol[pol].append((eff_a, bval, ce_sgl, is_step))

    # 1. Dual-polarity BPI ratio (prefer [M+H]+ vs [M-H]- if available, else dominant adduct per polarity)
    pol_obs = None
    if bpi_by_pol[0] and bpi_by_pol[1]:
        if 0 in bpi_by_adduct:
            pos_a = 0
            pos_list = [(b, c, st) for b, c, st, _ in bpi_by_adduct[0]]
        else:
            # Pick adduct with highest BPI in positive mode
            best_p = max(bpi_by_pol[0], key=lambda x: x[1])
            pos_a = best_p[0]
            pos_list = [(b, c, st) for a, b, c, st in bpi_by_pol[0] if a == pos_a]
        if 1 in bpi_by_adduct:
            neg_a = 1
            neg_list = [(b, c, st) for b, c, st, _ in bpi_by_adduct[1]]
        else:
            best_n = max(bpi_by_pol[1], key=lambda x: x[1])
            neg_a = best_n[0]
            neg_list = [(b, c, st) for a, b, c, st in bpi_by_pol[1] if a == neg_a]
        (bp, cp, stp), (bn, cn, stn) = _pick_matched_pair(pos_list, neg_list)
        pol_obs = PolRatioObs(
            add_pos=pos_a,
            ce_pos=cp,
            step_pos=stp,
            add_neg=neg_a,
            ce_neg=cn,
            step_neg=stn,
            y_pol=math.log(bp / bn),
        )

    # 2. Same-polarity adduct BPI ratios
    adduct_obs_list: list[AdductRatioObs] = []
    for a1, a2 in SAME_POL_ADDUCT_PAIRS:
        if a1 in bpi_by_adduct and a2 in bpi_by_adduct:
            l1 = [(b, c, st) for b, c, st, _ in bpi_by_adduct[a1]]
            l2 = [(b, c, st) for b, c, st, _ in bpi_by_adduct[a2]]
            (b1, c1, st1), (b2, c2, st2) = _pick_matched_pair(l1, l2)
            adduct_obs_list.append(
                AdductRatioObs(
                    add_a=a1, ce_a=c1, step_a=st1,
                    add_b=a2, ce_b=c2, step_b=st2,
                    y_ratio=math.log(b1 / b2),
                )
            )

    # 3. Within-adduct single-CE BPI decay, stepped-vs-single BPI decay, and BPI-weighted precursor decay
    ce_bpi_list: list[CeDecayObs] = []
    step_bpi_list: list[StepDecayObs] = []
    prec_bpi_list: list[PrecBpiObs] = []

    for aidx, items in bpi_by_adduct.items():
        pol = 0 if ADDUCT_POLARITY[aidx] > 0 else 1
        # Deduplicate single CEs (keep max BPI per rounded CE bin of 2 eV)
        by_ce: dict[int, tuple[float, float, float]] = {}  # bin -> (bpi, ce, prec_tic)
        best_step_bpi = -1.0
        for bval, ce_sgl, is_step, pt in items:
            if is_step:
                if bval > best_step_bpi:
                    best_step_bpi = bval
            elif math.isfinite(ce_sgl):
                k = int(round(ce_sgl / 2.0))
                if k not in by_ce or bval > by_ce[k][0]:
                    by_ce[k] = (bval, ce_sgl, pt)

        ce_pts = sorted(by_ce.values(), key=lambda x: x[1])
        if len(ce_pts) >= 2:
            # Consecutive pairs + (lowest, highest) if >=3 CEs
            pairs_idx = [(i, i + 1) for i in range(len(ce_pts) - 1)]
            if len(ce_pts) >= 3:
                pairs_idx.append((0, len(ce_pts) - 1))
            for i0, i1 in pairs_idx:
                b0, c0, p0 = ce_pts[i0]
                b1, c1, p1 = ce_pts[i1]
                if c1 - c0 >= 10.0:
                    ce_bpi_list.append(CeDecayObs(pol=pol, ce_lo=c0, ce_hi=c1, y_ce=math.log(b1 / b0)))
                    if math.isfinite(p0) and math.isfinite(p1):
                        # Strictly invariant to BPI -> c * BPI because eps scales with b0!
                        eps = PREC_BPI_EPS_FRAC * b0
                        num = p1 * b1 + eps
                        den = p0 * b0 + eps
                        prec_bpi_list.append(
                            PrecBpiObs(pol=pol, ce_lo=c0, ce_hi=c1, y_pbpi=math.log(num / den))
                        )

        if best_step_bpi > 0.0 and len(ce_pts) >= 1:
            # Pick single CE closest to 40 eV for stepped-vs-single contrast
            ref_b, ref_c, _ = min(ce_pts, key=lambda x: abs(x[1] - 40.0))
            step_bpi_list.append(StepDecayObs(pol=pol, ce_sgl=ref_c, y_step=math.log(best_step_bpi / ref_b)))

    # 4. Normalized precursor-survival logit observations (BPI-free!)
    prec_obs_list: list[PrecLogitObs] = []
    for (pol, _), pts in sorted(prec_by_pol_ce.items()):
        ce_m = float(np.mean([x[0] for x in pts]))
        pt_m = float(np.clip(np.mean([x[1] for x in pts]), PREC_LOGIT_EPS, 1.0 - PREC_LOGIT_EPS))
        y_l = math.log(pt_m / (1.0 - pt_m))
        prec_obs_list.append(PrecLogitObs(pol=pol, ce=ce_m, y_logit=y_l))

    return BagObservation(
        pol_obs=pol_obs,
        adduct_obs=tuple(adduct_obs_list),
        ce_bpi_obs=tuple(ce_bpi_list),
        step_bpi_obs=tuple(step_bpi_list),
        prec_obs=tuple(prec_obs_list),
        prec_bpi_obs=tuple(prec_bpi_list),
        presence_bits=(has_pos, has_neg, has_na, has_nh4, has_form, has_cl),
        n_scans=len(scans),
    )


def _student_t_ll_np(
    y: float,
    loc: np.ndarray,
    log_scale: np.ndarray,
    df: float,
) -> np.ndarray:
    ls = np.clip(log_scale, -3.0, 3.0)
    scale = np.exp(ls)
    z = (y - loc) / scale
    half_df = 0.5 * df
    half_df1 = 0.5 * (df + 1.0)
    log_norm = float(gammaln(half_df1) - gammaln(half_df) - 0.5 * math.log(df * math.pi)) - ls
    return log_norm - half_df1 * np.log1p((z * z) / df)


def _ce_curve_np(ce: float, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    x = (min(120.0, max(5.0, float(ce))) - 20.0) / 40.0
    return c1 * x + c2 * (x * x)


def _step_curve_np(c1: np.ndarray, c2: np.ndarray, dstep: np.ndarray) -> np.ndarray:
    g20 = np.zeros_like(c1)
    g40 = c1 * 0.5 + c2 * 0.25
    g60 = c1 + c2
    m = np.maximum(np.maximum(g20, g40), g60)
    lse = m + np.log(np.exp(g20 - m) + np.exp(g40 - m) + np.exp(g60 - m))
    return lse - math.log(3.0) + dstep


def _adduct_ce_term_np(
    alpha_full: np.ndarray,
    ce_params: np.ndarray,
    add_idx: int,
    ce_val: float,
    is_step: bool,
) -> np.ndarray:
    pol = 0 if ADDUCT_POLARITY[add_idx] > 0 else 1
    c1 = ce_params[:, 0] if pol == 0 else ce_params[:, 3]
    c2 = ce_params[:, 1] if pol == 0 else ce_params[:, 4]
    ds = ce_params[:, 2] if pol == 0 else ce_params[:, 5]
    base = alpha_full[:, add_idx]
    if is_step:
        return base + _step_curve_np(c1, c2, ds)
    if math.isfinite(ce_val):
        return base + _ce_curve_np(ce_val, c1, c2)
    return base


def score_bag(
    params: np.ndarray,
    obs: BagObservation,
    log_sigma_base: np.ndarray,
    nu: np.ndarray,
    use_hetero: bool = False,
    lib_alpha_off: np.ndarray | None = None,
    lib_prec_off: np.ndarray | None = None,
    lib_pres_off: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Score K candidates `(K, 33)` against `obs`, returning separate per-channel log-likelihood vectors.

    Every vector is within-formula mean-centered (`ll - mean(ll)`) so it is a pure within-formula
    Bayes factor (returns exact zeros when a channel is not observed in `obs`).
    """
    k = params.shape[0]
    zeros = np.zeros(k, dtype=np.float64)
    if k == 0:
        return {
            "ll_pol": zeros,
            "ll_adduct": zeros,
            "ll_ce_bpi": zeros,
            "ll_step_bpi": zeros,
            "ll_bpi_only": zeros,
            "ll_prec_logit": zeros,
            "ll_prec_bpi": zeros,
            "ll_prec_surv": zeros,
            "ll_pres_full": zeros,
            "ll_pres_obs": zeros,
            "ll_pres_minor": zeros,
        }

    alpha_full = np.zeros((k, 6), dtype=np.float64)
    alpha_full[:, 1:] = params[:, SLICE_ALPHA].astype(np.float64)
    if lib_alpha_off is not None:
        alpha_full = alpha_full + lib_alpha_off[None, :].astype(np.float64)

    ce_p = params[:, SLICE_CE_BPI].astype(np.float64)
    pl_p = params[:, SLICE_PREC_LOGIT].astype(np.float64)
    pb_p = params[:, SLICE_PREC_BPI].astype(np.float64)
    pr_l = params[:, SLICE_PRESENCE].astype(np.float64)
    if lib_pres_off is not None:
        pr_l = pr_l + lib_pres_off[None, :].astype(np.float64)
    dls = params[:, SLICE_DLOGSIG].astype(np.float64) if use_hetero else np.zeros((k, N_CONT), dtype=np.float64)

    lsb = np.asarray(log_sigma_base, dtype=np.float64)
    nu_a = np.asarray(nu, dtype=np.float64)

    def _center(v: np.ndarray) -> np.ndarray:
        return v - float(np.mean(v)) if len(v) > 0 else v

    # 1. Dual-polarity BPI log-ratio
    if obs.pol_obs is not None:
        po = obs.pol_obs
        t_pos = _adduct_ce_term_np(alpha_full, ce_p, po.add_pos, po.ce_pos, po.step_pos)
        t_neg = _adduct_ce_term_np(alpha_full, ce_p, po.add_neg, po.ce_neg, po.step_neg)
        mu_pol = t_pos - t_neg
        ll_pol = _center(_student_t_ll_np(po.y_pol, mu_pol, lsb[0] + dls[:, 0], float(nu_a[0])))
    else:
        ll_pol = zeros.copy()

    # 2. Same-polarity adduct BPI log-ratios (averaged across pairs so multi-adduct stays calibrated)
    if obs.adduct_obs:
        acc = np.zeros(k, dtype=np.float64)
        for ao in obs.adduct_obs:
            ta = _adduct_ce_term_np(alpha_full, ce_p, ao.add_a, ao.ce_a, ao.step_a)
            tb = _adduct_ce_term_np(alpha_full, ce_p, ao.add_b, ao.ce_b, ao.step_b)
            acc += _student_t_ll_np(ao.y_ratio, ta - tb, lsb[1] + dls[:, 1], float(nu_a[1]))
        ll_adduct = _center(acc / float(len(obs.adduct_obs)))
    else:
        ll_adduct = zeros.copy()

    # 3. Within-adduct single-CE BPI decay (averaged across pairs)
    if obs.ce_bpi_obs:
        acc = np.zeros(k, dtype=np.float64)
        for co in obs.ce_bpi_obs:
            c1 = ce_p[:, 0] if co.pol == 0 else ce_p[:, 3]
            c2 = ce_p[:, 1] if co.pol == 0 else ce_p[:, 4]
            mu_ce = _ce_curve_np(co.ce_hi, c1, c2) - _ce_curve_np(co.ce_lo, c1, c2)
            acc += _student_t_ll_np(co.y_ce, mu_ce, lsb[2] + dls[:, 2], float(nu_a[2]))
        ll_ce_bpi = _center(acc / float(len(obs.ce_bpi_obs)))
    else:
        ll_ce_bpi = zeros.copy()

    # 4. Stepped-vs-single CE BPI ratio
    if obs.step_bpi_obs:
        acc = np.zeros(k, dtype=np.float64)
        for so in obs.step_bpi_obs:
            c1 = ce_p[:, 0] if so.pol == 0 else ce_p[:, 3]
            c2 = ce_p[:, 1] if so.pol == 0 else ce_p[:, 4]
            ds = ce_p[:, 2] if so.pol == 0 else ce_p[:, 5]
            mu_st = _step_curve_np(c1, c2, ds) - _ce_curve_np(so.ce_sgl, c1, c2)
            acc += _student_t_ll_np(so.y_step, mu_st, lsb[3] + dls[:, 3], float(nu_a[3]))
        ll_step_bpi = _center(acc / float(len(obs.step_bpi_obs)))
    else:
        ll_step_bpi = zeros.copy()

    ll_bpi_only = ll_pol + ll_adduct + ll_ce_bpi + 0.5 * ll_step_bpi

    # 5. Precursor survival logit (BPI-free!) & BPI-weighted precursor survival decay
    if obs.prec_obs:
        acc = np.zeros(k, dtype=np.float64)
        for po in obs.prec_obs:
            p0 = pl_p[:, 0] if po.pol == 0 else pl_p[:, 3]
            p1 = pl_p[:, 1] if po.pol == 0 else pl_p[:, 4]
            p2 = pl_p[:, 2] if po.pol == 0 else pl_p[:, 5]
            off = float(lib_prec_off[po.pol]) if lib_prec_off is not None else 0.0
            mu_pl = p0 + _ce_curve_np(po.ce, p1, p2) + off
            acc += _student_t_ll_np(po.y_logit, mu_pl, lsb[4] + dls[:, 4], float(nu_a[4]))
        ll_prec_logit = _center(acc / float(len(obs.prec_obs)))
    else:
        ll_prec_logit = zeros.copy()

    if obs.prec_bpi_obs:
        acc = np.zeros(k, dtype=np.float64)
        for pbo in obs.prec_bpi_obs:
            q1 = pb_p[:, 0] if pbo.pol == 0 else pb_p[:, 2]
            q2 = pb_p[:, 1] if pbo.pol == 0 else pb_p[:, 3]
            mu_pb = _ce_curve_np(pbo.ce_hi, q1, q2) - _ce_curve_np(pbo.ce_lo, q1, q2)
            acc += _student_t_ll_np(pbo.y_pbpi, mu_pb, lsb[5] + dls[:, 5], float(nu_a[5]))
        ll_prec_bpi = _center(acc / float(len(obs.prec_bpi_obs)))
    else:
        ll_prec_bpi = zeros.copy()

    ll_prec_surv = ll_prec_logit + ll_prec_bpi

    # 6. Systematic polarity & adduct presence likelihoods
    # log_sigmoid(z) = -log1p(exp(-z)); log(1 - sigmoid(z)) = -log1p(exp(z))
    log_p = -np.logaddexp(0.0, -pr_l)
    log_1mp = -np.logaddexp(0.0, pr_l)
    bits = np.asarray(obs.presence_bits, dtype=np.float64)  # (6,)
    if bits.sum() > 0:
        ll_pres_full = _center((bits[None, :] * log_p + (1.0 - bits[None, :]) * log_1mp).sum(axis=1))
        # Observed-events-only Bayes factor (safe for non-systematic libraries like H1 / NP500!)
        ll_pres_obs = _center((bits[None, :] * log_p).sum(axis=1))
        # Non-default events only (neg, Na, NH4, Form, Cl — fires 0.0 on plain [M+H]+-only bags!)
        minor_bits = bits.copy()
        minor_bits[0] = 0.0
        if minor_bits.sum() > 0:
            ll_pres_minor = _center((minor_bits[None, :] * log_p).sum(axis=1))
        else:
            ll_pres_minor = zeros.copy()
    else:
        ll_pres_full = zeros.copy()
        ll_pres_obs = zeros.copy()
        ll_pres_minor = zeros.copy()

    return {
        "ll_pol": ll_pol,
        "ll_adduct": ll_adduct,
        "ll_ce_bpi": ll_ce_bpi,
        "ll_step_bpi": ll_step_bpi,
        "ll_bpi_only": ll_bpi_only,
        "ll_prec_logit": ll_prec_logit,
        "ll_prec_bpi": ll_prec_bpi,
        "ll_prec_surv": ll_prec_surv,
        "ll_pres_full": ll_pres_full,
        "ll_pres_obs": ll_pres_obs,
        "ll_pres_minor": ll_pres_minor,
    }
