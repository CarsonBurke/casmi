"""Exact scan-local mass matching for isotope-resolved fragment emissions."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.kernels.match_lik import gaussian_log_density

SCAN_STRIDE = 65_536
SIGMA_ABS = 0.0008
SIGMA_PPM = 8e-6
INV_SQRT_2PI = 1 / math.sqrt(2 * math.pi)


def _reference(ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid, credit=None,
               *, item_factor=False):
    """Bounded PyTorch reference, differentiable in ion probability alone."""
    b, k, s, _, v = ion_mz.shape
    p, n_iso = peak_mz.shape[-1], isotope_shift_mz.shape[-1]
    carrier = torch.arange(v, device=ion_mz.device) % 2
    real_scan = torch.arange(s, device=ion_mz.device)[None, None, :, None]
    peak_mz = peak_mz.double()
    tolerance = (peak_mz * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
    sigma = (peak_mz * SIGMA_PPM).clamp_min(SIGMA_ABS)
    key = (peak_mz + peak_scan * SCAN_STRIDE).masked_fill(~peak_valid, torch.inf)
    key, order = key.sort(dim=-1, stable=True)
    probability = ion_prob.new_zeros((b, k, p))
    density = torch.zeros_like(probability)
    matched = torch.zeros_like(ion_prob)
    for start in range(0, n_iso, 8):
        stop = min(start + 8, n_iso)
        mass = ion_mz.double()[..., None] + isotope_shift_mz.double()[:, None, :, None, None, start:stop]
        query = (mass + real_scan[..., None, None] * SCAN_STRIDE).reshape(b, -1).contiguous()
        pos = torch.searchsorted(key, query)
        left, right = (pos - 1).clamp_min(0), pos.clamp_max(p - 1)
        # Resolve exact duplicate centroids by stable source order.
        left = torch.searchsorted(key, key.gather(-1, left))
        left, right = order.gather(-1, left), order.gather(-1, right)

        def eligible(index, d):
            same_scan = peak_scan.gather(-1, index).view(b, k, s, -1) == real_scan
            return same_scan.flatten(1) & peak_valid.gather(-1, index) & (d <= tolerance.gather(-1, index))

        ld = (mass.flatten(1) - peak_mz.gather(-1, left)).abs()
        rd = (mass.flatten(1) - peak_mz.gather(-1, right)).abs()
        lv, rv = eligible(left, ld), eligible(right, rd)
        take_left = lv & (~rv | (ld <= rd))
        index = torch.where(take_left, left, right).view(*ion_prob.shape, stop - start)
        hit = (lv | rv).view_as(index) & (ion_prob[..., None] > 0)
        isotope = isotope_prob[..., start:stop].index_select(-2, carrier)
        share = ion_prob[..., None] * isotope
        share = share.masked_fill(~hit, 0)
        index = index.flatten(2)
        if credit is not None:
            weights = credit.gather(-1, index).view_as(share).masked_fill(~hit, 0.)
            item = isotope.masked_fill(~hit, 0.) if item_factor else share
            matched = matched + (item * weights).sum(-1)
            continue
        item = isotope.masked_fill(~hit, 0.) if item_factor else share
        matched = matched + item.sum(-1)
        probability = probability.scatter_add(-1, index, share.flatten(2))
        width = sigma.gather(-1, index.flatten(1)).view_as(index).float()
        error = torch.where(take_left, ld, rd).view_as(index).float().masked_fill(~hit.flatten(2), 0)
        # Padding may contain NaN masses. Only admitted observations define a kernel.
        width = width.masked_fill(~hit.flatten(2), 1)
        kernel = (-.5 * (error / width).square()).exp() * (INV_SQRT_2PI / width)
        density = density.scatter_add(-1, index, share.flatten(2) * kernel)
    return probability, matched, density


def aggregate_ions(
    ion_mz: torch.Tensor, ion_prob: torch.Tensor, isotope_prob: torch.Tensor, isotope_shift_mz: torch.Tensor,
    peak_mz: torch.Tensor, peak_scan: torch.Tensor, peak_valid: torch.Tensor,
    *, measurement: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each isotope stick to the nearest eligible centroid of its scan.

    The carrier index is the item index modulo two. Zero or negative item
    probability marks padded geometry and has zero gradient. Isotope
    probabilities and physical masses are fixed, so gradients only flow to
    item probabilities. Return peak probability, matched item probability,
    and Gaussian signal density in units of inverse Da. Optional measurement
    parameters (offset in ppm, log ppm width, log absolute width), each
    (B,S), select the Forward-v4 measurement for every in-window edge.
    Nearest assignments conserve mass for diagnostics and atom credit.
    """
    _validate_inputs(ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid)
    ion_mz, isotope_prob, isotope_shift_mz, peak_mz = (
        x.detach() for x in (ion_mz, isotope_prob, isotope_shift_mz, peak_mz)
    )
    calibration = _peak_measurement(ion_mz, peak_mz, peak_scan, peak_valid, measurement)
    if ion_prob.device.type == "cuda":
        index = _peak_index(peak_mz, peak_scan, peak_valid, isotope_shift_mz)
        return _cuda_match(ion_mz.double().contiguous(), ion_prob.contiguous(), isotope_prob.contiguous(),
                           isotope_shift_mz.double().contiguous(), *index, *calibration, False)
    probability, matched, density = _reference(
        ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid,
    )
    if measurement is not None:
        density = _reference_all_edges(
            ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid, *calibration,
        )
    return probability, matched, density


def _peak_measurement(ion_mz, peak_mz, peak_scan, peak_valid, measurement):
    if measurement is None:
        return None, None
    shape = (ion_mz.shape[0], ion_mz.shape[2])
    if any(x.shape != shape or x.dtype != torch.float32 for x in measurement):
        raise ValueError("measurement requires float32 (B,S) offset ppm, log sigma ppm and log sigma abs")
    offset, ppm, absolute = measurement
    index = peak_scan.clamp(0, shape[1] - 1).long()
    mz = peak_mz.masked_fill(~peak_valid, 0.).float()
    shift = offset.gather(1, index) * mz * 1e-6
    var = (ppm.exp().gather(1, index) * mz * 1e-6).square() + absolute.exp().gather(1, index).square()
    return shift.contiguous(), var.contiguous()


def _reference_all_edges(ion_mz, ion_prob, isotope_prob, shift, peak_mz, peak_scan, peak_valid, bias, variance):
    """Bounded CPU reference for the calibrated many-to-many observation density."""
    b, k, s, _, v = ion_mz.shape
    carrier = torch.arange(v, device=ion_mz.device) % 2
    ion_scan = torch.arange(s, device=ion_mz.device)[None, None, :, None, None, None, None]
    blocks = []
    for start in range(0, peak_mz.shape[-1], 16):
        stop = min(start + 16, peak_mz.shape[-1])
        centroid = peak_mz[:, None, None, None, None, None, start:stop].double()
        scan = peak_scan[:, None, None, None, None, None, start:stop]
        valid = peak_valid[:, None, None, None, None, None, start:stop]
        tol = (centroid * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
        delta = bias[:, None, None, None, None, None, start:stop]
        var = variance[:, None, None, None, None, None, start:stop]
        density = ion_prob.new_zeros((b, k, stop - start))
        for left in range(0, shift.shape[-1], 8):
            right = min(left + 8, shift.shape[-1])
            theoretical = ion_mz.double()[..., None, None] + shift[:, None, :, None, None, left:right, None]
            dm = centroid - theoretical
            hit = valid & (scan == ion_scan) & (dm.abs() <= tol) & (ion_prob[..., None, None] > 0)
            dm = dm.masked_fill(~hit, 0).float() - delta
            gauss = (-.5 * dm.square() / var - .5 * (2 * math.pi * var).log()).exp()
            shares = ion_prob[..., None] * isotope_prob[..., left:right].index_select(-2, carrier)
            density = density + (shares[..., None] * gauss).masked_fill(~hit, 0.).sum((2, 3, 4, 5))
        blocks.append(density)
    return torch.cat(blocks, dim=-1)


def project_peak_credit(
    ion_mz: torch.Tensor, ion_prob: torch.Tensor, isotope_prob: torch.Tensor, isotope_shift_mz: torch.Tensor,
    peak_mz: torch.Tensor, peak_scan: torch.Tensor, peak_valid: torch.Tensor, credit: torch.Tensor,
) -> torch.Tensor:
    """Return matched ion probability weighted by fixed credit at each assigned centroid.

    Credit has shape (B,K,P). For capped attribution, use the ratio of credited
    peak mass to predicted peak mass. Gradients flow only to ion probabilities.
    """
    _validate_inputs(ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid)
    b, k = ion_prob.shape[:2]
    if credit.shape != (b, k, peak_mz.shape[-1]) or not credit.is_floating_point():
        raise ValueError("peak credit must be floating with shape (B,K,P)")
    ion_mz, isotope_prob, isotope_shift_mz, peak_mz = (
        x.detach() for x in (ion_mz, isotope_prob, isotope_shift_mz, peak_mz)
    )
    credit = credit.detach().to(ion_prob.dtype)
    if ion_prob.device.type == "cuda":
        index = _peak_index(peak_mz, peak_scan, peak_valid, isotope_shift_mz)
        weights, _, _ = _cuda_grad(
            ion_mz.double().contiguous(), ion_prob.detach().contiguous(), isotope_prob.contiguous(),
            isotope_shift_mz.double().contiguous(), *index, None, None, credit, None, None, False,
        )
        return weights * ion_prob.masked_fill(~(ion_prob > 0), 0.)
    return _reference(ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid, credit)[1]


def grouped_ion_evidence(ion_mz, ion_prob, isotope_prob, shift, mz, scan, valid, *,
                         groups, representatives, measurement, peak_weight=None):
    """Match each neutral-formula variant once and expand its factors to fragment slots.

    Groups come from exact neutral formula IDs. Their representatives must
    have identical masses and isotope envelopes to every group member.
    Fragment probabilities enter after softmax, at their original resolution.
    """
    b, k, s, _, v = ion_prob.shape
    u = representatives.shape[-1]
    group = groups.clamp_min(0).long()[:, :, None, :, None].expand_as(ion_prob)
    representative = representatives.clamp_min(0).long()[:, :, None, :, None]
    probability = ion_prob.masked_fill(~(ion_prob > 0) | (groups[:, :, None, :, None] < 0), 0.)
    group_prob = probability.new_zeros((b, k, s, u, v)).scatter_add(-2, group, probability)
    mass = ion_mz.detach().gather(-2, representative.expand(b, k, s, u, v)).double().contiguous()
    isotope = isotope_prob.detach().gather(
        -3, representative.unsqueeze(-1).expand(b, k, s, u, 2, shift.shape[-1]),
    ).contiguous()
    shift = shift.detach().double().contiguous()
    mz = mz.detach()
    calibration = _peak_measurement(mass, mz, scan, valid, measurement)
    if ion_prob.is_cuda:
        index = _peak_index(mz, scan, valid, shift)
        peak, matched, density = _cuda_match(
            mass, group_prob, isotope, shift, *index, *calibration, True,
        )
    else:
        peak, matched, density = _reference(mass, group_prob, isotope, shift, mz, scan, valid, item_factor=True)
        if measurement is not None:
            density = _reference_all_edges(mass, group_prob, isotope, shift, mz, scan, valid, *calibration)

    explained = None
    if peak_weight is not None:
        # Match the existing detached credit and its zero-support convention.
        peak_detached = peak.detach()
        supported = peak_detached > 0
        credit = (peak_weight[:, None] / torch.where(supported, peak_detached, 1.)).clamp_max(1.)
        credit = credit.masked_fill(~supported, 0.).detach().to(ion_prob.dtype)
        if ion_prob.is_cuda:
            factor, _, _ = _cuda_grad(
                mass, group_prob.detach(), isotope, shift, *index, None, None, credit, None, None, False,
            )
        else:
            factor = _reference(mass, group_prob, isotope, shift, mz, scan, valid, credit, item_factor=True)[1]
        explained = (probability * factor.gather(-2, group)).sum(-1)
    return peak, probability * matched.gather(-2, group), density, explained


def _validate_inputs(ion_mz, ion_prob, isotope_prob, isotope_shift_mz, peak_mz, peak_scan, peak_valid):
    if ion_mz.ndim != 5 or ion_prob.shape != ion_mz.shape:
        raise ValueError("ion tensors require common shape (B,K,S,F,V)")
    b, k, s, f, v = ion_mz.shape
    if isotope_shift_mz.ndim != 3 or isotope_shift_mz.shape[:2] != (b, s):
        raise ValueError("isotope shift must have shape (B,S,I)")
    n_iso = isotope_shift_mz.shape[-1]
    if isotope_prob.shape != (b, k, s, f, 2, n_iso) or min(s, f, v, n_iso) < 1:
        raise ValueError("isotope probability must have shape (B,K,S,F,2,I) with nonempty axes")
    if peak_mz.ndim != 2 or peak_mz.shape[0] != b or peak_mz.shape[-1] < 1:
        raise ValueError("peak m/z must have shape (B,P) with at least one slot")
    if peak_valid.shape != peak_mz.shape or peak_scan.shape != peak_mz.shape:
        raise ValueError("peak arrays require common shape (B,P)")
    if ion_prob.dtype != torch.float32 or isotope_prob.dtype != torch.float32:
        raise ValueError("ion and isotope probabilities require float32")


def _peak_index(peak_mz, peak_scan, peak_valid, isotope_shift_mz):
    """Prepare once per scan the reverse index of possible monoisotopic centroids."""
    sorted_key, source = (peak_mz.double() + peak_scan * SCAN_STRIDE).masked_fill(
        ~peak_valid, torch.inf,
    ).sort(dim=-1, stable=True)
    mz = peak_mz.double().gather(-1, source).masked_fill(~sorted_key.isfinite(), 0.)
    scan = peak_scan.gather(-1, source).masked_fill(~sorted_key.isfinite(), -1)
    n_iso = isotope_shift_mz.shape[-1]
    shift = isotope_shift_mz.double().gather(1, scan.clamp_min(0)[..., None].expand(-1, -1, n_iso))
    centers = sorted_key[..., None] - shift
    reverse, reverse_order = centers.flatten(1).sort(dim=-1, stable=True)
    # The cushion covers floating-point rounding from reversing the isotope shift
    # and adding the scan offset. Final eligibility uses the original masses.
    radius = (mz.amax(-1) * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS) + 1e-8
    return mz, scan, source, reverse, reverse_order, radius


@triton.jit
def _lower_bound(KEYS, q, active, n, TILE: tl.constexpr):
    lo = tl.full((TILE,), 0, tl.int32)
    hi = tl.full((TILE,), n, tl.int32)
    levels = n
    while levels > 0:
        mid = (lo + hi) // 2
        live = active & (lo < hi)
        left = tl.load(KEYS + mid, live, other=float("inf")) < q
        lo = tl.where(live & left, mid + 1, lo)
        hi = tl.where(live & ~left, mid, hi)
        levels = levels // 2
    return lo


@triton.jit
def _sigma(mz, floor: tl.constexpr, ppm: tl.constexpr):
    return tl.maximum(floor, mz * ppm).to(tl.float32)


@triton.jit
def _tolerance(mz, floor: tl.constexpr, ppm: tl.constexpr):
    return tl.maximum(floor, mz * ppm)


@triton.jit
def _distance(MZ, SCAN, at, active, scan, theoretical, FLOOR: tl.constexpr, PPM: tl.constexpr):
    centroid = tl.load(MZ + at, active, other=0)
    ordinal = tl.load(SCAN + at, active, other=-1)
    error = tl.abs(theoretical - centroid)
    return tl.where(active & (ordinal == scan) & (error <= _tolerance(centroid, FLOOR, PPM)), error, float("inf"))


@triton.jit
def _sparse_match(
    MASS, ION_PROB, ISOTOPE_PROB, ISOTOPE_SHIFT, MZ, SCAN, SOURCE, REVERSE, REVERSE_ORDER, RADIUS,
    PEAK_OUT, ITEM_OUT, DENSITY_OUT, PEAK_GRAD, ITEM_GRAD, DENSITY_GRAD,
    OFFSET, VARIANCE, OFFSET_OUT, VARIANCE_OUT,
    k, s, f, v, p, n_iso, TILE: tl.constexpr, BACKWARD: tl.constexpr,
    HAS_PEAK: tl.constexpr, HAS_ITEM: tl.constexpr, HAS_DENSITY: tl.constexpr,
    CALIBRATED: tl.constexpr, MEASURE_GRAD: tl.constexpr, ITEM_FACTOR: tl.constexpr,
    STRIDE: tl.constexpr, FLOOR: tl.constexpr, PPM: tl.constexpr,
    SIGMA_FLOOR: tl.constexpr, SIGMA_RELATIVE: tl.constexpr, NORMAL_DENSITY: tl.constexpr,
):
    row = tl.program_id(1)
    b, scan = row // (k * s), row % s
    candidate = row // s
    local = tl.program_id(0) * TILE + tl.arange(0, TILE)
    item = row * (f * v) + local
    ion_prob = tl.load(ION_PROB + item, local < f * v, other=0)
    live = (local < f * v) & (ion_prob > 0)
    mono = tl.load(MASS + item, live, other=0)
    radius = tl.load(RADIUS + b)
    key = mono + scan.to(tl.float64) * STRIDE
    n_reverse = p * n_iso
    rev = REVERSE + b * n_reverse
    at = _lower_bound(rev, key - radius, live, n_reverse, TILE)
    item_sum = tl.full((TILE,), 0., tl.float32)
    entry = tl.load(rev + at, live & (at < n_reverse), other=float("inf"))
    active = live & (at < n_reverse) & (entry <= key + radius)
    if BACKWARD and HAS_ITEM:
        g_item = tl.load(ITEM_GRAD + item, live, other=0)
    while tl.sum(active.to(tl.int32), 0) > 0:
        joint = tl.load(REVERSE_ORDER + b * n_reverse + at, active, other=0).to(tl.int32)
        cent_ord, nuclide = joint // n_iso, joint % n_iso
        centroid = tl.load(MZ + b * p + cent_ord, active, other=0)
        ord_scan = tl.load(SCAN + b * p + cent_ord, active, other=-1)
        delta = tl.load(ISOTOPE_SHIFT + (b * s + scan) * n_iso + nuclide, active, other=0)
        theoretical = mono + delta
        difference = centroid - theoretical
        error = tl.abs(difference)
        in_window = active & (scan == ord_scan) & (error <= _tolerance(centroid, FLOOR, PPM))
        # Tolerance bounds increase monotonically with m/z. If a farther centroid
        # could win, the adjacent centroid on that side is also eligible and no
        # farther. Stable sorted order gives the left centroid precedence on ties.
        left = _distance(
            MZ + b * p, SCAN + b * p, cent_ord - 1, in_window & (cent_ord > 0), scan, theoretical, FLOOR, PPM,
        )
        right = _distance(
            MZ + b * p, SCAN + b * p, cent_ord + 1, in_window & (cent_ord + 1 < p), scan, theoretical, FLOOR, PPM,
        )
        hit = in_window & (error < left) & (error <= right)
        density_hit = in_window if CALIBRATED else hit
        source = tl.load(SOURCE + b * p + cent_ord, density_hit, other=0).to(tl.int32)
        carrier = (local % v) % 2
        isotope = ((row * f + local // v) * 2 + carrier) * n_iso + nuclide
        isotope_p = tl.load(ISOTOPE_PROB + isotope, density_hit, other=0)
        output = candidate * p + source
        if not BACKWARD or HAS_DENSITY:
            if CALIBRATED:
                measure_index = b * p + source
                offset = tl.load(OFFSET + measure_index, density_hit, other=0.)
                variance = tl.load(VARIANCE + measure_index, density_hit, other=1.)
                signed_error = difference.to(tl.float32) - offset
                density = tl.exp(gaussian_log_density(signed_error, variance))
            else:
                sigma = _sigma(centroid, SIGMA_FLOOR, SIGMA_RELATIVE)
                distance = error.to(tl.float32) / sigma
                density = tl.exp(-.5 * distance * distance) * (NORMAL_DENSITY / sigma)
        if BACKWARD:
            grad = tl.full((TILE,), 0., tl.float32)
            if HAS_ITEM:
                grad += g_item
            if HAS_PEAK:
                grad += tl.load(PEAK_GRAD + output, hit, other=0)
            item_sum += tl.where(hit, isotope_p * grad, 0.)
            if HAS_DENSITY:
                density_grad = tl.load(DENSITY_GRAD + output, density_hit, other=0) * density
                item_sum += tl.where(density_hit, isotope_p * density_grad, 0.)
                if MEASURE_GRAD:
                    edge_grad = density_grad * isotope_p * ion_prob
                    contribute = density_hit & (isotope_p > 0)
                    scaled_sq = signed_error * signed_error / variance
                    tl.atomic_add(OFFSET_OUT + measure_index, edge_grad * signed_error / variance,
                                  contribute, sem="relaxed")
                    tl.atomic_add(VARIANCE_OUT + measure_index, edge_grad * .5 * (scaled_sq - 1.) / variance,
                                  contribute, sem="relaxed")
        else:
            share = ion_prob * isotope_p
            contribute = hit & (isotope_p > 0)
            tl.atomic_add(PEAK_OUT + output, share, contribute, sem="relaxed")
            tl.atomic_add(DENSITY_OUT + output, share * density, density_hit & (isotope_p > 0), sem="relaxed")
            item_sum += tl.where(hit, isotope_p if ITEM_FACTOR else share, 0.)
        at += 1
        entry = tl.load(rev + at, active & (at < n_reverse), other=float("inf"))
        active = active & (at < n_reverse) & (entry <= key + radius)
    tl.store(ITEM_OUT + item, item_sum, local < f * v)


@triton_op("casmi::specworld_isotope_match", mutates_args={})
def _cuda_match(
    mass: torch.Tensor, ion_prob: torch.Tensor, isotope_prob: torch.Tensor, shift: torch.Tensor,
    mz: torch.Tensor, scan: torch.Tensor, source: torch.Tensor, reverse: torch.Tensor,
    reverse_order: torch.Tensor, radius: torch.Tensor, offset: torch.Tensor | None,
    variance: torch.Tensor | None, item_factor: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, k, s, f, v = ion_prob.shape
    p, n_iso = mz.shape[-1], shift.shape[-1]
    peaks = ion_prob.new_zeros((b, k, p))
    density = torch.zeros_like(peaks)
    matched = torch.empty_like(ion_prob)
    block = 64
    wrap_triton(_sparse_match)[(triton.cdiv(f * v, block), b * k * s)](
        mass, ion_prob, isotope_prob, shift, mz, scan, source, reverse, reverse_order, radius,
        peaks, matched, density, ion_prob, ion_prob, ion_prob,
        ion_prob if offset is None else offset, ion_prob if variance is None else variance, ion_prob, ion_prob,
        k, s, f, v, p, n_iso, block, False, False, False, False, offset is not None, False, item_factor,
        SCAN_STRIDE, MATCH_ABS, MATCH_PPM * 1e-6, SIGMA_ABS, SIGMA_PPM, INV_SQRT_2PI,
        num_warps=2, enable_fp_fusion=False,
    )
    return peaks, matched, density


@triton_op("casmi::specworld_isotope_match_grad", mutates_args={})
def _cuda_grad(
    mass: torch.Tensor, ion_prob: torch.Tensor, isotope_prob: torch.Tensor, shift: torch.Tensor,
    mz: torch.Tensor, scan: torch.Tensor, source: torch.Tensor, reverse: torch.Tensor,
    reverse_order: torch.Tensor, radius: torch.Tensor, offset: torch.Tensor | None,
    variance: torch.Tensor | None, peak_grad: torch.Tensor | None,
    item_grad: torch.Tensor | None, density_grad: torch.Tensor | None, measure_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, k, s, f, v = ion_prob.shape
    p, n_iso = mz.shape[-1], shift.shape[-1]
    gradient = torch.empty_like(ion_prob)
    offset_grad = ion_prob.new_zeros((b, p) if measure_grad else (0,))
    var_grad = torch.zeros_like(offset_grad)
    block = 64
    wrap_triton(_sparse_match)[(triton.cdiv(f * v, block), b * k * s)](
        mass, ion_prob, isotope_prob, shift, mz, scan, source, reverse, reverse_order, radius,
        ion_prob, gradient, ion_prob,
        ion_prob if peak_grad is None else peak_grad.contiguous(),
        ion_prob if item_grad is None else item_grad.contiguous(),
        ion_prob if density_grad is None else density_grad.contiguous(),
        ion_prob if offset is None else offset, ion_prob if variance is None else variance, offset_grad, var_grad,
        k, s, f, v, p, n_iso, block, True, peak_grad is not None, item_grad is not None, density_grad is not None,
        offset is not None, measure_grad and density_grad is not None, False,
        SCAN_STRIDE, MATCH_ABS, MATCH_PPM * 1e-6, SIGMA_ABS, SIGMA_PPM, INV_SQRT_2PI,
        num_warps=2, enable_fp_fusion=False,
    )
    return gradient, offset_grad, var_grad


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])
    ctx.set_materialize_grads(False)
    if inputs[-1]:
        ctx.mark_non_differentiable(output[1])


def _backward(ctx, peak_grad, item_grad, density_grad):
    measure_grad = any(ctx.needs_input_grad[-3:-1])
    gradient, offset, variance = _cuda_grad(*ctx.saved_tensors, peak_grad, item_grad, density_grad, measure_grad)
    return (None, gradient, None, None, None, None, None, None, None, None,
            offset if measure_grad else None, variance if measure_grad else None, None)


_cuda_match.register_autograd(_backward, setup_context=_save)
