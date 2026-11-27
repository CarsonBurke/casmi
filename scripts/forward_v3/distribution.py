"""Project the frozen monoisotopic ion distribution onto measured peaks and one other bin.

Each valid ion contributes its probability exactly once. The signed native
matching geometry defines eligible edges. Among overlapping windows an ion
goes to the smallest absolute calibrated error, then the earlier peak. This
is a discrete partition rather than a density sampled at peak centroids.
"""

from __future__ import annotations

import torch
import triton as tr
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi.kernels.match_lik import ITEM_TILE, N_ITEMS, _compact_op, _edge_op, _mass
from scripts.forward_v3.train import AugmentedForward

FEATURES = (
    "assigned_ion_mass", "cosine_linear", "cosine_sqrt", "bhattacharyya", "js_divergence",
    "base_peak_agreement", "top5_overlap", "noise_weighted_bc", "obs_mass_mean", "pred_mass_mean",
    "neg_peak_absence",
)
MAX_PEAKS = 128


@tr.jit
def _assign(
    EP, EI, DM, MZ, COUNT, PS, DOM, MODE, OFFSET, OWNER, E: tl.constexpr, B: tl.constexpr,
):
    edge = tl.program_id(0) * B + tl.arange(0, B)
    real = edge < tl.minimum(tl.load(COUNT), E)
    p = tl.load(EP + edge, real, other=0)
    owner = tl.load(EI + edge, real, other=0)
    d = tl.load(DM + edge, real, other=0.0)
    mz = tl.load(MZ + edge, real, other=0.0)
    s = tl.load(PS + p, real, other=0)
    dom = tl.load(DOM + s, real, other=0)
    mode = tl.load(MODE + s, real, other=0)
    offset = tl.load(OFFSET + 2 * dom + mode, real, other=0.0)
    error = tl.abs(d - offset * mz * 1e-6) + 0.0
    # Nonnegative float32 bit order equals numerical order. The edge suffix
    # gives the earlier measured peak on ties and identifies the sole winner.
    key = (error.to(tl.int32, bitcast=True).to(tl.int64) << 32) | edge.to(tl.int64)
    tl.atomic_min(OWNER + owner, key, sem="relaxed", mask=real)


@tr.jit
def _deposit(EI, OWNER, L, PTR, PS, SV, Z, P, B: tl.constexpr):
    p = tl.program_id(0)
    s = tl.load(PS + p)
    z = tl.load(Z + s)
    acc = tl.full((B,), 0.0, tl.float32)
    if tl.load(SV + s) and z > -float("inf"):
        start, end = tl.load(PTR + p), tl.load(PTR + p + 1)
        for at in range(start, end, B):
            edge = at + tl.arange(0, B)
            valid = edge < end
            item = tl.load(EI + edge, valid, other=0)
            key = tl.load(OWNER + item, valid, other=-1)
            sole = valid & ((key & 0xffffffff) == edge)
            logit = tl.load(L + item, sole, other=-float("inf"))
            acc += tl.exp(logit - z)
    tl.store(P + p, tl.sum(acc, 0))


@tr.jit
def _predicted_moment(L, IV, RP, Z, M, CH, CA, PMZ, SV, OWNER, OUT, ABSENCE, B: tl.constexpr):
    s = tl.program_id(0)
    z = tl.load(Z + s)
    moment = tl.full((), 0.0, tl.float32)
    missing = tl.full((), 0.0, tl.float32)
    if tl.load(SV + s) and z > -float("inf"):
        pmz = tl.load(PMZ + s)
        charge = tl.load(CH + s)
        carrier = tl.load(CA + s)
        a, b = tl.load(RP + s), tl.load(RP + s + 1)
        off = tl.arange(0, B)[:, None]
        j = tl.arange(0, ITEM_TILE)[None, :]
        total = tl.full((B, ITEM_TILE), 0.0, tl.float32)
        brightest = tl.full((B, ITEM_TILE), 0.0, tl.float32)
        for start in range(a, b, B):
            r = start + off
            bits = tl.load(IV + r, r < b, other=0)
            valid = ((bits >> j) & 1) != 0
            item = r * N_ITEMS + j
            valid = valid & (j < N_ITEMS)
            logits = tl.load(L + item, valid, other=-float("inf"))
            owner = tl.load(OWNER + item, valid, other=0)
            mass = tl.load(M + r, r < b, other=0.0)
            mz, _ = _mass(mass, j, charge, carrier, tl.full((), 0.0, tl.float64))
            probability = tl.exp(logits - z)
            total += probability * (mz / pmz).to(tl.float32)
            brightest = tl.maximum(brightest, tl.where(owner == 0x7fffffffffffffff, probability, 0.0))
        moment = tl.sum(tl.sum(total, 1), 0)
        missing = tl.max(tl.max(brightest, 1), 0)
    tl.store(OUT + s, moment)
    tl.store(ABSENCE + s, -missing)


@tr.jit
def _safe_ratio(n, d):
    return n / tl.where(d > 0.0, d, 1.0)


@tr.jit
def _js_term(a, mix):
    return tl.where(a > 0.0, a * (tl.log(tl.where(a > 0.0, a, 1.0)) - tl.log(tl.where(mix > 0.0, mix, 1.0))), 0.0)


@tr.jit
def _rank_keys(weight, index, CAP: tl.constexpr):
    # Compare nonnegative float32s by weight, then by increasing peak index.
    # Zero encodes an absent peak and cannot win against positive support.
    hi = weight.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    lo = (CAP - index).to(tl.uint64)
    return tl.where(weight > 0.0, hi | lo, tl.full((), 0, tl.uint64))


@tr.jit
def _features(P, W, GATE, MZ, PMZ, PP, PRED, ABSENCE, SV, OUT, CAP: tl.constexpr, K: tl.constexpr, F: tl.constexpr):
    s = tl.program_id(0)
    a, b = tl.load(PP + s), tl.load(PP + s + 1)
    if tl.load(SV + s):
        j = tl.arange(0, CAP)
        on = a + j < b
        mz = tl.load(MZ + a + j, on, other=0.0)
        pmz = tl.load(PMZ + s)
        qroot = tl.load(W + a + j, on, other=0.0)
        intensity = qroot * qroot
        gate = tl.load(GATE + a + j, on, other=0.0)
        gated = intensity / (1.0 + tl.exp(gate))
        # Duplicate centroids share the first bin, which already owns each
        # predicted ion on equal-error ties. Shift observed mass into it too.
        previous = tl.load(MZ + a + j - 1, on & (j > 0), other=-1.0)
        repeat = on & (mz == previous)
        right = (j + 1) % CAP
        while tl.sum(repeat.to(tl.int32), 0) > 0:
            intensity = tl.where(repeat, 0.0, intensity) + tl.gather(tl.where(repeat, intensity, 0.0), right, 0)
            gated = tl.where(repeat, 0.0, gated) + tl.gather(tl.where(repeat, gated, 0.0), right, 0)
            repeat = repeat & tl.gather(repeat, right, 0)
        q = _safe_ratio(intensity, tl.sum(intensity, 0))
        p_raw = tl.load(P + a + j, on, other=0.0)
        # Guard only floating-point accumulation above unit mass. Every valid
        # ion can deposit into one measured bin at most once by construction.
        p = p_raw / tl.maximum(tl.sum(p_raw, 0), 1.0)
        assigned = tl.minimum(tl.sum(p, 0), 1.0)
        other = 1.0 - assigned
        linear = _safe_ratio(tl.sum(q * p, 0), tl.sqrt(tl.sum(q * q, 0) * (tl.sum(p * p, 0) + other * other)))
        bc = tl.sum(tl.sqrt(q * p), 0)
        sqrt_cosine = _safe_ratio(bc, tl.sqrt(assigned))
        mix = 0.5 * (q + p)
        js = 0.5 * (tl.sum(_js_term(q, mix) + _js_term(p, mix), 0) + other * 0.6931471805599453)

        kr = tl.arange(0, K)
        top_true = tl.topk(_rank_keys(q, j, CAP), K)
        top_pred = tl.topk(_rank_keys(p, j, CAP), K)
        true_valid = (kr < 5) & (top_true != 0)
        pred_valid = (kr < 5) & (top_pred != 0)
        true_idx = top_true & 0xffffffff
        pred_idx = top_pred & 0xffffffff
        top_agree = tl.sum(tl.sum((true_idx[:, None] == pred_idx[None, :])
                          & true_valid[:, None] & pred_valid[None, :], 1), 0)
        top5 = _safe_ratio(top_agree.to(tl.float32), tl.sum(true_valid, 0).to(tl.float32))
        true_base = tl.sum(tl.where(kr == 0, true_idx, tl.full((), 0, tl.uint64)), 0)
        pred_base = tl.sum(tl.where(kr == 0, pred_idx, tl.full((), 0, tl.uint64)), 0)
        base = (true_base != 0) & (true_base == pred_base)

        weighted_bc = tl.sum(tl.sqrt(p * _safe_ratio(gated, tl.sum(gated, 0))), 0)
        obs = tl.sum(q * (mz / pmz).to(tl.float32), 0)
        pred = tl.load(PRED + s)
        out = OUT + s * F
        tl.store(out + 0, assigned)
        tl.store(out + 1, linear)
        tl.store(out + 2, sqrt_cosine)
        tl.store(out + 3, bc)
        tl.store(out + 4, tl.maximum(js, 0.0))
        tl.store(out + 5, base.to(tl.float32))
        tl.store(out + 6, top5)
        tl.store(out + 7, weighted_bc)
        tl.store(out + 8, obs)
        tl.store(out + 9, pred)
        tl.store(out + 10, tl.load(ABSENCE + s))
    else:
        feature = tl.arange(0, 16)
        tl.store(OUT + s * F + feature, 0.0, feature < F)


@triton_op("casmi::forward_v31_distribution", mutates_args={})
def _distribution(
    logits: torch.Tensor,
    gate: torch.Tensor,
    valid_items: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    mz: torch.Tensor,
    count: torch.Tensor,
    peak_spec: torch.Tensor,
    peak_weight: torch.Tensor,
    peak_mz: torch.Tensor,
    domain: torch.Tensor,
    mode: torch.Tensor,
    offset: torch.Tensor,
    spec_valid: torch.Tensor,
    row_mass: torch.Tensor,
    charge: torch.Tensor,
    carrier: torch.Tensor,
    precursor: torch.Tensor,
    z: torch.Tensor,
    row_ptr: torch.Tensor,
    peak_ptr: torch.Tensor,
    edge_ptr: torch.Tensor,
) -> torch.Tensor:
    """Reuse compact matches, valid-item bits and complete native ion normalizers."""
    owner = torch.full((logits.numel(),), torch.iinfo(torch.int64).max, device=logits.device, dtype=torch.int64)
    projected = torch.empty_like(peak_weight)
    moment = torch.empty_like(z)
    absence = torch.empty_like(z)
    features = logits.new_empty((z.numel(), len(FEATURES)))
    wrap_triton(_assign)[(tr.cdiv(ep.numel(), 256),)](
        ep, ei, dm, mz, count, peak_spec, domain, mode, offset, owner, ep.numel(), 256, enable_fp_fusion=False,
    )
    wrap_triton(_deposit)[(peak_spec.numel(),)](
        ei, owner, logits, edge_ptr, peak_spec, spec_valid, z, projected, 32, num_warps=1,
    )
    wrap_triton(_predicted_moment)[(z.numel(),)](
        logits, valid_items, row_ptr, z, row_mass, charge, carrier, precursor, spec_valid, owner, moment, absence, 16,
        num_warps=4, enable_fp_fusion=False,
    )
    wrap_triton(_features)[(z.numel(),)](
        projected, peak_weight, gate, peak_mz, precursor, peak_ptr, moment, absence, spec_valid, features,
        MAX_PEAKS, 8, len(FEATURES), num_warps=4,
    )
    return features


class DistributionTile(AugmentedForward):
    """Frozen peak-gate Forward-v3 likelihood plus a mass-preserving readout."""

    def __init__(self, model, shape, hits=4):
        super().__init__(model, shape, hits)
        if not model.per_peak_noise or model.residual is not None:
            raise ValueError("distribution readout requires the frozen native peak model")
        self.matcher = self._match_distribution

    @staticmethod
    def _match_distribution(batch, logits, gate, offset, lp, la, *, edges, hits, per_peak):
        ps, rs, sv = batch["peak_spec"], batch["row_spec"], batch["spec_valid"]
        mass, charge, carrier = batch["row_mass"], batch["spec_charge"], batch["spec_carrier_mass"]
        peak_mz, precursor, w = batch["peak_mz"], batch["spec_pmz"], batch["peak_w"]
        dom, mode = batch["domain_id"], batch["mode"]
        iv, ep, ei, dm, mz, info = _compact_op(
            mass, batch["row_h"], batch["row_o"], rs, charge, carrier, batch["spec_carrier_h"], precursor,
            sv, ps, peak_mz, edges, hits, None, None,
        )
        ll, z, _, rp, pp, ptr, *_ = _edge_op(
            logits, gate, iv, rs, ps, w, dom, mode, batch["log_range"], ep, ei, dm, mz,
            offset, lp, la, sv, None, per_peak, False, False,
        )
        values = _distribution(
            logits, gate, iv, ep, ei, dm, mz, info, ps, w, peak_mz, dom, mode, offset, sv,
            mass, charge, carrier, precursor, z, rp, pp, ptr,
        )
        overflow = (pp[1:] - pp[:-1] > MAX_PEAKS) & sv
        return ll[:, 0], ll[:, 1], info[0], info[1], info[2] + overflow.sum(), values
