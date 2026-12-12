"""Project native fragment-to-atom marginals onto guarded donor site masks."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from casmi.chem import ELEMENT_MASSES
from casmi.isoformer.library import LibraryEvidence
from casmi.isoformer.library_peaks import TOL_DA
from casmi.isoformer.library_routes import NativeRouteIndex, joint_fragment_events
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import Responsibilities


class SiteFractions(NamedTuple):
    core: torch.Tensor
    modified: torch.Tensor


class JointSiteContext(NamedTuple):
    index: NativeRouteIndex
    frag_lo: torch.Tensor
    frag_hi: torch.Tensor
    peak_spec: torch.Tensor
    edges: EdgeTable
    responsibilities: Responsibilities
    inst_peak: torch.Tensor
    peak_ok: torch.Tensor
    formula_stride: int


class AlignedSiteWeights(NamedTuple):
    core: torch.Tensor
    modified: torch.Tensor
    pair_valid: torch.Tensor
    invariant: torch.Tensor
    displaced: torch.Tensor


def marginal_site_fractions(
    membership: torch.Tensor, core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor
) -> SiteFractions:
    """Expected core and modified atom counts divided by expected fragment size.

    `membership` has axes [bag, candidate, peak, token], with token zero reserved
    for the global node. The two int64 words per [bag, candidate, donor] contain
    native heavy atom bits. The result has axes [bag, candidate, peak, donor].
    A null peak or an inadmissible pair contributes zero.

    These ratios use atom marginals. The probability of an entire fragment
    staying inside the core or touching any modification requires joint masks.
    """
    if (membership.ndim != 4 or not membership.is_floating_point() or not membership.shape[-1]
            or core.shape != modified.shape or core.shape != (*pair_valid.shape, 2)
            or pair_valid.ndim != 3 or pair_valid.shape[:2] != membership.shape[:2]
            or core.dtype != torch.int64 or modified.dtype != torch.int64 or pair_valid.dtype != torch.bool):
        raise ValueError("fragment marginals, signed site words and validity must share their native batch axes")

    p = membership[..., 1:129]
    p = torch.where(torch.isfinite(p), p, 0.0)
    atom = torch.arange(p.shape[-1], device=p.device, dtype=torch.int64)
    word, bit = atom // 64, atom % 64
    core_mask = ((core[..., word] >> bit) & 1).bool() & pair_valid[..., None]
    modified_mask = ((modified[..., word] >> bit) & 1).bool() & pair_valid[..., None]
    channels = torch.cat((core_mask, modified_mask), dim=-2).to(p.dtype)
    # One contraction over atoms, without a [bag, candidate, peak, donor, atom] allocation.
    counts = (p @ channels.transpose(-2, -1)).float()
    expected_size = p.sum(dim=-1, keepdim=True, dtype=torch.float32)
    fractions = counts / torch.where(expected_size > 0, expected_size, 1.0)
    width = pair_valid.shape[-1]
    return SiteFractions(fractions[..., :width], fractions[..., width:])


def _prefix_ions(evidence: LibraryEvidence, peak_valid: torch.Tensor) -> tuple[torch.Tensor, ...]:
    loss_shift, observed_delta = evidence.loss_is_neutral_shift, evidence.neutral_delta
    if loss_shift is None or observed_delta is None:
        raise ValueError("native library topology requires a complete Flash and topology evidence bundle")
    measured = peak_valid[..., None] & evidence.peak_valid
    q, direct, neutral, loss = (evidence.peak[..., i].float() for i in (0, 1, 3, 5))
    shifted = torch.where(loss_shift, loss, neutral)
    q = torch.where(measured, q, 0.0)
    # Direct and displacement matches at the same query ion are ambiguous.
    direct_only = measured & evidence.direct & (direct > 0) & (shifted == 0)
    shift_only = measured & (direct == 0) & (shifted > 0)
    return (
        (q * torch.where(direct_only, direct, 0.0))[:, None],
        (q * torch.where(shift_only, shifted, 0.0))[:, None],
        observed_delta[:, None],
    )

def aligned_site_weights(
    evidence: LibraryEvidence, peak_valid: torch.Tensor, candidate_valid: torch.Tensor, element_mass: torch.Tensor,
) -> AlignedSiteWeights:
    """Apply the signed donor, literal identity, Flash and formula mass guards."""
    core, modified, pairs = evidence.mcs_core, evidence.mcs_modified, evidence.mcs_valid
    flash, metric = evidence.flash_entropy, evidence.same_metric_key
    if any(x is None for x in (core, modified, pairs, flash, metric)):
        raise ValueError("native library topology requires a complete Flash and topology evidence bundle")
    slot, ion = evidence.mcs_slot, evidence.topology_ion
    if (slot is None) != (ion is None):
        raise ValueError("sparse library topology requires both native donor slots and measured ions")
    if slot is None:
        width = evidence.peak.shape[2]
        pairs = pairs & ~metric[..., :width]
        confidence = flash[:, None, :width]
        pair_elements = evidence.pair[..., :width, 1:]
        if evidence.donor_valid is not None:
            pairs = pairs & evidence.donor_valid[:, None, :width]
        direct, shifted, observed_delta = _prefix_ions(evidence, peak_valid)
    else:
        width = evidence.pair.shape[2]
        indices = slot.clamp(0, width - 1)
        pairs = pairs & (slot >= 0) & (slot < width) & ~metric.gather(-1, indices)
        confidence = flash[:, None].expand_as(metric).gather(-1, indices)
        if evidence.donor_valid is not None:
            pairs = pairs & evidence.donor_valid[:, None].expand_as(metric).gather(-1, indices)
        batch = torch.arange(ion.shape[0], device=ion.device)
        peak = torch.arange(ion.shape[1], device=ion.device)
        candidate = torch.arange(slot.shape[1], device=ion.device)
        pair_elements = evidence.pair[batch[:, None, None], candidate[None, :, None], indices, 1:]
        # Gather only L certified slots into each candidate's peak slab.
        measured = ion[batch[:, None, None, None], peak[None, None, :, None], indices[:, :, None, :]]
        measured = torch.where(peak_valid[:, None, :, None, None], measured, 0.0)
        direct, shifted, observed_delta = measured.unbind(-1)

    pairs = pairs & candidate_valid[..., None]
    confidence = torch.where(pairs, confidence.float().pow(4), 0.0)
    norm = confidence.sum(-1, keepdim=True)
    confidence = confidence / torch.where(norm > 0, norm, 1.0)
    mass = pair_elements.float() @ element_mass
    mass_compatible = ((observed_delta - mass[:, :, None]).abs() <= 2 * TOL_DA)
    mass_compatible = mass_compatible & (observed_delta.abs() > 2 * TOL_DA)
    invariant = direct * confidence[:, :, None, :]
    displaced = shifted * confidence[:, :, None, :] * mass_compatible
    return AlignedSiteWeights(core, modified, pairs, invariant, displaced)

class LibraryTopologyReadout(nn.Module):
    """Score guarded ion/site agreement and the independent exact-scan comparator."""

    def __init__(self):
        super().__init__()
        self.sites = nn.Linear(4, 1, bias=False)
        self.exact = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.sites.weight)
        nn.init.zeros_(self.exact.weight)
        self.sites.weight.scalar = True
        self.exact.weight.scalar = True
        self.register_buffer("element_mass", torch.tensor(ELEMENT_MASSES, dtype=torch.float32), persistent=False)

    def aligned_site_weights(
        self, evidence: LibraryEvidence, peak_valid: torch.Tensor, candidate_valid: torch.Tensor,
    ) -> AlignedSiteWeights:
        return aligned_site_weights(evidence, peak_valid, candidate_valid, self.element_mass)

    def forward(
        self, membership: torch.Tensor | None, evidence: LibraryEvidence,
        peak_valid: torch.Tensor, candidate_valid: torch.Tensor, *,
        routes: JointSiteContext | None = None, live_pi: bool = False,
        staged_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        exact, exact_valid = evidence.exact_scan_score, evidence.exact_scan_valid
        if exact is None or exact_valid is None:
            raise ValueError("native library topology requires a complete Flash and topology evidence bundle")
        features = staged_features
        if features is None:
            core, modified, pairs, invariant, displaced = self.aligned_site_weights(evidence, peak_valid, candidate_valid)
            if routes is not None:
                measured = routes.peak_ok & ((invariant > 0) | (displaced > 0)).any(-1)
                sites = SiteFractions(*joint_fragment_events(
                    routes.index, routes.frag_lo, routes.frag_hi, routes.peak_spec, routes.edges,
                    routes.responsibilities, routes.inst_peak, measured, core, modified, pairs,
                    formula_stride=routes.formula_stride, live_pi=live_pi,
                ))
            else:
                if membership is None:
                    raise ValueError("marginal library topology requires native atom membership")
                sites = marginal_site_fractions(membership, core, modified, pairs)
            features = torch.stack((
                (invariant * sites.core).sum((-1, -2)),
                (invariant * sites.modified).sum((-1, -2)),
                (displaced * sites.modified).sum((-1, -2)),
                (displaced * sites.core).sum((-1, -2)),
            ), dim=-1)
        exact = torch.where(exact_valid & candidate_valid, exact.float(), 0.0)
        return self.sites(features).squeeze(-1) + self.exact(exact[..., None]).squeeze(-1)
