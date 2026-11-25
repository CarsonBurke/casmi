"""Project native fragment-to-atom marginals onto guarded donor site masks."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from casmi.chem import ELEMENT_MASSES
from casmi.isoformer.library import LibraryEvidence
from casmi.isoformer.library_peaks import TOL_DA


class SiteFractions(NamedTuple):
    core: torch.Tensor
    modified: torch.Tensor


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


class LibraryTopologyReadout(nn.Module):
    """Score guarded ion/site agreement and the independent exact-scan comparator."""

    def __init__(self):
        super().__init__()
        self.sites = nn.Linear(4, 1, bias=False)
        self.exact = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.sites.weight)
        nn.init.zeros_(self.exact.weight)
        self.register_buffer("element_mass", torch.tensor(ELEMENT_MASSES, dtype=torch.float32), persistent=False)

    def forward(
        self, membership: torch.Tensor, evidence: LibraryEvidence,
        peak_valid: torch.Tensor, candidate_valid: torch.Tensor,
    ) -> torch.Tensor:
        core, modified, pairs = evidence.mcs_core, evidence.mcs_modified, evidence.mcs_valid
        exact, exact_valid = evidence.exact_scan_score, evidence.exact_scan_valid
        flash, metric = evidence.flash_entropy, evidence.same_metric_key
        loss_shift, observed_delta = evidence.loss_is_neutral_shift, evidence.neutral_delta
        if any(x is None for x in (core, modified, pairs, exact, exact_valid, flash, metric, loss_shift, observed_delta)):
            raise ValueError("native library topology requires a complete Flash and topology evidence bundle")
        width = evidence.peak.shape[2]
        pairs = pairs & candidate_valid[..., None] & ~metric[..., :width]
        if evidence.donor_valid is not None:
            pairs = pairs & evidence.donor_valid[:, None, :width]
        sites = marginal_site_fractions(membership, core, modified, pairs)
        measured = peak_valid[..., None] & evidence.peak_valid
        q, direct, neutral, loss = (evidence.peak[..., i].float() for i in (0, 1, 3, 5))
        shifted = torch.where(loss_shift, loss, neutral)
        # Direct and displacement matches at the same query ion are ambiguous.
        q = torch.where(measured, q, 0.0)
        direct_only = measured & evidence.direct & (direct > 0) & (shifted == 0)
        shift_only = measured & (direct == 0) & (shifted > 0)
        direct = q * torch.where(direct_only, direct, 0.0)
        shifted = q * torch.where(shift_only, shifted, 0.0)

        confidence = torch.where(pairs, flash[:, None, :width].float().pow(4), 0.0)
        norm = confidence.sum(-1, keepdim=True)
        confidence = confidence / torch.where(norm > 0, norm, 1.0)
        invariant = direct[:, None] * confidence[:, :, None, :]
        delta = evidence.pair[:, :, :width, 1:].float() @ self.element_mass
        mass_compatible = ((observed_delta[:, None] - delta[:, :, None]).abs() <= 2 * TOL_DA)
        mass_compatible = mass_compatible & (observed_delta[:, None].abs() > 2 * TOL_DA)
        displaced = shifted[:, None] * confidence[:, :, None, :] * mass_compatible
        features = torch.stack((
            (invariant * sites.core).sum((-1, -2)),
            (invariant * sites.modified).sum((-1, -2)),
            (displaced * sites.modified).sum((-1, -2)),
            (displaced * sites.core).sum((-1, -2)),
        ), dim=-1)
        exact = torch.where(exact_valid & candidate_valid, exact.float(), 0.0)
        return self.sites(features).squeeze(-1) + self.exact(exact[..., None]).squeeze(-1)
