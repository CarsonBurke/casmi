"""Conserved projection of detected kinetic ion mass onto retained observed peaks."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from casmi.kernels.gather import gather, segment_pool
from casmi.kernels.item_presence import item_presence


class PeakMass(NamedTuple):
    observed: torch.Tensor  # Per retained bin, raw relative observed intensity, duplicate slots zeroed.
    predicted: torch.Tensor  # Per retained bin, predicted mass from eligible ions, duplicate slots zeroed.
    missing: torch.Tensor  # Per instance, detected model mass outside the retained matching support.
    divergence: torch.Tensor  # Per instance, JSD against linear intensity, including the missing-mass bin.


def allocation(item: torch.Tensor, dmz: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Split each native ion's mass over its window edges; each active ion has total allocation one."""
    if item.numel() == 0:
        return dmz
    with torch.no_grad():
        # Native item IDs distinguish isotope, column, formula row and acquisition. Padded item IDs can alias
        # real IDs. Sort them last so every real group receives only its own geometry.
        ids, order = torch.where(live, item.long(), torch.iinfo(torch.int64).max).sort(stable=True)
        is_first = (ids != ids.roll(1)) | (torch.arange(len(ids), device=ids.device) == 0)
        group = is_first.cumsum(0) - 1
        weight = torch.where(live, (-.5 * dmz.detach().float().clamp(-10, 10).square()).exp(), 0.0)[order]
        z = segment_pool(weight[:, None], group, len(ids), presorted=True)[:, 0]
        split = weight / z[group].clamp_min(torch.finfo(torch.float32).tiny)
        return torch.empty_like(split).scatter(0, order, split)


def retained_peak_mass(item: torch.Tensor, peak: torch.Tensor, log_share: torch.Tensor, dmz: torch.Tensor,
                       n: torch.Tensor, peak_mz: torch.Tensor, peak_spec: torch.Tensor, spec_valid: torch.Tensor,
                       peak_w: torch.Tensor) -> PeakMass:
    """Project each detected ion probability once without renormalizing on matched observations.

    Matching is a fixed, finite mass window. Prediction distributes each matched ion across eligible peaks
    by calibrated Gaussian weights. Isobaric distinct ions contribute their separate probability masses. The
    unmatched mass includes every detected model component outside the retained windows. It is conditional on
    native chemical support and acquisition censoring. The observation's packed sqrt-intensity is squared and
    normalized. Exact same-mass observed peaks in the same acquisition are coalesced into their first slot.
    """
    peak = peak.long()
    peak_spec = peak_spec.long()
    peaks, scans = peak_spec.numel(), spec_valid.numel()
    present = spec_valid[peak_spec]
    live = (torch.arange(peak.numel(), device=peak.device) < n) & (peak < peaks)
    safe_peak = torch.where(live, peak, 0)
    live &= present[safe_peak]
    split = allocation(item, dmz, live)
    mass = torch.where(live, log_share.float(), 0.0).exp() * split
    # Presorted by observed peak on the native tape. Original padding entries already occur last.
    by_peak = segment_pool(mass[:, None], peak, peaks, presorted=True)[:, 0]
    weights = torch.where(present, peak_w.detach().float(), 0.0).square()
    ids = torch.arange(peaks, device=peak.device)
    new_bin = (ids == 0) | (peak_spec != peak_spec.roll(1)) | (peak_mz != peak_mz.roll(1))
    bin_id = torch.where(new_bin, ids, 0).cummax(0).values
    by_peak, weights = segment_pool(torch.stack((by_peak, weights), 1), bin_id, peaks, presorted=True).unbind(1)
    observed_total = segment_pool(weights[:, None], peak_spec, scans, presorted=True)[:, 0]
    observed = weights / gather(observed_total[:, None], peak_spec, presorted=True)[:, 0].clamp_min(1e-30)
    log_mid = ((by_peak + observed) * .5).clamp_min(1e-30).log()
    js = .5 * (by_peak * (by_peak.clamp_min(1e-30).log() - log_mid)
               + observed * (observed.clamp_min(1e-30).log() - log_mid))
    totals = segment_pool(torch.stack((by_peak, js), 1), peak_spec, scans, presorted=True)
    missing = (1 - totals[:, 0]).clamp(0.0, 1.0)
    divergence = (totals[:, 1] + .5 * math.log(2) * missing).clamp(0.0, math.log(2))
    valid = spec_valid & (observed_total > 0)
    return PeakMass(observed, by_peak, torch.where(spec_valid, missing, 0.0), torch.where(valid, divergence, 0.0))


def bright_absence(logits: torch.Tensor, valid: torch.Tensor, row_spec: torch.Tensor, log_z: torch.Tensor,
                   edge_item: torch.Tensor, n: torch.Tensor, peaks: PeakMass, peak_spec: torch.Tensor,
                   spec_valid: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """Penalty for the strongest detected ion lacking a retained mass-window match.

    The soft threshold is a fixed fraction of the observed retained base peak in the same normalized intensity
    units, raised to the faintest retained peak if a raw spectrum was truncated. The brightest unmatched ion
    is a lower bound on the concentration of missing mass: separate ions below the threshold
    may form one unresolved peak. No ion predicted solely by the conditioned noise peak can trigger the veto.
    """
    rows, items = logits.shape
    present = item_presence(edge_item, n, rows, items)
    unseen = (valid & ~present)[:, None].bitwise_and(
        1 << torch.arange(items, device=logits.device)[None, :]).ne(0)
    row_max = logits.masked_fill(~unseen, -torch.inf).amax(1)
    highest = torch.full_like(log_z, -torch.inf).scatter_reduce(0, row_spec, row_max, "amax")
    peak_spec = peak_spec.long()
    observed = torch.zeros_like(log_z).scatter_reduce(0, peak_spec, peaks.observed, "amax")
    positive = torch.where(peaks.observed > 0, peaks.observed, torch.inf)
    faintest = torch.full_like(log_z, torch.inf).scatter_reduce(0, peak_spec, positive, "amin")
    threshold = torch.maximum(.12 * observed, torch.where(cut, faintest, 0.))
    excess = ((highest - log_z).exp() - threshold).clamp(0., 1. - 1e-6)
    return torch.where(spec_valid & (observed > 0), -torch.log1p(-excess), 0.)


def truth_peak_mass_loss(spec_ll: torch.Tensor, divergence: torch.Tensor, bright_veto: torch.Tensor,
                         truth_inst_mask: torch.Tensor, *, linear_weight: float = .5,
                         veto_weight: float = .5) -> torch.Tensor:
    """Average dual-scale spectral loss over valid truth acquisitions.

    All tensors share the same candidate–scan instance layout. The truth mask marks only live truth
    instances. The likelihood uses native square-root intensities, divergence uses conserved linear
    intensities in nats, and the veto penalizes a strong absent ion above the censoring threshold.
    The original likelihood remains available to the ranking head. Absent truths and padding add
    zero, including batches with no valid truth acquisition. The reduction stays on device.
    """
    per_inst = -spec_ll.float() + linear_weight * divergence.float() + veto_weight * bright_veto.float()
    return torch.where(truth_inst_mask, per_inst, 0.0).sum() / truth_inst_mask.sum().clamp_min(1)
