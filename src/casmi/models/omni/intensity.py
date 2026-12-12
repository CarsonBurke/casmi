"""A conditional relative-intensity model on Omni's existing fragment matches.

The mark predictor reads structure states, adduct, collision energies and precursor m/z.
Measured intensities enter the compositional scoring rule only. Support and item assignment
come from the existing mass windows. Neither Q nor the kinetic emitter's heights enter it.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from casmi.forward.data import ITEMS
from casmi.forward.kinetics import ISOTOPE_ORDERS
from casmi.kernels.gather import gather, segment_amax, segment_pool
from casmi.omni.contracts import EdgeTable

# Fixed uniform contamination of the conditional mark distribution. It bounds the evidence against an
# otherwise well-supported candidate when an intensity is out of family for the physical condition.
UNIFORM_MIX = 0.05
CONDITION_RANK = 4


class IntensityOut(NamedTuple):
    score: torch.Tensor  # Candidate/acquisition, intensity log-score over the uniform predictor.
    nll: torch.Tensor  # Candidate/acquisition, true-label training uses live instances with >= 2 reached peaks.
    log_probability: torch.Tensor  # All observed instance peaks, including the uniform baseline at unreached peaks.
    reached: torch.Tensor  # Candidate/acquisition, number of reached observed peaks.


def relative_intensity(log_height: torch.Tensor, reached: torch.Tensor, peak_spec: torch.Tensor,
                       spec_valid: torch.Tensor, weight: torch.Tensor) -> IntensityOut:
    """Score predicted heights against observed intensities on the native instance-peak layout.

    With N observed peaks and k reached, allocate mass k/N to the reached set. Within it, spread 5% uniformly
    and 95% by the softmax of the log heights. Each unreached peak keeps the candidate-independent probability
    1/N. This is a distribution over all observed peaks. k < 2 predicts the uniform baseline exactly and
    supplies no training loss. Equal heights have score zero for any support pattern. Missing a peak cannot
    transfer probability to another peak outside this baseline allocation.

    Score is the gain in log score over uniform, averaged using the original relative ion intensity within
    each scan. In the native pack the weights are normalized sqrt(intensity), so squaring and renormalizing
    over all its peaks recovers the raw relative intensity. nll is the corresponding compositional cross
    entropy on the eligible scans. Both are static (S,) tensors. Point probabilities and gradient-bearing
    reductions accumulate in fp32. The native `peak_spec` is sorted and sends padding to the dummy instance.
    """
    peak_spec = peak_spec.long()
    scans = spec_valid.numel()
    live = spec_valid[peak_spec]
    support = reached & live
    obs = weight.detach().float()
    obs = torch.where(live & torch.isfinite(obs), obs, 0.0).square()
    counts = segment_pool(torch.stack([live.float(), support.float(), obs], 1), peak_spec, scans, presorted=True)
    n, k, weight_sum = counts.unbind(1)
    height = torch.where(support, log_height.float(), 0.0)
    top = segment_amax(torch.where(support, height, -torch.inf), peak_spec, scans)
    delta = torch.where(support, height - top[peak_spec], 0.0)
    mass = torch.where(support, delta.exp(), 0.0)
    z = segment_pool(mass[:, None], peak_spec, scans, presorted=True)[:, 0]
    # By construction z >= 1 when there is a reached peak (one mass is exp(0)). Empty rows use a safe denominator.
    ratio = mass * (k / torch.where(k > 0, z, 1.0))[peak_spec]
    log_ratio = torch.log1p((1 - UNIFORM_MIX) * (ratio - 1))
    usable = (k >= 2) & (weight_sum > 0)
    # Prediction remains independent of the weights even for a malformed all-zero observation.
    log_ratio = torch.where(support & (k[peak_spec] >= 2), log_ratio, 0.0)
    uniform = n.clamp_min(1.0).log()
    log_p = torch.where(live, log_ratio - uniform[peak_spec], 0.0)
    total = segment_pool((obs * log_ratio)[:, None], peak_spec, scans, presorted=True)[:, 0]
    score = torch.where(usable, total / torch.where(usable, weight_sum, 1.0), 0.0)
    return IntensityOut(score, torch.where(usable, uniform - score, 0.0), log_p, k)


class IntensityHead(nn.Module):
    """Predict one scalar mark per existing edge with a small row/acquisition factorization.

    A four-coefficient fragment projection interacts with the ion embedding and the scan's mean and span
    of finite collision energies, whether CE is known, and the precursor m/z. A separate log-height offset
    conditions the existing ion form (adduct, isotopic order, item column). The model ignores instrument
    library and domain. Structure states are detached. The learned quantities are predicted once per row
    and per distinct acquisition. Edges use a width-four inner product and a scalar lookup, with no edge
    network, expanded spectra, or rematching. Ambiguous alternative edges at one peak are pooled by log
    mean exp so multiplicity alone cannot raise a predicted mark.
    """

    def __init__(self, d_row: int, n_adducts: int, hidden: int = 32):
        super().__init__()
        self.row = nn.Sequential(nn.Linear(d_row, hidden), nn.GELU(), nn.Linear(hidden, CONDITION_RANK, bias=False))
        self.adduct = nn.Parameter(torch.zeros(n_adducts, CONDITION_RANK - 1))
        self.physical = nn.Linear(4, CONDITION_RANK - 1, bias=False)
        self.ion = nn.Parameter(torch.zeros(n_adducts * ISOTOPE_ORDERS * ITEMS, 1))
        self.output_layers = (self.row[-1],)

    def _acquisition(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        ce = batch["u_ce"].detach().float()
        known = torch.isfinite(ce)
        n = known.sum(1)
        mean = torch.where(known, ce, 0.0).sum(1) / n.clamp_min(1)
        top = torch.where(known, ce, -torch.inf).amax(1)
        bottom = torch.where(known, ce, torch.inf).amin(1)
        span = torch.where(n > 0, top - bottom, 0.0)
        pmz = batch["u_pmz"].detach().float()
        pmz = torch.where(torch.isfinite(pmz) & (pmz > 0), pmz, 500.0)
        inputs = torch.stack([mean / 50, span / 50, (n > 0).float(), (pmz / 500).log()], 1)
        physical = self.physical(inputs)
        factors = physical + gather(self.adduct, batch["u_adduct"].long()).to(physical.dtype)
        return torch.cat([torch.ones_like(factors[:, :1]), factors], 1)

    def forward(self, row_state: torch.Tensor, table: EdgeTable, batch: dict[str, torch.Tensor]) -> IntensityOut:
        """Run on native tensors from `expand` and its `EdgeTable`; gather losses with the caller's truth mask.

        The only readout of measured intensity happens in `relative_intensity`. All candidate/scan indices must
        follow the native dummy conventions. The live part of `table` has sorted `peak` and valid row and ion IDs.
        """
        peak_spec = batch["peak_spec"].long()
        inst_spec = batch["inst_spec"].long()
        spec_valid = batch["spec_valid"]
        peak_count = peak_spec.numel()
        # Unreferenced row padding can contain arbitrary bytes. Only valid structure rows influence edges.
        rows = self.row(row_state.detach().nan_to_num(0.0, posinf=0.0, neginf=0.0))
        acquisition = self._acquisition(batch)
        peak = table.peak.long()
        real = ((torch.arange(peak.numel(), device=peak.device) < table.n) & (peak < peak_count)
                & (table.table_row < rows.size(0)))
        lookup_peak = torch.where(real, peak, 0)
        physical_scan = inst_spec[peak_spec[lookup_peak]]
        real = real & spec_valid[peak_spec[lookup_peak]]
        row = torch.where(real, table.table_row, 0).long()
        adduct = batch["u_adduct"].long()[physical_scan]
        item = (adduct * ISOTOPE_ORDERS + torch.where(real, table.iso, 0).long()) * ITEMS
        item += torch.where(real, table.col, 0).long()
        height = (gather(rows, row).float() * gather(acquisition, physical_scan).float()).sum(1)
        height = height + gather(self.ion, item)[:, 0].float()
        height = torch.where(real, height, 0.0)
        # Finite dummy contributions are masked before reduction. Native padding edges already occur last.
        peak = torch.where(real, peak, peak_count)
        top = segment_amax(torch.where(real, height, -torch.inf), peak, peak_count + 1)
        delta = torch.where(real, height - top[peak], 0.0)
        mass, count = segment_pool(torch.stack([torch.where(real, delta.exp(), 0.0), real.float()], 1),
                                   peak, peak_count, presorted=True).unbind(1)
        reached = count > 0
        # Where supported, mass is at least one. An inequality clamp at one would erase gradients for
        # every single-edge peak. Replace the empty rows only.
        empty_safe_mass = torch.where(reached, mass, 1.0)
        log_height = top[:peak_count] + (empty_safe_mass / count.clamp_min(1.0)).log()
        return relative_intensity(log_height, reached, peak_spec, spec_valid, batch["peak_w"])
