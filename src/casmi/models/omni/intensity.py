from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from casmi.models.forward.data import ITEMS
from casmi.models.forward.kinetics import ISOTOPE_ORDERS
from casmi.models.kernels.gather import gather, segment_amax, segment_pool
from casmi.models.omni.contracts import EdgeTable

UNIFORM_MIX = 0.05
CONDITION_RANK = 4


class IntensityOut(NamedTuple):
    score: torch.Tensor
    nll: torch.Tensor
    log_probability: torch.Tensor
    reached: torch.Tensor


def relative_intensity(log_height: torch.Tensor, reached: torch.Tensor, peak_spec: torch.Tensor,
                       spec_valid: torch.Tensor, weight: torch.Tensor) -> IntensityOut:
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
    ratio = mass * (k / torch.where(k > 0, z, 1.0))[peak_spec]
    log_ratio = torch.log1p((1 - UNIFORM_MIX) * (ratio - 1))
    usable = (k >= 2) & (weight_sum > 0)
    log_ratio = torch.where(support & (k[peak_spec] >= 2), log_ratio, 0.0)
    uniform = n.clamp_min(1.0).log()
    log_p = torch.where(live, log_ratio - uniform[peak_spec], 0.0)
    total = segment_pool((obs * log_ratio)[:, None], peak_spec, scans, presorted=True)[:, 0]
    score = torch.where(usable, total / torch.where(usable, weight_sum, 1.0), 0.0)
    return IntensityOut(score, torch.where(usable, uniform - score, 0.0), log_p, k)


class IntensityHead(nn.Module):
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
        peak_spec = batch["peak_spec"].long()
        inst_spec = batch["inst_spec"].long()
        spec_valid = batch["spec_valid"]
        peak_count = peak_spec.numel()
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
        peak = torch.where(real, peak, peak_count)
        top = segment_amax(torch.where(real, height, -torch.inf), peak, peak_count + 1)
        delta = torch.where(real, height - top[peak], 0.0)
        mass, count = segment_pool(torch.stack([torch.where(real, delta.exp(), 0.0), real.float()], 1),
                                   peak, peak_count, presorted=True).unbind(1)
        reached = count > 0
        empty_safe_mass = torch.where(reached, mass, 1.0)
        log_height = top[:peak_count] + (empty_safe_mass / count.clamp_min(1.0)).log()
        return relative_intensity(log_height, reached, peak_spec, spec_valid, batch["peak_w"])
