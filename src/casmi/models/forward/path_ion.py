from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.forward.likelihood import scatter_lse


class PathIonEvidence(NamedTuple):
    ion_log_mass: torch.Tensor
    noise_log_mass: torch.Tensor

    def peak_log_signal(self, ion, peak, mass_kernel, n_peaks):
        return scatter_lse(self.ion_log_mass[ion] + mass_kernel.float(), peak, n_peaks)

    def peak_log_density(self, ion, peak, mass_kernel, scan, log_range):
        signal = self.peak_log_signal(ion, peak, mass_kernel, len(scan))
        noise = self.noise_log_mass[scan] - log_range[scan].float()
        return torch.logaddexp(signal, noise)


def slate_peak_context(log_signal, slate_peak, n_slate_peaks):
    best = log_signal.new_full((n_slate_peaks,), -torch.inf)
    best.scatter_reduce_(0, slate_peak, log_signal, reduce="amax")
    occupied = log_signal.new_zeros(n_slate_peaks)
    occupied.index_add_(0, slate_peak, log_signal.isfinite().to(log_signal.dtype))
    count = log_signal.new_zeros(n_slate_peaks)
    count.index_add_(0, slate_peak, torch.ones_like(log_signal))
    return best[slate_peak], (occupied / count.clamp_min(1))[slate_peak]


def pool_packed_rates(logits, pair_row, n_rows):
    rate = torch.exp(12 * torch.tanh(logits.float() / 12))
    tail = torch.arange(len(pair_row), device=pair_row.device) % 256 + n_rows
    group = torch.where(pair_row < n_rows - 1, pair_row, tail)
    pooled = rate.new_zeros((n_rows + 256, logits.shape[1])).index_add(0, group, rate)[:n_rows]
    dummy = (torch.arange(n_rows, device=pair_row.device) == n_rows - 1)[:, None]
    physical = pooled.clamp_min(1e-30).log().masked_fill(pooled == 0, -torch.inf)
    return torch.where(dummy, 0., physical)


class PathIonEmission(nn.Module):
    def __init__(self, path_dim: int, condition_dim: int, link_dim: int, hidden: int):
        super().__init__()
        self.path = nn.Linear(path_dim, hidden, bias=False)
        self.condition = nn.Linear(condition_dim, hidden, bias=False)
        self.transition = nn.Linear(link_dim, hidden)
        self.release = nn.Linear(hidden, 1)
        self.noise = nn.Linear(condition_dim, 1)

    def packed_rates(self, path, condition, transition, pair_frag, pair_row, row_scan):
        fragment = self.path(path)
        acq = self.condition(condition)
        hidden = F.silu(fragment[pair_frag] + acq[row_scan[pair_row]])
        basis = 1 + F.silu(self.transition(transition))
        rate_logits = F.linear(hidden, basis * self.release.weight, self.release.bias.expand(len(basis))).float()
        return pool_packed_rates(rate_logits, pair_row, len(row_scan))

    def forward(
        self, path, condition, transition, link_path, link_ion, ion_scan, valid,
    ) -> PathIonEvidence:
        scan = ion_scan[link_ion]
        h = self.path(path)[link_path] + self.condition(condition)[scan] + self.transition(transition)
        log_rate = self.release(F.silu(h)).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        ion_rate = scatter_lse(log_rate, link_ion, len(ion_scan))
        scan_norm = scatter_lse(ion_rate, ion_scan, len(condition))
        occupied = torch.isfinite(scan_norm)
        partition = torch.where(occupied, scan_norm, 0.)
        gate = self.noise(condition).squeeze(-1).float()
        log_mass = ion_rate - partition[ion_scan] + F.logsigmoid(-gate[ion_scan])
        noise = torch.where(occupied, F.logsigmoid(gate), 0.)
        return PathIonEvidence(log_mass, noise)
