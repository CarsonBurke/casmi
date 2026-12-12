"""Training observations with missing/stepped energies and detector censoring."""

from __future__ import annotations

import torch


def _uniform(specs: torch.Tensor, step: torch.Tensor, stream: int) -> torch.Tensor:
    """One counter-based draw per acquisition, independent of graph capture or resumption."""
    mask = (1 << 32) - 1
    x = (specs + step * 0x9E3779B9 + stream * 0x85EBCA6B) & mask
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & mask
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & mask
    return ((x ^ (x >> 16)) >> 9).to(torch.float32) * (2 ** -23)


def augment(batch: dict[str, torch.Tensor], step: torch.Tensor) -> dict[str, torch.Tensor]:
    """Censor weak peaks in a quarter of scans and train both missing and single-CE conditions.

    Thresholds are in fraction of raw base-peak intensity, mapped onto sqrt-intensity
    weights. Censoring preserves the strongest peak and renormalises each scan's target.
    """
    ce, w = batch["ce"], batch["peak_w"]
    specs = torch.arange(len(ce), device=ce.device, dtype=torch.long)
    peak_spec = batch["peak_spec"].long()
    maximum = torch.zeros_like(ce[:, 0]).scatter_reduce(0, peak_spec, w, "amax")
    # A log-uniform base-peak fraction of .005–.10, taking the square root for w.
    floor = (0.005 * torch.exp(_uniform(specs, step, 1) * 2.995732274)).sqrt()
    use = _uniform(specs, step, 2) < .25
    kept = torch.where(use[peak_spec] & (w < maximum[peak_spec] * floor[peak_spec]), 0.0, w)
    total = torch.zeros_like(maximum).index_add(0, peak_spec, kept)
    weights = torch.where(use[peak_spec], kept / total[peak_spec].clamp_min(1e-12), w)

    known = torch.isfinite(ce)
    count = known.sum(-1)
    chosen = (_uniform(specs, step, 3) * count).long()
    draw = _uniform(specs, step, 4)
    stepped = (draw >= .15) & (draw < .40) & (count > 1)
    keep_ce = known & (draw[:, None] >= .15) & (~stepped[:, None] | (known.cumsum(dim=-1) - 1 == chosen[:, None]))
    return batch | {"peak_w": weights, "ce": ce.masked_fill(~keep_ce, torch.nan)}
