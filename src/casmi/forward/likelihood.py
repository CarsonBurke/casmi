"""The forward models' likelihood under the item / noise mixture and the measurement model (the reference the fused
`casmi.kernels.match_lik` computes), and its grouped log-sum-exp. Apart from the models, so that the kernels and the
emission (`casmi.forward.kinetics`) read it without the trunks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from casmi.forward.data import ITEMS


def scatter_lse(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """log-sum-exp of `src` rows grouped by `index` (dim 0); empty groups give -inf."""
    shape = (size, *src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    m = torch.full(shape, -torch.inf, device=src.device, dtype=src.dtype)
    m = m.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    s = torch.zeros(shape, device=src.device, dtype=src.dtype).index_add_(0, index, torch.exp(src - m_safe[index]))
    return torch.log(s) + m_safe


def mixture_likelihood(batch: dict[str, torch.Tensor], row_logits: torch.Tensor, t: torch.Tensor,
                       offset_ppm: torch.Tensor, log_sigma_ppm: torch.Tensor, log_sigma_abs: torch.Tensor,
                       *, per_peak: bool = False, log_extra: torch.Tensor | None = None) -> dict:
    """Per-spectrum weighted peak log-likelihood under the item/noise mixture and the measurement model.

    `row_logits` (rows, ITEMS) are each (spectrum, fragment formula) row's item logits; `t` the bounded
    noise-gate logit: per spectrum (spectra,), or with `per_peak` per observed peak (peaks,). Two-component
    mixture: a noise share sigmoid(t) and the item distribution (a softmax over the spectrum's valid items).
    The gate logit is bounded, so neither component's share can underflow and starve the other of gradient,
    and item logits are shift-invariant.

    Per spectrum, `log_item` carries the item share log sigmoid(-t) and `log_noise` (spectra,) is the noise
    share. Per peak, `log_item` is the gate-free item distribution and `peak_log_noise` (peaks,) each peak's
    noise share: peak p's density is sigmoid(t_p) / range + sigmoid(-t_p) * item density at p.

    `log_extra` (spectra,): per spectrum the log of an item mass no row carries (-inf none), in the item normaliser
    alone (it matches no peak); the last spectrum, the dummy, ignores it.
    """
    item_valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS, device=row_logits.device)) & 1) == 1
    row_logits = row_logits.masked_fill(~item_valid, -torch.inf)
    row_spec = batch["row_spec"]
    S = batch["spec_valid"].shape[0] if per_peak else t.shape[0]
    spec_lse = scatter_lse(torch.logsumexp(row_logits, -1), row_spec, S)
    if log_extra is not None:
        dummy = torch.arange(S, device=spec_lse.device) == S - 1
        has = torch.isfinite(log_extra) & ~dummy  # logaddexp(-inf, -inf)'s gradient is NaN: only where it adds mass
        spec_lse = torch.where(has, torch.logaddexp(spec_lse, torch.where(has, log_extra, 0.0)), spec_lse)
    spec_lse = torch.where(torch.isfinite(spec_lse), spec_lse, torch.zeros_like(spec_lse))  # spectra without items
    if per_peak:
        log_item = row_logits - spec_lse[row_spec, None]  # (R, ITEMS), gate-free
        log_noise = F.logsigmoid(t)  # (Q,)
    else:
        log_item = row_logits - spec_lse[row_spec, None] + F.logsigmoid(-t)[row_spec, None]  # (R, ITEMS)
        log_noise = F.logsigmoid(t)  # (S,)

    # Peak likelihoods under the measurement model.
    peak_spec = batch["peak_spec"]
    Q = peak_spec.shape[0]
    e_peak = batch["e_peak"]
    e_spec = peak_spec[e_peak]
    dom = batch["domain_id"][e_spec]
    mode = batch["mode"][e_spec]
    mz = batch["e_mz"]
    d = batch["e_dmz"] - offset_ppm[dom, mode] * mz * 1e-6
    sigma_abs = torch.exp(log_sigma_abs[dom] if log_sigma_abs.ndim else log_sigma_abs)  # one, or one per domain
    var = (torch.exp(log_sigma_ppm[dom]) * mz * 1e-6) ** 2 + sigma_abs ** 2
    log_gauss = -0.5 * d * d / var - 0.5 * torch.log(2 * math.pi * var)
    e_lp = log_item.view(-1)[batch["e_item"]] + log_gauss
    peak_items = scatter_lse(e_lp, e_peak, Q)
    if per_peak:
        peak_items = peak_items + F.logsigmoid(-t)
        peak_noise = log_noise - batch["log_range"][peak_spec]
    else:
        peak_noise = log_noise[peak_spec] - batch["log_range"][peak_spec]
    peak_ll = torch.logaddexp(peak_items, peak_noise)
    w = batch["peak_w"]
    spec_ll = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * peak_ll)
    explained = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * torch.sigmoid(peak_items - peak_noise))
    noise = "peak_log_noise" if per_peak else "log_noise"
    return {"spec_ll": spec_ll, "explained": explained, noise: log_noise, "log_item": log_item, "noise_gate": t.detach()}
