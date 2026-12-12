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
    empty = s == 0
    return (torch.log(torch.where(empty, 1.0, s)) + m_safe).masked_fill(empty, -torch.inf)


def measurement_log_density(mz, dmz, domain, mode, offset_ppm, log_sigma_ppm, log_sigma_abs):
    error = dmz - offset_ppm[domain, mode] * mz * 1e-6
    sigma_abs = torch.exp(log_sigma_abs[domain] if log_sigma_abs.ndim else log_sigma_abs)
    variance = (torch.exp(log_sigma_ppm[domain]) * mz * 1e-6) ** 2 + sigma_abs ** 2
    return -0.5 * error * error / variance - 0.5 * torch.log(2 * math.pi * variance)


def mixture_likelihood(batch: dict[str, torch.Tensor], row_logits: torch.Tensor, t: torch.Tensor,
                       offset_ppm: torch.Tensor, log_sigma_ppm: torch.Tensor, log_sigma_abs: torch.Tensor,
                       *, per_peak: bool = False, log_extra: torch.Tensor | None = None,
                       residual: tuple[torch.Tensor, torch.Tensor] | None = None, peak_signal: bool = False) -> dict:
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
    n_items = row_logits.shape[1]
    item_valid = ((batch["item_valid"][:, None] >> torch.arange(n_items, device=row_logits.device)) & 1) == 1
    row_logits = row_logits.masked_fill(~item_valid, -torch.inf)
    row_spec = batch["row_spec"]
    S = batch["spec_valid"].shape[0] if per_peak else t.shape[0]
    spec_lse = scatter_lse(torch.logsumexp(row_logits, -1), row_spec, S)
    if log_extra is not None:
        dummy = torch.arange(S, device=spec_lse.device) == S - 1
        has = torch.isfinite(log_extra) & ~dummy  # logaddexp(-inf, -inf)'s gradient is NaN: only where it adds mass
        spec_lse = torch.where(has, torch.logaddexp(spec_lse, torch.where(has, log_extra, 0.0)), spec_lse)
    cut_valid = torch.isfinite(spec_lse)
    spec_lse = torch.where(cut_valid, spec_lse, torch.zeros_like(spec_lse))  # spectra without items
    log_item = row_logits - spec_lse[row_spec, None]
    if residual is not None:
        from casmi.forward.rearrangement import mix

        log_item, residual_item = mix(log_item, row_spec, residual[0], batch["res_valid"], residual[1], cut_valid)
    if per_peak:
        log_noise = F.logsigmoid(t)  # (Q,)
    else:
        log_cut_gate = F.logsigmoid(-t)
        log_item = log_item + log_cut_gate[row_spec, None]
        if residual is not None:
            residual_item = residual_item + log_cut_gate[:, None]
        log_noise = F.logsigmoid(t)  # (S,)

    # Peak likelihoods under the measurement model.
    peak_spec = batch["peak_spec"]
    Q = peak_spec.shape[0]
    e_peak = batch["e_peak"]
    e_spec = peak_spec[e_peak]
    log_gauss = measurement_log_density(batch["e_mz"], batch["e_dmz"], batch["domain_id"][e_spec],
                                        batch["mode"][e_spec], offset_ppm, log_sigma_ppm, log_sigma_abs)
    e_lp = log_item.view(-1)[batch["e_item"]] + log_gauss
    peak_items = scatter_lse(e_lp, e_peak, Q)
    if residual is not None:
        r_peak = batch["res_peak"].long()
        r_spec = peak_spec[r_peak]
        r_gauss = measurement_log_density(batch["res_mz"], batch["res_dmz"], batch["domain_id"][r_spec],
                                          batch["mode"][r_spec], offset_ppm, log_sigma_ppm, log_sigma_abs)
        r_lp = residual_item.reshape(-1)[batch["res_item"].long()] + r_gauss
        r_density = scatter_lse(r_lp.masked_fill(~batch["res_edge"], -torch.inf), r_peak, Q)
        has_residual_density = torch.isfinite(r_density)
        peak_items = torch.where(has_residual_density, torch.logaddexp(peak_items, torch.where(
            has_residual_density, r_density, 0.0)), peak_items)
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
    result = {"spec_ll": spec_ll, "explained": explained, noise: log_noise, "log_item": log_item, "noise_gate": t.detach()}
    if peak_signal:
        log_gate = F.logsigmoid(-t)
        result["peak_signal"] = peak_items - (log_gate if per_peak else log_gate[peak_spec])
    return result if residual is None else result | {"residual_log_item": residual_item}
