"""Test-Time Adaptation (TTA) for frozen ForwardModel checkpoints.

Reuses the condition-independent molecule encoder, fragment pooling, fragment cascade
blocks, and exact FP64 peak-to-ion matching ONCE per batch/tile, then evaluates a
compact physics grid of (cond_domain, CE_eff, delta_ppm) conditions through the
lightweight FiLM + item head + edge likelihood.

Three zero-retraining physics mechanisms:
1. Exact stepped-CE peak-level superposition: log sum_j w_j * P(mz_p | M, E_j) over
   individual stepped collision energies [E_1, ..., E_m] (uniform or query-shared EM
   weights; reduces identically to single-CE when m = 1).
2. Query-shared latent nuisance marginalization / empirical-Bayes EM over:
   - fragmentation domain d in {timstof, qtof, orbitrap} (decoupled from the true
     instrument's mass-accuracy sigma_ppm and optionally PeakNoise),
   - per-scan effective collision energy CE_eff(s),
   - per-query mass calibration shift delta_ppm.
   All posteriors are strictly invariant to candidate permutation and applied
   identically across all K candidates of a query (preserving SwapGuard by construction).
3. Candidate-blind grass-safe peak reweighting (clipping/downweighting low-intensity
   noise grass on high-peak-count timsTOF spectra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.gpumatch import match as cpu_match
from casmi.forward.likelihood import mixture_likelihood
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, NOISE_GATE_BOUND, ForwardModel, scatter_lse
from casmi.forward.reductions import dense_segment_lse
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.spectra import MAX_CE_VALUES

TTA_DOMAINS: tuple[str, ...] = ("timstof", "qtof", "orbitrap")
TTA_DOMAIN_IDS: tuple[int, ...] = tuple(DOMAIN_INDEX[d] for d in TTA_DOMAINS)
NAN_CE_GRID: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0, 65.0)
SINGLE_CE_SHIFTS: tuple[float, ...] = (-15.0, -7.5, 7.5, 15.0)
DELTA_PPM_GRID: tuple[float, ...] = (-6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0)


@dataclass
class EdgeCache:
    """Condition-independent exact FP64 peak-to-ion matching results."""

    item_valid: torch.Tensor
    e_peak: torch.Tensor
    e_item: torch.Tensor
    e_dmz: torch.Tensor
    e_mz: torch.Tensor
    edges: torch.Tensor
    edge_overflow: torch.Tensor
    hit_overflow: torch.Tensor


@dataclass
class ForwardTrunkCache:
    """Condition-independent molecule/fragment/cascade states and matched edges."""

    pair_x: torch.Tensor
    glob: torch.Tensor
    pair_spec: torch.Tensor
    pair_row: torch.Tensor
    row_spec: torch.Tensor
    n_rows: int
    edges: EdgeCache


def _indexed_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}


def _compute_edges(
    batch: dict[str, torch.Tensor],
    *,
    edges: int | None = None,
    hits: int = 4,
) -> EdgeCache:
    """Compute or reuse exact peak-to-ion matching (independent of domain/CE)."""
    if all(k in batch for k in ("item_valid", "e_peak", "e_item", "e_dmz", "e_mz")):
        dev = batch["row_spec"].device
        z = torch.zeros((), dtype=torch.int64, device=dev)
        n_edges = torch.tensor(batch["e_peak"].shape[0], dtype=torch.int64, device=dev)
        return EdgeCache(
            item_valid=batch["item_valid"],
            e_peak=batch["e_peak"],
            e_item=batch["e_item"],
            e_dmz=batch["e_dmz"].float(),
            e_mz=batch["e_mz"].float(),
            edges=n_edges,
            edge_overflow=z,
            hit_overflow=z,
        )
    if edges is None:
        raise ValueError("edges capacity is required when batch does not carry pre-matched edges")
    if batch["row_mass"].device.type == "cpu":
        fields, info = cpu_match(batch, edges, hits)
        return EdgeCache(
            item_valid=fields["item_valid"],
            e_peak=fields["e_peak"],
            e_item=fields["e_item"],
            e_dmz=fields["e_dmz"].float(),
            e_mz=fields["e_mz"].float(),
            edges=info["edges"],
            edge_overflow=info["edge_overflow"],
            hit_overflow=info["hit_overflow"],
        )
    iv, ep, ei, dm, mz, info = _compact_op(
        batch["row_mass"],
        batch["row_h"],
        batch["row_o"],
        batch["row_spec"],
        batch["spec_charge"],
        batch["spec_carrier_mass"],
        batch["spec_carrier_h"],
        batch["spec_pmz"],
        batch["spec_valid"],
        batch["peak_spec"],
        batch["peak_mz"],
        edges,
        hits,
        batch.get("row_shift"),
        batch.get("row_cols"),
    )
    return EdgeCache(
        item_valid=iv,
        e_peak=ep,
        e_item=ei,
        e_dmz=dm,
        e_mz=mz,
        edges=info[0],
        edge_overflow=info[1],
        hit_overflow=info[2],
    )


@torch.no_grad()
def encode_trunk(
    model: ForwardModel,
    batch: dict[str, torch.Tensor],
    *,
    edges: int | None = None,
    hits: int = 4,
) -> ForwardTrunkCache:
    """Run the condition-independent molecule/fragment/cascade trunk and peak matching ONCE."""
    indexed = _indexed_batch(batch)
    frag, glob = model.fragment_states(indexed)
    row_spec = indexed["row_spec"]
    pair_row = indexed["pair_row"]
    pair_spec = row_spec[pair_row]
    projected = model.frag_proj(frag)
    if model.cfg.frag_layers:
        projected = model.fragment_context(projected, indexed, glob)
    if model.cfg.frag_cascade_modes:
        aid = indexed["adduct_id"][pair_spec]
        n_add = model.adduct_ion_mode.shape[0]
        fallback = torch.where(indexed["mode"][pair_spec] > 0, 0, model.cfg.frag_cascade_modes - 1)
        pair_mode = torch.where(
            (aid >= 0) & (aid < n_add),
            model.adduct_ion_mode[aid.clamp(0, n_add - 1)],
            fallback,
        )
        pair_x = projected.reshape(-1, projected.shape[-1])[
            indexed["pair_frag"] * model.cfg.frag_cascade_modes + pair_mode
        ]
    else:
        pair_x = projected[indexed["pair_frag"]]
    edge_cache = _compute_edges(batch, edges=edges, hits=hits)
    return ForwardTrunkCache(
        pair_x=pair_x,
        glob=glob,
        pair_spec=pair_spec,
        pair_row=pair_row,
        row_spec=row_spec,
        n_rows=row_spec.shape[0],
        edges=edge_cache,
    )


def _peak_noise_from_cond(
    model: ForwardModel,
    batch: dict[str, torch.Tensor],
    glob: torch.Tensor,
    cond: torch.Tensor,
    *,
    noise_cond: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute bounded noise-gate logits t in FP32, optionally reusing precomputed acquisition cond."""
    if model.per_peak_noise:
        acq = cond if noise_cond is None else noise_cond
        raw = model.peak_noise(batch["peak_feat"], batch["peak_spec"].long(), acq)
    else:
        raw = model.noise_head(torch.cat([glob[batch["spec_mol"].long()], cond], -1)).float().squeeze(-1)
    return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)


def _peak_ll_from_signal(
    u: torch.Tensor,
    t: torch.Tensor,
    log_range: torch.Tensor,
    peak_spec: torch.Tensor,
    *,
    per_peak: bool,
) -> torch.Tensor:
    """Exact per-peak mixture log-likelihood from gate-free item signal u and noise logit t."""
    u32 = u.float()
    t32 = t.float()
    ps = peak_spec.long()
    t_p = t32 if per_peak else t32[ps]
    signal = u32 + F.logsigmoid(-t_p)
    noise = F.logsigmoid(t_p) - log_range.float()[ps]
    return torch.logaddexp(signal, noise)


@torch.no_grad()
def evaluate_edges(
    model: ForwardModel,
    trunk: ForwardTrunkCache,
    batch: dict[str, torch.Tensor],
    row_logits: torch.Tensor,
    t: torch.Tensor,
    *,
    meas_domain_id: torch.Tensor | None = None,
    delta_ppm: float = 0.0,
    peak_w: torch.Tensor | None = None,
    return_peak_signal: bool = False,
    return_peak_ll: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate exact mixture likelihood on cached edges (zero neural-net work)."""
    ec = trunk.edges
    dom = batch["domain_id"] if meas_domain_id is None else meas_domain_id
    w = batch["peak_w"] if peak_w is None else peak_w
    offset = model.offset_ppm if delta_ppm == 0.0 else model.offset_ppm + float(delta_ppm)
    per_peak = model.per_peak_noise

    if row_logits.device.type == "cpu":
        b_eval = dict(batch)
        b_eval["domain_id"] = dom.long()
        b_eval["mode"] = batch["mode"].long()
        b_eval["row_spec"] = batch["row_spec"].long()
        b_eval["peak_spec"] = batch["peak_spec"].long()
        b_eval["peak_w"] = w.float()
        b_eval["item_valid"] = ec.item_valid
        b_eval["e_peak"] = ec.e_peak.long()
        b_eval["e_item"] = ec.e_item.long()
        b_eval["e_dmz"] = ec.e_dmz.float()
        b_eval["e_mz"] = ec.e_mz.float()
        out = mixture_likelihood(
            b_eval,
            row_logits.float(),
            t.float(),
            offset.float(),
            model.log_sigma_ppm.float(),
            model.log_sigma_abs.float(),
            per_peak=per_peak,
            peak_signal=return_peak_signal or return_peak_ll,
        )
        res = {
            "spec_ll": out["spec_ll"],
            "explained": out["explained"],
            "noise_gate": out["noise_gate"],
        }
        if return_peak_signal or return_peak_ll:
            res["peak_signal"] = out["peak_signal"]
        if return_peak_ll:
            res["peak_ll"] = _peak_ll_from_signal(
                out["peak_signal"], t, batch["log_range"], batch["peak_spec"], per_peak=per_peak
            )
        return res

    need_sig = return_peak_signal or return_peak_ll
    dom_i = dom if dom.dtype in (torch.int32, torch.int64) else dom.int()
    mode_i = batch["mode"] if batch["mode"].dtype in (torch.int32, torch.int64) else batch["mode"].int()
    rs_i = batch["row_spec"] if batch["row_spec"].dtype in (torch.int32, torch.int64) else batch["row_spec"].int()
    ps_i = batch["peak_spec"] if batch["peak_spec"].dtype in (torch.int32, torch.int64) else batch["peak_spec"].int()
    out_sum, _, u, *_ = _edge_op(
        row_logits.float().contiguous(),
        t.float().contiguous(),
        ec.item_valid,
        rs_i.contiguous(),
        ps_i.contiguous(),
        w.float().contiguous(),
        dom_i.contiguous(),
        mode_i.contiguous(),
        batch["log_range"].float().contiguous(),
        ec.e_peak,
        ec.e_item,
        ec.e_dmz,
        ec.e_mz,
        offset.float().contiguous(),
        model.log_sigma_ppm.float().contiguous(),
        model.log_sigma_abs.float().contiguous(),
        batch["spec_valid"].contiguous(),
        None,
        per_peak,
        False,
        need_sig,
    )
    res = {
        "spec_ll": out_sum[:, 0],
        "explained": out_sum[:, 1],
        "noise_gate": t.detach(),
    }
    if need_sig:
        res["peak_signal"] = u
    if return_peak_ll:
        res["peak_ll"] = _peak_ll_from_signal(u, t, batch["log_range"], ps_i, per_peak=per_peak)
    return res


@torch.no_grad()
def decode_condition(
    model: ForwardModel,
    trunk: ForwardTrunkCache,
    batch: dict[str, torch.Tensor],
    *,
    cond_domain_id: torch.Tensor | None = None,
    ce: torch.Tensor | None = None,
    meas_domain_id: torch.Tensor | None = None,
    noise_domain_id: torch.Tensor | None = None,
    noise_ce: torch.Tensor | None = None,
    delta_ppm: float = 0.0,
    peak_w: torch.Tensor | None = None,
    precomputed_t: torch.Tensor | None = None,
    return_peak_signal: bool = False,
    return_peak_ll: bool = False,
    return_row_logits: bool = False,
) -> dict[str, torch.Tensor]:
    """Decode one (cond_domain, ce, delta_ppm) condition reusing the cached trunk & edges."""
    dev_type = trunk.pair_x.device.type
    adduct_id = batch["adduct_id"].long()
    lib_id = batch["lib_id"].long()
    mode = batch["mode"].long()
    pmz = batch["precursor_mz"]
    c_dom = batch["domain_id"].long() if cond_domain_id is None else cond_domain_id.long()
    c_ce = batch["ce"] if ce is None else ce

    with torch.autocast(dev_type, enabled=False):
        cond = model.cond(adduct_id, lib_id, c_dom, mode, c_ce.float(), pmz.float())
        gamma, beta = model.film(cond).chunk(2, -1)

    h = trunk.pair_x * (1.0 + torch.tanh(gamma[trunk.pair_spec])) + beta[trunk.pair_spec]
    hidden = model.item_hidden(h)
    with torch.autocast(dev_type, enabled=False):
        raw_logits = model.item_out(hidden.float())
        logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        if model.pair_lse_backend == "scatter":
            row_logits = scatter_lse(logits, trunk.pair_row, trunk.n_rows)
        else:
            row_logits = dense_segment_lse(
                logits, trunk.pair_row, batch["pair_segment_order"], batch["pair_segment_lengths"]
            )
        if precomputed_t is not None:
            t = precomputed_t
        else:
            if model.per_peak_noise and (noise_domain_id is not None or noise_ce is not None):
                n_dom = c_dom if noise_domain_id is None else noise_domain_id.long()
                n_ce = c_ce if noise_ce is None else noise_ce
                n_cond = model.cond(adduct_id, lib_id, n_dom, mode, n_ce.float(), pmz.float())
                t = _peak_noise_from_cond(model, batch, trunk.glob, cond, noise_cond=n_cond)
            else:
                t = _peak_noise_from_cond(model, batch, trunk.glob, cond)

    res = evaluate_edges(
        model,
        trunk,
        batch,
        row_logits,
        t,
        meas_domain_id=meas_domain_id,
        delta_ppm=delta_ppm,
        peak_w=peak_w,
        return_peak_signal=return_peak_signal,
        return_peak_ll=return_peak_ll,
    )
    if return_row_logits:
        res["row_logits"] = row_logits
    return res


def single_ce_tensor(ce_scalar: torch.Tensor, max_ce: int = MAX_CE_VALUES) -> torch.Tensor:
    """Pack a 1D (S,) scalar CE tensor into (S, max_ce) with NaN padding."""
    out = torch.full((ce_scalar.shape[0], max_ce), math.nan, dtype=torch.float32, device=ce_scalar.device)
    out[:, 0] = ce_scalar.float()
    return out


def extract_stepped_components(ce: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compact finite positive CE entries per spectrum to the left: returns (comp_ce (S, M), valid (S, M), max_m)."""
    finite = torch.isfinite(ce) & (ce > 0.0)
    counts = finite.sum(dim=1)
    max_m = max(1, int(counts.max().item())) if ce.numel() else 1
    # Stable sort placing finite entries first, preserving original order.
    order = torch.argsort((~finite).to(torch.int8), dim=1, stable=True)
    sorted_ce = torch.gather(ce, 1, order)[:, :max_m]
    sorted_valid = torch.gather(finite, 1, order)[:, :max_m]
    return sorted_ce, sorted_valid, max_m


def peak_level_superposition(
    u_stack: torch.Tensor,
    t_stack: torch.Tensor,
    log_range: torch.Tensor,
    peak_spec: torch.Tensor,
    peak_w: torch.Tensor,
    spec_valid: torch.Tensor,
    weights: torch.Tensor,
    *,
    per_peak: bool = True,
    t_override: torch.Tensor | None = None,
    mix_mode: str = "signal",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact peak-level mixture over M condition components.

    Args:
        u_stack: (M, Q) gate-free peak item log-densities (FP32).
        t_stack: (M, Q) if per_peak else (M, S) noise-gate logits.
        log_range: (S,) log(precursor_mz + 2).
        peak_spec: (Q,) spectrum index per peak.
        peak_w: (Q,) peak weights summing to 1 per spectrum.
        spec_valid: (S,) bool valid spectrum mask.
        weights: (M, S) nonnegative mixture weights per spectrum (sum to 1 over valid components).
        t_override: optional (Q,) or (S,) noise-gate logits used when mix_mode == "signal".
        mix_mode: "signal" mixes item density u_mix = logsumexp_j(log w_j + u_j) before the
            noise floor; "full" mixes full peak likelihoods logsumexp_j(log w_j + peak_ll_j).

    Returns:
        (spec_ll (S,), peak_ll (Q,)) in FP32. Reduces identically to single-component
        likelihood when M == 1 (or weights put 1.0 on a single component).
    """
    S = spec_valid.shape[0]
    ps = peak_spec.long()
    w_p = weights.float()[:, ps]  # (M, Q)
    active = w_p > 0
    log_w = torch.where(active, torch.log(w_p.clamp(min=1e-30)), torch.full_like(w_p, -torch.inf))

    if mix_mode == "signal":
        terms = torch.where(active, log_w + u_stack.float(), torch.full_like(u_stack, -torch.inf))
        # Handle peaks where every active component has u == -inf (no matched fragment edge) without NaN.
        has_any = torch.isfinite(terms).any(dim=0)
        safe_terms = torch.where(has_any[None, :], terms, torch.zeros_like(terms))
        u_mix = torch.where(has_any, torch.logsumexp(safe_terms, dim=0), torch.full_like(u_stack[0], -torch.inf))
        if t_override is not None:
            t_use = t_override.float()
        else:
            t_p_stack = t_stack.float() if per_peak else t_stack.float()[:, ps]
            t_use = (w_p * t_p_stack).sum(dim=0)
        peak_ll = _peak_ll_from_signal(u_mix, t_use, log_range, ps, per_peak=per_peak if t_override is not None else True)
    elif mix_mode == "full":
        M = u_stack.shape[0]
        pll_list = [
            _peak_ll_from_signal(u_stack[j], t_stack[j], log_range, ps, per_peak=per_peak)
            for j in range(M)
        ]
        pll_stack = torch.stack(pll_list, dim=0)
        terms = torch.where(active, log_w + pll_stack, torch.full_like(pll_stack, -torch.inf))
        peak_ll = torch.logsumexp(terms, dim=0)
    else:
        raise ValueError(f"unknown mix_mode={mix_mode!r}")

    real = spec_valid[ps] & (ps < S - 1)
    peak_ll = torch.where(real, peak_ll, torch.zeros_like(peak_ll))
    spec_ll = torch.zeros(S, dtype=torch.float32, device=peak_ll.device).index_add_(
        0, ps, torch.where(real, peak_w.float() * peak_ll, torch.zeros_like(peak_ll))
    )
    return spec_ll, peak_ll


def stepped_ce_superposition(
    model: ForwardModel,
    trunk: ForwardTrunkCache,
    batch: dict[str, torch.Tensor],
    *,
    cond_domain_id: torch.Tensor | None = None,
    meas_domain_id: torch.Tensor | None = None,
    t_stock: torch.Tensor | None = None,
    mix_mode: str = "signal",
    include_stock: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate exact peak-level stepped-CE superposition for a batch, reusing trunk & edges.

    For single-CE (m=1) or CE=NaN (m=0) spectra, evaluates the exact stock single condition
    so the result reduces identically to stock ForwardModel when m <= 1.
    """
    ce = batch["ce"]
    S = ce.shape[0]
    dev = ce.device
    comp_ce, comp_valid, max_m = extract_stepped_components(ce)
    n_ce = comp_valid.sum(dim=1)  # (S,)
    is_stepped = n_ce >= 2

    # Base stock evaluation (covers m <= 1 spectra, provides t_stock, and optionally joins mixture).
    base = decode_condition(
        model,
        trunk,
        batch,
        cond_domain_id=cond_domain_id,
        ce=ce,
        meas_domain_id=meas_domain_id,
        precomputed_t=t_stock,
        return_peak_signal=True,
        return_peak_ll=True,
    )
    if max_m < 2 or not bool(is_stepped.any()):
        return base

    u_list: list[torch.Tensor] = []
    t_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []

    if include_stock:
        u_list.append(base["peak_signal"])
        t_list.append(base["noise_gate"])
        w_list.append(torch.where(is_stepped, 1.0 / (n_ce.float() + 1.0), torch.ones(S, device=dev)))
    else:
        u_list.append(base["peak_signal"])
        t_list.append(base["noise_gate"])
        # For non-stepped spectra, put weight 1.0 on slot 0 (base); for stepped, 0.0 on slot 0.
        w_list.append(torch.where(is_stepped, torch.zeros(S, device=dev), torch.ones(S, device=dev)))

    for j in range(max_m):
        ce_j = single_ce_tensor(torch.where(comp_valid[:, j], comp_ce[:, j], torch.full_like(comp_ce[:, j], math.nan)))
        # Keep non-stepped spectra's original CE in slot j (weight is 0 anyway, avoids NaN surprises).
        ce_j = torch.where(is_stepped[:, None], ce_j, ce)
        out_j = decode_condition(
            model,
            trunk,
            batch,
            cond_domain_id=cond_domain_id,
            ce=ce_j,
            meas_domain_id=meas_domain_id,
            precomputed_t=base["noise_gate"] if (mix_mode == "signal" and t_stock is not None) else None,
            return_peak_signal=True,
        )
        u_list.append(out_j["peak_signal"])
        t_list.append(out_j["noise_gate"])
        denom = (n_ce.float() + 1.0) if include_stock else n_ce.float().clamp(min=1.0)
        w_j = torch.where(is_stepped & comp_valid[:, j], 1.0 / denom, torch.zeros(S, device=dev))
        w_list.append(w_j)

    u_stack = torch.stack(u_list, dim=0)
    t_stack = torch.stack(t_list, dim=0)
    weights = torch.stack(w_list, dim=0)
    t_ovr = base["noise_gate"] if mix_mode == "signal" else None
    spec_ll, peak_ll = peak_level_superposition(
        u_stack,
        t_stack,
        batch["log_range"],
        batch["peak_spec"],
        batch["peak_w"],
        batch["spec_valid"],
        weights,
        per_peak=model.per_peak_noise,
        t_override=t_ovr,
        mix_mode=mix_mode,
    )
    return {
        "spec_ll": spec_ll,
        "peak_ll": peak_ll,
        "noise_gate": base["noise_gate"],
        "base_spec_ll": base["spec_ll"],
    }


def grass_reweight_peak_w(
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    n_spectra: int,
    *,
    mode: str = "clip",
    threshold: float = 0.01,
    power: float = 0.75,
) -> torch.Tensor:
    """Candidate-blind peak reweighting to suppress low-intensity noise grass.

    Assumes input `peak_w` is proportional to I^0.5 (standard ForwardModel convention),
    so relative intensity I / I_max = (peak_w / max_{p in s} peak_w)^2.
    """
    w = peak_w.float()
    ps = peak_spec.long()
    max_w = torch.zeros(n_spectra, dtype=torch.float32, device=w.device)
    max_w.scatter_reduce_(0, ps, w, reduce="amax", include_self=True)
    denom = max_w[ps].clamp(min=1e-12)
    rel_i = (w / denom) ** 2

    if mode == "clip":
        # Always retain the base peak(s) so no non-empty spectrum collapses to zero weight.
        keep = (rel_i >= threshold) | (w >= denom * (1.0 - 1e-6))
        w_new = torch.where(keep, w, torch.zeros_like(w))
    elif mode == "soft":
        w_new = w * (rel_i / (rel_i + threshold))
    elif mode == "power":
        # w ~ I^0.5 => (w / denom)^(2 * power) ~ (I / I_max)^power.
        w_new = (w / denom).clamp(min=0.0).pow(2.0 * power)
        w_new = torch.where(w > 0, w_new, torch.zeros_like(w_new))
    else:
        raise ValueError(f"unknown grass reweight mode={mode!r}")

    sum_w = torch.zeros(n_spectra, dtype=torch.float32, device=w.device).index_add_(0, ps, w_new)
    norm = sum_w[ps]
    return torch.where(norm > 0, w_new / norm.clamp(min=1e-12), w)


# ---------------------------------------------------------------------------
# Candidate-permutation-invariant query-shared EM & marginalization (FP64 NumPy)
# ---------------------------------------------------------------------------


def _logsumexp_np(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(x - safe_m), axis=axis, keepdims=True)
    out = np.where(s > 0, safe_m + np.log(np.where(s > 0, s, 1.0)), -np.inf)
    return out if keepdims else np.squeeze(out, axis=axis)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    lse = _logsumexp_np(x, axis=axis, keepdims=True)
    return np.where(np.isfinite(lse), np.exp(x - lse), 0.0)


def fit_stepped_ce_em_np(
    peak_log_dens: np.ndarray,
    peak_w: np.ndarray,
    *,
    n_iters: int = 3,
    cand_temp: float = 1.0,
    prior_alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate-permutation-invariant peak-level EM for stepped-CE mixture weights.

    Args:
        peak_log_dens: (K, M, P) per-candidate, per-component, per-peak log-densities.
        peak_w: (P,) nonnegative peak weights summing to 1.
        n_iters: number of closed-form EM steps.
        cand_temp: temperature scaling candidate responsibilities r_k = softmax(cand_temp * ll_k).
        prior_alpha: Dirichlet pseudo-count shrinking w toward uniform 1/M.

    Returns:
        (w (M,), cand_ll (K,)) where every candidate is scored under the EXACT SAME w.
    """
    arr = np.asarray(peak_log_dens, dtype=np.float64)
    pw = np.asarray(peak_w, dtype=np.float64)
    K, M, _ = arr.shape
    if M == 1:
        ll = np.sum(arr[:, 0, :] * pw[None, :], axis=1)
        return np.ones(1, dtype=np.float64), ll
    w = np.full(M, 1.0 / M, dtype=np.float64)
    for _ in range(n_iters):
        log_w = np.log(np.clip(w, 1e-30, 1.0))
        terms = arr + log_w[None, :, None]  # (K, M, P)
        mix_kp = _logsumexp_np(terms, axis=1)  # (K, P)
        ll_k = np.sum(mix_kp * pw[None, :], axis=1)  # (K,)
        r_k = _softmax_np(cand_temp * ll_k, axis=0)  # (K,)
        gamma = np.exp(terms - mix_kp[:, None, :])  # (K, M, P)
        eff = np.einsum("k,p,kmp->m", r_k, pw, gamma)
        w = (eff + prior_alpha / M) / (np.sum(eff) + prior_alpha)
    log_w = np.log(np.clip(w, 1e-30, 1.0))
    cand_ll = np.sum(_logsumexp_np(arr + log_w[None, :, None], axis=1) * pw[None, :], axis=1)
    return w, cand_ll


def infer_scan_shared_em(
    scores: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    beta: float = 1.0,
    prior_alpha: float = 0.5,
    n_iters: int = 3,
    score_mode: str = "expected",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-scan query-shared EM over grid points theta, strictly invariant to candidate order.

    Maximizes sum_s [ log sum_g pi_s(g) * (1/K) sum_k exp(beta * L[k, s, g])
                      + prior_alpha * sum_g prior_s(g) * log pi_s(g) ].

    Args:
        scores: (K, S, G) log-likelihoods for K candidates, S scans, G grid points.
        valid: optional (S, G) bool mask of active grid points per scan.
        prior: optional (S, G) or (G,) prior distribution over grid points.
        beta: likelihood inverse-temperature scale (note spec_ll has sum_p w_p = 1).
        prior_alpha: Dirichlet strength pulling pi_s toward `prior`.
        n_iters: closed-form EM steps.
        score_mode: "expected" returns sum_s sum_g pi_s(g) * L[k, s, g];
            "lse" returns sum_s (1/beta) * logsumexp_g(log pi_s(g) + beta * L[k, s, g]).

    Returns:
        (cand_scores (K,), pi (S, G)).
    """
    L = np.asarray(scores, dtype=np.float64)
    K, S, G = L.shape
    v = np.ones((S, G), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if prior is None:
        p0 = v.astype(np.float64)
        p0 /= np.maximum(p0.sum(axis=1, keepdims=True), 1.0)
    else:
        p0 = np.broadcast_to(np.asarray(prior, dtype=np.float64), (S, G)).copy()
        p0 = np.where(v, p0, 0.0)
        p0 /= np.maximum(p0.sum(axis=1, keepdims=True), 1e-30)

    # Z[s, g] = log( (1/K) sum_k exp(beta * L[k, s, g]) ) -- strictly symmetric in k!
    Z = _logsumexp_np(beta * L, axis=0) - math.log(max(K, 1))  # (S, G)
    Z = np.where(v, Z, -np.inf)

    pi = p0.copy()
    for _ in range(n_iters):
        log_pi = np.where(v & (pi > 0), np.log(np.clip(pi, 1e-30, 1.0)), -np.inf)
        gamma = _softmax_np(log_pi + Z, axis=1)
        pi = (gamma + prior_alpha * p0) / (1.0 + prior_alpha)
        pi = np.where(v, pi, 0.0)
        pi /= np.maximum(pi.sum(axis=1, keepdims=True), 1e-30)

    if score_mode == "expected":
        cand = np.einsum("sg,ksg->k", pi, np.where(v[None, :, :], L, 0.0))
    elif score_mode == "lse":
        log_pi = np.where(v & (pi > 0), np.log(np.clip(pi, 1e-30, 1.0)), -np.inf)
        per_scan = _logsumexp_np(log_pi[None, :, :] + beta * np.where(v[None, :, :], L, -np.inf), axis=2) / beta
        cand = np.sum(per_scan, axis=1)
    else:
        raise ValueError(f"unknown score_mode={score_mode!r}")
    return cand, pi


def infer_query_shared_em(
    scores: np.ndarray,
    *,
    prior: np.ndarray | None = None,
    beta: float = 1.0,
    prior_alpha: float = 0.5,
    n_iters: int = 3,
    score_mode: str = "expected",
) -> tuple[np.ndarray, np.ndarray]:
    """Query-shared EM for a nuisance shared across ALL S scans of query q (e.g. domain or delta_ppm).

    Args:
        scores: (K, S, G) log-likelihoods; summed over scans S first -> (K, G) per query.
    Returns:
        (cand_scores (K,), pi_q (G,)).
    """
    L_sum = np.sum(np.asarray(scores, dtype=np.float64), axis=1, keepdims=True)  # (K, 1, G)
    cand, pi = infer_scan_shared_em(
        L_sum,
        prior=None if prior is None else np.asarray(prior, dtype=np.float64)[None, :],
        beta=beta,
        prior_alpha=prior_alpha,
        n_iters=n_iters,
        score_mode=score_mode,
    )
    return cand, pi[0]


def infer_hierarchical_em(
    scores: np.ndarray,
    *,
    valid_sc: np.ndarray | None = None,
    prior_d: np.ndarray | None = None,
    prior_sc: np.ndarray | None = None,
    beta_d: float = 1.0,
    beta_c: float = 1.0,
    cand_temp: float = 1.0,
    alpha_d: float = 0.5,
    alpha_c: float = 0.5,
    n_iters: int = 3,
    score_mode: str = "expected",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hierarchical query-shared EM: query-level domain alpha_q(d) + scan-level energy pi_s(c).

    Args:
        scores: (K, S, D, C) log-likelihoods for K candidates, S scans, D domains, C energies.
        valid_sc: optional (S, C) bool mask of valid energy hypotheses per scan.
        prior_d: optional (D,) domain prior.
        prior_sc: optional (S, C) per-scan energy prior.
        beta_d, beta_c: evidence inverse temperatures for domain and CE updates.
        cand_temp: inverse temperature for candidate responsibilities r_k (symmetric in k).
        alpha_d, alpha_c: Dirichlet smoothing strengths toward prior_d and prior_sc.
        n_iters: EM iterations.
        score_mode: "expected" or "lse".

    Returns:
        (cand_scores (K,), alpha_q (D,), pi_s (S, C)).
    """
    L = np.asarray(scores, dtype=np.float64)
    K, S, D, C = L.shape
    v = np.ones((S, C), dtype=bool) if valid_sc is None else np.asarray(valid_sc, dtype=bool)
    pd = np.full(D, 1.0 / D, dtype=np.float64) if prior_d is None else np.asarray(prior_d, dtype=np.float64).copy()
    pd /= np.maximum(pd.sum(), 1e-30)
    if prior_sc is None:
        pc = v.astype(np.float64)
        pc /= np.maximum(pc.sum(axis=1, keepdims=True), 1.0)
    else:
        pc = np.where(v, np.asarray(prior_sc, dtype=np.float64), 0.0)
        pc /= np.maximum(pc.sum(axis=1, keepdims=True), 1e-30)

    L_safe = np.where(v[None, :, None, :], L, 0.0)
    alpha_q = pd.copy()
    pi_s = pc.copy()

    for _ in range(n_iters):
        ll_k = np.einsum("d,sc,ksdc->k", alpha_q, pi_s, L_safe)
        r_k = _softmax_np(cand_temp * ll_k, axis=0)  # strictly symmetric in k!
        M = np.einsum("k,ksdc->sdc", r_k, L_safe)  # (S, D, C)

        # Update query-shared domain posterior pooled across all S scans.
        ev_d = beta_d * np.einsum("sc,sdc->d", pi_s, M)
        gamma_d = _softmax_np(np.log(np.clip(alpha_q, 1e-30, 1.0)) + ev_d, axis=0)
        alpha_q = (gamma_d + alpha_d * pd) / (1.0 + alpha_d)
        alpha_q /= np.maximum(alpha_q.sum(), 1e-30)

        # Update per-scan CE posterior.
        ev_sc = beta_c * np.einsum("d,sdc->sc", alpha_q, M)
        log_pi = np.where(v & (pi_s > 0), np.log(np.clip(pi_s, 1e-30, 1.0)), -np.inf)
        gamma_sc = _softmax_np(np.where(v, log_pi + ev_sc, -np.inf), axis=1)
        pi_s = (gamma_sc + alpha_c * pc) / (1.0 + alpha_c)
        pi_s = np.where(v, pi_s, 0.0)
        pi_s /= np.maximum(pi_s.sum(axis=1, keepdims=True), 1e-30)

    if score_mode == "expected":
        cand = np.einsum("d,sc,ksdc->k", alpha_q, pi_s, L_safe)
    elif score_mode == "lse":
        w_sdc = alpha_q[None, :, None] * pi_s[:, None, :]  # (S, D, C)
        mask = v[:, None, :] & (w_sdc > 0)
        log_w = np.where(mask, np.log(np.clip(w_sdc, 1e-30, 1.0)), -np.inf)
        flat_log_w = log_w.reshape(1, S, D * C)
        flat_L = np.where(v[None, :, None, :], L, -np.inf).reshape(K, S, D * C)
        beta_eff = max(beta_c, 1e-6)
        cand = np.sum(_logsumexp_np(flat_log_w + beta_eff * flat_L, axis=2) / beta_eff, axis=1)
    else:
        raise ValueError(f"unknown score_mode={score_mode!r}")
    return cand, alpha_q, pi_s


def marginalize_lse(
    scores: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    beta: float = 1.0,
) -> np.ndarray:
    """Candidate-independent per-scan log-sum-exp marginalization over grid points."""
    L = np.asarray(scores, dtype=np.float64)
    _, S, G = L.shape
    v = np.ones((S, G), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if prior is None:
        p0 = v.astype(np.float64)
        p0 /= np.maximum(p0.sum(axis=1, keepdims=True), 1.0)
    else:
        p0 = np.broadcast_to(np.asarray(prior, dtype=np.float64), (S, G)).copy()
        p0 = np.where(v, p0, 0.0)
        p0 /= np.maximum(p0.sum(axis=1, keepdims=True), 1e-30)
    log_p = np.where(v & (p0 > 0), np.log(np.clip(p0, 1e-30, 1.0)), -np.inf)
    L_masked = np.where(v[None, :, :], L, -np.inf)
    return np.sum(_logsumexp_np(log_p[None, :, :] + beta * L_masked, axis=2) / beta, axis=1)


def instrument_domain_prior(major_tta_domain: int) -> tuple[np.ndarray, float]:
    """Physics-grounded domain prior and Dirichlet strength by instrument family.

    Orbitrap/ITFT (2) has zero synthetic-E180 bias (anchor at true domain).
    QTOF (1) uses mild cross-domain regularization.
    timsTOF (0) adapts between synthetic E180 (timstof) and natural-product (qtof/orbitrap) heads.
    """
    if major_tta_domain == 2:  # orbitrap / itft
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 1e6
    if major_tta_domain == 1:  # qtof
        return np.array([0.20, 0.60, 0.20], dtype=np.float64), 0.5
    # timstof
    return np.array([0.50, 0.25, 0.25], dtype=np.float64), 0.5


def score_bag_unified_tta(
    L_4d: np.ndarray,
    L_step_d: np.ndarray,
    L_ppm: np.ndarray,
    stock_ks: np.ndarray,
    grass_soft_ks: np.ndarray,
    n_ce_s: np.ndarray,
    tta_d_s: np.ndarray,
    *,
    mode: str = "full",
    grass_weight: float = 0.5,
    use_ppm: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Unified, strictly candidate-permutation-invariant Forward-TTA scoring rule for one query bag.

    Combines all three physics mechanisms cleanly by instrument and CE regime:
    - Orbitrap/ITFT: true domain (zero E180 bias); per-scan CE EM+LSE (beta=8 on CE=NaN, beta=4 on known-CE);
      zero grass clipping (clean spectra); ppm EM on known-CE scans.
    - QTOF/timsTOF: exact peak-level stepped-CE superposition on stepped scans; instrument-aware hierarchical
      query-shared domain EM + per-scan CE EM+LSE (beta=4); query-shared delta_ppm EM (zero neural passes);
      candidate-blind soft grass reweighting (`grass_weight * (grass_soft_01 - stock)`, zero neural passes).

    Args:
        L_4d: (K, S, 3, 7) per-(candidate, scan, domain, ce_slot) log-likelihoods.
        L_step_d: (K, S, 3) peak-level stepped-CE superposition log-likelihoods per domain.
        L_ppm: (K, S, P) delta_ppm log-likelihoods (corresponding to DELTA_PPM_GRID).
        stock_ks: (K, S) stock log-likelihoods.
        grass_soft_ks: (K, S) soft-grass-reweighted stock log-likelihoods.
        n_ce_s: (S,) count of finite reported CE values per scan.
        tta_d_s: (S,) mapped TTA domain index in {0: timstof, 1: qtof, 2: orbitrap}.
        mode: "full" (all CE shifts on single-CE + stepped peak-mix + domain EM),
              "fast" (no single-CE shifts: stock CE on single-CE, stepped peak-mix on stepped, 6-pt CE on NaN).
    """
    K, S, D, C = L_4d.shape
    maj_dom = int(np.argmax(np.bincount(tta_d_s, minlength=3)))
    L_work = np.asarray(L_4d, dtype=np.float64).copy()
    valid_sc = np.zeros((S, C), dtype=bool)
    for s_i in range(S):
        nc = int(n_ce_s[s_i])
        if nc == 0:
            valid_sc[s_i, :] = True
        elif nc == 1:
            if mode == "fast":
                valid_sc[s_i, 0] = True
            else:
                valid_sc[s_i, :6] = True
        else:
            L_work[:, s_i, :, 0] = L_step_d[:, s_i, :]
            if mode == "fast":
                valid_sc[s_i, 0] = True
            else:
                valid_sc[s_i, : min(nc + 1, C)] = True

    if maj_dom == 2:
        # Orbitrap / ITFT: true domain, per-scan CE EM+LSE with sharper beta=8 on CE=NaN scans.
        L_ce = L_work[:, np.arange(S), tta_d_s, :]
        cand = np.zeros(K, dtype=np.float64)
        pi_all = np.zeros((S, C), dtype=np.float64)
        for s_i in range(S):
            b_ce = 8.0 if n_ce_s[s_i] == 0 else 4.0
            sc_s, pi_s = infer_scan_shared_em(
                L_ce[:, s_i : s_i + 1, :],
                valid=valid_sc[s_i : s_i + 1, :],
                beta=b_ce,
                prior_alpha=0.5,
                n_iters=3,
                score_mode="lse",
            )
            cand += sc_s
            pi_all[s_i] = pi_s[0]
        alpha_q = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Apply ppm_em only when scans have reported CE (matching stock CE where L_ppm was evaluated).
        if use_ppm and bool((n_ce_s > 0).any()):
            known = n_ce_s > 0
            ppm_prior = np.exp(-0.5 * (np.asarray(DELTA_PPM_GRID) / 3.0) ** 2)
            ppm_prior /= ppm_prior.sum()
            ppm_sc, _ = infer_query_shared_em(L_ppm[:, known, :], prior=ppm_prior, beta=2.0, prior_alpha=0.5, n_iters=3)
            cand = cand + (ppm_sc - np.sum(stock_ks[:, known], axis=1))
        return cand, {"alpha_q": alpha_q, "pi_s": pi_all}

    prior_d, alpha_d = instrument_domain_prior(maj_dom)
    cand, alpha_q, pi_s = infer_hierarchical_em(
        L_work,
        valid_sc=valid_sc,
        prior_d=prior_d,
        beta_d=4.0,
        beta_c=4.0,
        cand_temp=1.0,
        alpha_d=alpha_d,
        alpha_c=0.5,
        n_iters=3,
        score_mode="lse",
    )
    stock_sum = np.sum(stock_ks, axis=1)
    if use_ppm:
        ppm_prior = np.exp(-0.5 * (np.asarray(DELTA_PPM_GRID) / 3.0) ** 2)
        ppm_prior /= ppm_prior.sum()
        ppm_sc, _ = infer_query_shared_em(L_ppm, prior=ppm_prior, beta=2.0, prior_alpha=0.5, n_iters=3)
        cand = cand + (ppm_sc - stock_sum)
    if grass_weight != 0.0:
        cand = cand + grass_weight * (np.sum(grass_soft_ks, axis=1) - stock_sum)
    return cand, {"alpha_q": alpha_q, "pi_s": pi_s}

