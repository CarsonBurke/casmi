"""Versioned forward-v4 experiment, leaving the Phase-1 producer unchanged.

The new auxiliary objectives are gate-free, resolution-bin ranking surrogates on
processed measured support. They are not a complete censored-spectrum likelihood.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.config import apply_overrides
from casmi.forward.data import ITEMS
from casmi.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    ForwardConfig,
    ForwardModel,
)
from casmi.forward.train import TrainConfig
from casmi.spectra import LIB_INDEX, LIBS


@dataclass(frozen=True)
class V4Config:
    arm: str = "A"
    lib_dropout: float = 0.1
    background_eta: float = 0.02
    js_weight: float = 0.1
    unobserved_hurdle_weight: float = 0.1
    detection_threshold: float = 0.01
    hurdle_softness: float = 0.5
    grid_width: float = 0.01
    tail_sigma: float = 8.0
    target_rule: str = "gaussian_observed_v2"
    gate_initialization: str = "zero_global"
    freeze_measurement: bool = True

    def __post_init__(self):
        if self.arm not in "ABCD" or len(self.arm) != 1:
            raise ValueError("v4 arm must be A, B, C or D")
        if not 0 <= self.lib_dropout < 1 or not 0 < self.background_eta < 1:
            raise ValueError("invalid dropout/background probability")
        if min(self.js_weight, self.unobserved_hurdle_weight) < 0:
            raise ValueError("negative auxiliary weight")
        if min(self.detection_threshold, self.hurdle_softness, self.grid_width, self.tail_sigma) <= 0:
            raise ValueError("resolution/hurdle parameters must be positive")
        if self.gate_initialization != "zero_global" or not self.freeze_measurement:
            raise ValueError("this study qualifies zero-global initialization and frozen measurement only")
        if self.target_rule != "gaussian_observed_v2":
            raise ValueError("production v4 requires the version2 Gaussian observed-mass target")


def _safe_log(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.where(x > 0, x, torch.ones_like(x)))


def _js(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = (p + q) * 0.5
    return 0.5 * (p * (_safe_log(p) - _safe_log(m)) + q * (_safe_log(q) - _safe_log(m)))


def major_hurdle(p: torch.Tensor, threshold: float = 0.01, softness: float = 0.5) -> torch.Tensor:
    """Mass-weighted soft major-ion penalty, not an ion-count observation model."""
    return p * F.softplus((torch.log(p + 1e-12) - math.log(threshold)) / softness)


def stable_scatter_lse(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Empty/all-infinite groups have -inf outputs and zero, finite gradients."""
    shape = (size, *src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    maximum = torch.full(shape, -torch.inf, device=src.device, dtype=src.dtype)
    maximum = maximum.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    safe_maximum = torch.where(torch.isfinite(maximum), maximum, 0.0).detach()
    finite = torch.isfinite(src)
    difference = torch.where(finite, src - safe_maximum[index], 0.0)
    value = torch.where(finite, torch.exp(difference), 0.0)
    total = torch.zeros(shape, device=src.device, dtype=src.dtype).index_add(0, index, value)
    safe_total = torch.where(total > 0, total, 1.0)
    return torch.where(total > 0, torch.log(safe_total) + safe_maximum, -torch.inf)


def v4_likelihood(batch: dict, row_logits: torch.Tensor, t: torch.Tensor,
                  offset_ppm: torch.Tensor, log_sigma_ppm: torch.Tensor,
                  log_sigma_abs: torch.Tensor) -> dict:
    """The existing point-density CE with a common, gradient-safe no-item fix."""
    valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS, device=t.device)) & 1) == 1
    masked = row_logits.masked_fill(~valid, -torch.inf)
    row_has = torch.isfinite(masked).any(-1)
    row_lse = torch.logsumexp(torch.where(row_has[:, None], masked, 0.0), -1)
    row_lse = torch.where(row_has, row_lse, -torch.inf)
    row_spec = batch["row_spec"]
    normalizer = stable_scatter_lse(row_lse, row_spec, t.shape[0])
    has_signal = torch.isfinite(normalizer)
    normalizer = torch.where(has_signal, normalizer, 0.0)
    log_signal = masked - normalizer[row_spec, None]
    log_keep = torch.where(has_signal, F.logsigmoid(-t), -torch.inf)
    log_noise = torch.where(has_signal, F.logsigmoid(t), 0.0)
    log_item = log_signal + log_keep[row_spec, None]
    peak_spec, e_peak = batch["peak_spec"], batch["e_peak"]
    e_spec = peak_spec[e_peak]
    domain, mode = batch["domain_id"][e_spec], batch["mode"][e_spec]
    mz = batch["e_mz"]
    difference = batch["e_dmz"] - offset_ppm[domain, mode] * mz * 1e-6
    variance = (torch.exp(log_sigma_ppm[domain]) * mz * 1e-6).square() + torch.exp(log_sigma_abs).square()
    log_gaussian = -0.5 * difference.square() / variance - 0.5 * torch.log(2 * math.pi * variance)
    density = stable_scatter_lse(log_item.reshape(-1)[batch["e_item"]] + log_gaussian,
                                 e_peak, peak_spec.shape[0])
    noise_density = log_noise[peak_spec] - batch["log_range"][peak_spec]
    peak_ll = torch.logaddexp(density, noise_density)
    weight = batch["peak_w"]
    spec_ll = weight.new_zeros(t.shape[0]).index_add(0, peak_spec, weight * peak_ll)
    explained = weight.new_zeros(t.shape[0]).index_add(
        0, peak_spec, weight * torch.sigmoid(density - noise_density))
    return {"spec_ll": spec_ll, "explained": explained, "log_noise": log_noise,
            "log_item": log_item, "log_signal_item": log_signal, "has_signal": has_signal,
            "noise_gate": t.detach()}


def bin_objectives(batch: dict, log_signal_item: torch.Tensor, has_signal: torch.Tensor,
                   policy: V4Config) -> dict[str, torch.Tensor]:
    """Alias-invariant sparse-bin JS/hurdle and literal alias-sensitive diagnostics.

    Collation integrates a fixed-parent Gaussian into a common .01-Da grid and
    normalizes each finite-range, 8-sigma-truncated item kernel. Thus the sparse
    item probabilities sum to one. The target is the retained sqrt-weighted sum
    of Gaussian kernels centered on observed masses, using that same frozen
    measurement width and no extra offset. Every target tail bin is represented;
    bins absent from both distributions carry only eta*uniform target mass.

    The uniform no-item fallback also includes that tail for JS and conservation;
    unmatched concentration diagnostics cover represented trusted bins only. A
    spectrum without signal items has no item-allocation gradient to learn.
    """
    spec = batch["v4_bin_spec"].long()
    valid = batch["v4_bin_valid"]
    edge_valid = batch["v4_g_valid"]
    item = batch["v4_g_item"].long()
    dest = batch["v4_g_bin"].long()
    S = has_signal.shape[0]
    probability = torch.exp(log_signal_item).reshape(-1)
    edge_mass = probability[item] * batch["v4_g_prob"] * edge_valid
    predicted = probability.new_zeros(spec.shape[0]).index_add(0, dest, edge_mass)
    uniform = batch["v4_bin_width"] / torch.exp(batch["log_range"])[spec]
    uniform = torch.where(valid, uniform, 0.0)
    # A real spectrum without a valid item distribution has uniform signal support.
    predicted = torch.where(has_signal[spec], predicted, uniform)
    target = (1 - policy.background_eta) * batch["v4_bin_weight"] + policy.background_eta * uniform
    per_bin_js = torch.where(valid, _js(predicted, target), 0.0)
    js = predicted.new_zeros(S).index_add(0, spec, per_bin_js)
    per_bin_reverse_kl = torch.where(valid, predicted * (_safe_log(predicted) - _safe_log(target)), 0.0)
    reverse_kl = predicted.new_zeros(S).index_add(0, spec, per_bin_reverse_kl)
    missing_uniform = batch["v4_missing_uniform"]
    missing_p = torch.where(has_signal, torch.zeros_like(missing_uniform), missing_uniform)
    js = js + _js(missing_p, policy.background_eta * missing_uniform)
    reverse_kl = reverse_kl + missing_p * (_safe_log(missing_p)
                                          - _safe_log(policy.background_eta * missing_uniform))
    observed = valid & batch["v4_bin_observed"]
    observed_mass = predicted.new_zeros(S).index_add(0, spec, torch.where(observed, predicted, 0.0))
    penalize = valid & batch["v4_bin_penalize"]
    hurdle = predicted.new_zeros(S).index_add(
        0, spec, torch.where(penalize, major_hurdle(predicted, policy.detection_threshold,
                                                  policy.hurdle_softness), 0.0))
    unobserved = torch.where(penalize, predicted, 0.0)
    total = predicted.new_zeros(S).index_add(0, spec, unobserved)
    l2 = predicted.new_zeros(S).index_add(0, spec, unobserved.square())
    maximum = predicted.new_zeros(S).scatter_reduce(0, spec, unobserved, reduce="amax", include_self=True)
    # Requested raw-item diagnostics remain distinct and explicitly alias-sensitive.
    # Partial Gaussian support is used, rather than pretending every atom is a count.
    raw_fraction = probability.new_zeros(probability.shape).index_add(
        0, item, batch["v4_g_prob"] * edge_valid * penalize[dest])
    raw_mass = probability * raw_fraction
    item_spec = batch["row_spec"].long().repeat_interleave(ITEMS)
    raw_total = predicted.new_zeros(S).index_add(0, item_spec, raw_mass)
    raw_l2 = predicted.new_zeros(S).index_add(0, item_spec, raw_mass.square())
    raw_max = predicted.new_zeros(S).scatter_reduce(0, item_spec, raw_mass, reduce="amax", include_self=True)
    raw_hurdle = predicted.new_zeros(S).index_add(
        0, item_spec, major_hurdle(raw_mass, policy.detection_threshold, policy.hurdle_softness))
    mass = predicted.new_zeros(S).index_add(0, spec, torch.where(valid, predicted, 0.0)) + missing_p
    usable = batch["spec_valid"] & batch["v4_support_valid"]
    zero = lambda x: torch.where(usable, x, 0.0)  # noqa: E731
    return {"fp_penalty": zero(policy.js_weight * js + policy.unobserved_hurdle_weight * hurdle),
            "fp_js": zero(js), "fp_unobserved_hurdle": zero(hurdle),
            "fp_reverse_kl": zero(reverse_kl), "fp_observed_mass": zero(observed_mass),
            "fp_unmatched_total": zero(total), "fp_unmatched_l2": zero(l2),
            "fp_unmatched_max": zero(maximum), "raw_unmatched_total": zero(raw_total),
            "raw_unmatched_l2": zero(raw_l2),
            "raw_unmatched_max": zero(raw_max), "raw_unmatched_hurdle": zero(raw_hurdle),
            "fp_mass_error": zero((mass - 1).abs())}


class _DetachedOutput(nn.Module):
    """Parameter-sharing rank view: stop at encoder outputs, not fragment states."""
    def __init__(self, source: nn.Module):
        super().__init__()
        self.source = source

    def forward(self, *args, **kwargs):
        out = self.source(*args, **kwargs)
        return tuple(x.detach() for x in out) if isinstance(out, tuple) else out.detach()


class V4ForwardModel(ForwardModel):
    def __init__(self, cfg: ForwardConfig, policy: V4Config, seen_libraries):
        super().__init__(cfg)
        self.v4_cfg = policy
        if policy.arm != "A":
            self.noise_head[0] = nn.Linear(cfg.d_model, cfg.d_model)
        seen = torch.as_tensor(seen_libraries, dtype=torch.bool).clone()
        if seen.shape != (len(LIBS),):
            raise ValueError("seen_libraries must be a train-derived LIBS mask")
        seen[LIB_INDEX["unknown"]] = True
        self.register_buffer("lib_seen", seen)
        self._rank_branch = False
        for parameter in (self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs):
            parameter.requires_grad_(False)

    def rank_parameters(self) -> list[nn.Parameter]:
        allowed = ("pool_q.", "pool_v.", "bond_feat_emb.", "cut_mlp.", "formula_lin.", "cuts_emb.",
                   "frag_mlp.", "frag_proj.", "frag_set.", "film.", "item_hidden.", "item_out.",
                   "fragment_key.", "fragment_query.")
        return [p for name, p in self.named_parameters() if p.requires_grad and name.startswith(allowed)]

    def rank_view(self) -> V4ForwardModel:
        """A separate compile target sharing trainable fragment/head parameters.

        The molecule encoder's atom/global outputs and condition output detach;
        fragment pooling, MLP, projection/set blocks, FiLM and items stay trainable.
        Do not checkpoint this view: the owning generative model holds the weights.
        """
        view = copy.copy(self)
        view._modules = self._modules.copy()
        view.mol = _DetachedOutput(self.mol)
        view.cond = _DetachedOutput(self.cond)
        view.noise_head = _DetachedOutput(self.noise_head)
        view._rank_branch = True
        return view

    def _forward_tensor(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        lib = batch["lib_id"]
        lib = torch.where(self.lib_seen[lib], lib, LIB_INDEX["unknown"])
        if self.training and self.v4_cfg.lib_dropout:
            if "library_drop" not in batch:
                raise ValueError("v4 training requires one explicit group-shared library_drop mask")
            lib = torch.where(batch["library_drop"], LIB_INDEX["unknown"], lib)
        batch = batch | {"lib_id": lib}
        frag, glob = self.fragment_states(batch)
        cond = self.cond(batch["adduct_id"], lib, batch["domain_id"], batch["mode"], batch["ce"], batch["precursor_mz"])
        row_spec = batch["row_spec"]
        pair_spec = row_spec[batch["pair_row"]]
        gamma, beta = self.film(cond).chunk(2, -1)
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            projected = self.fragment_context(projected, batch, glob)
        hidden = self.item_hidden(projected[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec])
        with torch.autocast(hidden.device.type, enabled=False):
            raw_logits = self.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        row_logits = stable_scatter_lse(logits, batch["pair_row"], row_spec.shape[0])
        gate_input = torch.cat([glob[batch["spec_mol"]], cond], -1) if self.v4_cfg.arm == "A" else cond
        raw = self.noise_head(gate_input).float().squeeze(-1)
        t = NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)
        out = v4_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs)
        out["logit_absmax"] = raw_logits.detach().abs().amax()
        if "v4_g_item" in batch and not self._rank_branch:
            out |= bin_objectives(batch, out["log_signal_item"], out["has_signal"], self.v4_cfg)
        else:
            out |= {name: torch.zeros_like(t) for name in ("fp_penalty", "fp_js", "fp_unobserved_hurdle")}
        return out


def parent_train_config(config: dict) -> TrainConfig:
    """Explicit historical config migration, rather than silent unknown options."""
    known = {f.name for f in fields(TrainConfig)}
    historical_defaults = {"boost_lib": "", "boost": 1}
    for key in set(config) - known - {"shape"}:
        if key not in historical_defaults or config[key] != historical_defaults[key]:
            raise ValueError(f"unsupported parent training option {key}={config[key]!r}")
    result = TrainConfig()
    apply_overrides(result, {k: v for k, v in config.items() if k in known})
    result.model = ForwardConfig(**config["model"])
    if result.architecture != "graph":
        raise ValueError("v4 starts from the qualified graph/fragment-set parent")
    return result


def frozen_calibration(state: dict) -> dict[str, np.ndarray]:
    return {name: state["model"][name].detach().cpu().numpy().copy()
            for name in ("offset_ppm", "log_sigma_ppm", "log_sigma_abs")}


def load_warmstart(parent: Path, arm: str, seen_libraries, device: torch.device | str = "cuda",
                   *, policy: V4Config | None = None) -> tuple[V4ForwardModel, TrainConfig]:
    """Strict EMA weight migration; optimizers/EMA schedule are deliberately fresh."""
    state = torch.load(parent, map_location="cpu", weights_only=False)
    if state.get("weights") != "ema":
        raise ValueError("the declared v4 parent must explicitly record EMA weights")
    train_cfg = parent_train_config(state["config"])
    policy = policy or V4Config(arm=arm)
    if policy.arm != arm:
        raise ValueError("arm and v4 policy disagree")
    model = V4ForwardModel(train_cfg.model, policy, seen_libraries)
    weights = dict(state["model"])
    if arm != "A":
        original = weights["noise_head.0.weight"]
        if original.shape[1] != 2 * train_cfg.model.d_model:
            raise ValueError("parent noise gate is not glob+condition")
        weights["noise_head.0.weight"] = original[:, train_cfg.model.d_model:].clone()
    weights["lib_seen"] = model.lib_seen
    model.load_state_dict(weights, strict=True)
    model.parent_metadata = {"path": str(parent), "step": state.get("step"), "weights": state["weights"],
                             "split_binding": state.get("split_binding"), "policy": asdict(policy)}
    return model.to(device), train_cfg


def load_v4_checkpoint(path: Path, device: torch.device | str = "cuda") -> tuple[V4ForwardModel, TrainConfig]:
    """Load an explicit v4 checkpoint for inference, without replaying initialization."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("version") != 4:
        raise ValueError("expected a version4 checkpoint")
    train_cfg = parent_train_config(state["parent_config"])
    policy = V4Config(**state["v4_policy"])
    weights = state["model"]
    model = V4ForwardModel(train_cfg.model, policy, weights["lib_seen"])
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), train_cfg
