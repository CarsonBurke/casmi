"""Measured-conditioning directional proposals; not independent spectral evidence.

An untrained prototype: a normalized power-spherical mixture predicts molecular
embedding uncertainty from measured embeddings and declared auxiliary features.
Its analytic normalizer avoids high-dimensional Bessel-function approximations.
No decoder, training population, or calibration claim is supplied by this module.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _density_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def power_spherical_log_prob(value: torch.Tensor, mode: torch.Tensor,
                             concentration: torch.Tensor) -> torch.Tensor:
    """Surface-area density on S^(d-1); value/mode must be unit vectors.

    Leading axes broadcast. concentration is nonnegative, with no final vector
    axis. The dot-product clamp repairs floating-point unit-sphere roundoff only.
    """
    if value.shape[-1] != mode.shape[-1] or mode.shape[-1] < 2:
        raise ValueError('matching vector dimensions >= 2 are required')
    dtype = _density_dtype(mode)
    with torch.autocast(mode.device.type, enabled=False):
        value, mode, k = value.to(dtype), mode.to(dtype), concentration.to(dtype)
        beta = (mode.shape[-1] - 1) / 2
        alpha = k + beta
        log_normalizer = (torch.lgamma(alpha + beta) - torch.lgamma(alpha)
                          - (alpha + beta) * math.log(2) - beta * math.log(math.pi))
        dot = (value * mode).sum(-1).clamp(-1, 1)
        return log_normalizer + torch.xlogy(k, 1 + dot)


def sample_power_spherical(mode: torch.Tensor, concentration: torch.Tensor,
                           sample_shape: torch.Size | tuple[int, ...] = ()) -> torch.Tensor:
    """Exact component samples using ambient Torch RNG; no model execution.

    t = 2*Beta(k+(d-1)/2, (d-1)/2)-1. A Householder reflection
    transports the north-pole samples to mode. At the north pole itself the
    identity transform is used. Samples are FP32 (FP64 for FP64 inputs).
    """
    if mode.shape[-1] < 2:
        raise ValueError('vector dimension >= 2 is required')
    dtype = _density_dtype(mode)
    mode, k = mode.to(dtype), concentration.to(dtype)
    batch_shape = torch.broadcast_shapes(mode.shape[:-1], k.shape)
    mode, k = mode.expand(*batch_shape, mode.shape[-1]), k.expand(batch_shape)
    beta = torch.full_like(k, (mode.shape[-1] - 1) / 2)
    t = 2 * torch.distributions.Beta(k + beta, beta).sample(sample_shape) - 1
    tangent = torch.randn(*t.shape, mode.shape[-1] - 1, dtype=dtype, device=mode.device)
    tangent = F.normalize(tangent, dim=-1)
    north_samples = torch.cat([t[..., None], (1 - t.square()).clamp_min(0).sqrt()[..., None] * tangent], -1)
    north = torch.zeros_like(mode)
    north[..., 0] = 1
    difference = north - mode
    direction = F.normalize(difference, dim=-1)
    return north_samples - 2 * (north_samples * direction).sum(-1, keepdim=True) * direction


def decoder_log_marginal(component_log_likelihood: torch.Tensor,
                         log_weights: torch.Tensor) -> torch.Tensor:
    """Log weighted marginal over the last axis, normalizing supplied log weights.

    Use equal weights for Monte Carlo latent draws; component weights require
    within-component integrated decoder likelihoods. Individual mode likelihoods
    are not exact within-component integrals. This helper does not estimate
    molecule probability from maximum SMILES probability.
    """
    if component_log_likelihood.shape[-1] != log_weights.shape[-1]:
        raise ValueError('likelihood and weight component axes must match')
    dtype = _density_dtype(component_log_likelihood)
    with torch.autocast(component_log_likelihood.device.type, enabled=False):
        return torch.logsumexp(component_log_likelihood.to(dtype)
                               + F.log_softmax(log_weights.to(dtype), -1), -1)


@dataclass(frozen=True)
class DirectionalMixture:
    """Batch x component mixture. Modes are unit vectors; k is nonnegative."""
    modes: torch.Tensor
    concentration: torch.Tensor
    logits: torch.Tensor

    def __post_init__(self):
        if self.modes.ndim != 3 or self.modes.shape[-1] < 2:
            raise ValueError('modes must be batch x component x dimension, dimension >= 2')
        if self.concentration.shape != self.modes.shape[:2] or self.logits.shape != self.modes.shape[:2]:
            raise ValueError('concentrations and logits must match batch x component axes')

    def _parameters_for(self, value: torch.Tensor):
        """Insert independent sample axes between batch and component dimensions."""
        if value.ndim < 2 or value.shape[0] != self.modes.shape[0] or value.shape[-1] != self.modes.shape[-1]:
            raise ValueError('values must be batch x optional sample axes x embedding dimension')
        shape = (self.modes.shape[0], *(1 for _ in value.shape[1:-1]), self.modes.shape[1])
        return self.modes.reshape(*shape, self.modes.shape[-1]), self.concentration.reshape(shape), self.logits.reshape(shape)

    def component_log_prob(self, value: torch.Tensor) -> torch.Tensor:
        modes, concentration, _ = self._parameters_for(value)
        return power_spherical_log_prob(value.unsqueeze(-2), modes, concentration)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        _, _, logits = self._parameters_for(value)
        return decoder_log_marginal(self.component_log_prob(value), logits)

    def nll(self, observed_molecular_embedding: torch.Tensor) -> torch.Tensor:
        """Per-example proper observed-latent negative log density."""
        return -self.log_prob(observed_molecular_embedding)

    def responsibilities(self, value: torch.Tensor) -> torch.Tensor:
        _, _, logits = self._parameters_for(value)
        return F.softmax(self.component_log_prob(value)
                         + F.log_softmax(logits.to(_density_dtype(self.modes)), -1), -1)

    def sample(self, draws: int) -> torch.Tensor:
        """Return batch x draws x embedding proposals, with replacement."""
        if draws < 1 or self.modes.ndim != 3:
            raise ValueError('positive draws and batch x component x dimension modes required')
        indices = torch.multinomial(F.softmax(self.logits.float(), -1), draws, replacement=True)
        modes = self.modes.gather(1, indices[..., None].expand(-1, -1, self.modes.shape[-1]))
        k = self.concentration.gather(1, indices)
        return sample_power_spherical(modes, k)


@dataclass(frozen=True)
class PosteriorConfig:
    embedding_dim: int = 512
    formula_features: int = 0
    acquisition_features: int = 0
    hidden_dim: int = 512
    components: int = 8
    initial_mean_cosine: float = .6

    def __post_init__(self):
        if self.embedding_dim < 2 or self.hidden_dim < 1 or self.components < 1:
            raise ValueError('invalid posterior dimensions')
        if self.formula_features < 0 or self.acquisition_features < 0:
            raise ValueError('feature counts must be nonnegative')
        if not 0 < self.initial_mean_cosine < 1:
            raise ValueError('initial mean cosine must lie strictly between zero and one')


class MolecularEmbeddingPosterior(nn.Module):
    """GPU-only proposal model, anchored by observed molecular-embedding NLL.

    Formula/acquisition feature definitions belong to the frozen data protocol.
    Missing acquisition values are zeroed and accompanied by per-feature masks;
    missingness must not silently become a physical zero. Measured embeddings are
    unit normalized upstream. Output mode directions are learned residuals to
    measured directions; this is not geometric transport of donor residuals.
    """
    def __init__(self, config: PosteriorConfig):
        super().__init__()
        self.config = config
        inputs = config.embedding_dim + config.formula_features + 2 * config.acquisition_features
        self.encoder = nn.Sequential(nn.Linear(inputs, config.hidden_dim), nn.SiLU(),
                                     nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU())
        self.mode_head = nn.Linear(config.hidden_dim, config.components * config.embedding_dim)
        self.concentration_head = nn.Linear(config.hidden_dim, config.components)
        self.weight_head = nn.Linear(config.hidden_dim, config.components)
        # Dimension-aware residual initialization starts near the measured direction
        # while preserving distinct component parameters; it is not calibration.
        nn.init.normal_(self.mode_head.weight, std=1 / math.sqrt(config.hidden_dim * config.embedding_dim))
        nn.init.zeros_(self.mode_head.bias)
        k = config.initial_mean_cosine * (config.embedding_dim - 1) / (1 - config.initial_mean_cosine)
        nn.init.zeros_(self.concentration_head.weight)
        nn.init.constant_(self.concentration_head.bias, k + math.log(-math.expm1(-k)))
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)

    def forward(self, measured_embedding: torch.Tensor, formula: torch.Tensor | None = None,
                acquisition: torch.Tensor | None = None,
                acquisition_mask: torch.Tensor | None = None) -> DirectionalMixture:
        if measured_embedding.device.type != 'cuda':
            raise ValueError('posterior model execution requires queued CUDA')
        c = self.config
        if measured_embedding.ndim != 2 or measured_embedding.shape[-1] != c.embedding_dim:
            raise ValueError('measured embeddings must be batch x embedding_dim')
        batch = measured_embedding.shape[0]
        parts = [measured_embedding]
        if c.formula_features:
            if formula is None or formula.shape != (batch, c.formula_features):
                raise ValueError('declared formula features are required')
            parts.append(formula)
        elif formula is not None:
            raise ValueError('formula features were not declared')
        if c.acquisition_features:
            shape = (batch, c.acquisition_features)
            if acquisition is None or acquisition_mask is None or acquisition.shape != shape or acquisition_mask.shape != shape:
                raise ValueError('declared acquisition features and masks are required')
            parts.extend([torch.where(acquisition_mask.bool(), acquisition, 0), acquisition_mask.float()])
        elif acquisition is not None or acquisition_mask is not None:
            raise ValueError('acquisition features were not declared')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.encoder(torch.cat(parts, -1))
            offsets = self.mode_head(hidden)
            raw_concentration = self.concentration_head(hidden)
            raw_logits = self.weight_head(hidden)
        with torch.autocast(measured_embedding.device.type, enabled=False):
            modes = F.normalize(measured_embedding.float()[:, None]
                                + offsets.float().view(batch, c.components, c.embedding_dim), dim=-1)
            k = F.softplus(raw_concentration.float())
            logits = raw_logits.float()
        return DirectionalMixture(modes, k, logits)
