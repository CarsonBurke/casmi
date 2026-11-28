"""Conditional rectified flow in the frozen molecular autoencoder's atom slots."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.generator import _ATOMIC, _AtomBlock


class FlowCondition(NamedTuple):
    """Projected per-atom formula and spectral evidence, shared by all draws and steps."""

    slots: torch.Tensor
    atom_valid: torch.Tensor


class LatentFlow(nn.Module):
    """Transport masked Gaussian atoms into the frozen graph decoder's latent space.

    The caller supplies the shared SpecAnalogTrunk state for the desired evidence.
    Trunk states built with and without signed analogs train the two spectral
    conditions. A missing or disabled state gives the formula-only condition.
    """

    def __init__(self, *, spec_dim: int = 256, latent_dim: int = 32, width: int = 192,
                 layers: int = 8, heads: int = 6, max_atoms: int = 96):
        super().__init__()
        if min(spec_dim, latent_dim, width, layers, heads, max_atoms) < 1 or width % heads:
            raise ValueError("flow dimensions must be positive and width divisible by heads")
        self.width = width
        self.latent_dim = latent_dim
        self.max_atoms = max_atoms
        self.heads = heads
        self.atom = nn.Embedding(max(_ATOMIC) + 1, width, padding_idx=0)
        self.position = nn.Embedding(max_atoms, width)
        self.formula = nn.Linear(len(ELEMENTS), width)
        self.query_evidence = nn.Linear(spec_dim, width)
        self.peak_evidence = nn.Linear(spec_dim, 2 * width)
        self.shift_evidence = nn.Linear(4, 2 * width, bias=False)
        self.atom_query = nn.Linear(width, width)
        self.peak_out = nn.Linear(width, width, bias=False)
        self.latent_in = nn.Linear(latent_dim, width)
        self.register_buffer("time_frequencies", math.pi * 64 ** torch.linspace(0, 1, 16))
        self.time_in = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_AtomBlock(width, heads) for _ in range(layers))
        self.velocity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def condition(
        self, elements: torch.Tensor, formulas: torch.Tensor, spec: SpecAnalogState | None = None,
        spectrum_valid: torch.Tensor | None = None,
    ) -> FlowCondition:
        """Pool shared trunk evidence into the formula slots once per query."""
        b, n = elements.shape
        if n > self.max_atoms:
            raise ValueError("formula atom count exceeds decoder slot capacity")
        atom_valid = elements != 0
        slots = self.atom(elements) + self.position.weight[:n] + self.formula(formulas.float().asinh())[:, None]
        if spec is not None:
            if spectrum_valid is None:
                spectrum_valid = torch.ones((b,), dtype=torch.bool, device=elements.device)
            query_ev = self.query_evidence(spec.h_query.masked_fill(~spectrum_valid[:, None], 0))
            slots = slots + query_ev.masked_fill(~spectrum_valid[:, None], 0)[:, None]
            if spec.h_peak.shape[1]:
                peak_valid = spec.peak_valid & spectrum_valid[:, None]
                peak = self.peak_evidence(spec.h_peak.masked_fill(~peak_valid[..., None], 0))
                shift = self.shift_evidence(spec.peak_shift_ev.masked_fill(~peak_valid[..., None], 0))
                key, value = (peak + shift).chunk(2, dim=-1)
                d = self.width // self.heads
                p = key.shape[1]
                q = self.atom_query(slots).reshape(b, n, self.heads, d).transpose(1, 2)
                key = key.reshape(b, p, self.heads, d).transpose(1, 2)
                value = value.reshape(b, p, self.heads, d).transpose(1, 2)
                pooled = F.scaled_dot_product_attention(q, key, value, attn_mask=peak_valid[:, None, None])
                slots = slots + self.peak_out(pooled.transpose(1, 2).reshape(b, n, self.width))
        return FlowCondition(slots.masked_fill(~atom_valid[..., None], 0), atom_valid)

    def forward(self, latent: torch.Tensor, time: torch.Tensor, condition: FlowCondition) -> torch.Tensor:
        """Evaluate the velocity at the per-query time in [0, 1]."""
        mask = condition.atom_valid
        phase = time.float()[:, None] * self.time_frequencies
        time_embedding = self.time_in(torch.cat((phase.sin(), phase.cos()), dim=-1))
        atoms = condition.slots + self.latent_in(latent.masked_fill(~mask[..., None], 0)) + time_embedding[:, None]
        for block in self.blocks:
            atoms = block(atoms, mask)
        return self.velocity(atoms).masked_fill(~mask[..., None], 0)

    @staticmethod
    def _loss(predicted: torch.Tensor, target: torch.Tensor, condition: FlowCondition) -> torch.Tensor:
        error = (predicted.float() - target.detach().float()).masked_fill(~condition.atom_valid[..., None], 0)
        squared = error.square().mean(-1)
        return (squared.sum(-1) / condition.atom_valid.sum(-1).clamp_min(1)).mean()

    def objective(
        self, target: torch.Tensor, noise: torch.Tensor, time: torch.Tensor, condition: FlowCondition,
    ) -> torch.Tensor:
        """Match velocity along the time-parameterized noise-to-target segment."""
        target = target.detach().float()
        noise = noise.float()
        interpolant = torch.lerp(noise, target, time.float()[:, None, None])
        return self._loss(self(interpolant, time, condition), target - noise, condition)

    def distill_objective(
        self, noise: torch.Tensor, teacher_endpoint: torch.Tensor, condition: FlowCondition,
    ) -> torch.Tensor:
        """Train one initial velocity evaluation to land at a frozen teacher endpoint."""
        time = noise.new_zeros(noise.shape[0])
        return self._loss(noise.float() + self(noise, time, condition).float(), teacher_endpoint, condition)

    @torch.no_grad()
    def integrate(self, noise: torch.Tensor, condition: FlowCondition, *, steps: int = 4) -> torch.Tensor:
        """Integrate a fixed-budget Euler trajectory, evaluating the field once per step."""
        if steps < 1:
            raise ValueError("flow steps must be positive")
        latent = noise.float().masked_fill(~condition.atom_valid[..., None], 0)
        for step in range(steps):
            time = latent.new_full((latent.shape[0],), step / steps)
            latent = latent + self(latent, time, condition).float() / steps
        return latent

    @torch.no_grad()
    def sample(
        self, condition: FlowCondition, *, draws: int = 48, steps: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Batch all draws together, returning (B, draws, A, latent_dim) in draw order."""
        if draws < 1:
            raise ValueError("flow draw count must be positive")
        b, n, _ = condition.slots.shape
        repeated = FlowCondition(condition.slots.repeat_interleave(draws, dim=0),
                                 condition.atom_valid.repeat_interleave(draws, dim=0))
        noise = torch.randn(b * draws, n, self.latent_dim, device=condition.slots.device, generator=generator)
        return self.integrate(noise, repeated, steps=steps).reshape(b, draws, n, self.latent_dim)
