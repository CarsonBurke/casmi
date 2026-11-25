"""Subformula attention and formula-residual fingerprint prediction."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS


class Evidence(NamedTuple):
    formula: torch.Tensor       # (B, E), proposed exact neutral formula
    fragment: torch.Tensor      # (B, P, E), neutral formula of an annotated product
    annotated: torch.Tensor     # (B, P), product formula exists
    mz: torch.Tensor            # (B, P), measured ion m/z
    precursor: torch.Tensor     # (B, P), measured precursor m/z for that scan
    weight: torch.Tensor        # (B, P), sqrt(intensity / scan base peak)
    ce: torch.Tensor            # (B, P), physical collision energy (zero when absent)
    adduct: torch.Tensor        # (B, P), acquisition adduct ID, -1 if unknown
    valid: torch.Tensor         # (B, P), peak is real and retained by augmentation


class FingerprintLaw(NamedTuple):
    prior: torch.Tensor
    residual: torch.Tensor
    contrast: torch.Tensor


def phase_features(phase: torch.Tensor, support: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Factorize the signed relative composition bias for Q/K attention.

    Phase has shape (B, heads, tokens, bands). Each wave contributes
    a*cos(phase_i-phase_j) + b*sin(phase_i-phase_j), with weights shaped
    (heads, bands, 2). Missing formula annotations contribute zero bias.
    """
    use = support[:, None, :, None]
    x = phase.cos() * use
    y = phase.sin() * use
    a = weights[:, None, :, 0]
    b = weights[:, None, :, 1]
    return torch.cat((a * x + b * y, a * y - b * x), -1), torch.cat((x, y), -1)


class FormulaAttention(nn.Module):
    """Attention with a relative product-formula bias and no pair tensor."""

    def __init__(self, width: int, heads: int, bands: int):
        super().__init__()
        self.heads = heads
        self.head = width // heads
        self.bands = bands
        self.projection = nn.Linear(width, 3 * width)
        self.phase = nn.Linear(len(ELEMENTS), heads * bands, bias=False)
        self.waves = nn.Parameter(torch.full((heads, bands, 2), 0.05))
        self.out = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, composition: torch.Tensor, annotated: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        b, t, width = x.shape
        qkv = self.projection(x).reshape(b, t, 3, self.heads, self.head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        phase = self.phase(composition / 32).reshape(b, t, self.heads, self.bands).transpose(1, 2)
        a, c = phase_features(phase.float(), annotated, self.waves.float())
        scale = self.head ** 0.5
        q = torch.cat((q, (a * scale).to(q.dtype)), dim=-1)
        k = torch.cat((k, c.to(k.dtype)), dim=-1)
        v = F.pad(v, (0, 2 * self.bands))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :], scale=1 / scale)
        return self.out(attended[..., :self.head].transpose(1, 2).reshape(b, t, width))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, bands: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = FormulaAttention(width, heads, bands)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))

    def forward(self, x: torch.Tensor, composition: torch.Tensor,
                annotated: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), composition, annotated, valid)
        return x + self.mlp(self.mlp_norm(x))


class Spec2FP(nn.Module):
    """Predict a formula-only bit prior and spectral logit correction."""

    def __init__(self, bits: int, adducts: int, width: int = 256, heads: int = 8, depth: int = 4,
                 bands: int = 16, contrast: int = 64):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("hidden width must divide into whole attention heads")
        count = len(ELEMENTS)
        self.formula = nn.Sequential(nn.Linear(count, width), nn.GELU(), nn.Linear(width, width))
        self.products = nn.Linear(2 * count, width, bias=False)
        self.peak = nn.Linear(4 + 2 * bands, width)
        self.adduct = nn.Embedding(adducts + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads, bands) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.prior = nn.Linear(width, bits)
        self.delta = nn.Linear(width, bits)
        self.contrast_query = nn.Linear(width, contrast)
        self.fingerprint = nn.Linear(bits, contrast, bias=False)
        self.register_buffer("frequencies", 2 * torch.pi / torch.logspace(-2.5, 3, bands), persistent=False)

    def forward(self, spectrum: Evidence) -> FingerprintLaw:
        formula = spectrum.formula.float()
        fragment = spectrum.fragment.float()
        annotated = spectrum.valid & spectrum.annotated
        product_loss = torch.cat((fragment, formula[:, None] - fragment), dim=-1) / 32
        products = self.products(product_loss) * annotated[..., None]
        mz = spectrum.mz.float()
        phase = mz[..., None] * self.frequencies
        physical = torch.stack((mz / 1000, (spectrum.precursor - mz) / 1000,
                                spectrum.weight.float(), spectrum.ce.float() / 100), -1)
        x = self.peak(torch.cat((physical, phase.cos(), phase.sin()), dim=-1))
        x = x + products + self.adduct(spectrum.adduct.long() + 1)
        formula_state = self.formula(formula / 32)
        x = torch.cat((formula_state[:, None], x), dim=1)
        composition = torch.cat((formula[:, None], fragment), dim=1)
        # The formula token can receive attention for an empty spectrum.
        valid = F.pad(spectrum.valid, (1, 0), value=True)
        annotated = F.pad(annotated, (1, 0), value=False)
        for layer in self.blocks:
            x = layer(x, composition, annotated, valid)
        state = self.norm(x[:, 0])
        present = spectrum.valid.any(-1, keepdim=True)
        return FingerprintLaw(self.prior(formula_state), self.delta(state) * present,
                              F.normalize(self.contrast_query(state), dim=-1) * present)

    def candidate_latent(self, fingerprints: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fingerprint(fingerprints.to(self.fingerprint.weight.dtype)), dim=-1)
