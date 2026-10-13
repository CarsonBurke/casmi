"""Frozen candidate-conditioned acquisition readouts, with like-input interaction controls.

Inputs are static padded (candidate, acquisition, feature) tensors. The first three features
are retrieval, cross and joint logits; the remaining columns are frozen cross states and
acquisition metadata. No acquisition position embeddings are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from casmi.transformer import TransformerBlock


@dataclass(frozen=True)
class AcquisitionConfig:
    input_dim: int
    width: int = 128
    heads: int = 4
    layers: int = 2
    ffn_mult: int = 4
    dropout: float = 0.0
    # Two 128-wide transformer blocks have 396800 parameters; this expansion
    # makes the independent MLP control comparable, including its readout.
    independent_expansion: int = 12


def masked_mean_max(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Finite empty-set behavior; invalid values (even NaNs) cannot enter reductions."""
    keep = valid[..., None]
    mean = torch.where(keep, x, 0).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    maximum = torch.where(keep, x, -torch.inf).amax(1)
    maximum = torch.where(valid.any(1, keepdim=True), maximum, 0)
    return torch.cat((mean, maximum), -1)


class AcquisitionReadout(nn.Module):
    """Two set-interaction blocks and a learned query token, or matched controls.

    All arms receive the identical frozen standardized feature tensor. `scalar` deliberately
    uses only its first three columns; `independent` uses every column without interactions
    until its symmetric hidden-state reduction. Empty groups produce zero scores.
    """
    def __init__(self, cfg: AcquisitionConfig, arm: str = "set"):
        super().__init__()
        if arm not in {"set", "independent", "scalar"}:
            raise ValueError(f"unknown acquisition readout arm: {arm}")
        if cfg.input_dim < 3 or cfg.width % cfg.heads:
            raise ValueError("need three scalar columns and width divisible by heads")
        self.cfg, self.arm = cfg, arm
        if arm == "scalar":
            self.output = nn.Sequential(nn.Linear(6, cfg.width), nn.GELU(), nn.Linear(cfg.width, 1))
        else:
            self.input = nn.Linear(cfg.input_dim, cfg.width)
            if arm == "set":
                self.query = nn.Parameter(torch.zeros(1, 1, cfg.width))
                self.blocks = nn.ModuleList(TransformerBlock(
                    cfg.width, cfg.heads, cfg.ffn_mult, cfg.dropout, zero_init=False)
                    for _ in range(cfg.layers))
                self.output = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, 1))
            else:
                self.independent = nn.Sequential(
                    nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.independent_expansion * cfg.width),
                    nn.GELU(), nn.Linear(cfg.independent_expansion * cfg.width, cfg.width))
                self.output = nn.Sequential(nn.LayerNorm(2 * cfg.width),
                    nn.Linear(2 * cfg.width, cfg.width), nn.GELU(), nn.Linear(cfg.width, 1))

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # Sanitize padding before projection: NaN padding must not poison parameter gradients.
        clean = torch.where(valid[..., None], features, 0)
        if self.arm == "scalar":
            hidden = self.output[:-1](masked_mean_max(clean[..., :3], valid))
            with torch.autocast(features.device.type, enabled=False):
                score = self.output[-1](hidden.float()).squeeze(-1)
        else:
            x = self.input(clean)
            if self.arm == "independent":
                hidden = self.output[:-1](masked_mean_max(self.independent(x), valid))
                with torch.autocast(features.device.type, enabled=False):
                    score = self.output[-1](hidden.float()).squeeze(-1)
            else:
                x = torch.cat((self.query.expand(x.shape[0], -1, -1), x), 1)
                mask = torch.cat((torch.ones_like(valid[:, :1]), valid), 1)[:, None, None, :]
                for block in self.blocks:
                    x = block(x, mask)
                with torch.autocast(features.device.type, enabled=False):
                    score = self.output(x[:, 0].float()).squeeze(-1)
        return torch.where(valid.any(1), score.float(), 0)


def shared_initialization(models: dict[str, AcquisitionReadout]) -> None:
    """Transfer the shared feature projection explicitly between the two like-input arms."""
    models["independent"].input.load_state_dict(models["set"].input.state_dict())
