"""A conditional energy for complete menus of molecular graphs.

Atoms carry four nested neighborhoods. Learned summaries of a scan set assign
mass to these neighborhoods at a common atom or to an uninformative background.
Pair evidence is the log ratio of sharing a site to explaining two summaries
independently. The search projection provides the unary energy of each graph.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import rel_pool

VOCAB = 16384
CHANNELS = 16
HIDDEN = 128
INTERVENTIONS = ("none", "sites", "scans")
RADII = ((1, 1023), (1024, 3072), (4096, 6144), (10240, 6144))


def _mix(x: Tensor) -> Tensor:
    # int32 overflow is the desired ring arithmetic. Zero-fill the shift.
    x = (x ^ ((x >> 16) & 65535)) * 0x45D9F3B
    x = (x ^ ((x >> 16) & 65535)) * 0x45D9F3B
    return x ^ ((x >> 16) & 65535)


def rooted(sites: Tensor) -> Tensor:
    """Bond-aware color refinement. Never include atom order or a global graph ID.

    Hash only the emitted codes into disjoint learned dictionaries. Keep the
    wider colors for propagation so a vocabulary collision need not cascade.
    """
    if sites.dtype != torch.uint8 or sites.shape[-1] != 8 or not 0 < sites.size(-2) <= 63:
        raise ValueError("expected packed uint8 sites [...,S,8]")
    graph = sites.reshape(-1, sites.size(-2), 8).int()
    live = graph[..., 0] != 0
    color = _mix(graph[..., 0] + (graph[..., 1] << 8) + (graph[..., 2] << 16) + (graph[..., 3] << 24))
    edge = graph[..., 4:]
    dst = (edge & 63).flatten(1).long()
    bond = ((edge >> 6) + 1) * 0x1E35A7BD
    out = []
    for radius, (offset, width) in enumerate(RADII):
        if radius:
            other = F.pad(color, (1, 0)).gather(1, dst).view_as(edge)
            message = _mix(other ^ bond).masked_fill(edge == 0, 0).sum(-1, dtype=torch.int32)
            color = _mix((color * 0x45D9F3B) ^ message)
        out.append((color.remainder(width) + offset).masked_fill(~live, 0).short())
    return torch.stack(out, -1).view(*sites.shape[:-1], len(RADII))


def _rotate(values: Tensor, valid: Tensor, shift: Tensor) -> Tensor:
    """Rotate each row's live entries independently, regardless of holes in padding."""
    ordinal = valid.long().cumsum(-1) - 1
    slots = (~valid).int().argsort(dim=-1, stable=True)
    count = valid.long().sum(-1, keepdim=True).clamp_min(1)
    src = slots.gather(-1, (ordinal + shift) % count)
    return torch.where(valid, values.gather(-1, src), values)


def misalign_sites(codes: Tensor) -> Tensor:
    """Preserve every radius histogram and break the correspondence between radii."""
    valid = codes[..., 0] > 0
    return torch.stack((codes[..., 0], *(_rotate(codes[..., d], valid, d) for d in range(1, 4))), -1)


def misalign_scans(ions: Tensor, valid: Tensor) -> Tensor:
    """Move the joint (scan ID, CE) tuple to another ion. Keep every mass-loss pair."""
    shift = valid.sum(-1, keepdim=True) // 2
    other = ions.clone()
    for j in (5, 8, 10, 11, 12, 13, 14, 15):
        other[..., j] = _rotate(ions[..., j], valid, shift)
    return other


class IonEncoder(nn.Module):
    """Observed ions communicate within their own scan, then compete for summary slots."""

    def __init__(self):
        super().__init__()
        # Resolve coarse scale, mass defects and sub-centidalton differences.
        self.register_buffer("freq", torch.exp2(torch.arange(-8, 8).float()))
        self.chemical = nn.Embedding(4096, 32)
        self.adduct = nn.Embedding(22, 16)
        self.input = nn.Sequential(nn.Linear(192, HIDDEN), nn.SiLU(), nn.LayerNorm(HIDDEN))
        self.within = nn.Linear(HIDDEN, HIDDEN * 3, bias=False)
        self.after = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.LayerNorm(HIDDEN))
        self.slot = nn.Parameter(torch.randn(CHANNELS, HIDDEN))
        self.read = nn.Linear(HIDDEN, HIDDEN * 2, bias=False)
        self.combine = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.LayerNorm(HIDDEN))

    def describe(self, ions: Tensor) -> Tensor:
        mz, loss, pmz, fraction, power, _, adduct, polarity, nce, nscan = ions[..., :10].unbind(-1)
        # Reduce modulo a cycle before multiplication by tau to preserve a few mDa at high mass.
        phase = (ions[..., :3, None] * self.freq).remainder(1.0).flatten(-2) * math.tau
        real = torch.stack(
            (
                mz / 500,
                loss / 500,
                pmz / 500,
                mz / pmz.clamp_min(1),
                fraction.sqrt(),
                fraction.log1p(),
                power.log1p() / 10,
                polarity,
                nce / 3,
                nscan.log1p(),
            ),
            -1,
        )
        # Integer cells supplement the continuous path and can learn recurring ions.
        cells = self.chemical(
            ions[..., :2].round().long().remainder(2048) + torch.arange(2, device=ions.device) * 2048
        )
        return torch.cat(
            (
                phase.sin(),
                phase.cos(),
                cells.flatten(-2),
                self.adduct(adduct.long()),
                real,
                ions[..., 10:] / 50,
            ),
            -1,
        )

    def forward(self, ions: Tensor, valid: Tensor) -> Tensor:
        x = self.input(self.describe(ions))
        b, count, _ = x.shape
        q, k, v = self.within(x).view(b, count, 3, 4, HIDDEN // 4).permute(2, 0, 3, 1, 4).unbind(0)
        scan = ions[..., 5]
        mask = (scan[:, :, None] == scan[:, None, :]) & valid[:, None, :]
        encoded = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        state = x + self.after(encoded.transpose(1, 2).reshape(b, count, HIDDEN))
        key, value = self.read(state).chunk(2, -1)
        query = self.slot.to(key.dtype).expand(b, -1, -1)
        # A learned slot can identify a weak peak. No mandatory TIC multiplier.
        slots = F.scaled_dot_product_attention(
            query[:, None], key[:, None], value[:, None], attn_mask=valid[:, None, None, :]
        ).squeeze(1)
        return self.combine(slots + query)


class Reader(nn.Module):
    """Normalize distinct answers and the event that the search missed the truth."""

    def __init__(self, *, prior: bool = False):
        super().__init__()
        self.prior = prior
        self.ions = IonEncoder()
        self.word = nn.Parameter(torch.randn(VOCAB, HIDDEN) / math.sqrt(HIDDEN))
        self.context = nn.Sequential(nn.Linear(HIDDEN, 28), nn.SiLU())
        self.adjust = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 32), nn.SiLU())
        self.output = nn.Linear(32, 1, bias=False)
        self.null = nn.Sequential(nn.Linear(68, 64), nn.SiLU(), nn.Linear(64, 1))
        self.log_scale = nn.Parameter(torch.zeros(()))
        if prior:
            # Static slots can express graph plausibility with the same site decoder.
            self.ions.requires_grad_(False)
            self.ions.slot.requires_grad_(True)

    def read(
        self,
        ions: Tensor,
        valid: Tensor,
        codes: Tensor,
        prices: Tensor,
        available: Tensor,
        *,
        intervention: str = "none",
    ) -> tuple[Tensor, Tensor]:
        if intervention not in INTERVENTIONS:
            raise ValueError("unknown evidence intervention")
        if intervention == "sites":
            codes = misalign_sites(codes)
        elif intervention == "scans":
            ions = misalign_scans(ions, valid)
        b, k = prices.shape
        latent = self.ions.slot.expand(b, -1, -1) if self.prior else self.ions(ions, valid)
        table = F.linear(latent, self.word).transpose(1, 2).contiguous()
        evidence = rel_pool.pool(table, codes)
        count = available.sum(1, keepdim=True).float()
        weight = available.float() / count.clamp_min(1)
        # All competition statistics ignore absent candidates. Centering the
        # energy at the best graph fixes the gauge for the outside class.
        best = prices.masked_fill(~available, -torch.inf).amax(1, keepdim=True)
        best = torch.where(count > 0, best, 0.0)
        gap = (prices - best).masked_fill(~available, 0.0)
        mean = (evidence * weight.unsqueeze(-1)).sum(1, keepdim=True)
        context = self.context(latent.mean(1))
        size = (codes[..., 0] > 0).sum(-1).float()
        global_rep = torch.cat(
            (
                context[:, None].expand(-1, k, -1),
                torch.stack((gap / 4, gap.exp(), size / 32, size.log1p() / 4), -1),
            ),
            -1,
        )
        hidden = self.adjust(torch.cat((evidence, evidence - mean, global_rep), -1))
        correction = self.output(hidden).squeeze(-1).float()
        logits = (self.log_scale.exp() * gap + correction).masked_fill(~available, -torch.inf)
        pooled = (hidden * weight.unsqueeze(-1)).sum(1)
        average = (weight * gap).sum(1, keepdim=True)
        stats = torch.cat(
            (
                best / 8,
                count.log1p(),
                average / 4,
                (weight * gap.square()).sum(1, keepdim=True) / 16,
                (gap.exp() * available).sum(1, keepdim=True).log1p(),
                ((gap * 2).exp() * available).sum(1, keepdim=True).log1p(),
                (size * weight).sum(1, keepdim=True) / 32,
                (correction * weight).sum(1, keepdim=True),
            ),
            1,
        )
        miss = self.null(torch.cat((context, pooled, stats), 1)).squeeze(-1).float()
        return logits, miss

    def forward(
        self,
        ions: Tensor,
        valid: Tensor,
        sites: Tensor,
        prices: Tensor,
        available: Tensor,
        *,
        intervention: str = "none",
    ) -> tuple[Tensor, Tensor]:
        return self.read(ions, valid, rooted(sites), prices, available, intervention=intervention)
