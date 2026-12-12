"""Couple competing explanations of the *same* measured ions before pooling."""

from __future__ import annotations

import torch
from torch import Tensor, nn

ARMS = ("local", "paired", "recycled")


def exchange(a: Tensor, b: Tensor, v: Tensor, valid: Tensor, live: Tensor, *, paired: bool) -> Tensor:
    """Pass ion evidence through the relation between two explanations.

    Each input edge has shape [batch, channel, candidate, ion]. In the paired
    path, the candidate-to-candidate relation averages a[i,q] b[j,q] using
    the same q. The marginal control samples q independently for each factor.
    Both then send v[j,p] to i at the original ion p. Include self edges.
    """
    keep = valid[:, None, :, None] & live[:, None, None, :]
    a = a.masked_fill(~keep, 0)
    b = b.masked_fill(~keep, 0)
    v = v.masked_fill(~keep, 0)
    count = live.sum(-1).clamp_min(1)[:, None, None, None]
    rivals = valid.sum(-1).clamp_min(1)[:, None, None, None]
    if paired:
        relation = (a @ b.transpose(-1, -2)) / count
        return (relation @ v) / rivals
    # The independent relation has rank one. Contract over j first, so
    # neither branch materializes a [candidate,candidate,ion] tensor.
    query = a.sum(-1, keepdim=True) / count
    key = b.sum(-1, keepdim=True) / count
    return query * ((key.transpose(-1, -2) @ v) / rivals)


class Relation(nn.Module):
    """Infer one residual to the physical score for each candidate.

    Recycling follows the final-pass gradient convention of Protenix. The
    spectrum and rival axes form a rectangular table, so a shared-ion
    contraction and a return to the original edge replace a square trunk.
    """

    def __init__(self, arm: str, width: int = 32, channels: int = 8):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown relation model {arm!r}")
        self.arm = arm
        self.edge = nn.Linear(16, width)
        self.graph = nn.Linear(4, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.factors = nn.Linear(width, 4 * channels)
        self.project = nn.Linear(channels, width, bias=False)
        self.transition = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )
        self.recycle = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.recycle.weight)
        self.read = nn.Sequential(nn.Linear(2 * width + 4, width), nn.SiLU(), nn.Linear(width, 1, bias=False))
        with torch.no_grad():
            self.read[-1].weight.mul_(0.1)

    def _step(self, z: Tensor, valid: Tensor, live: Tensor) -> Tensor:
        factors = self.factors(self.norm(z))
        a, b, v, gate = factors.permute(0, 3, 1, 2).chunk(4, dim=1)
        message = exchange(a, b, v, valid, live, paired=self.arm != "local")
        # Weight at the recipient cell before pooling. Averaging ungated
        # messages can erase the difference between distinct assignments.
        z = z + self.project((gate.sigmoid() * message).permute(0, 2, 3, 1))
        return z + self.transition(z)

    def forward(self, x: Tensor, g: Tensor, w: Tensor, valid: Tensor) -> Tensor:
        """Use the normalized V35 grid. An empty ion axis retains global evidence."""
        live = w > 0
        x = x.masked_fill(~(valid[:, :, None] & live[:, None, :])[..., None], 0)
        g = g.masked_fill(~valid[..., None], 0)
        z = self.edge(x) + self.graph(g).unsqueeze(2)
        if self.arm == "recycled":
            device = x.device.type
            # A cached cast of a parameter first used under no_grad could
            # otherwise be detached when reused in the differentiable pass.
            with (
                torch.no_grad(),
                torch.amp.autocast(device, enabled=torch.is_autocast_enabled(device), cache_enabled=False),
            ):
                previous = self._step(z, valid, live)
            z = z + self.recycle(self.norm(previous))
        z = self._step(z, valid, live)
        count = live * torch.rsqrt(live.sum(-1, keepdim=True).clamp_min(1).to(w.dtype))
        weight = w * torch.rsqrt(w.square().sum(-1, keepdim=True).clamp_min(1e-16))
        scale = torch.stack((count, weight), dim=1)
        pooled = (scale[:, None] @ torch.nn.functional.silu(z)).flatten(2)
        update = self.read(torch.cat((pooled, g), -1)).squeeze(-1)
        return (g[..., 0] + update).masked_fill(~valid, -torch.inf)
