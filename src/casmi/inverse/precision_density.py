"""Conditional mass response of a measured product, in 1e-5 Da ticks.

One scan-level affine map displaces measured product and precursor mass.
Hold the observed admission intervals and direct-plus-loss residual fixed.
Within a route the direct and loss measurements are perfectly coupled, so
the normalized response is a single density. A surviving isolated channel
is an explicit counterfactual for censored unresolved-carrier records.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from casmi.inverse import residual_density as fixed


class Support(NamedTuple):
    # One address per attempted path. Inactive paths encode the sentinel -1.
    signature: Tensor
    rows: int
    width: int

    @property
    def site(self):
        return (self.signature >> 32).int()


@torch.no_grad()
def support(one, two, peaks, width, *, surviving=False):
    rows = fixed._dimensions(one, two, peaks, width)
    candidate = torch.cat((one.candidate.index_select(0, one.edge), two.candidate))
    live = torch.cat((one.hit_live, two.hit_live))
    events = torch.cat((one.hit, two.hit)).view(torch.int64).reshape(-1)
    peak = (events & 255).int()
    d, lost = (events >> 32).short(), (events >> 48).short()
    direct = (d != -32768) & (d != 32767)
    loss = (lost != -32768) & (lost != 32767)
    known = (direct | loss) if surviving else (direct & loss)
    slot = candidate * 96 + peak
    code = (slot.long() << 32) | ((events >> 32) & 0xFFFFFFFF)
    return Support(code.masked_fill(~(live & known), -1), rows, width)


def basis(direct, loss, mz, parent, shift, metadata, log_scale):
    """Differentiable FP64 oracle. All terms are dimensionless LRs minus one.

    The sign is measured minus predicted. For a constant product offset u
    and precursor offset v, a perfect match gives d=u, loss=v-u. The
    displacement of the loss center on the direct axis is therefore e+u-v.
    """
    d, lost = direct.double(), loss.double()
    m, p = mz.double(), parent.double()
    u, v, scale = shift.double(), metadata.double(), (2 * log_scale.double()).exp()
    a, b = (d != -32768) & (d != 32767), (lost != -32768) & (lost != 32767)
    e = torch.where(a & b, d + lost, 0.0)
    x = torch.where(a, d, -lost)
    tau = (5 * p).clamp_min(2000)
    broad = (10000 + 0.25 * m.square()) * scale
    narrow = (400 + 0.04 * m.square()) * scale
    drift = u + m / p.clamp_min(1) * (e - v)
    centers = (u, u, drift, u + e - v)
    variances = (broad, narrow, narrow + 825 * scale, broad)
    accepts = (a, a, a & b, b)
    return torch.stack(
        [
            torch.where(mask, fixed._component(x, e, tau, center, var) - 1, 0.0)
            for mask, center, var in zip(accepts, centers, variances, strict=True)
        ],
        -1,
    )


def coordinates(s: Support, peaks: Tensor, params: Tensor):
    if (
        peaks.shape != (s.rows // (96 * s.width), 96, 16)
        or peaks.dtype != torch.float32
        or not peaks.is_contiguous()
        or s.signature.dtype != torch.int64
        or s.signature.ndim != 1
        or not s.signature.is_contiguous()
        or peaks.device != params.device
        or params.device != s.signature.device
        or params.shape != (s.rows // s.width, 8)
        or params.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("expected per-observation probabilities and calibration on the packed peak axis")
    site = s.site.clamp_min(0)
    point = site // (s.width * 96) * 96 + site % 96
    return site, point


def relative(s: Support, peaks: Tensor, params: Tensor, *, chemistry=True):
    """Torch FP64 gradients through centers, widths and distinct nuisance masses."""
    key, query = coordinates(s, peaks, params)
    direct = s.signature.short()
    loss = (s.signature >> 16).short()
    point = peaks.view(-1, 16).index_select(0, query)
    p = params.double().index_select(0, query)
    x = basis(direct, loss, point[:, 0], point[:, 2], p[:, 4], p[:, 5], p[:, 6])
    centered = (x * p[:, :4]).sum(1)
    weight = 1 + centered
    if chemistry:
        lead = fixed.leaders(s.signature).double()
        count = lead.new_zeros(s.rows).index_add_(0, key, lead)
        total = centered.new_zeros(s.rows).index_add_(0, key, centered * lead)
        mean = total / count.clamp_min(1)
        weight = weight / (1 + p[:, 7] * mean.index_select(0, key))
    return torch.where(s.signature >= 0, weight, 1.0).to(params.dtype)
