"""Direct ion evidence relative to structures supported before the ion was added."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from casmi.inverse import ion_hazard, list_calibration

POLICIES = ("list", "predictive", "inclusive", "solo")


@torch.no_grad()
def contributions(mass, area, weight, scans):
    """Hold retrieval, transition and acquisition evidence fixed in every deletion."""
    signal = mass.reshape(*area.shape, -1).log1p()
    share = weight * scans.clamp_min(1).rsqrt()[:, None]
    return (signal - area.log1p()[..., None]) * share[:, None]


@torch.no_grad()
def innovation(posterior, h, sign):
    """Use sign=-1 for one direct factor removed, +1 for a second copy.

    The matrix contains repeated rows inside each formula. This avoids forming
    the four-dimensional array of pairwise posterior weights at every ion.
    """
    ratio = (h * sign).exp()
    normalizer = torch.bmm(posterior, ratio)
    d = h - sign * normalizer.log()
    q = posterior.diagonal(dim1=1, dim2=2)[..., None]
    shifted = q * ratio / normalizer
    movement = shifted - q
    # Jeffreys divergence between each cell's old and changed distributions.
    # Recover exact group sum via weighted expectations, including tails
    # whose probability under the original posterior is very small.
    divergence = sign * (torch.bmm(posterior, ratio * h) / normalizer - torch.bmm(posterior, h))
    return d, movement, divergence.clamp_min(0)


def basis(d, movement, divergence):
    capped = d.tanh()
    return torch.stack(
        (
            d,
            capped,
            capped.abs(),
            capped.square(),
            movement,
            movement.abs(),
            capped * divergence.log1p(),
            d * movement.abs(),
        ),
        -1,
    )


def spectrum(peaks, context):
    # Virtual carrier assignments can differ across formulas. Use only
    # fields shared by all virtual rows, including the original scan context.
    mz, loss, parent, fraction, _, _, _, polarity, nce, scans = peaks[..., :10].float().unbind(-1)
    level = torch.stack(
        (mz / 500, loss / 500, parent / 500, fraction, fraction.sqrt(), polarity, nce / 3, scans.log1p()), -1
    )
    return torch.cat((context.float(), level), -1)


class Reader(list_calibration.Reader):
    """One unchanged scalar trajectory and four pre-update decision rules."""

    def __init__(self, arm):
        if arm != "shared":
            raise ValueError("unsupported training trajectory")
        super().__init__("full")
        mapper = nn.Sequential(nn.Linear(56, 64), nn.SiLU(), nn.Linear(64, 8))
        nn.init.zeros_(mapper[-1].weight)
        nn.init.zeros_(mapper[-1].bias)
        self.sensors = nn.ModuleDict({name: deepcopy(mapper) for name in POLICIES[1:]})

    def forward(self, primary, peaks, environment, second, neighbors, context, marks, exposure, count, graph):
        primary, second = self.transform(primary, second, graph, "aligned")
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        mass, area = self.joint_rates(primary, peaks, environment, second)
        quality = self.encode(context.to(peaks.dtype))
        weight = self.reliability(peaks, (neighbors, quality))
        direct = ion_hazard.conditional(mass, area, weight, primary[3])
        factors = contributions(mass, area, weight, primary[3])
        return torch.cat((torch.stack((direct, gain, area.detach().log1p())), factors.movedim(-1, 0)))

    def rank_all(self, prior, native, parts, groups, packed, environment, public, peaks, context):
        scalar = self.price(prior, native, parts[0] + parts[1], groups)
        # Each head sees only the current pre-update scores. Neither optimizer
        # state nor gradients from these heads can change the scalar trajectory.
        frozen = scalar.detach()
        with torch.no_grad():
            z = frozen.masked_fill(groups < 0, 0)
            p = prior.masked_fill(groups < 0, 0)
            direct, gain, area = parts[:3].unbind(0)
            channels = torch.stack((native, public, p - native - public, direct, gain, area, p, z), -1)
            x = list_calibration.relative(
                groups,
                z,
                channels,
                list_calibration.decode(packed) / self.count_scale,
                environment.float() / self.evidence_scale,
            )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=scalar.is_cuda):
            calibrated = frozen + self.head(x).squeeze(-1).float()
        same = groups[:, :, None] == groups[:, None, :]
        q = z[:, None].masked_fill(~same, -torch.inf).softmax(-1)
        h = parts[3:].detach().movedim(0, -1).contiguous()
        measurement = spectrum(peaks, context)
        maps = {}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=scalar.is_cuda):
            for name, sensor in self.sensors.items():
                maps[name] = sensor(measurement).flatten(1)
        results = dict(scalar=scalar, list=calibrated)
        for sign, names in ((-1, ("predictive", "solo")), (1, ("inclusive",))):
            features = basis(*innovation(q, h, sign)).flatten(2)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=scalar.is_cuda):
                coefficients = torch.stack([maps[name] for name in names], -1)
                correction = torch.bmm(features, coefficients).float()
            for name, value in zip(names, correction.unbind(-1), strict=True):
                base = frozen if name == "solo" else calibrated.detach()
                results[name] = base + value
        return results
