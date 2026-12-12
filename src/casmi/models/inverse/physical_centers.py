"""Separate physical displacement inference from the discriminative response.

A width-only reader keeps the same measurement, quality and chemistry
networks. The physical reader additionally infers affine scan displacement.
Only the robust measurement objective can train that independent network.
No truth-dependent argument ever enters this module.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from casmi.inverse import ion_hazard, precision_path, scan_marks, yield_reader

ARMS = ("width", "physical")
MODES = ("aligned", "zeroed", "erased", "without", "stationary", "unit_width")


class Measurement(NamedTuple):
    response: Tensor
    product: Tensor
    metadata: Tensor


class _Observation:
    """Bind a single evaluated response to the frozen posterior update."""

    rates = precision_path.Head.rates

    def __init__(self, response, coarse):
        self.response, self.coarse = response, coarse

    def estimate(self, *args, **kwargs):
        return self.response


class Head(nn.Module):
    """Compose with preconditioned site or trajectory readers via rates()."""

    def __init__(self, arm="physical"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown location objective")

        def mlp(outputs):
            net = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, outputs))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            return net

        self.response = mlp(7)
        self.location = mlp(4) if arm == "physical" else None
        keep = torch.ones(32, dtype=torch.bool)
        keep[24:28] = False
        keep[30:] = False
        self.register_buffer("coarse", keep, persistent=False)

    def observe(self, peaks, neighbors, context, *, mode="aligned"):
        if context.shape != (*peaks.shape[:2], 48) or mode not in MODES:
            raise ValueError("unknown physical measurement or acquisition shape")
        if isinstance(neighbors, tuple):
            neighbors = neighbors[0]
        if neighbors is None:
            neighbors = yield_reader.coincidences(peaks).bfloat16()
        if mode == "erased":
            context = torch.zeros_like(context)
        x = torch.cat((ion_hazard.exposure_features(peaks), neighbors.float(), context.float()), -1)
        y = self.response(x).float()
        if self.location is None or mode in ("stationary", "zeroed"):
            u = v = torch.zeros_like(y[..., 0])
        else:
            # Only the regression head reads detached inputs and only
            # detached shifts reach the conditional structure likelihood.
            u, v = precision_path.affine(peaks, self.location(x.detach()))
        scale = 1.4 * y[..., 6].tanh()
        if mode in ("zeroed", "unit_width"):
            scale = torch.zeros_like(scale)
        response = precision_path.probabilities(y, u.detach(), v.detach(), scale)
        return Measurement(response, u, v)

    def estimate(self, peaks, neighbors, context, *, mode="aligned"):
        return self.observe(peaks, neighbors, context, mode=mode).response

    def _read(
        self,
        reader,
        primary,
        peaks,
        environment,
        second,
        neighbors,
        context,
        *,
        mode="aligned",
        secondary_shift=None,
    ):
        obs = self.observe(peaks, neighbors, context, mode=mode)
        measured = _Observation(obs.response, self.coarse)
        rates = measured.rates(
            reader,
            primary,
            peaks,
            environment,
            second,
            neighbors,
            context,
            mode=mode,
            secondary_shift=secondary_shift,
        )
        return rates, obs

    def rates(self, reader, primary, peaks, environment, second, neighbors, context, **kwargs):
        return self._read(reader, primary, peaks, environment, second, neighbors, context, **kwargs)[0]

    def forward(
        self, reader, primary, peaks, environment, second, neighbors, context, *, observed=False, **kwargs
    ):
        rates, obs = self._read(reader, primary, peaks, environment, second, neighbors, context, **kwargs)
        score = reader.marginal(rates, primary[3], peaks, neighbors)
        return (score, obs) if observed else score


class Reader(scan_marks.Reader):
    def __init__(self, arm):
        super().__init__("quality")
        self.measurement = Head(arm)

    def forward(
        self, primary, peaks, environment, second, neighbors, context, *, mode="aligned", observed=False
    ):
        if mode != "erased":
            neighbors = neighbors, self.encode(context.float())
        return self.measurement(
            self, primary, peaks, environment, second, neighbors, context, mode=mode, observed=observed
        )
