"""Scan-dependent measurement law for directed charged path readers.

Head owns only the observation law. Callers can update molecular states,
directed sides, roots or reliability before asking for mass and integral.
All assignments of the same measured peak receive the same calibration.
"""

from __future__ import annotations

import torch
from torch import nn

from casmi.inverse import ion_hazard, residual_background, scan_marks, yield_reader
from casmi.inverse import precision_density_cuda as density

ARMS = ("conditioned", "calibrated")
MODES = ("aligned", "zeroed", "surviving", "erased", "without")


def affine(peaks, raw):
    """Predict a common affine response for all anchors from one scan.

    Product and parent displacement are in 1e-5 Da, measured minus true.
    Each response permits up to ±0.8 mDa additive and ±4 ppm relative.
    The local acquisition number is used only for grouping.
    """
    valid = peaks[..., 2] > 0
    key = peaks[..., 5]
    same = (key[:, :, None] == key[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    weight = same.float()
    average = torch.bmm(weight, raw.float()).float() / weight.sum(2, keepdim=True).clamp_min(1)
    a, b, c, d = average.tanh().unbind(-1)
    product = 80 * a + 0.4 * peaks[..., 0] * b
    metadata = 80 * c + 0.4 * peaks[..., 2] * d
    return product, metadata


def probabilities(output, product, metadata, log_scale):
    """Four conditional components, drift, log scale and nuisance probability."""
    logits = output.float()
    mix = 0.99 * logits[..., :5].softmax(-1)[..., :4]
    state = torch.stack((product, metadata, log_scale, logits[..., 5].sigmoid()), -1)
    return torch.cat((mix, state), -1).reshape(-1, 8)


class _Charged:
    """Bind a caller's states and the exact 39996 physical rate calculation.

    The likelihood must enter both the initial posterior message and the
    final assignment. Borrow the same implementation without adding a
    second copy of the physical parameters or mutating the caller.
    """

    primary_rates = residual_background.Reader.primary_rates
    rates = residual_background.Reader.rates

    def __init__(self, reader, coarse, ratios):
        self.reader = reader
        self.coarse = coarse
        self.weights = ratios

    def __getattr__(self, key):
        return getattr(self.reader, key)

    def ratios(self, *_):
        return self.weights


class Head(nn.Module):
    def __init__(self, arm="calibrated"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown precision model")
        corrected = arm == "calibrated"
        self.response = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 11 if corrected else 6))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)
        keep = torch.ones(32, dtype=torch.bool)
        keep[24:28] = False
        keep[30:] = False
        self.register_buffer("coarse", keep, persistent=False)

    def estimate(self, peaks, neighbors, context, *, mode="aligned"):
        if context.shape != (*peaks.shape[:2], 48) or mode not in MODES:
            raise ValueError("expected aligned scan context and known precision intervention")
        if isinstance(neighbors, tuple):
            neighbors = neighbors[0]
        if neighbors is None:
            neighbors = yield_reader.coincidences(peaks).bfloat16()
        if mode == "erased":
            context = torch.zeros_like(context)
        x = torch.cat((ion_hazard.exposure_features(peaks), neighbors.float(), context.float()), -1)
        output = self.response(x).float()
        if output.shape[-1] == 11 and mode != "zeroed":
            u, v = affine(peaks, output[..., 6:10])
            scale = 1.4 * output[..., 10].tanh()
        else:
            u = v = scale = torch.zeros_like(output[..., 0])
        return probabilities(output, u, v, scale)

    def rates(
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
        """Return flat K-by-peak intensities and [batch,K] opportunity area.

        A secondary overlay, e.g. a structural segment embedding, is added
        *after* removing the raw charged residual channels.
        """
        b, sides, marks, scans, width, n = primary
        params = self.estimate(peaks, neighbors, context, mode=mode)
        s = density.support(b, second.batch, peaks, width, surviving=mode == "surviving")
        ratio = density.relative(s, peaks, params, chemistry=mode != "without")
        weights = ratio.split((len(b.hit), len(second.batch.hit)))
        mask = self.coarse
        if secondary_shift is not None:
            if secondary_shift.shape != second.marks.shape:
                raise ValueError("misaligned secondary assignment overlay")
            primary = b, sides, marks * mask, scans, width, n
            extra = secondary_shift.to(second.marks.dtype)
            second = second._replace(marks=second.marks * mask + extra)
            mask = torch.ones_like(mask)
        return _Charged(reader, mask, weights).rates(primary, peaks, environment, second)

    def forward(self, reader, primary, peaks, environment, second, neighbors, context, **kwargs):
        rates = self.rates(reader, primary, peaks, environment, second, neighbors, context, **kwargs)
        return reader.marginal(rates, primary[3], peaks, neighbors)


class Reader(scan_marks.Reader):
    def __init__(self, arm):
        super().__init__("quality")
        self.measurement = Head(arm)

    def forward(self, primary, peaks, environment, second, neighbors, context, *, mode="aligned"):
        if mode != "erased":
            neighbors = neighbors, self.encode(context.float())
        return self.measurement(self, primary, peaks, environment, second, neighbors, context, mode=mode)
