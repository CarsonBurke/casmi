"""Conditional evidence against uniform and posterior-weighted formula competitors."""

from __future__ import annotations

import torch
from torch import nn

from casmi.inverse import conditional_innovation

ARMS = ("full", "restricted", "enriched")


def decode(packed):
    bits = packed[..., 6, None] >> torch.arange(6, dtype=torch.uint8, device=packed.device)
    return torch.cat((packed[..., :6].float() * (15.0 / 255.0), (bits & 1).float()), dim=-1)


def relative(groups, logits, channels, counts, environment):
    """All references are local to a formula. Padding is its own inert group."""
    same = groups[:, :, None] == groups[:, None, :]
    n = same.sum(-1, keepdim=True).float()
    uniform = same.float() / n
    posterior = logits[:, None, :].masked_fill(~same, -torch.inf).softmax(-1)
    # Subtract common shifts before constructing moments under the observed candidate set.
    mean = torch.bmm(uniform, channels)
    centered = channels - mean
    variance = torch.bmm(uniform, centered.square())
    pivotal = torch.bmm(posterior, centered)
    spread = (variance + 0.25).sqrt()
    diff = centered - pivotal
    signals = torch.cat(
        (centered / spread, diff / spread, torch.asinh(diff), spread.log(), pivotal / spread), -1
    )
    public = torch.cat(
        (counts, counts - torch.bmm(uniform, counts), counts - torch.bmm(posterior, counts)), -1
    )
    chemistry = environment - torch.bmm(uniform, environment)
    entropy = -(posterior * posterior.clamp_min(1e-20).log()).sum(-1, keepdim=True)
    confidence = torch.cat(
        (n.log(), entropy, posterior.amax(-1, keepdim=True), posterior.diagonal(dim1=1, dim2=2)[..., None]),
        -1,
    )
    return torch.cat((signals, public, chemistry, confidence), -1)


class Reader(conditional_innovation.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("invalid calibration")
        super().__init__("scalar")
        self.policy = arm
        self.register_buffer("evidence_scale", torch.tensor([3.0, 3.0, 2.0, 2.0, 24.0, 2.0] * 4))
        self.register_buffer("count_scale", torch.tensor([2.0, 3.0, 2.0, 1.0, 1.0, 1.0] + [1.0] * 6))
        self.head = nn.Sequential(
            nn.Linear(104, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1, bias=False)
        )
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, primary, peaks, environment, second, neighbors, context, marks, exposure, count, graph):
        # Preserve the separate direct and transition terms from the cooperative reader.
        primary, second = self.transform(primary, second, graph, "aligned")
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        intensity = self.joint_rates(primary, peaks, environment, second)
        quality = self.encode(context.to(peaks.dtype))
        direct = self.marginal(intensity, primary[3], peaks, (neighbors, quality))
        return torch.stack((direct, gain, intensity[1].detach().log1p()))

    def rank(self, prior, native, parts, groups, packed, environment, public):
        direct, gain, area = parts.unbind(0)
        score = self.price(prior, native, direct + gain, groups)
        with torch.no_grad():
            good = groups >= 0
            z = score.masked_fill(~good, 0)
            p = prior.masked_fill(~good, 0)
            channels = torch.stack((native, public, p - native - public, direct, gain, area, p, z), -1)
            counts = decode(packed) / self.count_scale
            if self.policy == "restricted":
                chemistry = torch.zeros_like(environment, dtype=torch.float32)
            else:
                chemistry = environment.float() / self.evidence_scale
            x = relative(groups, z, channels, counts, chemistry)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=score.is_cuda):
            correction = self.head(x).squeeze(-1).float()
        return score + correction


def weight(packed, targets):
    """Case-control tilt on observed curated positives only."""
    flags = packed[..., 6].gather(1, targets.clamp_max(packed.size(1) - 1)[:, None])[:, 0]
    selected = (targets < packed.size(1)) & ((flags & 35) != 0)
    w = 1.0 + 7.0 * selected.float()
    return w / w.mean()
