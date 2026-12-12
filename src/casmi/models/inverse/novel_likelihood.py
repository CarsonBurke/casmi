"""Observed graph likelihoods over latent parent and edit mechanisms."""

from __future__ import annotations

import torch

from casmi.inverse import completion_contact_model as calibration
from casmi.inverse import novel_features

ARMS = ("uniform", "event", "product", "local", "natural", "omitted")
PENALTY = 4.0
STEPS = 24


def masks(hit, site):
    """True parent operations enter either a complete-data or a marginal likelihood."""
    uniform = hit.float() / hit.sum(-1, keepdim=True)
    conditional = site.masked_fill(~hit, -torch.inf)
    either = site.new_zeros(hit.shape).masked_fill(~hit, -torch.inf)
    # Uniform-positive CE is handled separately on the first row.
    odds = torch.stack((either, conditional, conditional, conditional, conditional))
    return uniform, odds


def response(z, uniform, odds):
    """Posterior over correct routes, also the gradient target for Fisher scoring."""
    posterior = (z[1:] + odds).softmax(-1)
    return torch.cat([uniform[None], posterior])


def likelihood(z, live, uniform, odds):
    """One negative log likelihood per owner, possibly over several trial steps."""
    total = z.masked_fill(~live, -torch.inf).logsumexp(-1)
    complete = (z[..., 0, :, :] * uniform).sum(-1, keepdim=False).unsqueeze(-2)
    event = (z[..., 1:, :, :] + odds).logsumexp(-1)
    return total - torch.cat((complete, event), dim=-2)


def design(x, live):
    center = (x * live[..., None]).sum(1, keepdim=True) / live.sum(1)[:, None, None]
    centered = (x - center).masked_fill(~live[..., None], 0.0)
    scale = (centered.square().sum((0, 1)) / live.sum()).sqrt().clamp_min(0.18)
    return centered / scale, scale


def weights(indexed):
    omitted, natural, balanced = calibration.mixture(indexed)
    return torch.stack((balanced, balanced, balanced, balanced, natural, omitted))


def objective(theta, z, live, uniform, odds, w):
    return (likelihood(z, live, uniform, odds) * w).sum(
        -1, dtype=torch.float64
    ) + 0.5 * PENALTY * theta.square().sum(-1)


def gradient(x, z, live, uniform, odds, w):
    p = z.masked_fill(~live, -torch.inf).softmax(-1)
    mean = torch.einsum("mnk,nkd->mnd", p, x)
    grad = ((p - response(z, uniform, odds)) * w[..., None]).flatten(1) @ x.flatten(0, 1)
    centered = x[None] - mean[:, :, None, :]
    centered.mul_((w[..., None] * p).sqrt()[..., None])
    v = centered.flatten(1, 2)
    if v.is_cuda:
        half = v.half()
        gram = torch.bmm(half.transpose(1, 2), half, out_dtype=torch.float32)
    else:
        gram = torch.bmm(v.transpose(1, 2), v)
    return grad.double(), gram.double()


def train(x, live, hit, site, indexed):
    """Damped Fisher scoring with the true marginal likelihood as acceptance rule."""
    x, scale = design(x, live)
    uniform, odds = masks(hit, site)
    w = weights(indexed)
    theta = x.new_zeros((len(ARMS), x.shape[-1]), dtype=torch.float64)
    fractions = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0], device=x.device)
    ids = torch.arange(len(ARMS), device=x.device)
    keep = torch.ones_like(theta)
    keep[ARMS.index("local"), -len(novel_features.SUPPORT) :] = 0
    initial = None
    norm = w.sum(-1)
    if not bool((live.any(1) & hit.any(1)).all() & ~(hit & ~live).any() & (norm > 0).all()):
        raise ValueError("missing training support")
    for step in range(STEPS):
        z = calibration.project(x, theta)
        grad, gram = gradient(x, z, live, uniform, odds, w)
        grad = (grad + PENALTY * theta) * keep
        gram.mul_(keep[:, :, None] * keep[:, None, :])
        gram.diagonal(dim1=-2, dim2=-1).add_(PENALTY)
        direction = torch.linalg.solve_ex(gram, grad.unsqueeze(-1)).result.squeeze(-1)
        curvature = (grad * direction).sum(-1) / norm
        if step >= 3 and bool((curvature < 2e-6).all()):
            break
        dz = calibration.project(x, direction)
        candidates = theta[None] - fractions[:, None, None] * direction[None]
        trial = z[None] - fractions[:, None, None, None] * dz[None]
        value = objective(candidates, trial, live, uniform, odds, w)
        if initial is None:
            initial = value[-1] / norm
        theta = candidates[value.argmin(0), ids]
    z = calibration.project(x, theta)
    final = objective(theta, z, live, uniform, odds, w) / norm
    metrics = torch.stack((initial, final, curvature))
    if not bool(
        torch.isfinite(metrics).all()
        & (final <= initial + 1e-6).all()
        & (curvature >= 0).all()
        & ((theta * (1 - keep)) == 0).all()
    ):
        raise ValueError("invalid likelihood fit")
    return theta / scale, dict(steps=step + 1, trace=metrics.tolist())
