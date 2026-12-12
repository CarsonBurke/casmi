"""Learn how a held-family search errs across graph environments and ion conditions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import residual_kernel

CHANNELS = ("count", "uniform", "common", "rare", "prevalence", "local", "regional", "global")
STATIC = 5
ION_PRECISIONS = (1.0, 16.0, 96.0)
MODELS = ("chemistry", "transfer", "provenance", "joint")


def unique_codes(codes: Tensor) -> Tensor:
    """A local environment observed twice in a drawing is still a single event."""
    values = codes.sort(dim=-2).values
    values[..., 1:, :].masked_fill_(values[..., 1:, :] == values[..., :-1, :], 0)
    return values.contiguous()


def ion_cells(ions: Tensor, valid: Tensor) -> Tensor:
    """Present fragment and signed loss cells. Multiple hits contribute their strongest share."""
    address = ions[..., :2].round().long().remainder(2048)
    address = address + torch.arange(2, device=address.device) * 2048
    value = ions[..., 3].masked_fill(~valid, 0.0).sqrt()
    out = value.new_zeros(len(ions), 4096)
    return out.scatter_reduce_(1, address.flatten(1), value.repeat_interleave(2, dim=1), "amax")


def _mm(x: Tensor, y: Tensor) -> Tensor:
    # Sum a large number of small, signed residuals in FP32.
    if x.device.type == "cuda":
        return torch.mm(x.bfloat16(), y.bfloat16(), out_dtype=torch.float32)
    return x.float() @ y.float()


@dataclass(frozen=True)
class Moments:
    graph: Tensor
    conditional: Tensor

    def __add__(self, other: Moments) -> Moments:
        return Moments(self.graph + other.graph, self.conditional + other.conditional)


def estimate(events: Tensor, target: Tensor, cells: Tensor, k: int) -> Moments:
    """Per-feature Fisher diagonal and score, with ion interactions.

    events is [owners, vocab, (expected, uniform, target)] for binary features.
    An outside-support observation trains only the null model. Its chemical
    identity is neither a positive nor an implicit negative.
    """
    active = (target != k).float()[:, None]
    p, u, t = events.unbind(-1)
    # With K offers a missing occurrence reduces uniform frequency by >= 1/K.
    # Universal contexts have exactly zero conditional variance.
    p = torch.where(u > 1 - 0.5 / k, 1.0, p.clamp(0.0, 1.0)) * active
    t = t * active
    fisher = p * (1.0 - p)
    graph = torch.stack((p.sum(0), (u * active).sum(0), t.sum(0), fisher.sum(0)), dim=1)
    # One outer product over the donors, irrespective of the number of candidates.
    conditional = _mm((cells > 0).T, torch.cat((t - p, fisher), dim=1))
    return Moments(graph, conditional)


@dataclass(frozen=True)
class Memory:
    graph: Tensor
    interaction: Tensor

    def table(self, cells: Tensor) -> Tensor:
        """Lookup signed spectral corrections and graph evidence for one query batch."""
        signal = _mm(F.normalize(cells, dim=1), self.interaction).reshape(len(cells), -1, 3)
        static = self.graph.expand(len(cells), -1, -1)
        return torch.cat((static, signal), -1).contiguous()

    def summarize(self, codes: Tensor, cells: Tensor) -> Tensor:
        # Sum before normalizing so a common constant across graphs cancels in a softmax.
        return residual_kernel.sum_sites(codes, self.table(cells)).flatten(2)


def memory(moments: Moments) -> Memory:
    p, u, t, fisher = moments.graph.unbind(-1)
    marginal = torch.stack(
        (
            torch.ones_like(p),
            (t + 1).log() - (u + 1).log(),
            ((t - p) / (fisher + 8)).asinh(),
            (t + 0.5).log() - (p + 0.5).log(),
            p.log1p(),
        ),
        -1,
    )
    score, present = moments.conditional.chunk(2, -1)
    # Marginalize an intercept for every context. If the ion appears in
    # every informative donor, the centered score has no contrast.
    fraction = (present / fisher.clamp_min(torch.finfo(p.dtype).tiny)).clamp(0, 1)
    center = score - fraction * (t - p)
    variance = present * (1 - fraction)
    effects = [(center / (variance + lam)).asinh() for lam in ION_PRECISIONS]
    interaction = torch.stack(effects, -1).flatten(1)
    return Memory(marginal, interaction.bfloat16() if interaction.is_cuda else interaction)


def feature_names(arm, public):
    if arm not in MODELS:
        raise ValueError("unknown posterior")
    names = ["energy"]
    if arm != "provenance":
        fields = CHANNELS[:STATIC] if arm == "chemistry" else CHANNELS
        names.extend(f"radius_{radius}_{field}" for radius in range(4) for field in fields)
    if arm in ("joint", "provenance"):
        names.extend(public)
    return names


def design(arm: str, energy: Tensor, context: Tensor, provenance: Tensor) -> Tensor:
    if arm not in MODELS:
        raise ValueError("unknown posterior")
    fields = [energy[..., None]]
    if arm != "provenance":
        fields.append(
            context.unflatten(-1, (4, 8))[..., :STATIC].flatten(2) if arm == "chemistry" else context
        )
    if arm in ("joint", "provenance"):
        fields.append(provenance)
    return torch.cat(fields, -1)


def null_features(z: Tensor, valid: Tensor, native: Tensor, ions: Tensor) -> Tensor:
    """No truth-, source- or candidate-ID-dependent service features."""
    n = valid.sum(1).float()
    top = z.masked_fill(~valid, -torch.inf).topk(2, 1).values
    gap = torch.where(n > 1, top[:, 0] - top[:, 1], 0.0)
    p = z.masked_fill(~valid, -torch.inf).softmax(1)
    entropy = -(p * p.clamp_min(1e-30).log()).sum(1)
    mean = native.masked_fill(~valid, 0.0).sum(1) / n
    variation = ((native - mean.unsqueeze(1)).square().masked_fill(~valid, 0.0).sum(1) / n).sqrt()
    return torch.stack(
        (
            torch.ones_like(n),
            n.log(),
            gap.log1p(),
            entropy,
            p.amax(1),
            native.masked_fill(~valid, -torch.inf).amax(1),
            mean,
            variation,
            ions[..., 2].amax(1).log1p(),
            ions[..., 9].amax(1).log1p(),
            (ions[..., 0] > 0).sum(1).float().log1p(),
        ),
        1,
    )


def _linear(x, w):
    return (x.view(-1, x.size(-1)) @ w).reshape(x.shape[:-1])


def objective(design, valid, target, w):
    s = _linear(design, w).masked_fill(~valid, -torch.inf)
    return (
        -s.log_softmax(1).gather(1, target[:, None]).sum(dtype=torch.float64)
        + 0.5 * w.double().square().sum()
    )


def derivatives(x, valid, y, w):
    """Conditional logit Hessian as a sum of within-menu covariances."""
    z = _linear(x, w).masked_fill(~valid, -torch.inf)
    p = z.softmax(1)
    logp = z.log_softmax(1)
    value = -logp.gather(1, y[:, None]).sum(dtype=torch.float64)
    mean = (p.unsqueeze(-1) * x).sum(1)
    grad = mean - x[torch.arange(len(y), device=y.device), y]
    centered = x - mean[:, None]
    factor = (centered * p.sqrt().unsqueeze(-1)).flatten(0, 1)
    return value, grad.double().sum(0), factor.T @ factor


def solve(x: Tensor, valid: Tensor, y: Tensor, *, initial: float = 1.0) -> tuple[Tensor, list[float]]:
    """Damped Newton fit with one unit of precision on standardized effects."""
    width = x.size(-1)
    # A native leader anchor fixes the arbitrary per-row constant.
    x = (x - x[:, :1]).masked_fill(~valid[..., None], 0).contiguous()
    scale = (x.flatten(0, 1).square().mean(0)).sqrt()
    scale = torch.where(scale > 0, scale, 1)
    x.div_(scale)
    w = torch.zeros_like(scale)
    w[0] = initial * scale[0]
    eye = torch.eye(width, dtype=torch.float64, device=x.device)
    traces = []
    for _ in range(32):
        # Chunk the two large buffers while keeping enough rows for saturation.
        cost = 0.5 * w.double().square().sum()
        grad = w.double().clone()
        hessian = eye.clone()
        for i in range(0, len(y), 8192):
            r = slice(i, i + 8192)
            v, g, h = derivatives(x[r], valid[r], y[r], w)
            cost += v
            grad += g
            hessian += h
        direction = torch.linalg.solve_ex(hessian, grad).result
        decrement = (direction @ grad).item()
        traces.append(float(cost) / len(y))
        if not 0 <= decrement < float("inf"):
            raise ValueError("nonfinite or indefinite likelihood curvature")
        if decrement / len(y) < 1e-8:
            break
        # Armijo search prevents a nearly separated cell dominating the fit.
        step = 1.0
        while step > 2**-14:
            candidate = w - step * direction.float()
            if objective(x, valid, y, candidate) <= cost - 0.01 * step * decrement:
                w = candidate
                break
            step *= 0.5
        else:
            if decrement / len(y) > 1e-6:
                raise ValueError("Newton fit stalled")
            break
    else:
        raise ValueError("likelihood solver did not converge")
    return w / scale, traces


def posterior(x, available, ions, coeff, outside):
    score = _linear(x, coeff).masked_fill(~available, -torch.inf)
    query = null_features(score, available, x[..., 0], ions)
    # Sum of candidate mass times miss odds is the outside mass.
    miss = score.logsumexp(1) + query @ outside
    return score, miss


def fit(x, available, target, ions):
    hit = target < x.size(1)
    coeff, conditional = solve(x[hit], available[hit], target[hit])
    z = _linear(x, coeff)
    features = null_features(z, available, x[..., 0], ions)
    null = torch.stack((torch.zeros_like(features), features), 1)
    outside, support = solve(null, torch.ones_like(null[:, :, 0], dtype=torch.bool), (~hit).long(), initial=0)
    return dict(coeff=coeff, outside=outside), dict(order=conditional, null=support)
