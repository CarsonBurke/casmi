"""Conditional H donor law on the observed menu. No graph identity or parent position as input."""

import torch

LAWS = ("synthetic", "natural", "balanced")
K = 128


def menu(x, target):
    """The first K visible candidates, exactly refilling from slot K+1 when needed."""
    j = torch.arange(K, device=x.device)[None]
    columns = j + (j >= target[:, None])
    return x.gather(1, columns[:, :, None].expand(-1, -1, x.shape[-1]))


def features(x):
    """Query summaries and parent contrasts after any removal. Invariant to constant price translations."""
    joint, transfer, native, mass, products, flags, channels, valid = x.unbind(2)
    live = valid.bool()
    columns = []
    summaries = []
    total = valid.sum(1)

    def average(z):
        return (z * valid).sum(1) / total

    for v in (joint, transfer, native, mass, products):
        z = v.masked_fill(~live, -torch.inf)
        high = z.max(1, keepdim=True).values
        gap = (z - high).masked_fill(~live, 0)
        density = z.softmax(1)
        columns.extend((gap, torch.exp(gap), (z == high).float()))
        summaries.extend(
            (
                gap[:, 0],
                average(gap),
                average(gap.square()).sqrt(),
                density.max(1).values,
                (density * gap).sum(1),
            )
        )
    summaries.extend((native[:, 0], average(native), products[:, 0], average(products)))
    # Public membership bits describe a surviving parent. They never
    # describe the omitted structure or its peers across other owners.
    for k in range(6):
        flag = ((flags.long() >> k) & 1).float()
        columns.append(flag)
        summaries.extend((average(flag), flag[:, 0]))
    joint_diff = joint - joint[:, :1]
    spatial = (joint_diff - (transfer - transfer[:, :1])).abs()
    same = (channels == channels[:, :1]).float()
    match = (mass == mass[:, :1]).float()
    columns.extend((spatial, same, match))
    summaries.extend((average(spatial), average(same), average(match)))
    features = torch.stack(columns, dim=-1)
    return features.masked_fill_(~live[:, :, None], 0), torch.stack(summaries, dim=-1), live


def mixture(indexed):
    """Law weights sum to their effective sizes. Each row is one training intervention."""
    left = indexed.float()
    right = 1.0 - left
    balance = 2.0 * (left * right.sum() + right * left.sum()) / len(left)
    return torch.stack((left, right, balance))


def case_control(indexed):
    """Visible indexed controls and hidden recipients. Unit prior odds in the training loss."""
    w = mixture(indexed)
    blank = indexed.float() / indexed.sum()
    visible = w.sum(1, keepdim=True) * blank[None]
    return torch.cat((visible, w), dim=1)


def design(x, live, binary):
    """Fit one common unit scale on the training part of an upstream role only."""
    if binary:
        shift, scale = x.mean(0), x.std(0, unbiased=False)
    else:
        # Common translation cancels under conditional normalization.
        shift = torch.zeros(x.shape[-1], device=x.device)
        scale = (x.square().sum((0, 1)) / live.sum()).sqrt()
    return shift, torch.where(scale > 0, scale, 1.0)


def apply(x, transform, binary):
    z = (x - transform[0]) / transform[1]
    if binary:
        z = torch.cat((z, torch.ones_like(z[:, :1])), dim=1)[:, None]
    return z


def project(x, coeff):
    return (x.flatten(0, 1) @ coeff.float().T).T.reshape(len(coeff), *x.shape[:2])


def moments(score, x, y, w, live, binary):
    """Exact gradient and conditionally centered Gram for a set of independent models."""
    if binary:
        p = score.sigmoid()
        curvature = w * p[..., 0] * (1.0 - p[..., 0])
        centered = x[:, 0][None] * curvature.sqrt()[:, :, None]
    else:
        p = score.masked_fill(~live[None], -torch.inf).softmax(2)
        mean = torch.einsum("rnk,nkd->rnd", p, x)
        centered = x[None] - mean[:, :, None]
        centered.mul_((w[:, :, None] * p).sqrt()[:, :, :, None])
        centered = centered.flatten(1, 2)
    gradient = ((p - y[None]) * w[:, :, None]).flatten(1) @ x.flatten(0, 1)
    half = centered.to(torch.float16)
    gram = torch.bmm(half.transpose(1, 2), half, out_dtype=torch.float32)
    return gradient.double(), gram.double()


def loss(score, y, w, live, binary):
    if binary:
        per = torch.nn.functional.softplus(score[..., 0]) - y[:, 0] * score[..., 0]
    else:
        per = score.masked_fill(~live, -torch.inf).logsumexp(-1) - (score * y).sum(-1)
    return (per * w).sum(-1, dtype=torch.float64)


def train(inputs, targets, w, live=None):
    """Damped Newton on CUDA. Binary tasks use a weak intercept prior, no donor intercept."""
    if not inputs.is_cuda:
        raise ValueError("CUDA training required")
    binary = live is None
    transform = design(inputs, live, binary)
    x = apply(inputs, transform, binary)
    y = targets.float()[:, None] if binary else targets.float() / targets.sum(1, keepdim=True)
    device = inputs.device
    count, dim = len(w), x.shape[-1]
    precision = torch.ones(dim, dtype=torch.float64, device=device)
    if binary:
        precision[-1] = 0.01
    theta = torch.zeros((count, dim), dtype=torch.float64, device=device)
    scale = w.sum(1)
    fractions = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0], device=device)
    original = None
    choice = torch.arange(count, device=device)
    for step in range(16):
        z = project(x, theta)
        grad, info = moments(z, x, y, w, live, binary)
        grad += theta * precision
        info.diagonal(dim1=-2, dim2=-1).add_(precision)
        direction = torch.linalg.solve_ex(info, grad.unsqueeze(2)).result.squeeze(2)
        decrement = (grad * direction).sum(1) / scale
        if step > 1 and bool(((decrement >= 0) & (decrement < 1e-7)).all()):
            break
        along = project(x, direction)
        trial = z[None] - fractions[:, None, None, None] * along[None]
        params = theta[None] - fractions[:, None, None] * direction[None]
        objective = loss(trial, y, w[None], live, binary) + 0.5 * (params.square() * precision).sum(-1)
        if original is None:
            original = objective[-1] / scale
        best = objective.argmin(0)
        theta = params[best, choice]
    z = project(x, theta)
    summary = torch.stack(
        (
            original,
            (loss(z, y, w, live, binary) + 0.5 * (theta.square() * precision).sum(-1)) / scale,
            decrement,
        )
    )
    if not bool(torch.isfinite(summary).all() & (decrement >= 0).all() & (decrement < 1e-5).all()):
        raise ValueError(f"nonconverged likelihood {summary.tolist()}")
    return (theta, transform, binary), dict(steps=step + 1, trace=summary.tolist())


def predict(model, inputs, live=None):
    theta, transform, binary = model
    z = project(apply(inputs, transform, binary), theta)
    return z[..., 0] if binary else z.masked_fill(~live, -torch.inf)
