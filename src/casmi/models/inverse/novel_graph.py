"""Global product likelihood with one row per owner and exact complete graph."""

import numpy as np
import torch
import triton
import triton.language as tl

from casmi.inverse import completion_contact_model as calibration
from casmi.inverse import local_transduction, novel_features

ARMS = ("global", "no_cuts", "no_topology", "no_formation", "one_source", "natural", "omitted")
SOURCES = (
    "structure",
    "mass",
    "residual",
    "width",
    "degree",
    "sites",
    "operations",
    "rank",
    "count_donors",
    "catalogue",
    "coconut",
    "lotus",
    "literature",
    "patent",
    "hydrogen",
    "bond",
    *local_transduction.NAMES,
)
COLUMNS = tuple(novel_features.NAMES.index(k) for k in SOURCES)
TOPOLOGY = 26
RAW = 50
CHILD = RAW
SLOT = CHILD + 1
MULTIPLE = SLOT + len(SOURCES)
EXTRA = (
    "log_routes_per_parent",
    "log_shifts",
    "log_mean_opportunity",
    "source_concentration",
    "mean_parent_delta",
    "max_parent_delta",
    "smallest_width",
    "log_count",
    "native_within_operator",
    "native_advantage",
    "native_confidence",
    "deterministic",
)
D = MULTIPLE + len(EXTRA)
PENALTY = 8.0
STEPS = 72


def prepare(raw, cost, donor, partition, extra, repeated):
    """Compose complete graph observations on one chunk of the physical axis."""
    x = raw.new_empty((len(raw), D))
    x[:, :RAW] = raw
    x[:, TOPOLOGY:RAW] *= 20.0
    x[:, CHILD] = cost
    x[:, SLOT:MULTIPLE] = donor
    native, mass, adjustment = donor[:, 0], donor[:, 1], donor[:, 2]
    site, ops = donor[:, 5], donor[:, 6]
    baseline = mass + adjustment
    formation = native + baseline - site - ops
    concentration = extra[:, 3] - formation
    t = x[:, MULTIPLE:]
    t[:, 0] = extra[:, 0] - extra[:, 7]
    t[:, 1] = extra[:, 1]
    t[:, 2] = torch.where(repeated, extra[:, 2] - extra[:, 7], -site - ops)
    t[:, 3] = torch.where(repeated, concentration, 0.0)
    t[:, 4] = torch.where(repeated, extra[:, 4] - native, 0.0)
    t[:, 5] = torch.where(repeated, extra[:, 5] - native, 0.0)
    t[:, 6] = torch.where(repeated, extra[:, 6], site)
    t[:, 7] = extra[:, 7]
    t[:, 8] = cost - partition
    t[:, 9] = (cost - native).clamp_min(0.0)
    t[:, 10] = t[:, 8].exp()
    t[:, 11] = site == 0
    return x


def anchor(x):
    return x[:, CHILD] + x[:, SLOT + 1] + x[:, SLOT + 2]


def masks(device):
    keep = torch.ones((len(ARMS), D), device=device, dtype=torch.float64)
    keep[ARMS.index("no_cuts"), TOPOLOGY:RAW] = 0
    keep[ARMS.index("no_topology"), :TOPOLOGY] = 0
    j = ARMS.index("no_formation")
    keep[j, SLOT:] = 0
    keep[j, SLOT + 1 : SLOT + 3] = 1
    keep[ARMS.index("one_source"), MULTIPLE : MULTIPLE + 8] = 0
    return keep


def weights(indexed):
    omitted, natural, balanced = calibration.mixture(indexed)
    return torch.stack([balanced] * (len(ARMS) - 2) + [natural, omitted])


def native(z, ptr, truth, owners):
    """Exact variable-length softmax. Returns per-owner loss and per-graph probabilities."""
    a = z.T.contiguous()
    top = torch.segment_reduce(a, "max", offsets=ptr)
    p = (a - top[owners]).exp()
    total = torch.segment_reduce(p, "sum", offsets=ptr)
    return (total.log() + top - a[truth]).T, (p / total[owners]).T


@triton.jit
def _evaluate(z, dz, ptr, truth, widths, p, loss, n, m, k, TRIAL: tl.constexpr, BLOCK: tl.constexpr):
    u = tl.program_id(0)
    method = tl.program_id(1)
    step = tl.program_id(2)
    begin = tl.load(ptr + u)
    stop = tl.load(ptr + u + 1)
    row = tl.arange(0, BLOCK) + begin
    live = row < stop
    col = method * m
    score = tl.load(z + col + row, mask=live, other=-float("inf"))
    win = tl.load(truth + u)
    selected = tl.load(z + col + win)
    if TRIAL:
        rate = tl.load(widths + step)
        score -= rate * tl.load(dz + col + row, mask=live, other=0.0)
        selected -= rate * tl.load(dz + col + win)
    high = tl.max(score, 0)
    numerator = tl.exp(score - high)
    total = tl.sum(numerator, 0)
    tl.store(loss + (step * k + method) * n + u, tl.log(total) + (high - selected))
    if not TRIAL:
        tl.store(p + col + row, numerator / total, mask=live)


def distribution(z, ptr, truth, owners, block, change=None, rates=None):
    """One reduction per actual owner and trial, avoiding padded owner × menu arrays."""
    trial = change is not None
    if not z.is_cuda:
        if not trial:
            return native(z, ptr, truth, owners)
        return torch.stack([native(z - r * change, ptr, truth, owners)[0] for r in rates])
    k, m = z.shape
    n = len(ptr) - 1
    count = len(rates) if trial else 1
    output = z.new_empty((count, k, n))
    p = None if trial else torch.empty_like(z)
    if not z.is_contiguous() or (trial and not change.is_contiguous()):
        raise ValueError("packed logits required")
    _evaluate[(n, k, count)](z, change, ptr, truth, rates, p, output, n, m, k, trial, block, num_warps=8)
    if trial:
        return output
    return output[0], p


def initialization(x, ptr, weights, owners):
    center = torch.segment_reduce(x, "mean", offsets=ptr)
    centered = x - center.index_select(0, owners)
    scale = centered.square().mean(0).sqrt().clamp_min(0.2)
    x0 = centered.div_(scale)
    # Full and reduced laws share one training-only feature metric. Rows and
    # columns for ablated terms are removed from the inverse covariance.
    prior = (x0.T @ x0).double() / len(x0)
    f = weights.sum(1)
    live = masks(x.device)
    cov = f[:, None, None] * prior * live[:, :, None] * live[:, None, :]
    cov.diagonal(dim1=-2, dim2=-1).add_(PENALTY)
    seed = torch.linalg.inv_ex(cov).inverse
    return x0, scale, seed, live


def update(h, step, y):
    """Inverse BFGS for each independently masked likelihood."""
    sy = (step * y).sum(1)
    den = sy.clamp_min(1e-14)
    v = torch.bmm(h, y.unsqueeze(-1)).squeeze(-1)
    vy = (v * y).sum(-1)
    correction = ((1.0 + vy / den) / den)[:, None] * step
    candidate = (
        h
        + correction[:, :, None] * step[:, None, :]
        - (v[:, :, None] * step[:, None, :] + step[:, :, None] * v[:, None, :]) / den[:, None, None]
    )
    return torch.where((sy > 1e-12)[:, None, None], candidate, h)


def linear(theta, x):
    return theta.to(x.dtype) @ x.T


def objective(loss, w, theta):
    return (loss * w).sum(-1, dtype=torch.float64) + 0.5 * PENALTY * theta.square().sum(-1)


def fit(x, ptr, truth, indexed, block, verify=False):
    """Condition on one available graph, optimizing the exact score of the whole roster."""
    weights_case = weights(indexed)
    lengths = ptr[1:] - ptr[:-1]
    if not bool(
        ((truth >= ptr[:-1]) & (truth < ptr[1:]) & (lengths <= block)).all() & weights_case.sum(1).gt(0).all()
    ):
        raise ValueError("incomplete graph labels")
    owners = torch.repeat_interleave(lengths, output_size=len(x))
    x0, scale, h, keep = initialization(x, ptr, weights_case, owners)
    theta = torch.zeros_like(keep)
    base = anchor(x)
    rates = x.new_tensor((1.0, 0.5, 0.25, 0.125, 0.03125, 0.00390625, 0.0))
    ids = torch.arange(len(ARMS), device=x.device)
    w = weights_case.index_select(1, owners)
    target = weights_case @ x0[truth]
    norm = weights_case.sum(1)
    prev_grad = None
    step = None
    residual = 0.0
    for i in range(STEPS + 1):
        z = linear(theta, x0).add_(base)
        loss, p = distribution(z, ptr, truth, owners, block)
        if not i:
            if verify:
                check_loss, check_p = native(z, ptr, truth, owners)
                residual = max((check_loss - loss).abs().max().item(), (check_p - p).abs().max().item())
                if residual > 2e-5:
                    raise ValueError("ragged softmax disagreement")
            initial = objective(loss, weights_case, theta) / norm
        grad = (((p * w) @ x0 - target).double() + PENALTY * theta) * keep
        if i:
            h = update(h, step, grad - prev_grad)
        direction = torch.bmm(h, grad.unsqueeze(-1)).squeeze(-1) * keep
        curvature = (grad * direction).sum(-1) / norm
        if i == STEPS or (i % 4 == 0 and bool((curvature < 1e-6).all())):
            break
        candidates = theta[None] - rates[:, None, None] * direction[None]
        change = linear(direction, x0)
        values = distribution(z, ptr, truth, owners, block, change, rates)
        if verify and not i:
            test_loss, _ = native(z - change, ptr, truth, owners)
            residual = max(residual, (test_loss - values[0]).abs().max().item())
            if residual > 2e-5:
                raise ValueError("ragged trial disagreement")
        value = objective(values, weights_case, candidates)
        picked = candidates[value.argmin(0), ids]
        step = picked - theta
        theta, prev_grad = picked, grad
    final = objective(loss, weights_case, theta) / norm
    metrics = torch.stack((initial, final, curvature, grad.abs().amax(1) / norm))
    if not bool(
        torch.isfinite(metrics).all()
        & (curvature >= -1e-9).all()
        & (final <= initial + 1e-5).all()
        & ((theta * (1 - keep)) == 0).all()
    ):
        raise ValueError("invalid graph fit")
    return theta / scale, dict(steps=i, trace=metrics.tolist(), verification=residual)


def gate(logits, ptr):
    """One conditional distribution per owner for the held release."""
    t = logits.numpy()
    owners = np.diff(ptr)
    maximum = np.maximum.reduceat(t, ptr[:-1])
    a = t - np.repeat(maximum, owners, axis=0)
    scale = np.log(np.add.reduceat(np.exp(a, dtype=np.float64), ptr[:-1], axis=0))
    return a - np.repeat(scale.astype(np.float32), owners, axis=0)
