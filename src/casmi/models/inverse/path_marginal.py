"""Shared activity uncertainty between formulas, native odds within a formula.

One reader, one chemistry pass. In a virtual carrier batch use corrections() on
the original two-boundary reader, or activity() with an existing reader's
sufficient statistics. Restore both channels to the *same* physical owner and
candidate order before prices(). A normalization over a virtual subset can omit
a competing formula and changes the answer.

The first output is the ordinary physical logit. The second is the difference
between the marginal and ordinary logits in the same floating point precision.
Thus calibrated priors enter once, after restoring and widening the channels.
No answer metadata, checkpoint, fixed batch width or policy driver is needed.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

QUADRATURE = ((0.25, 1), (0.5, 4), (1.0, 6), (2.0, 4), (4.0, 1))


def activity(mass: Tensor, integral: Tensor, weight: Tensor, scans: Tensor) -> Tensor:
    """Return [2,B,K] native logits and marginal corrections.

    mass is the sum of all assignments to each measured ion, [B,K,N] or flat.
    integral [B,K] includes the entire predicted foreground. weight [B,N] is
    zero for padding. scans [B] sets the shared log-score temperature.

    The latent multiplier is shared by all peaks and channels in a candidate's
    acquisition. Scale *after* log integration. The center is computed once.
    Gradients flow through mass, integral, weights and the shared log mixture.
    Mark features and feedback are computed once at nominal activity.
    """
    if (
        integral.ndim != 2
        or weight.ndim != 2
        or weight.shape[0] != len(integral)
        or scans.shape != (len(integral),)
        or mass.shape not in ((integral.numel() * weight.size(1),), (*integral.shape, weight.size(1)))
    ):
        raise ValueError("inconsistent batch, candidate and ion axes")
    signal = mass.reshape(*integral.shape, weight.size(1))
    strength = weight.sum(1, keepdim=True)
    scale = scans.float().clamp_min(1).rsqrt()[:, None]

    def likelihood(z, area):
        marked = (z.log1p() * weight[:, None, :]).sum(2)
        return marked - area.log1p() * strength

    middle = likelihood(signal, integral)
    options = []
    for gain, freq in QUADRATURE:
        value = middle if gain == 1 else likelihood(signal * gain, integral * gain)
        options.append(value + math.log(freq / 16.0))
    nominal = middle * scale
    integrated = torch.where(integral > 0, torch.stack(options).logsumexp(0) * scale, 0.0)
    return torch.stack((nominal, integrated - nominal))


def corrections(net, primary, peaks, environment, second) -> Tensor:
    """Apply the independent or coupled path_reader to a packed virtual batch.

    Arguments are identical to path_reader.Reader.forward. The returned channel
    axis precedes [B,K]. The reader's ordinary forward returns only the
    conditional score, so this adapter stops at the corresponding physical
    intensities. Readers with modified rates or reliability must call activity
    on their own intensities to avoid silently bypassing those changes.
    """
    from casmi.inverse import path_reader

    if callable(getattr(net, "rates", None)):
        raise ValueError("pass the reader's own intensities to activity")
    b, sides, marks, scan, width, n = primary
    state = net.states(sides, environment)
    integral, total, first, message = net.primary(b, state, width, peaks, marks)
    weight = net.exposure(peaks)
    k = second.batch
    u, v = net.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
    ring = F.silu(u + v.flip(1)).flatten(0, 1)
    beta = path_reader.edge_rates(net.propensity(first), b.cut_live)
    rho = path_reader.edge_rates(net.propensity(ring), k.ring_live)
    chain, arc = path_reader.combine_integrals(beta, rho, b, k, len(integral))
    integral = integral + chain + arc
    rates = torch.cat((beta, rho))
    hidden = torch.cat((first if message is None else first + message, ring))
    if hasattr(net, "secondary_events"):
        total = net.secondary_events(total, k, k.link, rates, hidden, second, n)
    else:
        a, d = k.link.unbind(1)
        product = net.product(second.inventory.flatten(1))
        mark = net.mark(second.marks)
        route = hidden[a] + hidden[d]
        signal = net.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = rates[a >> 1] * rates[d >> 1] * k.hit_live * 64
        mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        total = total.index_add(0, key, mass)
    return activity(total, integral.view(-1, width), weight, scan)


def prices(groups: np.ndarray, base: np.ndarray, changes: np.ndarray) -> np.ndarray:
    """CPU emission on restored physical positions.

    groups and base are [owners,K] signed formula IDs (-1 padding) and original
    pre-reader scores. changes is [2,owners,K] from activity. Padded columns
    must be zero in base and both changes. Output is FP64 with zero padding.
    Sparse formula IDs need neither a global bound nor contiguous positions.

    Preserve the native owner log partition, including for metric tie rules.
    For owner o and formula f, sum the new probabilities over f to obtain the
    marginal probability of f. Conditional odds inside f remain the native ones.
    """
    if (
        groups.ndim != 2
        or groups.shape != base.shape
        or changes.shape != (2, *base.shape)
        or groups.dtype.kind != "i"
        or (groups < -1).any()
        or base.dtype.kind != "f"
        or changes.dtype.kind != "f"
        or not np.isfinite(base).all()
        or not np.isfinite(changes).all()
    ):
        raise ValueError("invalid owner, formula, score or correction arrays")
    valid = groups >= 0
    if base[~valid].any() or changes[:, ~valid].any():
        raise ValueError("nonzero padding")
    score = base.astype(np.float64) + changes[0]
    row, col = np.nonzero(valid)
    if not len(row):
        return score
    order = np.lexsort((groups[row, col], row))
    row, col = row[order], col[order]
    ids = groups[row, col]
    starts = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (ids[1:] != ids[:-1])])
    sizes = np.diff(np.r_[starts, len(row)])
    owner = row[starts]
    offset = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    lengths = np.diff(np.r_[offset, len(starts)])

    def logprob(values):
        by_formula = np.logaddexp.reduceat(values, starts)
        total = np.logaddexp.reduceat(by_formula, offset)
        return by_formula - np.repeat(total, lengths)

    nominal = score[row, col]
    integrated = nominal + changes[1, row, col]
    shift = logprob(integrated) - logprob(nominal)
    score[row, col] += np.repeat(shift, sizes)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite posterior")
    return score


def tensor_prices(groups: Tensor, base: Tensor, changes: Tensor) -> Tensor:
    """Differentiable counterpart of prices for fixed-width training.

    Inputs follow the CPU contract. Use the caller's groups >= 0 mask when
    taking softmaxes or losses. The denominator for each owner is preserved.
    In normalized cross-entropy the isomer term differentiates native logits
    only. The formula term differentiates integrated logits. Compute the two
    changes jointly, without detaching the subtracted native term. This keeps
    both gradients correct for shared parameters. Maxima used for numerical
    centering carry no gradient. Empty owners and padded slots contribute zero.
    """
    if (
        groups.ndim != 2
        or groups.shape != base.shape
        or changes.shape != (2, *base.shape)
        or groups.dtype not in (torch.int32, torch.int64)
        or not base.is_floating_point()
        or not changes.is_floating_point()
    ):
        raise ValueError("invalid owner, formula, score or correction tensors")
    dtype = torch.float64 if torch.float64 in (base.dtype, changes.dtype) else torch.float32
    native = base.to(dtype) + changes[0].to(dtype)
    if not groups.numel():
        return native
    valid = groups >= 0
    sorted_ids, order = groups.sort(1)
    start = sorted_ids[:, 1:] != sorted_ids[:, :-1]
    local = F.pad(start.cumsum(1, dtype=torch.long), (1, 0))
    slot = torch.zeros_like(order).scatter(1, order, local)
    paired = torch.stack((native, native + changes[1].to(dtype)))
    z = torch.where(valid, paired, 0.0)
    idx = slot.expand_as(z)
    maximum = torch.full_like(z, -torch.inf).scatter_reduce(2, idx, z.detach(), "amax")
    center = maximum.gather(2, idx)
    sums = torch.zeros_like(z).scatter_add(2, idx, (z - center).exp())
    grouped = center + sums.gather(2, idx).log()
    # Empty rows have no valid loss term. Avoid an all -inf softmax gradient.
    visible = valid | ~valid.any(1, keepdim=True)
    normalizer = z.masked_fill(~visible, -torch.inf).logsumexp(2, keepdim=True)
    nominal, integrated = (grouped - normalizer).unbind(0)
    return torch.where(valid, native + (integrated - nominal), 0.0)
