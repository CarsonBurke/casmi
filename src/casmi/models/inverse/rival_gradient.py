"""Route independent hard-rival pressure through measured spectral differences.

S = Q @ C.T contains absolute catalogue prices. Let P be the orthogonal
projection onto vectors constant inside each live composition in a batch.
Let Gu and Gh be price derivatives of a uniform and a hard-rival loss.
Both networks use the same forwards. The query derivative is

    [Gu + (I - P)(Gh - Gu)] @ C.

The centered network uses the transpose of that bracket for C. The query
network uses Gu.T @ Q. Ordinary measured-pair and retrieval terms always
train both towers directly. This is a first-order update rule. Differentiating
the reported scalar without these backward rules would give a different update.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import crossfit_mass, pair_objective, refit

ARMS = ("centered", "query")


def projection(composition: Tensor, live: Tensor, dtype: torch.dtype) -> Tensor:
    """Mean among real peers, zero for inactive rows, identity for an isolated owner."""
    groups = (composition[:, None] == composition[None, :]) & live[:, None] & live[None, :]
    return groups.to(dtype) / groups.sum(1, keepdim=True).clamp_min(1)


def contrast(value: Tensor, mean: Tensor) -> Tensor:
    """Compute in the projector precision, including when the contraction used BF16."""
    return value - mean @ value.to(mean.dtype)


class _Common(torch.autograd.Function):
    """Shared columns in either the full measured matrix or a formula-local compact map.

    The local column j must identify the same representative for every live
    spectrum in its composition. Compute group means on that compact domain
    before scattering. The first output carries unmodified measured losses.
    """

    @staticmethod
    def forward(ctx, query, fixed, learned, mean, local, query_only):
        candidates = torch.cat((fixed, learned), 1)
        price = query @ candidates.T
        if local is not None:
            price = price.gather(1, local)
        if query.dtype in (torch.bfloat16, torch.float16):
            price = price.float()
        ctx.save_for_backward(query, candidates, mean, local)
        ctx.query_only = query_only
        ctx.first = fixed.shape[1]
        return price, price.view_as(price), price.view_as(price)

    @staticmethod
    def backward(ctx, ordinary, uniform, hard):
        query, candidates, mean, local = ctx.saved_tensors
        # The catalogues differ only in their last two gradient terms.
        gradient = ordinary + uniform + contrast(hard - uniform, mean)

        def expand(g):
            g = g.to(query.dtype)
            if local is None:
                return g
            result = g.new_zeros((len(query), len(candidates)))
            return result.scatter_add_(1, local, g)

        dq_weights = expand(gradient)
        dc_weights = expand(ordinary + uniform) if ctx.query_only else dq_weights
        # The measured tower uses the full native contraction. Taking the
        # slice before this product can change its rounding (40481). The
        # much larger public block uses the original frozen-bits contraction.
        dc = (dc_weights.T @ query)[:, ctx.first :] if local is None else dc_weights.T @ query[:, ctx.first :]
        return dq_weights @ candidates, None, dc, None, None, None


class _Private(torch.autograd.Function):
    """Each owner has its own candidate columns. Only the diagonal blocks were priced.

    For gradient H with one nonzero row per private column,
    dQ = (I-P) @ (H @ C) and dC = H.T @ ((I-P) @ Q). This includes the
    opposing derivative for every measured peer without scoring off-block
    entries or differentiating the 9,216 immutable fingerprint coordinates.
    """

    @staticmethod
    def forward(ctx, query, fixed, learned, mean, query_only):
        code = torch.cat((fixed, learned), 1).view(len(query), -1, query.shape[1])
        ctx.save_for_backward(query, code, mean)
        ctx.first = fixed.shape[1]
        ctx.query_only = query_only
        price = torch.bmm(code, query.unsqueeze(2)).squeeze(2)
        return price.float() if query.dtype in (torch.bfloat16, torch.float16) else price

    @staticmethod
    def backward(ctx, gradient):
        query, code, mean = ctx.saved_tensors
        dq = torch.bmm(gradient.to(code.dtype).unsqueeze(1), code).squeeze(1)
        dc = None
        if not ctx.query_only:
            q = contrast(query[:, ctx.first :], mean)
            dc = (gradient[:, :, None] * q[:, None, :]).flatten(0, 1)
        return contrast(dq, mean), None, dc, None, None


def prices(model, query, positive, negative, shared, local, composition, live, arm):
    if arm not in ARMS:
        raise ValueError("unknown gradient policy")
    dtype = query.dtype
    if torch.is_autocast_enabled(query.device.type):
        dtype = torch.get_autocast_dtype(query.device.type)
    mean = projection(composition, live, query.dtype)
    only = arm == "query"
    bits, code = model._structure_parts(positive)
    # Match the separate autocasts of the measured and sampled contractions.
    # Their gradients accumulate on the FP32 query, as in the original model.
    regular = _Common.apply(query.to(dtype), bits.to(dtype), code.to(dtype), mean, None, only)
    q = query.to(dtype)
    fixed, learned = model._structure_parts(negative)
    fixed, learned = fixed.to(dtype), learned.to(dtype)
    _, random, tail = _Common.apply(q, fixed[:shared], learned[:shared], mean, local, only)
    individual = _Private.apply(q, fixed[shared:], learned[shared:], mean, only)
    return *regular, random, tail, individual


def objective(
    model,
    indices,
    weights,
    bits,
    composition,
    live,
    negative,
    *,
    shared,
    local,
    mask,
    population,
    remainder_mask,
    residual,
    adjustment,
    arm,
    kernel,
):
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    bce = (F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1) * live).sum()
    actual, direct, included, random, remainder, head = prices(
        model, query, bits, negative, shared, local, composition, live, arm
    )
    # Use identical reduction shapes. Invalid slots have no price or gradient.
    hidden = torch.full_like(head, -torch.inf)
    uniform = crossfit_mass.expanded(
        direct, composition, live, random, mask, population, hidden, uncertainty=False
    )
    leaders = crossfit_mass.expanded(
        included, composition, live, remainder, remainder_mask, residual, head + adjustment, uncertainty=False
    )
    # Report the exact leaders value. The uniform branch supplies derivatives
    # to _Common, where only the prescribed directions reach the optimizer.
    catalogue = leaders + (uniform - uniform.detach())
    retrieval, conditional = refit.ranking_loss(actual, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    paired = pair_objective.paired_loss(actual, composition, live)
    loss = 64 * bce + retrieval.sum() + catalogue.sum() + paired.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), catalogue.sum()))
