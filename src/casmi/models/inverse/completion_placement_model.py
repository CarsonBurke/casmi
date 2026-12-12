"""Conditional edit likelihood on unique legal products, with a ragged CUDA solver."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from casmi.inverse.observed_search_model import gram

# Native is the exact frozen dot product. Its five components, excluding
# the redundant sum, are the first five columns of the learned design.
ARMS = ("native", "chemistry", "inverse", "joint", "one", "paired", "competition", "away", "synthetic")
COLS = {
    "chemistry": slice(5, 31),
    "inverse": slice(0, 5),
    "joint": slice(0, 31),
    "one": slice(0, 43),
    "paired": slice(0, 55),
    "competition": slice(0, 64),
    "away": slice(0, 55),
    "synthetic": slice(0, 55),
}


@dataclass(slots=True)
class Lists:
    ptr: Tensor
    row: Tensor

    @classmethod
    def of(cls, counts: Tensor, size: int) -> Lists:
        ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        row = torch.repeat_interleave(counts, output_size=size)
        return cls(ptr, row)

    def reduce(self, x: Tensor, op: str) -> Tensor:
        return torch.segment_reduce(x, op, offsets=self.ptr, unsafe=True)

    def expand(self, x: Tensor) -> Tensor:
        return x.index_select(0, self.row)


@dataclass(slots=True)
class Label:
    choices: Lists
    address: Tensor
    weight: Tensor

    @classmethod
    def of(cls, choices: Lists, target: Tensor, weight: Tensor) -> Label:
        return cls(choices, choices.ptr[:-1] + target, weight)


def design(raw: Tensor, lists: Lists) -> Tensor:
    """Within-set contrasts. Counts and positions never enter as donor identifiers."""
    if raw.ndim != 2 or raw.shape[1] != 56:
        raise ValueError("other physical placement basis")
    # Units are dot products, motif counts, log inventory, and 5% of the
    # measured signal. A common price translation cancels in all channels.
    x = raw[:, 1:].clone(memory_format=torch.contiguous_format)
    x[:, 31:] *= 20.0
    x -= lists.expand(lists.reduce(x, "mean"))
    # Saturated evidence for being near the best response. A difference
    # in near-tied alternatives should cost less than a decisive exclusion.
    u = torch.stack((raw[:, 0], x[:, 33], x[:, 39], x[:, 45], x[:, 51]), dim=1)
    gap = lists.expand(lists.reduce(u, "max")) - u
    level = gap[:, 0]
    std = lists.reduce(level.square(), "mean").sqrt()
    summary = torch.stack((std, lists.ptr.diff().float().log() / 4), dim=1)
    spread, size = lists.expand(summary).unbind(1)
    derived = torch.stack((-level, (-level).exp(), -level / (1 + spread), -level * size), dim=1)
    return torch.cat((x, -torch.log1p(gap), derived), dim=1)


def moments(score: Tensor, labels: Label) -> tuple[Tensor, Tensor]:
    """Weighted conditional negative log likelihood and unweighted event probabilities."""
    lists = labels.choices
    top = lists.reduce(score, "max")
    shifted = score - lists.expand(top)
    exp = shifted.exp()
    mass = lists.reduce(exp, "sum")
    loss = (mass.log() - shifted[labels.address]) * labels.weight
    return loss.sum(dtype=torch.float64), exp / lists.expand(mass)


def derivatives(x: Tensor, labels: Label, coeff: Tensor):
    lists = labels.choices
    score = x.mv(coeff.to(x.dtype))
    loss, p = moments(score, labels)
    mean = lists.reduce(x * p[:, None], "sum")
    gradient = ((mean - x[labels.address]) * labels.weight[:, None]).sum(0, dtype=torch.float64)
    contrast = lists.expand(mean)
    contrast.sub_(x).mul_((p * lists.expand(labels.weight)).sqrt_()[:, None])
    info = gram(contrast).double()
    info.diagonal().add_(1)
    return loss + 0.5 * coeff.square().sum(), gradient + coeff, info, score


def objective(z: Tensor, labels: Label, coeff: Tensor):
    return moments(z, labels)[0] + 0.5 * coeff.square().sum()


def solve(x: Tensor, labels: Label) -> tuple[Tensor, dict]:
    """Full covariance Newton solve with a unit prior on physical feature scales."""
    if not x.is_cuda:
        raise ValueError("conditional placement fitting requires CUDA")
    effective = float(labels.weight.sum())
    if not effective > 0:
        raise ValueError("no weighted training questions")
    coeff = torch.zeros(x.shape[1], device=x.device, dtype=torch.float64)
    start = None
    history = []
    for _ in range(32):
        before, gradient, info, z = derivatives(x, labels, coeff)
        if start is None:
            start = float(before) / effective
        step = torch.linalg.solve_ex(info, gradient).result
        delta = gradient @ step
        decrement = float(delta) / effective
        if not 0 <= decrement < float("inf"):
            raise ArithmeticError("invalid conditional likelihood curvature")
        if decrement < 1e-7:
            break
        along = x.mv(step.to(x.dtype))
        step_size = 1.0
        while step_size >= 1 / 256:
            trial = coeff - step_size * step
            cost = objective(z - step_size * along, labels, trial)
            if cost <= before - 0.01 * step_size * delta:
                coeff = trial
                history.append(step_size)
                break
            step_size *= 0.5
        else:
            raise ArithmeticError("nondecreasing conditional placement step")
    else:
        raise ArithmeticError("conditional placement iteration limit")
    return coeff, dict(
        start=start,
        final=float(before) / effective,
        decrement=decrement,
        steps=history,
        owners=effective,
    )


def apply(x: Tensor, coefficients: Tensor) -> Tensor:
    """Unnormalized log likelihood in a shared roster. Normalize on all legal products."""
    if not x.is_cuda:
        raise ValueError("conditional placement scoring requires CUDA")
    if coefficients.shape != (len(ARMS) - 1, 64):
        raise ValueError("unexpected placement law")
    return x @ coefficients.to(x.dtype).T
