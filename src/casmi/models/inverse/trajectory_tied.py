"""Transfer discriminative ion updates across complementary training families.

Every row of the additional projection is a prediction of a structural
difference at fixed formula. The query receives two bases, one built from the
existing 640-token histogram and one from continuous ion tuples. Both bases
are constant after publication. They share the trainable structure head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import refit

RANK = 256
SOURCES = ("pooled", "ions")
ARMS = (*SOURCES, "both")
EXTRA = RANK * len(SOURCES)
WIDTH = refit.WIDTH + EXTRA
CHUNK = 1024
NOMINAL = 2048
MOMENTS = 16
SCALE = 1 << 21


def active(arm: str) -> tuple[bool, bool]:
    if arm not in ARMS:
        raise ValueError("unrecognized ion transfer recipe")
    return (arm != "ions", arm != "pooled")


def ion_moments(ions: Tensor) -> Tensor:
    """Return 16 signed moments per integer mass, separately for fragment and loss.

    Padding contributes zero. Negative losses have their own sign. Raw m/z and
    neutral loss are paired before aggregation. Fixed-point addition makes mass
    collisions independent of the scheduling of parallel reductions. No row
    contains more than 96 terms of magnitude ≤1 per cell, so int32 is exact.
    """
    if ions.ndim != 3 or ions.shape[1] > 96 or ions.shape[2] != 16:
        raise ValueError("expected up to 96 physical ion tuples")
    mz, loss, _, power, _, _, _, sign, present = ions[:, :, :9].unbind(-1)
    mean = ions[..., 10:].sum(-1) / present.clamp_min(1)
    energy = torch.where(present > 0, ((mean - 30) / 15).tanh(), 0)
    mass = torch.stack((mz, loss.abs()), dim=1)
    nominal = mass.round()
    theta = (mass - nominal) * (2 * math.pi)
    level = torch.tensor([1, 4, 16, 64], device=ions.device, dtype=ions.dtype)
    phase = theta[..., None] * level
    sigma = (5e-6 * mass).clamp_min(0.002)
    smooth = (-0.5 * (2 * math.pi * sigma[..., None] * level).square()).exp()
    c = phase.cos() * smooth
    s = phase.sin() * smooth
    energy = energy[:, None].expand_as(mass)
    polarity = sign[:, None].expand_as(mass)
    moments = torch.cat(
        (
            torch.ones_like(mass[..., None]),
            c,
            s,
            energy[..., None],
            polarity[..., None],
            (energy * polarity)[..., None],
            c[..., 1:2].flip(1),
            s[..., 1:2].flip(1),
            energy[..., None] * c[..., 1:2],
            energy[..., None] * s[..., 1:2],
        ),
        dim=-1,
    )
    intact = loss.abs() <= 0.55
    response = torch.stack((torch.where(intact, 0.2, 1.0), torch.where(intact, 0.0, loss.sign())), dim=1)
    amplitude = response * (power.clamp(0, 1).sqrt() * (mz > 0))[:, None]
    integer = (moments * amplitude[..., None] * SCALE).round().int()
    cells = nominal.clamp(0, NOMINAL - 1).long()
    out = integer.new_zeros((len(ions), 2, NOMINAL, MOMENTS))
    out.scatter_add_(2, cells[..., None].expand_as(integer), integer)
    return F.normalize(out.flatten(1).float(), dim=1)


def pooled(index: Tensor, value: Tensor) -> Tensor:
    """One extra column absorbs padding and never enters the spectrum."""
    destination = value.new_zeros((len(index), refit.WIDTH + 16))
    return destination.scatter_(1, index.long(), value)[:, : refit.WIDTH]


def sketch(width: int, rank: int, device) -> Tensor:
    """A fixed sign sketch shared by all folds. No learned global statistics."""
    gen = np.random.default_rng(20261212)
    signs = gen.integers(0, 2, (width, rank), dtype=np.int8)
    return torch.as_tensor(signs, device=device).float().mul_(2).sub_(1).div_(math.sqrt(rank))


def centered(target: Tensor, group: Tensor) -> Tensor:
    """Subtract composition means locally to one donor fold, including exact singleton zeros."""
    order = torch.argsort(group, stable=True)
    _, inverse, count = torch.unique_consecutive(group[order], return_inverse=True, return_counts=True)
    sorted_target = target[order]
    means = torch.segment_reduce(sorted_target, "mean", lengths=count)
    result = torch.empty_like(target)
    result[order] = sorted_target - means[inverse]
    return result


def ridge(statistics, excluded=None):
    # Never subtract a self contribution from an accumulated total. Cancellation
    # in finite precision would retain the current family's numerical residue.
    donors = [x for j, x in enumerate(statistics) if j != excluded]
    if not donors:
        raise ValueError("no external donors")
    total = sum(a for a, _ in donors)
    power = sum(b for _, b in donors)
    return total / (1.0 + power[:, None])


def apply(x: Tensor, basis: Tensor) -> Tensor:
    response = (x @ basis).float()
    # Cap the power of each correction at .25. Keep zero signal exactly zero.
    return response * torch.rsqrt(1 + 4 * response.square().sum(1, keepdim=True))


@torch.no_grad()
def crossfit(rows, targets, read, *, width, chunk=CHUNK, dtype=torch.float32):
    """Use three complementary donor fits and keep no owner information in the released matrix."""
    if len(rows) != len(targets) or len(rows) < 2 or chunk < 1:
        raise ValueError("need disjoint complementary partitions")
    device = targets[0].device
    n = sum(map(len, rows))
    if not torch.equal(torch.cat(rows).sort().values, torch.arange(n, device=device)):
        raise ValueError("overlapping or incomplete owner assignment")
    rank = targets[0].size(1)
    statistics = []
    for ix, y in zip(rows, targets, strict=True):
        if y.shape != (len(ix), rank) or not len(ix):
            raise ValueError("empty or misaligned donor group")
        moment = torch.zeros((width, rank), device=device)
        power = torch.zeros(width, device=device)
        for subset, values in zip(ix.split(chunk), y.split(chunk), strict=True):
            x = read(subset).to(dtype)
            power.add_(x.square().sum(0, dtype=torch.float32))
            moment.add_(x.mT @ values.to(dtype))
        statistics.append((moment, power))
    result = torch.empty((n, rank), device=device, dtype=dtype)
    for j, ix in enumerate(rows):
        held = ridge(statistics, excluded=j).to(dtype)
        for subset in ix.split(chunk):
            result[subset] = apply(read(subset).to(dtype), held).to(dtype)
    return result, ridge(statistics).to(dtype)


@dataclass
class Source:
    index: Tensor
    weights: Tensor
    ions: Tensor

    def read(self, name, ix):
        if name == "pooled":
            return pooled(self.index[ix], self.weights[ix])
        if name == "ions":
            return ion_moments(self.ions[ix])
        raise ValueError("unknown measurement")

    def fit(self, rows, targets, dtype):
        results = []
        for key in SOURCES:

            def read(ix, name=key):
                return self.read(name, ix)

            results.append(crossfit(rows, targets, read, width=refit.WIDTH, dtype=dtype))
        a, b = zip(*results, strict=True)
        return torch.stack(a, 1), torch.stack(b, 0)

    def predict(self, basis, *, chunk=CHUNK):
        rows = torch.arange(len(self.ions), device=self.ions.device)
        if basis.shape != (len(SOURCES), refit.WIDTH, RANK) or len(rows) != len(self.index):
            raise ValueError("inconsistent projection")
        out = basis.new_empty((len(rows), len(SOURCES), RANK))
        for ix in rows.split(chunk):
            for j, name in enumerate(SOURCES):
                x = self.read(name, ix).to(basis.dtype)
                out[ix, j] = apply(x, basis[j]).to(basis.dtype)
        return out


def extend_model(net: nn.Module, basis=None):
    """Preserve every existing parameter and initialize the correction to zero."""
    if net.mass.size(0) != refit.WIDTH:
        raise ValueError("changed mass vocabulary")
    zeros = net.mass.new_zeros((EXTRA, net.mass.size(1)))
    net.mass = nn.Parameter(torch.cat((net.mass.detach(), zeros), 0))
    shape = (len(SOURCES), refit.WIDTH, RANK)
    if basis is None:
        basis = net.mass.new_empty(shape, dtype=torch.bfloat16)
    if basis.shape != shape or basis.dtype != torch.bfloat16:
        raise ValueError("invalid frozen transfer matrix")
    net.register_buffer("transfer", basis)
    return net


def extend_input(index: Tensor, weight: Tensor, features: Tensor, arm: str):
    if index.shape != weight.shape or features.shape != (len(index), len(SOURCES), RANK):
        raise ValueError("inconsistent sparse observations")
    selector = features.new_tensor(active(arm))
    value = (features * selector[None, :, None]).flatten(1).to(weight.dtype)
    suffix = torch.arange(refit.WIDTH, WIDTH, device=index.device, dtype=index.dtype)
    ids = torch.cat((index.masked_fill(index == refit.WIDTH, WIDTH), suffix.expand(len(index), -1)), 1)
    return ids, torch.cat((weight, value), 1)
